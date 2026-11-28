//! The [`View`], which a scope of the [`Leaker`](crate::Leaker) gives to its closure.

use crate::analysis::CheckResult;
use crate::analyze::{AnalyzeVisitor, ScopeSpec};
use crate::context::ContextId;
use crate::error::Allow;

use syn::*;

/// The handle that a scope of the [`Leaker`](crate::Leaker) gives to its closure.
///
/// The `visit_*` methods analyze syntax, [`View::check()`] tests a type without recording, and
/// the `enter_*` methods open a nested scope. A nested scope returns its context and the result
/// of the closure, but no errors: the outermost call records them. `Self` is what the scope
/// declares (`enter_generics()` keeps the `Self` around).
///
/// `A` is the [`Allow`] rule of the Leaker: a helper takes `&mut View<'_, '_, A>` with `A: Allow`.
///
/// `View` implements [`Visit`](syn::visit::Visit) too, so a walk with it reaches the analysis.
/// The walk declares nothing: walk only the item that the scope is for. In
/// [`Leaker::enter_type()`](crate::Leaker::enter_type), `visit_item_struct` is
/// [`Leaker::intern_struct()`](crate::Leaker::intern_struct), but a field proves no bare name
/// ([Bare identifiers and consts](crate::Leaker#bare-identifiers-and-consts)). In
/// [`Leaker::enter_impl()`](crate::Leaker::enter_impl), the `Visit::visit_item_impl` method of the
/// view gives the result of [`Leaker::intern_impl()`](crate::Leaker::intern_impl). The free
/// `syn::visit::visit_item_impl(view, ..)` also analyzes the self type, which `intern_impl()` does
/// not. Also:
///
/// - `visit_signature` analyzes the signature in a scope of its own generics. It reports a method
///   lifetime that the copy leaves unconstrained (E0195; [Method
///   lifetimes](crate::Leaker#method-lifetimes)) and an elided output lifetime that the copy
///   cannot resolve (E0106; [Elided lifetimes](crate::Leaker#elided-lifetimes)).
/// - `visit_path` outside a type analyzes only the arguments of the path. To check the path too,
///   use [`View::visit_type_param_bound()`].
///
/// For a function that is the analyzed item, do not visit its signature: its generics would be
/// local to it. Enter a scope for its generics and visit its types and where clause:
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let sig: Signature = parse_quote!(fn f<T>(x: Rel<T>) where T: ::p::Bound<Rel2<u8>>);
/// let mut leaker = Leaker::new();
/// leaker.enter_generics(&sig.generics, |view| {
///     view.visit_type(&parse_quote!(Rel<T>)); // the type of `x`
///     view.visit_where_clause(sig.generics.where_clause.as_ref().unwrap());
/// });
/// assert_eq!(leaker.into_referrer().iter().count(), 2);
/// ```
pub struct View<'v, 'a, A = ()> {
    pub(crate) visitor: &'v mut AnalyzeVisitor<'a, A>,
}

impl<'v, 'a, A: Allow> View<'v, 'a, A> {
    /// Tells whether `ty` must be leaked, and whether it can be ([`CheckResult`]).
    ///
    /// It finds what [`View::visit_type()`] finds, but records nothing.
    pub fn check(&mut self, ty: &Type) -> CheckResult {
        self.visitor.check(ty).public()
    }

    /// Opens a scope: [`Leaker::enter_generics()`](crate::Leaker::enter_generics).
    pub fn enter_generics<R>(
        &mut self,
        generics: &Generics,
        f: impl FnOnce(&mut View<'_, '_, A>) -> R,
    ) -> (ContextId, R) {
        self.visitor.enter(ScopeSpec::of_generics(generics), f)
    }

    /// Opens a scope: [`Leaker::enter_type()`](crate::Leaker::enter_type).
    pub fn enter_type<R>(
        &mut self,
        ident: &Ident,
        generics: &Generics,
        f: impl FnOnce(&mut View<'_, '_, A>) -> R,
    ) -> (ContextId, R) {
        self.visitor.enter(ScopeSpec::of_type(ident, generics), f)
    }

    /// Opens a scope: [`Leaker::enter_impl()`](crate::Leaker::enter_impl).
    pub fn enter_impl<R>(
        &mut self,
        generics: &Generics,
        self_ty: &Type,
        trait_: Option<&Path>,
        f: impl FnOnce(&mut View<'_, '_, A>) -> R,
    ) -> (ContextId, R) {
        self.visitor
            .enter(ScopeSpec::of_impl(generics, self_ty, trait_), f)
    }

    /// Opens a scope: [`Leaker::enter_trait()`](crate::Leaker::enter_trait).
    pub fn enter_trait<R>(
        &mut self,
        ident: &Ident,
        generics: &Generics,
        f: impl FnOnce(&mut View<'_, '_, A>) -> R,
    ) -> (ContextId, R) {
        self.visitor
            .enter(ScopeSpec::of_trait(ident, generics, Vec::new()), f)
    }
}

/// Forwards the `visit_*` methods `$method` of the nodes `$ty` to the analysis.
macro_rules! forward {
    ($($method:ident: $ty:ty,)*) => {
        $(
            fn $method(&mut self, i: &'ast $ty) {
                syn::visit::Visit::$method(&mut *self.visitor, i)
            }
        )*
    };
}

impl<A: Allow> View<'_, '_, A> {
    /// Analyzes a nested item (a struct, a trait, an impl, a function, ..).
    ///
    /// Its generics are local, and the generics around stay in scope; to make them the root, use
    /// an `intern_*` method. A type that names a local generic is leaked by its parts, not whole
    /// (`(Rel<T>, Rel2)` gives `Rel<T>` and `Rel2`). A struct, enum, union, trait or impl declares
    /// its own `Self`, and [`Referrer::visitor()`](crate::Referrer::visitor) finds its entries;
    /// other items keep the `Self` around. The self type of an impl is not analyzed. The copy must
    /// nest the same scopes.
    ///
    /// In a nested struct, enum or union, `Self` is the copy's own type:
    ///
    /// - A type that names `Self` is leaked if its path is relative (`Wrap<Self>`), and kept if
    ///   it is absolute (`::path::Wrap<Self>`).
    /// - A type that uses a generic whose bound names `Self` (`Rel<T>` in
    ///   `struct S<T: AsRef<Self>>(Rel<T>);`) is an entry for any type that the bound holds for
    ///   ([`SelfRequirement::Any`](crate::SelfRequirement::Any)), also when it names `Self` too
    ///   (see the [limitations](crate::Leaker#limitations)).
    ///
    /// A type that uses a generic of the scope whose bound names the outer `Self` is no entry. It
    /// is copied as written, with no error: Rust refuses the nesting (E0401).
    ///
    /// A `mod` is an error ([`Reason::Unreadable`](crate::Reason::Unreadable)) and nothing in it
    /// is visited: analyze each item of the module with its own call.
    pub fn visit_item(&mut self, item: &Item) {
        syn::visit::Visit::visit_item(&mut *self.visitor, item)
    }

    /// Analyzes a type, with the generics and `Self` of the scope.
    pub fn visit_type(&mut self, ty: &Type) {
        syn::visit::Visit::visit_type(&mut *self.visitor, ty)
    }

    /// Analyzes the arguments of a path (`<Rel>` in `Wrap<Rel>`), not the path. Use it for a path
    /// that your macro resolves itself.
    pub fn visit_path_arguments(&mut self, arguments: &PathArguments) {
        syn::visit::Visit::visit_path_arguments(&mut *self.visitor, arguments)
    }

    /// Analyzes a where clause, such as the one of the generics of the scope.
    pub fn visit_where_clause(&mut self, where_clause: &WhereClause) {
        syn::visit::Visit::visit_where_clause(&mut *self.visitor, where_clause)
    }

    /// Analyzes a bound, such as a bound of a generic parameter of the scope.
    ///
    /// A relative trait path is an error. A path that starts with a `Self` without meaning is
    /// none: rustc reports it.
    pub fn visit_type_param_bound(&mut self, bound: &TypeParamBound) {
        syn::visit::Visit::visit_type_param_bound(&mut *self.visitor, bound)
    }
}

// Forwards only the methods that the analysis overrides. A test in tests/leaker/scopes.rs keeps
// the list in sync.
impl<'ast, A: Allow> syn::visit::Visit<'ast> for View<'_, '_, A> {
    forward! {
        visit_angle_bracketed_generic_arguments: AngleBracketedGenericArguments,
        visit_attribute: Attribute,
        visit_block: Block,
        visit_const_param: ConstParam,
        visit_expr: Expr,
        visit_expr_path: ExprPath,
        visit_fn_arg: FnArg,
        visit_foreign_item_fn: ForeignItemFn,
        visit_impl_item_const: ImplItemConst,
        visit_impl_item_fn: ImplItemFn,
        visit_impl_item_type: ImplItemType,
        visit_item_const: ItemConst,
        visit_item_enum: ItemEnum,
        visit_item_fn: ItemFn,
        visit_item_impl: ItemImpl,
        visit_item_mod: ItemMod,
        visit_item_static: ItemStatic,
        visit_item_struct: ItemStruct,
        visit_item_trait: ItemTrait,
        visit_item_trait_alias: ItemTraitAlias,
        visit_item_type: ItemType,
        visit_item_union: ItemUnion,
        visit_label: Label,
        visit_lifetime: Lifetime,
        visit_macro: Macro,
        visit_parenthesized_generic_arguments: ParenthesizedGenericArguments,
        visit_pat_ident: PatIdent,
        visit_path: Path,
        visit_predicate_type: PredicateType,
        visit_qself: QSelf,
        visit_receiver: Receiver,
        visit_signature: Signature,
        visit_trait_bound: TraitBound,
        visit_trait_item_const: TraitItemConst,
        visit_trait_item_fn: TraitItemFn,
        visit_trait_item_type: TraitItemType,
        visit_type: Type,
        visit_type_bare_fn: TypeBareFn,
        visit_type_param: TypeParam,
        visit_type_param_bound: TypeParamBound,
        visit_type_path: TypePath,
        visit_type_trait_object: TypeTraitObject,
        visit_variant: Variant,
    }
}
