//! The fast path of the `intern_*` methods ([`Leaker::enable_fast_path`]): a scan that is sure
//! that the analysis of an item finds no entry and no error, and that finds the primitive names
//! that the analysis records for [`Leaker::assertions()`], in its order.
//!
//! The scan decides no error: when it is not sure, it declines the item, and the analysis runs. It
//! asks the rule what the analysis asks about the paths that it accepts (the same cause at the
//! same place), each question once. It accepts an item if all of these hold where the analysis
//! reads it:
//!
//! - A type is a path, a reference, a raw pointer, a slice, an array, a tuple, `!`, a type in
//!   parentheses or in a group, or a function pointer without `for<..>`, `...` and attributes. The
//!   output of a function pointer or of `Fn(..)` has no reference without a lifetime and no `'_`.
//! - A type path has no `<T as Tr>`, and is one of:
//!   - an absolute path of `::core`, or of a crate whose path the rule allows;
//!   - a relative path that the rule allows (a primitive name only alone);
//!   - `Self` alone, or `Self::A` in a trait;
//!   - a generic in scope alone, or `T::A`.
//!
//!   `Self`, `Self::A` and `T::A` have no arguments, and are not in a default or in the arguments
//!   of a trait (of a bound or of an impl). The arguments of a path are lifetimes, types, values
//!   and `Name = Type` bindings.
//! - A lifetime is `'static` or one in scope.
//! - A bound is a lifetime, a bare `?Sized`, or a trait path that is absolute or that the rule
//!   allows (no primitive name, `Self` or generic), without `for<..>` and parentheses.
//! - A where predicate bounds a lifetime, a generic in scope, or `Self` in a trait, without
//!   `for<..>`.
//! - A value (an array length, a discriminant, a const argument, the default of a const parameter,
//!   and with `check_values` the value of an associated const) is a literal, a generic in scope, an
//!   operation on these, or a block that holds only one.
//! - The type of a const parameter is a primitive that a const parameter can have (`u8`, `usize`).
//! - An attribute has a path without arguments that is no primitive name, and a literal if it has
//!   a value. A visibility is not `pub(in ..)`.
//! - A method is not `async` and has no `...`. Its arguments are a name (not `ref`) or `_`. With
//!   `check_bodies`, it has no body.
//! - An associated type or const has no generics, and an associated type no default. A trait or
//!   an impl has no macro item.
//! - Only the item's type parameters have defaults.
//! - No name is written raw (`r#u8`).

use crate::analyze::is_relaxed_sized;
use crate::error::Cause;
#[cfg(doc)]
use crate::leaker::Leaker;
use crate::repeater::is_const_param_ty;
use crate::result::{Allow, Place};
use crate::util::{unwrap_type_group, without_arguments, Known, KNOWN_NAMES};
use std::collections::HashMap;
use syn::visit::Visit;
use syn::*;

/// An item that an `intern_*` method is given, which the fast path scans.
pub(crate) enum Fast<'a> {
    Struct(&'a ItemStruct),
    Enum(&'a ItemEnum),
    Union(&'a ItemUnion),
    Trait(&'a ItemTrait),
    Impl(&'a ItemImpl),
}

impl Fast<'_> {
    /// The primitive names that the analysis of the item records, in its order, if the scan is
    /// sure that it finds no entry and no error; else `None`. `rule` is the Leaker's.
    pub(crate) fn scan<A: Allow>(
        &self,
        rule: &A,
        check_values: bool,
        check_bodies: bool,
    ) -> Option<Vec<Ident>> {
        let kind = match self {
            Fast::Trait(_) => Kind::Trait,
            Fast::Impl(_) => Kind::Impl,
            _ => Kind::Type,
        };
        let mut scan = Scan {
            rule,
            check_values,
            check_bodies,
            kind,
            scopes: Vec::new(),
            in_bound: false,
            in_default: false,
            answers: Default::default(),
            seen: 0,
            primitives: Vec::new(),
        };
        match self {
            Fast::Struct(item) => scan.item_struct(item)?,
            Fast::Enum(item) => scan.item_enum(item)?,
            Fast::Union(item) => scan.item_union(item)?,
            Fast::Trait(item) => scan.item_trait(item)?,
            Fast::Impl(item) => scan.item_impl(item)?,
        }
        Some(scan.primitives)
    }
}

/// What `Self` is in the item.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A struct, an enum or a union.
    Type,
    /// The implementor of a trait.
    Trait,
    /// The self type of an impl.
    Impl,
}

/// The names that a scope declares.
#[derive(Default)]
struct Names {
    /// The type and const parameters.
    params: Vec<String>,
    /// The lifetimes, with their `'`.
    lifetimes: Vec<String>,
}

impl Names {
    /// The names of the first `n` parameters of `generics`, or `None` if one is written raw.
    fn of(generics: &Generics, n: usize) -> Option<Self> {
        let mut names = Names::default();
        for param in generics.params.iter().take(n) {
            match param {
                GenericParam::Type(param) => names.params.push(plain(&param.ident)?),
                GenericParam::Const(param) => names.params.push(plain(&param.ident)?),
                GenericParam::Lifetime(param) => {
                    let name = plain(&param.lifetime.ident)?;
                    names.lifetimes.push(format!("'{}", name));
                }
            }
        }
        Some(names)
    }
}

/// The name of `ident`, or `None` if it is written raw (`r#u8`) or is `$crate`.
fn plain(ident: &Ident) -> Option<String> {
    let name = ident.to_string();
    (!name.starts_with("r#") && !name.starts_with('$')).then(|| name)
}

/// The index of `name` among the primitive names of [`KNOWN_NAMES`], if it is one.
fn primitive_index(name: &str) -> Option<usize> {
    KNOWN_NAMES
        .iter()
        .filter(|(_, _, kind)| *kind == Known::Primitive)
        .position(|(known, _, _)| *known == name)
}

/// The text of `path` without its arguments (`::std::vec::Vec`).
fn path_text(path: &Path) -> String {
    let mut text = String::new();
    for (index, seg) in path.segments.iter().enumerate() {
        if index > 0 || path.leading_colon.is_some() {
            text.push_str("::");
        }
        text.push_str(&seg.ident.to_string());
    }
    text
}

/// `Some(())` if `ok`.
fn ensure(ok: bool) -> Option<()> {
    if ok {
        Some(())
    } else {
        None
    }
}

/// Returns `true` if `output` has a reference without a lifetime or `'_`: the elision of the
/// signature, which a leaked type can break.
fn output_is_elided(output: &ReturnType) -> bool {
    struct Elided(bool);
    impl<'ast> Visit<'ast> for Elided {
        fn visit_type_reference(&mut self, i: &'ast TypeReference) {
            self.0 |= i.lifetime.is_none();
            syn::visit::visit_type_reference(self, i);
        }

        fn visit_lifetime(&mut self, i: &'ast Lifetime) {
            self.0 |= i.ident == "_";
        }
    }
    let mut elided = Elided(false);
    elided.visit_return_type(output);
    elided.0
}

struct Scan<'r, A> {
    /// The Leaker's rule.
    rule: &'r A,
    /// The Leaker reads the values of associated consts.
    check_values: bool,
    /// The Leaker reads the bodies of methods.
    check_bodies: bool,
    /// What `Self` is.
    kind: Kind,
    /// The generics in scope, innermost last.
    scopes: Vec<Names>,
    /// In the arguments of a trait path of a bound or of an impl, where `Self` and `T::A` are left
    /// to the analysis.
    in_bound: bool,
    /// In the default of a type parameter, which the analysis reads alone at the end, at a place
    /// in a default.
    in_default: bool,
    /// The answers of the rule, by the kind of the cause and the place (see [`Scan::ask()`]), and
    /// the path as text.
    answers: [HashMap<String, bool>; 4],
    /// The primitive names in `primitives`, as bits (their [`primitive_index()`]).
    seen: u64,
    /// The primitive names that the analysis records, each with its first occurrence, in its
    /// order. The Leaker keeps the same names: it keeps the first of each.
    primitives: Vec<Ident>,
}

impl<A: Allow> Scan<'_, A> {
    /// Asks the rule about `path`, a trait if `trait_`, else a type, where the scan is: as the
    /// analysis does, without the arguments. `first` is the name of its first segment. The rule is
    /// asked once about each question.
    fn ask(&mut self, trait_: bool, path: &Path, first: &str) -> Option<()> {
        let text;
        let key = if path.leading_colon.is_none() && path.segments.len() == 1 {
            first
        } else {
            text = path_text(path);
            &text
        };
        let answers = &mut self.answers[usize::from(trait_) * 2 + usize::from(self.in_default)];
        if let Some(&allowed) = answers.get(key) {
            return ensure(allowed);
        }
        let bare = without_arguments(path);
        let cause = if trait_ {
            Cause::Trait(bare)
        } else {
            Cause::type_path(&bare)
        };
        let place = Place {
            in_value: false,
            in_default: self.in_default,
        };
        let allowed = self.rule.allow(&cause, place);
        answers.insert(key.to_string(), allowed);
        ensure(allowed)
    }

    /// Records the primitive name `ident` (`name`), copied as written, if it is the first of its
    /// name.
    fn primitive(&mut self, ident: &Ident, name: &str) -> Option<()> {
        let bit = 1 << primitive_index(name)?;
        if self.seen & bit == 0 {
            self.seen |= bit;
            self.primitives.push(ident.clone());
        }
        Some(())
    }

    fn is_param(&self, name: &str) -> bool {
        self.scopes
            .iter()
            .any(|names| names.params.iter().any(|param| param == name))
    }

    /// Runs `f` with the generics `generics` of a method in scope.
    fn with_generics(
        &mut self,
        generics: &Generics,
        f: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        self.scopes
            .push(Names::of(generics, generics.params.len())?);
        let result = self.generics(generics, false).and_then(|()| f(self));
        self.scopes.pop();
        result
    }

    /// Scans the item with the generics `generics` by `f`, then the defaults of its type
    /// parameters, as the analysis reads them: each alone, at the end, with the parameters before.
    fn item(&mut self, generics: &Generics, f: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        self.scopes
            .push(Names::of(generics, generics.params.len())?);
        self.generics(generics, true)?;
        f(self)?;
        for (index, param) in generics.params.iter().enumerate() {
            if let GenericParam::Type(TypeParam {
                default: Some(default),
                ..
            }) = param
            {
                self.scopes = vec![Names::of(generics, index)?];
                self.in_default = true;
                self.ty(default)?;
                self.in_default = false;
            }
        }
        Some(())
    }

    fn item_struct(&mut self, item: &ItemStruct) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| scan.fields(&item.fields))
    }

    fn item_enum(&mut self, item: &ItemEnum) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| {
            for variant in &item.variants {
                scan.attrs(&variant.attrs)?;
                scan.fields(&variant.fields)?;
                if let Some((_, discriminant)) = &variant.discriminant {
                    scan.value(discriminant)?;
                }
            }
            Some(())
        })
    }

    fn item_union(&mut self, item: &ItemUnion) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| scan.fields(&item.fields.named))
    }

    fn item_trait(&mut self, item: &ItemTrait) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| {
            for bound in &item.supertraits {
                scan.bound(bound)?;
            }
            for item in &item.items {
                scan.trait_item(item)?;
            }
            Some(())
        })
    }

    fn item_impl(&mut self, item: &ItemImpl) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.item(&item.generics, |scan| {
            if let Some((_, path, _)) = &item.trait_ {
                scan.trait_path(path)?;
            }
            scan.ty(&item.self_ty)?;
            for item in &item.items {
                scan.impl_item(item)?;
            }
            Some(())
        })
    }

    fn trait_item(&mut self, item: &TraitItem) -> Option<()> {
        match item {
            TraitItem::Const(item) => {
                self.attrs(&item.attrs)?;
                self.no_generics(&item.generics)?;
                self.ty(&item.ty)?;
                match &item.default {
                    Some((_, value)) if self.check_values => self.value(value),
                    _ => Some(()),
                }
            }
            TraitItem::Fn(item) => {
                self.attrs(&item.attrs)?;
                ensure(!(self.check_bodies && item.default.is_some()))?;
                self.signature(&item.sig)
            }
            TraitItem::Type(item) => {
                self.attrs(&item.attrs)?;
                self.no_generics(&item.generics)?;
                ensure(item.default.is_none())?;
                for bound in &item.bounds {
                    self.bound(bound)?;
                }
                Some(())
            }
            _ => None,
        }
    }

    fn impl_item(&mut self, item: &ImplItem) -> Option<()> {
        match item {
            ImplItem::Const(item) => {
                self.attrs(&item.attrs)?;
                self.vis(&item.vis)?;
                self.no_generics(&item.generics)?;
                self.ty(&item.ty)?;
                if self.check_values {
                    self.value(&item.expr)?;
                }
                Some(())
            }
            ImplItem::Fn(item) => {
                self.attrs(&item.attrs)?;
                self.vis(&item.vis)?;
                ensure(!self.check_bodies)?;
                self.signature(&item.sig)
            }
            ImplItem::Type(item) => {
                self.attrs(&item.attrs)?;
                self.vis(&item.vis)?;
                self.no_generics(&item.generics)?;
                self.ty(&item.ty)
            }
            _ => None,
        }
    }

    fn no_generics(&self, generics: &Generics) -> Option<()> {
        ensure(generics.params.is_empty() && generics.where_clause.is_none())
    }

    fn signature(&mut self, sig: &Signature) -> Option<()> {
        ensure(sig.asyncness.is_none() && sig.variadic.is_none())?;
        self.with_generics(&sig.generics, |scan| {
            for input in &sig.inputs {
                match input {
                    // `&'a self` is `&'a Self`.
                    FnArg::Receiver(receiver) => {
                        scan.attrs(&receiver.attrs)?;
                        scan.ty(&receiver.ty)?;
                    }
                    FnArg::Typed(arg) => {
                        scan.attrs(&arg.attrs)?;
                        scan.pat(&arg.pat)?;
                        scan.ty(&arg.ty)?;
                    }
                }
            }
            scan.return_type(&sig.output)
        })
    }

    fn pat(&self, pat: &Pat) -> Option<()> {
        match pat {
            Pat::Ident(PatIdent {
                attrs,
                by_ref: None,
                subpat: None,
                ..
            })
            | Pat::Wild(PatWild { attrs, .. }) => ensure(attrs.is_empty()),
            _ => None,
        }
    }

    /// The parameters of `generics` and its where clause. Only the item's type parameters have a
    /// default, which [`Scan::item()`] scans.
    fn generics(&mut self, generics: &Generics, item: bool) -> Option<()> {
        for param in &generics.params {
            match param {
                GenericParam::Lifetime(param) => {
                    self.attrs(&param.attrs)?;
                    for bound in &param.bounds {
                        self.lifetime(bound)?;
                    }
                }
                GenericParam::Type(param) => {
                    self.attrs(&param.attrs)?;
                    for bound in &param.bounds {
                        self.bound(bound)?;
                    }
                    ensure(item || param.default.is_none())?;
                }
                GenericParam::Const(param) => {
                    self.attrs(&param.attrs)?;
                    // The analysis copies the type as written, and records its primitive name.
                    match unwrap_type_group(&param.ty) {
                        ty @ Type::Path(TypePath { qself: None, path })
                            if is_const_param_ty(ty) =>
                        {
                            if let Some(ident) = path.get_ident() {
                                self.primitive(ident, &plain(ident)?)?;
                            }
                        }
                        _ => return None,
                    }
                    if let Some(default) = &param.default {
                        self.value(default)?;
                    }
                }
            }
        }
        for predicate in generics.where_clause.iter().flat_map(|w| &w.predicates) {
            self.predicate(predicate)?;
        }
        Some(())
    }

    fn predicate(&mut self, predicate: &WherePredicate) -> Option<()> {
        match predicate {
            WherePredicate::Type(predicate) => {
                ensure(predicate.lifetimes.is_none())?;
                let bounded = match &predicate.bounded_ty {
                    Type::Path(TypePath { qself: None, path }) => path.get_ident(),
                    _ => None,
                };
                let name = plain(bounded?)?;
                if name == "Self" {
                    ensure(self.kind == Kind::Trait)?;
                } else {
                    ensure(self.is_param(&name))?;
                }
                for bound in &predicate.bounds {
                    self.bound(bound)?;
                }
                Some(())
            }
            WherePredicate::Lifetime(predicate) => {
                self.lifetime(&predicate.lifetime)?;
                for bound in &predicate.bounds {
                    self.lifetime(bound)?;
                }
                Some(())
            }
            _ => None,
        }
    }

    fn bound(&mut self, bound: &TypeParamBound) -> Option<()> {
        match bound {
            TypeParamBound::Trait(bound) => {
                ensure(bound.lifetimes.is_none() && bound.paren_token.is_none())?;
                match bound.modifier {
                    TraitBoundModifier::None => self.trait_path(&bound.path),
                    // The language's: the analysis asks nothing.
                    _ => ensure(is_relaxed_sized(bound)),
                }
            }
            TypeParamBound::Lifetime(lifetime) => self.lifetime(lifetime),
            _ => None,
        }
    }

    /// The trait of a bound or of an impl, which the analysis checks like a relative path, then
    /// its arguments.
    fn trait_path(&mut self, path: &Path) -> Option<()> {
        let first = path.segments.first()?;
        let name = plain(&first.ident)?;
        if path.leading_colon.is_none() {
            ensure(name != "Self" && !self.is_param(&name) && primitive_index(&name).is_none())?;
            self.ask(true, path, &name)?;
        }
        let outer = std::mem::replace(&mut self.in_bound, true);
        let result = self.arguments(path);
        self.in_bound = outer;
        result
    }

    fn ty(&mut self, ty: &Type) -> Option<()> {
        match ty {
            Type::Path(TypePath { qself: None, path }) => self.type_path(path),
            Type::Reference(reference) => {
                if let Some(lifetime) = &reference.lifetime {
                    self.lifetime(lifetime)?;
                }
                self.ty(&reference.elem)
            }
            Type::Ptr(ptr) => self.ty(&ptr.elem),
            Type::Slice(slice) => self.ty(&slice.elem),
            Type::Array(array) => {
                self.ty(&array.elem)?;
                self.value(&array.len)
            }
            Type::Tuple(tuple) => tuple.elems.iter().try_for_each(|elem| self.ty(elem)),
            Type::Never(_) => Some(()),
            Type::Paren(paren) => self.ty(&paren.elem),
            Type::Group(group) => self.ty(&group.elem),
            Type::BareFn(f) => {
                ensure(f.lifetimes.is_none() && f.variadic.is_none())?;
                ensure(!output_is_elided(&f.output))?;
                for arg in &f.inputs {
                    ensure(arg.attrs.is_empty())?;
                    self.ty(&arg.ty)?;
                }
                self.return_type(&f.output)
            }
            _ => None,
        }
    }

    fn return_type(&mut self, output: &ReturnType) -> Option<()> {
        match output {
            ReturnType::Type(_, ty) => self.ty(ty),
            ReturnType::Default => Some(()),
        }
    }

    fn type_path(&mut self, path: &Path) -> Option<()> {
        let first = path.segments.first()?;
        let name = plain(&first.ident)?;
        let len = path.segments.len();
        if path.leading_colon.is_some() {
            // `::core` is never an entry. Another crate is an optional entry, unless the rule
            // allows it.
            if name != "core" {
                self.ask(false, path, &name)?;
            }
            return self.arguments(path);
        }
        // A projection of a generic or `Self` is left to the analysis where it follows the bounds:
        // in a bound or a default.
        let plain_projection = !self.in_bound
            && !self.in_default
            && path.segments.iter().all(|seg| seg.arguments.is_none());
        if name == "Self" {
            return ensure(
                !self.in_bound
                    && !self.in_default
                    && first.arguments.is_none()
                    && (len == 1 || (len == 2 && self.kind == Kind::Trait && plain_projection)),
            );
        }
        if self.is_param(&name) {
            return ensure(
                first.arguments.is_none() && (len == 1 || (len == 2 && plain_projection)),
            );
        }
        // A relative path: the rule decides. A primitive name is copied as written.
        let primitive = primitive_index(&name).is_some();
        ensure(!primitive || (len == 1 && first.arguments.is_none()))?;
        self.ask(false, path, &name)?;
        if primitive {
            self.primitive(&first.ident, &name)?;
        }
        self.arguments(path)
    }

    /// The arguments of the segments of `path`.
    fn arguments(&mut self, path: &Path) -> Option<()> {
        for seg in &path.segments {
            match &seg.arguments {
                PathArguments::None => {}
                PathArguments::AngleBracketed(arguments) => {
                    for argument in &arguments.args {
                        match argument {
                            GenericArgument::Lifetime(lifetime) => self.lifetime(lifetime)?,
                            GenericArgument::Type(ty) => self.ty(ty)?,
                            GenericArgument::Const(value) => self.value(value)?,
                            GenericArgument::AssocType(binding) if binding.generics.is_none() => {
                                self.ty(&binding.ty)?
                            }
                            _ => return None,
                        }
                    }
                }
                PathArguments::Parenthesized(arguments) => {
                    ensure(!output_is_elided(&arguments.output))?;
                    for input in &arguments.inputs {
                        self.ty(input)?;
                    }
                    self.return_type(&arguments.output)?;
                }
            }
        }
        Some(())
    }

    fn lifetime(&self, lifetime: &Lifetime) -> Option<()> {
        let name = plain(&lifetime.ident)?;
        ensure(
            name == "static"
                || self.scopes.iter().any(|names| {
                    names
                        .lifetimes
                        .iter()
                        .any(|declared| declared[1..] == name[..])
                }),
        )
    }

    fn value(&mut self, value: &Expr) -> Option<()> {
        match value {
            Expr::Lit(ExprLit { attrs, lit }) => {
                ensure(attrs.is_empty() && !matches!(lit, Lit::Verbatim(_)))
            }
            Expr::Path(ExprPath {
                attrs,
                qself: None,
                path,
            }) => {
                let name = path.get_ident().and_then(plain);
                ensure(attrs.is_empty() && name.map_or(false, |name| self.is_param(&name)))
            }
            Expr::Paren(paren) => {
                ensure(paren.attrs.is_empty())?;
                self.value(&paren.expr)
            }
            Expr::Group(group) => {
                ensure(group.attrs.is_empty())?;
                self.value(&group.expr)
            }
            Expr::Unary(unary) => {
                ensure(unary.attrs.is_empty())?;
                self.value(&unary.expr)
            }
            Expr::Binary(binary) => {
                ensure(binary.attrs.is_empty())?;
                self.value(&binary.left)?;
                self.value(&binary.right)
            }
            Expr::Block(block) => {
                ensure(block.attrs.is_empty() && block.label.is_none())?;
                match block.block.stmts.as_slice() {
                    [Stmt::Expr(value, None)] => self.value(value),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn fields<'f>(&mut self, fields: impl IntoIterator<Item = &'f Field>) -> Option<()> {
        for field in fields {
            self.attrs(&field.attrs)?;
            self.vis(&field.vis)?;
            self.ty(&field.ty)?;
        }
        Some(())
    }

    /// The analysis reads the path of an attribute (the rule decides only whether it records a
    /// primitive name) and its value.
    fn attrs(&self, attrs: &[Attribute]) -> Option<()> {
        for attr in attrs {
            let path = attr.path();
            let name = plain(&path.segments.first()?.ident)?;
            ensure(
                primitive_index(&name).is_none()
                    && path.segments.iter().all(|seg| seg.arguments.is_none()),
            )?;
            if let Meta::NameValue(meta) = &attr.meta {
                match &meta.value {
                    Expr::Lit(ExprLit { attrs, lit }) => {
                        ensure(attrs.is_empty() && !matches!(lit, Lit::Verbatim(_)))?
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn vis(&self, vis: &Visibility) -> Option<()> {
        match vis {
            Visibility::Restricted(restricted) => ensure(restricted.in_token.is_none()),
            _ => Some(()),
        }
    }
}
