//! The arguments of a use site: completing them from the defaults and writing them into a copy.

use crate::elided::{
    fold_bare_fn, fold_bound, merge_binders, write_as_fn_pointer, FreshLifetimes, Site,
};
use crate::referrer::BoundRecording;
use crate::repeater::DigitProjectionError;
use crate::util::{
    after_head, has_lifetime_bound, names_in, parenthesize_bounded,
    parenthesize_leading_qualified_path, parenthesize_pointee, predicates_of, projection,
    projection_head, qself_of, same_name, unwrap_type_group, Sorted,
};
use proc_macro2::{Span, TokenStream};
use std::collections::HashMap;
use syn::ext::IdentExt;
use syn::fold::Fold;
use syn::visit_mut::VisitMut;
use syn::*;

/// `ty` as a host: a trait object with no lifetime bound gets `+ 'static`, in parentheses, which it
/// means as the self type of an impl if its trait has no lifetime bound of its own. Behind a
/// reference (`&'x dyn Tr`) it would take `'x`.
pub(crate) fn with_static_bound(ty: Type) -> Type {
    match unwrap_type_group(&ty) {
        Type::TraitObject(object) if !has_lifetime_bound(object) => {
            let mut object = object.clone();
            object.bounds.push(parse_quote!('static));
            Type::Paren(TypeParen {
                paren_token: Default::default(),
                elem: Box::new(Type::TraitObject(object)),
            })
        }
        _ => ty,
    }
}

/// The type and const parameters that take their default for the arguments `given` in
/// [`complete_params()`]: those after the ones that `given` gives.
pub(crate) fn defaulted_params<'g, 'a>(
    generics: &'g Generics,
    given: impl IntoIterator<Item = &'a GenericArgument>,
) -> Vec<&'g GenericParam> {
    let others = given
        .into_iter()
        .filter(|arg| matches!(arg, GenericArgument::Type(_) | GenericArgument::Const(_)))
        .count();
    (generics.params.iter())
        .filter(|param| !matches!(param, GenericParam::Lifetime(_)))
        .skip(others)
        .collect()
}

/// Completes the arguments `given` for `generics` as declared (leaked defaults are written
/// already) as a [`Substitute`]: see [`Referrer::complete_args()`](crate::Referrer::complete_args).
/// `recording` records each bound that the copy writes for `T::A`, here and in the [`Substitute`].
pub(crate) fn complete_params<'a>(
    generics: &Generics,
    given: impl IntoIterator<Item = &'a GenericArgument>,
    recording: Option<BoundRecording>,
) -> std::result::Result<Substitute, DigitProjectionError> {
    let bounds = (generics.type_params())
        .filter_map(|param| Some((param.ident.unraw(), single_bound(param, generics)?)))
        .collect();
    let mut substitute = Substitute {
        lifetimes: Sorted(HashMap::new()),
        others: Sorted(HashMap::new()),
        bounds: Sorted(bounds),
        recording,
    };
    // The lifetimes that a default may bind: none that the generics or the arguments name.
    let mut names = FreshLifetimes::default();
    names.reserve(generics);
    names.reserve(&generics.where_clause);
    let mut lifetime_args = Vec::new();
    let mut other_args = Vec::new();
    for arg in given {
        names.reserve(arg);
        match arg {
            GenericArgument::Lifetime(_) => lifetime_args.push(arg),
            GenericArgument::Type(_) | GenericArgument::Const(_) => other_args.push(arg),
            _ => (),
        }
    }
    let mut lifetime_args = lifetime_args.into_iter();
    let mut other_args = other_args.into_iter();
    for param in &generics.params {
        let missing = || DigitProjectionError::MissingArgument(Box::new(param.clone()));
        match param {
            GenericParam::Lifetime(LifetimeParam { lifetime, .. }) => match lifetime_args.next() {
                Some(GenericArgument::Lifetime(arg)) => {
                    let arg = GenericArgument::Lifetime(arg.clone());
                    substitute.lifetimes.insert(lifetime.ident.unraw(), arg);
                }
                _ => return Err(missing()),
            },
            GenericParam::Type(tp) => {
                let ty: Type = match (other_args.next(), &tp.default) {
                    (Some(GenericArgument::Type(ty)), _) => ty.clone(),
                    (Some(arg), _) => {
                        return Err(DigitProjectionError::UnexpectedArgument(Box::new(
                            arg.clone(),
                        )))
                    }
                    (None, Some(default)) => {
                        substitute.default_of(default, &names, Fold::fold_type)?
                    }
                    (None, None) => return Err(missing()),
                };
                let arg = GenericArgument::Type(ty);
                substitute.others.insert(tp.ident.unraw(), arg);
            }
            GenericParam::Const(cp) => {
                let value: Expr = match (other_args.next(), &cp.default) {
                    (Some(arg), _) => match const_argument(arg) {
                        Some(value) => value,
                        None => {
                            return Err(DigitProjectionError::UnexpectedArgument(Box::new(
                                arg.clone(),
                            )))
                        }
                    },
                    (None, Some(default)) => {
                        substitute.default_of(default, &names, Fold::fold_expr)?
                    }
                    (None, None) => return Err(missing()),
                };
                let arg = GenericArgument::Const(normalize_const_arg(&value));
                substitute.others.insert(cp.ident.unraw(), arg);
            }
        }
    }
    if let Some(arg) = lifetime_args.next().or_else(|| other_args.next()) {
        return Err(DigitProjectionError::UnexpectedArgument(Box::new(
            arg.clone(),
        )));
    }
    Ok(substitute)
}

/// Records `bound`, the bound of the parameter `T` of `T::A`: [`projected()`] writes
/// `<value as bound>::A` with it.
fn record_bound(recording: Option<&BoundRecording>, bound: Option<&Path>) {
    if let (Some(recording), Some(bound)) = (recording, bound) {
        recording.used(bound);
    }
}

/// The value that `arg` gives to a const parameter: a const argument, or a bare identifier, which
/// is parsed as a type.
fn const_argument(arg: &GenericArgument) -> Option<Expr> {
    match arg {
        GenericArgument::Const(expr) => Some(expr.clone()),
        GenericArgument::Type(Type::Path(TypePath { qself: None, path }))
            if path.get_ident().is_some() =>
        {
            Some(parse_quote!(#path))
        }
        _ => None,
    }
}

fn type_name(ty: &Type) -> Option<&Ident> {
    match unwrap_type_group(ty) {
        Type::Path(TypePath { qself: None, path }) => path.get_ident(),
        _ => None,
    }
}

/// `<value as bound>::A..` for the trait path `bound` and the segments `rest` (`A..`, with the
/// leading `::` that [`parameter_projection()`] writes).
fn through_bound(value: Type, bound: Path, mut rest: Path, span: Span) -> TypePath {
    rest.leading_colon = None;
    let position = bound.segments.len();
    let mut segments = bound.segments;
    segments.extend(rest.segments);
    TypePath {
        qself: Some(QSelf {
            position,
            as_token: Some(Token![as](span)),
            ..qself_of(value, span)
        }),
        path: Path {
            leading_colon: bound.leading_colon,
            segments,
        },
    }
}

/// `T::A..` for the parameter `name` with the argument `value`, `rest` the path after `T`:
/// `<value as Trait>::A` with `bound`, the one trait bound of `T`; without one, `<value>::A` for one
/// identifier, else `Err(<value>::A)`. `fold` writes `rest`, then `bound`.
fn projected<F: Fold>(
    fold: &mut F,
    name: &Ident,
    value: Type,
    rest: Path,
    bound: Option<Path>,
) -> std::result::Result<Type, Box<Type>> {
    let rest = fold.fold_path(rest);
    let span = name.span();
    if let Some(bound) = bound {
        // The arguments of the bound may name the parameters.
        let bound = fold.fold_path(bound);
        return Ok(Type::Path(through_bound(value, bound, rest, span)));
    }
    // Without a bound: rustc resolves `<value>::A` only for a type parameter.
    if type_name(&value).is_none() {
        return Err(Box::new(Type::Path(TypePath {
            qself: Some(qself_of(value, span)),
            path: rest,
        })));
    }
    Ok(Type::Path(TypePath {
        qself: Some(qself_of(value, span)),
        path: rest,
    }))
}

/// The name `T` and the rest of the path (with a leading `::`, as `after_head()` writes it) if `ty`
/// is an associated type of it, `T::A..` or `<T>::A..` (`T` one identifier, no arguments).
fn parameter_projection(ty: &TypePath) -> Option<(&Ident, Path)> {
    match &ty.qself {
        None => Some((projection_head(&ty.path)?, after_head(&ty.path))),
        Some(QSelf {
            ty: head,
            position: 0,
            as_token: None,
            ..
        }) => Some((
            type_name(head)?,
            Path {
                leading_colon: Some(Default::default()),
                segments: ty.path.segments.clone(),
            },
        )),
        _ => None,
    }
}

/// The one trait bound of `param`, inline or in a where predicate, without associated type bindings
/// (`Iterator` for `T: Iterator<Item = u8>`). `None` for none, several, or one under a `for<'a>`
/// binder (on the bound or on its predicate); lifetime bounds and `?Sized` do not count.
fn single_bound(param: &TypeParam, generics: &Generics) -> Option<Path> {
    let predicates = predicates_of(generics)
        .filter_map(|predicate| match predicate {
            WherePredicate::Type(PredicateType {
                lifetimes,
                bounded_ty,
                bounds,
                ..
            }) if type_name(bounded_ty).map_or(false, |name| same_name(name, &param.ident)) => {
                Some(bounds.iter().map(move |bound| (bound, lifetimes.is_some())))
            }
            _ => None,
        })
        .flatten();
    let mut found = None;
    let inline = param.bounds.iter().map(|bound| (bound, false));
    for (bound, binder) in inline.chain(predicates) {
        match bound {
            TypeParamBound::Lifetime(_)
            | TypeParamBound::Trait(TraitBound {
                modifier: TraitBoundModifier::Maybe(_),
                ..
            }) => (),
            TypeParamBound::Trait(bound)
                if found.is_none() && !binder && bound.lifetimes.is_none() =>
            {
                found = Some(bound.path.clone());
            }
            _ => return None,
        }
    }
    let mut path = found?;
    if let Some(last) = path.segments.last_mut() {
        match &mut last.arguments {
            PathArguments::AngleBracketed(args) => {
                args.args = std::mem::take(&mut args.args)
                    .into_iter()
                    .filter(|arg| {
                        !matches!(
                            arg,
                            GenericArgument::AssocType(_)
                                | GenericArgument::AssocConst(_)
                                | GenericArgument::Constraint(_)
                        )
                    })
                    .collect();
                if args.args.is_empty() {
                    last.arguments = PathArguments::None;
                }
            }
            PathArguments::Parenthesized(args) => args.output = ReturnType::Default,
            PathArguments::None => (),
        }
    }
    Some(path)
}

/// Braces everything but a literal or an identifier, or it could parse as a type.
fn normalize_const_arg(expr: &Expr) -> Expr {
    let inner = unwrap_block(expr);
    let is_simple = match inner {
        Expr::Lit(_) => true,
        Expr::Path(ExprPath {
            qself: None, path, ..
        }) => path.get_ident().is_some(),
        Expr::Unary(ExprUnary {
            op: UnOp::Neg(_),
            expr,
            ..
        }) => matches!(expr.as_ref(), Expr::Lit(_)),
        _ => false,
    };
    if is_simple {
        inner.clone()
    } else {
        parse_quote!({ #inner })
    }
}

fn unwrap_block(expr: &Expr) -> &Expr {
    match expr {
        Expr::Block(ExprBlock {
            attrs,
            label: None,
            block,
        }) if attrs.is_empty() && block.stmts.len() == 1 => match &block.stmts[0] {
            Stmt::Expr(inner, None) => unwrap_block(inner),
            _ => expr,
        },
        _ => expr,
    }
}

/// The fold that writes the arguments of a [`Substitute`]: into the items of a copy, and, in
/// [`complete_params()`], into the default of a parameter with the arguments before it.
struct ParamFold<'s> {
    args: &'s Substitute,
    /// The lifetimes that the copy of a signature binds, if the arguments add lifetimes to its inputs.
    names: FreshLifetimes,
    /// The first associated type that could not be written through a bound.
    error: Option<DigitProjectionError>,
}

impl ParamFold<'_> {
    fn type_of(&self, name: &Ident) -> Option<&Type> {
        match self.args.others.get(&name.unraw()) {
            Some(GenericArgument::Type(ty)) => Some(ty),
            _ => None,
        }
    }

    fn type_argument(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::Path(TypePath { qself: None, path }) => self.type_of(path.get_ident()?).cloned(),
            _ => None,
        }
    }

    /// The value that `expr` is the const parameter of, in braces (`expr` and the value may be braced
    /// already: see [`braced_const()`]).
    fn const_value(&self, expr: &Expr) -> Option<Expr> {
        let name = match unwrap_block(expr) {
            Expr::Path(ExprPath {
                qself: None, path, ..
            }) => path.get_ident()?,
            _ => return None,
        };
        match self.args.others.get(&name.unraw())? {
            GenericArgument::Const(value) => Some(braced_const(value)),
            _ => None,
        }
    }
}

impl syn::fold::Fold for ParamFold<'_> {
    // A bare const parameter is parsed as a type argument (`N` in `Foo<N>`), and becomes a const.
    fn fold_generic_argument(&mut self, arg: GenericArgument) -> GenericArgument {
        let name = argument_name(&arg).map(IdentExt::unraw);
        match name.and_then(|name| self.args.others.get(&name)) {
            Some(value) => value.clone(),
            None => syn::fold::fold_generic_argument(self, arg),
        }
    }
    fn fold_type(&mut self, ty: Type) -> Type {
        if let Some(arg) = self.type_argument(&ty) {
            return arg;
        }
        if let Type::Path(path) = &ty {
            if let Some((name, rest)) = parameter_projection(path) {
                let name = name.clone();
                if let Some(value) = self.type_of(&name).cloned() {
                    let bound = self.args.bounds.get(&name.unraw()).cloned();
                    record_bound(self.args.recording.as_ref(), bound.as_ref());
                    return match projected(self, &name, value, rest, bound) {
                        Ok(projected) => projected,
                        // Written for rustc to report; a default fails with the error.
                        Err(ambiguous) => {
                            let written = (*ambiguous).clone();
                            let error = DigitProjectionError::AmbiguousAssociatedType(ambiguous);
                            self.error.get_or_insert(error);
                            written
                        }
                    };
                }
            }
        }
        // An argument may be a trait object with several bounds, which needs parentheses behind a
        // reference or a pointer.
        parenthesize_pointee(syn::fold::fold_type(self, ty))
    }
    fn fold_expr(&mut self, expr: Expr) -> Expr {
        if let Some(value) = self.const_value(&expr) {
            return value;
        }
        // `T::A`: the head of a path is a type in an expression, as `<T>::A` has one.
        if let Expr::Path(ExprPath {
            qself: None, path, ..
        }) = &expr
        {
            if let Some(value) = projection_head(path).and_then(|name| self.type_of(name)) {
                let TypePath { qself, path } =
                    projection(value.clone(), path, |rest| self.fold_path(rest));
                return Expr::Path(ExprPath {
                    attrs: Vec::new(),
                    qself,
                    path,
                });
            }
        }
        syn::fold::fold_expr(self, expr)
    }
    // A statement and an arm that start with a block end at it: a const written as one needs
    // parentheses.
    fn fold_stmt(&mut self, stmt: Stmt) -> Stmt {
        match stmt {
            Stmt::Expr(mut expr, semi) => {
                let had_block = leading_block(&mut expr).is_some();
                let mut expr = self.fold_expr(expr);
                parenthesize_new_leading_block(&mut expr, had_block);
                Stmt::Expr(expr, semi)
            }
            stmt => syn::fold::fold_stmt(self, stmt),
        }
    }
    fn fold_arm(&mut self, mut arm: Arm) -> Arm {
        let had_block = leading_block(&mut arm.body).is_some();
        let mut arm = syn::fold::fold_arm(self, arm);
        parenthesize_new_leading_block(&mut arm.body, had_block);
        arm
    }
    // The binder that it made for a signature is its own name.
    fn fold_lifetime(&mut self, lifetime: Lifetime) -> Lifetime {
        if self.names.made(&lifetime) {
            return lifetime;
        }
        match self.args.lifetimes.get(&lifetime.ident.unraw()) {
            Some(GenericArgument::Lifetime(value)) => value.clone(),
            _ => lifetime,
        }
    }
    // An item (in a block) has its own scope: the parameters are not its (E0401).
    fn fold_item(&mut self, i: Item) -> Item {
        i
    }
    // The elided lifetime of a signature is named where an argument adds lifetimes to its inputs.
    fn fold_type_bare_fn(&mut self, i: TypeBareFn) -> TypeBareFn {
        fold_bare_fn(self, i)
    }
    fn fold_trait_bound(&mut self, i: TraitBound) -> TraitBound {
        fold_bound(self, i)
    }
}

impl Site for ParamFold<'_> {
    fn names(&mut self) -> &mut FreshLifetimes {
        &mut self.names
    }
}

/// `value` in braces, once: a block that holds it alone (`{ M }`) is taken off first, as rustc
/// rejects `{ { M } }` for a generic `M`.
fn braced_const(value: &Expr) -> Expr {
    let value = unwrap_block(value);
    parse_quote!({ #value })
}

/// Writes the arguments of an impl into the items of the copy.
/// [`Referrer::complete_args()`](crate::Referrer::complete_args) returns it.
///
/// Visit an impl or a trait with it: it writes the items, not the header (generics, trait path, self
/// type, supertraits), which declares the generics itself, and not an item nested in a body, which
/// has its own scope. A signature or a type can be visited alone.
///
/// It writes the types and the lifetimes outside types (`&'a self`, `T: 'a`, `where Self: 'a`). It
/// finds a parameter by name and kind (`'T` and `T` are two). `Self` and other names stay. A visited
/// type is written at once, so a written argument is not written again. A const in an expression is
/// braced once (`[u8; { 3 }]`), and a trait object with several bounds is parenthesized behind a
/// reference or a pointer. Where an argument adds lifetimes to the inputs of a signature, its elided
/// output is named: `for<'__tl_s0>` in a function pointer or `Fn(..)`, a lifetime of the function in
/// a signature (`fn m<'__tl_s0>(x: L<'b>, y: &'__tl_s0 u8) -> &'__tl_s0 u8`), unless a receiver has
/// one. A lifetime that a path hides cannot be named.
///
/// `T::A` becomes `<V as Trait>::A` with the one trait bound of `T` (inline or in the where clause);
/// without exactly one bound it is `<V>::A`, which rustc refuses (E0223) unless `V` is a type
/// parameter. It never fails: what does not fit stays, for rustc to report.
///
/// ```
/// # use type_leak::*;
/// # use type_leak::repeater::*;
/// # use syn::*;
/// # use syn::visit_mut::VisitMut;
/// let item: ItemTrait = parse_quote! {
///     trait Tr<'a, K: 'a> { fn keep(&'a self, k: Option<K>) -> &'a K where Self: 'a; }
/// };
/// let mut leaker = Leaker::new();
/// let top_level = leaker.intern_trait(&item);
/// let referrer = leaker.into_referrer();
///
/// // `impl Tr<'static, u8> for Host`: the lifetime outside a type is written too.
/// let given: Vec<GenericArgument> = vec![parse_quote!('static), parse_quote!(u8)];
/// let projection = DigitRepeater::new(parse_quote!(__repeater), 17).projection(1);
/// let mut substitute = referrer
///     .complete_args(top_level, &given, &projection)
///     .unwrap();
/// let mut imp: ItemImpl = parse_quote! {
///     impl Tr<'static, u8> for Host {
///         fn keep(&'a self, k: Option<K>) -> &'a K where Self: 'a { todo!() }
///     }
/// };
/// substitute.visit_item_impl_mut(&mut imp);
/// let expected: ItemImpl = parse_quote! {
///     impl Tr<'static, u8> for Host {
///         fn keep(&'static self, k: Option<u8>) -> &'static u8 where Self: 'static { todo!() }
///     }
/// };
/// assert_eq!(imp, expected);
/// ```
#[derive(Clone, Debug)]
pub struct Substitute {
    /// For `impl Tr<'static, u8> for W` of `trait Tr<'a, K>`: `{ a: 'static }` (names without `r#`).
    lifetimes: Sorted<HashMap<Ident, GenericArgument>>,
    /// For the same impl: `{ K: u8 }`. The consts are here too.
    others: Sorted<HashMap<Ident, GenericArgument>>,
    /// For `trait Tr<T: Iterator<Item = u8>>`: `{ T: Iterator }`.
    bounds: Sorted<HashMap<Ident, Path>>,
    /// What records the bounds that it writes for `T::A`, if the Referrer has errors.
    recording: Option<BoundRecording>,
}

impl Substitute {
    /// The `default` of a parameter written by `fold` with the arguments so far, or the first
    /// associated type in it that could not be written. `names`: what a binder must not take.
    fn default_of<'s, T: Clone>(
        &'s self,
        default: &T,
        names: &FreshLifetimes,
        fold: impl FnOnce(&mut ParamFold<'s>, T) -> T,
    ) -> std::result::Result<T, DigitProjectionError> {
        let mut folder = ParamFold {
            args: self,
            names: names.clone(),
            error: None,
        };
        let value = fold(&mut folder, default.clone());
        folder.error.map_or(Ok(value), Err)
    }

    /// Writes `arg` as one unit. A binder takes no lifetime that `arg` or a value written in it names.
    fn write(&self, arg: &mut GenericArgument) {
        let mut names = FreshLifetimes::default();
        names.reserve(&*arg);
        let named = names_in(&*arg);
        let lifetimes = (self.lifetimes.iter()).map(|(name, value)| (format!("'{}", name), value));
        let others = (self.others.iter()).map(|(name, value)| (name.to_string(), value));
        for (name, value) in lifetimes.chain(others) {
            if named.contains(&name) {
                names.reserve(value);
            }
        }
        let mut folder = ParamFold {
            args: self,
            names,
            error: None,
        };
        *arg = folder.fold_generic_argument(arg.clone());
    }

    fn visit_leading_mut(&mut self, expr: &mut Expr) {
        let had_block = leading_block(expr).is_some();
        self.visit_expr_mut(expr);
        parenthesize_new_leading_block(expr, had_block);
    }
}

impl VisitMut for Substitute {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        let mut arg = GenericArgument::Type(ty.clone());
        self.write(&mut arg);
        // A const for a name that stands alone as a type does not fit: it stays.
        if let GenericArgument::Type(written) = arg {
            *ty = written;
        }
    }

    // A bare const parameter is parsed as a type argument (`N` in `Foo<N>`), and becomes a const.
    fn visit_generic_argument_mut(&mut self, arg: &mut GenericArgument) {
        self.write(arg)
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let mut arg = GenericArgument::Const(expr.clone());
        self.write(&mut arg);
        // A type for a name that is a whole expression does not fit: it stays.
        if let GenericArgument::Const(written) = arg {
            *expr = written;
        }
    }

    fn visit_lifetime_mut(&mut self, lifetime: &mut Lifetime) {
        let mut arg = GenericArgument::Lifetime(lifetime.clone());
        self.write(&mut arg);
        if let GenericArgument::Lifetime(written) = arg {
            *lifetime = written;
        }
    }

    // `&'a self` is `Self` by its form: only its lifetime is written. The type syn keeps for it is
    // not printed, unless it is not `&Self` any more (an answer for `Self` would make it `&'a self:
    // &Host`).
    fn visit_receiver_mut(&mut self, receiver: &mut Receiver) {
        if receiver.colon_token.is_some() {
            return syn::visit_mut::visit_receiver_mut(self, receiver);
        }
        for attr in &mut receiver.attrs {
            self.visit_attribute_mut(attr);
        }
        if let (Some((_, Some(lifetime))), Type::Reference(ty)) =
            (&mut receiver.reference, &mut *receiver.ty)
        {
            self.visit_lifetime_mut(lifetime);
            ty.lifetime = Some(lifetime.clone());
        }
    }

    // The bound `Fn(&U) -> &u8` outside a type has an elided lifetime to name, as the type
    // `dyn Fn(&U) -> &u8` has.
    fn visit_trait_bound_mut(&mut self, bound: &mut TraitBound) {
        let object = Type::TraitObject(TypeTraitObject {
            dyn_token: None,
            bounds: std::iter::once(TypeParamBound::Trait(bound.clone())).collect(),
        });
        let mut arg = GenericArgument::Type(object);
        self.write(&mut arg);
        if let GenericArgument::Type(Type::TraitObject(TypeTraitObject { bounds, .. })) = arg {
            if let Some(TypeParamBound::Trait(written)) = bounds.into_iter().next() {
                *bound = written;
            }
        }
    }

    // The types of a signature are written as one function pointer: where a value adds lifetimes to
    // its inputs, its elided output gets a lifetime of the function.
    fn visit_signature_mut(&mut self, sig: &mut Signature) {
        self.visit_generics_mut(&mut sig.generics);
        for input in sig.inputs.iter_mut() {
            match input {
                FnArg::Receiver(receiver) => self.visit_receiver_mut(receiver),
                FnArg::Typed(arg) => {
                    for attr in &mut arg.attrs {
                        self.visit_attribute_mut(attr);
                    }
                    self.visit_pat_mut(&mut arg.pat);
                }
            }
        }
        if let Some(variadic) = &mut sig.variadic {
            self.visit_variadic_mut(variadic);
        }
        if !write_as_fn_pointer(sig, |ty| self.visit_type_mut(ty)) {
            for input in sig.inputs.iter_mut() {
                if let FnArg::Typed(arg) = input {
                    self.visit_type_mut(&mut arg.ty);
                }
            }
            self.visit_return_type_mut(&mut sig.output);
        }
    }

    fn visit_macro_mut(&mut self, mac: &mut Macro) {
        let mut arg = GenericArgument::Const(Expr::Macro(ExprMacro {
            attrs: Vec::new(),
            mac: mac.clone(),
        }));
        self.write(&mut arg);
        if let GenericArgument::Const(Expr::Macro(ExprMacro { mac: written, .. })) = arg {
            *mac = written;
        }
    }

    fn visit_predicate_type_mut(&mut self, predicate: &mut PredicateType) {
        syn::visit_mut::visit_predicate_type_mut(self, predicate);
        parenthesize_bounded(&mut predicate.bounded_ty);
        merge_binders(predicate);
    }

    fn visit_where_clause_mut(&mut self, clause: &mut WhereClause) {
        syn::visit_mut::visit_where_clause_mut(self, clause);
        parenthesize_leading_qualified_path(clause);
    }

    // The header declares the generics itself: only the items are written.
    fn visit_item_impl_mut(&mut self, imp: &mut ItemImpl) {
        for item in &mut imp.items {
            self.visit_impl_item_mut(item);
        }
    }

    fn visit_item_trait_mut(&mut self, item: &mut ItemTrait) {
        for item in &mut item.items {
            self.visit_trait_item_mut(item);
        }
    }

    // An item in a body has its own scope: the generics of the impl are not its (E0401). A
    // statement that starts with a block ends at it: a const written as one needs parentheses.
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Item(_) => (),
            Stmt::Expr(expr, _) => self.visit_leading_mut(expr),
            _ => syn::visit_mut::visit_stmt_mut(self, stmt),
        }
    }
}

fn argument_name(arg: &GenericArgument) -> Option<&Ident> {
    match arg {
        GenericArgument::Type(Type::Path(TypePath { qself: None, path })) => path.get_ident(),
        GenericArgument::Const(Expr::Path(ExprPath {
            attrs,
            qself: None,
            path,
        })) if attrs.is_empty() => path.get_ident(),
        _ => None,
    }
}

/// The first block on the leftmost path of `expr`, if `expr` goes on from it (`{ 3 }` in `{ 3 } * 2`
/// and in `{ 3 }.f()`).
fn leading_block(expr: &mut Expr) -> Option<&mut Expr> {
    let operand = match expr {
        Expr::Binary(ExprBinary { left: operand, .. })
        | Expr::Assign(ExprAssign { left: operand, .. })
        | Expr::Cast(ExprCast { expr: operand, .. })
        | Expr::Index(ExprIndex { expr: operand, .. })
        | Expr::Try(ExprTry { expr: operand, .. })
        | Expr::Call(ExprCall { func: operand, .. })
        | Expr::Field(ExprField { base: operand, .. })
        | Expr::Await(ExprAwait { base: operand, .. })
        | Expr::MethodCall(ExprMethodCall {
            receiver: operand, ..
        })
        | Expr::Range(ExprRange {
            start: Some(operand),
            ..
        }) => &mut **operand,
        _ => return None,
    };
    if matches!(operand, Expr::Block(_)) {
        Some(operand)
    } else {
        leading_block(operand)
    }
}

/// Writes the leading block of `expr` in parentheses (`({ 3 }) * 2`), unless it had one before the
/// substitution: a block that the substitution wrote.
fn parenthesize_new_leading_block(expr: &mut Expr, had_block: bool) {
    if had_block {
        return;
    }
    if let Some(block) = leading_block(expr) {
        let inner = std::mem::replace(block, Expr::Verbatim(TokenStream::new()));
        *block = Expr::Paren(ExprParen {
            attrs: Vec::new(),
            paren_token: Default::default(),
            expr: Box::new(inner),
        });
    }
}
