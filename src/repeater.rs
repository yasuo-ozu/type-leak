//! The Repeater module that crate A writes, and the projection of each Leaker through it.

use crate::context::{Context, SelfRequirement};
use crate::referrer::EntryId;
#[cfg(doc)]
use crate::referrer::Referrer;
use crate::util::{
    has_lifetime_bound, ident_name, is_named, names_in, parenthesize_leading_qualified_path,
    reference, same_lifetime, same_name, tidy, unwrap_type_group, ReplaceSelf,
};
use proc_macro2::{Literal, Span, TokenStream};
use syn::fold::Fold;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::*;
use template_quote::{quote, quote_spanned, ToTokens};

/// Const parameter types with a slot, in slot order. `usize` uses `[(); N]`, and `u128` uses `KEY`.
const REPEATER_SLOTS: &[(&str, &str, &str)] = &[
    ("bool", "BOOL", "false"),
    ("char", "CHAR", "'\\0'"),
    ("u8", "U8", "0"),
    ("u16", "U16", "0"),
    ("u32", "U32", "0"),
    ("u64", "U64", "0"),
    ("i8", "I8", "0"),
    ("i16", "I16", "0"),
    ("i32", "I32", "0"),
    ("i64", "I64", "0"),
    ("i128", "I128", "0"),
    ("isize", "ISIZE", "0"),
];

/// A primitive that can type a const parameter, so it is context-free.
pub(crate) fn is_const_param_ty(ty: &Type) -> bool {
    const_param_primitive(ty).is_some()
}

/// The primitive type that `ty` names if a const parameter can have it on stable Rust: one with a
/// slot, `usize` or `u128`.
fn const_param_primitive(ty: &Type) -> Option<&'static str> {
    match unwrap_type_group(ty) {
        Type::Path(TypePath { qself: None, path }) => {
            if path.segments.iter().any(|seg| !seg.arguments.is_none()) {
                return None;
            }
            let segs: Vec<_> = path
                .segments
                .iter()
                .map(|seg| ident_name(&seg.ident))
                .collect();
            let name = match (path.leading_colon.is_some(), segs.as_slice()) {
                (false, [s]) => s,
                (_, [c, p, s]) if (c == "core" || c == "std") && p == "primitive" => s,
                _ => return None,
            };
            let slots = REPEATER_SLOTS.iter().map(|(prim, _, _)| *prim);
            ["usize", "u128"]
                .iter()
                .copied()
                .chain(slots)
                .find(|prim| *prim == name.as_str())
        }
        _ => None,
    }
}

fn repeater_trait(class: usize) -> Ident {
    Ident::new(&format!("Repeater{}", class), Span::call_site())
}

/// The two ends of a path through a Repeater: the type that a copy writes for an entry, and the
/// impl of crate A that the type resolves to. [`Repeater::projection()`] gives it;
/// [`DigitProjection`] is the one of this crate.
///
/// [`Referrer::visitor()`] and [`Referrer::complete_args()`] call
/// [`type_of()`](Projection::type_of) for each entry they write, and [`Referrer::repeater_impls()`]
/// calls [`impl_of()`](Projection::impl_of) for each entry. The type that `type_of()` writes in
/// crate B must resolve to the `Type` of the impl that `impl_of()` writes in crate A. A Referrer
/// with no entries calls neither, so a macro without a Repeater module can pass its own type.
pub trait Projection {
    /// What [`type_of()`](Projection::type_of) returns when it cannot write an entry.
    /// [`Referrer::complete_args()`] returns it too.
    type Error;

    /// Returns the type that stands for `entry` in a copy, where `Self` is `self_ty`. `context` is
    /// the [`Context`] of the entry. On an error, the visitor leaves the entry as written.
    fn type_of(
        &self,
        self_ty: &Type,
        context: &Context,
        entry: EntryId,
    ) -> std::result::Result<Type, Self::Error>;

    /// Returns the Repeater impl of `entry`, whose type is `ty` and whose context is `context`.
    fn impl_of(&self, entry: EntryId, ty: &Type, context: &Context) -> ItemImpl;
}

/// A Repeater module: what crate A writes once, and the [`Projection`] of each Leaker through it.
/// [`DigitRepeater`] is the one of this crate.
pub trait Repeater {
    /// The projection of one Leaker through the module.
    type Projection: Projection;

    /// Returns the module that crate A writes once.
    ///
    /// # Errors
    ///
    /// If crate A cannot write the module at its path. The macro of crate A reports the error.
    fn define(&self) -> Result<Item>;

    /// Returns the projection of the Leaker `id` through the module, in the crate whose path it
    /// holds. Both crates must give the same `id`, and each Leaker of crate A its own.
    fn projection(&self, id: u64) -> Self::Projection;
}

/// The Repeater module of this crate, at a path: `M` traits, `Repeater0` .. `Repeater{M-1}`. The
/// impl of an entry is in the trait `Repeater{KEY % M}`, where `KEY` is its
/// [key](DigitProjection::key).
///
/// Give each crate the path as it names the module: `crate::__repeater` in crate A (a
/// `macro_rules!` may give `$crate::__repeater`), `::a::__repeater` in crate B. The module can be
/// anywhere in crate A that crate B can reach by the path (each module on the way must be `pub`).
/// Both crates must give the same `M`. Any `M` of 1 or more works; an odd `M`, such as 17, compiles
/// fastest for a crate with many entries that need `Self`.
///
/// ```
/// # use type_leak::*;
/// # use type_leak::repeater::*;
/// # use syn::*;
/// // In crate a: `pub mod detail { <the module> }`.
/// let repeater = DigitRepeater::new(parse_quote!(crate::detail::__repeater), 17);
/// let module = match repeater.define().unwrap() { Item::Mod(m) => m, _ => panic!() };
/// assert_eq!(module.ident, "__repeater");
/// let items = module.content.unwrap().1;
/// // 17 traits, then a check of the path.
/// assert_eq!(items.len(), 17 + 1);
/// assert!(matches!(&items[16], Item::Trait(t) if t.ident == "Repeater16"));
/// ```
#[derive(Clone, Debug)]
pub struct DigitRepeater {
    path: Path,
    m: usize,
}

impl DigitRepeater {
    /// Returns the module at `path` with `m` traits.
    ///
    /// # Panics
    ///
    /// If [`try_new()`](DigitRepeater::try_new) returns an error.
    #[must_use]
    pub fn new(path: Path, m: usize) -> Self {
        Self::try_new(path, m).unwrap_or_else(|error| panic!("{}", error))
    }

    /// Returns the module at `path` with `m` traits.
    ///
    /// # Errors
    ///
    /// If a name of `path` has arguments (`crate::__repeater<u8>`; an empty `<>` is accepted and
    /// dropped), or `m` is 0. The error is at `path`.
    pub fn try_new(mut path: Path, m: usize) -> Result<Self> {
        if path
            .segments
            .iter()
            .any(|segment| has_arguments(&segment.arguments))
        {
            return Err(Error::new_spanned(
                &path,
                format!(
                    "the path of the Repeater module has no arguments: `{}`",
                    tidy(&path.to_token_stream())
                ),
            ));
        }
        if m == 0 {
            return Err(Error::new_spanned(
                &path,
                "the Repeater module has at least one trait: `M` is 0",
            ));
        }
        for segment in &mut path.segments {
            segment.arguments = PathArguments::None;
        }
        Ok(Self { path, m })
    }
}

impl Repeater for DigitRepeater {
    type Projection = DigitProjection;

    /// Returns `#[doc(hidden)] pub mod NAME { .. }`, where `NAME` is the last name of the path: the
    /// traits, then a private module that checks that the path names this module (if not, rustc
    /// reports E0433 or E0308 at its last name).
    ///
    /// Write it once, in crate A, the crate that defines the item and has the impls. Do not put it
    /// in the proc-macro crate: the impls are for `()` or for any type, which Rust allows only for a
    /// local trait.
    ///
    /// Each trait is `pub trait Repeater{N}<T: ?Sized, const KEY: u128, ..slots> { type Type: ?Sized;
    /// }`. `T` holds the generics of an entry, and `KEY` is [`DigitProjection::key()`]. The other
    /// parameters are const slots with defaults, one for each primitive type except `usize` and
    /// `u128` (`BOOL`, `CHAR`, `U8`, .., `ISIZE`): they carry the const generics of their types
    /// (through `Repeater0`). A `usize` is `[(); N]` in `T`, and a `u128` uses the `KEY` slot. The
    /// defaults need Rust 1.59. `type-leak` itself supports 1.56: there, remove the slots, and only
    /// the const generics of the types `usize` and `u128` work.
    ///
    /// # Errors
    ///
    /// If the path has a leading `::`, does not start with `crate` or `$crate`, or is only `crate`.
    /// The error is at the path.
    fn define(&self) -> Result<Item> {
        let module = &check_definition_path(&self.path)?.ident;
        let slots: Vec<GenericParam> = REPEATER_SLOTS
            .iter()
            .map(|(ty, name, default)| -> GenericParam {
                let ty = Ident::new(ty, Span::call_site());
                let name = Ident::new(name, Span::call_site());
                let default: Expr = parse_str(default).unwrap();
                parse_quote!(const #name: ::core::primitive::#ty = #default)
            })
            .collect();
        let traits = (0..self.m).map(|class| -> ItemTrait {
            let ident = repeater_trait(class);
            parse_quote! {
                pub trait #ident<
                    T: ?::core::marker::Sized,
                    const KEY: ::core::primitive::u128,
                    #(#slots),*
                > {
                    type Type: ?::core::marker::Sized;
                }
            }
        });
        let check = module_check(&self.path);
        Ok(Item::Mod(parse_quote! {
            #[doc(hidden)]
            pub mod #module {
                #(#traits)*
                #check
            }
        }))
    }

    fn projection(&self, id: u64) -> DigitProjection {
        DigitProjection {
            path: self.path.clone(),
            m: self.m,
            id,
        }
    }
}

/// The [`Projection`] of one Leaker through a [`DigitRepeater`]
/// ([`projection()`](Repeater::projection)): the module's path, its `M` and the Leaker's id.
///
/// The macro of crate A gives it to [`Referrer::repeater_impls()`]. The macro of crate B gives it to
/// [`Referrer::visitor()`] and [`Referrer::complete_args()`]. Both must use the same id and `M`.
///
/// It is also [`ToTokens`] and [`Parse`]: `PATH ID M`. A `macro_rules!` of crate A cannot use
/// `ToTokens` (a proc macro cannot write `$crate`, and `crate::..` would name crate B there): it
/// writes `$crate::__repeater ID M` by hand, and crate B reads it with `Parse`.
///
/// ```
/// # use type_leak::*;
/// # use type_leak::repeater::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self) -> Rel; }));
/// let referrer = leaker.into_referrer();
/// let (entry, _, context) = referrer.iter().next().unwrap();
///
/// // Crate A writes one impl for each entry, in `Repeater{KEY % 17}`...
/// let projection = DigitRepeater::new(parse_quote!(crate::__repeater), 17).projection(7);
/// let impls = referrer.repeater_impls(&projection);
/// let key = projection.key(entry);
/// assert_eq!(key % 17, 7);
/// assert_eq!(impls[0], parse_quote! {
///     #[doc(hidden)]
///     #[allow(deprecated, unknown_lints, non_local_definitions)]
///     impl crate::__repeater::Repeater7<(), #key> for () {
///         type Type = Rel;
///     }
/// });
///
/// // ...and crate B the path to its `Type`.
/// let projection = DigitRepeater::new(parse_quote!(::a::__repeater), 17).projection(7);
/// let written = projection.type_of(&parse_quote!(Self), context, entry).unwrap();
/// assert_eq!(written, parse_quote!(<() as ::a::__repeater::Repeater7<(), #key>>::Type));
/// ```
#[derive(Clone, Debug)]
pub struct DigitProjection {
    path: Path,
    m: usize,
    id: u64,
}

impl DigitProjection {
    /// Returns the `KEY` argument of the Repeater for `entry`: the Leaker's id in the high 64 bits
    /// and the [index](EntryId::index) of `entry` in the low 64 bits.
    #[must_use]
    pub fn key(&self, entry: EntryId) -> u128 {
        (u128::from(self.id) << 64) | entry.index() as u128
    }

    /// The path of the trait `Repeater{class}` of the module.
    fn trait_path(&self, class: usize) -> Path {
        let mut path = self.path.clone();
        path.segments.push(PathSegment::from(repeater_trait(class)));
        path
    }

    /// The trait of the impl of `entry`, `Repeater{KEY % M}`, with its arguments `<ARGS, KEY>`.
    fn trait_of(&self, entry: EntryId, args: Vec<Type>) -> Path {
        let key = self.key(entry);
        let mut path = self.trait_path((key % self.m as u128) as usize);
        let args = Type::Tuple(TypeTuple {
            paren_token: Default::default(),
            elems: with_trailing_comma(args),
        });
        if let Some(last) = path.segments.last_mut() {
            last.arguments = PathArguments::AngleBracketed(parse_quote!(<#args, #key>));
        }
        path
    }
}

impl Projection for DigitProjection {
    type Error = DigitProjectionError;

    /// Returns `<HOST as PATH::Repeater{N}<(ARGS), KEY>>::Type`, with `N` = `KEY % M`.
    ///
    /// - `self_ty` is what `Self` means in the copy: `Self` in an impl, or a host type.
    /// - `HOST` is `self_ty` for an entry that needs `Self` (its type or its context names it), else
    ///   `()`. It is `()` for an entry of a `pub` item's own `Self` too ([`SelfRequirement::Public`]):
    ///   its impl names the item's type.
    /// - `KEY` is [`key(entry)`](DigitProjection::key).
    /// - `ARGS` are the generics of the context, each by its own name: `'a` is `&'a ()`, and `T` is
    ///   `T` (`*const T` if `T: ?Sized`). A `usize` const `N` is `[(); N]`, a const of another
    ///   primitive type the type of its slot (`*const dyn PATH::Repeater0<(), 0, .., B, Type = ()>`).
    ///   Each bound `T: 'a`, `'b: 'a` or `Self: 'a` adds `&'a T`, `&'a &'b ()` or `&'a HOST`. For
    ///   [`SelfRequirement::Public`], `Self: 'a` adds `&'a (..)` of the lifetime and type arguments
    ///   of the item's type (`&'a (&'b (), T,)` for `S<'b, T>`), and each outlives bound that rustc
    ///   infers for the type (`T: 'b` for a field `&'b T`) adds `&'b T` or `&'b &'c ()`.
    ///
    /// [`Referrer::visitor()`] gives the type the location of the type that it replaces, so an error
    /// of rustc there points at that type. At a use site, [`Substitute`](crate::Substitute) writes
    /// the arguments of the site into `HOST` and `ARGS`.
    ///
    /// # Errors
    ///
    /// - [`DigitProjectionError::UnsupportedConstType`]: the type of a const parameter of `context`
    ///   is not a primitive type. No entry of a [`Referrer`] has such a context
    ///   ([`Reason::ConstWithoutSlot`](crate::Reason::ConstWithoutSlot)): only a changed copy can.
    /// - [`DigitProjectionError::UnboundedTraitObject`]: `self_ty` is a trait object with no
    ///   lifetime bound (`dyn Tr`), and the entry needs `Self: 'a`.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use type_leak::repeater::*;
    /// # use syn::*;
    /// let mut leaker = Leaker::new();
    /// leaker.intern_trait(&parse_quote! {
    ///     trait Tr<T, const N: usize> { fn f(&self) -> Wrap<T, N>; fn g(&self) -> Rel<Self>; }
    /// });
    /// let referrer = leaker.into_referrer();
    /// let projection = DigitRepeater::new(parse_quote!(::a::__repeater), 2).projection(42);
    /// let mut entries = referrer.iter();
    ///
    /// // `Wrap<T, N>` does not need `Self`: the host is `()`. `N` is `[(); N]`.
    /// let (entry, _, context) = entries.next().unwrap();
    /// let ty = projection.type_of(&parse_quote!(Self), context, entry).unwrap();
    /// let key = projection.key(entry);
    /// assert_eq!(ty, parse_quote! {
    ///     <() as ::a::__repeater::Repeater0<(T, [(); N]), #key>>::Type
    /// });
    ///
    /// // `Rel<Self>` does: the host is `Self`. `Self: Tr<T, N>` names `T` and `N`.
    /// let (entry, _, context) = entries.next().unwrap();
    /// let ty = projection.type_of(&parse_quote!(Self), context, entry).unwrap();
    /// let key = projection.key(entry);
    /// assert_eq!(ty, parse_quote! {
    ///     <Self as ::a::__repeater::Repeater1<(T, [(); N]), #key>>::Type
    /// });
    /// ```
    fn type_of(
        &self,
        self_ty: &Type,
        context: &Context,
        entry: EntryId,
    ) -> std::result::Result<Type, DigitProjectionError> {
        // The impl of an entry that needs `Self` is for what `Self` is in the copy, the others
        // (and those of a `pub` item's own `Self`) for `()`: see `impl_of()`.
        let host = if context.needs_host() {
            self_ty.clone()
        } else {
            parse_quote!(())
        };
        let args = encode_entry_args(&context.generics, context, &host, &self.trait_path(0))?;
        let mut path = self.trait_of(entry, args);
        let position = path.segments.len();
        path.segments
            .push(PathSegment::from(Ident::new("Type", Span::call_site())));
        Ok(Type::Path(TypePath {
            qself: Some(QSelf {
                lt_token: Default::default(),
                ty: Box::new(host),
                position,
                as_token: Some(Default::default()),
                gt_token: Default::default(),
            }),
            path,
        }))
    }

    /// Returns `impl GENERICS PATH::Repeater{N}<(ARGS), KEY> for HOST { type Type = ty; }`, with
    /// `N` = `KEY % M`, `#[doc(hidden)]` and
    /// `#[allow(deprecated, unknown_lints, non_local_definitions)]`: a leaked type may be
    /// deprecated, and the impl may stand in a function body.
    ///
    /// - `GENERICS` are those of `context` without the bounds that `ARGS` encode: lifetimes first,
    ///   then types (the parameter for `Self`, if any, last), then consts, as rustc before 1.59
    ///   wants.
    /// - `HOST` is the host of [`type_of()`](Projection::type_of): `()` for the host `()`; the
    ///   item's type for [`SelfRequirement::Type`]; else a parameter `__S` (`__S0`, .. if the name
    ///   is taken), bounded by the trait of a [`SelfRequirement::Bound`].
    /// - `ARGS` are those of `type_of()`, with `HOST` for `Self` (for [`SelfRequirement::Public`],
    ///   the item's type, which is `Self` in `ty` and `GENERICS` too). `KEY` is
    ///   [`key(entry)`](DigitProjection::key).
    /// - `type Type = ..;` is at the place of `ty`, so an error of rustc there (E0446, a bound)
    ///   points at `ty`.
    fn impl_of(&self, entry: EntryId, ty: &Type, context: &Context) -> ItemImpl {
        // The type the impl is for, `Self` as the impl writes it, and the parameter to declare with
        // its bound. An entry whose host is `()` (`type_of()` decides it the same way)
        // has an impl for `()` and no parameter; `Self` is then the item's type if it is `pub`.
        let (self_ty, self_in_impl, param): (Type, Type, Option<(Ident, Option<&Path>)>) =
            match context.self_ty.as_ref() {
                requirement if !context.needs_host() => {
                    let unit: Type = parse_quote!(());
                    let self_in_impl = match requirement {
                        Some(SelfRequirement::Public(item)) => item.clone(),
                        _ => unit.clone(),
                    };
                    (unit, self_in_impl, None)
                }
                // The impl of a struct, an enum or a union declares no parameter.
                Some(SelfRequirement::Type(item)) => (item.clone(), parse_quote!(Self), None),
                requirement => {
                    let ident = self_param(
                        ty,
                        context,
                        &Ident::new("__S", Span::call_site()),
                        &self.path,
                    );
                    // Any type that the bounds hold for (`SelfRequirement::Any`), or any type at
                    // all: the parameter has no bound of its own.
                    let bound = match requirement {
                        Some(SelfRequirement::Bound(path)) => Some(path),
                        _ => None,
                    };
                    (
                        parse_quote!(#ident),
                        parse_quote!(#ident),
                        Some((ident, bound)),
                    )
                }
            };
        // The implementor is a parameter, where `Self` of the trait is not available: the type and
        // the generics of the context have `self_in_impl` for it before the bounds are encoded.
        let (ty, generics) = match context.self_ty.as_ref() {
            Some(SelfRequirement::Bound(_) | SelfRequirement::Any | SelfRequirement::Public(_)) => {
                let mut replace = ReplaceSelf {
                    self_ty: &self_in_impl,
                };
                let ty = replace.fold_type(ty.clone());
                (ty, replace.fold_generics(context.generics.clone()))
            }
            _ => (ty.clone(), context.generics.clone()),
        };
        // `Self: 'a` names no trait object here, and no context of an entry has a const without
        // a slot: the analysis leaves such a type unleaked, and the parser refuses one.
        let elems = encode_entry_args(&generics, context, &self_in_impl, &self.trait_path(0))
            .expect(
                "the impl of an entry has no trait object for `Self` and a slot for each const",
            );
        let mut declared = without_encoded_bounds(&generics);
        if let Some((ident, bound)) = param {
            // The parameter of `SelfRequirement::Any` is `Sized` where the bounds need it
            // (`(Self, u8)`, `Vec<Self>`). Else it is `?Sized`: rustc before 1.70 cannot prove
            // `S<T>: Sized` for a struct whose last field goes through an impl that needs
            // `__S: Sized` (E0275).
            let sized = matches!(context.self_ty, Some(SelfRequirement::Any))
                && needs_sized(&declared, &ty, &ident);
            let declaration = match (bound, sized) {
                (Some(path), _) => parse_quote!(#ident: ?::core::marker::Sized + #path),
                (None, true) => parse_quote!(#ident),
                (None, false) => parse_quote!(#ident: ?::core::marker::Sized),
            };
            // Before the first const: rustc before 1.59 wants the types before the consts.
            let at = declared
                .params
                .iter()
                .position(|param| matches!(param, GenericParam::Const(_)))
                .unwrap_or(declared.params.len());
            declared.params.insert(at, declaration);
            // The generics of an entry with none have no angle brackets, which `Generics` compares.
            declared.lt_token.get_or_insert_with(Default::default);
            declared.gt_token.get_or_insert_with(Default::default);
        }
        // rustc reads a first predicate on `<__S>::A` as generics of the `where`.
        if let Some(clause) = &mut declared.where_clause {
            parenthesize_leading_qualified_path(clause);
        }
        let path = self.trait_of(entry, elems);
        ItemImpl {
            attrs: vec![
                parse_quote!(#[doc(hidden)]),
                parse_quote!(#[allow(deprecated, unknown_lints, non_local_definitions)]),
            ],
            defaultness: None,
            unsafety: None,
            impl_token: Default::default(),
            generics: declared,
            trait_: Some((None, path, Default::default())),
            self_ty: Box::new(self_ty),
            brace_token: Default::default(),
            items: vec![ImplItem::Type(located_type_item(ty))],
        }
    }
}

/// An error of writing a path through the Repeater, or the arguments of an impl. It is the
/// [`Error`](Projection::Error) of [`DigitProjection`], and
/// [`substitute_args()`](crate::substitute_args) returns it. `syn::Error::from()` puts it at the
/// tokens that it holds.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum DigitProjectionError {
    /// The type of a const parameter is not a primitive type (`const N: MyAlias`): an alias is refused
    /// too, as its const slot is unknown. Only a [`Context`] that no [`Referrer`] gave
    /// can have one: the analysis reports [`Reason::ConstWithoutSlot`](crate::Reason::ConstWithoutSlot)
    /// instead.
    UnsupportedConstType(Box<Type>),
    /// An argument does not fit: one too many, a const for a type parameter, or a value of
    /// [`substitute_args()`](crate::substitute_args) that does not fit the place of its name.
    UnexpectedArgument(Box<GenericArgument>),
    /// A parameter has no argument and no default.
    MissingArgument(Box<GenericParam>),
    /// `Self` is a trait object with no lifetime bound (`dyn Tr`), and an entry needs `Self: 'a`.
    /// Write a bound: `dyn Tr + 'static`. [`Visitor::with_self()`](crate::Visitor::with_self) does
    /// that itself.
    UnboundedTraitObject(Box<Type>),
    /// `T::A`, where the argument of `T` is not one identifier (`T` is `IntoIter<u8>`): rustc reads
    /// `<IntoIter<u8>>::Item` only for a type parameter (E0223), and needs the trait
    /// (`<IntoIter<u8> as Iterator>::Item`).
    /// [`Referrer::complete_args()`](crate::Referrer::complete_args) writes that in a default from the
    /// one trait bound of `T`, and fails without one. [`substitute_args()`](crate::substitute_args)
    /// knows no bounds, so it fails: write `<T as Iterator>::Item` in the copy. The type is the path
    /// that would be written.
    AmbiguousAssociatedType(Box<Type>),
}

impl std::fmt::Display for DigitProjectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DigitProjectionError::UnsupportedConstType(ty) => {
                write!(f, "unsupported type of const parameter: `{}`", tidy(&quote!(#ty)))
            }
            DigitProjectionError::UnexpectedArgument(arg) => {
                write!(f, "unexpected generic argument: `{}`", tidy(&quote!(#arg)))
            }
            DigitProjectionError::MissingArgument(param) => {
                write!(f, "missing generic argument for `{}`", tidy(&quote!(#param)))
            }
            DigitProjectionError::UnboundedTraitObject(ty) => write!(
                f,
                "the trait object `{}` has no lifetime bound, which defaults to different lifetimes \
                 in the encoding of a type with a lifetime bound; write it (e.g. `+ 'static`)",
                tidy(&quote!(#ty))
            ),
            DigitProjectionError::AmbiguousAssociatedType(ty) => write!(
                f,
                "the associated type `{}` needs its trait: rustc resolves `<Type>::Item` only for a \
                 type parameter; write `<Type as Trait>::Item`",
                tidy(&quote!(#ty))
            ),
        }
    }
}

impl std::error::Error for DigitProjectionError {}

impl DigitProjectionError {
    /// Returns the span of the parameter, argument or type that the error holds.
    pub fn span(&self) -> Span {
        match self {
            DigitProjectionError::UnsupportedConstType(ty)
            | DigitProjectionError::UnboundedTraitObject(ty)
            | DigitProjectionError::AmbiguousAssociatedType(ty) => ty.span(),
            DigitProjectionError::UnexpectedArgument(arg) => arg.span(),
            DigitProjectionError::MissingArgument(param) => param.span(),
        }
    }
}

impl From<DigitProjectionError> for syn::Error {
    fn from(err: DigitProjectionError) -> Self {
        syn::Error::new(err.span(), err)
    }
}

/// Writes `PATH ID M` (`crate::detail::__repeater 7u64 17usize`: the path, the id as a `u64`
/// literal, then `M` as a `usize` literal). Other tokens may follow: [`Parse`] reads no more.
impl ToTokens for DigitProjection {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        self.path.to_tokens(tokens);
        Literal::u64_suffixed(self.id).to_tokens(tokens);
        Literal::usize_suffixed(self.m).to_tokens(tokens);
    }
}

/// Reads what [`ToTokens`] writes. The path is checked by [`DigitRepeater::try_new()`]. The id is a
/// `u64` literal, with the suffix `u64` or none, and `M` a `usize` literal of 1 or more, with the
/// suffix `usize` or none.
impl Parse for DigitProjection {
    fn parse(input: ParseStream) -> Result<Self> {
        let path: Path = input.parse()?;
        let id: LitInt = input.parse()?;
        let id = match id.base10_parse() {
            Ok(value) if matches!(id.suffix(), "" | "u64") => value,
            _ => return Err(Error::new(id.span(), "the id is a `u64`")),
        };
        let m: LitInt = input.parse()?;
        let m = match m.base10_parse() {
            Ok(value) if value > 0 && matches!(m.suffix(), "" | "usize") => value,
            _ => {
                return Err(Error::new(
                    m.span(),
                    "the number of traits is a `usize` of 1 or more",
                ))
            }
        };
        Ok(DigitRepeater::try_new(path, m)?.projection(id))
    }
}

/// A private module that compiles only if `path` is the module it stands in: a function from a
/// trait object of this module to the same trait at `path`, which needs no lint allowed. No module
/// there is E0433, another Repeater module E0308, both at the last name of `path`.
fn module_check(path: &Path) -> ItemMod {
    let at = path
        .segments
        .last()
        .expect("a path has a name")
        .ident
        .span();
    parse2(quote_spanned! {at =>
        mod __type_leak_check {
            const _: fn(
                &dyn super::Repeater0<(), 0, Type = ()>,
            ) -> &dyn #path::Repeater0<(), 0, Type = ()> = |x| x;
        }
    })
    .expect("an item")
}

/// Whether `arguments` has arguments: an empty `<>` has none.
fn has_arguments(arguments: &PathArguments) -> bool {
    match arguments {
        PathArguments::None => false,
        PathArguments::AngleBracketed(arguments) => !arguments.args.is_empty(),
        PathArguments::Parenthesized(_) => true,
    }
}

/// Errors unless `path` is the path of a Repeater module in crate A, as `define()` takes it: `crate`
/// or `$crate`, then the names of the modules, the last one the module's own, no leading `::`.
/// Returns the last segment, which names the module.
fn check_definition_path(path: &Path) -> Result<&PathSegment> {
    let refuse = |text: &str| {
        let shown = tidy(&path.to_token_stream());
        Err(Error::new_spanned(
            path,
            format!("the path of the Repeater module {}: `{}`", text, shown),
        ))
    };
    if path.leading_colon.is_some() {
        return refuse("has no leading `::`");
    }
    match path.segments.first() {
        Some(first) if first.ident == "crate" || first.ident == "$crate" => (),
        _ => return refuse("starts with `crate` or `$crate`"),
    }
    if path.segments.len() < 2 {
        return refuse("ends with the name of the module");
    }
    Ok(path.segments.last().expect("a path has a name"))
}

/// Encodes the const parameter `value` of type `ty`: `[(); N]` for a `usize`, else the type that
/// holds it in a slot of `slot_trait` (`Repeater0`), which crate A and crate B write alike. Fails
/// with [`DigitProjectionError::UnsupportedConstType`] for a type that is no primitive, an alias
/// too.
pub(crate) fn slot_const(
    slot_trait: &Path,
    value: &Ident,
    ty: &Type,
) -> std::result::Result<Type, DigitProjectionError> {
    let prim = const_param_primitive(ty)
        .ok_or_else(|| DigitProjectionError::UnsupportedConstType(Box::new(ty.clone())))?;
    if prim == "usize" {
        return Ok(parse_quote!([(); #value]));
    }
    if prim == "u128" {
        return Ok(parse_quote!(*const dyn #slot_trait<(), #value, Type = ()>));
    }
    let position = REPEATER_SLOTS
        .iter()
        .position(|(ty, _, _)| *ty == prim)
        .expect("a primitive type with a slot");
    let defaults = REPEATER_SLOTS[..position]
        .iter()
        .map(|(_, _, default)| -> Expr { parse_str(default).unwrap() });
    Ok(parse_quote!(*const dyn #slot_trait<(), 0, #(#defaults,)* #value, Type = ()>))
}

/// The item `type Type = #ty;` of a Repeater impl, with `type`, `Type`, `=` and `;` at the place of
/// `ty`, so that an error of rustc at the item (E0446, an unmet bound) points at `ty`.
fn located_type_item(ty: Type) -> ImplItemType {
    let place = ty.span();
    let mut item: ImplItemType = parse_quote!(type Type = #ty;);
    item.type_token.span = item.type_token.span.located_at(place);
    item.ident.set_span(item.ident.span().located_at(place));
    item.eq_token.spans = item.eq_token.spans.map(|span| span.located_at(place));
    item.semi_token.spans = item.semi_token.spans.map(|span| span.located_at(place));
    item
}

/// The parameter that stands for `Self` in the impl of an entry of the type `ty` and the context
/// `context`: `ident`, unless the type, the generics, the bound or the start of the module path
/// `repeater` use that name (E0403), else the first of `ident0`, `ident1`, .. that they do not.
fn self_param(ty: &Type, context: &Context, ident: &Ident, repeater: &Path) -> Ident {
    let generics = &context.generics;
    let where_clause = &generics.where_clause;
    let bound = match &context.self_ty {
        Some(SelfRequirement::Bound(path)) => Some(path),
        _ => None,
    };
    // Every identifier counts, those of the tokens of a macro too. A lifetime has its own
    // names, as `'__S`.
    let mut used = names_in(quote!(#ty #generics #where_clause #bound));
    // The parameter hides a module that the path of the Repeater module starts with. A path that
    // starts with `::` names a crate, which a parameter does not hide.
    if repeater.leading_colon.is_none() {
        used.extend(
            repeater
                .segments
                .first()
                .map(|first| ident_name(&first.ident)),
        );
    }
    let base = ident_name(ident);
    if !used.contains(&base) {
        return ident.clone();
    }
    (0..)
        .map(|n| format!("{}{}", base, n))
        .find(|name| !used.contains(name))
        .map(|name| Ident::new(&name, ident.span()))
        .unwrap()
}

/// Returns `true` if the impl may need `param: Sized`, and `false` if it is well-formed without:
/// it errs on the side of `Sized`. `declared` are the generics of the impl without `param`, which
/// replaced `Self` in them, and `ty` is the type of the impl.
fn needs_sized(declared: &Generics, ty: &Type, param: &Ident) -> bool {
    struct Uses<'a> {
        param: &'a Ident,
        needs_sized: bool,
    }
    impl Uses<'_> {
        fn is_param(&self, ty: &Type) -> bool {
            matches!(unwrap_type_group(ty), Type::Path(TypePath { qself: None, path })
                if path.get_ident().map_or(false, |ident| same_name(ident, self.param)))
        }
    }
    impl<'ast> Visit<'ast> for Uses<'_> {
        // A use that the methods below do not skip may need `Sized`: `(__S, u8)`, `[__S]`,
        // `Rel2<__S, T>` (unless `Rel2` relaxes it, which is not seen), `<__S>::A`.
        fn visit_ident(&mut self, ident: &'ast Ident) {
            if same_name(ident, self.param) {
                self.needs_sized = true;
            }
        }
        // Tokens that are not parsed: any `Self` is out of reach.
        fn visit_macro(&mut self, _: &'ast Macro) {
            self.needs_sized = true;
        }
        // `&'a __S` and `*const __S` need no `Sized`.
        fn visit_type_reference(&mut self, node: &'ast TypeReference) {
            if !self.is_param(&node.elem) {
                syn::visit::visit_type_reference(self, node);
            }
        }
        fn visit_type_ptr(&mut self, node: &'ast TypePtr) {
            if !self.is_param(&node.elem) {
                syn::visit::visit_type_ptr(self, node);
            }
        }
        // Nor does a direct argument of a path that accepts an unsized one (`AsRef<__S>`).
        fn visit_path(&mut self, path: &'ast Path) {
            if !accepts_unsized_argument(path) {
                return syn::visit::visit_path(self, path);
            }
            for segment in &path.segments {
                match &segment.arguments {
                    PathArguments::AngleBracketed(arguments) => {
                        for argument in &arguments.args {
                            match argument {
                                GenericArgument::Type(ty) if self.is_param(ty) => (),
                                argument => self.visit_generic_argument(argument),
                            }
                        }
                    }
                    arguments => self.visit_path_arguments(arguments),
                }
            }
        }
        // Nor does the bounded type of a predicate that does not say `Sized` (`__S: 'a`).
        fn visit_predicate_type(&mut self, node: &'ast PredicateType) {
            if !self.is_param(&node.bounded_ty) {
                return syn::visit::visit_predicate_type(self, node);
            }
            for bound in &node.bounds {
                match bound {
                    // `__S: Sized`
                    TypeParamBound::Trait(TraitBound {
                        modifier: TraitBoundModifier::None,
                        path,
                        ..
                    }) if path
                        .segments
                        .last()
                        .map_or(false, |s| is_named(&s.ident, "Sized")) =>
                    {
                        self.needs_sized = true
                    }
                    bound => self.visit_type_param_bound(bound),
                }
            }
        }
    }
    let mut uses = Uses {
        param,
        needs_sized: false,
    };
    uses.visit_generics(declared);
    uses.visit_type(ty);
    uses.needs_sized
}

/// Returns `true` if `path` is a trait or a type of `core`, `std` or `alloc` whose type parameter
/// is `?Sized` (`AsRef<__S>` is well-formed with `__S: ?Sized`), absolute or a prelude name.
fn accepts_unsized_argument(path: &Path) -> bool {
    // (the crates, the module, the items): `::core::convert::AsRef`, `::std::convert::AsRef`..
    const ABSOLUTE: &[(&[&str], &str, &[&str])] = &[
        (&["core", "std"], "convert", &["AsRef", "AsMut"]),
        (
            &["core", "std", "alloc"],
            "borrow",
            &["Borrow", "BorrowMut"],
        ),
        (&["core", "std"], "cmp", &["PartialEq", "PartialOrd"]),
        (&["core", "std"], "marker", &["PhantomData"]),
        (&["std", "alloc"], "boxed", &["Box"]),
        (&["std", "alloc"], "rc", &["Rc"]),
        (&["std", "alloc"], "sync", &["Arc"]),
    ];
    // Taken for what it names in the prelude, which the Leaker accepts only if the prelude is
    // allowed; an item of the same name in the module is not told apart.
    const PRELUDE: &[&str] = &["AsRef", "AsMut", "PartialEq", "PartialOrd", "Box"];
    let names: Vec<String> = path.segments.iter().map(|s| ident_name(&s.ident)).collect();
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    match (path.leading_colon.is_some(), &names[..]) {
        (false, [name]) => PRELUDE.contains(name),
        (true, [root, module, item]) => ABSOLUTE
            .iter()
            .any(|(roots, m, items)| roots.contains(root) && m == module && items.contains(item)),
        _ => false,
    }
}

/// The elements of `ARGS` for an entry of `context`, whose generics are `generics` (with `Self` as
/// the impl writes it), and `self_ty` for `Self`; a const is in a slot of `slot_trait`. Fails as
/// [`DigitProjection::type_of()`](crate::repeater::DigitProjection#method.type_of) does.
fn encode_entry_args(
    generics: &Generics,
    context: &Context,
    self_ty: &Type,
    slot_trait: &Path,
) -> std::result::Result<Vec<Type>, DigitProjectionError> {
    let params: Vec<&GenericParam> = generics.params.iter().collect();
    let public = match &context.self_ty {
        Some(SelfRequirement::Public(item)) => Some(public_self_tuple(item, &params)),
        _ => None,
    };
    let mut elems = params
        .iter()
        .map(|param| -> std::result::Result<Type, DigitProjectionError> {
            Ok(match param {
                GenericParam::Lifetime(LifetimeParam { lifetime, .. }) => {
                    parse_quote!(& #lifetime ())
                }
                GenericParam::Const(ConstParam { ident, ty, .. }) => {
                    slot_const(slot_trait, ident, ty)?
                }
                GenericParam::Type(tp) if is_maybe_unsized(tp) => unsized_element(&tp.ident),
                GenericParam::Type(TypeParam { ident, .. }) => parse_quote!(#ident),
            })
        })
        .collect::<std::result::Result<Vec<Type>, _>>()?;
    elems.extend(encode_outlives_bounds(&params));
    let outlived = public.as_ref().unwrap_or(self_ty);
    let self_outlives = encode_self_outlives(&params, outlived, &context.self_outlives)?;
    elems.extend(self_outlives);
    elems.extend(encode_implied(&context.implied, &params));
    Ok(elems)
}

fn lifetime_bounds(param: &GenericParam) -> Vec<&Lifetime> {
    match param {
        GenericParam::Lifetime(param) => param.bounds.iter().collect(),
        GenericParam::Type(param) => param
            .bounds
            .iter()
            .filter_map(|bound| match bound {
                TypeParamBound::Lifetime(lifetime) => Some(lifetime),
                _ => None,
            })
            .collect(),
        GenericParam::Const(_) => Vec::new(),
    }
}

/// The lifetime parameter of `params` that `bound` names: the one rule for which bounds are encoded
/// (`without_encoded_bounds()` keeps the others).
fn encoded_outliving<'p>(params: &[&'p GenericParam], bound: &Lifetime) -> Option<&'p Lifetime> {
    params.iter().find_map(|param| match param {
        GenericParam::Lifetime(param) if same_lifetime(&param.lifetime, bound) => {
            Some(&param.lifetime)
        }
        _ => None,
    })
}

/// The generics a Repeater impl declares: `generics` without the bounds by one of its lifetime
/// parameters (`T: 'a`, `'b: 'a`), which the encoding has. Other bounds and the where clause stay.
fn without_encoded_bounds(generics: &Generics) -> Generics {
    let params: Vec<&GenericParam> = generics.params.iter().collect();
    let mut declared = generics.clone();
    for param in declared.params.iter_mut() {
        match param {
            GenericParam::Lifetime(param) => {
                param.bounds = param
                    .bounds
                    .iter()
                    .filter(|bound| encoded_outliving(&params, bound).is_none())
                    .cloned()
                    .collect();
                if param.bounds.is_empty() {
                    param.colon_token = None;
                }
            }
            GenericParam::Type(param) => {
                param.bounds = param
                    .bounds
                    .iter()
                    .filter(|bound| {
                        !matches!(bound, TypeParamBound::Lifetime(lifetime)
                            if encoded_outliving(&params, lifetime).is_some())
                    })
                    .cloned()
                    .collect();
                if param.bounds.is_empty() {
                    param.colon_token = None;
                }
            }
            GenericParam::Const(_) => (),
        }
    }
    declared
}

fn encode_outlives_bounds(params: &[&GenericParam]) -> Vec<Type> {
    let mut elems = Vec::new();
    for param in params {
        let referent: Type = match param {
            GenericParam::Lifetime(LifetimeParam { lifetime, .. }) => parse_quote!(& #lifetime ()),
            GenericParam::Type(TypeParam { ident, .. }) => parse_quote!(#ident),
            GenericParam::Const(_) => continue,
        };
        for bound in lifetime_bounds(param) {
            if let Some(outliving) = encoded_outliving(params, bound) {
                elems.push(reference(outliving, referent.clone()));
            }
        }
    }
    elems
}

/// The elements `&'a self_ty` for each lifetime `'a` of `lifetimes` that `params` declare. `&'a
/// __S` implies `__S: 'a` where it is written; a declared `__S: 'a` would fail where nothing proves
/// it (a free function signature).
fn encode_self_outlives(
    params: &[&GenericParam],
    self_ty: &Type,
    lifetimes: &[Lifetime],
) -> std::result::Result<Vec<Type>, DigitProjectionError> {
    let mut elems = Vec::new();
    for lifetime in lifetimes {
        if let Some(outliving) = encoded_outliving(params, lifetime) {
            elems.push(reference(outliving, referent_of_reference(self_ty)?));
        }
    }
    Ok(elems)
}

/// What stands for `Self` in `&'a Self` (`Context::self_outlives`) for an entry of a `pub` item's own
/// `Self` (`SelfRequirement::Public`): the tuple of the lifetime and type arguments of `item` (`&'l
/// ()` for `'l`, `T` or `*const T`). `&'a (..)` requires and implies what `&'a item` does.
fn public_self_tuple(item: &Type, params: &[&GenericParam]) -> Type {
    let mut elems = Vec::new();
    let arguments = match unwrap_type_group(item) {
        Type::Path(TypePath { qself: None, path }) => path.segments.last().map(|s| &s.arguments),
        _ => None,
    };
    if let Some(PathArguments::AngleBracketed(arguments)) = arguments {
        for argument in &arguments.args {
            match argument {
                GenericArgument::Lifetime(lifetime) => elems.push(parse_quote!(& #lifetime ())),
                GenericArgument::Type(ty) => {
                    // The parameter that the argument names: `N` is a const, though a type here.
                    let name = match unwrap_type_group(ty) {
                        Type::Path(TypePath { qself: None, path }) => path.get_ident(),
                        _ => None,
                    };
                    let param = params.iter().find(|param| match (param, name) {
                        (GenericParam::Type(param), Some(name)) => same_name(name, &param.ident),
                        (GenericParam::Const(param), Some(name)) => same_name(name, &param.ident),
                        _ => false,
                    });
                    match param {
                        Some(GenericParam::Const(_)) => (),
                        Some(GenericParam::Type(param)) if is_maybe_unsized(param) => {
                            elems.push(unsized_element(&param.ident))
                        }
                        _ => elems.push(ty.clone()),
                    }
                }
                _ => (),
            }
        }
    }
    Type::Tuple(TypeTuple {
        paren_token: Default::default(),
        elems: with_trailing_comma(elems),
    })
}

/// The elements for the outlives bounds `implied` that rustc infers for the type of a `pub` item
/// (`Context::implied`): `&'a T` for `T: 'a`, `&'a &'b ()` for `'b: 'a`, unless the bounds of
/// `params` have it already. The impl is for `()`, so its header does not imply them.
fn encode_implied(implied: &[WherePredicate], params: &[&GenericParam]) -> Vec<Type> {
    // Whether the parameter that `named` finds has the bound `lifetime` written.
    fn written(
        params: &[&GenericParam],
        named: impl Fn(&GenericParam) -> bool,
        lifetime: &Lifetime,
    ) -> bool {
        params.iter().any(|&param| {
            named(param)
                && lifetime_bounds(param)
                    .iter()
                    .any(|bound| same_lifetime(bound, lifetime))
        })
    }
    let mut elems = Vec::new();
    for predicate in implied {
        match predicate {
            WherePredicate::Type(PredicateType {
                bounded_ty, bounds, ..
            }) => {
                for bound in bounds {
                    if let TypeParamBound::Lifetime(lifetime) = bound {
                        let named = |param: &GenericParam| match (param, bounded_ty) {
                            (GenericParam::Type(param), Type::Path(TypePath { path, .. })) => path
                                .get_ident()
                                .map_or(false, |i| same_name(i, &param.ident)),
                            _ => false,
                        };
                        if !written(params, named, lifetime) {
                            elems.push(reference(lifetime, bounded_ty.clone()));
                        }
                    }
                }
            }
            WherePredicate::Lifetime(predicate) => {
                let outlived = &predicate.lifetime;
                for lifetime in &predicate.bounds {
                    let named = |param: &GenericParam| match param {
                        GenericParam::Lifetime(param) => same_lifetime(&param.lifetime, outlived),
                        _ => false,
                    };
                    if !written(params, named, lifetime) {
                        elems.push(reference(lifetime, parse_quote!(& #outlived ())));
                    }
                }
            }
            _ => (),
        }
    }
    elems
}

/// Whether `param` may be unsized: it has a `?Sized` bound (the Leaker moves a where predicate
/// `T: ?Sized` to the parameter).
fn is_maybe_unsized(param: &TypeParam) -> bool {
    param.bounds.iter().any(|bound| {
        matches!(
            bound,
            TypeParamBound::Trait(TraitBound {
                modifier: TraitBoundModifier::Maybe(_),
                ..
            })
        )
    })
}

/// `*const ident`: `Sized` whatever it points to, as a tuple needs for every element but the last.
fn unsized_element(ident: &Ident) -> Type {
    Type::Ptr(TypePtr {
        star_token: Default::default(),
        const_token: Some(Default::default()),
        mutability: None,
        elem: Box::new(parse_quote!(#ident)),
    })
}

/// `ty` as the referent of a reference: a trait object is parenthesized, and needs a lifetime bound,
/// or it would take that of the reference. Only the caller's `Self` can be one.
fn referent_of_reference(ty: &Type) -> std::result::Result<Type, DigitProjectionError> {
    match unwrap_type_group(ty) {
        Type::TraitObject(object) => {
            if !has_lifetime_bound(object) {
                return Err(DigitProjectionError::UnboundedTraitObject(Box::new(
                    ty.clone(),
                )));
            }
            Ok(Type::Paren(TypeParen {
                paren_token: Default::default(),
                elem: Box::new(Type::TraitObject(object.clone())),
            }))
        }
        _ => Ok(ty.clone()),
    }
}

/// A tuple's elements with a trailing comma for a single one, so `(T,)` is not parsed as `(T)`.
fn with_trailing_comma(elems: Vec<Type>) -> Punctuated<Type, Token![,]> {
    let mut elems: Punctuated<Type, Token![,]> = elems.into_iter().collect();
    if elems.len() == 1 && !elems.trailing_punct() {
        elems.push_punct(Default::default());
    }
    elems
}
