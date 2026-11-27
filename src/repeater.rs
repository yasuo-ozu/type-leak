//! The Repeater module ([`repeater_definition()`]: 17 traits and a projection macro) and both
//! ends of a path through it: the macro call that a copy writes for an entry ([`Projection`]), and
//! the entry's impl ([`RepeaterImpl`]).
//!
//! The protocol between the crates: an entry's impl is in the trait `Repeater{class}`, where the
//! class comes from the base-6 digits of a hash of the Leaker's id and the entry
//! ([`digit_class()`]). Crate B writes the digits into the call, and the macro of crate A has one
//! arm per digit pattern, so crate B never knows the number of traits or the partition.

use crate::context::{Context, SelfRequirement};
use crate::encode::{
    encode_entry_args, encode_implied, public_self_tuple, with_trailing_comma,
    without_encoded_bounds, EncodeError,
};
use crate::referrer::EntryId;
#[cfg(doc)]
use crate::referrer::Referrer;
use crate::util::{
    ident_name, is_named, names_in, parenthesize_leading_qualified_path, same_name, tidy,
    unwrap_type_group, ReplaceSelf,
};
use proc_macro2::{Literal, Span, TokenStream, TokenTree};
use syn::fold::Fold;
use syn::parse::ParseStream;
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};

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

/// The number of Repeater traits in the module (`Repeater0` .. `Repeater16`).
const TRAITS: usize = 17;

/// The number of base-6 digits of the hash that a call passes.
const DIGITS: usize = 4;

/// What the name of the projection macro adds to the name of the module.
const MACRO_SUFFIX: &str = "_proj";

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

/// The finalizer of splitmix64 of the id and the entry: the hash whose digits choose the trait.
fn mix64(id: u64, entry: usize) -> u64 {
    let mut z = id
        .wrapping_add((entry as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The base-6 digits of the hash of `id` and `entry`, the least significant first: what a call
/// passes first, as four tokens.
fn hash_digits(id: u64, entry: EntryId) -> [u8; DIGITS] {
    let mut hash = mix64(id, entry.index());
    let mut digits = [0; DIGITS];
    for digit in &mut digits {
        *digit = (hash % 6) as u8;
        hash /= 6;
    }
    digits
}

/// The patterns of the digits, in the order of the arms of the macro: the fixed leading digits and
/// the class (the trait `Repeater{class}`). They split the strings of `DIGITS` digits into `TRAITS`
/// classes of `6^k / TRAITS` strings, rounded (the first classes get one more), with `k` the
/// fewest digits that `TRAITS` divides `6^k` of, else `DIGITS`. Each class gets, for each base-6
/// digit `a_j` of its size, `a_j` blocks of `6^j` strings; the blocks are laid out over the strings
/// in lexicographic order (the first digit first), the largest blocks first, and the blocks of one
/// size are dealt out in class order. So each block is one pattern of `k - j` fixed digits.
fn digit_patterns() -> Vec<(Vec<u8>, usize)> {
    let power = |n: usize| 6usize.pow(n as u32);
    let k = (1..=DIGITS)
        .find(|&k| power(k) % TRAITS == 0)
        .unwrap_or(DIGITS);
    let total = power(k);
    let sizes: Vec<usize> = (0..TRAITS)
        .map(|class| total / TRAITS + usize::from(class < total % TRAITS))
        .collect();
    let mut patterns = Vec::new();
    let mut start = 0;
    for j in (0..k).rev() {
        for (class, size) in sizes.iter().enumerate() {
            for _ in 0..(size / power(j)) % 6 {
                let prefix = (0..k - j)
                    .map(|i| ((start / power(k - 1 - i)) % 6) as u8)
                    .collect();
                patterns.push((prefix, class));
                start += power(j);
            }
        }
    }
    patterns
}

/// The class of `digits`: that of the first pattern they match, as the macro's arms choose.
fn digit_class(digits: &[u8; DIGITS]) -> usize {
    digit_patterns()
        .into_iter()
        .find(|(prefix, _)| digits.starts_with(prefix))
        .map(|(_, class)| class)
        .expect("the patterns cover every string of digits")
}

/// The name of the trait `Repeater{class}`.
fn repeater_trait(class: usize) -> Ident {
    Ident::new(&format!("Repeater{}", class), Span::call_site())
}

/// The name of the projection macro of the module `module`: `module_proj`.
fn macro_name(module: &Ident) -> Ident {
    Ident::new(
        &format!("{}{}", ident_name(module), MACRO_SUFFIX),
        module.span(),
    )
}

/// How both crates reach the Repeater module of one Leaker: the module's path and the Leaker's id.
///
/// The macro of crate A gives it to
/// [`LeakerResult::repeater_impls()`](crate::LeakerResult::repeater_impls), with the path that it
/// gave [`repeater_definition()`]. The macro of crate B gives it to [`Referrer::visitor()`] and
/// [`Referrer::complete_args()`]. Both must use the same `id`, and a `path` that names the same
/// module, as each crate names it. The `path` must have no arguments: the methods panic otherwise.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self) -> Rel; }));
/// let result = leaker.result();
///
/// // Crate A writes one impl for each entry...
/// let projection = Projection::new(parse_quote!(crate::__repeater), 7);
/// let impls = result.repeater_impls(&projection);
/// let key = projection.key(impls[0].entry);
/// assert_eq!(ItemImpl::from(impls[0].clone()), parse_quote! {
///     impl crate::__repeater::Repeater9<(), #key> for () {
///         type Type = Rel;
///     }
/// });
///
/// // ...and crate B a call of the macro of crate A that stands for it.
/// let projection = Projection::new(parse_quote!(::a::__repeater), 7);
/// let referrer = result.finish().unwrap();
/// let (entry, _, context) = referrer.iter().next().unwrap();
/// let written = projection.of(&parse_quote!(Self), context, entry).unwrap();
/// assert_eq!(written, parse_quote!(::a::__repeater_proj!(3 0 5 4 () #key ())));
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Projection {
    /// The path of the Repeater module ([`repeater_definition()`]), without arguments.
    ///
    /// The module can be anywhere in crate A that crate B can reach by the path. Give each crate
    /// the path as it names it: `crate` for crate A, the name of crate A for crate B. The
    /// projection macro is at the root of crate A, so crate B calls
    /// `::a::__repeater_proj!`, whatever the path.
    ///
    /// ```ignore
    /// // In crate a, in `pub mod detail`:
    /// pub mod __repeater { pub trait Repeater0<..> { .. } .. macro_rules! __repeater_proj { .. } }
    ///
    /// // `path` in the macro of crate a, and in the macro of crate b:
    /// crate::detail::__repeater
    /// ::a::detail::__repeater
    /// ```
    pub path: Path,
    /// The id of the Leaker: the high 64 bits of each `KEY`.
    ///
    /// ```ignore
    /// // Give each Leaker of crate a its own id, so that no two entries have the same `KEY`:
    /// 7
    /// ```
    pub id: u64,
    // Set by `Projection::unused()`: it writes no entry, so a Referrer with entries refuses it.
    unused: bool,
}

impl Projection {
    /// Returns a projection with these fields.
    ///
    /// # Panics
    ///
    /// If the last segment of `path` has arguments (`crate::__repeater<u8>`). An empty `<>` is
    /// accepted.
    #[must_use]
    pub fn new(path: Path, id: u64) -> Self {
        check_repeater_path(&path);
        Projection {
            path,
            id,
            unused: false,
        }
    }

    /// Returns a projection for a Referrer with no entries.
    ///
    /// Use it when crate A writes no Repeater impls, for example to call
    /// [`Referrer::complete_args()`] for an item with no entries. The fields are placeholders: the
    /// path `__repeater` and the id `0`.
    ///
    /// With this projection, [`Referrer::visitor()`], [`Referrer::complete_args()`] and
    /// [`LeakerResult::repeater_impls()`](crate::LeakerResult::repeater_impls) panic if the
    /// Referrer has an entry. [`of()`](Projection::of) and [`key()`](Projection::key) always
    /// panic.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// # use syn::visit_mut::VisitMut;
    /// // `u8` is a primitive type, so `Tr` has no entries.
    /// let item: ItemTrait = parse_quote!(trait Tr<K, D = u8> { fn get(&self, key: K) -> D; });
    /// let mut leaker = Leaker::with_rule(Rules::new().primitive());
    /// let top_level = leaker.intern_trait(&item);
    /// let result = leaker.result();
    /// let referrer = result.clone().finish().unwrap();
    /// assert!(referrer.is_empty());
    /// let projection = Projection::unused();
    /// assert!(result.repeater_impls(&projection).is_empty());
    ///
    /// // `impl Tr<char> for W`: the default `D` is `u8`.
    /// let given: Vec<GenericArgument> = vec![parse_quote!(char)];
    /// let mut substitute = referrer.complete_args(top_level, &given, &projection).unwrap();
    /// let mut sig: Signature = parse_quote!(fn get(&self, key: K) -> D);
    /// substitute.visit_signature_mut(&mut sig);
    /// assert_eq!(sig, parse_quote!(fn get(&self, key: char) -> u8));
    ///
    /// // The visitor leaves a copy as it is.
    /// let mut imp: ItemImpl = parse_quote! {
    ///     impl Tr<char> for W { fn get(&self, key: char) -> u8 { todo!() } }
    /// };
    /// let before = imp.clone();
    /// referrer.visitor(top_level, &projection).visit_item_impl_mut(&mut imp);
    /// assert_eq!(imp, before);
    /// ```
    #[must_use]
    pub fn unused() -> Self {
        Projection {
            path: parse_quote!(__repeater),
            id: 0,
            unused: true,
        }
    }

    // Panics if this is `Projection::unused()` and `has_entries`: the Referrer needs the
    // projection of crate A. The methods of the Referrer call it before anything else.
    pub(crate) fn check_entries(&self, has_entries: bool) {
        if self.unused && has_entries {
            panic!(
                "the Referrer has entries: pass the Projection of crate A, not Projection::unused()"
            );
        }
    }

    // Panics if this is `Projection::unused()`: it has no Repeater to write an entry with.
    fn check_used(&self) {
        if self.unused {
            panic!(
                "Projection::unused() has no Repeater to write an entry with: pass the Projection \
                 of crate A"
            );
        }
    }

    /// Returns the `KEY` argument of the Repeater for `entry`.
    ///
    /// It is [`id`](Projection::id) in the high 64 bits and the [index](EntryId::index) of `entry`
    /// in the low 64 bits.
    ///
    /// # Panics
    ///
    /// If this is [`Projection::unused()`].
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    /// // `3` is an `EntryId`, as a macro gets one from `Referrer::iter()`.
    /// assert_eq!(projection.key(parse_quote!(3)), (7u128 << 64) | 3);
    /// ```
    #[must_use]
    pub fn key(&self, entry: EntryId) -> u128 {
        self.check_used();
        key_of(self.id, entry)
    }

    /// Returns the type that stands for `entry` in the copy: a call of the macro of the module,
    /// `CRATE::MODULE_proj!(D0 D1 D2 D3 HOST KEY (ARGS))`.
    ///
    /// - `self_ty` is what `Self` means in the copy: `Self` in an impl, or a host type.
    /// - `context` is the [`Context`] of the entry ([`Referrer::iter()`] gives it).
    /// - `CRATE::MODULE_proj` is the macro of the module. It is at the root of crate A: `CRATE` is
    ///   the first name of [`path`](Projection::path), and `MODULE` is its last name. For example,
    ///   `::a::detail::__repeater` has the macro `::a::__repeater_proj`. A `path` of one name has
    ///   the macro beside it (`__repeater_proj`).
    /// - `D0 D1 D2 D3` are digits from the [`id`](Projection::id) and the entry, four tokens. The
    ///   macro takes the trait of the entry's impl from them.
    /// - `HOST` is `self_ty` for an entry that needs `Self` (its type or its context names it),
    ///   else `()`. It is `()` for an entry of a `pub` item's own `Self` too
    ///   ([`SelfRequirement::Public`]): its impl names the item's type. It is one token tree: `()`,
    ///   `Self` and a name as they are, any other type in parentheses (`(::a::S<T>)`, `(&'a T)`).
    /// - `KEY` is [`key(entry)`](Projection::key).
    /// - `ARGS` are the generics of the context, each by its own name and with a comma after it,
    ///   in one tuple (`(T, &'a (),)`, `()` for none): `'a` is `&'a ()`, and `T` is `T` (`*const T`
    ///   if `T: ?Sized`). A const of a primitive type
    ///   is `CRATE::MODULE_proj!(@const bool B)` (`[(); N]` for a `usize`). Each bound `T: 'a`,
    ///   `'b: 'a` or `Self: 'a` adds `&'a T`, `&'a &'b ()` or `&'a HOST`. For
    ///   [`SelfRequirement::Public`], `Self: 'a` adds `&'a (..)` of the lifetime and type arguments
    ///   of the item's type (`&'a (&'b (), T,)` for `S<'b, T>`), and each outlives bound that rustc
    ///   infers for the type (`T: 'b` for a field `&'b T`) adds `&'b T` or `&'b &'c ()`.
    ///
    /// The macro expands the call to `<HOST as CRATE::MODULE::Repeater{N}<(ARGS), KEY>>::Type`
    /// (its arms take `HOST`, `KEY` and the tuple as token trees).
    /// [`Referrer::visitor()`] calls this method for each entry. The tokens of the call have the
    /// span of the macro's call site. The visitor gives the call the location of the type that it
    /// replaces, so on rustc 1.94 and newer an error in the copy points at that type; on older
    /// rustc, it points at the macro invocation. At a use site,
    /// [`Substitute`](crate::Substitute) then writes the arguments of the site into `HOST` and
    /// `ARGS`.
    ///
    /// # Errors
    ///
    /// - [`EncodeError::UnsupportedConstType`]: the type of a const parameter of `context` is not a
    ///   primitive type. No entry of a [`Referrer`] has such a context
    ///   ([`Reason::UnsupportedConstType`](crate::Reason::UnsupportedConstType)), so only a changed
    ///   copy of one can.
    /// - [`EncodeError::UnboundedTraitObject`]: `self_ty` is a trait object with no lifetime bound
    ///   (`dyn Tr`), and the entry needs `Self: 'a`.
    ///
    /// # Panics
    ///
    /// If [`path`](Projection::path) has arguments, or this is [`Projection::unused()`].
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// let mut leaker = Leaker::new();
    /// leaker.intern_trait(&parse_quote! {
    ///     trait Tr<T, const B: bool> { fn f(&self) -> Wrap<T, B>; fn g(&self) -> Rel<Self>; }
    /// });
    /// let referrer = leaker.result().finish().unwrap();
    /// let projection = Projection::new(parse_quote!(::a::__repeater), 42);
    /// let mut entries = referrer.iter();
    ///
    /// // `Wrap<T, B>` does not need `Self`. `B` is in the slot of `bool`.
    /// let (entry, _, context) = entries.next().unwrap();
    /// let ty = projection.of(&parse_quote!(Self), context, entry).unwrap();
    /// let key = projection.key(entry);
    /// assert_eq!(ty, parse_quote! {
    ///     ::a::__repeater_proj!(1 0 5 2 () #key (T, ::a::__repeater_proj!(@const bool B),))
    /// });
    ///
    /// // `Rel<Self>` does: the host is `Self`. `Self: Tr<T, B>` names `T` and `B`.
    /// let (entry, _, context) = entries.next().unwrap();
    /// let ty = projection.of(&parse_quote!(Self), context, entry).unwrap();
    /// let key = projection.key(entry);
    /// assert_eq!(ty, parse_quote! {
    ///     ::a::__repeater_proj!(1 3 0 2 Self #key (T, ::a::__repeater_proj!(@const bool B),))
    /// });
    ///
    /// // The module is in `detail` of crate a: the macro is still at its root.
    /// let projection = Projection::new(parse_quote!(::a::detail::__repeater), 42);
    /// let ty = projection.of(&parse_quote!(Self), context, entry).unwrap();
    /// assert_eq!(ty, parse_quote! {
    ///     ::a::__repeater_proj!(1 3 0 2 Self #key (T, ::a::__repeater_proj!(@const bool B),))
    /// });
    /// ```
    pub fn of(
        &self,
        self_ty: &Type,
        context: &Context,
        entry: EntryId,
    ) -> std::result::Result<Type, EncodeError> {
        self.check_used();
        check_repeater_path(&self.path);
        let mac = self.macro_path();
        // The impl of an entry that needs `Self` is for what `Self` is in the copy, the others
        // (and those of a `pub` item's own `Self`) for `()`: `RepeaterImpl::self_ty`.
        let host = if context.needs_host() {
            self_ty.clone()
        } else {
            parse_quote!(())
        };
        let params: Vec<GenericParam> = context.generics.params.iter().cloned().collect();
        let outlived = match &context.self_ty {
            Some(SelfRequirement::Public(item)) => public_self_tuple(item, &params),
            _ => host.clone(),
        };
        let mut args = encode_entry_args(
            &params,
            &outlived,
            &context.self_outlives,
            Slots::Call(&mac),
        )?;
        args.extend(encode_implied(&context.implied, &params));
        let call = Call::Entry {
            digits: hash_digits(self.id, entry)
                .iter()
                .map(|digit| LitInt::from(Literal::u8_unsuffixed(*digit)))
                .collect(),
            host,
            key: LitInt::from(Literal::u128_suffixed(key_of(self.id, entry))),
            args,
        };
        Ok(call.into_type(mac))
    }

    /// The path of the projection macro: the macro is at the root of crate A, so it is the first
    /// name of `path` (the crate), then `NAME_proj` with `NAME` the last name of `path`. A path of
    /// one name has the macro beside it.
    fn macro_path(&self) -> Path {
        let module = &self.path.segments.last().expect("a path has a name").ident;
        let mut path = Path {
            leading_colon: self.path.leading_colon,
            segments: Punctuated::new(),
        };
        if self.path.segments.len() > 1 {
            let mut root = self.path.segments[0].clone();
            root.arguments = PathArguments::None;
            path.segments.push(root);
        }
        path.segments.push(PathSegment::from(macro_name(module)));
        path
    }

    /// The path of the trait `Repeater{class}` in the module.
    fn trait_path(&self, class: usize) -> Path {
        let mut path = self.path.clone();
        if let Some(segment) = path.segments.last_mut() {
            segment.arguments = PathArguments::None;
        }
        path.segments.push(PathSegment::from(repeater_trait(class)));
        path
    }
}

/// The `KEY` of the Repeater for the entry `entry` of the Leaker `id` (`Projection::key()`).
fn key_of(id: u64, entry: EntryId) -> u128 {
    (u128::from(id) << 64) | entry.index() as u128
}

/// Returns the Repeater module, at `path` in crate A.
///
/// `path` is where crate A puts the module, with `crate` for its root: `crate::__repeater`, or
/// `crate::detail::__repeater`. Its last name is the name of the module. A `macro_rules!` that
/// calls your macro may give `$crate::detail::__repeater`. Write the module once, at that place in
/// crate A (the crate that defines the item and has the impls), and give the same path to
/// [`Projection::new()`] in both crates, as each crate names it: `crate::detail::__repeater` in
/// crate A, `::a::detail::__repeater` in crate B.
///
/// Do not put the module in the proc-macro crate: the impls are for `()` or for any type, which
/// Rust allows only for a local trait. The module can be anywhere in crate A, if crate B can reach
/// it by the path (each module on the way must be `pub`).
///
/// The module has 17 traits, `Repeater0` .. `Repeater16`, and the macro `NAME_proj` (`NAME` is the
/// name of the module), which crate B calls ([`Projection::of()`]). `#[macro_export]` puts the
/// macro at the root of crate A, whatever the path: crate B calls `::a::NAME_proj!`, also when the
/// module comes from a macro. The macro reaches the traits by `path`, with `$crate` in place of its
/// leading `crate`. A call is `NAME_proj!(D0 D1 D2 D3 HOST KEY (ARGS))`: the macro has an arm for
/// each pattern of digits, which takes the other tokens as three token trees, and an arm for each
/// const slot (`NAME_proj!(@const bool B)`).
///
/// - `T` of a trait holds the generics of an entry, and `KEY` is [`Projection::key()`] of the
///   entry.
/// - The other parameters are const slots with defaults, one for each primitive type except
///   `usize` and `u128` (`BOOL`, `CHAR`, `U8`, .., `ISIZE`). They carry the const generics of
///   their types (through `Repeater0`). A `usize` is `[(); N]` in `T`, and a `u128` uses the `KEY`
///   slot.
///
/// The defaults of the slots need Rust 1.59. `type-leak` itself supports 1.56: there, remove the
/// slots from the traits. Then only the const generics of the types `usize` and `u128` work.
///
/// If a macro writes the module (a proc macro that returns this `ItemMod`), and the same crate
/// writes copies into itself, that crate needs this at its root:
/// `#![allow(macro_expanded_macro_exports_accessed_by_absolute_paths)]`. The copies call
/// `NAME_proj!` by an absolute path. An `#[allow]` on an item does not work.
///
/// # Panics
///
/// If `path` has a leading `::`, does not start with `crate` or `$crate`, is only `crate`, or has
/// arguments.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// // In crate a: `pub mod detail { <the module> }`.
/// let module = repeater_definition(&parse_quote!(crate::detail::__repeater));
/// assert_eq!(module.ident, "__repeater");
/// let items = module.content.unwrap().1;
/// // 17 traits and the macro `__repeater_proj`, at the root of crate a.
/// assert_eq!(items.len(), 17 + 1);
/// let first: ItemTrait = parse_quote! {
///     pub trait Repeater0<
///         T: ?::core::marker::Sized,
///         const KEY: ::core::primitive::u128,
///         const BOOL: ::core::primitive::bool = false,
///         const CHAR: ::core::primitive::char = '\0',
///         const U8: ::core::primitive::u8 = 0,
///         const U16: ::core::primitive::u16 = 0,
///         const U32: ::core::primitive::u32 = 0,
///         const U64: ::core::primitive::u64 = 0,
///         const I8: ::core::primitive::i8 = 0,
///         const I16: ::core::primitive::i16 = 0,
///         const I32: ::core::primitive::i32 = 0,
///         const I64: ::core::primitive::i64 = 0,
///         const I128: ::core::primitive::i128 = 0,
///         const ISIZE: ::core::primitive::isize = 0
///     > {
///         type Type: ?::core::marker::Sized;
///     }
/// };
/// assert_eq!(items[0], Item::Trait(first));
/// let mac = match &items[17] {
///     Item::Macro(mac) => mac.ident.as_ref().unwrap(),
///     _ => unreachable!(),
/// };
/// assert_eq!(mac, "__repeater_proj");
/// ```
#[must_use]
pub fn repeater_definition(path: &Path) -> ItemMod {
    let module = &check_definition_path(path).ident;
    let slots: Vec<GenericParam> = REPEATER_SLOTS
        .iter()
        .map(|(ty, name, default)| -> GenericParam {
            let ty = Ident::new(ty, Span::call_site());
            let name = Ident::new(name, Span::call_site());
            let default: Expr = parse_str(default).unwrap();
            parse_quote!(const #name: ::core::primitive::#ty = #default)
        })
        .collect();
    let traits = (0..TRAITS).map(|class| -> ItemTrait {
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
    let mac = projection_macro(path);
    parse_quote! {
        pub mod #module {
            #(#traits)*
            #mac
        }
    }
}

/// The path of the Repeater module for the bodies of the macro, as text: `path` with a leading
/// `crate` replaced by `$crate` (a leading `$crate` stays).
fn dollar_crate_path(path: &Path) -> String {
    let names: Vec<String> = path
        .segments
        .iter()
        .enumerate()
        .map(|(at, segment)| match at {
            0 => "$crate".to_owned(),
            _ => segment.ident.to_string(),
        })
        .collect();
    names.join("::")
}

/// The projection macro of the module at `path`: an arm for each pattern of the digits
/// ([`digit_patterns()`]), in order, then an arm for the const slot of each primitive type. A digit
/// arm matches the fixed digits, the tail of the `DIGITS` digits, then `HOST`, `KEY` and `ARGS`,
/// each one token tree; it starts with a digit, a const arm with `@`, so a call fits only one kind.
fn projection_macro(path: &Path) -> ItemMacro {
    let module = dollar_crate_path(path);
    let mut arms = String::new();
    for (prefix, class) in digit_patterns() {
        let digits: Vec<String> = prefix.iter().map(u8::to_string).collect();
        // The fixed digits, then a tail of unmatched tokens up to the width of the digits.
        let tail = (0..DIGITS - prefix.len()).map(|at| format!("$x{}:tt", at));
        let matcher: Vec<String> = digits.iter().cloned().chain(tail).collect();
        arms.push_str(&format!(
            "({} $h:tt $k:tt $a:tt) => {{ <$h as {}::{}<$a, $k>>::Type }};",
            matcher.join(" "),
            module,
            repeater_trait(class)
        ));
    }
    let arms: TokenStream = arms.parse().expect("the arms are tokens");
    let slot_trait: TokenStream = format!("{}::{}", module, repeater_trait(0))
        .parse()
        .expect("a path");
    let value: TokenStream = "$v".parse().expect("a metavariable");
    let slot_arms = REPEATER_SLOTS
        .iter()
        .map(|(prim, _, _)| *prim)
        .chain(Some("u128"))
        .map(|prim| {
            let matcher: TokenStream = format!("@const {} $v:tt", prim).parse().expect("a matcher");
            let body = slot_type(&slot_trait, prim, &value);
            quote!((#matcher) => { #body };)
        });
    let name = macro_name(&path.segments.last().expect("a path has a name").ident);
    parse_quote! {
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #name {
            #arms
            #(#slot_arms)*
        }
    }
}

/// The type that holds the const `value` of the primitive type `prim` (not `usize`) in a slot of
/// the trait `slot_trait` (`Repeater0`): the impls of crate A write it with the path of the trait,
/// and the macro writes it with `$crate` for a call of crate B, so both name the same type.
fn slot_type(slot_trait: &TokenStream, prim: &str, value: &TokenStream) -> TokenStream {
    if prim == "u128" {
        return quote!(*const dyn #slot_trait<(), #value, Type = ()>);
    }
    let position = REPEATER_SLOTS
        .iter()
        .position(|(ty, _, _)| *ty == prim)
        .expect("a primitive type with a slot");
    let defaults = REPEATER_SLOTS[..position]
        .iter()
        .map(|(_, _, default)| -> Expr { parse_str(default).unwrap() });
    quote!(*const dyn #slot_trait<(), 0, #(#defaults,)* #value, Type = ()>)
}

/// Whether `arguments` has arguments: an empty `<>` has none.
fn has_arguments(arguments: &PathArguments) -> bool {
    match arguments {
        PathArguments::None => false,
        PathArguments::AngleBracketed(arguments) => !arguments.args.is_empty(),
        PathArguments::Parenthesized(_) => true,
    }
}

/// Panics unless `module` names the Repeater module without arguments: `__repeater`, or
/// `__repeater<>`.
pub(crate) fn check_repeater_path(module: &Path) {
    let bare = module
        .segments
        .last()
        .map_or(false, |segment| !has_arguments(&segment.arguments));
    if !bare {
        panic!(
            "the path of the Repeater module has no arguments: `{}`",
            tidy(&module.to_token_stream())
        );
    }
}

/// Panics unless `path` is the path of a Repeater module in crate A, as `repeater_definition()`
/// takes it: `crate` or `$crate`, then the names of the modules, the last one the module's own, no
/// leading `::`, no arguments. Returns the last segment, which names the module.
fn check_definition_path(path: &Path) -> &PathSegment {
    let shown = || tidy(&path.to_token_stream());
    if path.leading_colon.is_some() {
        panic!(
            "the path of the Repeater module has no leading `::`: `{}`",
            shown()
        );
    }
    let first = path.segments.first().expect("a path has a name");
    if first.ident != "crate" && first.ident != "$crate" {
        panic!(
            "the path of the Repeater module starts with `crate` or `$crate`: `{}`",
            shown()
        );
    }
    if path.segments.len() < 2 {
        panic!(
            "the path of the Repeater module ends with the name of the module: `{}`",
            shown()
        );
    }
    if path
        .segments
        .iter()
        .any(|segment| has_arguments(&segment.arguments))
    {
        panic!(
            "the path of the Repeater module has no arguments: `{}`",
            shown()
        );
    }
    path.segments.last().expect("a path has a name")
}

/// Where a const generic of an entry is written: crate A's impls name the trait of its slot, and
/// crate B's calls call the macro (`@const`), which expands to the same type.
#[derive(Clone, Copy)]
pub(crate) enum Slots<'a> {
    /// The path of `Repeater0` in the module, which has the slots.
    Trait(&'a Path),
    /// The path of the projection macro.
    Call(&'a Path),
}

/// Encodes the const parameter `value` of type `ty`: `[(); N]` for a `usize`, else the type that
/// holds it in a slot (`slot_type()`), as `slots` says. Fails with
/// [`EncodeError::UnsupportedConstType`] for a type that is no primitive, an alias too.
pub(crate) fn slot_const(
    slots: Slots,
    value: &Ident,
    ty: &Type,
) -> std::result::Result<Type, EncodeError> {
    let prim = const_param_primitive(ty)
        .ok_or_else(|| EncodeError::UnsupportedConstType(Box::new(ty.clone())))?;
    if prim == "usize" {
        return Ok(parse_quote!([(); #value]));
    }
    Ok(match slots {
        Slots::Trait(slot_trait) => {
            let tokens = slot_type(&quote!(#slot_trait), prim, &quote!(#value));
            parse2(tokens).expect("a type")
        }
        Slots::Call(mac) => Call::Const {
            prim: Ident::new(prim, Span::call_site()),
            value: parse_quote!(#value),
        }
        .into_type(mac.clone()),
    })
}

/// A call of the projection macro, as [`Projection::of()`] writes it, in parts. Every visit of the
/// library that looks into the types of a copy sees a call through it ([`visit_call()`],
/// [`visit_call_mut()`], [`fold_call()`]), as it saw the type the call expands to: the host, then
/// the arguments; the digits, the `KEY` and the path are not types.
pub(crate) enum Call {
    /// `D0 D1 D2 D3 HOST KEY (ARGS,)`: an entry. The host is a type, written as one token tree
    /// (`()`, `Self`, an identifier, else in parentheses); the arguments one parenthesized tuple.
    Entry {
        digits: Vec<LitInt>,
        host: Type,
        key: LitInt,
        args: Vec<Type>,
    },
    /// `@const PRIM VALUE`: a const generic in the slot of `PRIM`. The value is the generic
    /// argument it was in the slot: a name is a type (`B`), a literal or a block a const.
    Const { prim: Ident, value: GenericArgument },
}

/// The tokens of the host `host` as one token tree: `()`, a parenthesized or tuple type and an
/// identifier (`Self`, `Host`) as they are, any other type in parentheses.
fn one_tree(host: &Type) -> TokenStream {
    let bare = match host {
        Type::Paren(_) | Type::Tuple(_) => true,
        Type::Path(TypePath { qself: None, path }) => {
            path.leading_colon.is_none()
                && path.segments.len() == 1
                && path.segments[0].arguments.is_none()
        }
        _ => false,
    };
    if bare {
        host.to_token_stream()
    } else {
        quote!((#host))
    }
}

impl Call {
    /// The call that `mac` is: a macro whose last name ends in `_proj`, with tokens of the grammar
    /// of a call. `None` for any other macro.
    fn parse(mac: &Macro) -> Option<Self> {
        let last = mac.path.segments.last()?;
        if !last.arguments.is_none() || !ident_name(&last.ident).ends_with(MACRO_SUFFIX) {
            return None;
        }
        mac.parse_body_with(Self::parse_tokens).ok()
    }

    fn parse_tokens(input: ParseStream) -> Result<Self> {
        if input.peek(Token![@]) {
            input.parse::<Token![@]>()?;
            input.parse::<Token![const]>()?;
            let prim: Ident = input.parse()?;
            let value: TokenTree = input.parse()?;
            if !input.is_empty() {
                return Err(input.error("expected the end of the call"));
            }
            let value = parse2(value.into_token_stream())?;
            return Ok(Call::Const { prim, value });
        }
        let mut digits = Vec::new();
        for _ in 0..DIGITS {
            digits.push(input.parse::<LitInt>()?);
        }
        let host: TokenTree = input.parse()?;
        let host: Type = parse2(host.into_token_stream())?;
        let key: LitInt = input.parse()?;
        let content;
        parenthesized!(content in input);
        let args = Punctuated::<Type, Token![,]>::parse_terminated(&content)?;
        if !input.is_empty() {
            return Err(input.error("expected the end of the call"));
        }
        Ok(Call::Entry {
            digits,
            host,
            key,
            args: args.into_iter().collect(),
        })
    }

    /// The tokens of the call: the host as one token tree, each argument with a comma after it in
    /// one tuple, and the value of a const as one token tree (braced unless it is a name, a literal
    /// or a block).
    fn tokens(&self) -> TokenStream {
        match self {
            Call::Entry {
                digits,
                host,
                key,
                args,
            } => {
                let host = one_tree(host);
                quote!(#(#digits)* #host #key (#(for arg in args) { #arg, }))
            }
            Call::Const { prim, value } => {
                let one_tree = match value {
                    GenericArgument::Type(Type::Path(TypePath { qself: None, path })) => {
                        path.get_ident().is_some()
                    }
                    // A negative literal (`-5`, which syn reads as one literal) is not one tree: rustc
                    // splits the literal that a proc macro writes into `-` and the number.
                    GenericArgument::Const(Expr::Lit(ExprLit { lit, .. })) => {
                        !lit.to_token_stream().to_string().starts_with('-')
                    }
                    GenericArgument::Const(Expr::Block(_)) => true,
                    GenericArgument::Const(Expr::Path(ExprPath {
                        qself: None, path, ..
                    })) => path.get_ident().is_some(),
                    _ => false,
                };
                match value {
                    GenericArgument::Const(expr) if !one_tree => quote!(@const #prim { #expr }),
                    value => quote!(@const #prim #value),
                }
            }
        }
    }

    /// The call as a type, with the macro at `mac`.
    fn into_type(self, mac: Path) -> Type {
        Type::Macro(TypeMacro {
            mac: Macro {
                path: mac,
                bang_token: Default::default(),
                delimiter: MacroDelimiter::Paren(Default::default()),
                tokens: self.tokens(),
            },
        })
    }
}

/// Gives the call `call` the location of the type `original` that it replaces, so that an error of
/// rustc in the copy points at `original` (on rustc 1.94 and newer). Each token keeps its own name
/// resolution (`Span::located_at()`): `T`, `'a`, `Self` and `$crate` mean what they meant. The
/// macro path takes the location of the first token of `original` and the closing delimiter that
/// of the last one, so the call spans the type (rustc takes that as the span of a call of a macro
/// of another crate); the tokens inside take the span of all of it (on stable Rust, the first
/// token only). A `call` that is not a macro is returned as it is.
///
/// The spans of `call` and of `original` are always of one kind. `proc-macro2` decides once for
/// the process whether it is inside a proc macro, and makes every span, whether the token comes
/// from a `parse_str()`, a `quote!` or the macro's input, of that kind, so `Span::located_at()`
/// cannot meet a compiler span and a fallback one (the case where it panics).
pub(crate) fn located_at(call: Type, original: &Type) -> Type {
    let mut mac = match call {
        Type::Macro(TypeMacro { mac }) => mac,
        call => return call,
    };
    let tokens = original.to_token_stream();
    let whole = tokens.span();
    let mut trees = tokens.into_iter();
    let first = match trees.next() {
        Some(tree) => tree.span(),
        None => return Type::Macro(TypeMacro { mac }),
    };
    let last = trees.last().map_or(first, |tree| tree.span());
    if let Some(colon) = &mut mac.path.leading_colon {
        colon.spans = colon.spans.map(|span| span.located_at(first));
    }
    for pair in mac.path.segments.pairs_mut() {
        let (segment, colon) = pair.into_tuple();
        let span = segment.ident.span().located_at(first);
        segment.ident.set_span(span);
        if let Some(colon) = colon {
            colon.spans = colon.spans.map(|span| span.located_at(first));
        }
    }
    mac.bang_token.spans = mac.bang_token.spans.map(|span| span.located_at(first));
    // The delimiter has the name resolution of the path, so that rustc joins them into one span.
    let head = match &mac.path.leading_colon {
        Some(colon) => colon.spans[0],
        None => mac.path.segments[0].ident.span(),
    };
    mac.delimiter = MacroDelimiter::Paren(token::Paren(head.located_at(last)));
    mac.tokens = located_tokens(mac.tokens, whole);
    Type::Macro(TypeMacro { mac })
}

/// `tokens` with the place of each token (and the delimiters of each group) that of `place`.
fn located_tokens(tokens: TokenStream, place: Span) -> TokenStream {
    use proc_macro2::Group;
    tokens
        .into_iter()
        .map(|tree| match tree {
            TokenTree::Group(group) => {
                let mut new = Group::new(group.delimiter(), located_tokens(group.stream(), place));
                new.set_span(group.span().located_at(place));
                TokenTree::Group(new)
            }
            TokenTree::Ident(mut ident) => {
                ident.set_span(ident.span().located_at(place));
                TokenTree::Ident(ident)
            }
            TokenTree::Punct(mut punct) => {
                punct.set_span(punct.span().located_at(place));
                TokenTree::Punct(punct)
            }
            TokenTree::Literal(mut literal) => {
                literal.set_span(literal.span().located_at(place));
                TokenTree::Literal(literal)
            }
        })
        .collect()
}

/// Visits the types of the call `mac` (the host, then the arguments, or the value of a const) and
/// returns `true`; `false` if `mac` is no call.
pub(crate) fn visit_call<V>(mac: &Macro, visitor: &mut V) -> bool
where
    V: for<'ast> Visit<'ast>,
{
    match Call::parse(mac) {
        Some(Call::Entry { host, args, .. }) => {
            visitor.visit_type(&host);
            for arg in &args {
                visitor.visit_type(arg);
            }
            true
        }
        Some(Call::Const { value, .. }) => {
            visitor.visit_generic_argument(&value);
            true
        }
        None => false,
    }
}

/// Visits the types of the call `mac` as [`visit_call()`] does, writes them back, and returns
/// `true`; `false` if `mac` is no call.
pub(crate) fn visit_call_mut(mac: &mut Macro, visitor: &mut impl VisitMut) -> bool {
    let mut call = match Call::parse(mac) {
        Some(call) => call,
        None => return false,
    };
    match &mut call {
        Call::Entry { host, args, .. } => {
            visitor.visit_type_mut(host);
            for arg in args {
                visitor.visit_type_mut(arg);
            }
        }
        Call::Const { value, .. } => visitor.visit_generic_argument_mut(value),
    }
    mac.tokens = call.tokens();
    true
}

/// Folds the types of the call `mac` as [`visit_call()`] visits them, or returns `mac` as `Err` if
/// it is no call.
pub(crate) fn fold_call<F: Fold>(mac: Macro, folder: &mut F) -> std::result::Result<Macro, Macro> {
    let call = match Call::parse(&mac) {
        Some(Call::Entry {
            digits,
            host,
            key,
            args,
        }) => Call::Entry {
            digits,
            host: folder.fold_type(host),
            key,
            args: args.into_iter().map(|arg| folder.fold_type(arg)).collect(),
        },
        Some(Call::Const { prim, value }) => Call::Const {
            prim,
            value: folder.fold_generic_argument(value),
        },
        None => return Err(mac),
    };
    Ok(Macro {
        tokens: call.tokens(),
        ..mac
    })
}

/// The Repeater impl of one entry, in parts.
///
/// [`LeakerResult::repeater_impls()`](crate::LeakerResult::repeater_impls) returns them.
/// [`ToTokens`] and `ItemImpl::from()` write the whole impl:
/// `impl #generics #path for #self_ty #where { type Type = #ty; }`. They add the `KEY`
/// ([`Projection::key()`] of [`entry`](RepeaterImpl::entry)) as the last argument of
/// [`path`](RepeaterImpl::path). The tokens of `type Type = ..;` are at the place of the leaked
/// type, so an error of rustc at that item (E0446, a bound) points at the leaked type.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(Rel);));
/// let result = leaker.result();
///
/// let projection = Projection::new(parse_quote!(crate::__repeater), 7);
/// let r = result.repeater_impls(&projection).remove(0);
///
/// // `ToTokens` writes the `KEY` of the entry 0 of the id 7.
/// let key = projection.key(r.entry);
/// let imp: ItemImpl = parse_quote!(#r);
/// assert_eq!(imp, parse_quote! {
///     impl crate::__repeater::Repeater9<(), #key> for () {
///         type Type = Rel;
///     }
/// });
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RepeaterImpl {
    /// The entry that the impl is for.
    ///
    /// ```ignore
    /// // In crate a: `Rel` is the entry 0.
    /// pub struct S { a: Rel }
    ///
    /// // `entry` of the impl of `Rel`:
    /// EntryId(0)
    /// ```
    pub entry: EntryId,
    /// The generics of the impl, with its where clause.
    ///
    /// Lifetimes come first, then types (the parameter for `Self`, if any, last), then consts, as
    /// rustc before 1.59 requires.
    pub generics: Generics,
    /// The type that the impl is for, as the call of the entry writes its host
    /// ([`Projection::of()`]):
    ///
    /// - `()` for an entry whose call has the host `()`: it needs no `Self`, or it is of a `pub`
    ///   item's own `Self` ([`SelfRequirement::Public`]). The impl declares no parameter for it.
    /// - the type of a [`SelfRequirement::Type`].
    /// - else the parameter `__S` (`__S0`, .. if the impl uses the name), which the generics
    ///   declare.
    pub self_ty: Type,
    /// The path of the trait of the entry in the Repeater module, with the first argument (the
    /// tuple of `ARGS` of [`Projection::of()`]), without the `KEY`.
    ///
    /// In the argument, `Self` is the self type of the impl (`&'a __S` for `Self: 'a`), but for
    /// [`SelfRequirement::Public`] the arguments of the item's type (`&'a (&'b (), T,)` for
    /// `S<'b, T>`), as [`Projection::of()`] writes them. A const generic names the slot of its type
    /// in `Repeater0`.
    ///
    /// ```ignore
    /// // In crate a, with the module at `crate::__repeater`: the entry `Wrap<T>`.
    /// pub struct S<T> { a: Wrap<T> }
    ///
    /// // `path` of its impl, in the trait that the entry's digits choose:
    /// crate::__repeater::Repeater9<(T,)>
    /// ```
    pub path: Path,
    /// The leaked type: the `Type` of the impl. For [`SelfRequirement::Public`], `Self` is the
    /// item's type in it, and in `generics`.
    pub ty: Type,
    /// The [`id`](Projection::id) of the [`Projection`] given to `repeater_impls()`: the high bits
    /// of the `KEY`.
    pub(crate) id: u64,
}

/// Writes the whole impl, with the `KEY` (see [`RepeaterImpl`]).
impl ToTokens for RepeaterImpl {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let imp: ItemImpl = self.clone().into();
        imp.to_tokens(tokens);
    }
}

impl RepeaterImpl {
    /// `path` with the `KEY` of the entry as its last argument.
    fn path_with_key(&self) -> Path {
        let key = key_of(self.id, self.entry);
        let mut path = self.path.clone();
        if let Some(PathArguments::AngleBracketed(args)) = path
            .segments
            .last_mut()
            .map(|segment| &mut segment.arguments)
        {
            args.args.push(parse_quote!(#key));
        }
        path
    }
}

/// Builds the whole impl, with the `KEY` (see [`RepeaterImpl`]).
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(Wrap<Self>);));
/// let result = leaker.result();
/// let projection = Projection::new(parse_quote!(crate::__repeater), 7);
/// let r = result.repeater_impls(&projection).remove(0);
/// let key = projection.key(r.entry);
/// // `Self` is `S`: the impl is for it.
/// let expected: ItemImpl = parse_quote! {
///     impl crate::__repeater::Repeater9<(), #key> for S { type Type = Wrap<Self>; }
/// };
/// assert_eq!(ItemImpl::from(r), expected);
/// ```
impl From<RepeaterImpl> for ItemImpl {
    fn from(r: RepeaterImpl) -> Self {
        let path = r.path_with_key();
        let ty = r.ty;
        ItemImpl {
            attrs: Vec::new(),
            defaultness: None,
            unsafety: None,
            impl_token: Default::default(),
            generics: r.generics,
            trait_: Some((None, path, Default::default())),
            self_ty: Box::new(r.self_ty),
            brace_token: Default::default(),
            items: vec![ImplItem::Type(located_type_item(ty))],
        }
    }
}

/// The item `type Type = #ty;` of a Repeater impl, with `type`, `Type`, `=` and `;` at the place
/// of `ty`, so that an error of rustc at the item (E0446 for a type less visible than the impl,
/// a bound that the type does not meet) points at `ty`. Each token keeps its own name resolution
/// (`Span::located_at()`); the tokens of `ty` keep their spans. The spans of `ty` and of the new
/// tokens are of one kind (see [`located_at()`]).
fn located_type_item(ty: Type) -> ImplItemType {
    let place = ty.span();
    let mut item: ImplItemType = parse_quote!(type Type = #ty;);
    item.type_token.span = item.type_token.span.located_at(place);
    item.ident.set_span(item.ident.span().located_at(place));
    item.eq_token.spans = item.eq_token.spans.map(|span| span.located_at(place));
    item.semi_token.spans = item.semi_token.spans.map(|span| span.located_at(place));
    item
}

impl Projection {
    /// The Repeater impl of `entry`, whose type is `entry_ty` and whose context is `context`:
    /// `Referrer::repeater_impls()` makes one for each entry. It is in the trait that the digits of
    /// the entry choose ([`digit_class()`]).
    pub(crate) fn impl_of(
        &self,
        entry: EntryId,
        entry_ty: &Type,
        context: &Context,
    ) -> RepeaterImpl {
        // The type the impl is for, `Self` as the impl writes it, and the parameter to declare with
        // its bound. An entry whose call has the host `()` (`Projection::of()` decides it by the
        // same test) has an impl for `()` and no parameter. For an entry of a `pub` item's own
        // `Self` the impl writes the item's type for `Self`.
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
                Some(SelfRequirement::Type(ty)) => (ty.clone(), parse_quote!(Self), None),
                requirement => {
                    let ident = self_param(
                        entry_ty,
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
                let ty = replace.fold_type(entry_ty.clone());
                (ty, replace.fold_generics(context.generics.clone()))
            }
            _ => (entry_ty.clone(), context.generics.clone()),
        };
        let params: Vec<GenericParam> = generics.params.iter().cloned().collect();
        let outlived = match &context.self_ty {
            Some(SelfRequirement::Public(item)) => public_self_tuple(item, &params),
            _ => self_in_impl.clone(),
        };
        // It cannot fail: what `Self: 'a` names is a parameter, `Self` or the tuple of the arguments
        // of a `pub` item's type, never a trait object (`UnboundedTraitObject`), and no context of
        // an entry has a const without a slot (`UnsupportedConstType`): the analysis leaves such a
        // type unleaked, and the parser refuses one.
        let mut elems = encode_entry_args(
            &params,
            &outlived,
            &context.self_outlives,
            Slots::Trait(&self.trait_path(0)),
        )
        .unwrap_or_else(|error| {
            unreachable!(
                "the impl of an entry has `Self` as a parameter, a type or a tuple, and every \
                 const of its context has a slot: {}",
                error
            )
        });
        elems.extend(encode_implied(&context.implied, &params));
        let args = Type::Tuple(TypeTuple {
            paren_token: Default::default(),
            elems: with_trailing_comma(elems),
        });
        let mut declared = without_encoded_bounds(&generics);
        if let Some((ident, bound)) = param {
            // The `Self` of a struct, an enum or a union is a `Sized` type, and the bounds may need
            // it (`(Self, u8)`, `Vec<Self>`), so the parameter of `SelfRequirement::Any` is
            // `Sized` where they do. Else it is `?Sized`: rustc before 1.70 cannot prove `S<T>:
            // Sized` for the copy of a struct whose last field is the path through this impl, if
            // the impl needs `__S: Sized` (E0275: the type needs the impl, which needs the type).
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
        let mut path = self.trait_path(digit_class(&hash_digits(self.id, entry)));
        if let Some(last) = path.segments.last_mut() {
            last.arguments = PathArguments::AngleBracketed(parse_quote!(<#args>));
        }
        RepeaterImpl {
            entry,
            generics: declared,
            self_ty,
            path,
            ty,
            id: self.id,
        }
    }
}

/// The parameter that stands for `Self` in the impl of an entry of the type `ty` and the context
/// `context`: `ident`, unless the type, the generics of the context, its bound or the start of the
/// path `repeater` (of the module) use that name (E0403, or taken for that generic), else the first
/// of `ident0`, `ident1`, .. that they do not.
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
