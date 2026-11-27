//! What the copy may write as it is: the [`Allow`] trait, the [`Rules`] that build one, and the
//! filter that applies it to errors; and the [`ReferrerError`] that [`Referrer::finish()`] returns.

#[cfg(doc)]
use crate::error::Reason;
use crate::error::{Assumption, ErrorItem, Syntax};
#[cfg(doc)]
use crate::leaker::Leaker;
#[cfg(doc)]
use crate::referrer::Referrer;
use crate::util::{is_std_crate_path, known_head, self_head, without_arguments, Known};
use proc_macro2::TokenStream;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use syn::punctuated::Pair;
use syn::*;
use template_quote::ToTokens;

/// Where in an item a path or an error is: [`Allow::allow()`] is asked at a place, and
/// [`ErrorItem::place`] is the place of an error. See the example there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Place {
    /// In a value or a body that [`Leaker::check_values`](crate::Leaker::check_values) or
    /// [`Leaker::check_bodies`](crate::Leaker::check_bodies) reads: the value of a const or a
    /// static, the body of a function, a default value or body of a trait. Not an enum
    /// discriminant.
    pub in_value: bool,
    /// In a default: a default value or body of a trait, or the default of a generic parameter
    /// (`U = Rel<'_>`).
    pub in_default: bool,
}

/// A rule that says what the copy may assume where crate B writes it. Give it to
/// [`Leaker::with_rule()`](crate::Leaker::with_rule) or to [`Referrer::assume()`].
///
/// `allow(assumption, place)` returns `true` if the rule vouches for `assumption` at `place`: you
/// promise that it holds in the copy. For [`Assumption::Resolves`] of an absolute path, that the
/// crate is the same in crate B.
///
/// The Leaker asks the rule about each relative path, and about each absolute path in a type
/// (except `::core::..` and `$crate::..`), as [`Assumption::Resolves`] of the path alone, without
/// its generic arguments (they are analyzed on their own). It writes a path that the rule vouches
/// for as written, and does not leak it. It does not ask about a path that starts with `Self`, a
/// generic in scope, or a name that a block declares, nor about the other assumptions.
///
/// A question is the assumption, as written (`r#` and a leading `::` count; spans do not), and the
/// place. The answer may depend only on the question: in one call, the Leaker asks each question at
/// most once, and gives its other occurrences the same answer. So the rule should be pure. A call
/// may leave out a question whose answer cannot change the result. If the rule panics, the call to
/// the Leaker is rolled back and panics.
///
/// [`Referrer::assume()`] asks the rule at the [`place`](ErrorItem::place) of each error, about
/// each of its [`assumptions`](ErrorItem::assumptions) (never about a path that starts with
/// `Self`). It drops an error if the rule vouches for each; else the error stays without them. It never drops an
/// error without assumptions, which only a `Self` in a scope entered with
/// [`Leaker::enter_impl()`](crate::Leaker::enter_impl) gives ([`Reason::BoundCycle`]). The Leaker
/// drops errors in the same way when its outermost call returns. It also asks the rule about each
/// path in an entry that needs no `Self`, at every [`Place`], and removes the entry if the rule
/// vouches for all of them.
///
/// `()` vouches for nothing, a closure `Fn(&Assumption, Place) -> bool` is a rule, and `(A, B)`
/// vouches for what either does. [`Rules`] builds the common rules. A closure needs the type of
/// its first parameter (`|assumption: &Assumption, _| ..`) wherever you give it (E0282, E0631);
/// [`Rules::or_if()`] needs none.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// // You promise that `::serde` is the same crate in crate B.
/// let rule = Rules::new().or_if(|assumption, _| assumption.starts_with(&parse_quote!(::serde)));
/// let mut leaker = Leaker::with_rule(rule);
/// leaker.intern_struct(&parse_quote!(struct S { a: ::serde::Value, b: MyType }));
/// // Only `MyType` is leaked.
/// assert_eq!(leaker.into_referrer().iter().count(), 1);
/// ```
pub trait Allow {
    /// Returns `true` if the rule vouches for `assumption` at `place`.
    fn allow(&self, assumption: &Assumption, place: Place) -> bool;
}

/// Vouches for nothing.
impl Allow for () {
    fn allow(&self, _: &Assumption, _: Place) -> bool {
        false
    }
}

impl<F: Fn(&Assumption, Place) -> bool> Allow for F {
    fn allow(&self, assumption: &Assumption, place: Place) -> bool {
        self(assumption, place)
    }
}

/// Vouches for what either does.
impl<A: Allow, B: Allow> Allow for (A, B) {
    fn allow(&self, assumption: &Assumption, place: Place) -> bool {
        self.0.allow(assumption, place) || self.1.allow(assumption, place)
    }
}

/// The built-in rules and your own, as one [`Allow`]: it vouches for what any of them does.
///
/// Each method sets a flag and returns the same type, so a choice at run time keeps one type.
/// [`or()`] and [`or_if()`] add a rule of your own and change `A`. The built-in path rules vouch
/// only for an [`Assumption::Resolves`] of a path without generic arguments, as the Leaker asks;
/// [`values()`](Rules::values) and [`defaults()`](Rules::defaults) vouch for every assumption at
/// their place.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// # let flag = true;
/// let mut rules = Rules::new().primitive();
/// if flag {
///     rules = rules.prelude(); // the same type
/// }
/// let (u8_ty, vec) = (Assumption::Resolves(parse_quote!(u8)), Assumption::Resolves(parse_quote!(Vec)));
/// assert!(rules.allow(&u8_ty, Place::default()) && rules.allow(&vec, Place::default()));
/// // A path rule does not vouch for a projection.
/// let projection = Assumption::ProjectionResolves(parse_quote!(<u8>::X));
/// assert!(!rules.allow(&projection, Place::default()));
/// ```
///
/// [`or()`]: Rules::or
/// [`or_if()`]: Rules::or_if
#[derive(Clone, Debug, Default)]
#[must_use]
pub struct Rules<A = ()> {
    primitive: bool,
    prelude: bool,
    std_crates: bool,
    external_crates: bool,
    crate_paths: bool,
    values: bool,
    defaults: bool,
    custom: A,
}

impl Rules {
    /// Creates rules that vouch for nothing.
    pub fn new() -> Self {
        Self::default()
    }
}

impl<A> Rules<A> {
    /// Allows the paths that start with a primitive type (`bool`, `char`, `str`, `u8` to `u128`,
    /// `usize`, `i8` to `i128`, `isize`, `f32`, `f64`). You promise that the copy does not shadow
    /// them; [`Referrer::assertions()`] checks crate A.
    pub fn primitive(mut self) -> Self {
        self.primitive = true;
        self
    }

    /// Allows the paths that start with a name of the prelude of every edition, as of Rust 1.56:
    /// `Box`, `Option`, `Some`, `None`, `Result`, `Ok`, `Err`, `String`, `Vec`, `drop`, `Copy`,
    /// `Send`, `Sized`, `Sync`, `Unpin`, `Drop`, `Fn`, `FnMut`, `FnOnce`, `Clone`, `PartialEq`,
    /// `PartialOrd`, `Eq`, `Ord`, `AsRef`, `AsMut`, `Into`, `From`, `Default`, `Iterator`,
    /// `Extend`, `IntoIterator`, `DoubleEndedIterator`, `ExactSizeIterator`, `ToOwned`, `ToString`.
    /// You promise that the copy does not shadow them.
    ///
    /// The names of later preludes are not allowed, as the copy may use an older edition or Rust:
    /// `TryFrom`, `TryInto`, `FromIterator`, `Future`, `IntoFuture`, `size_of`, `size_of_val`,
    /// `align_of`, `align_of_val`. The help of their errors gives their absolute paths.
    ///
    /// A derive is a name like any other: this allows `#[derive(Clone, Copy, Default, Eq, Ord,
    /// PartialEq, PartialOrd)]`, but not `Debug` or `Hash`, whose traits are not in the prelude.
    /// Without this rule, `Clone` in `trait Tr: Clone` and `Sized` in `Self: Sized` are errors (a
    /// bare `?Sized` needs no rule).
    pub fn prelude(mut self) -> Self {
        self.prelude = true;
        self
    }

    /// Allows the paths that start with `std`, `core` or `alloc`, relative (`std::vec::Vec`) or
    /// absolute (`::std::vec::Vec`). In the Leaker, they are then no entries, and the copy writes
    /// them as written.
    ///
    /// You promise that the copy does not shadow the relative names. An absolute `::core` path
    /// needs no rule: it is never an entry. [`external_crates()`](Rules::external_crates) allows
    /// every absolute path.
    pub fn std_crates(mut self) -> Self {
        self.std_crates = true;
        self
    }

    /// Allows every absolute path (`::foo::X`), `::std` included. In the Leaker, a type of another
    /// crate is then no entry, and the copy writes it as written. You promise that each crate is
    /// the same crate in crate B.
    pub fn external_crates(mut self) -> Self {
        self.external_crates = true;
        self
    }

    /// Allows the paths that start with `crate`.
    ///
    /// Use it only if the copy is in the same crate as the item: in another crate, `crate::Foo`
    /// names another type.
    pub fn crate_paths(mut self) -> Self {
        self.crate_paths = true;
        self
    }

    /// Vouches for every assumption in a value or a body ([`Place::in_value`]): the copy writes
    /// every relative path there as written, the type of a `let` too, instead of leaking it. It
    /// changes nothing unless [`Leaker::check_values`](crate::Leaker::check_values) or
    /// [`Leaker::check_bodies`](crate::Leaker::check_bodies) is on.
    pub fn values(mut self) -> Self {
        self.values = true;
        self
    }

    /// Vouches for every assumption in a default ([`Place::in_default`]): the copy writes every
    /// relative path in a default as written (`U = Rel<'_>`, `T = Wrap<Self>`) instead of leaking
    /// it.
    pub fn defaults(mut self) -> Self {
        self.defaults = true;
        self
    }

    /// Adds `rule`: the rules then vouch for what it does too. For a closure, use
    /// [`or_if()`](Rules::or_if), which needs no type annotations.
    pub fn or<B: Allow>(self, rule: B) -> Rules<(A, B)> {
        Rules {
            primitive: self.primitive,
            prelude: self.prelude,
            std_crates: self.std_crates,
            external_crates: self.external_crates,
            crate_paths: self.crate_paths,
            values: self.values,
            defaults: self.defaults,
            custom: (self.custom, rule),
        }
    }

    /// Adds the closure `rule`, like [`or()`](Rules::or).
    pub fn or_if<F: Fn(&Assumption, Place) -> bool>(self, rule: F) -> Rules<(A, F)> {
        self.or(rule)
    }

    /// Returns `true` if a built-in path rule allows the bare `path`.
    fn allows_path(&self, path: &Path) -> bool {
        path.segments.pairs().all(|seg| seg.value().arguments.is_none())
            // The name that the path starts with is looked up once, for both options.
            && (((self.primitive || self.prelude)
                && match known_head(path) {
                    Some(Known::Primitive) => self.primitive,
                    Some(Known::Prelude) => self.prelude,
                    _ => false,
                })
                || (self.std_crates && is_std_crate_path(path))
                || (self.external_crates && path.leading_colon.is_some())
                || (self.crate_paths && is_crate_path(path)))
    }
}

impl<A: Allow> Allow for Rules<A> {
    fn allow(&self, assumption: &Assumption, place: Place) -> bool {
        (self.values && place.in_value)
            || (self.defaults && place.in_default)
            || matches!(assumption, Assumption::Resolves(path) if self.allows_path(path))
            || self.custom.allow(assumption, place)
    }
}

/// Returns `true` if `path` is relative and starts with `crate`.
fn is_crate_path(path: &Path) -> bool {
    path.leading_colon.is_none()
        && path
            .segments
            .pairs()
            .next()
            .map_or(false, |seg| seg.value().ident == "crate")
}

/// The number of [`Place`]s.
const PLACES: usize = 4;

/// Every [`Place`]: where a type that a copy writes as written may be, when it is not known where.
/// A field that `Place` gains is a place of its own here (and in [`slot()`]).
pub(crate) const ALL_PLACES: [Place; PLACES] = [
    Place {
        in_value: false,
        in_default: false,
    },
    Place {
        in_value: false,
        in_default: true,
    },
    Place {
        in_value: true,
        in_default: false,
    },
    Place {
        in_value: true,
        in_default: true,
    },
];

/// The slot in [`Answers::paths`] of the questions about a path at `place`.
fn slot(place: Place) -> usize {
    // A field that `Place` gains must be part of the slot.
    let Place {
        in_value,
        in_default,
    } = place;
    usize::from(in_value) * 2 + usize::from(in_default)
}

/// The answers of the rule during one call of the [`Leaker`], so that it is asked each question
/// (see [`Allow`]) at most once.
#[derive(Default)]
pub(crate) struct Answers {
    /// The answers about [`Assumption::Resolves`] of a path without generic arguments, by the place
    /// ([`slot()`]), then by the names of the path as written: its leading `::` and the `Display`
    /// of each name, joined by `::`.
    paths: [HashMap<String, bool, BuildHasherDefault<Fnv>>; PLACES],
    /// The answers about the other assumptions ([`Answers::allow_assumption()`]), by the place and
    /// the word and tokens of the assumption.
    others: HashMap<(Place, String), bool>,
    /// The text of the path being looked up.
    text: String,
}

impl Answers {
    /// Returns `true` if `rule` vouches at `place` for [`Assumption::Resolves`] of the path of
    /// `cause` (one with a path) without its generic arguments, as the analysis asks.
    pub(crate) fn allow<A: Allow + ?Sized>(
        &mut self,
        rule: &A,
        cause: &Syntax,
        place: Place,
    ) -> bool {
        match cause.path() {
            Some(path) => self.allow_path(rule, path, None, place),
            None => false,
        }
    }

    /// Like [`Answers::allow()`] for an assumption of an error, which [`filter()`] asks about: a
    /// [`Assumption::Resolves`] without generic arguments is the question of the analysis, any
    /// other one is a question of its own, by its tokens.
    pub(crate) fn allow_assumption<A: Allow + ?Sized>(
        &mut self,
        rule: &A,
        assumption: &Assumption,
        place: Place,
    ) -> bool {
        let ask = || rule.allow(assumption, place);
        match assumption {
            Assumption::Resolves(path)
                if path.segments.iter().all(|seg| seg.arguments.is_none()) =>
            {
                self.answer(path, None, place, ask)
            }
            _ => {
                let key = (
                    place,
                    format!("{} {}", assumption.word(), assumption.to_token_stream()),
                );
                if let Some(&allowed) = self.others.get(&key) {
                    return allowed;
                }
                let allowed = ask();
                self.others.insert(key, allowed);
                allowed
            }
        }
    }

    /// Returns `true` if `rule` vouches at `place` for [`Assumption::Resolves`] of `path` without
    /// its generic arguments, which is made only if the rule is asked. `first` is the text of the
    /// first name of `path`, if known.
    pub(crate) fn allow_path<A: Allow + ?Sized>(
        &mut self,
        rule: &A,
        path: &Path,
        first: Option<&str>,
        place: Place,
    ) -> bool {
        self.answer(path, first, place, || {
            if path.segments.iter().all(|seg| seg.arguments.is_none()) {
                rule.allow(&Assumption::Resolves(path.clone()), place)
            } else {
                rule.allow(&Assumption::Resolves(without_arguments(path)), place)
            }
        })
    }

    /// The answer about the path `path` at `place`: the known one, or what `ask` returns. `first`
    /// is the text of its first name, if known.
    fn answer(
        &mut self,
        path: &Path,
        first: Option<&str>,
        place: Place,
        ask: impl FnOnce() -> bool,
    ) -> bool {
        use std::fmt::Write;
        let Answers { paths, text, .. } = self;
        let text = match first {
            Some(first) if path.leading_colon.is_none() && path.segments.len() == 1 => first,
            _ => {
                text.clear();
                for (index, seg) in path.segments.pairs().map(Pair::into_value).enumerate() {
                    if index > 0 || path.leading_colon.is_some() {
                        text.push_str("::");
                    }
                    match first {
                        Some(first) if index == 0 => text.push_str(first),
                        _ => {
                            let _ = write!(text, "{}", seg.ident);
                        }
                    }
                }
                text.as_str()
            }
        };
        let known = &mut paths[slot(place)];
        if let Some(&allowed) = known.get(text) {
            return allowed;
        }
        let allowed = ask();
        known.insert(text.to_string(), allowed);
        allowed
    }
}

/// The FNV-1a hash, for the short texts of [`Answers`].
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// Returns `true` if `ask` (a rule) vouches for `assumption`, one of
/// [`ErrorItem::assumptions`], at `place`. A path that starts with `Self` is not vouched for, and
/// `ask` is not asked about it.
fn vouches(
    ask: &mut impl FnMut(&Assumption, Place) -> bool,
    assumption: &Assumption,
    place: Place,
) -> bool {
    !matches!(assumption, Assumption::Resolves(path) if self_head(path).is_some())
        && ask(assumption, place)
}

/// Drops the errors whose assumptions `ask` (a rule) vouches for, each of them; an error without
/// assumptions stays. An error that stays loses the assumptions that the rule vouches for, so that
/// rules given one after the other add up as they do in one set (also in the serialized error,
/// which carries its assumptions).
pub(crate) fn filter(
    ask: &mut impl FnMut(&Assumption, Place) -> bool,
    errors: &mut Vec<ErrorItem>,
) {
    errors.retain(|error| {
        let place = error.place;
        error.assumptions.is_empty()
            || !error
                .assumptions
                .iter()
                .all(|assumption| vouches(ask, assumption, place))
    });
    for error in errors.iter_mut() {
        let place = error.place;
        error
            .assumptions
            .retain(|assumption| !vouches(ask, assumption, place));
    }
}

/// The errors that [`Referrer::finish()`] returns: at least one, in the order found.
///
/// - It reads as a slice of [`ErrorItem`]s (`len()`, `[0]`, `iter()`), or as a `Vec` with
///   [`into_vec()`](ReferrerError::into_vec).
/// - It is a `std::error::Error` whose text is the messages of the errors, one per line.
/// - [`ToTokens`] writes a `compile_error!` for each error.
/// - `From` makes one [`syn::Error`] of them, so a proc macro can use `?`.
///
/// ```
/// # use {syn::*, type_leak::*};
/// # use template_quote::ToTokens;
/// fn analyze(item: &ItemStruct) -> Result<Referrer> {
///     let mut leaker = Leaker::new();
///     leaker.intern_struct(item);
///     let referrer = leaker.into_referrer();
///     referrer.clone().finish()?;
///     Ok(referrer)
/// }
///
/// let item = parse_quote!(struct S(MyType<'_>, Other<'_>););
/// let error = analyze(&item).unwrap_err();
/// // One error for each of the two types, in the order found.
/// assert_eq!(error.into_iter().count(), 2);
///
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&item);
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// assert_eq!(errors.len(), 2);
/// assert_eq!(errors[0].syntax.to_string(), "MyType < '_ >");
/// assert_eq!(
///     errors.to_string(),
///     "use absolute path: 'MyType<'_>'\nuse absolute path: 'Other<'_>'"
/// );
/// // `compile_error!` for each error.
/// assert_eq!(errors.to_token_stream().to_string().matches("compile_error").count(), 2);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferrerError(pub(crate) Vec<ErrorItem>);

impl ReferrerError {
    /// Returns the errors, in the order found. The vector is never empty.
    ///
    /// ```
    /// # use {syn::*, type_leak::*};
    /// let mut leaker = Leaker::new();
    /// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>);));
    /// let errors: Vec<ErrorItem> = leaker.into_referrer().finish().unwrap_err().into_vec();
    /// assert_eq!(errors.len(), 1);
    /// ```
    pub fn into_vec(self) -> Vec<ErrorItem> {
        self.0
    }
}

/// Reads the errors as a slice: `errors.len()`, `errors[0]`, `errors.iter()`, `&errors` as
/// `&[ErrorItem]`.
///
/// ```
/// # use {syn::*, type_leak::*};
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>);));
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// let slice: &[ErrorItem] = &errors;
/// assert_eq!(slice.len(), 1);
/// assert_eq!(errors[0].reason, Reason::ElidedLifetime);
/// ```
impl std::ops::Deref for ReferrerError {
    type Target = [ErrorItem];

    fn deref(&self) -> &[ErrorItem] {
        &self.0
    }
}

/// Goes through the errors, in the order found.
///
/// ```
/// # use {syn::*, type_leak::*};
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>);));
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// let assumptions: Vec<Vec<Assumption>> = errors.into_iter().map(|e| e.assumptions).collect();
/// assert_eq!(assumptions, [[Assumption::Resolves(parse_quote!(MyType))]]);
/// ```
impl IntoIterator for ReferrerError {
    type Item = ErrorItem;
    type IntoIter = std::vec::IntoIter<ErrorItem>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

/// Goes through the errors by reference, in the order found.
///
/// ```
/// # use {syn::*, type_leak::*};
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>);));
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// let mut count = 0;
/// for error in &errors {
///     assert_eq!(error.reason, Reason::ElidedLifetime);
///     count += 1;
/// }
/// assert_eq!(count, 1);
/// ```
impl<'a> IntoIterator for &'a ReferrerError {
    type Item = &'a ErrorItem;
    type IntoIter = std::slice::Iter<'a, ErrorItem>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// Writes the messages of the errors, one per line.
///
/// ```
/// # use {syn::*, type_leak::*};
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>, Other<'_>);));
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// assert_eq!(
///     errors.to_string(),
///     "use absolute path: 'MyType<'_>'\nuse absolute path: 'Other<'_>'"
/// );
/// ```
impl std::fmt::Display for ReferrerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (ix, error) in self.0.iter().enumerate() {
            if ix > 0 {
                f.write_str("\n")?;
            }
            std::fmt::Display::fmt(error, f)?;
        }
        Ok(())
    }
}

/// Lets `?` pass the errors of `finish()` on as a `Box<dyn Error>`.
///
/// ```
/// # use {syn::*, type_leak::*};
/// fn analyze(item: &ItemStruct) -> std::result::Result<Referrer, Box<dyn std::error::Error>> {
///     let mut leaker = Leaker::new();
///     leaker.intern_struct(item);
///     let referrer = leaker.into_referrer();
///     referrer.clone().finish()?;
///     Ok(referrer)
/// }
/// let error = analyze(&parse_quote!(struct S(MyType<'_>);)).unwrap_err();
/// assert_eq!(error.to_string(), "use absolute path: 'MyType<'_>'");
/// ```
impl std::error::Error for ReferrerError {}

/// Writes the [`ErrorItem::to_compile_error()`] of each error, in the order found. To report the
/// errors from a proc macro with the nightly diagnostic, call [`ErrorItem::emit()`] for each.
///
/// ```
/// # use {syn::*, type_leak::*};
/// # use template_quote::ToTokens;
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>, Other<'_>);));
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// let written: proc_macro2::TokenStream =
///     errors.iter().map(|error| error.to_compile_error()).collect();
/// assert_eq!(errors.to_token_stream().to_string(), written.to_string());
/// ```
impl ToTokens for ReferrerError {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for error in &self.0 {
            tokens.extend(error.to_compile_error());
        }
    }
}

/// Makes one [`syn::Error`] of the errors: each error is converted as an [`ErrorItem`] is, and
/// they are joined in order with [`syn::Error::combine()`].
///
/// ```
/// # use {syn::*, type_leak::*};
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>, Other<'_>);));
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// let error = Error::from(errors);
/// let messages: Vec<String> = error.into_iter().map(|error| error.to_string()).collect();
/// assert_eq!(messages.len(), 2);
/// assert!(messages[0].contains("MyType"));
/// assert!(messages[1].contains("Other"));
/// ```
impl From<ReferrerError> for syn::Error {
    fn from(errors: ReferrerError) -> Self {
        let mut errors = errors.0.into_iter().map(syn::Error::from);
        // `ReferrerError` is never empty.
        let mut combined = errors
            .next()
            .expect("a ReferrerError holds at least one error");
        for error in errors {
            combined.combine(error);
        }
        combined
    }
}
