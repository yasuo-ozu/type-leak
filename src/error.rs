//! The errors of the analysis by the [`Leaker`]: an [`ErrorItem`] for each part of an item that
//! cannot be interned ([recovery](crate::Leaker#errors-and-recovery)), the [`Assumption`]s that
//! the copy makes for it, the rules that vouch for them ([`Allow`], [`Rules`]), and the
//! [`ReferrerError`] that [`Referrer::finish()`] returns.

use crate::analysis::Checked;
use crate::elided::{is_lifetimeless_std, std_without_lifetimes, Lifetimeless};
#[cfg(doc)]
use crate::leaker::Leaker;
#[cfg(doc)]
use crate::referrer::Referrer;
use crate::util::{
    absolute_example, has_lifetime_bound, ident_name, is_bare_self, is_std_crate_path, known_head,
    or_list, path_type, primitive_index, same_name, self_head, tidy, unwrap_type_group,
    without_arguments, Known, KNOWN_NAMES,
};
use proc_macro2::{Delimiter, Span, TokenStream, TokenTree};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::{Pair, Punctuated};
use syn::spanned::Spanned;
use syn::{
    braced, bracketed, parenthesized, token, Expr, ExprPath, Ident, Lifetime, LitStr, Path,
    PathArguments, Token, Type, TypeGroup, TypeParamBound, TypeParen, TypePath,
};
use template_quote::{quote, ToTokens};

/// A piece of syntax, as written, by its kind: what the analysis finds (a cause of a conflict) and
/// what a part of the Referrer is. Two are equal if they have the same kind and tokens. Spans and
/// spacing do not count, and `r#T` is `T`.
#[derive(Clone, Debug)]
pub(crate) enum Syntax {
    /// A type that must be leaked whole and cannot be (`MyType<'_, Rel>`), the type of a const
    /// parameter, or a type macro.
    Type(Type),
    /// The trait of a bound, a supertrait, a where predicate, an impl, a `dyn` or `impl` type, or
    /// of a qualified path in a value (`<u8 as Rel>::f()`).
    Trait(Path),
    /// An expression: a path in a const expression (an array length, a discriminant), or in a
    /// value or a body that the Leaker reads; or an expression that cannot be leaked (a closure in
    /// an array length). A path is an [`Expr::Path`], as written.
    Expr(Expr),
    /// The path of a macro call, with its `!` (`two!` in `[u8; two!()]`). A macro in the place of
    /// a type is a [`Syntax::Type`].
    Macro(Path),
    /// A lifetime: an elided one (`'_`), one of a method, or one that no scope declares.
    Lifetime(Lifetime),
    /// A path of unknown kind: the root of a `use`, a path in the tokens of a macro, a path that
    /// an attribute names.
    Unknown(Path),
    /// Syntax that the Leaker cannot read (`macro_rules!`, `use inner::*;`), a `mod` item (`mod
    /// name`, without its items), or syntax that no node holds: a bound with a binder
    /// (`for<'a> Fn(&'a u8)`) or in parentheses.
    Unreadable(TokenStream),
}

impl Syntax {
    /// The name of the kind in the serialized form of a part of the Referrer.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Syntax::Type(_) => "type",
            Syntax::Trait(_) => "trait",
            Syntax::Expr(_) => "expr",
            Syntax::Macro(_) => "macro",
            Syntax::Lifetime(_) => "lifetime",
            Syntax::Unknown(_) => "unknown",
            Syntax::Unreadable(_) => "unreadable",
        }
    }

    /// The cause that is the path of a type (`Rel`, `Self::Item`).
    pub(crate) fn type_path(path: &Path) -> Self {
        Syntax::Type(path_type(path))
    }

    /// The cause that is a path in an expression.
    pub(crate) fn expr_path(path: &Path) -> Self {
        Syntax::Expr(Expr::Path(ExprPath {
            attrs: Vec::new(),
            qself: None,
            path: path.clone(),
        }))
    }

    /// The cause that is the path expression `path`.
    pub(crate) fn of_expr_path(path: &ExprPath) -> Self {
        Syntax::Expr(Expr::Path(path.clone()))
    }

    /// The cause that is `Self`, as the mention of a type macro leaves it.
    pub(crate) fn self_type() -> Self {
        Syntax::Type(syn::parse_quote!(Self))
    }

    /// The cause as messages show it: as written, but a macro by its path (`two`, not `two !`).
    pub(crate) fn shown(&self) -> TokenStream {
        match self {
            Syntax::Macro(path) => path.to_token_stream(),
            other => other.to_token_stream(),
        }
    }

    /// Returns the path of the cause, as written, with its generic arguments.
    ///
    /// It is `Some` for a [`Syntax::Trait`], a [`Syntax::Macro`], a [`Syntax::Unknown`], and a
    /// [`Syntax::Type`] or [`Syntax::Expr`] that is a path without a qualified self type.
    pub(crate) fn path(&self) -> Option<&Path> {
        match self {
            Syntax::Type(Type::Path(TypePath { qself: None, path }))
            | Syntax::Trait(path)
            | Syntax::Macro(path)
            | Syntax::Unknown(path)
            | Syntax::Expr(Expr::Path(ExprPath {
                qself: None, path, ..
            })) => Some(path),
            _ => None,
        }
    }

    /// The cause of the same kind with the generic arguments of its path removed (`Rel`, not
    /// `Rel<u8>`): the path that the rule is asked about ([`Assumption::Resolves`]). A cause that
    /// is not a path stays as it is.
    pub(crate) fn bare(&self) -> Self {
        match self {
            Syntax::Type(Type::Path(TypePath { qself: None, path })) => {
                Syntax::type_path(&without_arguments(path))
            }
            Syntax::Trait(path) => Syntax::Trait(without_arguments(path)),
            Syntax::Macro(path) => Syntax::Macro(without_arguments(path)),
            Syntax::Unknown(path) => Syntax::Unknown(without_arguments(path)),
            Syntax::Expr(Expr::Path(ExprPath {
                qself: None, path, ..
            })) => Syntax::expr_path(&without_arguments(path)),
            other => other.clone(),
        }
    }

    /// Reads the cause of the kind `kind` from all of `input`.
    pub(crate) fn parse(kind: &Ident, input: ParseStream) -> syn::Result<Self> {
        let cause = match kind.to_string().as_str() {
            "type" => Syntax::Type(input.parse()?),
            "trait" => {
                // The sugar of `Fn(..) -> ..`, which `Path` leaves to its users.
                let mut path: Path = input.parse()?;
                let bare = path
                    .segments
                    .last()
                    .map_or(false, |seg| seg.arguments.is_empty());
                if bare && input.peek(token::Paren) {
                    let arguments = input.parse()?;
                    if let Some(seg) = path.segments.last_mut() {
                        seg.arguments = PathArguments::Parenthesized(arguments);
                    }
                }
                Syntax::Trait(path)
            }
            "expr" => {
                // A path is an expression path, also one that is not that of an expression
                // (`Rel<u8>` in a pattern), which is a path as a type has it. Else it is any
                // expression.
                let tokens: TokenStream = input.parse()?;
                match syn::parse2::<ExprPath>(tokens.clone()) {
                    Ok(path) => Syntax::Expr(Expr::Path(path)),
                    Err(_) => match syn::parse2::<Path>(tokens.clone()) {
                        Ok(path) => Syntax::expr_path(&path),
                        Err(_) => Syntax::Expr(syn::parse2(tokens)?),
                    },
                }
            }
            "macro" => {
                let path = input.parse()?;
                input.parse::<Token![!]>()?;
                Syntax::Macro(path)
            }
            "lifetime" => Syntax::Lifetime(input.parse()?),
            "unknown" => Syntax::Unknown(input.parse()?),
            "unreadable" => Syntax::Unreadable(input.parse()?),
            other => {
                return Err(syn::Error::new(
                    kind.span(),
                    format!("unknown kind `{}`", other),
                ))
            }
        };
        if input.is_empty() {
            Ok(cause)
        } else {
            Err(input.error("unexpected token in the cause"))
        }
    }
}

/// Writes the syntax as written, with its spans (a [`Syntax::Macro`] with its `!`).
impl ToTokens for Syntax {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Syntax::Type(ty) => ty.to_tokens(tokens),
            Syntax::Trait(path) | Syntax::Unknown(path) => path.to_tokens(tokens),
            // A path that a type holds (`Rel<u8>` in a pattern) is written as it is, whereas an
            // expression path would write its arguments with a turbofish (`Rel::<u8>`).
            Syntax::Expr(Expr::Path(path)) if path.qself.is_none() => {
                for attr in &path.attrs {
                    attr.to_tokens(tokens);
                }
                path.path.to_tokens(tokens);
            }
            Syntax::Expr(expr) => expr.to_tokens(tokens),
            Syntax::Macro(path) => {
                path.to_tokens(tokens);
                let span = path
                    .segments
                    .last()
                    .map_or_else(Span::call_site, |seg| seg.ident.span());
                token::Not(span).to_tokens(tokens);
            }
            Syntax::Lifetime(lifetime) => lifetime.to_tokens(tokens),
            Syntax::Unreadable(unreadable) => unreadable.to_tokens(tokens),
        }
    }
}

/// A token of a cause without its span and its spacing, an identifier without `r#`: what two causes
/// are compared by.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TokenText {
    /// The start of a group, with its opening delimiter.
    Open(char),
    /// The end of the group.
    Close,
    Ident(String),
    Punct(char),
    Literal(String),
}

impl TokenText {
    /// The tokens of `stream`.
    pub(crate) fn of(stream: TokenStream) -> Vec<TokenText> {
        let mut tokens = Vec::new();
        TokenText::collect(stream, &mut tokens);
        tokens
    }

    /// Appends the tokens of `stream`. A group without delimiters (what a macro leaves around a
    /// fragment) is no token: its content is.
    fn collect(stream: TokenStream, tokens: &mut Vec<TokenText>) {
        for tree in stream {
            match tree {
                TokenTree::Group(group) => {
                    let open = match group.delimiter() {
                        Delimiter::Parenthesis => '(',
                        Delimiter::Brace => '{',
                        Delimiter::Bracket => '[',
                        Delimiter::None => {
                            TokenText::collect(group.stream(), tokens);
                            continue;
                        }
                    };
                    tokens.push(TokenText::Open(open));
                    TokenText::collect(group.stream(), tokens);
                    tokens.push(TokenText::Close);
                }
                TokenTree::Ident(ident) => tokens.push(TokenText::Ident(ident_name(&ident))),
                TokenTree::Punct(punct) => tokens.push(TokenText::Punct(punct.as_char())),
                TokenTree::Literal(literal) => tokens.push(TokenText::Literal(literal.to_string())),
            }
        }
    }
}

impl Syntax {
    /// The tokens of the cause, apart from their spans and their spacing.
    fn canonical(&self) -> Vec<TokenText> {
        TokenText::of(self.to_token_stream())
    }
}

impl PartialEq for Syntax {
    fn eq(&self, other: &Self) -> bool {
        // Syntax equal by `==` has the same tokens, which are compared only if it is not.
        let same_syntax = match (self, other) {
            (Syntax::Type(a), Syntax::Type(b)) => a == b,
            (Syntax::Trait(a), Syntax::Trait(b))
            | (Syntax::Macro(a), Syntax::Macro(b))
            | (Syntax::Unknown(a), Syntax::Unknown(b)) => a == b,
            (Syntax::Expr(a), Syntax::Expr(b)) => a == b,
            (Syntax::Lifetime(a), Syntax::Lifetime(b)) => a == b,
            _ => false,
        };
        same_syntax || (self.kind() == other.kind() && self.canonical() == other.canonical())
    }
}

impl Eq for Syntax {}

impl Hash for Syntax {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind().hash(state);
        self.canonical().hash(state);
    }
}

/// What an assumption is looked up by in what the visitor of a Referrer writes as written
/// ([`Assumption::key()`]): a path by its names, other syntax by its tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    /// The names of a path without its arguments, without `r#`, joined by `::`, with a leading
    /// `::` if it has one (`::p::W`, `Rel`).
    Path(String),
    /// Tokens, as [`TokenText`] compares them.
    Tokens(Vec<TokenText>),
}

impl Key {
    /// The key of `path`, whatever its arguments.
    pub(crate) fn of_path(path: &Path) -> Key {
        let mut text = String::new();
        for (index, seg) in path.segments.iter().enumerate() {
            if index > 0 || path.leading_colon.is_some() {
                text.push_str("::");
            }
            text.push_str(&ident_name(&seg.ident));
        }
        Key::Path(text)
    }

    /// The key of `tokens`.
    pub(crate) fn of_tokens(tokens: TokenStream) -> Key {
        Key::Tokens(TokenText::of(tokens))
    }
}

/// What the copy assumes where crate B writes it; a rule ([`Allow`]) vouches for it.
///
/// An [`ErrorItem`] lists the assumptions of the syntax that the copy writes as written
/// ([`ErrorItem::assumptions`]). Two assumptions are equal if they are the same variant with the
/// same tokens. Spans and spacing do not count, and `r#T` is `T`. So a rule can compare an
/// assumption with `==` to one written by hand.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self, a: MyType<'_, Rel<u8>>); }));
/// let referrer = leaker.into_referrer();
/// // The copy writes `MyType` as written, and leaks `Rel<u8>`.
/// let error = &referrer.errors()[0];
/// assert_eq!(error.assumptions, [Assumption::Resolves(parse_quote!(MyType))]);
/// assert!(error.assumptions[0].starts_with(&parse_quote!(MyType)));
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
// `syn::Type` is large, and larger with proc-macro2's `span-locations` (which subcrate, a build
// dependency of tests/ui, turns on for the host). An error holds few assumptions.
#[allow(clippy::large_enum_variant)]
pub enum Assumption {
    /// The path, written as written, names the same item in crate B as where the Leaker read it.
    /// It has no generic arguments: they are analyzed on their own.
    Resolves(Path),
    /// The bare name (`LEN` in `W<LEN>`) names a type, not a const. Only the Leaker asks it (see
    /// [`Rules::bare_types()`]): no error has it.
    IsType(Path),
    /// The projection written as written (`Self::A`, `<::p::S>::X`) names the same type in crate B.
    ProjectionResolves(Type),
    /// The type that the path names declares no lifetime parameter, so the path hides none
    /// (`Wrapper` in `Fn(&u8, Self) -> Wrapper<u8>`). The path has no generic arguments. The copy
    /// of a signature assumes it where it writes a host for `Self` (E0106 in crate B if wrong).
    NoLifetimes(Path),
    /// The syntax written as written means the same in crate B: syntax that the Leaker cannot read
    /// (`use other::*;`, a `mod`), or that has no path of its own to resolve.
    SameTokens(TokenStream),
}

impl Assumption {
    /// Returns the path of a [`Resolves`](Assumption::Resolves) or an
    /// [`IsType`](Assumption::IsType).
    pub fn path(&self) -> Option<&Path> {
        match self {
            Assumption::Resolves(path) | Assumption::IsType(path) => Some(path),
            _ => None,
        }
    }

    /// Returns `true` if [`path()`](Assumption::path) starts with `prefix`, compared segment by
    /// segment by name. Both must have a leading `::`, or neither. Generic arguments do not count.
    pub fn starts_with(&self, prefix: &Path) -> bool {
        self.path().map_or(false, |path| {
            prefix.leading_colon.is_some() == path.leading_colon.is_some()
                && prefix.segments.len() <= path.segments.len()
                && prefix
                    .segments
                    .iter()
                    .zip(path.segments.iter())
                    .all(|(prefix_seg, seg)| same_name(&prefix_seg.ident, &seg.ident))
        })
    }

    /// What the visitor of a Referrer records where the copy writes the assumption: the names of
    /// a path, or the tokens of a projection or of other syntax.
    pub(crate) fn key(&self) -> Key {
        match self {
            Assumption::Resolves(path)
            | Assumption::IsType(path)
            | Assumption::NoLifetimes(path) => Key::of_path(path),
            Assumption::ProjectionResolves(ty) => Key::of_tokens(ty.to_token_stream()),
            Assumption::SameTokens(tokens) => Key::of_tokens(tokens.clone()),
        }
    }

    /// The word of the variant in the serialized form of an [`ErrorItem`].
    pub(crate) fn word(&self) -> &'static str {
        match self {
            Assumption::Resolves(_) => "resolves",
            Assumption::IsType(_) => "is_type",
            Assumption::ProjectionResolves(_) => "projection",
            Assumption::SameTokens(_) => "tokens",
            Assumption::NoLifetimes(_) => "no_lifetimes",
        }
    }

    /// Reads the assumption of the word `word` from all of `input`: a path without generic
    /// arguments, a type or any tokens.
    fn parse(word: &Ident, input: ParseStream) -> syn::Result<Self> {
        let bare_path = |input: ParseStream| -> syn::Result<Path> {
            let span = input.span();
            let path: Path = input.parse()?;
            if path.segments.iter().any(|seg| !seg.arguments.is_none()) {
                return Err(syn::Error::new(span, "expected a path without arguments"));
            }
            Ok(path)
        };
        let assumption = match word.to_string().as_str() {
            "resolves" => Assumption::Resolves(bare_path(input)?),
            "is_type" => Assumption::IsType(bare_path(input)?),
            "projection" => Assumption::ProjectionResolves(input.parse()?),
            "tokens" => Assumption::SameTokens(input.parse()?),
            "no_lifetimes" => Assumption::NoLifetimes(bare_path(input)?),
            other => {
                return Err(syn::Error::new(
                    word.span(),
                    format!("unknown assumption `{}`", other),
                ))
            }
        };
        if input.is_empty() {
            Ok(assumption)
        } else {
            Err(input.error("unexpected token in the assumption"))
        }
    }
}

/// Writes the path, the type or the tokens with the spans where the Leaker read them, so
/// `syn::spanned::Spanned` gives that span.
impl ToTokens for Assumption {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Assumption::Resolves(path)
            | Assumption::IsType(path)
            | Assumption::NoLifetimes(path) => path.to_tokens(tokens),
            Assumption::ProjectionResolves(ty) => ty.to_tokens(tokens),
            Assumption::SameTokens(syntax) => syntax.to_tokens(tokens),
        }
    }
}

impl PartialEq for Assumption {
    fn eq(&self, other: &Self) -> bool {
        self.word() == other.word()
            && TokenText::of(self.to_token_stream()) == TokenText::of(other.to_token_stream())
    }
}

impl Eq for Assumption {}

impl Hash for Assumption {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.word().hash(state);
        TokenText::of(self.to_token_stream()).hash(state);
    }
}

/// A rule that says what the copy may assume where crate B writes it. Give it to
/// [`Leaker::with_rule()`](crate::Leaker::with_rule) or to [`Referrer::assume()`].
///
/// `allow(assumption)` returns `true` if the rule vouches for `assumption`: you promise that it
/// holds wherever the copy writes it. For [`Assumption::Resolves`] of an absolute path, that the
/// crate is the same in crate B.
///
/// The Leaker asks the rule about each relative path, and about each absolute path in a type
/// (except `::core::..` and `$crate::..`), as [`Assumption::Resolves`] of the path alone, without
/// its generic arguments (they are analyzed on their own). It writes a path that the rule vouches
/// for as written, and does not leak it. It does not ask about a path that starts with `Self`, a
/// generic in scope, or a name that a block declares. It asks [`Assumption::IsType`] of a relative
/// name alone in generic arguments (`LEN` in `W<'_, LEN>`): where it cannot leak the type that holds
/// it, it leaks the name alone only if the rule vouches for that or the call proves it ([Bare
/// identifiers and consts](crate::Leaker#bare-identifiers-and-consts)). It asks
/// [`Assumption::NoLifetimes`] of a path that may hide a lifetime in a signature whose inputs name
/// `Self` ([Elided lifetimes](crate::Leaker#elided-lifetimes)). It asks about no other assumption.
///
/// A question is the assumption, as written (`r#` and a leading `::` count; spans do not). The
/// answer may depend only on the question: in one call, the Leaker asks each question at most
/// once, and gives its other occurrences the same answer. So the rule should be pure. A call may
/// leave out a question whose answer cannot change the result. If the rule panics, the call to the
/// Leaker is rolled back and panics.
///
/// [`Referrer::assume()`] asks the rule about each [`assumption`](ErrorItem::assumptions) of each
/// error (never about a path that starts with `Self`). It drops an error if the rule vouches for
/// each of them; else the error stays, without the ones that the rule vouches for. It never drops
/// an error without assumptions ([`ErrorItem::assumptions`]). It also
/// asks the rule about each path in an entry that needs no `Self`, and removes the entry if the
/// rule vouches for all of them. The Leaker drops errors in the same way when its outermost call
/// returns.
///
/// `()` vouches for nothing, a closure `Fn(&Assumption) -> bool` is a rule, and `(A, B)`
/// vouches for what either does. [`Rules`] builds the common rules. A closure needs the type of
/// its parameter (`|assumption: &Assumption| ..`) wherever you give it (E0282, E0631);
/// [`Rules::or_if()`] needs none.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// // You promise that `::serde` is the same crate in crate B.
/// let rule = Rules::new().or_if(|assumption| assumption.starts_with(&parse_quote!(::serde)));
/// let mut leaker = Leaker::with_rule(rule);
/// leaker.intern_struct(&parse_quote!(struct S { a: ::serde::Value, b: MyType }));
/// // Only `MyType` is leaked.
/// assert_eq!(leaker.into_referrer().iter().count(), 1);
/// ```
pub trait Allow {
    /// Returns `true` if the rule vouches for `assumption`.
    fn allow(&self, assumption: &Assumption) -> bool;
}

/// Vouches for nothing.
impl Allow for () {
    fn allow(&self, _: &Assumption) -> bool {
        false
    }
}

impl<F: Fn(&Assumption) -> bool> Allow for F {
    fn allow(&self, assumption: &Assumption) -> bool {
        self(assumption)
    }
}

/// Vouches for what either does.
impl<A: Allow, B: Allow> Allow for (A, B) {
    fn allow(&self, assumption: &Assumption) -> bool {
        self.0.allow(assumption) || self.1.allow(assumption)
    }
}

/// The built-in rules and your own, as one [`Allow`]: it vouches for what any of them does.
///
/// Each method sets a flag and returns the same type, so a choice at run time keeps one type.
/// [`or()`] and [`or_if()`] add a rule of your own and change `A`. The built-in path rules vouch
/// only for an [`Assumption::Resolves`] of a path without generic arguments, as the Leaker asks;
/// [`bare_types()`](Rules::bare_types) only for an [`Assumption::IsType`]; `prelude()` and
/// `std_crates()` also for the [`Assumption::NoLifetimes`] of the std types that they know.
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
/// assert!(rules.allow(&u8_ty) && rules.allow(&vec));
/// // A path rule does not vouch for a projection.
/// let projection = Assumption::ProjectionResolves(parse_quote!(<u8>::X));
/// assert!(!rules.allow(&projection));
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
    bare_types: bool,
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
    /// It also vouches that `Box`, `Option`, `Result`, `String` and `Vec` have no lifetime
    /// parameter ([`Assumption::NoLifetimes`]).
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
    /// needs no rule: it is never an entry. It also vouches [`Assumption::NoLifetimes`] for the std
    /// types without lifetime parameters that the Leaker knows (`std::vec::Vec`). [`external_crates()`](Rules::external_crates) allows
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

    /// Vouches for every [`Assumption::IsType`]: you promise that a bare name in generic
    /// arguments (`LEN` in `W<'_, LEN>`) is a type, not a const. The Leaker then leaks it alone
    /// where it cannot leak the type that holds it, and crate A's compiler checks it. A name that
    /// the same call reads alone as a type (`x: LEN`) needs no rule.
    pub fn bare_types(mut self) -> Self {
        self.bare_types = true;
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
            bare_types: self.bare_types,
            custom: (self.custom, rule),
        }
    }

    /// Adds the closure `rule`, like [`or()`](Rules::or).
    pub fn or_if<F: Fn(&Assumption) -> bool>(self, rule: F) -> Rules<(A, F)> {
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

    /// Returns `true` if a built-in rule knows that the type of the bare `path` has no lifetime
    /// parameter: a std type of the prelude for `prelude()`, any std type for `std_crates()`.
    fn knows_no_lifetimes(&self, path: &Path) -> bool {
        let prelude = match (path.leading_colon, path.segments.first()) {
            (None, Some(seg)) if self.prelude && path.segments.len() == 1 => {
                let name = ident_name(&seg.ident);
                (KNOWN_NAMES.iter()).any(|(known, absolute, kind)| {
                    *known == name
                        && *kind == Known::Prelude
                        && (absolute.splitn(3, "::").nth(2)).map_or(false, is_lifetimeless_std)
                })
            }
            _ => false,
        };
        prelude || (self.std_crates && std_without_lifetimes(path, true))
    }
}

impl<A: Allow> Allow for Rules<A> {
    fn allow(&self, assumption: &Assumption) -> bool {
        matches!(assumption, Assumption::Resolves(path) if self.allows_path(path))
            || (self.bare_types && matches!(assumption, Assumption::IsType(_)))
            || matches!(assumption, Assumption::NoLifetimes(path) if self.knows_no_lifetimes(path))
            || self.custom.allow(assumption)
    }
}

/// The key of an assumption other than a path's [`Assumption::Resolves`] in [`Answers`].
fn other_key(assumption: &Assumption) -> String {
    format!("{} {}", assumption.word(), assumption.to_token_stream())
}

/// The rule, asked through the answers of a call: what it vouches of the paths that may hide a
/// lifetime ([`Answers::no_lifetimes()`]).
pub(crate) struct Asked<'a, A: ?Sized> {
    pub(crate) rule: &'a A,
    pub(crate) answers: &'a mut Answers,
}

impl<A: Allow + ?Sized> Lifetimeless for Asked<'_, A> {
    fn holds(&mut self, path: &Path) -> bool {
        self.answers.no_lifetimes(self.rule, path)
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

/// The answers of the rule during one call of the [`Leaker`], so that it is asked each question
/// (see [`Allow`]) at most once.
#[derive(Default)]
pub(crate) struct Answers {
    /// The answers about [`Assumption::Resolves`] of a path without generic arguments, by the
    /// names of the path as written: its leading `::` and the `Display` of each name, joined by
    /// `::`.
    paths: HashMap<String, bool, BuildHasherDefault<Fnv>>,
    /// The answers about the other assumptions ([`Answers::allow_assumption()`]), by the word and
    /// tokens of the assumption.
    others: HashMap<String, bool>,
    /// The text of the path being looked up.
    text: String,
    /// The paths that the rule vouched to have no lifetime parameter
    /// ([`Answers::no_lifetimes()`]), for the Referrer.
    lifetimeless: Vec<Path>,
}

impl Answers {
    /// Drops the errors whose assumptions `rule` vouches for, each of them; an error without
    /// assumptions stays. An error that stays loses the assumptions that the rule vouches for, so
    /// that rules given one after the other add up as they do in one set (also in the serialized
    /// error, which carries its assumptions). A path that starts with `Self` is not vouched for,
    /// and the rule is not asked about it.
    pub(crate) fn filter<A: Allow + ?Sized>(&mut self, rule: &A, errors: &mut Vec<ErrorItem>) {
        let mut vouches = |assumption: &Assumption| {
            !matches!(assumption, Assumption::Resolves(path) if self_head(path).is_some())
                && self.allow_assumption(rule, assumption)
        };
        errors.retain(|error| {
            error.assumptions.is_empty() || !error.assumptions.iter().all(&mut vouches)
        });
        for error in errors.iter_mut() {
            error.assumptions.retain(|assumption| !vouches(assumption));
        }
    }

    /// Returns `true` if `rule` vouches for `assumption`, one of an error: a
    /// [`Assumption::Resolves`] without generic arguments is the question of the analysis
    /// ([`Answers::allow_path()`]), any other one is a question of its own, by its tokens.
    fn allow_assumption<A: Allow + ?Sized>(&mut self, rule: &A, assumption: &Assumption) -> bool {
        let ask = || rule.allow(assumption);
        match assumption {
            Assumption::Resolves(path)
                if path.segments.iter().all(|seg| seg.arguments.is_none()) =>
            {
                self.answer(path, None, ask)
            }
            _ => {
                let key = other_key(assumption);
                if let Some(&allowed) = self.others.get(&key) {
                    return allowed;
                }
                let allowed = ask();
                self.others.insert(key, allowed);
                allowed
            }
        }
    }

    /// Returns `true` if `rule` vouches for [`Assumption::IsType`] of the bare name `path`.
    pub(crate) fn is_type<A: Allow + ?Sized>(&mut self, rule: &A, path: &Path) -> bool {
        self.allow_assumption(rule, &Assumption::IsType(path.clone()))
    }

    /// Returns `true` if `rule` vouches for [`Assumption::NoLifetimes`] of the bare `path`, and
    /// keeps it for the Referrer the first time.
    pub(crate) fn no_lifetimes<A: Allow + ?Sized>(&mut self, rule: &A, path: &Path) -> bool {
        let assumption = Assumption::NoLifetimes(path.clone());
        let asked = self.others.contains_key(&other_key(&assumption));
        let vouched = self.allow_assumption(rule, &assumption);
        if vouched && !asked {
            self.lifetimeless.push(path.clone());
        }
        vouched
    }

    /// Takes the paths of [`Answers::no_lifetimes()`] that the rule vouched for so far.
    pub(crate) fn take_lifetimeless(&mut self) -> Vec<Path> {
        std::mem::take(&mut self.lifetimeless)
    }

    /// Returns `true` if `rule` vouches for [`Assumption::Resolves`] of `path` without
    /// its generic arguments, which is made only if the rule is asked. `first` is the text of the
    /// first name of `path`, if known.
    pub(crate) fn allow_path<A: Allow + ?Sized>(
        &mut self,
        rule: &A,
        path: &Path,
        first: Option<&str>,
    ) -> bool {
        self.answer(path, first, || {
            if path.segments.iter().all(|seg| seg.arguments.is_none()) {
                rule.allow(&Assumption::Resolves(path.clone()))
            } else {
                rule.allow(&Assumption::Resolves(without_arguments(path)))
            }
        })
    }

    /// The answer about the path `path`: the known one, or what `ask` returns. `first`
    /// is the text of its first name, if known.
    fn answer(&mut self, path: &Path, first: Option<&str>, ask: impl FnOnce() -> bool) -> bool {
        use std::fmt::Write;
        let Answers {
            paths: known, text, ..
        } = self;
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

/// What keeps a part of an item from being interned (made an entry). The copy writes the part as
/// written, and the [`assumptions`](ErrorItem::assumptions) of the error are what that copy assumes
/// where crate B writes it: mostly that the relative paths that it writes so resolve there.
///
/// If several things keep a type from being interned, the reason is that of the first one in the
/// order written. An elided lifetime ([`ElidedLifetime`](Reason::ElidedLifetime)), `impl Trait`
/// ([`ImplTrait`](Reason::ImplTrait)), a const parameter without a slot
/// ([`ConstWithoutSlot`](Reason::ConstWithoutSlot)), a type that `syn` does not parse
/// ([`Unreadable`](Reason::Unreadable)) and a `for<..>` lifetime
/// ([`UnconstrainedLifetime`](Reason::UnconstrainedLifetime)) count only if there is no other. A
/// fault that rustc reports in crate A anyway gives no error (a `Self` that no item declares,
/// E0411; `Self` in the default of a parameter of a struct, E0735; a nested item that uses a
/// generic of the item around, E0401).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Reason {
    /// The path is not that of a type, and the Repeater carries only types: a trait (in a bound, a
    /// supertrait, a where predicate, the trait of an impl), a path in a value that the Leaker
    /// reads ([`check_values`](crate::Leaker::check_values),
    /// [`check_bodies`](crate::Leaker::check_bodies), a discriminant, the default of a const
    /// parameter, a const argument of a bound), a macro, an attribute, or a path of unknown kind
    /// (the root of a `use`, a path in the tokens of a macro).
    ///
    /// ```ignore
    /// struct S<T: MyTrait>(T);                 // `MyTrait`: Resolves(MyTrait)
    /// trait Tr { const C: usize = crate::LEN; } // `crate::LEN`, with `check_values`
    /// ```
    ///
    /// Write an absolute path, or vouch for the path with an [`Allow`] rule
    /// ([`Referrer::assume()`](crate::Referrer::assume)).
    NotAType,
    /// The type holds an elided lifetime, which no impl of the Repeater can name: `'_`, a
    /// reference without a lifetime, a trait object under such a reference (`&dyn Tr`), or a
    /// leaked type in the inputs of a signature whose output takes its lifetime by elision (E0106,
    /// also where a path hides the lifetime: `Ref<u8>`). The path of the type is written as
    /// written, and the types in its arguments are still leaked.
    ///
    /// ```ignore
    /// trait Tr { fn f(&self) -> MyType<'_, Local<u8>>; }  // `MyType<..>`: Resolves(MyType)
    /// ```
    ///
    /// Name the lifetime, or write the path as an absolute path.
    ElidedLifetime,
    /// The type holds `impl Trait`, which means something only where it is written.
    ///
    /// ```ignore
    /// trait Tr { fn f(&self, a: MyType<impl ::p::Tr>); }  // `MyType<..>`: Resolves(MyType)
    /// ```
    ///
    /// Write the path as an absolute path, or use a generic.
    ImplTrait,
    /// The type holds `_`, which rustc infers where it is written (`let v: MyType<_>` in a body).
    ///
    /// ```ignore
    /// // with `check_bodies`
    /// trait Tr { fn f(&self) { let v: MyType<_> = todo!(); } }  // Resolves(MyType)
    /// ```
    ///
    /// Write the type in full, or the path as an absolute path.
    Inferred,
    /// The type holds an associated type whose trait is not known: `Self::A` where `Self` is a
    /// type, or `<u8>::X`. The impl of the Repeater has no trait to take `A` from.
    ///
    /// ```ignore
    /// impl ::p::Tr for ::p::S { fn f(&self) -> Wrap<Self::A> { todo!() } }  // Resolves(Wrap)
    /// ```
    ///
    /// Write `<Self as Tr>::A`.
    UnknownTrait,
    /// A lifetime that the output of a method names would be unconstrained in the copy (E0195):
    /// only a leaked type keeps it in the inputs, or a trait object takes it by default. Also a
    /// `for<'x>` lifetime of an output that only a leaked type would keep (E0581, E0582).
    ///
    /// ```ignore
    /// trait Tr { fn f<'x>(&self, a: Wrap<'x>) -> &'x u8; }  // `Wrap<'x>`: Resolves(Wrap)
    /// ```
    ///
    /// Keep the lifetime in an input that is not leaked (`&'x self`; see
    /// [Method lifetimes](crate::Leaker#method-lifetimes)).
    UnconstrainedLifetime,
    /// A bare identifier argument (`N` in `Wrap<N>`) may be a type or a const, the rule does not
    /// vouch that it is a type ([`Assumption::IsType`]), and something keeps the type or the path
    /// that holds it from being interned whole. The copy writes the holder as written, and it
    /// assumes that the identifiers resolve, then the other relative paths in it
    /// ([Bare identifiers and consts](crate::Leaker#bare-identifiers-and-consts)).
    ///
    /// ```ignore
    /// // `::p` allowed
    /// struct S { a: ::p::W<Self::A, LEN> }            // Resolves(LEN)
    /// struct S { a: ::p::W<Self::A, LEN, Other<u8>> } // Resolves(LEN), Resolves(Other)
    /// struct S<T: ::p::Tr<LEN>>(T);                   // Resolves(LEN)
    /// ```
    ///
    /// Write an absolute path (`{ ::my_crate::N }` for a const), or remove the other fault.
    UnknownKind,
    /// The type is in a bound or a where predicate, and the copy would write it as a path through
    /// the Repeater, which rustc does not normalize while it proves the bound (E0277, E0275): a
    /// bound of its generics names a leaked type, `Self` or `Self::A`, it is in a where predicate
    /// that names `Self` in an item with generics, in a supertrait that names `Self`, or in the
    /// self type of an impl, where `Self` stands for it: a bound of the impl names `Self`, or a
    /// bound of its generics names a leaked type and a bound or where predicate names `Self`
    /// ([Bounds that name leaked types](crate::Leaker#bounds-that-name-leaked-types)).
    ///
    /// ```ignore
    /// struct S<T>(T) where Rel<Self>: Copy;  // `Rel<Self>`: Resolves(Rel)
    /// impl<T: Into<R0>> S1<T> { fn m<Y: AsRef<Self>>(y: Y) {} }  // `S1<T>`: Resolves(S1)
    /// ```
    ///
    /// A self type that holds a bare identifier that the rule does not vouch to be a type (`W<T,
    /// LEN>`) is written whole, so it assumes that every relative path in it resolves. `Self::A` there assumes the projection
    /// ([`Assumption::ProjectionResolves`]). In an impl, the `Self` itself has no error: the type
    /// that it stands for is the one at fault, also in a scope entered with
    /// [`Leaker::enter_impl()`](crate::Leaker::enter_impl).
    ///
    /// Write the type with an absolute path, or use it outside the bounds: vouching for the error
    /// does not make the copy compile.
    BoundCycle,
    /// A type in the default of a parameter of a trait names `Self`: its entry needs `Self` to
    /// implement the trait, and so the parameter that it is the default of.
    ///
    /// ```ignore
    /// trait Tr<U = Wrap<Self>> {}  // `Wrap<Self>`: Resolves(Wrap)
    /// ```
    ///
    /// Write the default without `Self`.
    DefaultNeedsItself,
    /// The type of a const parameter is not a primitive type (`type Size = usize;`), and the
    /// Repeater passes a const only by its primitive type. The declaration has this error if the
    /// path of the type is relative, and so has each type that uses the parameter, as it is not
    /// interned: its path is written as written, and the types in its arguments are leaked on
    /// their own. The parameter has one more, whose syntax is its type and which assumes that
    /// the type resolves, and which has no part; a rule that vouches for that path drops it.
    ///
    /// ```ignore
    /// trait Tr<const N: Size> { fn f(&self) -> Rel<N, Local>; }
    /// // `Size` at the declaration, `Rel<N, Local>` (Resolves(Rel)), and `Size` for `N`
    /// ```
    ///
    /// Write the primitive type (`const N: usize`).
    ConstWithoutSlot,
    /// Syntax that the Leaker cannot read, so it cannot find the paths in it. In a value or a body
    /// that it reads: a macro whose arguments are not expressions, a macro in item position, a
    /// glob import, or syntax that `syn` does not parse. In a type: a closure, an assignment or a
    /// macro in an expression (`[u8; m!()]`), a type that `syn` does not parse, or a bound in
    /// parentheses with a binder. Also a `mod` item given to
    /// [`View::visit_item()`](crate::View::visit_item), or met in an item there (the syntax is
    /// `mod name`, which it assumes means the same): the Leaker analyzes no module.
    ///
    /// ```ignore
    /// // with `check_values`
    /// trait Tr { const C: u8 = { use other::*; 0 }; }  // SameTokens(use other::*;)
    /// ```
    ///
    /// Move the syntax out of the item, or give each item of a module its own call.
    Unreadable,
}

impl Reason {
    /// Every reason.
    const ALL: [Reason; 11] = [
        Reason::NotAType,
        Reason::ElidedLifetime,
        Reason::ImplTrait,
        Reason::Inferred,
        Reason::UnknownTrait,
        Reason::UnconstrainedLifetime,
        Reason::UnknownKind,
        Reason::BoundCycle,
        Reason::DefaultNeedsItself,
        Reason::ConstWithoutSlot,
        Reason::Unreadable,
    ];

    /// Reads the reason that `ident` names: the format writes its `Debug` text.
    fn parse(ident: &Ident) -> syn::Result<Self> {
        let name = ident.to_string();
        Self::ALL
            .iter()
            .copied()
            .find(|reason| format!("{:?}", reason) == name)
            .ok_or_else(|| syn::Error::new(ident.span(), format!("unknown reason `{}`", name)))
    }
}

/// One error of the analysis: a part of an item that cannot be leaked.
///
/// [`Referrer::errors()`](crate::Referrer::errors) lists them in the order found.
/// `message` says what is wrong, `notes` say why, and `help` says what to write instead. Each note
/// and the help come with the tokens that they are about, so a macro can report them at their own
/// spans.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self, a: MyType<'_>); }));
/// let referrer = leaker.into_referrer();
/// let item = &referrer.errors()[0];
/// assert_eq!(item.message, "use absolute path: 'MyType<'_>'");
/// assert_eq!(item.reason, Reason::ElidedLifetime);
/// assert_eq!(item.syntax.to_string(), "MyType < '_ >"); // the whole `MyType<'_>`
/// assert_eq!(item.assumptions, [Assumption::Resolves(parse_quote!(MyType))]);
/// assert_eq!(item.notes[0].1, "it cannot be leaked as a whole because of `'_`");
/// let help = "write `MyType` with an absolute path (e.g. `::my_crate::MyType`)";
/// assert_eq!(item.help_text(), Some(help));
/// // `Display` is the message.
/// assert_eq!(item.to_string(), item.message);
/// ```
///
/// Report an error from a macro with [`emit()`](ErrorItem::emit).
/// [`to_compile_error()`](ErrorItem::to_compile_error) does the same without the nightly
/// diagnostic, and `syn::Error::from(error)` is a [`syn::Error`] at the span of the syntax.
/// [`ToTokens`] and [`Parse`] write and read an error as one brace group, to pass it to another
/// macro that uses the same version of type-leak.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ErrorItem {
    /// The syntax that the error is about, as written. The error is reported at its span
    /// ([`ErrorItem::span()`]). No rule is asked about it.
    pub syntax: TokenStream,
    /// What keeps the part from being leaked.
    pub reason: Reason,
    /// What is wrong: `use absolute path: '..'` for a relative path, else the headline of the
    /// reason.
    pub message: String,
    /// Why, the most useful first, each with the tokens that it is about: the note of the reason,
    /// then what keeps the type from being leaked whole, then the other paths that depend on where
    /// they are written. A relative path that would be leaked once the fault is fixed (`Local` in
    /// `Base<Local>`) is no note: it is in [`assumptions`](ErrorItem::assumptions).
    pub notes: Vec<(TokenStream, String)>,
    /// What to write instead, with the tokens that it is about. Every error of the analysis has
    /// one: it is `None` only if [`Parse`] read an error without it.
    pub help: Option<(TokenStream, String)>,
    /// What the copy assumes where crate B writes it: mostly that the relative
    /// paths that it writes as written resolve there, without generic arguments (`MyType` for
    /// `MyType<'_, Rel>`: what is inside the arguments is analyzed on its own, with its own errors
    /// and entries). A part written whole, or `dyn A + B`, has several. The path of the error of a
    /// const parameter ([`Reason::ConstWithoutSlot`]) is its type, which may be absolute.
    ///
    /// A rule drops the error if it vouches for each. If it is empty, no promise makes the copy
    /// right, and no rule drops the error. Only `Self` alone gives such an error, in a signature
    /// whose output takes the lifetime that a path hides (`T: Fn(Iter<u8>, Self) -> &u8`), where
    /// the host that the copy writes adds one ([`Referrer::finish()`](crate::Referrer::finish)
    /// tells when it counts). Where the inputs give the lifetime, that error lists instead the
    /// paths of the output that may hide it ([`Assumption::NoLifetimes`]).
    pub assumptions: Vec<Assumption>,
}

impl ErrorItem {
    /// Returns the span of the syntax, where the error is reported.
    pub fn span(&self) -> Span {
        self.syntax.span()
    }

    /// Returns the text of the help.
    pub fn help_text(&self) -> Option<&str> {
        self.help.as_ref().map(|(_, help)| help.as_str())
    }

    /// Returns a `compile_error!` with the message, the notes and the help. It reports nothing by
    /// itself: use it to build or compare tokens. A macro reports with
    /// [`emit()`](ErrorItem::emit).
    #[must_use]
    pub fn to_compile_error(&self) -> TokenStream {
        self.to_syn_error().to_compile_error()
    }

    /// Reports the error from a proc macro, and returns the tokens to give back. On nightly,
    /// inside a proc macro, it emits a `Diagnostic` with the notes and the help at their own spans,
    /// and returns no tokens. Elsewhere it returns
    /// [`to_compile_error()`](ErrorItem::to_compile_error).
    #[must_use]
    pub fn emit(&self) -> TokenStream {
        // Only compiled on nightly, so the MSRV does not apply.
        #[cfg(type_leak_diagnostic)]
        #[allow(clippy::incompatible_msrv)]
        if proc_macro::is_available() {
            self.emit_diagnostic();
            return TokenStream::new();
        }
        self.to_compile_error()
    }

    fn to_syn_error(&self) -> syn::Error {
        let mut message = self.message.clone();
        if !self.notes.is_empty() || self.help.is_some() {
            message.push('\n');
            for (_, note) in &self.notes {
                message.push_str(&format!("\n  = note: {}", note));
            }
            if let Some((_, help)) = &self.help {
                message.push_str(&format!("\n  = help: {}", help));
            }
            message.push('\n');
        }
        syn::Error::new_spanned(&self.syntax, message)
    }
}

#[cfg(type_leak_diagnostic)]
impl ErrorItem {
    fn emit_diagnostic(&self) {
        /// Converts a span into that of the compiler (only valid inside a proc macro).
        fn unwrap_span(span: Span) -> proc_macro::Span {
            let ident = proc_macro2::TokenTree::Ident(proc_macro2::Ident::new("x", span));
            proc_macro::TokenStream::from(TokenStream::from(ident))
                .into_iter()
                .next()
                .unwrap()
                .span()
        }
        let mut diagnostic = proc_macro::Diagnostic::spanned(
            unwrap_span(self.span()),
            proc_macro::Level::Error,
            self.message.clone(),
        );
        for (at, note) in &self.notes {
            diagnostic = diagnostic.span_note(unwrap_span(at.span()), note.clone());
        }
        if let Some((at, help)) = &self.help {
            diagnostic = diagnostic.span_help(unwrap_span(at.span()), help.clone());
        }
        diagnostic.emit();
    }
}

/// Two errors are equal if all their fields are equal. Tokens are compared by their text, not by
/// span or spacing.
impl PartialEq for ErrorItem {
    fn eq(&self, other: &Self) -> bool {
        let same_at = |a: &(TokenStream, String), b: &(TokenStream, String)| {
            a.1 == b.1 && same_tokens(&a.0, &b.0)
        };
        same_tokens(&self.syntax, &other.syntax)
            && self.reason == other.reason
            && self.message == other.message
            && self.notes.len() == other.notes.len()
            && self
                .notes
                .iter()
                .zip(&other.notes)
                .all(|(a, b)| same_at(a, b))
            && match (&self.help, &other.help) {
                (Some(a), Some(b)) => same_at(a, b),
                (None, None) => true,
                _ => false,
            }
            && self.assumptions == other.assumptions
    }
}

impl Eq for ErrorItem {}

/// Returns `true` if the streams have the same tokens, apart from spans and spacing.
fn same_tokens(a: &TokenStream, b: &TokenStream) -> bool {
    TokenText::of(a.clone()) == TokenText::of(b.clone())
}

/// The message of the error.
impl std::fmt::Display for ErrorItem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ErrorItem {}

/// Converts into a [`syn::Error`] at the span of the syntax, with the notes and the help after the
/// message.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self, a: MyType<'_>); }));
/// let error: Error = leaker.into_referrer().errors()[0].clone().into();
/// assert_eq!(
///     error.to_string(),
///     concat!(
///         "use absolute path: 'MyType<'_>'\n\n",
///         "  = note: it cannot be leaked as a whole because of `'_`\n",
///         "  = help: write `MyType` with an absolute path (e.g. `::my_crate::MyType`)\n",
///     )
/// );
/// ```
impl From<ErrorItem> for syn::Error {
    fn from(item: ErrorItem) -> Self {
        item.to_syn_error()
    }
}

/// Reads an [`ErrorItem`] that its [`ToTokens`] wrote, and leaves the tokens after it. Fails on an
/// unknown reason, word or assumption, and on an assumption that is not all of the content of its
/// parentheses.
impl Parse for ErrorItem {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        /// `( TOKENS ) "text"`.
        fn parse_at(input: ParseStream) -> syn::Result<(TokenStream, String)> {
            let tokens;
            parenthesized!(tokens in input);
            let tokens: TokenStream = tokens.parse()?;
            let text: LitStr = input.parse()?;
            Ok((tokens, text.value()))
        }
        /// `word ( .. )`: one of the assumptions.
        fn parse_assumption(input: ParseStream) -> syn::Result<Assumption> {
            let word = input.call(Ident::parse_any)?;
            let content;
            parenthesized!(content in input);
            Assumption::parse(&word, &content)
        }
        let item;
        braced!(item in input);
        let syntax;
        parenthesized!(syntax in item);
        let syntax: TokenStream = syntax.parse()?;
        let reason = Reason::parse(&item.parse()?)?;
        let message = item.parse::<LitStr>()?.value();
        let list;
        bracketed!(list in item);
        let notes = Punctuated::<_, Token![,]>::parse_terminated_with(&list, parse_at)?;
        let help = if item.peek(token::Paren) {
            Some(parse_at(&item)?)
        } else {
            None
        };
        let mut assumptions = Vec::new();
        // Each word may be written once.
        let mut written: Vec<String> = Vec::new();
        while !item.is_empty() {
            let word = item.call(Ident::parse_any)?;
            let name = word.to_string();
            if written.contains(&name) {
                return Err(syn::Error::new(
                    word.span(),
                    format!("`{}` is written twice", name),
                ));
            }
            written.push(name.clone());
            match name.as_str() {
                "assumptions" => {
                    let list;
                    bracketed!(list in item);
                    let entries =
                        Punctuated::<_, Token![,]>::parse_terminated_with(&list, parse_assumption)?;
                    assumptions.extend(entries);
                }
                _ => {
                    return Err(syn::Error::new(
                        word.span(),
                        format!("unknown field `{}`", word),
                    ))
                }
            }
        }
        Ok(ErrorItem {
            syntax,
            reason,
            message,
            notes: notes.into_iter().collect(),
            help,
            assumptions,
        })
    }
}

/// Writes the [`ErrorItem`] as one brace group for its [`Parse`]. This does not report the error:
/// see [`emit()`](ErrorItem::emit).
impl ToTokens for ErrorItem {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let reason = Ident::new(&format!("{:?}", self.reason), Span::call_site());
        let (syntax, message) = (&self.syntax, &self.message);
        tokens.extend(quote!({
            (#syntax) #reason #message [#(for (at, note) in &self.notes), { (#at) #note }]
            #(if let Some((at, help)) = &self.help) { (#at) #help }
            #(if !self.assumptions.is_empty()) {
                assumptions [#(for assumption in &self.assumptions), {
                    #{ Ident::new(assumption.word(), Span::call_site()) } (#assumption)
                }]
            }
        }));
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

pub(crate) const SELF_NOTE: &str =
    "`Self` has no meaning here: it is declared only by a struct, an enum, a \
                         union, an impl or a trait, not by a module or generics";

pub(crate) const SELF_HELP: &str = "write the type instead of `Self`";

/// The headline of F128's error: the host for `Self` breaks the elision of a signature.
pub(crate) const SELF_ELISION_HEADLINE: &str =
    "the type written for `Self` adds a lifetime, so the output's elided lifetime is ambiguous";

/// The conflicts that `conflict` reports. A type that holds a `Self` whose host breaks an elision,
/// and that cannot be leaked whole for an obstacle of its own ([`Checked::hosted`]), gives two:
/// the error of `Self`, which assumes only [`Assumption::NoLifetimes`] (`Referrer::finish()`
/// counts it where a host breaks the signature), and, if the copy writes a relative path in the
/// type, that of the type, with its paths.
pub(crate) fn split_hosted(conflict: &Checked) -> Vec<Checked> {
    let (note, help, lifetimeless) = match &conflict.hosted {
        Some(hosted) => hosted.clone(),
        None => return vec![conflict.clone()],
    };
    let mut errors = vec![Checked {
        must: conflict.must[..1].to_vec(),
        paths: Vec::new(),
        note: Some(note),
        help: Some(help),
        headline: Some(SELF_ELISION_HEADLINE.to_string()),
        reason: Some(Reason::ElidedLifetime),
        hosted: None,
        lifetimeless,
        ..conflict.clone()
    }];
    if let (false, Some(part)) = (conflict.paths.is_empty(), &conflict.part) {
        errors.push(Checked {
            must: vec![part.cause.clone()],
            note: None,
            help: None,
            hosted: None,
            lifetimeless: Vec::new(),
            ..conflict.clone()
        });
    }
    errors
}

/// The error of a conflict, reported at the first of its causes that depend on the context. A
/// conflict without any is no error.
pub(crate) fn report(conflict: &Checked) -> Option<ErrorItem> {
    let (first, others) = conflict.must.split_first()?;
    let reason = conflict.reason()?;
    let tokens = first.shown();
    // The default that names `Self` is reported whole, with the note at the `Self` in it.
    let cause = conflict.cause.clone().unwrap_or_else(|| first.clone());
    // The conflict is not about the path if it has a note.
    let mut notes: Vec<_> = conflict
        .note
        .iter()
        .map(|note| (tokens.clone(), note.clone()))
        .collect();
    let mut default_object = false;
    // A cause that is the path itself (e.g. a trait bound) needs no note.
    for cause in conflict.impossible.iter().filter(|cause| *cause != first) {
        let shown = cause.shown();
        notes.push((
            shown.clone(),
            format!(
                "it cannot be leaked as a whole because of `{}`",
                tidy(&shown)
            ),
        ));
        if is_default_lifetime_object(cause) {
            default_object = true;
            notes.push((
                shown,
                "the lifetime of the trait object defaults to that of the enclosing \
                 reference or path"
                    .to_string(),
            ));
        }
    }
    let help = match &conflict.help {
        Some(help) => (tokens.clone(), help.clone()),
        None => absolute_path_help(first, default_object),
    };
    notes.extend(others.iter().map(|other| {
        let shown = other.shown();
        (
            shown.clone(),
            format!("`{}` also depends on the type context", tidy(&shown)),
        )
    }));
    let mut assumptions = assumptions(&conflict.paths, &cause);
    let lifetimeless =
        (conflict.lifetimeless.iter()).map(|path| Assumption::NoLifetimes(path.clone()));
    assumptions.extend(lifetimeless);
    // Only F128's error assumes nothing (where the inputs hide the lifetime) or only
    // `NoLifetimes`: a `Self` whose host breaks a signature, which `Referrer::finish()` tells from
    // the others by its syntax and its reason.
    debug_assert!(
        !assumptions.is_empty() || reason != Reason::BoundCycle,
        "an error without assumptions that is not F128's: {}",
        tidy(&tokens)
    );
    Some(ErrorItem {
        syntax: cause.to_token_stream(),
        assumptions,
        reason,
        message: conflict
            .headline
            .clone()
            .unwrap_or_else(|| format!("use absolute path: '{}'", tidy(&tokens))),
        notes,
        help: Some(help),
    })
}

/// What the copy of the error of `cause` assumes ([`ErrorItem::assumptions`]), where `paths` are
/// the relative paths that it writes as written (bare): that each resolves. Without such a path,
/// what it writes as written ([`written()`]); `Self` alone, nothing, as no promise makes that copy
/// compile.
fn assumptions(paths: &[Syntax], cause: &Syntax) -> Vec<Assumption> {
    if !paths.is_empty() {
        // The type of a const parameter may be no path (`const N: ty!()`).
        return (paths.iter())
            .map(|path| match path.path() {
                Some(path) => Assumption::Resolves(path.clone()),
                None => written(path),
            })
            .collect();
    }
    match cause {
        Syntax::Type(ty) if is_bare_self(ty) => Vec::new(),
        _ => vec![written(cause)],
    }
}

/// What the copy assumes of `syntax` that it writes as written: a projection names the same type
/// (`Self::A`), a path resolves, other syntax means the same.
fn written(syntax: &Syntax) -> Assumption {
    match syntax {
        Syntax::Type(ty) if is_projection(ty) => Assumption::ProjectionResolves(ty.clone()),
        _ => match syntax.path() {
            Some(path) if path.segments.iter().all(|seg| seg.arguments.is_none()) => {
                Assumption::Resolves(path.clone())
            }
            _ => Assumption::SameTokens(syntax.to_token_stream()),
        },
    }
}

/// Returns `true` if `ty` is a projection: a qualified path (`<X>::A`, `<X as Tr>::A`), or
/// `Self::A`.
fn is_projection(ty: &Type) -> bool {
    match unwrap_type_group(ty) {
        Type::Path(TypePath { qself: Some(_), .. }) => true,
        Type::Path(TypePath { qself: None, path }) => {
            self_head(path).is_some() && path.segments.len() > 1
        }
        _ => false,
    }
}

/// A trait object without a lifetime bound is a cause only under an elided lifetime, or where the
/// path cannot be leaked (see [Trait objects](crate::Leaker#trait-objects)).
fn is_default_lifetime_object(cause: &Syntax) -> bool {
    match cause {
        Syntax::Type(Type::TraitObject(object)) => !has_lifetime_bound(object),
        _ => false,
    }
}

/// Returns the offending path of `cause`: the path of a type, a trait, an expression or a macro, or
/// the trait of a bound that a path does not hold (`for<'a> Fn(&'a u8)`, `(Clone)`).
fn offending_path(cause: &Syntax) -> Option<Path> {
    match cause {
        Syntax::Type(Type::Paren(TypeParen { elem, .. }) | Type::Group(TypeGroup { elem, .. })) => {
            offending_path(&Syntax::Type((**elem).clone()))
        }
        Syntax::Unreadable(tokens) => syn::parse2::<Path>(tokens.clone()).ok().or_else(|| {
            match syn::parse2(tokens.clone()).ok()? {
                TypeParamBound::Trait(bound) => Some(bound.path),
                _ => None,
            }
        }),
        other => other.path().cloned(),
    }
}

/// The help for the absolute path of a prelude item or a primitive type that `path` starts with.
fn prelude_help(path: &Path) -> Option<String> {
    if path.leading_colon.is_some() {
        return None;
    }
    let name = ident_name(&path.segments.iter().next()?.ident);
    let absolute = match primitive_index(&name) {
        Some(_) => format!("::core::primitive::{}", name),
        None => KNOWN_NAMES
            .iter()
            .find(|(n, _, _)| *n == name)?
            .1
            .to_string(),
    };
    Some(format!("use `{}` instead of `{}`", absolute, name))
}

/// The help for the path of `cause`: the absolute path of a prelude item, else how to write the
/// path in full, at its first segment. `default_object`: a trait object takes its lifetime from the
/// path around it.
fn absolute_path_help(cause: &Syntax, default_object: bool) -> (TokenStream, String) {
    let tokens = cause.shown();
    let path = offending_path(cause);
    // The help is about the name of the path: its first segment.
    let at = path
        .as_ref()
        .and_then(|path| path.segments.first())
        .map_or_else(|| tokens.clone(), |seg| seg.ident.to_token_stream());
    let mut options = Vec::new();
    match path.as_ref().and_then(prelude_help) {
        Some(help) => options.push(help),
        None => match &path {
            Some(path)
                if path
                    .segments
                    .first()
                    .map_or(false, |seg| seg.ident == "Self") =>
            {
                options.push(SELF_HELP.to_string());
            }
            Some(path) if path.leading_colon.is_none() => {
                let (name, example) = path_names(path);
                options.push(format!(
                    "write `{}` with an absolute path (e.g. `{}`)",
                    name, example
                ));
            }
            Some(path) => {
                let (name, _) = path_names(path);
                options.push(format!("write `{}` where it is not leaked", name));
            }
            None => options.push(format!(
                "write the paths in `{}` as absolute paths",
                tidy(&tokens)
            )),
        },
    }
    if default_object {
        options.push(
            "name the lifetime of the trait object (e.g. `&'a dyn Trait` or `dyn Trait + 'a`)"
                .to_string(),
        );
    }
    (at, or_list(options))
}

/// The path as it is written, without its arguments, and an example of its absolute form.
fn path_names(path: &syn::Path) -> (String, String) {
    let path = without_arguments(path);
    (tidy(&path.to_token_stream()), absolute_example(&path))
}
