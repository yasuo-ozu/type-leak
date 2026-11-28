//! Errors of the analysis: an [`ErrorItem`] for each part of an item that cannot be interned
//! ([recovery](crate::Leaker#errors-and-recovery)), the [`Assumption`]s the copy makes for it, the
//! rules that vouch for them ([`Allow`], [`Rules`]), and the [`ReferrerError`] that
//! [`Referrer::finish()`] returns.

use crate::analysis::Checked;
use crate::elided::{is_lifetimeless_std, std_without_lifetimes, Lifetimeless};
#[cfg(doc)]
use crate::leaker::Leaker;
#[cfg(doc)]
use crate::referrer::Referrer;
use crate::util::{
    absolute_forms, has_lifetime_bound, ident_name, is_bare_self, is_std_crate_path, known_head,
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

/// A piece of syntax, as written, by its kind: a cause of a conflict, or a part of the Referrer.
/// Equality ignores spans, spacing and `r#`.
#[derive(Clone, Debug)]
pub(crate) enum Syntax {
    /// A type that cannot be leaked whole (`MyType<'_, Rel>`), a const parameter's type, or a type macro.
    Type(Type),
    /// A trait path: of a bound, supertrait, predicate, impl, `dyn` or `impl` type, or qualified value path.
    Trait(Path),
    /// A path or other expression in an array length, discriminant, value or body (a path is an
    /// [`Expr::Path`]), or one that cannot be leaked (a closure in an array length).
    Expr(Expr),
    /// The path of a macro call, with its `!` (`two!`). A macro where a type goes is a [`Syntax::Type`].
    Macro(Path),
    /// A lifetime: an elided one (`'_`), one of a method, or one that no scope declares.
    Lifetime(Lifetime),
    /// A path of unknown kind: a `use` root, a path in macro tokens or in an attribute.
    Unknown(Path),
    /// Syntax the Leaker cannot read (`macro_rules!`, `use inner::*;`), a `mod` (`mod name`), or syntax no
    /// node holds (a bound with a binder, or in parentheses).
    Unreadable(TokenStream),
}

impl Syntax {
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

    pub(crate) fn type_path(path: &Path) -> Self {
        Syntax::Type(path_type(path))
    }

    pub(crate) fn expr_path(path: &Path) -> Self {
        Syntax::Expr(Expr::Path(ExprPath {
            attrs: Vec::new(),
            qself: None,
            path: path.clone(),
        }))
    }

    pub(crate) fn of_expr_path(path: &ExprPath) -> Self {
        Syntax::Expr(Expr::Path(path.clone()))
    }

    pub(crate) fn self_type() -> Self {
        Syntax::Type(syn::parse_quote!(Self))
    }

    fn canonical(&self) -> Vec<TokenText> {
        TokenText::of(self.to_token_stream())
    }

    /// As messages show it: as written, but a macro by its path (`two`, not `two !`).
    pub(crate) fn shown(&self) -> TokenStream {
        match self {
            Syntax::Macro(path) => path.to_token_stream(),
            other => other.to_token_stream(),
        }
    }

    /// The path as written, with its arguments: for a trait, macro or unknown cause, and a type or
    /// expression that is a path without a qualified self type.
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

    /// The cause without the generic arguments of its path (`Rel`, not `Rel<u8>`): what the rule is
    /// asked ([`Assumption::Resolves`]). A cause that is not a path stays.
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

    /// Reads the syntax of a part: only the kinds a part has (`type`, `trait`, `unreadable`).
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
            // Written as is (`Rel<u8>`), not with a turbofish (`Rel::<u8>`).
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

/// A token of a cause without span, spacing and `r#`: what causes are compared by.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TokenText {
    Open(char),
    Close,
    Ident(String),
    Punct(char),
    Literal(String),
}

impl TokenText {
    fn of(stream: TokenStream) -> Vec<TokenText> {
        let mut tokens = Vec::new();
        TokenText::collect(stream, &mut tokens);
        tokens
    }

    /// Appends the tokens of `stream`. A group without delimiters is no token: its content is.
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

impl PartialEq for Syntax {
    fn eq(&self, other: &Self) -> bool {
        // `==` first (cheap); the tokens only if it fails.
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

/// What an assumption is looked up by in what a visitor writes as written ([`Assumption::key()`]): a
/// path by its names, other syntax by its tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    /// The names of a path without arguments and `r#`, joined by `::` (`::p::W`, `Rel`).
    Path(String),
    Tokens(Vec<TokenText>),
}

impl Key {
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

    pub(crate) fn of_tokens(tokens: TokenStream) -> Key {
        Key::Tokens(TokenText::of(tokens))
    }
}

/// What the copy assumes where crate B writes it; a rule ([`Allow`]) vouches for it.
///
/// An [`ErrorItem`] lists the assumptions of the syntax it writes as written
/// ([`ErrorItem::assumptions`]). Equality ignores spans, spacing and `r#`, so a rule can compare with
/// `==`.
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
// `syn::Type` is large, and larger with `span-locations`; an error holds few assumptions.
#[allow(clippy::large_enum_variant)]
pub enum Assumption {
    /// The path, as written, names the same item in crate B as where the Leaker read it. It has no
    /// generic arguments: they are analyzed on their own.
    Resolves(Path),
    /// The bare name (`LEN` in `W<LEN>`) names a type, not a const. Only the Leaker asks it
    /// ([`Rules::bare_types()`]); no error has it.
    IsType(Path),
    /// The projection written as written (`Self::A`, `<::p::S>::X`) names the same type in crate B.
    ProjectionResolves(Type),
    /// The type that the path names has no lifetime parameter, so the path hides none (`Wrapper` in
    /// `Fn(&u8, Self) -> Wrapper<u8>`). No generic arguments. Assumed where the copy writes a host for
    /// `Self`, or a leaked type with a lifetime in the inputs (E0106 in crate B if wrong).
    NoLifetimes(Path),
    /// The syntax written as written means the same in crate B: syntax the Leaker cannot read
    /// (`use other::*;`, a `mod`), or with no path of its own to resolve.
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

    pub(crate) fn key(&self) -> Key {
        match self {
            Assumption::Resolves(path)
            | Assumption::IsType(path)
            | Assumption::NoLifetimes(path) => Key::of_path(path),
            Assumption::ProjectionResolves(ty) => Key::of_tokens(ty.to_token_stream()),
            Assumption::SameTokens(tokens) => Key::of_tokens(tokens.clone()),
        }
    }

    fn word(&self) -> &'static str {
        match self {
            Assumption::Resolves(_) => "resolves",
            Assumption::IsType(_) => "is_type",
            Assumption::ProjectionResolves(_) => "projection",
            Assumption::SameTokens(_) => "tokens",
            Assumption::NoLifetimes(_) => "no_lifetimes",
        }
    }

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
/// holds wherever the copy writes it (for an absolute path: the crate is the same in crate B).
///
/// The Leaker asks:
///
/// - [`Assumption::Resolves`] of each relative path, and of each absolute path in a type (not
///   `::core::..` or `$crate::..`), without generic arguments. A path that the rule vouches for is
///   written as written, not leaked. A path that starts with `Self`, a generic in scope or a name
///   that a block declares is not asked.
/// - [`Assumption::IsType`] of a relative name alone in generic arguments (`LEN` in `W<'_, LEN>`),
///   where it cannot leak the type that holds it ([`Reason::UnknownKind`]).
/// - [`Assumption::NoLifetimes`] of a path that may hide a lifetime in a signature whose inputs name
///   `Self`, or in the output of one where a leaked type adds a lifetime to the inputs
///   ([Elided lifetimes](crate::Leaker#elided-lifetimes)).
///
/// A question is the assumption as written (`r#` and a leading `::` count; spans do not). In one call
/// the Leaker asks each question at most once, and may leave out one whose answer cannot change the
/// result: the answer may depend only on the question, so the rule should be pure. If the rule
/// panics, the call to the Leaker is rolled back and panics.
///
/// [`Referrer::assume()`] asks about each [`assumption`](ErrorItem::assumptions) of each error (never
/// a path that starts with `Self`). It drops an error if the rule vouches for all of them, else
/// removes the ones it vouches for; an error without assumptions stays. It also removes an entry that
/// needs no `Self` if the rule vouches for all its paths. The Leaker drops errors the same way when
/// its outermost call returns.
///
/// `()` vouches for nothing, a closure `Fn(&Assumption) -> bool` is a rule, `(A, B)` vouches for what
/// either does, and [`Rules`] builds the common rules. A closure needs the type of its parameter
/// (`|assumption: &Assumption| ..`) wherever you give it (E0282, E0631); [`Rules::or_if()`] needs
/// none.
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
/// Each method sets a flag and keeps the type, so a choice at run time keeps one type. [`or()`] and
/// [`or_if()`] add a rule of your own. The path rules vouch only for [`Assumption::Resolves`] of a
/// path without generic arguments; [`bare_types()`](Rules::bare_types) only for
/// [`Assumption::IsType`]; `prelude()` and `std_crates()` also for the [`Assumption::NoLifetimes`] of
/// the std types they know.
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
    /// Allows the paths that start with a primitive type (`bool`, `char`, `str`, integers, floats). You
    /// promise that the copy does not shadow them; [`Referrer::assertions()`] checks crate A.
    pub fn primitive(mut self) -> Self {
        self.primitive = true;
        self
    }

    /// Allows the paths that start with a name of the prelude of every edition, as of Rust 1.56
    /// (`std::prelude::v1`: `Box`, `Option`, `Vec`, `Clone`, `Iterator`, ..). You promise that the copy
    /// does not shadow them. It also vouches that `Box`, `Option`, `Result`, `String` and `Vec` have no
    /// lifetime parameter ([`Assumption::NoLifetimes`]).
    ///
    /// Names of later preludes are not allowed, as the copy may use an older edition or Rust (`TryFrom`,
    /// `TryInto`, `FromIterator`, `Future`, `IntoFuture`, `size_of`, ..): the help of their errors gives
    /// their absolute paths.
    ///
    /// A derive is a name like any other: this allows `Clone`, `Copy`, `Default`, `Eq`, `Ord`,
    /// `PartialEq` and `PartialOrd`, not `Debug` or `Hash`. Without this rule, `Clone` in `trait Tr:
    /// Clone` and `Sized` in `Self: Sized` are errors (a bare `?Sized` needs no rule).
    pub fn prelude(mut self) -> Self {
        self.prelude = true;
        self
    }

    /// Allows the paths that start with `std`, `core` or `alloc`, relative or absolute: the Leaker makes
    /// them no entries, and the copy writes them as written. You promise that the copy does not shadow
    /// the relative names. It also vouches [`Assumption::NoLifetimes`] for the std types without
    /// lifetime parameters that the Leaker knows. See also
    /// [`external_crates()`](Rules::external_crates).
    pub fn std_crates(mut self) -> Self {
        self.std_crates = true;
        self
    }

    /// Allows every absolute path (`::foo::X`), `::std` included: the Leaker makes a type of another
    /// crate no entry, and the copy writes it as written. You promise that each crate is the same in
    /// crate B.
    pub fn external_crates(mut self) -> Self {
        self.external_crates = true;
        self
    }

    /// Allows the paths that start with `crate`. Use it only if the copy is in the same crate as the
    /// item: in another crate, `crate::Foo` names another type.
    pub fn crate_paths(mut self) -> Self {
        self.crate_paths = true;
        self
    }

    /// Vouches for every [`Assumption::IsType`]: you promise that a bare name in generic arguments
    /// (`LEN` in `W<'_, LEN>`) is a type, not a const. The Leaker then leaks it alone where it cannot
    /// leak the type that holds it, and crate A's compiler checks it. A name that the same call reads
    /// alone as a type (`x: LEN`) needs no rule.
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

    /// Returns `true` if a built-in rule knows that the bare `path` names a type without lifetime
    /// parameters: a prelude type for `prelude()`, any std type for `std_crates()`.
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

/// The rule, asked through a call's answers, for the paths that may hide a lifetime
/// ([`Answers::no_lifetimes()`]).
pub(crate) struct Asked<'a, A: ?Sized> {
    pub(crate) rule: &'a A,
    pub(crate) answers: &'a mut Answers,
}

impl<A: Allow + ?Sized> Lifetimeless for Asked<'_, A> {
    fn holds(&mut self, path: &Path) -> bool {
        self.answers.no_lifetimes(self.rule, path)
    }
}

fn is_crate_path(path: &Path) -> bool {
    path.leading_colon.is_none()
        && path
            .segments
            .pairs()
            .next()
            .map_or(false, |seg| seg.value().ident == "crate")
}

/// The answers of the rule during one call of the [`Leaker`] or of [`Referrer::assume()`]: each
/// question ([`Allow`]) is asked once.
#[derive(Default)]
pub(crate) struct Answers {
    /// The answers for [`Assumption::Resolves`] of a path without generic arguments, by the path's text
    /// as written (a leading `::`, the names joined by `::`).
    paths: HashMap<String, bool, BuildHasherDefault<Fnv>>,
    /// The answers for the other assumptions.
    others: HashMap<Assumption, bool>,
    text: String,
    /// The paths that the rule vouched to have no lifetime parameter ([`Answers::no_lifetimes()`]), for
    /// the Referrer.
    lifetimeless: Vec<Path>,
}

impl Answers {
    /// Drops the errors whose assumptions `rule` vouches for, all of them; an error without assumptions
    /// stays. A staying error loses the assumptions that the rule vouches for, so rules given one after
    /// the other add up. A path that starts with `Self` is never vouched for, and not asked.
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

    /// Returns `true` if `rule` vouches for `assumption`: a [`Assumption::Resolves`] without generic
    /// arguments is the question of the analysis ([`Answers::allow_path()`]), any other is its own.
    fn allow_assumption<A: Allow + ?Sized>(&mut self, rule: &A, assumption: &Assumption) -> bool {
        let ask = || rule.allow(assumption);
        match assumption {
            Assumption::Resolves(path)
                if path.segments.iter().all(|seg| seg.arguments.is_none()) =>
            {
                self.answer(path, None, ask)
            }
            _ => {
                if let Some(&allowed) = self.others.get(assumption) {
                    return allowed;
                }
                let allowed = ask();
                self.others.insert(assumption.clone(), allowed);
                allowed
            }
        }
    }

    pub(crate) fn is_type<A: Allow + ?Sized>(&mut self, rule: &A, path: &Path) -> bool {
        self.allow_assumption(rule, &Assumption::IsType(path.clone()))
    }

    /// Returns `true` if `rule` vouches for [`Assumption::NoLifetimes`] of the bare `path`, and
    /// keeps it for the Referrer the first time.
    pub(crate) fn no_lifetimes<A: Allow + ?Sized>(&mut self, rule: &A, path: &Path) -> bool {
        let assumption = Assumption::NoLifetimes(path.clone());
        let asked = self.others.contains_key(&assumption);
        let vouched = self.allow_assumption(rule, &assumption);
        if vouched && !asked {
            self.lifetimeless.push(path.clone());
        }
        vouched
    }

    pub(crate) fn take_lifetimeless(&mut self) -> Vec<Path> {
        std::mem::take(&mut self.lifetimeless)
    }

    /// Returns `true` if `rule` vouches for [`Assumption::Resolves`] of `path` without its generic
    /// arguments (asked only if not known). `first` is the text of its first name, if known.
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

    /// The known answer for `path`, or what `ask` returns. `first` is the text of its first name, if
    /// known.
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
/// written; the [`assumptions`](ErrorItem::assumptions) of the error are what it assumes where
/// crate B writes it, mostly that the relative paths it writes so resolve there.
///
/// If several things apply, the reason is the first one in the order written. An elided lifetime,
/// `impl Trait`, a const parameter without a slot, a type that `syn` does not parse and a `for<..>`
/// lifetime ([`ElidedLifetime`](Reason::ElidedLifetime), [`ImplTrait`](Reason::ImplTrait),
/// [`ConstWithoutSlot`](Reason::ConstWithoutSlot), [`Unreadable`](Reason::Unreadable),
/// [`UnconstrainedLifetime`](Reason::UnconstrainedLifetime)) count only if there is no other.
///
/// A fault that rustc reports in crate A anyway gives no error: a `Self` that no item declares
/// (E0411), `Self` in the default of a struct parameter (E0735), a nested item that uses a generic
/// of the item around (E0401).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Reason {
    /// The path is not that of a type, and the Repeater carries only types: a trait (in a bound,
    /// supertrait, where predicate or impl), a path in a value that the Leaker reads
    /// ([`check_values`](crate::Leaker::check_values), [`check_bodies`](crate::Leaker::check_bodies), a
    /// discriminant, a const parameter's default, a const argument of a bound), a macro, an attribute,
    /// or a path of unknown kind (the root of a `use`, a path in macro tokens).
    ///
    /// ```ignore
    /// struct S<T: MyTrait>(T);                 // `MyTrait`: Resolves(MyTrait)
    /// trait Tr { const C: usize = crate::LEN; } // `crate::LEN`, with `check_values`
    /// ```
    ///
    /// Write an absolute path, or vouch for the path with an [`Allow`] rule
    /// ([`Referrer::assume()`](crate::Referrer::assume)).
    NotAType,
    /// The type holds an elided lifetime, which no impl of the Repeater can name: `'_`, a reference
    /// without a lifetime, a trait object under one (`&dyn Tr`), or a leaked type in the inputs of a
    /// signature whose output takes its lifetime by elision (E0106, also where a path in the inputs
    /// or the output hides it: `Ref<u8>`). The path of the type is written as written; the types in
    /// its arguments are still leaked.
    ///
    /// Name the lifetime, or write the path as an absolute path.
    ElidedLifetime,
    /// The type holds `impl Trait`, which means something only where it is written.
    ///
    /// Write the path as an absolute path, or use a generic.
    ImplTrait,
    /// The type holds `_`, which rustc infers where it is written (`let v: MyType<_>` in a body).
    ///
    /// Write the type in full, or the path as an absolute path.
    Inferred,
    /// The type holds an associated type whose trait is not known: `Self::A` where `Self` is a
    /// type, or `<u8>::X`. The impl of the Repeater has no trait to take `A` from.
    ///
    /// Write `<Self as Tr>::A`.
    UnknownTrait,
    /// A lifetime that the output of a method names would be unconstrained in the copy (E0195): it is
    /// late-bound in the trait, but early-bound in the copy, because only a leaked type keeps it in the
    /// inputs, or a trait object takes it by default. This is an error in the methods of traits and
    /// trait impls. Also a `for<'x>` lifetime of an output that only a leaked type would keep (E0581,
    /// E0582).
    ///
    /// ```ignore
    /// trait Tr { fn f<'x>(&self, a: Wrap<'x>) -> &'x u8; }  // `Wrap<'x>`: Resolves(Wrap)
    /// ```
    ///
    /// Keep the lifetime in an input that is not leaked: `fn f<'b>(&'b self, x: Wrap<'b>) -> &'b u8`.
    UnconstrainedLifetime,
    /// A bare identifier argument (`N` in `Wrap<N>`) may be a type or a const. The Leaker leaks the type
    /// that holds it whole, which is right for both. Where something keeps that from being interned, it
    /// leaks the name alone only if the rule vouches that it is a type ([`Assumption::IsType`],
    /// [`Rules::bare_types()`]; wrong for a const: E0573, E0747) or the same call reads the name alone
    /// as a type (`x: LEN`) with no generic, local or block item of that name between (a scope of
    /// `enter_*` knows only the types visited before). Else the copy writes the holder as written, and
    /// assumes that the identifiers resolve, then the other relative paths in it: this error, or the
    /// error of the other fault.
    ///
    /// ```ignore
    /// // `::p` allowed
    /// struct S { a: ::p::W<Self::A, LEN> }            // Resolves(LEN)
    /// struct S { a: ::p::W<Self::A, LEN, Other<u8>> } // Resolves(LEN), Resolves(Other)
    /// struct S<T: ::p::Tr<LEN>>(T);                   // Resolves(LEN)
    /// ```
    ///
    /// Write an absolute path (`{ crate::N }` for a const), or remove the other fault.
    UnknownKind,
    /// The type is in a bound or where predicate, and the copy would write it as a path through the
    /// Repeater, which rustc does not normalize while it proves a bound (E0277, E0275). This is so where:
    ///
    /// - a bound in its context names a leaked type, `Self`, `Self::A`, or an associated type that
    ///   rustc replaces by its type (`<u8 as Tr>::A`; a `T::Item` that a predicate fixes, or whose `T`
    ///   has a bound from outside the standard library; E0275, E0284);
    /// - a where predicate that names `Self` holds it, in an item with a type or const generic: a
    ///   struct, enum, union, impl, or a method of an impl. It is an error even if an impl proves the
    ///   predicate, as the Leaker cannot tell; without such a generic the impl proves it;
    /// - a supertrait that names `Self` holds it;
    /// - it is the self type of an impl, where `Self` stands for it: a bound of the impl names `Self`,
    ///   or a bound of its generics names a leaked type and a bound or where predicate of the impl or of
    ///   a method names `Self`;
    /// - a where predicate in its context is on a type that is no generic, holds a leaked type and
    ///   names a type or const generic (`Pair<T, T>: Clone`; not one of `Sized` only, nor one that
    ///   names `Self`): the impl that proves it may need it (a derived `Clone` needs `T: Clone`), and
    ///   the Leaker cannot tell. Each such type is written as written.
    ///
    /// ```ignore
    /// struct S<T>(T) where Rel<Self>: Copy;  // `Rel<Self>`: Resolves(Rel)
    /// impl<T: Into<R0>> S1<T> { fn m<Y: AsRef<Self>>(y: Y) {} }  // `S1<T>`: Resolves(S1)
    /// ```
    ///
    /// A self type that holds a bare identifier that the rule does not vouch to be a type (`W<T, LEN>`)
    /// is written whole, so it assumes that every relative path in it resolves; `Self::A` there assumes
    /// [`Assumption::ProjectionResolves`]. In an impl, `Self` itself has no error: the type it stands
    /// for is at fault, also in a scope entered with
    /// [`Leaker::enter_impl()`](crate::Leaker::enter_impl). The copy writes it as written at the self
    /// type only (`x: S1<T>` in a method is an entry).
    ///
    /// Limits, with no error: where a generic has an associated type fixed (`T: Iterator<Item = u8>`),
    /// the contexts leave out the bounds that name `T` (`T: Fn(Wrap<T>)`), so the Repeater impl fails
    /// (E0277) if the leaked type needs one. An entry that names `Self` keeps them, and in a predicate
    /// it is an error (`T: Fn(Wrap<T>)`, not `T: From<T>`), as `Wrap` may be an alias of a projection.
    ///
    /// Write the type with an absolute path, or use it outside the bounds. Vouching for the error
    /// makes the copy compile only for a where predicate on a type.
    BoundCycle,
    /// A type in the default of a trait parameter names `Self`: its entry needs `Self` to implement the
    /// trait, and so the parameter that it is the default of.
    ///
    /// Write the default without `Self`.
    DefaultNeedsItself,
    /// The type of a const parameter is not a primitive type (`type Size = usize;`), and the Repeater
    /// passes a const only by its primitive type. The declaration has this error if the path of the type
    /// is relative, and so has each type that uses the parameter, as it is not interned: its path is
    /// written as written, and the types in its arguments are leaked on their own
    /// (`Rel<N, Local<u8>>` leaks `Local<u8>`). The parameter has one more, whose syntax is its
    /// type; it assumes that the type resolves, and a rule that vouches for that path drops it.
    ///
    /// ```ignore
    /// trait Tr<const N: Size> { fn f(&self) -> Rel<N, Local<u8>>; }
    /// // `Size` at the declaration, `Rel<N, Local<u8>>` (Resolves(Rel)), and `Size` for `N`
    /// ```
    ///
    /// Write the primitive type (`const N: usize`).
    ConstWithoutSlot,
    /// Syntax that the Leaker cannot read, so it cannot find the paths in it. In a value or a body that
    /// it reads: a macro whose arguments are not expressions, a macro in item position, a glob import,
    /// or syntax that `syn` does not parse. In a type: a closure, an assignment or a macro in an
    /// expression (`[u8; m!()]`), a type that `syn` does not parse, or a bound in parentheses with a
    /// binder. Also a `mod` item given to [`View::visit_item()`](crate::View::visit_item) or met in an
    /// item there (the syntax is `mod name`, which it assumes means the same): the Leaker analyzes no
    /// module. A `mod` inside a type (an array length) is read with the type.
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
/// [`Referrer::errors()`](crate::Referrer::errors) lists them in the order found. `message` says
/// what is wrong, `notes` say why, and `help` says what to write instead. Each note and the help
/// come with the tokens they are about, so a macro can report them at their own spans.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self, a: MyType<'_>); }));
/// let referrer = leaker.into_referrer();
/// let item = &referrer.errors()[0];
/// let message = "`MyType<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name";
/// assert_eq!(item.message, message);
/// assert_eq!(item.reason, Reason::ElidedLifetime);
/// assert_eq!(item.syntax.to_string(), "MyType < '_ >"); // the whole `MyType<'_>`
/// assert_eq!(item.assumptions, [Assumption::Resolves(parse_quote!(MyType))]);
/// assert_eq!(item.notes[0].1, "it cannot be leaked as a whole because of `'_`");
/// let help = "write `MyType` with an absolute path (`crate::MyType` for this crate, `::other::MyType` for another crate)";
/// assert_eq!(item.help_text(), Some(help));
/// assert_eq!(format!("{}", item), item.message);
/// assert!(format!("{:#}", item).ends_with(&format!("\n  = help: {}", help)));
/// ```
///
/// Report an error from a macro with [`emit()`](ErrorItem::emit) (the nightly diagnostic, else
/// [`to_compile_error()`](ErrorItem::to_compile_error)); `syn::Error::from(error)` is a
/// [`syn::Error`] at the span of the syntax. `{}` shows the message alone, `{:#}` also the notes and
/// the help, as the compile error does. [`ToTokens`] and [`Parse`] write and read an error as one
/// brace group, to pass it to a macro of the same type-leak version.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ErrorItem {
    /// The syntax that the error is about, as written: the error is reported at its span
    /// ([`ErrorItem::span()`]). No rule is asked about it.
    pub syntax: TokenStream,
    /// What keeps the part from being leaked.
    pub reason: Reason,
    /// What is wrong, in one line: the syntax and why it keeps the part from being leaked (`Base` is a
    /// trait path, and a Repeater carries types only).
    pub message: String,
    /// Why, the most useful first, each with the tokens it is about: the reason's note, then what keeps
    /// the type from being leaked whole, then other paths that depend on where they are written. A
    /// relative path that would be leaked once the fault is fixed (`Local` in `Base<Local>`) is no note:
    /// it is in [`assumptions`](ErrorItem::assumptions).
    pub notes: Vec<(TokenStream, String)>,
    /// What to write instead, with the tokens it is about. `None` only if [`Parse`] read an error
    /// without it.
    pub help: Option<(TokenStream, String)>,
    /// What the copy assumes where crate B writes it: mostly that the relative paths it writes as
    /// written resolve there, without generic arguments (`MyType` for `MyType<'_, Rel>`: the arguments
    /// are analyzed on their own). A part written whole, or `dyn A + B`, has several. For
    /// [`Reason::ConstWithoutSlot`] it is the type of the const parameter, which may be absolute.
    ///
    /// A rule drops the error if it vouches for each. If it is empty, no promise makes the copy right,
    /// and no rule drops the error. Only `Self` alone gives such an error, in a signature whose output
    /// takes a lifetime that a path hides (`T: Fn(Iter<u8>, Self) -> &u8`), where the host that the copy
    /// writes adds one ([`Referrer::finish()`](crate::Referrer::finish) tells when it counts). Where the
    /// inputs give the lifetime, that error lists instead the paths of the output that may hide it
    /// ([`Assumption::NoLifetimes`]).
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
    /// itself: use it to build or compare tokens. A macro reports with [`emit()`](ErrorItem::emit).
    #[must_use]
    pub fn to_compile_error(&self) -> TokenStream {
        self.to_syn_error().to_compile_error()
    }

    /// Reports the error from a proc macro, and returns the tokens to give back. On nightly, inside a
    /// proc macro, it emits a `Diagnostic` with the notes and the help at their own spans, and returns
    /// none; elsewhere it returns [`to_compile_error()`](ErrorItem::to_compile_error).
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

    /// The message, then a `= note: ..` line for each note and a `= help: ..` line.
    fn full_text(&self) -> String {
        let mut text = self.message.clone();
        for (_, note) in &self.notes {
            text.push_str("\n  = note: ");
            text.push_str(note);
        }
        if let Some((_, help)) = &self.help {
            text.push_str("\n  = help: ");
            text.push_str(help);
        }
        text
    }

    fn to_syn_error(&self) -> syn::Error {
        syn::Error::new_spanned(&self.syntax, self.full_text())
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

/// Equal if all fields are equal; tokens are compared by text, not by span or spacing.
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

fn same_tokens(a: &TokenStream, b: &TokenStream) -> bool {
    TokenText::of(a.clone()) == TokenText::of(b.clone())
}

/// Writes the message. `{:#}` adds the notes and the help, as the compile error shows them: a
/// `= note: ..` line for each note, then a `= help: ..` line.
impl std::fmt::Display for ErrorItem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.alternate() {
            f.write_str(&self.full_text())
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for ErrorItem {}

/// Converts into a [`syn::Error`] at the span of the syntax. The text is the message, then a
/// `= note: ..` line for each note and a `= help: ..` line.
impl From<ErrorItem> for syn::Error {
    fn from(item: ErrorItem) -> Self {
        item.to_syn_error()
    }
}

/// Reads an [`ErrorItem`] that its [`ToTokens`] wrote, and leaves the tokens after it. Fails on an
/// unknown reason, word or assumption, or an assumption that is not all of its parentheses.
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

/// Writes the [`ErrorItem`] as one brace group for its [`Parse`]. It reports nothing: see
/// [`emit()`](ErrorItem::emit).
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
/// - It reads as a slice of [`ErrorItem`]s, or as a `Vec` with [`into_vec()`](ReferrerError::into_vec).
/// - It is a `std::error::Error` whose text is the messages, one per line (`{:#}`: with the notes
///   and the help).
/// - [`ToTokens`] writes a `compile_error!` for each error.
/// - `From` makes one [`syn::Error`] of them, so a proc macro can use `?`.
///
/// ```
/// # use {syn::*, type_leak::*};
/// # use template_quote::ToTokens;
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S(MyType<'_>, Other<'_>);));
/// let errors = leaker.into_referrer().finish().unwrap_err();
/// // One error for each type, in the order found.
/// assert_eq!(errors.len(), 2);
/// assert_eq!(errors[0].syntax.to_string(), "MyType < '_ >");
/// assert_eq!(
///     errors.to_string(),
///     "`MyType<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name\n\
///      `Other<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"
/// );
/// // A `compile_error!` for each error, or one `syn::Error` for a macro's `?`.
/// assert_eq!(errors.to_token_stream().to_string().matches("compile_error").count(), 2);
/// assert_eq!(Error::from(errors).into_iter().count(), 2);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferrerError(pub(crate) Vec<ErrorItem>);

impl ReferrerError {
    /// Returns the errors, in the order found (never empty).
    pub fn into_vec(self) -> Vec<ErrorItem> {
        self.0
    }
}

/// Reads the errors as a slice (`len()`, `[0]`, `iter()`).
impl std::ops::Deref for ReferrerError {
    type Target = [ErrorItem];

    fn deref(&self) -> &[ErrorItem] {
        &self.0
    }
}

/// Goes through the errors, in the order found.
impl IntoIterator for ReferrerError {
    type Item = ErrorItem;
    type IntoIter = std::vec::IntoIter<ErrorItem>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

/// Goes through the errors by reference, in the order found.
impl<'a> IntoIterator for &'a ReferrerError {
    type Item = &'a ErrorItem;
    type IntoIter = std::slice::Iter<'a, ErrorItem>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// Writes the messages of the errors, one per line. `{:#}` writes each error as
/// [`ErrorItem`] does.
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
impl std::error::Error for ReferrerError {}

/// Writes the [`ErrorItem::to_compile_error()`] of each error, in the order found. To report with
/// the nightly diagnostic, call [`ErrorItem::emit()`] for each.
impl ToTokens for ReferrerError {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for error in &self.0 {
            tokens.extend(error.to_compile_error());
        }
    }
}

/// Makes one [`syn::Error`] of the errors: each is converted as an [`ErrorItem`] is, and they are
/// joined in order with [`syn::Error::combine()`].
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

pub(crate) const SELF_ELISION_HEADLINE: &str =
    "the type written for `Self` adds a lifetime, so the output's elided lifetime is ambiguous";

/// The errors of `conflict`. A type that holds a `Self` whose host breaks an elision, and cannot be
/// leaked whole ([`Checked::hosted`]), gives two: the error of `Self` (it assumes only
/// [`Assumption::NoLifetimes`]) and, if the copy writes a relative path in the type, its own.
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
    // Only the error of a `Self` whose host breaks a signature assumes nothing (or only
    // `NoLifetimes`); `Referrer::finish()` tells it by its syntax and reason.
    debug_assert!(
        !assumptions.is_empty() || reason != Reason::BoundCycle,
        "a BoundCycle error without assumptions: {}",
        tidy(&tokens)
    );
    Some(ErrorItem {
        syntax: cause.to_token_stream(),
        assumptions,
        reason,
        message: conflict
            .headline
            .clone()
            .unwrap_or_else(|| message_of(reason, first)),
        notes,
        help: Some(help),
    })
}

/// The message of an error that has no headline of its own: what `first`, the syntax that the copy
/// writes as written, is, and why that keeps it from being leaked. One line.
fn message_of(reason: Reason, first: &Syntax) -> String {
    let mut name = tidy(&first.shown());
    if matches!(first, Syntax::Macro(_)) {
        name.push('!');
    }
    let not_a_type =
        |what: &str| format!("`{}` is {}, and a Repeater carries types only", name, what);
    let cannot = |because: &str| format!("`{}` cannot be leaked because of {}", name, because);
    match reason {
        Reason::NotAType => match first {
            Syntax::Trait(_) => not_a_type("a trait path"),
            Syntax::Expr(_) => not_a_type("a path in a value"),
            Syntax::Macro(_) => not_a_type("a macro"),
            Syntax::Unreadable(_) => not_a_type("a trait bound"),
            // Not reported as such: the paths of the other kinds are of a type or of unknown kind.
            Syntax::Type(_) | Syntax::Lifetime(_) | Syntax::Unknown(_) => not_a_type("not a type"),
        },
        Reason::ElidedLifetime => cannot("an elided lifetime, which a Repeater impl cannot name"),
        Reason::ImplTrait => cannot("`impl Trait`, which means something only where it is written"),
        Reason::Inferred => cannot("`_`, which rustc infers only where it is written"),
        Reason::UnknownTrait => {
            cannot("an associated type with no trait, which a Repeater impl cannot resolve")
        }
        Reason::UnconstrainedLifetime => {
            cannot("a lifetime that no input keeps, which the copy would leave unconstrained")
        }
        Reason::ConstWithoutSlot => {
            cannot("a const parameter of a non-primitive type, which a Repeater cannot pass")
        }
        Reason::Unreadable => cannot("syntax that the Leaker cannot read"),
        // These have a headline of their own.
        Reason::UnknownKind => {
            format!(
                "`{}` may be a const, and a Repeater carries types only",
                name
            )
        }
        Reason::BoundCycle => format!(
            "`{}` is in a bound or where predicate that the copy cannot prove",
            name
        ),
        Reason::DefaultNeedsItself => {
            format!(
                "`{}` is in the default of a parameter, and names `Self`",
                name
            )
        }
    }
}

/// What the copy of the error of `cause` assumes: that each of `paths` (the relative paths it writes
/// as written) resolves; without any, what it writes of `cause` ([`written()`]); for `Self` alone,
/// nothing, as no promise makes that copy compile.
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

/// The offending path of `cause`: the path of a type, trait, expression or macro, or the trait of a
/// bound that a path does not hold (`for<'a> Fn(&'a u8)`, `(Clone)`).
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

/// The help for the path of `cause`: the absolute path of a prelude item, else how to write the path
/// in full at its first segment. `default_object`: a trait object takes its lifetime from the path
/// around it.
fn absolute_path_help(cause: &Syntax, default_object: bool) -> (TokenStream, String) {
    let tokens = cause.shown();
    let path = offending_path(cause);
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
                let path = without_arguments(path);
                options.push(format!(
                    "write `{}` with an absolute path ({})",
                    tidy(&path.to_token_stream()),
                    absolute_forms(&path, "")
                ));
            }
            Some(path) => {
                let name = tidy(&without_arguments(path).to_token_stream());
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
