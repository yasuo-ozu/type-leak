//! The errors of the analysis by the [`Leaker`](crate::Leaker): an [`ErrorItem`] for each part of
//! an item that cannot be interned ([recovery](crate::Leaker#errors-and-recovery)).

use crate::analysis::{Checked, Part};
use crate::result::Place;
use crate::util::{
    absolute_example, has_lifetime_bound, ident_name, is_bare_self, or_list, path_type, same_name,
    self_head, tidy, unwrap_type_group, without_arguments, KNOWN_NAMES,
};
use proc_macro2::{Delimiter, Literal, Span, TokenStream, TokenTree};
use std::hash::{Hash, Hasher};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    braced, bracketed, parenthesized, token, Expr, ExprPath, Ident, Lifetime, LitInt, LitStr, Path,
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
#[derive(PartialEq, Eq, Hash)]
enum TokenText {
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
    fn of(stream: TokenStream) -> Vec<TokenText> {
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

/// What the copy assumes where crate B writes it; a rule ([`Allow`](crate::Allow)) vouches for it.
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
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self, a: MyType<'_, Rel>); }));
/// let result = leaker.result();
/// // The copy writes `MyType` as written, and leaks `Rel`.
/// let error = &result.errors()[0];
/// assert_eq!(error.assumptions, [Assumption::Resolves(parse_quote!(MyType))]);
/// assert!(error.assumptions[0].starts_with(&parse_quote!(MyType)));
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Assumption {
    /// The path, written as written, names the same item in crate B as where the Leaker read it.
    /// It has no generic arguments: they are analyzed on their own.
    Resolves(Path),
    /// The bare name (`LEN` in `W<LEN>`) names a type, not a const. No error has it yet.
    IsType(Path),
    /// The projection written as written (`Self::A`, `<::p::S>::X`) names the same type in crate B.
    ProjectionResolves(Type),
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

    /// The word of the variant in the serialized form of an [`ErrorItem`].
    pub(crate) fn word(&self) -> &'static str {
        match self {
            Assumption::Resolves(_) => "resolves",
            Assumption::IsType(_) => "is_type",
            Assumption::ProjectionResolves(_) => "projection",
            Assumption::SameTokens(_) => "tokens",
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
            Assumption::Resolves(path) | Assumption::IsType(path) => path.to_tokens(tokens),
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
    /// Write an absolute path, or allow the path with an [`Allow`](crate::Allow) rule.
    NotAType,
    /// The type holds an elided lifetime, which no impl of the Repeater can name: `'_`, a
    /// reference without a lifetime, a trait object under such a reference (`&dyn Tr`), or a
    /// leaked type in the inputs of a signature whose output takes its lifetime by elision (E0106,
    /// also where a path hides the lifetime: `Ref<u8>`). The path of the type is written as
    /// written, and the types in its arguments are still leaked.
    ///
    /// ```ignore
    /// trait Tr { fn f(&self) -> MyType<'_, Local>; }  // `MyType<'_, Local>`: Resolves(MyType)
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
    /// A bare identifier argument (`N` in `Wrap<N>`) may be a type or a const, and something else
    /// keeps the type that holds it from being interned whole. The copy writes the holder as
    /// written, and it assumes that the identifiers resolve, then the other relative paths in it
    /// ([Bare identifiers and consts](crate::Leaker#bare-identifiers-and-consts)).
    ///
    /// ```ignore
    /// // `::p` allowed
    /// struct S { a: ::p::W<Self::A, LEN> }            // Resolves(LEN)
    /// struct S { a: ::p::W<Self::A, LEN, Other<u8>> } // Resolves(LEN), Resolves(Other)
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
    /// A self type that holds a bare identifier (`W<T, LEN>`) is written whole, so it assumes that
    /// every relative path in it resolves. `Self::A` there assumes the projection
    /// ([`Assumption::ProjectionResolves`]). In an impl, the `Self` itself has no error: the type
    /// that it stands for is the one at fault. Only a scope entered with
    /// [`Leaker::enter_impl()`](crate::Leaker::enter_impl) gives an error for `Self` alone, which
    /// assumes nothing, as the Leaker does not walk the self type there: no promise makes that copy
    /// compile, so no rule drops the error.
    ///
    /// Write the type with an absolute path, or use it outside the bounds: allowing the error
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

    /// The word that names the reason in the serialized form of an [`ErrorItem`].
    fn name(self) -> &'static str {
        match self {
            Reason::NotAType => "NotAType",
            Reason::ElidedLifetime => "ElidedLifetime",
            Reason::ImplTrait => "ImplTrait",
            Reason::Inferred => "Inferred",
            Reason::UnknownTrait => "UnknownTrait",
            Reason::UnconstrainedLifetime => "UnconstrainedLifetime",
            Reason::UnknownKind => "UnknownKind",
            Reason::BoundCycle => "BoundCycle",
            Reason::DefaultNeedsItself => "DefaultNeedsItself",
            Reason::ConstWithoutSlot => "ConstWithoutSlot",
            Reason::Unreadable => "Unreadable",
        }
    }

    /// Reads the reason that `ident` names.
    fn parse(ident: &Ident) -> syn::Result<Self> {
        let name = ident.to_string();
        Self::ALL
            .iter()
            .copied()
            .find(|reason| reason.name() == name)
            .ok_or_else(|| syn::Error::new(ident.span(), format!("unknown reason `{}`", name)))
    }
}

/// One error of the analysis: a part of an item that cannot be leaked.
///
/// [`LeakerResult::errors()`](crate::LeakerResult::errors) lists them in the order found.
/// `message` says what is wrong, `notes` say why, and `help` says what to write instead. Each note
/// and the help come with the tokens that they are about, so a macro can report them at their own
/// spans.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// leaker.intern_trait(&parse_quote!(trait Tr { fn f(&self, a: MyType<'_>); }));
/// let result = leaker.result();
/// let item = &result.errors()[0];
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
    /// Where the error is: in a value or a body that the Leaker reads, in a default, in both or in
    /// neither. An [`Allow`](crate::Allow) rule is asked at this place.
    ///
    /// ```ignore
    /// // In crate a, with the values and the bodies read.
    /// trait Tr<U = Rel<'_>> {          // `Rel<'_>`: in_default
    ///     fn f(&self) { rel::f(); }    // `rel::f`: in_value and in_default
    /// }
    /// impl ::a::Tr for X {
    ///     fn f(&self) { rel::f(); }    // `rel::f`: in_value
    /// }
    /// struct S(Rel<'_>);               // `Rel<'_>`: neither
    /// ```
    pub place: Place,
    /// What the copy assumes where crate B writes it, one for each place: mostly that the relative
    /// paths that it writes as written resolve there, without generic arguments (`MyType` for
    /// `MyType<'_, Rel>`: what is inside the arguments is analyzed on its own, with its own errors
    /// and entries). A part written whole, or `dyn A + B`, has several. The path of the error of a
    /// const parameter ([`Reason::ConstWithoutSlot`]) is its type, which may be absolute.
    ///
    /// A rule drops the error if it vouches for each. If it is empty, no promise makes the copy
    /// right, and no rule drops the error: only a `Self` in a predicate of a scope entered with
    /// [`Leaker::enter_impl()`](crate::Leaker::enter_impl) gives such an error
    /// ([`Reason::BoundCycle`]).
    pub assumptions: Vec<Assumption>,
    /// What the error is about in the Referrer, for
    /// [`LeakerResult::ignore()`](crate::LeakerResult::ignore).
    pub(crate) link: Link,
}

/// What an error is about, for [`LeakerResult::ignore()`](crate::LeakerResult::ignore): the
/// analysis gives `raw`, which the Leaker resolves to indices. Serialized after the assumptions,
/// each word if it is set: `id N`, `part N`, `inner [N, ..]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Link {
    /// The number that the errors held in `inner` are known by: set only for an error that some
    /// other error holds. It counts the errors of the Leaker in the order found, also those that a
    /// rule dropped, so it stays the same when errors are dropped.
    pub(crate) id: Option<usize>,
    /// The index in the parts of the Referrer of the part that the copy writes as written for
    /// this error.
    pub(crate) part: Option<usize>,
    /// The errors revealed inside its part, by `id`.
    pub(crate) inner: Vec<usize>,
    /// What the analysis knows, until the Leaker makes the result.
    pub(crate) raw: Raw,
}

/// What the analysis knows of what an error is about.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Raw {
    /// The part that the copy writes as written.
    pub(crate) part: Option<Part>,
}

impl Link {
    /// Counts `by` more errors before these: for an error recorded after others.
    pub(crate) fn shift(&mut self, by: usize) {
        self.id = self.id.map(|id| id + by);
        for id in &mut self.inner {
            *id += by;
        }
    }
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
/// span or spacing. The part of the Referrer that the error is about (hidden, for
/// [`LeakerResult::ignore()`](crate::LeakerResult::ignore)) must be equal too.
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
            && self.place == other.place
            && self.assumptions == other.assumptions
            && self.link == other.link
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
/// let error: Error = leaker.result().errors()[0].clone().into();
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
        let (mut place, mut assumptions) = (Place::default(), Vec::new());
        let mut link = Link::default();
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
                "id" => link.id = Some(item.parse::<LitInt>()?.base10_parse()?),
                "part" => link.part = Some(item.parse::<LitInt>()?.base10_parse()?),
                "inner" => {
                    let list;
                    bracketed!(list in item);
                    let ids = Punctuated::<LitInt, Token![,]>::parse_terminated(&list)?;
                    for id in ids {
                        link.inner.push(id.base10_parse()?);
                    }
                }
                "value" => place.in_value = true,
                "default" => place.in_default = true,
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
            place,
            assumptions,
            link,
        })
    }
}

/// Writes the [`ErrorItem`] as one brace group for its [`Parse`]. This does not report the error:
/// see [`emit()`](ErrorItem::emit).
impl ToTokens for ErrorItem {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let reason = Ident::new(self.reason.name(), Span::call_site());
        let syntax = &self.syntax;
        let message = &self.message;
        let notes: Vec<TokenStream> = self
            .notes
            .iter()
            .map(|(at, note)| quote!((#at) #note))
            .collect();
        let help = self.help.as_ref().map(|(at, help)| quote!((#at) #help));
        let value = self
            .place
            .in_value
            .then(|| Ident::new("value", Span::call_site()));
        let default = self
            .place
            .in_default
            .then(|| Ident::new("default", Span::call_site()));
        let assumptions = (!self.assumptions.is_empty()).then(|| {
            let assumptions: Vec<TokenStream> = self
                .assumptions
                .iter()
                .map(|assumption| {
                    let word = Ident::new(assumption.word(), Span::call_site());
                    quote!(#word (#assumption))
                })
                .collect();
            quote!(assumptions [#(for assumption in &assumptions), { #assumption }])
        });
        let link = &self.link;
        let number = |n: usize| Literal::usize_unsuffixed(n);
        // `name N`, if the number is set.
        let word = |name: &str, n: Option<usize>| {
            let name = Ident::new(name, Span::call_site());
            n.map(|n| {
                let n = number(n);
                quote!(#name #n)
            })
        };
        let id = word("id", link.id);
        let part = word("part", link.part);
        let inner = (!link.inner.is_empty()).then(|| {
            let ids: Vec<Literal> = link.inner.iter().map(|&id| number(id)).collect();
            quote!(inner [#(for id in &ids), { #id }])
        });
        tokens.extend(quote!({
            (#syntax) #reason #message [#(for note in &notes), { #note }] #help #value #default
            #assumptions #id #part #inner
        }));
    }
}

pub(crate) const SELF_NOTE: &str =
    "`Self` has no meaning here: it is declared only by a struct, an enum, a \
                         union, an impl or a trait, not by a module or generics";

pub(crate) const SELF_HELP: &str = "write the type instead of `Self`";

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
    Some(ErrorItem {
        syntax: cause.to_token_stream(),
        assumptions: assumptions(&conflict.paths, &cause),
        reason,
        message: conflict
            .headline
            .clone()
            .unwrap_or_else(|| format!("use absolute path: '{}'", tidy(&tokens))),
        notes,
        help: Some(help),
        place: conflict.place,
        link: Link {
            raw: Raw {
                part: conflict.part.clone(),
            },
            ..Link::default()
        },
    })
}

/// What the copy of the error of `cause` assumes ([`ErrorItem::assumptions`]), where `paths` are
/// the relative paths that it writes as written (bare): that each resolves. Without such a path,
/// what it writes as written: a projection names the same type (`Self::A`), a path resolves, other
/// syntax means the same; `Self` alone (a scope entered with `enter_impl()`), nothing, as no
/// promise makes that copy compile.
fn assumptions(paths: &[Syntax], cause: &Syntax) -> Vec<Assumption> {
    if !paths.is_empty() {
        // Only the type of a const parameter may be no path (refused Rust): no rule allowed it.
        return paths
            .iter()
            .map(|path| path.path().cloned().map(Assumption::Resolves))
            .collect::<Option<_>>()
            .unwrap_or_default();
    }
    match cause {
        Syntax::Type(ty) if is_bare_self(ty) => Vec::new(),
        Syntax::Type(ty) if is_projection(ty) => vec![Assumption::ProjectionResolves(ty.clone())],
        _ => match cause.path() {
            Some(path) if path.segments.iter().all(|seg| seg.arguments.is_none()) => {
                vec![Assumption::Resolves(path.clone())]
            }
            _ => vec![Assumption::SameTokens(cause.to_token_stream())],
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
    KNOWN_NAMES
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(name, absolute, _)| format!("use `{}` instead of `{}`", absolute, name))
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
                options.push("write the type instead of `Self`".to_string());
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
