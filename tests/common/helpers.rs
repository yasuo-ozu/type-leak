//! Helpers that the root tests (`tests/common/mod.rs`) and the test macro crate
//! (`tests/crates/macro/lib.rs`) both use: one file, which each mounts with `#[path]` and
//! re-exports. The rules that differ between them (`vouching`, `recovered`, `needs_self`) are in
//! each.
#![allow(dead_code)] // Each crate uses a part.

use proc_macro2::{Spacing, Span, TokenStream, TokenTree};
use std::borrow::Borrow;
use std::collections::HashSet;
use std::result::Result;
use syn::punctuated::Punctuated;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::repeater::{DigitProjectionError, DigitRepeater, Projection, Repeater};
use type_leak::{Assumption, EntryId, ErrorItem, Leaker, Reason, Referrer, ReferrerError};
use type_leak::{ContextId, Substitute};

/// The messages of the errors, one per line.
pub fn messages(errors: &[ErrorItem]) -> String {
    errors
        .iter()
        .map(|item| item.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The help for the relative `path` (without arguments; a macro has its `!`): the form for another
/// crate, after the form for this crate if the rule vouches for it (`this_crate`). A path of several
/// segments may start with the name of the crate.
pub fn absolute_help(path: &str, this_crate: bool) -> String {
    let other = if path.contains("::") {
        format!("::{}", path)
    } else {
        format!("::other::{}", path)
    };
    let in_crate = match this_crate {
        true => format!("`crate::{}` for this crate, ", path),
        false => String::new(),
    };
    format!(
        "write `{}` with an absolute path ({}`{}` for another crate)",
        path, in_crate, other
    )
}

/// The errors as one `syn::Error`, one for each in order. Panics if there is none.
pub fn to_syn_error(items: &[ErrorItem]) -> syn::Error {
    let mut errors = items.iter().cloned().map(syn::Error::from);
    let mut combined = errors.next().expect("at least one error");
    for error in errors {
        combined.combine(error);
    }
    combined
}

/// A use site: the arguments `args` of the parameters `params`, each by its position
/// ([`answers()`]). A parameter that `args` do not reach keeps its name.
#[derive(Clone, Debug, Default)]
pub struct Site {
    params: Punctuated<GenericParam, Token![,]>,
    args: Vec<GenericArgument>,
}

/// The site that gives the parameter at each position in `params` the argument at that position in
/// `args`.
pub fn answers(params: &Punctuated<GenericParam, Token![,]>, args: &[GenericArgument]) -> Site {
    Site {
        params: params.clone(),
        args: args.to_vec(),
    }
}

/// The site that gives nothing: every name stays (the scope of the analysis).
pub fn identity() -> Site {
    Site::default()
}

/// The name that stands for `Self` in [`Site::substitute()`].
const SELF_PARAM: &str = "__TlSelf";

impl Site {
    /// What `Referrer::complete_args()` gives for the site, at an item that declares the parameters
    /// that the arguments reach, without their bounds and defaults. With `self_ty`, a last type
    /// parameter [`SELF_PARAM`] has it.
    pub fn substitute(&self, self_ty: Option<&Type>) -> Result<Substitute, DigitProjectionError> {
        let mut params: Punctuated<GenericParam, Token![,]> = self
            .params
            .iter()
            .take(self.args.len())
            .map(bare_param)
            .collect();
        let mut given: Vec<GenericArgument> =
            self.args.iter().take(params.len()).cloned().collect();
        if let Some(self_ty) = self_ty {
            params.push(GenericParam::Type(
                Ident::new(SELF_PARAM, Span::call_site()).into(),
            ));
            given.push(GenericArgument::Type(self_ty.clone()));
        }
        let generics = Generics {
            lt_token: Some(Default::default()),
            params,
            gt_token: Some(Default::default()),
            where_clause: None,
        };
        let mut leaker = Leaker::with_rule(|_: &Assumption| true);
        let (context, ()): (ContextId, ()) = leaker.enter_generics(&generics, |_| ());
        let projection = DigitRepeater::new(parse_quote!(crate::__repeater), 17).projection(0);
        leaker
            .into_referrer()
            .complete_args(context, &given, &projection)
    }
}

/// `param` without its attributes, bounds and default.
fn bare_param(param: &GenericParam) -> GenericParam {
    match param {
        GenericParam::Lifetime(param) => LifetimeParam::new(param.lifetime.clone()).into(),
        GenericParam::Type(param) => TypeParam::from(param.ident.clone()).into(),
        GenericParam::Const(param) => GenericParam::Const(ConstParam {
            attrs: Vec::new(),
            eq_token: None,
            default: None,
            ..param.clone()
        }),
    }
}

/// `ty` written at `site` (`Referrer::complete_args()` and the `Substitute`), with `Self` as
/// `self_ty` (`None`: `Self` stays). What is written is not written again.
pub fn substitute_type(
    ty: &Type,
    site: impl Borrow<Site>,
    self_ty: Option<&Type>,
) -> Result<Type, DigitProjectionError> {
    let mut substitute = site.borrow().substitute(self_ty)?;
    Ok(write_type(&mut substitute, ty, self_ty))
}

/// `arg` written at `site`, as [`substitute_type()`] writes a type.
pub fn substitute_arg(
    arg: &mut GenericArgument,
    site: impl Borrow<Site>,
) -> Result<(), DigitProjectionError> {
    site.borrow()
        .substitute(None)?
        .visit_generic_argument_mut(arg);
    Ok(())
}

/// `ty` written by `substitute`, which `Site::substitute(self_ty)` gave.
fn write_type(substitute: &mut Substitute, ty: &Type, self_ty: Option<&Type>) -> Type {
    let mut ty = ty.clone();
    if let Some(self_ty) = self_ty {
        SelfAsParam(self_ty).visit_type_mut(&mut ty);
    }
    substitute.visit_type_mut(&mut ty);
    ty
}

/// [`substitute_type()`] for one site and one `self_ty` that writes many types: the `Substitute`
/// is built at the first one.
pub struct SiteWriter {
    site: Site,
    self_ty: Option<Type>,
    substitute: Option<Substitute>,
}

impl SiteWriter {
    pub fn new(site: Site, self_ty: Option<&Type>) -> Self {
        SiteWriter {
            site,
            self_ty: self_ty.cloned(),
            substitute: None,
        }
    }

    /// `ty` written at the site, as `substitute_type(ty, site, self_ty)`.
    pub fn write_type(&mut self, ty: &Type) -> Result<Type, DigitProjectionError> {
        let self_ty = self.self_ty.as_ref();
        if self.substitute.is_none() {
            self.substitute = Some(self.site.substitute(self_ty)?);
        }
        let substitute = self.substitute.as_mut().expect("built");
        Ok(write_type(substitute, ty, self_ty))
    }
}

/// Names `Self` [`SELF_PARAM`] where the `Substitute` replaces a type (a type, the head of a path in
/// an expression), and writes the host in the tokens of a macro.
struct SelfAsParam<'a>(&'a Type);

impl SelfAsParam<'_> {
    /// `Self` that a `::` follows is `<host>`, unless the host is a path with no arguments.
    fn tokens(&self, tokens: TokenStream) -> TokenStream {
        let plain = matches!(self.0, Type::Path(TypePath { qself: None, path })
            if path.segments.iter().all(|seg| seg.arguments.is_none()));
        let tokens: Vec<TokenTree> = tokens.into_iter().collect();
        let mut written = TokenStream::new();
        for (at, tt) in tokens.iter().enumerate() {
            match tt {
                TokenTree::Ident(ident) if ident == "Self" => {
                    let path_follows = match (tokens.get(at + 1), tokens.get(at + 2)) {
                        (Some(TokenTree::Punct(a)), Some(TokenTree::Punct(b))) => {
                            a.as_char() == ':'
                                && a.spacing() == Spacing::Joint
                                && b.as_char() == ':'
                        }
                        _ => false,
                    };
                    let host = self.0;
                    written.extend(if path_follows && !plain {
                        quote!(<#host>)
                    } else {
                        host.to_token_stream()
                    });
                }
                TokenTree::Group(group) => {
                    let mut new =
                        proc_macro2::Group::new(group.delimiter(), self.tokens(group.stream()));
                    new.set_span(group.span());
                    written.extend(Some(TokenTree::Group(new)));
                }
                tt => written.extend(Some(tt.clone())),
            }
        }
        written
    }
}

/// Names `Self` at the head of `path` [`SELF_PARAM`].
fn self_as_param(path: &mut Path) {
    if let (None, Some(head)) = (path.leading_colon, path.segments.first_mut()) {
        if head.ident == "Self" && head.arguments.is_none() {
            head.ident = Ident::new(SELF_PARAM, head.ident.span());
        }
    }
}

impl VisitMut for SelfAsParam<'_> {
    fn visit_type_path_mut(&mut self, ty: &mut TypePath) {
        if ty.qself.is_none() {
            self_as_param(&mut ty.path);
        }
        syn::visit_mut::visit_type_path_mut(self, ty)
    }

    // `Self` alone in an expression is a value.
    fn visit_expr_path_mut(&mut self, expr: &mut ExprPath) {
        if expr.qself.is_none() && expr.path.segments.len() > 1 {
            self_as_param(&mut expr.path);
        }
        syn::visit_mut::visit_expr_path_mut(self, expr)
    }

    fn visit_macro_mut(&mut self, mac: &mut Macro) {
        mac.tokens = self.tokens(std::mem::take(&mut mac.tokens));
    }

    fn visit_type_mut(&mut self, ty: &mut Type) {
        match ty {
            Type::Verbatim(tokens) => *tokens = self.tokens(std::mem::take(tokens)),
            ty => syn::visit_mut::visit_type_mut(self, ty),
        }
    }
}

/// The path of an `Assumption::Resolves` without generic arguments, as the analysis asks about
/// one.
pub fn bare_path(assumption: &Assumption) -> Option<&Path> {
    match assumption {
        Assumption::Resolves(path) if path.segments.iter().all(|seg| seg.arguments.is_none()) => {
            Some(path)
        }
        _ => None,
    }
}

/// The rule that vouches for the paths that start with one of `prefixes`: an
/// `Assumption::Resolves` of a path without generic arguments, as the analysis asks about one
/// (`Assumption::starts_with()`).
pub fn starts_with_any(prefixes: Vec<Path>) -> impl Fn(&Assumption) -> bool + Clone {
    move |assumption: &Assumption| {
        bare_path(assumption).is_some()
            && prefixes.iter().any(|prefix| assumption.starts_with(prefix))
    }
}

/// The rule that vouches for exactly the assumptions of `errors`, and for nothing else, but for
/// those that `skip` names.
pub fn vouching_except(
    errors: &[ErrorItem],
    skip: impl Fn(&Assumption) -> bool,
) -> impl Fn(&Assumption) -> bool + Clone {
    let known: HashSet<Assumption> = (errors.iter())
        .flat_map(|error| error.assumptions.iter().cloned())
        .filter(|assumption| !skip(assumption))
        .collect();
    move |assumption: &Assumption| known.contains(assumption)
}

/// F128: the error of a `Self` whose host adds a lifetime to a signature whose output takes the one
/// that a path hides (syntax `Self`, no assumption but `NoLifetimes`, not `BoundCycle`). No rule
/// drops it if it has no assumption, and `finish()` reports it only where a visitor wrote a host
/// there and could not name the lifetime, or named it assuming a path in the output hides none.
pub fn written_by_host(error: &ErrorItem) -> bool {
    (error.assumptions.iter()).all(|assumption| matches!(assumption, Assumption::NoLifetimes(_)))
        && error.reason != Reason::BoundCycle
        && error.syntax.to_string() == "Self"
}

/// Panics if an error of `referrer` has no assumption but F128's ([`written_by_host()`]): no rule
/// drops it, and only a change of the item clears it. An item analyzed whole gives none (F127).
/// `tests/prop_cross_crate` reads the panic (`ERROR WITHOUT ASSUMPTIONS`).
#[track_caller]
pub fn assert_assumptions(referrer: &Referrer) {
    if let Some(error) = (referrer.errors().iter())
        .find(|error| error.assumptions.is_empty() && !written_by_host(error))
    {
        panic!(
            "ERROR WITHOUT ASSUMPTIONS: no rule drops `{}`: {}",
            error.syntax, error.message
        );
    }
}

/// `referrer.finished()`: the Referrer if no error remains, else the errors (`finish()`), as the
/// tests that read the Referrer after a check of its errors rely on.
pub trait Finished {
    fn finished(self) -> Result<Referrer, ReferrerError>;
}

impl Finished for Referrer {
    fn finished(self) -> Result<Referrer, ReferrerError> {
        self.clone().finish().map(|()| self)
    }
}

/// A Repeater impl that `Referrer::repeater_impls()` wrote, in parts, with its entry. `ToTokens`
/// writes the whole impl.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Impl {
    pub entry: EntryId,
    pub generics: Generics,
    pub self_ty: Type,
    /// The path of the trait without the `KEY`, its last argument.
    pub path: Path,
    /// The `Type` of the impl.
    pub ty: Type,
    /// The whole impl.
    pub item: ItemImpl,
}

/// The impls of `referrer.repeater_impls(projection)`, each with its entry: there is one for each
/// entry of `iter()`, in that order.
pub fn impls<P: Projection + ?Sized>(referrer: &Referrer, projection: &P) -> Vec<Impl> {
    let items = referrer.repeater_impls(projection);
    assert_eq!(
        items.len(),
        referrer.iter().count(),
        "one impl for each entry"
    );
    (referrer.iter().zip(items))
        .map(|((entry, _, _), item)| {
            let (_, mut path, _) = item.trait_.clone().expect("an impl of a trait");
            if let Some(PathArguments::AngleBracketed(args)) =
                path.segments.last_mut().map(|last| &mut last.arguments)
            {
                args.args.pop();
                // `<(T,), KEY>` without the `KEY` is `<(T,)>`, with no comma left.
                if let Some(pair) = args.args.pop() {
                    args.args.push(pair.into_value());
                }
            }
            let ty = match item.items.as_slice() {
                [ImplItem::Type(ty)] => ty.ty.clone(),
                items => panic!("not one `type Type`: {} items", items.len()),
            };
            Impl {
                entry,
                generics: item.generics.clone(),
                self_ty: (*item.self_ty).clone(),
                path,
                ty,
                item,
            }
        })
        .collect()
}

impl template_quote::ToTokens for Impl {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        self.item.to_tokens(tokens);
    }
}
