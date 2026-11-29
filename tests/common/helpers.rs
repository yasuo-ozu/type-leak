//! Helpers that the root tests (`tests/common/mod.rs`) and the test macro crate
//! (`tests/crates/macro/lib.rs`) both use: one file, which each mounts with `#[path]` and
//! re-exports. The rules that differ between them (`vouching`, `recovered`, `needs_self`) are in
//! each.
#![allow(dead_code)] // Each crate uses a part.

use std::collections::HashSet;
use std::result::Result;
use syn::punctuated::Punctuated;
use syn::*;
use type_leak::repeater::{DigitProjectionError, Projection};
use type_leak::{substitute_args, Assumption, EntryId, ErrorItem, Reason, Referrer, ReferrerError};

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

/// The name of a generic parameter, as `substitute_args()` asks for it.
pub fn param_ident(param: &GenericParam) -> &Ident {
    match param {
        GenericParam::Lifetime(param) => &param.lifetime.ident,
        GenericParam::Type(param) => &param.ident,
        GenericParam::Const(param) => &param.ident,
    }
}

/// What a site answers for a name: the argument at the position of the parameter of that name in
/// `params`, if `args` reach it. Pass it to `substitute_args()`.
pub fn answers<'a>(
    params: &'a Punctuated<GenericParam, Token![,]>,
    args: &'a [GenericArgument],
) -> impl Fn(&Ident) -> Option<GenericArgument> + 'a {
    move |name| {
        let at = params.iter().position(|param| param_ident(param) == name)?;
        args.get(at).cloned()
    }
}

/// `ty` written at a site that answers names with `f` and `Self` with `self_ty` (`None`: `Self`
/// stays): `substitute_args()` on `ty` as an argument.
pub fn substitute_type(
    ty: &Type,
    mut f: impl FnMut(&Ident) -> Option<GenericArgument>,
    self_ty: Option<&Type>,
) -> Result<Type, DigitProjectionError> {
    let mut arg = GenericArgument::Type(ty.clone());
    substitute_args(std::iter::once(&mut arg), |name: &Ident| {
        if name == "Self" {
            self_ty.map(|ty| GenericArgument::Type(ty.clone()))
        } else {
            f(name)
        }
    })?;
    match arg {
        GenericArgument::Type(ty) => Ok(ty),
        other => Err(DigitProjectionError::UnexpectedArgument(Box::new(other))),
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
