//! A proc macro which uses `type-leak` as a downstream crate would (in the style of
//! `newer-type`), to test it across crate boundaries.
//!
//! In the Leaker's crate:
//!
//! ```ignore
//! pub use type_leak_test_macro as __macro;
//! type_leak_test_macro::define_repeater!(pub crate::Repeater);
//!
//! pub mod m {
//!     pub struct MyType;
//!     #[type_leak_test_macro::leak(
//!         helper = crate::__macro, repeater = crate::Repeater, module = crate::m,
//!     )]
//!     pub trait MyTrait<const B: bool> { fn f(&self) -> MyType; }
//! }
//! ```
//!
//! The generics each leaked type uses (those of the trait and those of its methods, see
//! [`Context::generics`]) are encoded into the Repeater's trait arguments with
//! the Repeater's const slots, so the Repeater module (defined by [`repeater_definition()`], at the
//! root of the Leaker's crate: its 17 traits and the macro `Repeater_proj!`) is the only item shared
//! by the Leaker and the Referrer. The Referrer's copy writes each entry as a call of that macro.
//! The lifetime bounds in the generics (`T: 'a`) are encoded too (`&'a T`), so the Repeater's
//! implementations declare the generics without them ([`Referrer::repeater_impls()`]).
//!
//! In the Referrer's crate, `MyTrait!` implements `MyTrait` for a wrapper by forwarding each
//! method to the field `.0`, with the types in the signatures rewritten by the [`Referrer`]:
//!
//! ```ignore
//! pub struct Wrapper<const B: bool>(pub Inner);
//! leaker::m::MyTrait!(impl<const B: bool> MyTrait<B> for Wrapper<B> => 0);
//! ```

mod bare;
mod cut;
mod prop;
mod scope;
mod shared;

use proc_macro2::{Punct, Spacing, Span, TokenStream, TokenTree};
use std::collections::HashMap;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::*;

/// The errors as one `syn::Error`, one for each in order. Panics if there is none.
pub(crate) fn to_syn_error(items: &[ErrorItem]) -> Error {
    let mut errors = items.iter().cloned().map(Error::from);
    let mut combined = errors.next().expect("at least one error");
    for error in errors {
        combined.combine(error);
    }
    combined
}

/// Arguments of `#[leak(..)]`.
struct LeakArgs {
    helper: Path,
    repeater: Path,
    module: Path,
    /// An external crate which the Leaker allows (`allow = ::std`), whose types are no
    /// entries.
    allow: Option<Path>,
}

impl Parse for LeakArgs {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut map: HashMap<String, Path> = HashMap::new();
        for kv in Punctuated::<MetaNameValue, Token![,]>::parse_terminated(input)? {
            let key = kv
                .path
                .get_ident()
                .map(|i| i.to_string())
                .unwrap_or_default();
            let value = match kv.value {
                Expr::Path(ExprPath { path, .. }) => path,
                other => return Err(Error::new(other.span(), "expected a path")),
            };
            map.insert(key, value);
        }
        let mut take = |key: &str| {
            map.remove(key)
                .ok_or_else(|| Error::new(Span::call_site(), format!("missing `{}`", key)))
        };
        let allow = take("allow").ok();
        Ok(Self {
            helper: take("helper")?,
            repeater: take("repeater")?,
            module: take("module")?,
            allow,
        })
    }
}

/// Emits the Repeater module defined by [`repeater_definition()`] at a path:
/// `define_repeater!(pub crate::Repeater);`, or `define_repeater!(pub $crate::detail::__repeater);`
/// (a `macro_rules!` of the crate gives `$crate`). The module's name is the last name of the path.
/// The macro writes only the module: a path of more names goes inside `pub mod detail { .. }` that
/// the crate writes. The macro `Repeater_proj!` that it contains is at the root of the crate
/// whatever the path (`#[macro_export]`).
#[proc_macro]
pub fn define_repeater(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    struct Input(Visibility, Path);
    impl Parse for Input {
        fn parse(input: ParseStream) -> Result<Self> {
            let vis = input.parse()?;
            let path = input.parse()?;
            let _: Option<Token![;]> = input.parse()?;
            Ok(Self(vis, path))
        }
    }
    let Input(vis, path) = parse_macro_input!(input as Input);
    let mut def = repeater_definition(&path);
    def.vis = vis;
    // The tests name the module `Repeater`.
    def.attrs.push(parse_quote!(#[allow(non_snake_case)]));
    quote!(#def).into()
}

/// Returns a deterministic ID of the trait, used in the Repeater's `KEY` (`Projection::key()`).
fn trait_id(module: &Path, ident: &Ident) -> u64 {
    // FNV-1a
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in format!("{}::{}", quote!(#module), ident).bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Replaces the leading `crate` of `path` with `$crate`, so that it can be used in the exported
/// `macro_rules!`.
fn dollar_crate(path: &Path) -> TokenStream {
    let mut tokens = quote!(#path).into_iter().collect::<Vec<_>>();
    if matches!(tokens.first(), Some(TokenTree::Ident(i)) if i == "crate") {
        tokens.insert(0, TokenTree::Punct(Punct::new('$', Spacing::Alone)));
    }
    tokens.into_iter().collect()
}

fn param_as_arg(param: &GenericParam) -> TokenStream {
    match param {
        GenericParam::Lifetime(l) => {
            let l = &l.lifetime;
            quote!(#l)
        }
        GenericParam::Type(t) => {
            let i = &t.ident;
            quote!(#i)
        }
        GenericParam::Const(c) => {
            let i = &c.ident;
            quote!(#i)
        }
    }
}

/// Whether the entry `ix` needs `Self`: the call that `Projection::of()` writes for it has the
/// type it is given for `Self` as its host, where an entry that names no `Self` has `()`.
pub(crate) fn needs_self(referrer: &Referrer, id: u64, ix: EntryId) -> bool {
    let projection = Projection::new(parse_quote!(Repeater), id);
    let probe: Type = parse_quote!(__Probe);
    let call = projection
        .of(&probe, entry_context(referrer, ix), ix)
        .expect("an entry that can be written");
    written_call(&call).expect("a call").host == probe
}

/// A call of the projection macro that `Projection::of()` writes for an entry,
/// `CRATE::MODULE_proj!(D0 D1 D2 D3 HOST KEY (ARGS))`, in parts.
pub(crate) struct Written {
    /// The Leaker id, in the high half of the `KEY`.
    pub(crate) id: u64,
    /// The entry, in the low half of the `KEY`.
    pub(crate) entry: EntryId,
    /// The path of the Repeater module: the path of the macro without `_proj`.
    pub(crate) module: Path,
    /// What `Self` is for the entry, or `()`: the type of the token tree HOST, without the
    /// parentheses that make a longer type one tree.
    pub(crate) host: Type,
}

/// A call of the projection macro in parts that a visitor reaches (what the library's own visits
/// see through a call): the host and the arguments of an entry, the value of a const.
enum CallParts {
    /// `D0 D1 D2 D3 HOST KEY (ARGS)`; `host` is the type of the token tree HOST as it was read
    /// (a parenthesized type stays one)
    Entry {
        digits: TokenStream,
        host: Type,
        key: LitInt,
        args: Vec<Type>,
    },
    /// `@const PRIM VALUE`
    Const { prim: Ident, value: GenericArgument },
}

impl CallParts {
    /// The call that `ty` is: a macro whose last name ends in `_proj`, with the tokens of a call.
    fn of(ty: &Type) -> Option<Self> {
        let Type::Macro(TypeMacro { mac }) = ty else {
            return None;
        };
        if !mac
            .path
            .segments
            .last()?
            .ident
            .to_string()
            .ends_with("_proj")
        {
            return None;
        }
        mac.parse_body_with(|input: ParseStream| -> Result<CallParts> {
            if input.peek(Token![@]) {
                input.parse::<Token![@]>()?;
                input.parse::<Token![const]>()?;
                let prim: Ident = input.parse()?;
                let value: TokenTree = input.parse()?;
                if !input.is_empty() {
                    return Err(input.error("the end of the call"));
                }
                return Ok(CallParts::Const {
                    prim,
                    value: parse2(value.into())?,
                });
            }
            let digits: TokenStream = (0..4)
                .map(|_| input.parse::<LitInt>())
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .map(|digit| quote!(#digit))
                .collect();
            let host: TokenTree = input.parse()?;
            let host: Type = parse2(host.into())?;
            let key: LitInt = input.parse()?;
            let args;
            parenthesized!(args in input);
            let args = Punctuated::<Type, Token![,]>::parse_terminated(&args)?;
            if !input.is_empty() {
                return Err(input.error("the end of the call"));
            }
            Ok(CallParts::Entry {
                digits,
                host,
                key,
                args: args.into_iter().collect(),
            })
        })
        .ok()
    }

    /// The tokens of the call: the host as one token tree (a type that is none gets parentheses),
    /// each argument with a comma after it in one tuple.
    fn tokens(&self) -> TokenStream {
        match self {
            CallParts::Entry {
                digits,
                host,
                key,
                args,
            } => {
                let one_tree = match host {
                    Type::Paren(_) | Type::Tuple(_) => true,
                    Type::Path(TypePath { qself: None, path }) => {
                        path.leading_colon.is_none()
                            && path.segments.len() == 1
                            && path.segments[0].arguments.is_none()
                    }
                    _ => false,
                };
                let host = if one_tree {
                    quote!(#host)
                } else {
                    quote!((#host))
                };
                quote!(#digits #host #key (#(#args,)*))
            }
            CallParts::Const { prim, value } => quote!(@const #prim #value),
        }
    }
}

/// The types in the call of the projection macro that `ty` is: the host and the arguments of an
/// entry, the value of a const if it is a type (a name). `None` if `ty` is no call.
pub(crate) fn call_types(ty: &Type) -> Option<Vec<Type>> {
    Some(match CallParts::of(ty)? {
        CallParts::Entry { host, args, .. } => std::iter::once(host).chain(args).collect(),
        CallParts::Const {
            value: GenericArgument::Type(value),
            ..
        } => vec![value],
        CallParts::Const { .. } => Vec::new(),
    })
}

/// Visits the types in the call that `ty` is with `visitor`, as it would visit the type that the
/// call stands for (syn does not read the tokens of a macro), and writes the call back. Returns
/// `false`, and does nothing, if `ty` is no call.
pub(crate) fn visit_call_mut(visitor: &mut impl VisitMut, ty: &mut Type) -> bool {
    let Some(mut call) = CallParts::of(ty) else {
        return false;
    };
    match &mut call {
        CallParts::Entry { host, args, .. } => {
            visitor.visit_type_mut(host);
            for arg in args {
                visitor.visit_type_mut(arg);
            }
        }
        CallParts::Const { value, .. } => visitor.visit_generic_argument_mut(value),
    }
    if let Type::Macro(TypeMacro { mac }) = ty {
        mac.tokens = call.tokens();
    }
    true
}

/// The call that `ty` is, if it is a call of a projection macro for an entry (`@const` calls are
/// no entry). `None` for another type.
pub(crate) fn written_call(ty: &Type) -> Option<Written> {
    let Type::Macro(TypeMacro { mac }) = ty else {
        return None;
    };
    let CallParts::Entry { host, key, .. } = CallParts::of(ty)? else {
        return None;
    };
    let host = match host {
        Type::Paren(paren) => *paren.elem,
        host => host,
    };
    let key: u128 = key.base10_parse().ok()?;
    let mut module = mac.path.clone();
    let last = module.segments.last_mut()?;
    let name = last.ident.to_string().strip_suffix("_proj")?.to_string();
    last.ident = Ident::new(&name, last.ident.span());
    let low = (key as u64) as usize;
    let entry: EntryId = parse_quote!(#low);
    Some(Written {
        id: (key >> 64) as u64,
        entry,
        module,
        host,
    })
}

/// The Leaker id and the entry (`Projection::key()`) of a call of the projection macro,
/// with the path of the Repeater module. `None` for another type.
pub(crate) fn projected_entry(ty: &Type) -> Option<(u64, EntryId, Path)> {
    written_call(ty).map(|call| (call.id, call.entry, call.module))
}

/// The calls of the projection macro in `ty` (`projected_entry()`), outermost first.
pub(crate) fn entries_in(ty: &Type) -> Vec<(u64, EntryId, Path)> {
    struct Find(Vec<(u64, EntryId, Path)>);
    impl<'ast> syn::visit::Visit<'ast> for Find {
        fn visit_type(&mut self, ty: &'ast Type) {
            self.0.extend(projected_entry(ty));
            syn::visit::visit_type(self, ty);
        }
    }
    let mut find = Find(Vec::new());
    syn::visit::Visit::visit_type(&mut find, ty);
    find.0
}

/// The rule that allows the paths that start with one of `prefixes` (`Assumption::starts_with()`):
/// an `Assumption::Resolves` of a path without generic arguments, as the analysis asks about one.
pub(crate) fn starts_with(prefixes: Vec<Path>) -> impl Fn(&Assumption) -> bool {
    move |assumption: &Assumption| {
        matches!(assumption, Assumption::Resolves(path)
            if path.segments.iter().all(|seg| seg.arguments.is_none()))
            && prefixes.iter().any(|prefix| assumption.starts_with(prefix))
    }
}

/// Whether `path` is one of the std types that the generator writes in an output and that hide a
/// lifetime, which the Leaker does not know (`::core::str::Split<char>`, `Lines`).
fn hides_a_lifetime(path: &Path) -> bool {
    path.segments
        .last()
        .is_some_and(|seg| seg.ident == "Split" || seg.ident == "Lines")
}

/// The rule that vouches for exactly the assumptions of `errors`, and for nothing else, but for
/// `Assumption::NoLifetimes` of a path that hides a lifetime: that promise is false, and a copy
/// that relies on it does not compile.
pub(crate) fn vouching(errors: &[ErrorItem]) -> impl Fn(&Assumption) -> bool + Clone {
    let known: Vec<Assumption> = (errors.iter())
        .flat_map(|error| error.assumptions.iter().cloned())
        .filter(|assumption| {
            !matches!(assumption, Assumption::NoLifetimes(path) if hides_a_lifetime(path))
        })
        .collect();
    move |assumption: &Assumption| known.contains(assumption)
}

/// An entry that `after`, which is `before` after `assume()` of `rule`, lacks and that has a path
/// that `rule` does not vouch for, as text: a path that starts with `Self`, a generic of its
/// context or `::core` needs no promise.
pub(crate) fn removed_unvouched(
    before: &Referrer,
    after: &Referrer,
    rule: &impl Fn(&Assumption) -> bool,
) -> Option<String> {
    struct Paths(Vec<Path>);
    impl<'ast> syn::visit::Visit<'ast> for Paths {
        fn visit_path(&mut self, path: &'ast Path) {
            self.0.push(path.clone());
            syn::visit::visit_path(self, path);
        }
    }
    let left: Vec<EntryId> = after.iter().map(|(id, _, _)| id).collect();
    for (id, ty, context) in before.iter().filter(|(id, _, _)| !left.contains(id)) {
        let generics: Vec<String> = (context.generics.params.iter())
            .filter_map(|param| match param {
                GenericParam::Type(param) => Some(param.ident.to_string()),
                GenericParam::Const(param) => Some(param.ident.to_string()),
                GenericParam::Lifetime(_) => None,
            })
            .collect();
        let mut paths = Paths(Vec::new());
        syn::visit::Visit::visit_type(&mut paths, ty);
        for mut path in paths.0 {
            let head = path.segments[0].ident.to_string();
            let free = match path.leading_colon {
                Some(_) => head == "core",
                None => head == "Self" || generics.contains(&head),
            };
            path.segments
                .iter_mut()
                .for_each(|seg| seg.arguments = PathArguments::None);
            if !free && !rule(&Assumption::Resolves(path.clone())) {
                return Some(format!(
                    "the entry {} `{}`, whose path `{}` the rule does not vouch for",
                    id,
                    ty.to_token_stream(),
                    path.to_token_stream()
                ));
            }
        }
    }
    None
}

/// F128: the error of a `Self` whose host adds a lifetime to a signature whose output takes the one
/// that a path hides (syntax `Self`, no assumption but `NoLifetimes`, not `BoundCycle`). No rule
/// drops it if it has no assumption, and `finish()` reports it only where the visitor wrote a host
/// there and could not name the lifetime, or named it assuming a path in the output hides none.
pub(crate) fn written_by_host(error: &ErrorItem) -> bool {
    (error.assumptions.iter()).all(|assumption| matches!(assumption, Assumption::NoLifetimes(_)))
        && error.reason != Reason::BoundCycle
        && error.syntax.to_string() == "Self"
}

/// Assumes the assumptions of every error that remains, and nothing else ([`vouching()`]). The
/// errors are a flat list, so none is left but F128's ([`written_by_host()`]). Another error
/// without an assumption, which no rule drops, is a panic (`ERROR WITHOUT ASSUMPTIONS`, which
/// `tests/prop_cross_crate` reads).
pub(crate) fn allow_every_cause(referrer: Referrer) -> Referrer {
    if let Some(error) = referrer
        .errors()
        .iter()
        .find(|error| error.assumptions.is_empty() && !written_by_host(error))
    {
        panic!(
            "ERROR WITHOUT ASSUMPTIONS: no rule drops `{}`: {}",
            error.syntax, error.message
        );
    }
    let rule = vouching(referrer.errors());
    let after = referrer.clone().assume(rule.clone());
    if let Some(entry) = removed_unvouched(&referrer, &after, &rule) {
        panic!("ENTRY REMOVED: assume() removed {}", entry);
    }
    after
}

/// `referrer` after [`allow_every_cause()`]: the parts that conflict are copied as written, and the
/// entries whose paths are all vouched go. The errors are a flat list, so none is left but F128's;
/// if one is, the macro panics (`ALLOW LEFT ERRORS`, which `tests/prop_cross_crate` reads).
pub(crate) fn recovered(referrer: Referrer) -> Referrer {
    let referrer = allow_every_cause(referrer);
    if !referrer.errors().iter().all(written_by_host) {
        panic!(
            "ALLOW LEFT ERRORS: allow() of the assumptions of every error left {}: {}",
            referrer.errors().len(),
            messages(referrer.errors()).replace('\n', " ; ")
        );
    }
    referrer
}

/// `referrer.finished()`: the Referrer if no error remains, else the errors (`finish()`).
pub(crate) trait Finished {
    fn finished(self) -> std::result::Result<Referrer, ReferrerError>;
}

impl Finished for Referrer {
    fn finished(self) -> std::result::Result<Referrer, ReferrerError> {
        self.clone().finish().map(|()| self)
    }
}

/// The errors of the Leaker, reported with `ErrorItem::emit()` (a `Diagnostic` on nightly), one by
/// one.
pub(crate) fn report(errors: &[ErrorItem]) -> TokenStream {
    errors.iter().map(ErrorItem::emit).collect()
}

/// The messages of the errors of the Leaker, one per line.
pub(crate) fn messages(errors: &[ErrorItem]) -> String {
    let messages: Vec<&str> = errors.iter().map(|item| item.message.as_str()).collect();
    messages.join("\n")
}

/// Analyzes a trait without allowing any relative path, reporting the errors with
/// `ErrorItem::emit()` (for tests/diagnostic.rs).
#[proc_macro_attribute]
pub fn leak_strict(
    _attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    let item_trait = parse_macro_input!(item as ItemTrait);
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item_trait);
    match leaker.into_referrer().finished() {
        Ok(_) => quote!(#item_trait).into(),
        Err(e) => report(&e).into(),
    }
}

/// Analyzes a trait without allowing any relative path, builds the `to_compile_error()` of every
/// error twice and drops them, and gives the trait back: nothing is reported, whatever the
/// toolchain (for tests/diagnostic.rs).
#[proc_macro_attribute]
pub fn leak_discard(
    _attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    let item_trait = parse_macro_input!(item as ItemTrait);
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item_trait);
    match leaker.into_referrer().finished() {
        Ok(_) => panic!("the trait has errors"),
        Err(errors) => {
            for error in &errors {
                drop((error.to_compile_error(), error.to_compile_error()));
            }
        }
    }
    quote!(#item_trait).into()
}

/// Like `leak_strict`, but enters only the generics of the trait (`Leaker::enter_generics()`), where
/// `Self` has no meaning, and visits the types of its methods: a type with a relative path that
/// names `Self` is no error (rustc reports a `Self` without meaning), and another error is reported
/// with `ErrorItem::emit()` (for tests/diagnostic.rs).
#[proc_macro_attribute]
pub fn leak_generics(
    _attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    let item_trait = parse_macro_input!(item as ItemTrait);
    let mut leaker = Leaker::new();
    leaker.enter_generics(&item_trait.generics, |view| {
        for trait_item in &item_trait.items {
            if let TraitItem::Fn(method) = trait_item {
                for input in &method.sig.inputs {
                    if let FnArg::Typed(arg) = input {
                        view.visit_type(&arg.ty);
                    }
                }
                if let ReturnType::Type(_, ty) = &method.sig.output {
                    view.visit_type(ty);
                }
            }
        }
    });
    match leaker.into_referrer().finished() {
        Ok(_) => quote!(#item_trait).into(),
        Err(e) => report(&e).into(),
    }
}

/// Enters only the generics of a free function (`Leaker::enter_generics()`), where `Self` has no
/// meaning, and visits its signature, then passes the function on. A `Self` with no relative path
/// around it is no error of the Leaker's: rustc reports it in the function (for tests/diagnostic.rs,
/// `located`).
#[proc_macro_attribute]
pub fn leak_fn_generics(
    _attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    use syn::visit::Visit;
    let item_fn = parse_macro_input!(item as ItemFn);
    let mut leaker = Leaker::new();
    leaker.enter_generics(&item_fn.sig.generics, |view| {
        view.visit_signature(&item_fn.sig)
    });
    match leaker.into_referrer().finished() {
        Ok(_) => quote!(#item_fn).into(),
        Err(e) => report(&e).into(),
    }
}

/// `#[leak_tagged(tag = "current")]` on a trait analyzes it and exports `macro_rules!
/// __tagged_<Trait>` which hands the serialized Referrer to `__read_referrer!`, as the macro of a
/// Referrer's crate does with the one it gets from the Leaker's crate. The tag of the format
/// (`Referrer::FORMAT_VERSION`) it carries is `"current"` (the right one), `"stale"` (the previous
/// version), `"future"` (the next one), `"none"` (missing) or `"garbled"` (not a tag at all), so
/// that the error of a Referrer serialized by another version of `type-leak` can be tested through
/// a macro (tests/diagnostic.rs).
#[proc_macro_attribute]
pub fn leak_tagged(
    attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    let tag = match &parse_macro_input!(attr as MetaNameValue).value {
        Expr::Lit(ExprLit {
            lit: Lit::Str(tag), ..
        }) => tag.value(),
        other => {
            return Error::new(other.span(), "expected a string")
                .to_compile_error()
                .into()
        }
    };
    let item_trait = parse_macro_input!(item as ItemTrait);
    let mut leaker = Leaker::new();
    let context = leaker.intern_trait(&item_trait);
    let referrer = match leaker.into_referrer().finished() {
        Ok(referrer) => referrer,
        Err(e) => return report(&e).into(),
    };
    let mut tokens: Vec<TokenTree> = quote!(#referrer).into_iter().collect();
    // The first token of a Referrer is its tag, `"type-leak:<version>"` or the like.
    let current: LitStr = match parse2(tokens[0].clone().into()) {
        Ok(current) => current,
        Err(e) => return e.to_compile_error().into(),
    };
    let prefix = current.value();
    let prefix = prefix.trim_end_matches(|c: char| c.is_ascii_digit());
    let version = Referrer::FORMAT_VERSION;
    match tag.as_str() {
        "current" => (),
        "stale" => {
            tokens[0] = proc_macro2::Literal::string(&format!("{}{}", prefix, version - 1)).into()
        }
        "future" => {
            tokens[0] = proc_macro2::Literal::string(&format!("{}{}", prefix, version + 1)).into()
        }
        "garbled" => tokens[0] = proc_macro2::Literal::string("not-a-tag").into(),
        "none" => {
            tokens.remove(0);
        }
        _ => {
            return Error::new(Span::call_site(), "unknown tag")
                .to_compile_error()
                .into()
        }
    }
    let mac_name = Ident::new(&format!("__tagged_{}", item_trait.ident), Span::call_site());
    let tokens: TokenStream = tokens.into_iter().collect();
    quote! {
        #item_trait
        macro_rules! #mac_name {
            () => {
                ::type_leak_test_macro::__read_referrer! { { #tokens , #context } }
            };
        }
    }
    .into()
}

/// The Referrer's side of `leak_tagged`: parses `{ referrer , context }`, which fails if the
/// format tag of the Referrer is not the one of this `type-leak`.
#[doc(hidden)]
#[proc_macro]
pub fn __read_referrer(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    struct Input;
    impl Parse for Input {
        fn parse(input: ParseStream) -> Result<Self> {
            let content;
            braced!(content in input);
            let _: Referrer = content.parse()?;
            content.parse::<Token![,]>()?;
            let _: ContextId = content.parse()?;
            Ok(Input)
        }
    }
    match syn::parse::<Input>(input) {
        Ok(Input) => quote!(
            const _: () = ();
        )
        .into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Input of `check_leak!`: `{ expected } { config } item`.
struct CheckLeakInput {
    /// The leaked types, or the message of the error.
    expected: std::result::Result<Vec<String>, String>,
    /// The paths allowed by the config (`allow = ::foo`).
    allowed: Vec<Path>,
    item: Item,
}

/// Prints a type as `to_string()` does, after parsing, so that the spacing is normalized.
fn type_string(ty: &Type) -> String {
    quote!(#ty).to_string()
}

/// The name of a generic parameter, as `substitute_args()` asks for it.
pub(crate) fn param_ident(param: &GenericParam) -> &Ident {
    match param {
        GenericParam::Lifetime(param) => &param.lifetime.ident,
        GenericParam::Type(param) => &param.ident,
        GenericParam::Const(param) => &param.ident,
    }
}

/// What a use site answers for a name: the argument at the position of the parameter of that name
/// in `params`, if `args` reach it.
pub(crate) fn answers<'a>(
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
pub(crate) fn substitute_type(
    ty: &Type,
    mut f: impl FnMut(&Ident) -> Option<GenericArgument>,
    self_ty: Option<&Type>,
) -> std::result::Result<Type, EncodeError> {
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
        other => Err(EncodeError::UnexpectedArgument(Box::new(other))),
    }
}

/// The context of the entry `ix`.
pub(crate) fn entry_context(referrer: &Referrer, ix: EntryId) -> &Context {
    referrer.iter().find(|(id, _, _)| *id == ix).unwrap().2
}

/// The type of the entry `ix`.
pub(crate) fn entry_type(referrer: &Referrer, ix: EntryId) -> &Type {
    referrer.iter().find(|(id, _, _)| *id == ix).unwrap().1
}

impl Parse for CheckLeakInput {
    fn parse(input: ParseStream) -> Result<Self> {
        let expected_tokens: TokenStream = braced_parse(input)?;
        let expected = syn::parse::Parser::parse2(
            |input: ParseStream| -> Result<std::result::Result<Vec<String>, String>> {
                if input.peek(Ident) && input.peek2(Token![:]) && !input.peek2(Token![::]) {
                    let key: Ident = input.parse()?;
                    if key != "error" {
                        return Err(Error::new(key.span(), "expected `error`"));
                    }
                    input.parse::<Token![:]>()?;
                    let lit: LitStr = input.parse()?;
                    return Ok(Err(lit.value()));
                }
                let mut types = Vec::new();
                while !input.is_empty() {
                    let ty: Type = input.parse()?;
                    types.push(type_string(&ty));
                    let _: Option<Token![,]> = input.parse()?;
                }
                Ok(Ok(types))
            },
            expected_tokens,
        )?;
        let config_tokens: TokenStream = braced_parse(input)?;
        let mut allowed = Vec::new();
        syn::parse::Parser::parse2(
            |input: ParseStream| -> Result<()> {
                while !input.is_empty() {
                    let key: Ident = input.parse()?;
                    input.parse::<Token![=]>()?;
                    match key.to_string().as_str() {
                        "allow" => allowed.push(input.parse()?),
                        _ => return Err(Error::new(key.span(), "unknown flag")),
                    }
                    let _: Option<Token![,]> = input.parse()?;
                }
                Ok(())
            },
            config_tokens,
        )?;
        Ok(Self {
            expected,
            allowed,
            item: input.parse()?,
        })
    }
}

/// Checks the leaked types (or the error) of the Leaker for an item, which may contain real
/// `$crate` tokens when invoked from a `macro_rules!`:
///
/// ```ignore
/// check_leak! {
///     { Rel, ::foo::X, Other<u8> }           // the leaked types, sorted, or `error: "message"`
///     { allow = ::bar }                      // the config (`Rules::primitive` is always set)
///     trait Tr { fn f(&self) -> $crate::m::Wrap<Rel>; } // a trait or a struct
/// }
/// ```
///
/// It expands to nothing if the result is as expected, and to a `compile_error!` otherwise.
#[proc_macro]
pub fn check_leak(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let CheckLeakInput {
        expected,
        allowed,
        item,
    } = parse_macro_input!(input as CheckLeakInput);
    let mut leaker = Leaker::with_rule(Rules::new().primitive().or_if(starts_with(allowed)));
    match &item {
        Item::Trait(item) => leaker.intern_trait(item),
        Item::Struct(item) => leaker.intern_struct(item),
        _ => return quote!(compile_error!("unsupported item");).into(),
    };
    let got: std::result::Result<Vec<String>, String> = match leaker.into_referrer().finished() {
        Ok(referrer) => {
            let mut types: Vec<String> =
                referrer.iter().map(|(_, ty, _)| type_string(ty)).collect();
            types.sort();
            Ok(types)
        }
        Err(e) => Err(messages(&e)),
    };
    let expected = match expected {
        Ok(mut types) => {
            types.sort();
            Ok(types)
        }
        Err(e) => Err(e),
    };
    if got == expected {
        return proc_macro::TokenStream::new();
    }
    let message = format!("expected {:?}, got {:?}", expected, got);
    quote!(compile_error!(#message);).into()
}

/// The Leaker side: `#[leak(..)]` on a trait.
#[proc_macro_attribute]
pub fn leak(
    attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    let args = parse_macro_input!(attr as LeakArgs);
    let item_trait = parse_macro_input!(item as ItemTrait);
    match leak_impl(args, item_trait) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn leak_impl(args: LeakArgs, item_trait: ItemTrait) -> Result<TokenStream> {
    let mut leaker = Leaker::with_rule(
        Rules::new()
            .primitive()
            .prelude()
            .bare_types()
            .or_if(starts_with(args.allow.clone().into_iter().collect())),
    );
    let context = leaker.intern_trait(&item_trait);
    leaker.reduce_roots();
    let result = leaker.into_referrer();
    // Compile-time checks of the Leaker's assumptions (e.g. that `u8` is not shadowed).
    let assertions = result.assertions();
    let referrer = result.clone().finished().map_err(syn::Error::from)?;

    let LeakArgs {
        helper,
        repeater,
        module,
        ..
    } = &args;
    let id = trait_id(module, &item_trait.ident);
    let trait_ident = &item_trait.ident;
    let vis = &item_trait.vis;

    // The Repeater's implementation of each entry declares exactly the generics the type uses, and
    // encodes them. If the type mentions `Self`, it is implemented for the implementor of the
    // trait (bounded by the trait with its parameters) or for the type `Self` is, and any other is
    // for `()`: that is what `Referrer::repeater_impls()` describes, with the consts
    // encoded by the slots.
    let mut repeater_impls = TokenStream::new();
    let projection = Projection::new(repeater.clone(), id);
    let impls = result.repeater_impls(&projection);
    for r in impls {
        repeater_impls.extend(r.to_token_stream());
    }

    let mac_name = Ident::new(
        &format!("__type_leak_test_{}_{}", trait_ident, id),
        Span::call_site(),
    );
    let dollar = Punct::new('$', Spacing::Alone);
    let helper = dollar_crate(helper);
    let repeater = dollar_crate(repeater);
    let module = dollar_crate(module);
    Ok(quote! {
        #item_trait
        #assertions
        #repeater_impls
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #mac_name {
            (#dollar(#dollar t:tt)*) => {
                #helper::__implement! {
                    { #item_trait }
                    // The scope of the copy goes with the Referrer, as an integer.
                    { #referrer , #context }
                    { #id }
                    { #repeater }
                    { #module }
                    #dollar(#dollar t)*
                }
            };
        }
        #[doc(hidden)]
        #vis use #mac_name as #trait_ident;
    })
}

/// Input of `__implement!`: the data passed by the exported `macro_rules!`, followed by
/// `impl<generics> Trait<args> for SelfTy => field`, or by `copy [SelfTy] { items }`.
enum Input {
    Implement(ImplementInput),
    Copy(CopyInput),
}

/// The data passed by the exported `macro_rules!`.
struct Header {
    item_trait: ItemTrait,
    referrer: Referrer,
    /// The top-level context of the trait: the scope of the copies.
    context: ContextId,
    /// The Repeater, as the crate of the copy names it.
    projection: Projection,
    module: Path,
}

/// `copy [SelfTy] { items }`: the items written with the types of the Leaker (even a free function
/// or a struct, which have no `Self`: it is `SelfTy`, if given) are copied with the leaked types
/// rewritten.
///
/// `show NAME [SelfTy] { items }` does not emit the copies, but `pub const NAME: &str`, which holds
/// their tokens, so that a test can tell what a Referrer wrote.
struct CopyInput {
    header: Header,
    /// The name of the const of `show`.
    show: Option<Ident>,
    self_ty: Option<Type>,
    items: Vec<Item>,
}

struct ImplementInput {
    item_trait: ItemTrait,
    referrer: Referrer,
    context: ContextId,
    projection: Projection,
    module: Path,
    generics: Generics,
    trait_args: AngleBracketedGenericArguments,
    self_ty: Type,
    field: Member,
    /// Items of the implementation given verbatim: the associated types and consts of the trait,
    /// and the methods which are not forwarded.
    extra: Vec<ImplItem>,
}

fn braced_parse<T: Parse>(input: ParseStream) -> Result<T> {
    let content;
    braced!(content in input);
    content.parse()
}

impl Parse for Input {
    fn parse(input: ParseStream) -> Result<Self> {
        let item_trait = braced_parse(input)?;
        let (result, context): (Referrer, ContextId) = {
            let content;
            braced!(content in input);
            let result = content.parse()?;
            content.parse::<Token![,]>()?;
            (result, content.parse()?)
        };
        let id = braced_parse::<LitInt>(input)?.base10_parse()?;
        let repeater = braced_parse::<Path>(input)?;
        let module = braced_parse::<Path>(input)?;
        let referrer = result.finished().map_err(syn::Error::from)?;
        let header = Header {
            item_trait,
            referrer,
            context,
            projection: Projection::new(repeater, id),
            module,
        };
        if input.peek(Ident) && !input.peek(Token![impl]) {
            let keyword: Ident = input.parse()?;
            if keyword != "copy" && keyword != "show" {
                return Err(Error::new(
                    keyword.span(),
                    "expected `impl`, `copy` or `show`",
                ));
            }
            let show = if keyword == "show" {
                Some(input.parse::<Ident>()?)
            } else {
                None
            };
            let content;
            bracketed!(content in input);
            let self_ty = if content.is_empty() {
                None
            } else {
                Some(content.parse()?)
            };
            let content;
            braced!(content in input);
            let mut items = Vec::new();
            while !content.is_empty() {
                items.push(content.parse()?);
            }
            return Ok(Input::Copy(CopyInput {
                header,
                show,
                self_ty,
                items,
            }));
        }
        let Header {
            item_trait,
            referrer,
            context,
            projection,
            module,
        } = header;
        input.parse::<Token![impl]>()?;
        let mut generics: Generics = input.parse()?;
        let trait_ident: Ident = input.parse()?;
        if trait_ident != item_trait.ident {
            return Err(Error::new(
                trait_ident.span(),
                format!("expected `{}`", item_trait.ident),
            ));
        }
        // `<..>` is optional for traits without generic parameters (then it is `<>`).
        let trait_args = if input.peek(Token![<]) {
            input.parse()?
        } else {
            AngleBracketedGenericArguments {
                colon2_token: None,
                lt_token: Default::default(),
                args: Punctuated::new(),
                gt_token: Default::default(),
            }
        };
        input.parse::<Token![for]>()?;
        let self_ty = input.parse()?;
        generics.where_clause = input.parse()?;
        input.parse::<Token![=>]>()?;
        let field = input.parse()?;
        let mut extra = Vec::new();
        if input.peek(token::Brace) {
            let content;
            braced!(content in input);
            while !content.is_empty() {
                extra.push(content.parse()?);
            }
        }
        Ok(Input::Implement(ImplementInput {
            item_trait,
            referrer,
            context,
            projection,
            module,
            generics,
            trait_args,
            self_ty,
            field,
            extra,
        }))
    }
}

/// Forwards the receiver of a method to the field `field`.
fn forward_receiver(receiver: &Receiver, field: &Member) -> Result<TokenStream> {
    let is_self = |ty: &Type| matches!(ty, Type::Path(TypePath { qself: None, path }) if path.is_ident("Self"));
    let ty = receiver.ty.as_ref();
    Ok(match ty {
        // `self`, `mut self`, `&self`, `&mut self` (also with a lifetime)
        _ if receiver.colon_token.is_none() => match &receiver.reference {
            Some(_) if receiver.mutability.is_some() => quote!(&mut self.#field),
            Some(_) => quote!(&self.#field),
            None => quote!(self.#field),
        },
        // `self: Self`, `self: &Self`, `self: &mut Self`
        _ if is_self(ty) => quote!(self.#field),
        Type::Reference(TypeReference {
            mutability, elem, ..
        }) if is_self(elem) => match mutability {
            Some(_) => quote!(&mut self.#field),
            None => quote!(&self.#field),
        },
        // `self: Box<Self>`
        Type::Path(TypePath { qself: None, path })
            if path.segments.last().is_some_and(|seg| {
                seg.ident == "Box"
                    && matches!(&seg.arguments, PathArguments::AngleBracketed(args)
                        if args.args.len() == 1
                            && matches!(&args.args[0], GenericArgument::Type(t) if is_self(t)))
            }) =>
        {
            quote!(::std::boxed::Box::new((*self).#field))
        }
        _ => {
            return Err(Error::new(
                ty.span(),
                "this receiver type is not supported by this test macro",
            ))
        }
    })
}

/// The Referrer side, invoked through the `macro_rules!` exported by `#[leak(..)]`.
#[doc(hidden)]
#[proc_macro]
pub fn __implement(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let result = match parse_macro_input!(input as Input) {
        Input::Implement(input) => implement_impl(input),
        Input::Copy(input) => copy_impl(input),
    };
    match result {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Copies the items of `copy [SelfTy] { items }` with the leaked types rewritten, as the Referrer
/// does the signatures of the trait: `<SelfTy as Repeater<..>>::Type` (`Self` if there is no
/// `SelfTy`) in place of the leaked types, where `Self` of the leaked types is `SelfTy`. The
/// generic parameters of the trait are in scope in the items with the same names (e.g. the
/// `'a` of an `impl<'a> Trait<'a> for Wrapper`).
fn copy_impl(input: CopyInput) -> Result<TokenStream> {
    let CopyInput {
        header:
            Header {
                item_trait,
                referrer,
                context,
                projection,
                ..
            },
        show,
        self_ty,
        items,
    } = input;
    let params = &item_trait.generics.params;
    let mut copies = TokenStream::new();
    for mut item in items {
        // `Self` is what the context says: the implementor of the trait. The generics of the trait
        // are passed by their own names.
        let mut visitor = referrer.visitor(context, &projection);
        if let Some(self_ty) = &self_ty {
            visitor = visitor.with_self(self_ty.clone())?;
        }
        // An impl of the trait declares its parameters again (`impl<'a> Trait<'a> for ..`), with
        // the bounds it needs there, which are not those of the trait: they are the trait's.
        if matches!(item, Item::Impl(_)) && !params.is_empty() {
            visitor = visitor.with_outer_generics();
        }
        visitor.visit_item_mut(&mut item);
        drop(visitor);
        copies.extend(quote!(#item));
    }
    match show {
        Some(name) => {
            let text = copies.to_string();
            Ok(quote!(pub const #name: &str = #text;))
        }
        None => Ok(copies),
    }
}

fn implement_impl(input: ImplementInput) -> Result<TokenStream> {
    let ImplementInput {
        item_trait,
        referrer,
        context,
        projection,
        module,
        generics,
        trait_args,
        self_ty,
        field,
        extra,
    } = input;
    let trait_ident = &item_trait.ident;

    // 1. Write the entries of the trait with their own generics, the methods and the defaults of
    // the parameters. `Self` is the implementor.
    let mut visited = item_trait.clone();
    referrer
        .visitor(context, &projection)
        .visit_item_trait_mut(&mut visited);
    // 2. Complete the arguments (an omitted argument takes its default, with the entries of the
    // default written through the Repeater) and write them into each signature. `T::A` for a
    // `T` given a type that is not a type parameter is written through the bound of `T` (F90).
    let mut substitute = referrer
        .complete_args(context, &trait_args.args, &projection)
        .map_err(Error::from)?;

    let mut methods = TokenStream::new();
    for trait_item in &visited.items {
        let trait_fn = match trait_item {
            TraitItem::Fn(trait_fn) => trait_fn,
            // Given verbatim in `extra`.
            TraitItem::Type(_) | TraitItem::Const(_) => continue,
            _ => {
                return Err(Error::new(
                    trait_item.span(),
                    "only methods, types and consts are supported by this test macro",
                ))
            }
        };
        // A method given verbatim is not forwarded.
        if extra
            .iter()
            .any(|item| matches!(item, ImplItem::Fn(f) if f.sig.ident == trait_fn.sig.ident))
        {
            continue;
        }
        // 3. Write the arguments of the impl into the signature, in one pass: the generics of the
        // trait are replaced, also in the paths through the Repeater.
        let mut sig = trait_fn.sig.clone();
        substitute.visit_signature_mut(&mut sig);

        // Forward to the field: `Trait::<args>::method::<generics>(&self.field, args..)`.
        let receiver = match sig.receiver() {
            Some(receiver) => forward_receiver(receiver, &field)?,
            None => {
                return Err(Error::new(
                    sig.span(),
                    "methods without a receiver are not supported",
                ))
            }
        };
        // The arguments may be patterns (e.g. `_` or `mut x`), so they are renamed.
        let mut arg_pats = Vec::new();
        for (n, input) in sig.inputs.iter_mut().enumerate() {
            if let FnArg::Typed(PatType { pat, .. }) = input {
                let ident = Ident::new(&format!("__arg{}", n), Span::call_site());
                **pat = parse_quote!(#ident);
                arg_pats.push(ident);
            }
        }
        let turbofish: Vec<_> = sig
            .generics
            .params
            .iter()
            .filter(|p| !matches!(p, GenericParam::Lifetime(_)))
            .map(param_as_arg)
            .collect();
        let method = &sig.ident;
        methods.extend(quote! {
            #sig {
                #module::#trait_ident::#trait_args::#method::<#(#turbofish),*>(
                    #receiver, #(#arg_pats),*
                )
            }
        });
    }

    let (impl_generics, _, where_clause) = generics.split_for_impl();
    Ok(quote! {
        impl #impl_generics #module::#trait_ident #trait_args for #self_ty #where_clause {
            #(#extra)*
            #methods
        }
    })
}

/// The Leaker side for a struct, an enum or a union: `#[leak_type(helper = .., repeater = ..,
/// module = ..)]` writes the item, the Repeater impls of its entries and the exported
/// `macro_rules! __tl_type_<Name>`, which the Referrer's crate calls as
/// `__tl_type_<Name>!(copy [SelfTy] { items })` (with `SelfTy` given to `Visitor::with_self()`, if
/// there is one) or `show NAME [SelfTy] { items }`, as the `copy` of `#[leak(..)]` (fixture 9283).
#[proc_macro_attribute]
pub fn leak_type(
    attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    let args = parse_macro_input!(attr as LeakArgs);
    let item = parse_macro_input!(item as Item);
    match leak_type_impl(args, item) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn leak_type_impl(args: LeakArgs, item: Item) -> Result<TokenStream> {
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude().bare_types());
    let (context, ident) = match &item {
        Item::Struct(i) => (leaker.intern_struct(i), &i.ident),
        Item::Enum(i) => (leaker.intern_enum(i), &i.ident),
        Item::Union(i) => (leaker.intern_union(i), &i.ident),
        _ => {
            return Err(Error::new(
                item.span(),
                "expected a struct, an enum or a union",
            ))
        }
    };
    let result = leaker.into_referrer();
    let assertions = result.assertions();
    let referrer = result.clone().finished().map_err(syn::Error::from)?;
    let id = trait_id(&args.module, ident);
    let projection = Projection::new(args.repeater.clone(), id);
    let impls = result.repeater_impls(&projection);
    let mac_name = Ident::new(&format!("__tl_type_{}", ident), Span::call_site());
    let dollar = Punct::new('$', Spacing::Alone);
    let helper = dollar_crate(&args.helper);
    let repeater = dollar_crate(&args.repeater);
    Ok(quote! {
        #item
        #assertions
        #(#impls)*
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #mac_name {
            (#dollar(#dollar t:tt)*) => {
                #helper::__copy_type! {
                    { #referrer , #context }
                    { #id }
                    { #repeater }
                    #dollar(#dollar t)*
                }
            };
        }
    })
}

/// The Referrer side of `#[leak_type(..)]`, invoked through the `macro_rules!` that it exports:
/// copies the items with the leaked types rewritten.
#[doc(hidden)]
#[proc_macro]
pub fn __copy_type(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    struct TypeCopy {
        referrer: Referrer,
        context: ContextId,
        projection: Projection,
        show: Option<Ident>,
        self_ty: Option<Type>,
        items: Vec<Item>,
    }
    impl Parse for TypeCopy {
        fn parse(input: ParseStream) -> Result<Self> {
            let (result, context): (Referrer, ContextId) = {
                let content;
                braced!(content in input);
                let result = content.parse()?;
                content.parse::<Token![,]>()?;
                (result, content.parse()?)
            };
            let id = braced_parse::<LitInt>(input)?.base10_parse()?;
            let repeater = braced_parse::<Path>(input)?;
            let keyword: Ident = input.parse()?;
            let show = match keyword.to_string().as_str() {
                "copy" => None,
                "show" => Some(input.parse()?),
                _ => return Err(Error::new(keyword.span(), "expected `copy` or `show`")),
            };
            let content;
            bracketed!(content in input);
            let self_ty = if content.is_empty() {
                None
            } else {
                Some(content.parse()?)
            };
            let content;
            braced!(content in input);
            let mut items = Vec::new();
            while !content.is_empty() {
                items.push(content.parse()?);
            }
            Ok(Self {
                referrer: result.finished().map_err(syn::Error::from)?,
                context,
                projection: Projection::new(repeater, id),
                show,
                self_ty,
                items,
            })
        }
    }
    let copy = |input: TypeCopy| -> Result<TokenStream> {
        let mut copies = TokenStream::new();
        for mut item in input.items {
            let mut visitor = input.referrer.visitor(input.context, &input.projection);
            if let Some(self_ty) = &input.self_ty {
                visitor = visitor.with_self(self_ty.clone())?;
            }
            visitor.visit_item_mut(&mut item);
            drop(visitor);
            copies.extend(quote!(#item));
        }
        Ok(match input.show {
            Some(name) => {
                let text = copies.to_string();
                quote!(pub const #name: &str = #text;)
            }
            None => copies,
        })
    };
    match syn::parse::<TypeCopy>(input).and_then(copy) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// The Leaker's side of a fragment of an impl, analyzed with the scope API (`Leaker::enter_impl()`),
/// in the style of `coinduction`: see `scope.rs`.
#[proc_macro]
pub fn scope_leak(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match scope::leak(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Like `scope_leak!`, for an analysis which fails: emits the errors (`Vec<ErrorItem>`) as a const,
/// see `scope.rs`.
#[proc_macro]
pub fn scope_errors(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match scope::errors(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// The Referrer's side of `scope_leak!`, invoked through the `macro_rules!` that it exports.
#[doc(hidden)]
#[proc_macro]
pub fn __scope_apply(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match scope::apply(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Analyzes several items with one Leaker, and exports the macro that copies each of them alone in
/// another crate: see `shared.rs`.
#[proc_macro]
pub fn shared_leak(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match shared::leak(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// The Referrer's side of `shared_leak!`, invoked through the `macro_rules!` that it exports.
#[doc(hidden)]
#[proc_macro]
pub fn __shared_apply(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match shared::apply(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// The Leaker's side of `tests/prop_cross_crate.rs`: analyzes the struct, enum, union, trait, impl
/// or module it is put on (`#[prop_leak(id = 3, prelude = false, allow = "::std")]`),
/// and emits the Repeater's implementations, the witnesses of its type positions, and the exported
/// macros `__tl_prop_<id>!` (for the Referrer's crate) and `__tl_report_<id>!`. See `prop.rs`.
#[proc_macro_attribute]
pub fn prop_leak(
    attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    match prop::leak(attr.into(), item.into(), prop::Mode::Plain) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Like `prop_leak`, but an item that the Leaker rejects is emitted with its recovered Referrer as
/// an accepted item, if `Referrer::assume()` of the assumptions of every error drops every
/// error: `TYPE_LEAK_PROP_ACCEPT`. See `prop::leak()`.
#[proc_macro_attribute]
pub fn prop_leak_accept(
    attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    match prop::leak(attr.into(), item.into(), prop::Mode::Accept) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Like `prop_leak_accept`, but the Leaker leaves the errors to the Referrer: an item that has some
/// is emitted as an accepted item whose macro carries the Referrer with its errors (the entries,
/// then the errors, as tokens). `__prop_apply!` drops the errors that its invocation allows
/// (`allow(std_crates, trait Path, type Ty)`), reports the others with
/// `ErrorItem::emit()`, and copies the item with the recovered Referrer. See `prop.rs`.
#[proc_macro_attribute]
pub fn prop_leak_result(
    attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    match prop::leak(attr.into(), item.into(), prop::Mode::Result) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Like `prop_leak`, but leaves the item as it is: it builds the Leaker's crate without
/// `type-leak`, to tell a bug of the generator from a bug of `type-leak`.
#[proc_macro_attribute]
pub fn prop_leak_noop(
    _attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    item
}

/// The errors that the Leaker carries to another crate, which reports them: `__tl_carry_<id>!` of
/// `tests/prop_cross_crate.rs`. See `prop::carry()`.
#[doc(hidden)]
#[proc_macro]
pub fn __prop_carry(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match prop::carry(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// The Referrer's side of `tests/prop_cross_crate.rs`, invoked through the `macro_rules!` that
/// `prop_leak` exports.
#[doc(hidden)]
#[proc_macro]
pub fn __prop_apply(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match prop::apply(input.into()) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}
