use proc_macro2::{TokenStream, TokenTree};
use std::collections::BTreeSet;
use syn::parse::{ParseStream, Parser};
use syn::punctuated::Punctuated;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::{
    substitute_args, Allow, Assumption, CheckResult, Context, ContextId, EncodeError, EntryId,
    ErrorItem, Leaker, Projection, Referrer, ReferrerError, RepeaterImpl, Rules, SelfRequirement,
    Substitute, View, Visitor,
};

/// The tokens of `x`, as text.
#[allow(dead_code)]
pub fn s(x: &impl ToTokens) -> String {
    quote!(#x).to_string()
}

/// The messages of the errors, one per line.
#[allow(dead_code)]
pub fn messages(errors: &[ErrorItem]) -> String {
    errors
        .iter()
        .map(|item| item.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The leaked types with their generics (and where clause), in the order of the Referrer.
#[allow(dead_code)]
pub fn entries_with_generics(referrer: &Referrer) -> Vec<(String, String)> {
    referrer
        .iter()
        .map(|(_, ty, context)| (ty, &context.generics))
        .map(|(ty, generics)| (s(ty), s(&quote!(#generics #{&generics.where_clause}))))
        .collect()
}

/// The message of the panic of `f`.
#[allow(dead_code)]
pub fn panic_message(f: impl FnOnce()) -> String {
    let payload =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("it did not panic");
    match payload.downcast_ref::<String>() {
        Some(message) => message.clone(),
        None => payload
            .downcast_ref::<&str>()
            .expect("the message is a string")
            .to_string(),
    }
}

/// Converts the types of a `Referrer` to a `BTreeSet<String>` for order-independent comparison.
#[allow(dead_code)]
pub fn finish_as_strings<A: Allow>(leaker: Leaker<A>) -> BTreeSet<String> {
    let referrer = leaker.into_referrer().clean();
    referrer
        .iter()
        .map(|(_, t, _)| quote!(#t).to_string())
        .collect()
}

/// The types of the entries, by index (`Referrer::iter()` gives them with their contexts).
#[allow(dead_code)]
pub fn types(referrer: &Referrer) -> impl Iterator<Item = &Type> {
    referrer.iter().map(|(_, ty, _)| ty)
}

/// The leaked types, as text, in the order of the Referrer.
#[allow(dead_code)]
pub fn type_texts(referrer: &Referrer) -> Vec<String> {
    types(referrer).map(s).collect()
}

/// What `Self` means in the context of an entry, as text: `-` (nothing), `Self: Tr` (the implementor of
/// a trait), `Self = T` (a type) or `Self pub = T` (a `pub` item's own type).
#[allow(dead_code)]
pub fn self_text(context: &Context) -> String {
    match context.self_ty.as_ref() {
        None => "-".to_string(),
        Some(SelfRequirement::Bound(path)) => format!("Self: {}", s(path)),
        Some(SelfRequirement::Type(ty)) => format!("Self = {}", s(ty)),
        Some(SelfRequirement::Public(ty)) => format!("Self pub = {}", s(ty)),
        Some(other) => format!("{:?}", other),
    }
}

/// What `Self` means in the `ix`-th entry ([`self_text()`]).
#[allow(dead_code)]
pub fn self_of(referrer: &Referrer, ix: usize) -> String {
    self_text(entry(referrer, ix))
}

/// What `Self` means in each entry ([`self_text()`]).
#[allow(dead_code)]
pub fn selfs(referrer: &Referrer) -> Vec<String> {
    referrer
        .iter()
        .map(|(_, _, context)| self_text(context))
        .collect()
}

/// The tag of the format of a serialized Referrer, which it starts with (as text, without quotes).
#[allow(dead_code)]
pub fn format_tag() -> String {
    format!("type-leak-format-{}", Referrer::FORMAT_VERSION)
}

/// The path of the Repeater module of the tests that write an impl.
#[allow(dead_code)]
pub fn repeater() -> Path {
    parse_quote!(crate::__repeater)
}

/// The path of the trait that the impl `r` is in (`MODULE::Repeater{N}`): `r.path` without its
/// arguments. The class `N` comes from the digits of the hash of the id and the entry, so a test
/// reads it from the impl and never computes it.
#[allow(dead_code)]
pub fn repeater_trait(r: &RepeaterImpl) -> Path {
    let mut path = r.path.clone();
    let last = path.segments.last_mut().expect("the path has a segment");
    assert!(
        last.ident.to_string().starts_with("Repeater"),
        "{}",
        s(&r.path)
    );
    last.arguments = PathArguments::None;
    path
}

/// The tuple type `args` (`projection_args()`, or the arguments at a site) with each const call
/// expanded to the slot that the impl of crate A names ([`expand_const_call()`]), so that it
/// compares with the arguments of an impl.
#[allow(dead_code)]
pub fn expand_const_args(args: &Type, module: &Path) -> Type {
    match args {
        Type::Tuple(tuple) => {
            let mut tuple = tuple.clone();
            for elem in tuple.elems.iter_mut() {
                *elem = expand_const_call(elem, module);
            }
            Type::Tuple(tuple)
        }
        other => panic!("not a tuple: {}", s(other)),
    }
}

/// The impl `imp` with its trait `MODULE::Repeater{N}` written as `plain` (with the arguments of
/// the trait): `MODULE::Repeater{N}` is the trait that the digits of the entry choose, so a table of
/// impls names it by the one name. Panics if the trait is not one of the module `module`.
#[allow(dead_code)]
pub fn with_plain_repeater(mut imp: ItemImpl, module: &Path, plain: &Path) -> ItemImpl {
    let (_, path, _) = imp.trait_.as_mut().expect("an impl of a trait");
    let last = path
        .segments
        .pop()
        .expect("the path has a segment")
        .into_value();
    assert!(
        last.ident.to_string().starts_with("Repeater")
            && path.leading_colon == module.leading_colon
            && path.segments.len() == module.segments.len()
            && path
                .segments
                .iter()
                .zip(&module.segments)
                .all(|(a, b)| a.ident == b.ident),
        "{} is no trait of the module {}",
        s(&path),
        s(module)
    );
    *path = plain.clone();
    path.segments.last_mut().expect("a name").arguments = last.arguments;
    imp
}

/// A type written as it is printed, to compare with an encoding.
#[allow(dead_code)]
pub fn t(ty: Type) -> String {
    s(&ty)
}

/// The generic arguments of `texts`, parsed.
#[allow(dead_code)]
pub fn arguments(texts: &[&str]) -> Vec<GenericArgument> {
    texts.iter().map(|text| parse_str(text).unwrap()).collect()
}

/// The assumptions of an error, as text (the path of an `Assumption::Resolves`).
#[allow(dead_code)]
pub fn path_texts(error: &ErrorItem) -> Vec<String> {
    error.assumptions.iter().map(s).collect()
}

/// The parts that the Referrer carries, as it serializes them after the format tag: `KIND (CAUSE)
/// CONTEXT [whole] [sig (MARK)] [predicate] [self_type] [in (TYPE) CONTEXT]`, one string for each.
#[allow(dead_code)]
pub fn parts_of(referrer: &Referrer) -> Vec<String> {
    let mut tokens = template_quote::ToTokens::to_token_stream(referrer)
        .into_iter()
        .skip(1);
    let list = match tokens.next() {
        Some(TokenTree::Group(group)) if group.delimiter() == proc_macro2::Delimiter::Bracket => {
            group.stream()
        }
        _ => return Vec::new(),
    };
    let (mut parts, mut current) = (Vec::new(), TokenStream::new());
    for token in list {
        match &token {
            TokenTree::Punct(punct) if punct.as_char() == ',' => {
                parts.push(std::mem::take(&mut current).to_string());
            }
            _ => current.extend([token]),
        }
    }
    if !current.is_empty() {
        parts.push(current.to_string());
    }
    parts
}

/// The config of most tests: primitive types and the names of the standard prelude are allowed,
/// and bare names are types.
#[allow(dead_code)]
pub fn std_config() -> Rules {
    Rules::new().primitive().prelude().bare_types()
}

/// [`std_config()`] without `bare_types()`: a bare name in generic arguments may be a const.
#[allow(dead_code)]
pub fn strict_config() -> Rules {
    Rules::new().primitive().prelude()
}

/// A Leaker with [`std_config()`].
#[allow(dead_code)]
pub fn std_leaker() -> Leaker<Rules> {
    Leaker::with_rule(std_config())
}

/// A Leaker that allows the paths `allowed` (and what [`std_config()`] allows).
#[allow(dead_code)]
pub fn leaker_with(allowed: &[Path]) -> Leaker<impl Allow> {
    let allowed = allowed.to_vec();
    let config = std_config().or_if(move |assumption: &Assumption| {
        allowed.iter().any(|a| starts_with(a.clone())(assumption))
    });
    Leaker::with_rule(config)
}

/// Like [`leaker_with()`], with the paths as text.
#[allow(dead_code)]
pub fn leaker_allowing(allowed: &[&str]) -> Leaker<impl Allow> {
    let allowed: Vec<Path> = allowed
        .iter()
        .map(|path| parse_str(path).unwrap())
        .collect();
    leaker_with(&allowed)
}

/// An entry as the pair of its type and its generics, as text.
#[allow(dead_code)]
pub fn e(ty: &str, generics: &str) -> (String, String) {
    (ty.to_string(), generics.to_string())
}

/// The index of the entry whose type is `text` (as `s()` prints it).
#[allow(dead_code)]
pub fn entry_index(referrer: &Referrer, text: &str) -> usize {
    types(referrer)
        .position(|ty| s(ty) == text)
        .unwrap_or_else(|| panic!("no entry `{}`", text))
}

/// An entry as the pair of its type and its generics (with the where clause), as text.
#[allow(dead_code)]
pub fn entry_with_generics(ty: Type, generics: Generics) -> (String, String) {
    (s(&ty), s(&quote!(#generics #{&generics.where_clause})))
}

/// An identifier with the span of the call site.
#[allow(dead_code)]
pub fn ident(name: &str) -> Ident {
    Ident::new(name, proc_macro2::Span::call_site())
}

/// Rewrites each leaked type to `P<index>` (the index has no suffix): the `replace` of a visitor.
#[allow(dead_code)]
pub fn placeholder_unsuffixed(_: Type, ix: EntryId, _: &Context) -> Type {
    let ix = proc_macro2::Literal::usize_unsuffixed(ix.index());
    parse_quote!(P<#ix>)
}

/// Rewrites each leaked type to `P<ix>` (the index has the suffix `usize`): the `replace` of a
/// visitor.
#[allow(dead_code)]
pub fn placeholder(_: Type, ix: EntryId, _: &Context) -> Type {
    parse_quote!(P<#ix>)
}

/// The syntax of the errors, as text.
#[allow(dead_code)]
pub fn syntax_texts(errors: &[ErrorItem]) -> Vec<String> {
    errors.iter().map(|error| s(&error.syntax)).collect()
}

/// The generics with their where clause, as text.
#[allow(dead_code)]
pub fn with_where(generics: &Generics) -> String {
    format!("{} {}", s(generics), s(&generics.where_clause))
}

/// The config of the property test: [`std_config()`] and the paths of `::p` are allowed.
#[allow(dead_code)]
pub fn p_config() -> Rules<impl Allow + Clone> {
    std_config().or_if(starts_with(parse_quote!(::p)))
}

/// [`p_config()`] without `bare_types()`.
#[allow(dead_code)]
pub fn strict_p_config() -> Rules<impl Allow + Clone> {
    strict_config().or_if(starts_with(parse_quote!(::p)))
}

/// A Leaker with [`p_config()`].
#[allow(dead_code)]
pub fn p_leaker() -> Leaker<impl Allow> {
    Leaker::with_rule(p_config())
}

/// The Referrer of a new Leaker that `f` analyzes with. Panics if there is an error.
#[allow(dead_code)]
pub fn leak_with(f: impl FnOnce(&mut Leaker)) -> Referrer {
    let mut leaker = Leaker::new();
    f(&mut leaker);
    leaker.into_referrer().clean()
}

/// Runs `analyze` on `leaker` and returns its Referrer.
#[allow(dead_code)]
pub fn run<A: Allow, R>(
    mut leaker: Leaker<A>,
    analyze: impl FnOnce(&mut Leaker<A>) -> R,
) -> Referrer {
    analyze(&mut leaker);
    leaker.into_referrer()
}

/// The errors that `leaker` has after `analyze` ran on it.
#[allow(dead_code)]
pub fn errors_in<A: Allow, R>(
    leaker: Leaker<A>,
    analyze: impl FnOnce(&mut Leaker<A>) -> R,
) -> Vec<ErrorItem> {
    run(leaker, analyze).errors().to_vec()
}

/// The `EntryId` of the `n`-th entry, counted from 0 (`Referrer::iter()` gives it).
#[allow(dead_code)]
pub fn entry_id_at(referrer: &Referrer, n: usize) -> EntryId {
    referrer.iter().nth(n).expect("no such entry").0
}

/// The context of the `ix`-th entry (`Referrer::iter()` gives it with the type).
#[allow(dead_code)]
pub fn entry(referrer: &Referrer, ix: usize) -> &Context {
    referrer.iter().nth(ix).expect("no such entry").2
}

/// The name of a generic parameter, as `substitute_args()` asks for it.
#[allow(dead_code)]
fn param_ident(param: &GenericParam) -> &Ident {
    match param {
        GenericParam::Lifetime(param) => &param.lifetime.ident,
        GenericParam::Type(param) => &param.ident,
        GenericParam::Const(param) => &param.ident,
    }
}

/// The projection through the Repeater module at `path` for the Leaker `id`: for the tests where
/// only the path, the id and the key matter.
#[allow(dead_code)]
pub fn projection(path: Path, id: u64) -> Projection {
    Projection::new(path, id)
}

/// The `KEY` of the Repeater for `entry` of the Leaker `id`.
#[allow(dead_code)]
pub fn key(id: u64, entry: EntryId) -> u128 {
    projection(parse_quote!(__repeater), id).key(entry)
}

thread_local! {
    static PROJECTION: &'static Projection =
        Box::leak(Box::new(projection(parse_quote!(crate::__repeater), 0)));
}

/// The projection that the tests give to `Referrer::visitor()`: the Repeater module at
/// `crate::__repeater`, the id 0. It is leaked (one for each thread), so a visitor may borrow it as
/// long as a test needs.
#[allow(dead_code)]
pub fn test_projection() -> &'static Projection {
    PROJECTION.with(|projection| *projection)
}

/// A call of the projection macro that a copy writes for an entry (`Projection::of()`), in parts.
#[allow(dead_code, clippy::large_enum_variant)]
pub enum Call {
    /// `D0 D1 D2 D3 HOST KEY (ARGS)`: `host` is the type in the token tree HOST (the parentheses
    /// that make a longer type one tree are taken off, `()` stays).
    Entry {
        digits: Vec<u8>,
        host: Type,
        key: u128,
        args: Vec<Type>,
    },
    /// `@const PRIM VALUE`: a const generic in the slot of `PRIM`.
    Const { prim: Ident, value: TokenStream },
}

fn parse_call(input: ParseStream) -> syn::Result<Call> {
    if input.peek(Token![@]) {
        input.parse::<Token![@]>()?;
        input.parse::<Token![const]>()?;
        let prim: Ident = input.parse()?;
        let value: TokenTree = input.parse()?;
        if !input.is_empty() {
            return Err(input.error("the end of the call"));
        }
        return Ok(Call::Const {
            prim,
            value: value.into(),
        });
    }
    let mut digits = Vec::new();
    for _ in 0..4 {
        digits.push(input.parse::<LitInt>()?.base10_parse()?);
    }
    let host: TokenTree = input.parse()?;
    let host = match syn::parse2::<Type>(host.into())? {
        Type::Paren(paren) => *paren.elem,
        host => host,
    };
    let key: u128 = input.parse::<LitInt>()?.base10_parse()?;
    let content;
    parenthesized!(content in input);
    let args = Punctuated::<Type, Token![,]>::parse_terminated(&content)?;
    if !input.is_empty() {
        return Err(input.error("the end of the call"));
    }
    Ok(Call::Entry {
        digits,
        host,
        key,
        args: args.into_iter().collect(),
    })
}

/// The call of the projection macro that `ty` is (a macro whose last name ends in `_proj`), else
/// `None`.
#[allow(dead_code)]
pub fn call_of(ty: &Type) -> Option<Call> {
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
    mac.parse_body_with(parse_call).ok()
}

/// The entry of a call of the projection macro that the visitor wrote,
/// `CRATE::MODULE_proj!(D0 D1 D2 D3 HOST KEY (ARGS))` (the entry is in the low half of the
/// `KEY`, `Projection::key()`). `None` for another type, a const slot too.
#[allow(dead_code)]
pub fn written_entry(ty: &Type) -> Option<EntryId> {
    match call_of(ty)? {
        Call::Entry { key, .. } => {
            let low = (key as u64) as usize;
            Some(parse_quote!(#low))
        }
        Call::Const { .. } => None,
    }
}

/// Turns each path through the Repeater that the visitor wrote back into what `replace` makes of
/// its entry: `replace(leaked, entry, context)` with the type of the entry as the Referrer has it,
/// as the closure of `Referrer::visitor()` was called before it held the `Projection`. Apply it to
/// the node that the visitor visited, with the method that visited it.
///
/// With `host` (`Visitor::with_self()`), `Self` in the type of the entry is the host.
#[allow(dead_code)]
struct Replace<'r, F> {
    referrer: &'r Referrer,
    replace: F,
    host: Option<Type>,
}

impl<'r, F: FnMut(Type, EntryId, &Context) -> Type> Replace<'r, F> {
    fn new(referrer: &'r Referrer, replace: F) -> Self {
        Self {
            referrer,
            replace,
            host: None,
        }
    }
}

impl<F: FnMut(Type, EntryId, &Context) -> Type> syn::visit_mut::VisitMut for Replace<'_, F> {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        let entry = match written_entry(ty) {
            Some(entry) => entry,
            None => return syn::visit_mut::visit_type_mut(self, ty),
        };
        let (_, leaked, context) = self
            .referrer
            .iter()
            .find(|(ix, _, _)| *ix == entry)
            .expect("the visitor wrote the path of an entry of the referrer");
        let mut leaked = leaked.clone();
        if let Some(host) = &self.host {
            syn::visit_mut::VisitMut::visit_type_mut(&mut HostForSelf(host), &mut leaked);
        }
        *ty = (self.replace)(leaked, entry, context);
    }
}

/// `Self` is the host, where it is a type of its own.
#[allow(dead_code)]
struct HostForSelf<'a>(&'a Type);

impl syn::visit_mut::VisitMut for HostForSelf<'_> {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        match ty {
            Type::Path(TypePath { qself: None, path }) if path.is_ident("Self") => {
                *ty = self.0.clone()
            }
            _ => syn::visit_mut::visit_type_mut(self, ty),
        }
    }
}

/// A visitor of `Referrer::visitor(context, test_projection())` that turns what it writes into what
/// `replace` makes of each entry (see [`Replace`]) after each visit: the closure that
/// `Referrer::visitor()` took before it held the `Projection`.
///
/// It forwards the methods of `VisitMut` that the tests call, and `with_outer_generics()`,
/// `with_self()` and `with_nested_self()`.
#[allow(dead_code)]
pub struct Replacing<'r, F, N = fn(&SelfRequirement) -> Option<Type>> {
    visitor: Option<Visitor<'r, N>>,
    replace: Replace<'r, F>,
}

/// [`Replacing`] for the entries of `referrer`, in the scope `context`.
#[allow(dead_code)]
pub fn visitor<'r, F: FnMut(Type, EntryId, &Context) -> Type>(
    referrer: &'r Referrer,
    context: ContextId,
    replace: F,
) -> Replacing<'r, F> {
    Replacing {
        visitor: Some(referrer.visitor(context, test_projection())),
        replace: Replace::new(referrer, replace),
    }
}

impl<'r, F, N: FnMut(&SelfRequirement) -> Option<Type>> Replacing<'r, F, N> {
    /// `Visitor::with_outer_generics()`.
    #[allow(dead_code)]
    pub fn with_outer_generics(mut self) -> Self {
        self.visitor = self.visitor.take().map(Visitor::with_outer_generics);
        self
    }

    /// `Visitor::with_self()`, which must not fail here.
    #[allow(dead_code)]
    pub fn with_self(mut self, host: Type) -> Self {
        let visitor = self.visitor.take().expect("the visitor");
        self.visitor = Some(visitor.with_self(host.clone()).expect("a host that fits"));
        self.replace.host = Some(host);
        self
    }

    /// `Visitor::with_nested_self()`.
    #[allow(dead_code)]
    pub fn with_nested_self<M: FnMut(&SelfRequirement) -> Option<Type>>(
        self,
        hook: M,
    ) -> Replacing<'r, F, M> {
        Replacing {
            visitor: self.visitor.map(|visitor| visitor.with_nested_self(hook)),
            replace: self.replace,
        }
    }
}

macro_rules! forward {
    ($($method:ident: $node:ty),* $(,)?) => {
        $(
            fn $method(&mut self, node: &mut $node) {
                let visitor = self.visitor.as_mut().expect("the visitor");
                syn::visit_mut::VisitMut::$method(visitor, node);
                syn::visit_mut::VisitMut::$method(&mut self.replace, node);
            }
        )*
    };
}

impl<F: FnMut(Type, EntryId, &Context) -> Type, N: FnMut(&SelfRequirement) -> Option<Type>>
    syn::visit_mut::VisitMut for Replacing<'_, F, N>
{
    forward! {
        visit_item_mut: Item,
        visit_item_trait_mut: ItemTrait,
        visit_signature_mut: Signature,
        visit_file_mut: File,
        visit_item_impl_mut: ItemImpl,
        visit_item_mod_mut: ItemMod,
        visit_item_struct_mut: ItemStruct,
        visit_type_mut: Type,
        visit_impl_item_fn_mut: ImplItemFn,
        visit_item_fn_mut: ItemFn,
        visit_generic_argument_mut: GenericArgument,
        visit_where_clause_mut: WhereClause,
        visit_type_param_bound_mut: TypeParamBound,
        visit_trait_item_type_mut: TraitItemType,
        visit_trait_item_mut: TraitItem,
        visit_path_mut: Path,
        visit_impl_item_mut: ImplItem,
        visit_fields_mut: Fields,
    }
}

/// What the projection macro of the module at `module` (a path with `crate`, the one that
/// `repeater_definition()` gets) expands the const call `call` (`CRATE::MODULE_proj!(@const PRIM
/// VALUE)`) to: the body of the arm for `PRIM`, with the value for `$v` and `crate` for `$crate`,
/// so that its trait is `module::Repeater0`. Any other type is returned as it is.
#[allow(dead_code)]
pub fn expand_const_call(call: &Type, module: &Path) -> Type {
    let (prim, value) = match call_of(call) {
        Some(Call::Const { prim, value }) => (prim, value),
        _ => return call.clone(),
    };
    let items = type_leak::repeater_definition(module)
        .content
        .expect("the module has items")
        .1;
    let name = format!("{}_proj", module.segments.last().expect("a name").ident);
    let mac = items
        .iter()
        .find_map(|item| match item {
            Item::Macro(mac) if mac.ident.as_ref().map_or(false, |i| *i == name) => Some(mac),
            _ => None,
        })
        .expect("the projection macro");
    // `(matcher) => { body };` is five trees, the arrow being two.
    let trees: Vec<TokenTree> = mac.mac.tokens.clone().into_iter().collect();
    let body = trees
        .chunks(5)
        .find_map(|arm| match (&arm[0], &arm[3]) {
            (TokenTree::Group(matcher), TokenTree::Group(body)) => {
                let words: Vec<String> = matcher
                    .stream()
                    .into_iter()
                    .map(|t| t.to_string())
                    .collect();
                (words.len() > 3 && words[0] == "@" && words[1] == "const" && prim == words[2])
                    .then(|| body.stream())
            }
            _ => None,
        })
        .expect("an arm for the primitive");
    fn replace(tokens: TokenStream, value: &TokenStream) -> TokenStream {
        let mut out = TokenStream::new();
        let mut trees = tokens.into_iter().peekable();
        while let Some(tree) = trees.next() {
            match tree {
                TokenTree::Punct(dollar) if dollar.as_char() == '$' => match trees.next() {
                    Some(TokenTree::Ident(ident)) if ident == "crate" => {
                        out.extend(Some(TokenTree::Ident(ident)))
                    }
                    Some(TokenTree::Ident(ident)) if ident == "v" => out.extend(value.clone()),
                    other => panic!("an unknown metavariable: {:?}", other),
                },
                TokenTree::Group(group) => {
                    let mut inner =
                        proc_macro2::Group::new(group.delimiter(), replace(group.stream(), value));
                    inner.set_span(group.span());
                    out.extend(Some(TokenTree::Group(inner)))
                }
                tree => out.extend(Some(tree)),
            }
        }
        out
    }
    parse2(replace(body, &value)).expect("the arm is a type")
}

/// The base-6 digits of the hash of the Leaker `id` and the entry, the least significant first: the
/// splitmix64 of `id + entry * 0x9E3779B97F4A7C15`, written here from the format (the call of
/// `Projection::of()` has them in its brackets).
#[allow(dead_code)]
pub fn digits(id: u64, entry: EntryId) -> [u8; 4] {
    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut z = id
        .wrapping_add((entry.index() as u64).wrapping_mul(GOLDEN))
        .wrapping_add(GOLDEN);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let mut hash = z ^ (z >> 31);
    let mut digits = [0; 4];
    for digit in &mut digits {
        *digit = (hash % 6) as u8;
        hash /= 6;
    }
    digits
}

/// The path of the projection macro of the module at `module`, written from the format: the macro is
/// at the root of crate A, so it is the first name of `module` (if it has more than one) and
/// `NAME_proj`, with `NAME` the last name of `module`.
#[allow(dead_code)]
pub fn macro_path(module: &Path) -> Path {
    let last = module.segments.last().expect("a path has a name");
    let name = Ident::new(&format!("{}_proj", last.ident), last.ident.span());
    let mut mac = module.clone();
    mac.segments.clear();
    if module.segments.len() > 1 {
        mac.segments.push(module.segments[0].clone());
    }
    mac.segments.push(PathSegment::from(name));
    mac
}

/// The call that `Projection::of()` writes for `entry` of the Leaker `id` in the Repeater module
/// `module`, written by hand from the format: `MACRO!(D0 D1 D2 D3 HOST KEY (ARGS))`, with `MACRO`
/// from [`macro_path()`]. `args` are the elements of `ARGS`, each with a comma after it, as the call
/// has them. `host` is put in parentheses unless it is one token tree already (`()`, a one-name
/// path).
#[allow(dead_code)]
pub fn call(module: &Path, id: u64, entry: EntryId, host: &Type, args: TokenStream) -> Type {
    let mac = macro_path(module);
    let digits = digits(id, entry).map(proc_macro2::Literal::u8_unsuffixed);
    let key = key(id, entry);
    let host = host_tree(host);
    parse_quote!(#mac!(#(#digits)* #host #key (#args)))
}

/// The tokens of the host `host` of a call as one token tree: `()` and a path of one name as they
/// are, any other type in parentheses.
#[allow(dead_code)]
pub fn host_tree(host: &Type) -> TokenStream {
    match host {
        Type::Tuple(tuple) if tuple.elems.is_empty() => quote!(#host),
        Type::Path(TypePath { qself: None, path })
            if path.leading_colon.is_none()
                && path.segments.len() == 1
                && path.segments[0].arguments.is_none() =>
        {
            quote!(#host)
        }
        _ => quote!((#host)),
    }
}

/// The tokens of `x` as text without whitespace: calls and what they hold compare equal whatever
/// the spacing of their tokens (`> >` or `>>`).
#[allow(dead_code)]
pub fn compact(x: &impl ToTokens) -> String {
    s(x).replace(' ', "")
}

/// Whether the entry `ix` needs `Self`: the call that `Projection::of()` writes for it has `Self`
/// as its host, where the others have `()`.
#[allow(dead_code)]
pub fn needs_self(referrer: &Referrer, ix: EntryId) -> bool {
    let (_, _, context) = referrer
        .iter()
        .find(|(entry, _, _)| *entry == ix)
        .expect("no such entry");
    let call = projection(parse_quote!(crate::__repeater), 0)
        .of(&parse_quote!(Self), context, ix)
        .expect("the entry can be written");
    s(&projection_self(&call)) == "Self"
}

/// What the Repeater at `repeater` makes of a const `value` of the type `ty`: the slot of the
/// entry `Wrap<{ N }>` of the scope `<const N: ty>`, as written at a site that gives `N` the
/// `value`.
#[allow(dead_code)]
pub fn slot(repeater: &Path, value: &Expr, ty: &Type) -> std::result::Result<Type, EncodeError> {
    let mut leaker = Leaker::new();
    leaker.enter_generics(&parse_quote!(<const N: u8>), |view| {
        view.visit_type(&parse_quote!(Wrap<{ N }>))
    });
    let referrer = leaker.into_referrer().clean();
    let (entry, _, context) = referrer.iter().next().expect("the entry Wrap<{ N }>");
    // The analysis gives no entry a const without a slot: the context is changed for one.
    let mut context = context.clone();
    context.generics = parse_quote!(<const N: #ty>);
    let own = projection(repeater.clone(), 0).of(&parse_quote!(Self), &context, entry)?;
    let site = |name: &Ident| (name == "N").then(|| GenericArgument::Const(value.clone()));
    match projection_args(&own) {
        Type::Tuple(tuple) => {
            let mut arg = GenericArgument::Type(tuple.elems.first().expect("one slot").clone());
            substitute_args(std::iter::once(&mut arg), site)?;
            match arg {
                GenericArgument::Type(ty) => Ok(ty),
                other => Err(EncodeError::UnexpectedArgument(Box::new(other))),
            }
        }
        other => panic!("not a tuple: {}", quote!(#other)),
    }
}

/// A site where every generic is passed by its own name (the scope of the analysis).
#[allow(dead_code)]
pub fn identity(_: &Ident) -> Option<GenericArgument> {
    None
}

/// What a site answers for a name: the argument at the position of the parameter of that name in
/// `params`, if `args` reach it. Pass it to `substitute_args()`.
#[allow(dead_code)]
pub fn answers<'a>(
    params: &'a Punctuated<GenericParam, Token![,]>,
    args: &'a [GenericArgument],
) -> impl Fn(&Ident) -> Option<GenericArgument> + 'a {
    move |name| {
        let at = params.iter().position(|param| param_ident(param) == name)?;
        args.get(at).cloned()
    }
}

/// The argument that passes `param` on by its own name.
#[allow(dead_code)]
pub fn own_name_arg(param: &GenericParam) -> GenericArgument {
    match param {
        GenericParam::Lifetime(param) => GenericArgument::Lifetime(param.lifetime.clone()),
        GenericParam::Type(param) => {
            let ident = &param.ident;
            GenericArgument::Type(parse_quote!(#ident))
        }
        GenericParam::Const(param) => {
            let ident = &param.ident;
            GenericArgument::Const(parse_quote!(#ident))
        }
    }
}

/// The arguments for `generics` at a site that answers names with `f`: the generics as arguments,
/// each by its own name, substituted (`substitute_args()`).
#[allow(dead_code)]
pub fn generic_args(
    generics: &Generics,
    f: impl FnMut(&Ident) -> Option<GenericArgument>,
) -> std::result::Result<Vec<GenericArgument>, EncodeError> {
    let mut args: Vec<GenericArgument> = generics.params.iter().map(own_name_arg).collect();
    substitute_args(args.iter_mut(), f)?;
    Ok(args)
}

/// `ty` written at a site that answers names with `f` and `Self` with `self_ty` (`None`: `Self`
/// stays): `substitute_args()` on `ty` as an argument.
#[allow(dead_code)]
pub fn substitute_type(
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

/// `ARGS` of the call `CRATE::MODULE_proj!(D0 D1 D2 D3 HOST KEY (ARGS))` as the tuple type `(ARGS)`, the
/// argument of the Repeater (a single element has a comma after it).
#[allow(dead_code)]
pub fn projection_args(projection: &Type) -> Type {
    match call_of(projection) {
        Some(Call::Entry { args, .. }) => {
            let mut elems: Punctuated<Type, Token![,]> = args.into_iter().collect();
            if elems.len() == 1 {
                elems.push_punct(Default::default());
            }
            Type::Tuple(TypeTuple {
                paren_token: Default::default(),
                elems,
            })
        }
        _ => panic!("not a call: {}", quote!(#projection)),
    }
}

/// The host that a call `CRATE::MODULE_proj!(D0 D1 D2 D3 HOST KEY (ARGS))` is written for: the type
/// of `HOST` (without the parentheses that make it one token tree).
#[allow(dead_code)]
pub fn projection_self(projection: &Type) -> Type {
    match call_of(projection) {
        Some(Call::Entry { host, .. }) => host,
        _ => panic!("not a call: {}", quote!(#projection)),
    }
}

/// The errors as one `syn::Error`, one for each in order. Panics if there is none.
#[allow(dead_code)]
pub fn to_syn_error(items: &[ErrorItem]) -> syn::Error {
    let mut errors = items.iter().cloned().map(syn::Error::from);
    let mut combined = errors.next().expect("at least one error");
    for error in errors {
        combined.combine(error);
    }
    combined
}

/// The first argument of the Repeater in the path of an impl, `ARGS` of `Repeater<ARGS>`.
#[allow(dead_code)]
pub fn impl_args(r: &RepeaterImpl) -> Type {
    match &r
        .path
        .segments
        .last()
        .expect("the path has a segment")
        .arguments
    {
        PathArguments::AngleBracketed(args) => match args.args.first() {
            Some(GenericArgument::Type(ty)) => ty.clone(),
            _ => panic!("not a type: {}", quote!(#args)),
        },
        other => panic!("not the arguments of a trait: {}", quote!(#other)),
    }
}

/// The first argument of the Repeater for an entry with `context`, as written at a site that
/// answers names with `f`: the one of `Projection::of()` (the generics of the context by their own
/// names, encoded), with the site substituted (`substitute_args()`). `self_ty` is what `Self: 'a`
/// names (`None`: `Self`).
#[allow(dead_code)]
pub fn repeater_args(
    context: &Context,
    f: impl FnMut(&Ident) -> Option<GenericArgument>,
    self_ty: Option<&Type>,
) -> std::result::Result<Type, EncodeError> {
    repeater_args_at(&parse_quote!(crate::__repeater), context, f, self_ty)
}

/// Like [`repeater_args()`], for the Repeater at the path `repeater`.
#[allow(dead_code)]
pub fn repeater_args_at(
    repeater: &Path,
    context: &Context,
    f: impl FnMut(&Ident) -> Option<GenericArgument>,
    self_ty: Option<&Type>,
) -> std::result::Result<Type, EncodeError> {
    let default: Type = parse_quote!(Self);
    let written = projection(repeater.clone(), 0).of(
        self_ty.unwrap_or(&default),
        context,
        parse_str::<EntryId>("0").unwrap(),
    )?;
    substitute_type(&projection_args(&written), f, None)
}

/// Replaces the leaked types in the type `ty`, which is inside the scope `context`, with what
/// `replace` makes of each entry: the visitor of `context` on the type.
#[allow(dead_code)]
pub fn expand(
    referrer: &Referrer,
    context: ContextId,
    mut ty: Type,
    replace: impl FnMut(Type, EntryId, &Context) -> Type,
) -> Type {
    use syn::visit_mut::VisitMut;
    visitor(referrer, context, replace).visit_type_mut(&mut ty);
    ty
}

/// The trait `tr` as the Referrer's crate visits it to write a copy at `context`, where `replace`
/// writes the entries: only its generics are visited, so the defaults of its parameters are the
/// entries written (step 1 of the recipe of `Referrer::visitor()`).
#[allow(dead_code)]
pub fn visited_trait(
    referrer: &Referrer,
    context: ContextId,
    tr: &ItemTrait,
    replace: impl FnMut(Type, EntryId, &Context) -> Type,
) -> ItemTrait {
    use syn::visit_mut::VisitMut;
    let mut shell = tr.clone();
    shell.items.clear();
    shell.supertraits.clear();
    let mut file = File {
        shebang: None,
        attrs: Vec::new(),
        items: vec![Item::Trait(shell)],
    };
    visitor(referrer, context, replace).visit_file_mut(&mut file);
    match file.items.remove(0) {
        Item::Trait(shell) => shell,
        _ => unreachable!(),
    }
}

/// The arguments of an impl of the item with the `generics` analyzed at `context`: `given`
/// completed by `Referrer::complete_args()` (the Repeater is `Repeater`, the id `0`, and a leaked
/// type in a default is `<Self as Repeater<..>>::Type`). Each parameter is read back by writing its
/// own name through the `Substitute`.
#[allow(dead_code)]
pub fn completed_args<'a>(
    referrer: &Referrer,
    context: ContextId,
    generics: &Generics,
    given: impl IntoIterator<Item = &'a GenericArgument>,
) -> std::result::Result<Vec<GenericArgument>, EncodeError> {
    completed_args_for(
        referrer,
        context,
        generics,
        given,
        &projection(parse_quote!(crate::__repeater), 0),
    )
}

/// Like [`completed_args()`], for another `projection`.
#[allow(dead_code)]
pub fn completed_args_for<'a>(
    referrer: &Referrer,
    context: ContextId,
    generics: &Generics,
    given: impl IntoIterator<Item = &'a GenericArgument>,
    projection: &Projection,
) -> std::result::Result<Vec<GenericArgument>, EncodeError> {
    use syn::visit_mut::VisitMut;
    let mut substitute = referrer.complete_args(context, given, projection)?;
    Ok(generics
        .params
        .iter()
        .map(|param| {
            let mut arg = own_name_arg(param);
            substitute.visit_generic_argument_mut(&mut arg);
            arg
        })
        .collect())
}

/// The `Substitute` for an impl of an item that declares `generics`, given the arguments `given`
/// (`Referrer::complete_args()`): the scope is `enter_generics()` of a Leaker that writes every
/// relative path as it is, so a default has no entry and is what it says.
#[allow(dead_code)]
pub fn substitute_for(
    generics: &Generics,
    given: &[GenericArgument],
) -> std::result::Result<Substitute, EncodeError> {
    let mut leaker = Leaker::with_rule(|_: &Assumption| true);
    let (context, ()) = leaker.enter_generics(generics, |_| ());
    let referrer = leaker.into_referrer().clean();
    referrer.complete_args(
        context,
        given,
        &projection(parse_quote!(crate::__repeater), 0),
    )
}

/// The arguments for the generics `generics` as an impl of an item that declares them has them:
/// `given` completed as [`substitute_for()`] does it, each parameter read back by writing its own
/// name through the `Substitute`.
#[allow(dead_code)]
pub fn complete_generics(
    generics: &Generics,
    given: &[GenericArgument],
) -> std::result::Result<Vec<GenericArgument>, EncodeError> {
    use syn::visit_mut::VisitMut;
    let mut substitute = substitute_for(generics, given)?;
    Ok(generics
        .params
        .iter()
        .map(|param| {
            let mut arg = own_name_arg(param);
            substitute.visit_generic_argument_mut(&mut arg);
            arg
        })
        .collect())
}

/// Writes what a site answers into the syntax of a copy (step 3 of the recipe of
/// `Referrer::visitor()`): one `substitute_args()` pass for each type, generic argument,
/// expression and lifetime that it visits (what a visited type holds is substituted with it, not
/// again). The first error is kept in `error`.
#[allow(dead_code)]
pub struct Written<F> {
    f: F,
    pub error: Option<EncodeError>,
}

#[allow(dead_code)]
impl<F: FnMut(&Ident) -> Option<GenericArgument>> Written<F> {
    pub fn new(f: F) -> Self {
        Written { f, error: None }
    }

    fn write(&mut self, arg: &mut GenericArgument) {
        if let Err(error) = substitute_args(std::iter::once(arg), &mut self.f) {
            self.error.get_or_insert(error);
        }
    }

    fn misfit(&mut self, arg: GenericArgument) {
        self.error
            .get_or_insert(EncodeError::UnexpectedArgument(Box::new(arg)));
    }

    /// Writes into the fields of `item` (its generics are the declaration of the copy), and returns
    /// it. Panics if a value does not fit.
    pub fn item(mut self, mut item: ItemStruct) -> ItemStruct {
        use syn::visit_mut::VisitMut;
        self.visit_fields_mut(&mut item.fields);
        if let Some(error) = self.error {
            panic!("{}", error);
        }
        item
    }
}

impl<F: FnMut(&Ident) -> Option<GenericArgument>> syn::visit_mut::VisitMut for Written<F> {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        let mut arg = GenericArgument::Type(ty.clone());
        self.write(&mut arg);
        match arg {
            GenericArgument::Type(written) => *ty = written,
            other => self.misfit(other),
        }
    }

    // A bare const parameter is parsed as a type argument (`N` in `Foo<N>`), and becomes a const.
    fn visit_generic_argument_mut(&mut self, arg: &mut GenericArgument) {
        self.write(arg)
    }

    fn visit_lifetime_mut(&mut self, lifetime: &mut Lifetime) {
        let mut arg = GenericArgument::Lifetime(lifetime.clone());
        self.write(&mut arg);
        match arg {
            GenericArgument::Lifetime(written) => *lifetime = written,
            other => self.misfit(other),
        }
    }
}

/// The context id with the number `n`.
#[allow(dead_code)]
pub fn id(n: usize) -> ContextId {
    parse_str(&n.to_string()).unwrap()
}

/// The context ids that a Referrer writes in its serialized form ([`serialized_ids()`]).
#[allow(dead_code)]
pub struct SerializedIds {
    /// The contexts that the tokens declare, in the order of their first group.
    pub declared: Vec<ContextId>,
    /// The context of each entry, by index.
    pub entries: Vec<ContextId>,
}

/// Reads the context ids from `referrer.to_token_stream()`, as `Parse for Referrer` reads them.
///
/// The form is the format tag, the groups of parts (`[ .. ]`) if there are any, the number of groups
/// if there is more than one, and then the groups in the order of the entries. A group is `[# id]`,
/// then, if the context is not declared yet, its declaration (the items `<generics> where .. ;` or
/// `declared <params> where .. ;`, then `Self .. ;` and `type G .. ;`, in this order, each ending
/// with a `;` at the top level of the tokens), then the entries `( Type, .. )`. A group with no
/// `# id` is for the id after that of the group before. A declared context has a group of entries
/// only. The errors (`@ [..]`) may follow. It panics with the tokens for any other shape.
#[allow(dead_code)]
pub fn serialized_ids(referrer: &Referrer) -> SerializedIds {
    let tokens = template_quote::ToTokens::to_token_stream(referrer);
    let read = read_serialized_ids(tokens.clone()).unwrap_or_else(|error| {
        panic!(
            "the reader of the serialized form does not know this shape ({}): {}",
            error, tokens
        )
    });
    assert_eq!(
        read.entries.len(),
        referrer.iter().count(),
        "the number of entries that the serialized form has: {}",
        tokens
    );
    read
}

/// The reader of [`serialized_ids()`], on tokens: it fails for a shape it does not know, and for
/// tokens after the groups.
#[allow(dead_code)]
pub fn read_serialized_ids(tokens: TokenStream) -> syn::Result<SerializedIds> {
    parse_serialized_ids.parse2(tokens)
}

fn parse_serialized_ids(input: ParseStream) -> syn::Result<SerializedIds> {
    let tag: LitStr = input.parse()?;
    let expected = format_tag();
    if tag.value() != expected {
        return Err(Error::new(
            tag.span(),
            format!("the tag is not `{}`", expected),
        ));
    }
    if input.peek(token::Bracket) {
        let parts: parse::ParseBuffer<'_>;
        bracketed!(parts in input);
        parts.parse::<TokenStream>()?;
    }
    let n_groups = if input.peek(LitInt) {
        input.parse::<LitInt>()?.base10_parse::<usize>()?
    } else {
        1
    };
    let mut declared: Vec<ContextId> = Vec::new();
    let mut entries = Vec::new();
    let mut next = 0;
    for _ in 0..n_groups {
        let context = if input.peek(Token![#]) {
            input.parse::<Token![#]>()?;
            input.parse::<ContextId>()?
        } else {
            id(next)
        };
        next = context.index() + 1;
        if declared.contains(&context) {
            // Another group of a declared context: its entries only.
            if !input.peek(token::Paren) {
                return Err(input.error("expected the entries of a declared context"));
            }
        } else {
            declared.push(context);
            // The declaration: items that end with `;`, in the order of the stages 0 to 3. Only
            // generics (0) or the generics as declared (1), not both.
            let mut stage = 0;
            while !input.peek(token::Paren) {
                let at = if input.peek(Token![<]) || input.peek(Token![where]) {
                    0
                } else if input
                    .cursor()
                    .ident()
                    .map_or(false, |(word, _)| word == "declared")
                {
                    1
                } else if input.peek(Token![Self]) {
                    2
                } else if input.peek(Token![type]) {
                    3
                } else {
                    return Err(input.error("expected an item of a declaration or the entries"));
                };
                if at < stage {
                    return Err(input.error("an item of a declaration out of its place"));
                }
                stage = match at {
                    0 | 1 => 2,
                    _ => at,
                };
                loop {
                    let token: TokenTree = input.parse()?;
                    if matches!(&token, TokenTree::Punct(punct) if punct.as_char() == ';') {
                        break;
                    }
                }
            }
        }
        let content: parse::ParseBuffer<'_>;
        parenthesized!(content in input);
        let group = punctuated::Punctuated::<Type, Token![,]>::parse_terminated(&content)?;
        entries.extend(group.iter().map(|_| context));
    }
    if input.peek(Token![@]) {
        input.parse::<Token![@]>()?;
        let errors: parse::ParseBuffer<'_>;
        bracketed!(errors in input);
        errors.parse::<TokenStream>()?;
    }
    Ok(SerializedIds { declared, entries })
}

/// The ids of the contexts of the Referrer, in ascending order: those that its serialized form
/// declares ([`serialized_ids()`]), also those with no entry.
#[allow(dead_code)]
pub fn context_ids(referrer: &Referrer) -> Vec<ContextId> {
    let mut ids = serialized_ids(referrer).declared;
    ids.sort();
    ids
}

/// The id of the context of the `ix`-th entry, as the serialized form of the Referrer says
/// ([`serialized_ids()`]). `Referrer::iter()` gives the context, not its id.
#[allow(dead_code)]
pub fn entry_id(referrer: &Referrer, ix: usize) -> ContextId {
    match serialized_ids(referrer).entries.get(ix) {
        Some(context) => *context,
        None => panic!("no such entry: {}", ix),
    }
}

/// Analyzes `item` with the `intern_*` of its kind (a struct, an enum, a union, a trait or an
/// impl). A `mod` stands for the items it holds, nested in a scope of no generics: each has its
/// own `Self`. Panics for another item.
#[allow(dead_code)]
pub fn intern_item<A: Allow>(leaker: &mut Leaker<A>, item: &Item) -> ContextId {
    match item {
        Item::Struct(item) => leaker.intern_struct(item),
        Item::Enum(item) => leaker.intern_enum(item),
        Item::Union(item) => leaker.intern_union(item),
        Item::Trait(item) => leaker.intern_trait(item),
        Item::Impl(item) => leaker.intern_impl(item),
        Item::Mod(item) => {
            leaker
                .enter_generics(&Generics::default(), |view| {
                    for item in &item.content.as_ref().expect("a mod with items").1 {
                        view.visit_item(item);
                    }
                })
                .0
        }
        _ => panic!("unsupported item"),
    }
}

/// The word that names the variant of an assumption.
#[allow(dead_code)]
pub fn assumption_kind(assumption: &Assumption) -> &'static str {
    match assumption {
        Assumption::Resolves(_) => "resolves",
        Assumption::IsType(_) => "is_type",
        Assumption::ProjectionResolves(_) => "projection",
        Assumption::SameTokens(_) => "tokens",
        Assumption::NoLifetimes(_) => "no_lifetimes",
        other => panic!("{:?}", other),
    }
}

/// An assumption as `kind(tokens)`.
#[allow(dead_code)]
pub fn kinded(assumption: &Assumption) -> String {
    format!("{}({})", assumption_kind(assumption), s(assumption))
}

/// What an error says: the headline, the tokens, the notes and the help.
#[allow(dead_code)]
#[derive(Debug, PartialEq, Eq)]
pub struct Shown {
    pub message: String,
    pub tokens: String,
    pub notes: Vec<String>,
    pub help: String,
}

#[allow(dead_code)]
impl Shown {
    pub fn new(message: &str, tokens: &str, notes: &[&str], help: &str) -> Self {
        Self {
            message: message.to_string(),
            tokens: tokens.to_string(),
            notes: notes.iter().map(|note| note.to_string()).collect(),
            help: help.to_string(),
        }
    }
}

/// What each of the errors says: the headline, the tokens, the notes and the help.
#[allow(dead_code)]
pub fn shown(err: &[ErrorItem]) -> Vec<Shown> {
    err.iter()
        .map(|item| Shown {
            message: item.message.clone(),
            tokens: s(&item.syntax),
            notes: item.notes.iter().map(|(_, note)| note.clone()).collect(),
            help: item
                .help_text()
                .expect("every error has a help")
                .to_string(),
        })
        .collect()
}

/// Interns the items `items` of a trait `Tr` with the generics `generics` (e.g. `fn f(&self) ->
/// Rel<Self>;`). The errors are those of `Leaker::into_referrer()`.
#[allow(dead_code)]
pub fn intern_fns<A: Allow>(
    leaker: &mut Leaker<A>,
    generics: &Generics,
    items: TokenStream,
) -> ContextId {
    let where_clause = &generics.where_clause;
    let item: ItemTrait = parse_quote!(trait Tr #generics #where_clause { #items });
    leaker.intern_trait(&item)
}

/// Analyzes the types of the function `sig`, which is itself the analyzed item, in a scope that
/// declares its generics: its inputs, its output and its where clause (see `View`). The function
/// has no receiver.
#[allow(dead_code)]
pub fn visit_function<A: Allow>(view: &mut View<'_, '_, A>, sig: &Signature) {
    for input in &sig.inputs {
        if let FnArg::Typed(arg) = input {
            view.visit_type(&arg.ty);
        }
    }
    if let ReturnType::Type(_, ty) = &sig.output {
        view.visit_type(ty);
    }
    if let Some(where_clause) = &sig.generics.where_clause {
        view.visit_where_clause(where_clause);
    }
}

/// Checks `ty` in a scope that declares the generics `generics` and nothing else (see
/// `View::check()`). `Self` has no meaning there.
#[allow(dead_code)]
pub fn check_in<A: Allow>(leaker: &mut Leaker<A>, ty: &Type, generics: &Generics) -> CheckResult {
    leaker.enter_generics(generics, |view| view.check(ty)).1
}

/// The path of an `Assumption::Resolves` without generic arguments, as the analysis asks about
/// one.
#[allow(dead_code)]
pub fn bare_path(assumption: &Assumption) -> Option<&Path> {
    match assumption {
        Assumption::Resolves(path) if path.segments.iter().all(|seg| seg.arguments.is_none()) => {
            Some(path)
        }
        _ => None,
    }
}

/// The rule that vouches for the paths that start with `prefix`: an `Assumption::Resolves` of a
/// path without generic arguments, as the analysis asks about one (`Assumption::starts_with()`).
#[allow(dead_code)]
pub fn starts_with(prefix: Path) -> impl Fn(&Assumption) -> bool + Clone {
    move |assumption: &Assumption| {
        bare_path(assumption).is_some() && assumption.starts_with(&prefix)
    }
}

/// Analyzes the trait `item` with `config`; `check_values` reads the values too.
#[allow(dead_code)]
pub fn analyze_trait<A: Allow>(item: &ItemTrait, config: A, check_values: bool) -> Referrer {
    let mut leaker = Leaker::with_rule(config);
    leaker.check_values = check_values;
    leaker.check_bodies = check_values;
    leaker.intern_trait(item);
    leaker.into_referrer()
}

/// Analyzes the trait `item` with `config`.
#[allow(dead_code)]
pub fn analyze<A: Allow>(item: &ItemTrait, config: A) -> Referrer {
    analyze_trait(item, config, false)
}

/// [`analyze()`] with `check_values`: the values are read too.
#[allow(dead_code)]
pub fn analyze_values<A: Allow>(item: &ItemTrait, config: A) -> Referrer {
    analyze_trait(item, config, true)
}

/// The syntax of the errors of the Referrer, as text.
#[allow(dead_code)]
pub fn syntax_of(result: &Referrer) -> Vec<String> {
    syntax_texts(result.errors())
}

/// The assumptions of the errors of `errors` whose syntax has the tokens of `syntax`: a rule that
/// vouches for them drops those errors. None if there is no such error: a rule that changes
/// nothing.
#[allow(dead_code)]
pub fn assumptions_accepting(errors: &[ErrorItem], syntax: &impl ToTokens) -> Vec<Assumption> {
    errors
        .iter()
        .filter(|error| same_syntax(&error.syntax, syntax))
        .flat_map(|error| error.assumptions.iter().cloned())
        .collect()
}

/// Returns `true` if `a` and `b` have the same tokens, apart from spans and spacing (as two
/// `Assumption::SameTokens` are compared).
#[allow(dead_code)]
pub fn same_syntax(a: &impl ToTokens, b: &impl ToTokens) -> bool {
    Assumption::SameTokens(a.to_token_stream()) == Assumption::SameTokens(b.to_token_stream())
}

/// The rule that vouches for the assumptions of the errors of `errors` whose syntax is `syntax`
/// (`assumptions_accepting()`, [`vouching()`]).
#[allow(dead_code)]
pub fn accepting(
    errors: &[ErrorItem],
    syntax: &impl ToTokens,
) -> impl Fn(&Assumption) -> bool + Clone {
    let matching: Vec<ErrorItem> = errors
        .iter()
        .filter(|error| same_syntax(&error.syntax, syntax))
        .cloned()
        .collect();
    vouching(&matching)
}

/// `referrer.accept_syntax(&syntax)`: `referrer.assume(accepting(referrer.errors(), &syntax))`.
#[allow(dead_code)]
pub trait AcceptSyntax {
    fn accept_syntax(self, syntax: &impl ToTokens) -> Self;
}

impl AcceptSyntax for Referrer {
    fn accept_syntax(self, syntax: &impl ToTokens) -> Self {
        let rule = accepting(self.errors(), syntax);
        self.assume(rule)
    }
}

/// F128: the error of a `Self` whose host adds a lifetime to a signature whose output takes the one
/// that a path hides (syntax `Self`, no assumption but `NoLifetimes`, not `BoundCycle`). No rule
/// drops it if it has no assumption, and `finish()` reports it only where a visitor wrote a host
/// there and could not name the lifetime, or named it assuming a path in the output hides none.
#[allow(dead_code)]
pub fn written_by_host(error: &ErrorItem) -> bool {
    (error.assumptions.iter()).all(|assumption| matches!(assumption, Assumption::NoLifetimes(_)))
        && error.reason != type_leak::Reason::BoundCycle
        && s(&error.syntax) == "Self"
}

/// Panics if an error of `referrer` has no assumption but F128's ([`written_by_host()`]): no rule
/// drops it, and only a change of the item clears it. An item analyzed whole gives none (F127).
#[allow(dead_code)]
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

/// Assumes every error that remains, until none does but F128's, and returns how many rounds it
/// took: each by its assumptions ([`vouching()`]). The errors are a flat list, so one round is
/// enough. Panics for another error without an assumption ([`assert_assumptions()`]).
#[allow(dead_code)]
#[track_caller]
pub fn assume_every_cause(mut referrer: Referrer) -> (Referrer, usize) {
    let mut rounds = 0;
    assert_assumptions(&referrer);
    while !referrer.errors().iter().all(written_by_host) {
        let each: Vec<ErrorItem> = referrer.errors().to_vec();
        for error in each {
            referrer = referrer.assume(vouching(std::slice::from_ref(&error)));
        }
        rounds += 1;
    }
    (referrer, rounds)
}

/// The rule that vouches for exactly the assumptions of `errors`, and for nothing else.
#[allow(dead_code)]
pub fn vouching(errors: &[ErrorItem]) -> impl Fn(&Assumption) -> bool + Clone {
    let known: Vec<Assumption> = (errors.iter())
        .flat_map(|error| error.assumptions.iter().cloned())
        .collect();
    move |assumption: &Assumption| known.contains(assumption)
}

/// `referrer.recovered()`: the Referrer after `assume()` of exactly the assumptions of its errors
/// ([`vouching()`]): the part of each is copied as written, and an entry whose paths are all
/// vouched goes. An error that no rule drops (it has no assumption) is a panic
/// ([`assert_assumptions()`]), and so is an error left.
#[allow(dead_code)]
pub trait Recovered {
    fn recovered(self) -> Referrer;
}

impl Recovered for Referrer {
    #[track_caller]
    fn recovered(self) -> Referrer {
        assert_assumptions(&self);
        let rule = vouching(self.errors());
        let referrer = self.assume(rule);
        if !referrer.errors().iter().all(written_by_host) {
            panic!("errors left: {}", messages(referrer.errors()));
        }
        referrer
    }
}

/// `referrer.kept()`: the Referrer with its errors, which [`Recovered`] must drop all. It assumes
/// nothing, so every entry stays, and the copy writes the part of each error as written. A test
/// that visits it ends with `let _ = referrer.finish();`.
#[allow(dead_code)]
pub trait Kept {
    fn kept(self) -> Referrer;
}

impl Kept for Referrer {
    #[track_caller]
    fn kept(self) -> Referrer {
        let _ = self.clone().recovered();
        self
    }
}

/// `referrer.finished()`: the Referrer if no error remains, else the errors (`finish()`), as the
/// tests that read the Referrer after a check of its errors rely on.
#[allow(dead_code)]
pub trait Finished {
    fn finished(self) -> std::result::Result<Referrer, ReferrerError>;
}

impl Finished for Referrer {
    fn finished(self) -> std::result::Result<Referrer, ReferrerError> {
        self.clone().finish().map(|()| self)
    }
}

/// `referrer.clean()`: the Referrer, which must have no error (`finish()` is `Ok`), as the tests
/// that read its entries rely on.
#[allow(dead_code)]
pub trait Clean {
    fn clean(self) -> Referrer;
}

impl Clean for Referrer {
    #[track_caller]
    fn clean(self) -> Referrer {
        if let Err(errors) = self.clone().finish() {
            panic!("errors: {}", messages(&errors));
        }
        self
    }
}

/// One of the rules that a config and `assume()` can be given, so that a test can give the same rule
/// to either.
#[allow(dead_code)]
#[derive(Clone)]
pub enum Rule {
    /// The assumptions that accept the errors of a syntax (`assumptions_accepting()`).
    Assumptions(Vec<Assumption>),
    Path(Path),
    Primitive,
    Prelude,
    StdCrates,
    Crate,
}

impl Allow for Rule {
    fn allow(&self, assumption: &Assumption) -> bool {
        match self {
            Rule::Assumptions(allowed) => allowed.contains(assumption),
            Rule::Path(prefix) => starts_with(prefix.clone())(assumption),
            Rule::Primitive => Rules::new().primitive().allow(assumption),
            Rule::Prelude => Rules::new().prelude().allow(assumption),
            Rule::StdCrates => Rules::new().std_crates().allow(assumption),
            Rule::Crate => Rules::new().crate_paths().allow(assumption),
        }
    }
}

#[allow(dead_code)]
impl Rule {
    /// Analyzes the trait `item` with `config` and the rule given to the config: it is applied
    /// during the analysis. `check_values` reads the values too.
    pub fn analyze_with<A: Allow>(
        &self,
        item: &ItemTrait,
        config: A,
        check_values: bool,
    ) -> Referrer {
        analyze_trait(item, (config, self.clone()), check_values)
    }

    /// Gives the rule to the Referrer: it is applied after the analysis.
    pub fn on_referrer(&self, referrer: Referrer) -> Referrer {
        referrer.assume(self.clone())
    }
}

// ── The relative paths that a copy writes as written ──

/// The name that stands for an entry in the copy of [`path_problems()`].
const ENTRY_NAME: &str = "__TlEntry";

/// The text of `path` without arguments (`a::B`), the way an error lists a relative path.
#[allow(dead_code)]
pub fn path_name(path: &Path) -> String {
    path.segments
        .iter()
        .map(|seg| unraw(&seg.ident))
        .collect::<Vec<_>>()
        .join("::")
}

/// The name of `ident` without `r#`.
fn unraw(ident: &Ident) -> String {
    ident.to_string().trim_start_matches("r#").to_string()
}

fn unraw_segment(seg: &PathSegment) -> String {
    unraw(&seg.ident)
}

/// The names of the generics of an item, and `Self`: a path that starts with one is no relative
/// path.
#[derive(Default)]
struct DeclaredNames(BTreeSet<String>);

impl<'ast> syn::visit::Visit<'ast> for DeclaredNames {
    fn visit_generic_param(&mut self, param: &'ast GenericParam) {
        match param {
            GenericParam::Type(param) => self.0.insert(unraw(&param.ident)),
            GenericParam::Const(param) => self.0.insert(unraw(&param.ident)),
            GenericParam::Lifetime(_) => false,
        };
        syn::visit::visit_generic_param(self, param)
    }

    // What a value in a type declares: bindings and items of its blocks.
    fn visit_pat_ident(&mut self, pat: &'ast PatIdent) {
        self.0.insert(unraw(&pat.ident));
        syn::visit::visit_pat_ident(self, pat)
    }

    fn visit_item_fn(&mut self, item: &'ast ItemFn) {
        self.0.insert(unraw(&item.sig.ident));
        syn::visit::visit_item_fn(self, item)
    }

    fn visit_item_const(&mut self, item: &'ast ItemConst) {
        self.0.insert(unraw(&item.ident));
        syn::visit::visit_item_const(self, item)
    }
}

/// The relative paths that a copy writes (not those of an attribute, a body or a value, and not a
/// generic of the item), by name, in order, each once.
struct WrittenPaths<'a> {
    declared: &'a BTreeSet<String>,
    found: Vec<String>,
    /// The paths of the attributes (and of the traits of a derive): the Leaker reads those in a
    /// block of a type.
    attributes: Vec<String>,
}

impl WrittenPaths<'_> {
    fn note(&mut self, path: &Path) {
        let first = path.segments.first().map(unraw_segment);
        let last = path.segments.last().map(unraw_segment);
        let skipped = last.map_or(false, |last| {
            last.ends_with("_proj") || last == "macro_rules"
        });
        let first = match first {
            Some(first) if path.leading_colon.is_none() => first,
            _ => return,
        };
        if skipped || first == ENTRY_NAME || first == "Self" || self.declared.contains(&first) {
            return;
        }
        let name = path_name(path);
        if !self.found.contains(&name) {
            self.found.push(name);
        }
    }
}

impl<'ast> syn::visit::Visit<'ast> for WrittenPaths<'_> {
    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        self.attributes.push(path_name(attr.path()));
        if attr.path().is_ident("derive") {
            let _ = attr.parse_nested_meta(|meta| {
                self.attributes.push(path_name(&meta.path));
                Ok(())
            });
        }
    }

    fn visit_visibility(&mut self, _: &'ast Visibility) {}

    // The root of a `use` is read like a path.
    fn visit_item_use(&mut self, item: &'ast ItemUse) {
        fn roots(tree: &UseTree, out: &mut Vec<String>) {
            match tree {
                UseTree::Path(path) => out.push(unraw(&path.ident)),
                UseTree::Name(name) => out.push(unraw(&name.ident)),
                UseTree::Rename(rename) => out.push(unraw(&rename.ident)),
                UseTree::Group(group) => group.items.iter().for_each(|tree| roots(tree, out)),
                UseTree::Glob(_) => (),
            }
        }
        if item.leading_colon.is_none() {
            let mut names = Vec::new();
            roots(&item.tree, &mut names);
            for name in names {
                if !self.declared.contains(&name) && !self.found.contains(&name) {
                    self.found.push(name);
                }
            }
        }
    }

    fn visit_item_macro(&mut self, _: &'ast ItemMacro) {}

    fn visit_impl_item_macro(&mut self, _: &'ast ImplItemMacro) {}

    fn visit_trait_item_macro(&mut self, _: &'ast TraitItemMacro) {}

    fn visit_expr_path(&mut self, expr: &'ast ExprPath) {
        match &expr.qself {
            None => syn::visit::visit_expr_path(self, expr),
            Some(qself) => self.visit_qualified(qself, &expr.path),
        }
    }

    // The bodies and the values of an item are not read (`check_values` and `check_bodies` are off).
    fn visit_impl_item_fn(&mut self, item: &'ast ImplItemFn) {
        self.visit_signature(&item.sig)
    }

    fn visit_trait_item_fn(&mut self, item: &'ast TraitItemFn) {
        self.visit_signature(&item.sig)
    }

    fn visit_impl_item_const(&mut self, item: &'ast ImplItemConst) {
        self.visit_type(&item.ty)
    }

    fn visit_trait_item_const(&mut self, item: &'ast TraitItemConst) {
        self.visit_type(&item.ty)
    }

    fn visit_path(&mut self, path: &'ast Path) {
        self.note(path);
        syn::visit::visit_path(self, path)
    }

    fn visit_type_path(&mut self, ty: &'ast TypePath) {
        match &ty.qself {
            None => syn::visit::visit_type_path(self, ty),
            Some(qself) => self.visit_qualified(qself, &ty.path),
        }
    }
}

impl WrittenPaths<'_> {
    /// `<T as Tr>::A`: the trait is the first segments of `path`; the rest is an associated name.
    fn visit_qualified(&mut self, qself: &QSelf, path: &Path) {
        use syn::visit::Visit;
        let mut trait_ = path.clone();
        let rest: Vec<_> = path.segments.iter().skip(qself.position).cloned().collect();
        trait_.segments = path.segments.iter().take(qself.position).cloned().collect();
        if qself.position > 0 {
            self.note(&trait_);
        }
        self.visit_type(&qself.ty);
        for seg in trait_.segments.iter().chain(rest.iter()) {
            self.visit_path_arguments(&seg.arguments);
        }
    }
}

/// A bare identifier that an entry stands for in the place of a generic argument of the copy of
/// [`path_problems()`], by the text of the entry.
struct LeakedAlone<'a> {
    entries: &'a [(usize, Type)],
    found: Vec<String>,
}

impl LeakedAlone<'_> {
    /// Visits the path of a trait without taking a bare argument of it for a problem: a trait bound
    /// leaks its bare identifiers alone (`Reason` docs of `Leaker`, "Bare identifiers and consts").
    fn visit_trait_path(&mut self, path: &Path) {
        use syn::visit::Visit;
        for seg in &path.segments {
            match &seg.arguments {
                PathArguments::AngleBracketed(args) => {
                    for arg in &args.args {
                        match arg {
                            GenericArgument::Type(Type::Path(TypePath { qself: None, path }))
                                if path.segments.len() == 1
                                    && path.segments[0].ident == ENTRY_NAME => {}
                            arg => self.visit_generic_argument(arg),
                        }
                    }
                }
                arguments => self.visit_path_arguments(arguments),
            }
        }
    }
}

impl<'ast> syn::visit::Visit<'ast> for LeakedAlone<'_> {
    fn visit_impl_item_fn(&mut self, item: &'ast ImplItemFn) {
        self.visit_signature(&item.sig)
    }

    fn visit_trait_item_fn(&mut self, item: &'ast TraitItemFn) {
        self.visit_signature(&item.sig)
    }

    fn visit_trait_bound(&mut self, bound: &'ast TraitBound) {
        self.visit_trait_path(&bound.path)
    }

    fn visit_item_impl(&mut self, item: &'ast ItemImpl) {
        self.visit_generics(&item.generics);
        if let Some((_, path, _)) = &item.trait_ {
            self.visit_trait_path(path);
        }
        self.visit_type(&item.self_ty);
        for member in &item.items {
            self.visit_impl_item(member);
        }
    }

    fn visit_generic_argument(&mut self, arg: &'ast GenericArgument) {
        if let GenericArgument::Type(Type::Path(TypePath { qself: None, path })) = arg {
            let last = path.segments.last().expect("a segment");
            if path.segments.len() == 1 && last.ident == ENTRY_NAME {
                let index = match &last.arguments {
                    PathArguments::AngleBracketed(args) => match args.args.first() {
                        Some(GenericArgument::Const(Expr::Lit(ExprLit {
                            lit: Lit::Int(index),
                            ..
                        }))) => index.base10_parse::<usize>().ok(),
                        _ => None,
                    },
                    _ => None,
                };
                let entry = self.entries.iter().find(|(ix, _)| Some(*ix) == index);
                if let Some((_, Type::Path(TypePath { qself: None, path }))) = entry {
                    if path.get_ident().is_some() {
                        self.found.push(s(path));
                    }
                }
            }
        }
        syn::visit::visit_generic_argument(self, arg)
    }
}

/// Checks the invariant of [`ErrorItem::assumptions`] on the copy of `item` that the Leaker with
/// `rule` gives: the relative paths that the copy writes as written, after every error is allowed
/// by its assumptions, and the paths that the errors assume resolve. Returns the problems, none if it holds:
/// - a relative path (one that `rule` does not allow, and no generic of the item) that the copy
///   writes outside an entry and that no error lists (`assume()` of the errors would not promise it
///   resolves);
/// - a path that an error lists and that the copy writes nowhere (it is leaked: the user's promise
///   covers a path that is no concern);
/// - errors that remain after the allowing.
///
/// The paths are compared by name, without arguments, so one entry and one written path of the
/// same name hide each other. Bodies and values are not read (`check_values` and `check_bodies`
/// are off), and a path that the item declares (a binding of a block) is no relative path.
#[allow(dead_code)]
pub fn path_problems<A: Allow + Clone>(rule: A, item: &Item) -> Vec<String> {
    check_paths(rule, item, false)
}

/// [`path_problems()`] and a third check: a bare identifier that an entry replaces as a generic
/// argument of a type, which the rule does not vouch to be a type (`Assumption::IsType`). It may be
/// a const, so its holder is written whole (see "Bare identifiers and consts" in `Leaker`).
#[allow(dead_code)]
pub fn strict_path_problems<A: Allow + Clone>(rule: A, item: &Item) -> Vec<String> {
    check_paths(rule, item, true)
}

fn check_paths<A: Allow + Clone>(rule: A, item: &Item, bare: bool) -> Vec<String> {
    use syn::visit::Visit;
    let mut leaker = Leaker::with_rule(rule.clone());
    let context = intern_item(&mut leaker, item);
    let result = leaker.into_referrer();
    let mut listed: Vec<String> = Vec::new();
    for path in result.errors().iter().flat_map(|error| &error.assumptions) {
        // An absolute path that an error lists is one that the rule does not allow (the type of a
        // const parameter without a slot): the copy writes it.
        let relative = |path: &&Path| path.leading_colon.is_none();
        if let Some(path) = path.path().filter(relative) {
            let name = path_name(path);
            if !listed.contains(&name) {
                listed.push(name);
            }
        }
    }
    let (allowed, _) = assume_every_cause(result);
    if let Err(errors) = allowed.clone().finish() {
        let left: Vec<ErrorItem> = errors.into_iter().filter(|e| !written_by_host(e)).collect();
        if !left.is_empty() {
            return vec![format!("errors left: {}", messages(&left))];
        }
    }
    let referrer = allowed;
    let mut copy = item.clone();
    let place = |_: Type, ix: EntryId, _: &Context| -> Type {
        let name = Ident::new(ENTRY_NAME, proc_macro2::Span::call_site());
        parse_quote!(#name<#ix>)
    };
    syn::visit_mut::VisitMut::visit_item_mut(&mut visitor(&referrer, context, place), &mut copy);
    let mut declared = DeclaredNames::default();
    declared.visit_item(item);
    let mut written = WrittenPaths {
        declared: &declared.0,
        found: Vec::new(),
        attributes: Vec::new(),
    };
    written.visit_item(&copy);
    let attributes = std::mem::take(&mut written.attributes);
    let free = |name: &str| -> bool {
        let path: Path = parse_str(name).unwrap();
        rule.allow(&Assumption::Resolves(path))
    };
    let written: Vec<String> = written
        .found
        .into_iter()
        .filter(|name| !free(name))
        .collect();
    let mut problems = Vec::new();
    let entries: Vec<(usize, Type)> = referrer
        .iter()
        .map(|(ix, ty, _)| (ix.index(), ty.clone()))
        .collect();
    let mut alone = LeakedAlone {
        entries: &entries,
        found: Vec::new(),
    };
    if bare {
        alone.visit_item(&copy);
    }
    for name in alone.found {
        let is_type = Assumption::IsType(parse_str(&name).unwrap());
        if !rule.allow(&is_type) {
            problems.push(format!("the bare identifier `{}` is leaked alone", name));
        }
    }
    for name in &written {
        if !listed.contains(name) {
            problems.push(format!(
                "`{}` is written as written, listed by no error",
                name
            ));
        }
    }
    for name in &listed {
        if !written.contains(name) && !attributes.contains(name) {
            problems.push(format!("`{}` is listed by an error, written nowhere", name));
        }
    }
    problems
}
