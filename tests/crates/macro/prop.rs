//! The proc macros of `tests/prop_cross_crate`: they leak random items of a generated crate (the
//! Leaker's) and rewrite copies of them in another generated crate (the Referrer's), where every
//! rewritten type is checked to be exactly the original one.
//!
//! In the Leaker's crate, `#[prop_leak(id = 17, ..)]` is put on a struct, an
//! enum, a union, a trait or an impl (analyzed by the matching `intern_*`). It emits
//!
//! - the item itself,
//! - the Repeater's implementation of each entry, next to the item,
//! - a witness `pub fn __tl_w_17_<j><generics>() -> PhantomData<*mut OriginalType>` for each type
//!   position `j` of the item (a field, a parameter, a return type, ...; the `*mut` makes the types
//!   invariant, so that a check compares them for equality and not as subtypes), and for the header
//!   of an impl of a trait (the self type, with the trait reference as a where predicate),
//! - the same signatures as the methods of a trait `__TlRev_17` (see [`reverse_impls()`]), and
//! - the exported `macro_rules! __tl_prop_17`, which carries the serialized `Referrer`, the
//!   `ContextId` and the item, and `__tl_report_17`, a report of the analysis.
//!
//! In the Referrer's crate, `leaker::__tl_prop_17!(path = ::leaker::m)` (`path` is the module that
//! contains the item) expands `__prop_apply!`, which rewrites a copy of the item with
//! `Referrer::visitor(context, ..)` and emits
//!
//! - the copy, for a struct, an enum and a union,
//! - an implementation of the trait for a host type, with the rewritten signatures, for a trait,
//! - `fn __tl_chk_17_<j><generics>() -> PhantomData<*mut RewrittenType> { path::__tl_w_17_<j>::<..>() }`
//!   for each type position, which compiles only if the rewritten type is exactly the original and
//!   the generics around it have at least the bounds of the original's,
//! - an impl of `__TlRev_17` for a type of the Referrer's crate with the copy's signatures as
//!   methods, which compiles only if the copy's bounds are no stronger than the original's.
//!
//! An impl is not emitted (the orphan rules), so only these checks compare it: its positions, and
//! its header (`header_position()`), unless rustc cannot normalize that (`header_cycles()`).
//!
//! The `Self` of a position is the type itself (a struct, an enum or a union), the self type (an
//! impl) or the host type (a trait).
//!
//! The copy replaces every entry through the Repeater, so the Leaker's crate has the impls of all.
//!
//! With `#[prop_leak_accept]` (`TYPE_LEAK_PROP_ACCEPT`, see `tests/prop_cross_crate/main.rs`), an item
//! that the Leaker rejects is emitted as an accepted item with the Referrer of `finish()` (the report
//! says `acc`, and has the errors) if `Referrer::assume()` of the assumptions of every error
//! drops every error. Its copy is made in
//! the Referrer's crate of the accepted items only (`accept` in the invocation, [`apply()`]), where
//! the parts that it keeps as written resolve.
//!
//! With `cut = true` in the attribute (`TYPE_LEAK_PROP_CUT`, see `tests/prop_cross_crate/main.rs`) the
//! copy is that of the item with the defaults of its parameters, the default bodies and values of
//! its trait items and the bodies and values of its impl items cut ([`crate::cut::cut_item()`]),
//! made by a Referrer that still has the errors of the whole item. The macro of the Referrer assumes
//! nothing: the errors that `finish()` reports after the copy decide which Referrer's crate takes the
//! item ([`cut_written()`], [`leak()`]).
//!
//! With `stages = true` in the attribute (`TYPE_LEAK_PROP_FEATURES=allow_stages`) the macro also
//! makes two copies of the item for each [`Rule`], which the Referrer's crates of `allow_stages`
//! build ([`rule_stage()`], [`stage_copy()`]): after the analysis without the rule, whose result is
//! given the rule (`Rules::prelude()`, ...) and then `allow()` of the assumptions of
//! the errors that remain, and after the analysis of a config that has the rule. When no error
//! remains after the rule, the copy is also made in a crate with none of the Leaker's names (the
//! invocation says `clean`). Their Repeater's impls have an `ID` of their own
//! ([`Args::repeater_id()`]).
//!
//! With `#[prop_leak_result]` the Leaker does not decide: an item with errors is emitted with its
//! `Referrer` with the errors (the entries, then the errors, as tokens). The Referrer's invocation says what
//! it allows (`allow(std_crates, trait Path, type Ty)`: `Rules::std_crates()`,
//! `allow(cause)`), [`apply()`] reports every error that remains with
//! `ErrorItem::emit()`, and copies the item with the recovered Referrer either way.

use proc_macro2::{Delimiter, Punct, Spacing, Span, TokenStream, TokenTree};
use std::collections::{HashMap, HashSet};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::repeater::{DigitProjection, DigitProjectionError, Projection};
use type_leak::*;

use crate::Finished;

/// Arguments of `#[prop_leak(..)]`.
#[derive(Clone)]
pub(crate) struct Args {
    /// The `ID` of the Repeater's `KEY`, the index of the item in the Leaker's crate.
    id: u64,
    /// Allow the names of the standard prelude (`Vec`, `Option`, `Clone`, ...).
    prelude: bool,
    /// Allowed crates (`::std`).
    allow: Vec<Path>,
    /// How the item is analyzed: `""` by the `intern_*` method of its kind, or by a scope (see
    /// [`analyze()`]): `"nested"`, `"generics"`, `"trait"` or `"impl"`.
    scope: String,
    /// The Leaker allows the primitive types (`Rules::primitive()`).
    primitive: bool,
    /// A trait (analyzed as the item itself, or of a scope `nested`): the Referrer's crate declares
    /// the rewritten trait too (`<Name>Copy`), not only an impl of the Leaker's trait for the host.
    /// Its parameter defaults are rewritten for a declaration, which cannot name the defaulted
    /// parameter itself (E0128): see [`rewrite_defaults()`].
    redeclare: bool,
    /// The Leaker reads the values and bodies of the item (`check_values` and `check_bodies`): the
    /// default of an associated const, the value of a const or static, the body of a function. A
    /// type in a type position of a value is an entry, and the copy replaces it. The witnesses
    /// compare the types of the signatures only; the copy of a value compiles in the Referrer's
    /// crate only if every type in it that the crate cannot name is replaced, and the tests compare
    /// what it computes.
    values: bool,
    /// The values of the item are checked as its signatures are (`TYPE_LEAK_PROP_FEATURES=values`): the
    /// types in the type positions of a body, a constant and a default are positions, with a witness
    /// ([`ValueTypes`]), and the host of a trait has the default bodies and values of the copy, not
    /// `unimplemented!()` and a value of the type of the constant.
    bodies: bool,
    /// `marker = "::path::Marker"`: no effect (it chose the self type of the impls,
    /// `ImplSelf::Marker`, which is gone: an entry that names no `Self` has an impl for `()`). It
    /// is still read, so that the attributes of the fixtures stay, and written back for the second
    /// pass of a stage.
    marker: Option<Type>,
    /// `TYPE_LEAK_PROP_FEATURES=allow_stages`: for each [`Rule`] the macro also tells how many errors
    /// remain with the rule given to the config and to the result, and makes a copy after each
    /// ([`rule_stage()`]).
    stages: bool,
    /// Not an argument of the attribute: set by [`leak()`] when the item has errors and is accepted
    /// with the recovered Referrer (`prop_leak_accept`, `TYPE_LEAK_PROP_ACCEPT`). The Referrer copies
    /// such an item in the crate of its own that `tests/prop_cross_crate` makes for them (`accept`,
    /// [`apply()`]), and in no other.
    accepted: bool,
    /// Not an argument of the attribute: `0`, or the number ([`Rule::number()`]) of the arguments of
    /// the copy that [`stage_copy()`] makes (`TYPE_LEAK_PROP_FEATURES=allow_stages`). Its Repeater's
    /// impls have another `ID` ([`Args::repeater_id()`]), so that they do not clash with those of the
    /// ordinary analysis and with each other.
    stage: u8,
    /// How the item is analyzed within its `scope` (`Via`): by other calls of the same API. The copy
    /// and the checks are those of the scope.
    via: String,
    /// `TYPE_LEAK_PROP_FAST`: the macro also analyzes the item with a raw attribute on it and on each
    /// member, which makes the scan of the Leaker decline every part, and compares everything it
    /// can see with the analysis of the item as written ([`fast_check()`]). Only for an item
    /// analyzed by its `intern_*` method (no `scope`, no `via`). Not written to the Referrer's
    /// macro: the copy is that of the item as written.
    fast: bool,
    /// The Leaker vouches that every bare name in generic arguments is a type
    /// (`Rules::bare_types()`), unless `bare_types = false`.
    bare_types: bool,
    /// A trait (not nested, not declared again): the host of the copy has a lifetime,
    /// `Host<'host>`, which the copy's impl declares, and the Visitor writes it for `Self`
    /// (`with_self()`).
    host_lifetime: bool,
    /// `TYPE_LEAK_PROP_CUT`: the copy is that of the item with what crate B's macro cuts taken out
    /// ([`crate::cut::cut_item()`]); the Leaker's analysis is that of the whole item, and the macro
    /// carries it with its errors. The copy is made in the Referrer's crate where the Leaker's names
    /// resolve only if `finish()` reports an error after the cut (see [`leak()`]).
    cut: bool,
}

impl Parse for Args {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut args = Args {
            id: 0,
            prelude: false,
            allow: Vec::new(),
            scope: String::new(),
            primitive: true,
            redeclare: false,
            marker: None,
            values: false,
            bodies: false,
            stages: false,
            accepted: false,
            stage: 0,
            via: String::new(),
            fast: false,
            cut: false,
            bare_types: true,
            host_lifetime: false,
        };
        for kv in Punctuated::<MetaNameValue, Token![,]>::parse_terminated(input)? {
            let key = kv
                .path
                .get_ident()
                .map(|i| i.to_string())
                .unwrap_or_default();
            let lit = match &kv.value {
                Expr::Lit(ExprLit { lit, .. }) => lit.clone(),
                other => return Err(Error::new(other.span(), "expected a literal")),
            };
            match (key.as_str(), lit) {
                ("id", Lit::Int(i)) => args.id = i.base10_parse()?,
                ("prelude", Lit::Bool(b)) => args.prelude = b.value,
                ("scope", Lit::Str(s)) => args.scope = s.value(),
                ("primitive", Lit::Bool(b)) => args.primitive = b.value,
                ("redeclare", Lit::Bool(b)) => args.redeclare = b.value,
                ("marker", Lit::Str(s)) => args.marker = Some(s.parse()?),
                ("values", Lit::Bool(b)) => args.values = b.value,
                ("bodies", Lit::Bool(b)) => args.bodies = b.value,
                ("stages", Lit::Bool(b)) => args.stages = b.value,
                ("accepted", Lit::Bool(b)) => args.accepted = b.value,
                ("stage", Lit::Int(i)) => args.stage = i.base10_parse()?,
                ("via", Lit::Str(s)) => args.via = s.value(),
                ("fast", Lit::Bool(b)) => args.fast = b.value,
                ("cut", Lit::Bool(b)) => args.cut = b.value,
                ("bare_types", Lit::Bool(b)) => args.bare_types = b.value,
                ("host_lifetime", Lit::Bool(b)) => args.host_lifetime = b.value,
                ("allow", Lit::Str(s)) => {
                    for path in s.value().split(',').filter(|p| !p.trim().is_empty()) {
                        args.allow.push(parse_str(path.trim())?);
                    }
                }
                _ => return Err(Error::new(kv.path.span(), "unknown argument")),
            }
        }
        Ok(args)
    }
}

impl Args {
    fn tokens(&self) -> TokenStream {
        let (id, prelude) = (self.id, self.prelude);
        let primitive = self.primitive;
        let (redeclare, values) = (self.redeclare, self.values);
        let bodies = self.bodies;
        let accepted = self.accepted;
        let (stages, stage) = (self.stages, self.stage);
        let via = &self.via;
        let cut = self.cut;
        let (bare_types, host_lifetime) = (self.bare_types, self.host_lifetime);
        let marker = self.marker.as_ref().map(|marker| {
            let marker = quote!(#marker).to_string().replace(' ', "");
            quote!(marker = #marker,)
        });
        let scope = &self.scope;
        let allow = self
            .allow
            .iter()
            .map(|p| quote!(#p).to_string().replace(' ', ""))
            .collect::<Vec<_>>()
            .join(",");
        quote!(id = #id, prelude = #prelude, scope = #scope, allow = #allow, #marker primitive = #primitive, redeclare = #redeclare, values = #values, bodies = #bodies, stages = #stages, accepted = #accepted, stage = #stage, via = #via, cut = #cut, bare_types = #bare_types, host_lifetime = #host_lifetime)
    }

    /// The item is nested in `enter_generics` and has a `Self` of its own: the copy is wrapped in a
    /// module for the visitor, and the entries that name its `Self` are finished ([`Finish`]). Not
    /// with `via = "nested"`, which analyzes the type by `View::enter_type`: the copy is that of a
    /// type analyzed by itself.
    fn nested(&self) -> bool {
        self.scope == "nested" && self.via != "nested"
    }

    /// The `ID` of the Repeater's impls of the entries: the item's, and for the copy of
    /// `allow_stages` the item's with a number of the rule and the side in the bits that no item
    /// has.
    fn repeater_id(&self) -> u64 {
        self.id | (u64::from(self.stage) << 40)
    }
}

/// Which analysis a copy of `TYPE_LEAK_PROP_FEATURES=allow_stages` is made after: the impls of its
/// entries and those of the ordinary analysis of the same item are written next to each other in
/// the Leaker's crate, each with an `ID` of their own.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    /// The analysis without the rule, whose result is given the rule (`Referrer::assume()`).
    Result,
    /// The analysis of a config that has the rule (`Rules`). Its copy is what the
    /// copy of `Result` is compared with: if the one that fails is only `Result`'s, the rule after
    /// the analysis is what makes it fail.
    Config,
}

impl Side {
    fn index(self) -> u8 {
        match self {
            Side::Result => 0,
            Side::Config => 1,
        }
    }

    fn word(self) -> &'static str {
        match self {
            Side::Result => "res",
            Side::Config => "cfg",
        }
    }
}

/// An `allow*()` rule that `TYPE_LEAK_PROP_FEATURES=allow_stages` gives to the config and to the
/// result of the analysis without it.
///
/// The path rules judge an analysis made without them, so the result can leave other errors and
/// entries than the config (`tests/allow/allow_stages.rs`).
#[derive(Clone, Copy, PartialEq)]
enum Rule {
    /// `Rules::prelude()`: for every item, with the analysis not allowing the prelude.
    Prelude,
    /// `Rules::crate_paths()`.
    Crate,
    /// `Rules::or_if(super::base)`: the module `base` as the modules at depth 1 (`m0`, `mm0`) name it.
    /// The paths of the deeper ones (`super::super::base`) are other paths.
    Path,
    /// `Rules::std_crates()`.
    StdCrates,
}

impl Rule {
    const ALL: [Rule; 4] = [Rule::Prelude, Rule::Crate, Rule::Path, Rule::StdCrates];

    fn index(self) -> u8 {
        Rule::ALL.iter().position(|rule| *rule == self).unwrap() as u8
    }

    fn name(self) -> &'static str {
        match self {
            Rule::Prelude => "prelude",
            Rule::Crate => "crate",
            Rule::Path => "path",
            Rule::StdCrates => "std",
        }
    }

    /// The number in the `ID` of the Repeater's impls of a copy ([`Args::repeater_id()`]).
    fn number(self, side: Side) -> u8 {
        1 + self.index() * 2 + side.index()
    }

    /// The names of the macro of the Referrer's crates of the copies of the rule on a side, and of
    /// its report: `__tl_st_<rule>_<res|cfg>_<id>!` (`gen::Case::stages`).
    fn names(self, side: Side, id: u64) -> (Ident, Ident) {
        let word = format!("{}_{}", self.name(), side.word());
        (
            ident(&format!("__tl_st_{}_{}", word, id)),
            ident(&format!("__tl_st_{}_report_{}", word, id)),
        )
    }

    fn stages_name(self, id: u64) -> Ident {
        ident(&format!("__tl_stages_{}_{}", self.name(), id))
    }

    fn on_result(self, result: Referrer) -> Referrer {
        match self {
            Rule::Prelude => result.assume(Rules::new().prelude()),
            Rule::Crate => result.assume(Rules::new().crate_paths()),
            Rule::Path => result.assume(crate::starts_with_any(vec![base_path()])),
            Rule::StdCrates => result.assume(Rules::new().std_crates()),
        }
    }
}

/// The path that [`Rule::Path`] allows: the module `base`, as the modules at depth 1 name it.
fn base_path() -> Path {
    parse_quote!(super::base)
}

/// `std`, `core` or `alloc` as a relative path (`Rules::std_crates()`).
fn is_std_crate(path: &Path) -> bool {
    path.leading_colon.is_none()
        && path.segments.len() == 1
        && ["std", "core", "alloc"]
            .iter()
            .any(|name| path.is_ident(name))
}

fn kind_name(item: &Item) -> &'static str {
    match item {
        Item::Struct(_) => "struct",
        Item::Enum(_) => "enum",
        Item::Union(_) => "union",
        Item::Trait(_) => "trait",
        Item::Impl(i) if i.trait_.is_some() => "impl-trait",
        Item::Impl(_) => "impl-inherent",
        _ => "other",
    }
}

fn ident(name: &str) -> Ident {
    Ident::new(name, Span::call_site())
}

/// Analyzes `item` like a macro of a downstream crate would.
///
/// By the `intern_*` method of its kind, or, with `scope`, through the scopes and the `View` that
/// a macro with other needs uses:
///
/// - `nested`: a struct, an enum, a union or a trait, as a nested item of
///   `enter_generics(&Generics::default(), ..)` (`View::visit_item()`). Its context is the
///   scope's, its generics are local, and it has a `Self` of its own, whose entries the copy's
///   visitor writes with `Self` (`Finish` writes them for the Leaker's type).
/// - `generics`: a struct, an enum or a union with no `Self`, in `enter_generics(..)`.
/// - `trait`: a trait without a generic associated type, in `enter_trait(..)`.
/// - `impl`: an impl in `enter_impl(.., None, ..)`, where only the arguments of the trait are
///   visited (the shape of a macro that resolves the trait by its name, so it gives none). The
///   generics and the items of the impl are not analyzed, and not compared.
///
/// `via` (`Args::via`) analyzes the item within its scope by other calls of the same API; the
/// analysis must be that of the plain scope ([`leak()`] compares them). `"view"` and `"nested"`
/// use the calls of a [`View`] in `enter_generics(&Generics::default(), ..)`, an item in a fn body
/// without generics: `View::enter_trait` for a trait, `View::enter_impl` for an impl and
/// `View::enter_type` for a struct, an enum or a union of the scope `nested`. Their plain scope is
/// `View::visit_item()` in the same outer scope (`nested`), so the generics are local on both
/// sides.
fn analyze(item: &Item, args: &Args) -> (Referrer, ContextId, TokenStream) {
    analyze_with(item, args, None)
}

/// [`analyze()`] with `rule` given to the config as well: `allow_stages` compares it with the same
/// rule given to the result.
fn analyze_with(
    item: &Item,
    args: &Args,
    rule: Option<Rule>,
) -> (Referrer, ContextId, TokenStream) {
    analyze_config(item, args, config_of(args, rule))
}

/// The rule of the Leaker for `args`, and for `rule` if `allow_stages` gives one. It is made anew
/// for each Leaker ([`fast_check()`] has others), and it is pure.
fn config_of(args: &Args, rule: Option<Rule>) -> impl Allow {
    // The rule vouches that a bare name in generic arguments is a type (`Rules::bare_types()`),
    // except for the generator's constants (`RLEN`, `ILEN`): they are no types, so a Leaker that
    // leaked one alone would write `type Type = RLEN` (E0573).
    let bare_types = args.bare_types;
    let mut config = Rules::new()
        .or_if(crate::starts_with_any(args.allow.clone()))
        .or_if(move |assumption: &Assumption| {
            bare_types
                && matches!(assumption, Assumption::IsType(path) if !is_generator_const(path))
        });
    if args.primitive {
        config = config.primitive();
    }
    if args.prelude || rule == Some(Rule::Prelude) {
        config = config.prelude();
    }
    if rule == Some(Rule::Crate) {
        config = config.crate_paths();
    }
    if rule == Some(Rule::StdCrates) {
        config = config.std_crates();
    }
    let path_rule = crate::starts_with_any(vec![base_path()]);
    config.or_if(move |assumption: &Assumption| rule == Some(Rule::Path) && path_rule(assumption))
}

/// Whether `path` names a constant of the generator (`RLEN` of a module, `ILEN` its import of
/// `BLEN`).
fn is_generator_const(path: &Path) -> bool {
    path.get_ident()
        .is_some_and(|ident| ident.to_string().ends_with("LEN"))
}

/// [`analyze()`] with the whole `config`.
fn analyze_config<A: Allow>(
    item: &Item,
    args: &Args,
    config: A,
) -> (Referrer, ContextId, TokenStream) {
    let mut leaker = Leaker::with_rule(config);
    leaker.check_values = args.values;
    leaker.check_bodies = args.values;
    let scope = args.scope.as_str();
    CHECKED.with(|checked| checked.borrow_mut().clear());
    let context = match (args.via.as_str(), scope, item) {
        // `enter_type` and the walk: what `intern_struct()` does.
        ("type", "", Item::Struct(_) | Item::Enum(_) | Item::Union(_)) => {
            let (ident, generics) = adt_head(item);
            leaker
                .enter_type(ident, generics, |view| walk_adt(view, item))
                .0
        }
        // The same, with the generics, the where clause and the types given to the view one by
        // one, in a scope of the type, of `enter_generics` (no `Self`) or of the trait.
        ("parts", "", Item::Struct(_) | Item::Enum(_) | Item::Union(_)) => {
            let (ident, generics) = adt_head(item);
            leaker
                .enter_type(ident, generics, |view| adt_parts(view, item))
                .0
        }
        ("parts", "generics", Item::Struct(_) | Item::Enum(_) | Item::Union(_)) => {
            let (_, generics) = adt_head(item);
            leaker
                .enter_generics(generics, |view| adt_parts(view, item))
                .0
        }
        ("parts", "trait", Item::Trait(i)) => {
            leaker
                .enter_trait(&i.ident, &i.generics, |view| {
                    visit_generics_parts(view, &i.generics);
                    for bound in &i.supertraits {
                        view.visit_type_param_bound(bound);
                    }
                    for trait_item in &i.items {
                        Visit::visit_trait_item(view, trait_item);
                    }
                })
                .0
        }
        // `View::check()` of the types first, then the walk: the check must change nothing
        // (`via = "unchecked"` is the same without the calls of `check()`, which `leak()` compares).
        (via @ ("check" | "unchecked"), "", Item::Struct(_) | Item::Enum(_) | Item::Union(_)) => {
            let (ident, generics) = adt_head(item);
            leaker
                .enter_type(ident, generics, |view| {
                    check_positions(view, item, args, via == "check");
                    walk_adt(view, item)
                })
                .0
        }
        (
            via @ ("check" | "unchecked"),
            "generics",
            Item::Struct(_) | Item::Enum(_) | Item::Union(_),
        ) => {
            let (_, generics) = adt_head(item);
            leaker
                .enter_generics(generics, |view| {
                    check_positions(view, item, args, via == "check");
                    walk_adt(view, item)
                })
                .0
        }
        (via @ ("check" | "unchecked"), "trait", Item::Trait(i)) => {
            leaker
                .enter_trait(&i.ident, &i.generics, |view| {
                    check_positions(view, item, args, via == "check");
                    syn::visit::visit_item_trait(view, i)
                })
                .0
        }
        // The type of a nested item analyzed by `View::enter_type` and the walk, in the scope of an
        // item in a fn body: the copy is that of the type analyzed by itself, and the analysis is
        // that of `View::visit_item()` in the scope `nested`.
        ("nested", "nested", Item::Struct(_) | Item::Enum(_) | Item::Union(_)) => {
            let (ident, generics) = adt_head(item);
            leaker
                .enter_generics(&Generics::default(), |view| {
                    view.enter_type(ident, generics, |view| walk_adt(view, item))
                        .0
                })
                .1
        }
        // A trait by `View::enter_trait` and the walk, in the same outer scope: the copy is that of
        // the trait analyzed by itself, and the analysis is that of `View::visit_item()`.
        ("view", "trait", Item::Trait(i)) => {
            leaker
                .enter_generics(&Generics::default(), |view| {
                    view.enter_trait(&i.ident, &i.generics, |view| {
                        syn::visit::visit_item_trait(view, i)
                    })
                    .0
                })
                .1
        }
        // The path of the trait is given to the scope (it is absolute, and checked there).
        ("some", "impl", Item::Impl(i)) if i.trait_.is_some() => {
            let path = i.trait_.as_ref().map(|(_, path, _)| path);
            leaker
                .enter_impl(&i.generics, &i.self_ty, path, |view| {
                    if let Some((_, path, _)) = &i.trait_ {
                        for seg in &path.segments {
                            view.visit_path_arguments(&seg.arguments);
                        }
                    }
                })
                .0
        }
        // `enter_impl` and the walk of syn without the self type: what `intern_impl()` does.
        ("visit", "", Item::Impl(i)) => {
            let path = i.trait_.as_ref().map(|(_, path, _)| path);
            leaker
                .enter_impl(&i.generics, &i.self_ty, path, |view| walk_impl(view, i))
                .0
        }
        // The same by `View::enter_impl`, in the same outer scope.
        ("view", "", Item::Impl(i)) => {
            let path = i.trait_.as_ref().map(|(_, path, _)| path);
            leaker
                .enter_generics(&Generics::default(), |view| {
                    view.enter_impl(&i.generics, &i.self_ty, path, |view| walk_impl(view, i))
                        .0
                })
                .1
        }
        ("", _, _) => analyze_scope(&mut leaker, item, args),
        (via, scope, _) => panic!("test macro: `via = {:?}` with the scope {:?}", via, scope),
    };
    let result = leaker.into_referrer();
    let assertions = result.assertions();
    (result, context, assertions)
}

/// The analysis of `item` through its scope by the calls that name them: `intern_*`,
/// `enter_generics`, `enter_trait` and `enter_impl`.
fn analyze_scope<A: Allow>(leaker: &mut Leaker<A>, item: &Item, args: &Args) -> ContextId {
    match (args.scope.as_str(), item) {
        (
            "nested",
            Item::Struct(_) | Item::Enum(_) | Item::Union(_) | Item::Trait(_) | Item::Impl(_),
        ) => {
            leaker
                .enter_generics(&Generics::default(), |view| view.visit_item(item))
                .0
        }
        ("generics", Item::Struct(i)) => {
            leaker
                .enter_generics(&i.generics, |view| syn::visit::visit_item_struct(view, i))
                .0
        }
        ("generics", Item::Enum(i)) => {
            leaker
                .enter_generics(&i.generics, |view| syn::visit::visit_item_enum(view, i))
                .0
        }
        ("generics", Item::Union(i)) => {
            leaker
                .enter_generics(&i.generics, |view| syn::visit::visit_item_union(view, i))
                .0
        }
        ("trait", Item::Trait(i)) => {
            leaker
                .enter_trait(&i.ident, &i.generics, |view| {
                    syn::visit::visit_item_trait(view, i)
                })
                .0
        }
        ("impl", Item::Impl(i)) => {
            leaker
                .enter_impl(&i.generics, &i.self_ty, None, |view| {
                    if let Some((_, path, _)) = &i.trait_ {
                        for seg in &path.segments {
                            view.visit_path_arguments(&seg.arguments);
                        }
                    }
                })
                .0
        }
        ("", Item::Struct(i)) => leaker.intern_struct(i),
        ("", Item::Enum(i)) => leaker.intern_enum(i),
        ("", Item::Union(i)) => leaker.intern_union(i),
        ("", Item::Trait(i)) => leaker.intern_trait(i),
        ("", Item::Impl(i)) => leaker.intern_impl(i),
        _ => panic!("unsupported item"),
    }
}

/// The name and the generics of a struct, an enum or a union.
fn adt_head(item: &Item) -> (&Ident, &Generics) {
    match item {
        Item::Struct(i) => (&i.ident, &i.generics),
        Item::Enum(i) => (&i.ident, &i.generics),
        Item::Union(i) => (&i.ident, &i.generics),
        _ => unreachable!("not a struct, an enum or a union"),
    }
}

/// The walk of syn over an impl (`syn::visit::visit_item_impl()`) without the self type, which the
/// Leaker does not analyze.
fn walk_impl<A: Allow>(view: &mut View<'_, '_, A>, i: &ItemImpl) {
    for attr in &i.attrs {
        view.visit_attribute(attr);
    }
    view.visit_generics(&i.generics);
    if let Some((_, path, _)) = &i.trait_ {
        view.visit_path(path);
    }
    for item in &i.items {
        view.visit_impl_item(item);
    }
}

/// The walk of syn over a struct, an enum or a union, in a scope of the type.
fn walk_adt<A: Allow>(view: &mut View<'_, '_, A>, item: &Item) {
    match item {
        Item::Struct(i) => syn::visit::visit_item_struct(view, i),
        Item::Enum(i) => syn::visit::visit_item_enum(view, i),
        Item::Union(i) => syn::visit::visit_item_union(view, i),
        _ => unreachable!("not a struct, an enum or a union"),
    }
}

/// The generics of the scope, given to the view by their parts: the bounds of a type parameter by
/// `View::visit_type_param_bound()` and the where clause by `View::visit_where_clause()`. A
/// parameter with a default is analyzed whole (the default has a scope of its own), and so is a
/// const parameter.
fn visit_generics_parts<A: Allow>(view: &mut View<'_, '_, A>, generics: &Generics) {
    for param in &generics.params {
        match param {
            GenericParam::Type(t) if t.default.is_none() => {
                for bound in &t.bounds {
                    view.visit_type_param_bound(bound);
                }
            }
            GenericParam::Type(t) => Visit::visit_type_param(view, t),
            GenericParam::Const(c) => Visit::visit_const_param(view, c),
            GenericParam::Lifetime(_) => (),
        }
    }
    if let Some(where_clause) = &generics.where_clause {
        view.visit_where_clause(where_clause);
    }
}

/// A struct, an enum or a union given to the view by its parts: the generics (`visit_generics_parts()`)
/// and each type of a field with `View::visit_type()`.
fn adt_parts<A: Allow>(view: &mut View<'_, '_, A>, item: &Item) {
    let (_, generics) = adt_head(item);
    visit_generics_parts(view, generics);
    match item {
        Item::Struct(i) => {
            for field in &i.fields {
                view.visit_type(&field.ty);
            }
        }
        Item::Enum(i) => {
            for variant in &i.variants {
                Visit::visit_variant(view, variant);
            }
        }
        Item::Union(i) => {
            for field in &i.fields.named {
                view.visit_type(&field.ty);
            }
        }
        _ => unreachable!("not a struct, an enum or a union"),
    }
}

/// What `View::check()` said of a type position of the item (`CheckResult`), to compare with the copy
/// ([`check_against_copy()`]).
#[derive(Clone, Debug)]
struct Checked {
    /// The index of the position (`collect_positions()`).
    j: usize,
    must: usize,
    impossible: usize,
    is_own: bool,
    /// The result as text (`{:?}`), for the message: the result holds tokens, which a thread-local
    /// of the macro must not keep after the call.
    said: String,
}

thread_local! {
    /// The results of the `View::check()` calls of the last analysis (`via = "check"`).
    static CHECKED: std::cell::RefCell<Vec<Checked>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `View::check()` on each type position of the item, before its walk. The positions of a method
/// are checked in a scope nested in the view for the generics of the method. The defaults of the
/// parameters are not checked: they have a scope of their own.
fn check_positions<A: Allow>(view: &mut View<'_, '_, A>, item: &Item, args: &Args, check: bool) {
    let skip = match item {
        Item::Struct(i) => default_positions(&i.generics, None).len(),
        Item::Enum(i) => default_positions(&i.generics, None).len(),
        Item::Union(i) => default_positions(&i.generics, None).len(),
        Item::Trait(i) => default_positions(&i.generics, None).len(),
        _ => 0,
    };
    for (j, pos) in collect_positions(item, None, args)
        .iter()
        .enumerate()
        .skip(skip)
    {
        // The scope of a method is entered with and without the call: it takes a context id.
        let result = match pos.layers.len() {
            1 => check.then(|| view.check(&pos.ty)),
            2 => {
                view.enter_generics(&pos.layers[1], |view| check.then(|| view.check(&pos.ty)))
                    .1
            }
            _ => continue,
        };
        let result = match result {
            Some(result) => result,
            None => continue,
        };
        CHECKED.with(|checked| {
            checked.borrow_mut().push(Checked {
                j,
                must: result.must.len(),
                impossible: result.impossible.len(),
                is_own: result.is_own,
                said: format!("{:?}", result),
            })
        });
    }
}

/// The analysis of `item` as [`crate::bare::check()`] compares them: the Referrer if no error remains,
/// else the errors.
fn analysis(item: &Item, args: &Args) -> crate::bare::Analysis {
    let (result, context, assertions) = analyze(item, args);
    result
        .finished()
        .map(|referrer| (referrer, context, assertions))
}

pub(crate) fn identity_args(generics: &Generics) -> Vec<GenericArgument> {
    generics
        .params
        .iter()
        .map(|param| match param {
            GenericParam::Lifetime(l) => GenericArgument::Lifetime(l.lifetime.clone()),
            GenericParam::Type(t) => {
                let ident = &t.ident;
                GenericArgument::Type(parse_quote!(#ident))
            }
            GenericParam::Const(c) => {
                let ident = &c.ident;
                GenericArgument::Type(parse_quote!(#ident))
            }
        })
        .collect()
}

/// `Name<'a, T, N>`
fn type_with_params(name: &Ident, generics: &Generics) -> Type {
    let args = identity_args(generics);
    parse_quote!(#name<#(#args),*>)
}

/// The alias `__tl_s_<id>` of the self type of an impl, which the Leaker's crate declares next to
/// the impl: the Referrer's crate names the self type by it, as the Leaker leaks no self type.
fn self_alias_name(id: u64) -> Ident {
    ident(&format!("__tl_s_{}", id))
}

/// The generics of [`self_alias_name()`]: the lifetimes of the impl and the type and const
/// parameters that its self type names (rustc refuses an unused one). A parameter whose associated
/// type the self type names (`T::Item`, `<T>::Item`) keeps the trait bounds that resolve it.
fn self_alias_generics(i: &ItemImpl) -> Generics {
    /// The first names of the relative paths (`T` in `T::Item`, not in `self::T`), and those of
    /// the paths that name an associated type of them.
    #[derive(Default)]
    struct Heads {
        heads: HashSet<String>,
        projected: HashSet<String>,
    }
    impl<'ast> Visit<'ast> for Heads {
        fn visit_type_path(&mut self, ty: &'ast TypePath) {
            let path = &ty.path;
            match &ty.qself {
                Some(qself) if qself.position == 0 => {
                    if let Type::Path(TypePath { qself: None, path }) = &*qself.ty {
                        if let Some(ident) = path.get_ident() {
                            self.projected.insert(ident.to_string());
                        }
                    }
                }
                None if path.leading_colon.is_none() && path.segments.len() > 1 => {
                    self.projected.insert(path.segments[0].ident.to_string());
                }
                _ => (),
            }
            syn::visit::visit_type_path(self, ty)
        }
        fn visit_path(&mut self, path: &'ast Path) {
            if let (None, Some(first)) = (path.leading_colon, path.segments.first()) {
                self.heads.insert(first.ident.to_string());
            }
            syn::visit::visit_path(self, path)
        }
    }
    let mut found = Heads::default();
    found.visit_type(&i.self_ty);
    let used = |param: &&GenericParam| match param {
        GenericParam::Lifetime(_) => true,
        _ => found.heads.contains(&param_name(param)),
    };
    // A trait bound that names no other parameter, no `Self`, and has no `Fn(..)` sugar.
    let fits = |bound: &&TypeParamBound| match bound {
        TypeParamBound::Trait(trait_bound) => {
            let mut named = Heads::default();
            named.visit_trait_bound(trait_bound);
            let sugar = (trait_bound.path.segments.iter())
                .any(|seg| matches!(seg.arguments, PathArguments::Parenthesized(_)));
            !sugar
                && !named.heads.contains("Self")
                && (i.generics.params.iter())
                    .all(|param| used(&param) || !named.heads.contains(&param_name(param)))
        }
        _ => false,
    };
    let mut params: Punctuated<GenericParam, Token![,]> = Punctuated::new();
    for param in i.generics.params.iter().filter(used) {
        let mut param = param.clone();
        if let GenericParam::Type(t) = &mut param {
            let mut bounds: Punctuated<TypeParamBound, Token![+]> = Punctuated::new();
            if found.projected.contains(&t.ident.to_string()) {
                bounds.extend(t.bounds.iter().filter(fits).cloned());
                for predicate in i.generics.where_clause.iter().flat_map(|w| &w.predicates) {
                    if let WherePredicate::Type(p) = predicate {
                        let bounded = &p.bounded_ty;
                        let on_it = t.ident == quote!(#bounded).to_string();
                        if p.lifetimes.is_none() && on_it {
                            bounds.extend(p.bounds.iter().filter(fits).cloned());
                        }
                    }
                }
            }
            t.bounds = bounds;
            t.colon_token = (!t.bounds.is_empty()).then(Default::default);
        }
        params.push(param);
    }
    Generics {
        lt_token: Some(Default::default()),
        params,
        gt_token: Some(Default::default()),
        where_clause: None,
    }
}

/// The declaration of [`self_alias_name()`] for the impl `i`.
fn self_alias(id: u64, i: &ItemImpl) -> TokenStream {
    let name = self_alias_name(id);
    let generics = self_alias_generics(i);
    let self_ty = &i.self_ty;
    quote! {
        #[doc(hidden)]
        #[allow(type_alias_bounds)]
        pub type #name #generics = #self_ty;
    }
}

/// The self type of the impl `i` in the module `leaker_path` of the Leaker's crate, by its alias.
fn self_alias_type(id: u64, i: &ItemImpl, leaker_path: &Path) -> Type {
    let name = self_alias_name(id);
    let args = identity_args(&self_alias_generics(i));
    parse_quote!(#leaker_path::#name<#(#args),*>)
}

// ---------------------------------------------------------------------------------------------
// The Leaker's side: Repeater implementations.
// ---------------------------------------------------------------------------------------------

/// The impls of the Repeater for the entries of an item.
type Impls = Vec<TokenStream>;

/// The trait of the path through the Repeater that `ty` is, `Repeater{N}` of
/// `<HOST as MODULE::Repeater{N}<(ARGS), KEY>>::Type`.
fn written_trait(ty: &Type) -> Result<Ident> {
    match ty {
        Type::Path(TypePath {
            qself: Some(qself),
            path,
        }) if qself.position > 0 && crate::is_entry_path(ty) => {
            Ok(path.segments[qself.position - 1].ident.clone())
        }
        _ => Err(helpers_disagree(format!(
            "`DigitProjection::type_of()` wrote `{}`, not a path through the Repeater",
            quote!(#ty)
        ))),
    }
}

/// The Repeater's implementation of each entry, as a downstream crate writes them.
fn repeater_impls(result: &Referrer, id: u64) -> Result<Impls> {
    let projection = crate::projection(parse_quote!(crate::Repeater), id);
    // For `Self` bounded by the trait, the implementation is for `__S` (the implementor).
    let self_param = ident("__S");
    check_entry_helpers(result)?;
    let targets = crate::impls(result, &projection);
    let mut impls = Vec::new();
    for r in targets {
        let ix = r.entry;
        // The host of the call: `()` or what `Self` is.
        let needs_self = crate::needs_self(result, id, ix);
        check_impl_pieces(result, ix, &r, &self_param, needs_self)?;
        // The trait path of the written impl is the one of the copy's side, `Repeater{KEY % M}`.
        let tokens = r.to_token_stream();
        // The impl of an entry that has a type for `Self` is for it, and writes `Self`.
        let context = crate::entry_context(result, ix);
        let self_in_impl: Type = match context.self_ty {
            Some(SelfRequirement::Type(_)) => parse_quote!(Self),
            _ => r.self_ty.clone(),
        };
        let projected = projection
            .type_of(&self_in_impl, context, ix)
            .map_err(Error::from)?;
        let written = crate::written_path(&projected).ok_or_else(|| {
            helpers_disagree(format!(
                "`DigitProjection::type_of()` wrote `{}`, not a path for the entry {}",
                quote!(#projected),
                ix
            ))
        })?;
        // The host is what `Self` is for an entry that needs it, else `()`: its impl is for that
        // (`check_impl_pieces()`), or for `()`.
        let expected: Type = if needs_self {
            self_in_impl.clone()
        } else {
            parse_quote!(())
        };
        if written.host != expected {
            let host = &written.host;
            return Err(helpers_disagree(format!(
                "`DigitProjection::type_of()` wrote the host `{}` for the entry {}, but it should be `{}`",
                quote!(#host),
                ix,
                quote!(#expected)
            )));
        }
        // The trait of the impl is the one of the written path, `Repeater{KEY % M}`.
        let chosen = written_trait(&projected)?;
        let class = projection.key(ix) % crate::TRAITS as u128;
        if chosen != format!("Repeater{}", class) {
            return Err(helpers_disagree(format!(
                "the path of the entry {} is through `{}`, not `Repeater{}`",
                ix, chosen, class
            )));
        }
        let imp: ItemImpl = parse2(tokens.clone())?;
        match &imp.trait_ {
            Some((_, path, _))
                if path.segments.len() == 3
                    && path.segments[1].ident == "Repeater"
                    && path.segments[2].ident == chosen => {}
            other => {
                let path = other.as_ref().map(|(_, path, _)| path);
                return Err(helpers_disagree(format!(
                    "the path of the impl of the entry {} is `{}` and the copy writes `Repeater::{}`",
                    ix,
                    quote!(#path),
                    chosen
                )));
            }
        }
        impls.push(tokens);
    }
    Ok(impls)
}

fn helpers_disagree(what: String) -> Error {
    Error::new(
        Span::call_site(),
        format!(
            "HELPERS DISAGREE (the helpers of the Referrer are inconsistent): {}",
            what
        ),
    )
}

/// The generics as text: the parameters and the where clause.
fn generics_text(generics: &Generics) -> String {
    let (params, where_clause) = (&generics.params, &generics.where_clause);
    quote!(#params ; #where_clause).to_string()
}

/// The entries and their helpers agree: `is_empty()` and `iter()`, and the entry of each impl.
fn check_entry_helpers(result: &Referrer) -> Result<()> {
    let n = result.iter().count();
    if result.is_empty() != (n == 0) {
        return Err(helpers_disagree(
            "`is_empty()` and `iter()` differ".to_string(),
        ));
    }
    let projection = crate::projection(parse_quote!(crate::Repeater), 0);
    let impls = result.repeater_impls(&projection);
    if impls.len() != n {
        return Err(helpers_disagree(format!(
            "{} impls for {} entries",
            impls.len(),
            n
        )));
    }
    // The `KEY` of an impl has its entry in the low 64 bits.
    for ((ix, _, _), r) in result.iter().zip(impls) {
        let key =
            r.trait_
                .as_ref()
                .and_then(|(_, path, _)| match &path.segments.last()?.arguments {
                    PathArguments::AngleBracketed(args) => match args.args.last()? {
                        GenericArgument::Const(Expr::Lit(ExprLit {
                            lit: Lit::Int(key), ..
                        })) => key.base10_parse::<u128>().ok(),
                        _ => None,
                    },
                    _ => None,
                });
        if key != Some(projection.key(ix)) {
            return Err(helpers_disagree(format!(
                "the impl for the entry {} has the key {:?}",
                ix, key
            )));
        }
    }
    Ok(())
}

/// Normalizes the text of generics that the impl of an entry declares, or that `declared_generics()`
/// returns, so that the two can be compared: the implementor `__S` replaces `Self` (and `<__S>::A`
/// is `Self::A`), and the parentheses that rustc needs around a first qualified path are dropped.
fn impl_text(text: &str, self_param: &Ident) -> String {
    text.replace(char::is_whitespace, "")
        .replace(&self_param.to_string(), "Self")
        .replace("<Self>::", "Self::")
        .replace(['(', ')'], "")
}

/// Takes the parameter before the first const parameter (or the last one) off the generics: where
/// `Referrer::repeater_impls()` declares the implementor. (They are collected again, so that no
/// comma is left after the parameter before it.)
fn implementor_param(generics: &mut Generics) -> Option<GenericParam> {
    let mut params: Vec<GenericParam> = generics.params.iter().cloned().collect();
    let at = params
        .iter()
        .position(|param| matches!(param, GenericParam::Const(_)))
        .unwrap_or(params.len());
    let taken = at.checked_sub(1).map(|at| params.remove(at));
    generics.params = params.into_iter().collect();
    taken
}

/// The generics of a context without the lifetime bounds that the trait arguments of a Repeater
/// impl encode: a bound by a lifetime parameter of the generics (`T: 'a`, `'b: 'a`).
fn declared_generics(generics: &Generics) -> Generics {
    let lifetimes: Vec<Lifetime> = generics
        .params
        .iter()
        .filter_map(|param| match param {
            GenericParam::Lifetime(param) => Some(param.lifetime.clone()),
            _ => None,
        })
        .collect();
    let mut declared = generics.clone();
    for param in declared.params.iter_mut() {
        match param {
            GenericParam::Lifetime(param) => {
                param.bounds = param
                    .bounds
                    .iter()
                    .filter(|bound| !lifetimes.contains(bound))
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
                            if lifetimes.contains(lifetime))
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

/// The generics of the impl of an entry are those of its context without the lifetime bounds that
/// its trait arguments encode (`declared_generics()`), with the parameter of the implementor added
/// (`__S: ?Sized`, and the trait for a `Self` that a trait bounds) unless the impl is for a type;
/// its module is the context's. An entry whose call has the host `()` (`host_is_unit`: it needs no
/// `Self`, or is the `Self` of a `pub` item) has an impl for `()` and no parameter, any other
/// entry has the impl it had before: for its type, or for the parameter of the implementor.
fn check_impl_pieces(
    referrer: &Referrer,
    ix: EntryId,
    r: &crate::Impl,
    self_param: &Ident,
    needs_self: bool,
) -> Result<()> {
    let context = crate::entry_context(referrer, ix);
    let declared = declared_generics(&context.generics);
    let mut got = r.generics.clone();
    let public = matches!(context.self_ty, Some(SelfRequirement::Public(_)));
    // The host is `()` exactly when the entry needs no `Self`, or its `Self` is a `pub` item's
    // own.
    let host_is_unit = !needs_self;
    match context.self_ty.as_ref() {
        _ if host_is_unit => {
            if r.self_ty != parse_quote!(()) {
                let self_ty = &r.self_ty;
                return Err(helpers_disagree(format!(
                    "the path of the entry {} has the host `()` and its impl is for `{}`",
                    ix,
                    quote!(#self_ty)
                )));
            }
        }
        _ if public => {
            return Err(helpers_disagree(format!(
                "the entry {} is of a `pub` item's own `Self` and its path has a host",
                ix
            )))
        }
        Some(SelfRequirement::Type(_)) => (),
        _ => match implementor_param(&mut got) {
            Some(GenericParam::Type(t)) if t.ident == *self_param => {
                // `?Sized`, and the trait of a `Self` that is bound by it. Any type that the
                // bounds hold for is a `Sized` one (a struct, an enum or a union), so it has no
                // bound if a bound of the generics needs it `Sized`, and `?Sized` if not.
                let expected = match context.self_ty.as_ref() {
                    Some(SelfRequirement::Bound(_)) => 2..=2,
                    Some(SelfRequirement::Any) => 0..=1,
                    _ => 1..=1,
                };
                if !expected.contains(&t.bounds.len()) {
                    return Err(helpers_disagree(format!(
                        "the parameter of the implementor of the entry {} has the bounds `{}`",
                        ix,
                        quote!(#t)
                    )));
                }
                if r.self_ty != parse_quote!(#self_param) {
                    let self_ty = &r.self_ty;
                    return Err(helpers_disagree(format!(
                        "the impl of the entry {} is for `{}` and it should be for `{}`",
                        ix,
                        quote!(#self_ty),
                        self_param
                    )));
                }
            }
            other => {
                return Err(helpers_disagree(format!(
                    "the impl of the entry {} does not declare the implementor as `{}`: {}",
                    ix,
                    self_param,
                    quote!(#other)
                )))
            }
        },
    }
    let mut got_text = impl_text(&generics_text(&got), self_param);
    // The impl of a `pub` item's own `Self` writes the item's type for it, also in the bounds.
    if let Some(SelfRequirement::Public(ty)) = context.self_ty.as_ref() {
        got_text = got_text.replace(&impl_text(&quote!(#ty).to_string(), self_param), "Self");
    }
    if got_text != impl_text(&generics_text(&declared), self_param) {
        return Err(helpers_disagree(format!(
            "the impl of the entry {} declares `{}` and the generics of its context declare `{}`",
            ix,
            generics_text(&got),
            generics_text(&declared)
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Type positions.
// ---------------------------------------------------------------------------------------------

/// What `Self` is at a type position, for the witness.
#[derive(Clone)]
pub(crate) struct SelfSub {
    pub(crate) ty: Type,
    /// The trait `Self::A` is an associated type of.
    pub(crate) trait_ref: Option<Path>,
    /// A trait: the witness has the implementor as a type parameter.
    pub(crate) bound: bool,
    /// The self type of an impl: the function of the position has it in its type, so that the
    /// bounds its well-formedness implies hold as in the impl (`U: 'a` of `S<'a, U>(&'a U)`).
    pub(crate) implied: bool,
}

/// A type that the item copies: a field, a parameter, a return type, an associated type or const.
#[derive(Clone)]
pub(crate) struct Position {
    /// The generics around, outermost first.
    pub(crate) layers: Vec<Generics>,
    pub(crate) self_sub: Option<SelfSub>,
    pub(crate) ty: Type,
}

/// `host`: in the Referrer's crate, the type that implements the trait, and the path of the module
/// of the trait in the Leaker's crate.
type Host = (Type, Path);

/// `scope`: how the item is analyzed (`Args::scope`). With `impl`, only the fragments the scope
/// visits are positions: the arguments of the trait.
fn collect_positions(item: &Item, host: Option<&Host>, args: &Args) -> Vec<Position> {
    let mut out = Vec::new();
    collect_item(item, &mut out, host, args.scope == "impl", args.bodies);
    out
}

/// Whether the tokens name `Self`.
fn tokens_name_self(tokens: TokenStream) -> bool {
    tokens.into_iter().any(|tree| match tree {
        proc_macro2::TokenTree::Ident(ident) => ident == "Self",
        proc_macro2::TokenTree::Group(group) => tokens_name_self(group.stream()),
        _ => false,
    })
}

/// Whether the tokens name `Self`, or `own`: the type itself, which a copy writes for `Self`
/// (`Visitor::with_self()`).
fn tokens_name_self_as(tokens: TokenStream, own: Option<&Ident>) -> bool {
    tokens.into_iter().any(|tree| match tree {
        proc_macro2::TokenTree::Ident(ident) => ident == "Self" || Some(&ident) == own,
        proc_macro2::TokenTree::Group(group) => tokens_name_self_as(group.stream(), own),
        _ => false,
    })
}

/// The bounds of `bounds` that do not name `Self` (nor `own`, [`tokens_name_self_as()`]).
fn bounds_without_self(
    bounds: &Punctuated<TypeParamBound, Token![+]>,
    own: Option<&Ident>,
) -> Punctuated<TypeParamBound, Token![+]> {
    bounds
        .iter()
        .filter(|bound| !tokens_name_self_as(quote!(#bound), own))
        .cloned()
        .collect()
}

/// The defaults of the type parameters of `generics`, each with the generics before it: a default
/// is analyzed with the parameters before it, and the where predicates that name only those (the
/// context of its entries has them, so the Repeater's impl needs them). The bounds that name `Self`
/// are left out: a default has no `Self`, and for a nested struct, enum or union the Leaker leaves
/// them out of the context of an entry in a default (the copy cannot write `Self` there), where the
/// others stay. So are those that name `own`, the item, which the copy writes for `Self`.
fn default_positions(generics: &Generics, own: Option<&Ident>) -> Vec<(Generics, Type)> {
    fn name(param: &GenericParam) -> String {
        match param {
            GenericParam::Type(t) => t.ident.to_string(),
            GenericParam::Const(c) => c.ident.to_string(),
            GenericParam::Lifetime(l) => l.lifetime.to_string(),
        }
    }
    let mut out = Vec::new();
    for (i, param) in generics.params.iter().enumerate() {
        if let GenericParam::Type(TypeParam {
            default: Some(default),
            ..
        }) = param
        {
            // A default has no `Self`: the predicates that name it are not in its context either.
            let later: HashSet<String> = generics.params.iter().skip(i).map(name).collect();
            let mentions_later = |predicate: &WherePredicate| {
                let text = quote!(#predicate).to_string();
                later.iter().any(|name| {
                    text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                        .any(|word| word == name)
                })
            };
            let predicates: Punctuated<WherePredicate, Token![,]> = generics
                .where_clause
                .iter()
                .flat_map(|wc| wc.predicates.iter())
                .filter_map(|p| match p {
                    WherePredicate::Type(p) => {
                        let bounded = &p.bounded_ty;
                        let bounds = bounds_without_self(&p.bounds, own);
                        (!tokens_name_self_as(quote!(#bounded), own) && !bounds.is_empty()).then(
                            || {
                                WherePredicate::Type(PredicateType {
                                    bounds,
                                    ..p.clone()
                                })
                            },
                        )
                    }
                    other => Some(other.clone()),
                })
                .filter(|p| !mentions_later(p))
                .collect();
            let params = generics.params.iter().take(i).cloned().map(|mut param| {
                if let GenericParam::Type(t) = &mut param {
                    t.bounds = bounds_without_self(&t.bounds, own);
                }
                param
            });
            let before = Generics {
                lt_token: Some(Default::default()),
                params: params.collect(),
                gt_token: Some(Default::default()),
                where_clause: (!predicates.is_empty()).then(|| WhereClause {
                    where_token: Default::default(),
                    predicates,
                }),
            };
            out.push((before, default.clone()));
        }
    }
    out
}

fn collect_item(
    item: &Item,
    out: &mut Vec<Position>,
    host: Option<&Host>,
    fragments_only: bool,
    bodies: bool,
) {
    let mut push = |layers: &[&Generics], sub: &Option<SelfSub>, ty: &Type| {
        out.push(Position {
            layers: layers.iter().map(|g| (*g).clone()).collect(),
            self_sub: sub.clone(),
            ty: ty.clone(),
        })
    };
    let fields_of =
        |fields: &Fields| -> Vec<Type> { fields.iter().map(|f| f.ty.clone()).collect() };
    // The `Self` of a struct, an enum or a union: the type itself, or, for the copy of a nested one,
    // the Leaker's type, which the copy's `Self` stays different from (`host_arg()`).
    let adt_ty = |ident: &Ident, generics: &Generics| -> Type {
        match host {
            Some((ty, _)) => ty.clone(),
            None => type_with_params(ident, generics),
        }
    };
    match item {
        Item::Struct(i) => {
            let sub = Some(SelfSub {
                ty: adt_ty(&i.ident, &i.generics),
                trait_ref: None,
                bound: false,
                implied: false,
            });
            for (before, ty) in default_positions(&i.generics, Some(&i.ident)) {
                push(&[&before], &None, &ty);
            }
            for ty in fields_of(&i.fields) {
                push(&[&i.generics], &sub, &ty);
            }
        }
        Item::Enum(i) => {
            let sub = Some(SelfSub {
                ty: adt_ty(&i.ident, &i.generics),
                trait_ref: None,
                bound: false,
                implied: false,
            });
            for (before, ty) in default_positions(&i.generics, Some(&i.ident)) {
                push(&[&before], &None, &ty);
            }
            for variant in &i.variants {
                for ty in fields_of(&variant.fields) {
                    push(&[&i.generics], &sub, &ty);
                }
            }
        }
        Item::Union(i) => {
            let sub = Some(SelfSub {
                ty: adt_ty(&i.ident, &i.generics),
                trait_ref: None,
                bound: false,
                implied: false,
            });
            for (before, ty) in default_positions(&i.generics, Some(&i.ident)) {
                push(&[&before], &None, &ty);
            }
            for field in &i.fields.named {
                push(&[&i.generics], &sub, &field.ty);
            }
        }
        Item::Trait(i) => {
            let sub = Some({
                let (name, args) = (&i.ident, identity_args(&i.generics));
                match host {
                    Some((host_ty, leaker_path)) => SelfSub {
                        ty: host_ty.clone(),
                        trait_ref: Some(parse_quote!(#leaker_path::#name<#(#args),*>)),
                        bound: true,
                        implied: false,
                    },
                    None => SelfSub {
                        ty: parse_quote!(__Self),
                        trait_ref: Some(parse_quote!(#name<#(#args),*>)),
                        bound: true,
                        implied: false,
                    },
                }
            });
            for (before, ty) in default_positions(&i.generics, None) {
                // A bound that names `Self` (`T: AsRef<Self>`, `where T: AsRef<Self>`) is for the
                // implementor, as in a method: the position is generic over it, with the trait's
                // generics (the bound on the implementor names the defaulted parameter too).
                match (names_self(&i.generics), &sub) {
                    (true, Some(_)) => push(&[&i.generics], &sub, &ty),
                    _ => push(&[&before], &None, &ty),
                }
            }
            for trait_item in &i.items {
                match trait_item {
                    TraitItem::Fn(f) => {
                        let layers = [&i.generics, &f.sig.generics];
                        for ty in sig_types(&f.sig) {
                            push(&layers, &sub, &ty);
                        }
                        if let Some(block) = &f.default {
                            for ty in value_types(bodies, |v| v.visit_block(block)) {
                                push(&layers, &sub, &ty);
                            }
                        }
                    }
                    TraitItem::Const(c) => {
                        let layers = [&i.generics, &c.generics];
                        push(&layers, &sub, &c.ty);
                        if let Some((_, value)) = &c.default {
                            for ty in value_types(bodies, |v| v.visit_expr(value)) {
                                push(&layers, &sub, &ty);
                            }
                        }
                    }
                    _ => (),
                }
            }
        }
        Item::Impl(i) => {
            let sub = Some(SelfSub {
                ty: (*i.self_ty).clone(),
                trait_ref: i.trait_.as_ref().map(|(_, path, _)| path.clone()),
                bound: false,
                implied: true,
            });
            // The copy names the self type by crate A's alias of it: no position.
            if let Some((_, path, _)) = &i.trait_ {
                for seg in &path.segments {
                    if let PathArguments::AngleBracketed(args) = &seg.arguments {
                        for arg in &args.args {
                            if let GenericArgument::Type(ty) = arg {
                                // A const parameter is parsed as a type.
                                let is_const = matches!(ty, Type::Path(TypePath { qself: None, path })
                                    if i.generics.params.iter().any(|param| matches!(param,
                                        GenericParam::Const(c) if path.is_ident(&c.ident))));
                                if !is_const {
                                    push(&[&i.generics], &sub, ty);
                                }
                            }
                        }
                    }
                }
            }
            if fragments_only {
                return;
            }
            for impl_item in &i.items {
                match impl_item {
                    ImplItem::Fn(f) => {
                        let method = receiver_outlives(&f.sig);
                        let layers = [&i.generics, &method];
                        for ty in sig_types(&f.sig) {
                            push(&layers, &sub, &ty);
                        }
                        for ty in value_types(bodies, |v| v.visit_block(&f.block)) {
                            push(&layers, &sub, &ty);
                        }
                    }
                    ImplItem::Const(c) => {
                        let layers = [&i.generics, &c.generics];
                        push(&layers, &sub, &c.ty);
                        for ty in value_types(bodies, |v| v.visit_expr(&c.expr)) {
                            push(&layers, &sub, &ty);
                        }
                    }
                    ImplItem::Type(t) => push(&[&i.generics, &t.generics], &sub, &t.ty),
                    _ => (),
                }
            }
        }
        _ => (),
    }
}

/// The generics of the method `sig`, with `Self: 'x` if its receiver is `&'x self`: a witness has
/// no receiver to imply it, which the self type of an impl may need (`Self::G<'x>` of a generic
/// associated type with `where Self: 'g`).
fn receiver_outlives(sig: &Signature) -> Generics {
    let mut generics = sig.generics.clone();
    if let Some(FnArg::Receiver(Receiver {
        reference: Some((_, Some(lifetime))),
        ..
    })) = sig.inputs.first()
    {
        let predicate: WherePredicate = parse_quote!(Self: #lifetime);
        generics.make_where_clause().predicates.push(predicate);
    }
    generics
}

/// Whether `generics` name `Self`.
fn names_self(generics: &Generics) -> bool {
    fn has_self(tokens: TokenStream) -> bool {
        tokens.into_iter().any(|tree| match tree {
            proc_macro2::TokenTree::Ident(ident) => ident == "Self",
            proc_macro2::TokenTree::Group(group) => has_self(group.stream()),
            _ => false,
        })
    }
    let where_clause = &generics.where_clause;
    has_self(quote!(#generics #where_clause))
}

/// The types in the type positions of a value (`TYPE_LEAK_PROP_FEATURES=values`): the annotation of a
/// `let`, a cast, the arguments of a path (a turbofish), a qualified path. Each is one position, and
/// the types inside it are not, so the original and the copy (whose types are replaced by projections)
/// have as many.
struct ValueTypes(Vec<Type>);

impl<'ast> Visit<'ast> for ValueTypes {
    fn visit_type(&mut self, ty: &'ast Type) {
        self.0.push(ty.clone());
    }
}

fn value_types(bodies: bool, visit: impl FnOnce(&mut ValueTypes)) -> Vec<Type> {
    let mut types = ValueTypes(Vec::new());
    if bodies {
        visit(&mut types);
    }
    types.0
}

/// The types of a signature besides the receiver: the parameters, then the return type.
fn sig_types(sig: &Signature) -> Vec<Type> {
    let mut types: Vec<Type> = sig
        .inputs
        .iter()
        .filter_map(|input| match input {
            FnArg::Typed(pat) => Some((*pat.ty).clone()),
            FnArg::Receiver(_) => None,
        })
        .collect();
    if let ReturnType::Type(_, ty) = &sig.output {
        types.push((**ty).clone());
    }
    types
}

/// Merges the generics of the layers into the generics of one function: lifetimes first.
fn merge_generics(layers: &[Generics]) -> Generics {
    let mut params: Punctuated<GenericParam, Token![,]> = Punctuated::new();
    for layer in layers {
        for param in &layer.params {
            if matches!(param, GenericParam::Lifetime(_)) {
                params.push(param.clone());
            }
        }
    }
    // A function cannot have a default for a parameter.
    let without_default = |param: &GenericParam| -> GenericParam {
        let mut param = param.clone();
        match &mut param {
            GenericParam::Type(t) => {
                t.eq_token = None;
                t.default = None;
            }
            GenericParam::Const(c) => {
                c.eq_token = None;
                c.default = None;
            }
            GenericParam::Lifetime(_) => (),
        }
        param
    };
    let mut predicates: Punctuated<WherePredicate, Token![,]> = Punctuated::new();
    for layer in layers {
        for param in &layer.params {
            if !matches!(param, GenericParam::Lifetime(_)) {
                params.push(without_default(param));
            }
        }
        if let Some(wc) = &layer.where_clause {
            predicates.extend(wc.predicates.iter().cloned());
        }
    }
    Generics {
        lt_token: Some(Default::default()),
        params,
        gt_token: Some(Default::default()),
        where_clause: if predicates.is_empty() {
            None
        } else {
            Some(WhereClause {
                where_token: Default::default(),
                predicates,
            })
        },
    }
}

/// Wraps `ty` in parentheses.
fn parenthesized(ty: &mut Type) {
    let inner = std::mem::replace(ty, Type::Verbatim(TokenStream::new()));
    *ty = Type::Paren(TypeParen {
        paren_token: Default::default(),
        elem: Box::new(inner),
    });
}

/// Whether a type is printed so that rustc cannot read it as the bounded type of a where predicate:
/// a function pointer without an output, reached through a reference or a pointer, takes the `:`
/// for the start of its output (`&fn(A): 'y`: "return types are denoted using `->`").
fn colon_is_taken_as_output(ty: &Type) -> bool {
    let mut under_pointer = false;
    let mut ty = ty;
    loop {
        match ty {
            Type::Reference(TypeReference { elem, .. }) | Type::Ptr(TypePtr { elem, .. }) => {
                under_pointer = true;
                ty = elem;
            }
            Type::BareFn(TypeBareFn {
                output: ReturnType::Type(_, output),
                ..
            }) => ty = output,
            Type::BareFn(_) => return under_pointer,
            _ => return false,
        }
    }
}

/// Replaces `Self` by what it is at the position of the witness. The type is substituted as
/// tokens, so it is parenthesized where its precedence matters: as the bounded type of a where
/// predicate (`(&fn(A)): 'y`) and as the pointee of a reference or a pointer (`&(dyn A + B)`).
pub(crate) struct SelfSubst<'a>(pub(crate) &'a SelfSub);

impl VisitMut for SelfSubst<'_> {
    fn visit_predicate_type_mut(&mut self, i: &mut PredicateType) {
        syn::visit_mut::visit_predicate_type_mut(self, i);
        if colon_is_taken_as_output(&i.bounded_ty) {
            parenthesized(&mut i.bounded_ty);
        }
    }

    fn visit_type_reference_mut(&mut self, i: &mut TypeReference) {
        syn::visit_mut::visit_type_reference_mut(self, i);
        self.parenthesize_pointee(&mut i.elem);
    }

    fn visit_type_ptr_mut(&mut self, i: &mut TypePtr) {
        syn::visit_mut::visit_type_ptr_mut(self, i);
        self.parenthesize_pointee(&mut i.elem);
    }

    fn visit_type_mut(&mut self, i: &mut Type) {
        if let Type::Path(TypePath { qself: None, path }) = i {
            if path.leading_colon.is_none()
                && path.segments.first().is_some_and(|seg| seg.ident == "Self")
            {
                if path.segments.len() == 1 {
                    *i = self.0.ty.clone();
                    return;
                }
                // `Self::A` is an associated type of the trait: `<Ty as Trait>::A`.
                if let Some(trait_ref) = &self.0.trait_ref {
                    let mut qpath = trait_ref.clone();
                    let position = qpath.segments.len();
                    qpath.segments.extend(path.segments.iter().skip(1).cloned());
                    *i = Type::Path(TypePath {
                        qself: Some(QSelf {
                            lt_token: Default::default(),
                            ty: Box::new(self.0.ty.clone()),
                            position,
                            as_token: Some(Default::default()),
                            gt_token: Default::default(),
                        }),
                        path: qpath,
                    });
                }
            }
        }
        syn::visit_mut::visit_type_mut(self, i)
    }
}

impl SelfSubst<'_> {
    fn parenthesize_pointee(&self, elem: &mut Type) {
        if matches!(elem, Type::TraitObject(object) if object.bounds.len() > 1) {
            parenthesized(elem);
        }
    }
}

fn witness_name(id: u64, j: usize) -> Ident {
    ident(&format!("__tl_w_{}_{}", id, j))
}

/// How the implementor of a trait is named in the function that a position becomes.
#[derive(Clone, Copy, PartialEq)]
enum Implementor {
    /// A type parameter of the function, `__Self: ?Sized + Trait<..>` (the witness).
    Param,
    /// The type parameter `__Self` of the reverse trait: a predicate `__Self: Trait<..>` of the
    /// method (the trait of the Leaker's crate, [`reverse_trait()`]).
    Where,
    /// The host, which `Self` is replaced by (the method of the Referrer's impl of the reverse trait).
    Fixed,
}

/// The generics and the type of the function that a position becomes (the witness, the check, a
/// method of the reverse trait): `Self` is what it is at the position, and each lifetime is in the
/// type (`pinned()`).
fn lowered(pos: &Position, implementor: Implementor) -> (Generics, Type) {
    let mut ty = pos.ty.clone();
    let mut generics = merge_generics(&pos.layers);
    if let Some(sub) = &pos.self_sub {
        SelfSubst(sub).visit_type_mut(&mut ty);
        SelfSubst(sub).visit_generics_mut(&mut generics);
        if sub.implied {
            let self_ty = &sub.ty;
            ty = parse_quote!((::core::marker::PhantomData<#self_ty>, #ty));
        }
        if sub.bound {
            let trait_ref = sub.trait_ref.as_ref().unwrap();
            match implementor {
                Implementor::Param => generics
                    .params
                    .push(parse_quote!(__Self: ?::core::marker::Sized + #trait_ref)),
                Implementor::Where => generics
                    .make_where_clause()
                    .predicates
                    .push(parse_quote!(__Self: #trait_ref)),
                Implementor::Fixed => (),
            }
        }
    }
    let ty = pinned(&generics, ty);
    (generics, ty)
}

/// `<vis> fn __tl_w_<id>_<j><generics>() -> PhantomData<*mut ty> where ..` with `tail` after it: the
/// body of the witness, of the default in the reverse trait and of its impl.
fn method(
    id: u64,
    j: usize,
    pos: &Position,
    implementor: Implementor,
    vis: TokenStream,
) -> TokenStream {
    let (generics, ty) = lowered(pos, implementor);
    let name = witness_name(id, j);
    let params = &generics.params;
    let where_clause = &generics.where_clause;
    let invariant = invariant_in(ty);
    quote! {
        #[allow(non_snake_case, dead_code)]
        #vis fn #name<#params>() -> ::core::marker::PhantomData<#invariant> #where_clause {
            ::core::marker::PhantomData
        }
    }
}

/// `pub fn __tl_w_<id>_<j><generics>() -> PhantomData<ty>`, with the generics around the position.
pub(crate) fn witness_fn(id: u64, j: usize, pos: &Position) -> TokenStream {
    method(id, j, pos, Implementor::Param, quote!(pub))
}

/// The name of the trait that has the witness of each position as a method (with its body as the
/// default), in the module of the witnesses: the Referrer's crate implements it for a type of its
/// own with the methods of the copy, and rustc compares each with the original's (see
/// [`reverse_impls()`]). The trait of a trait is generic over the implementor, `__Self: ?Sized`.
fn reverse_trait(id: u64) -> Ident {
    ident(&format!("__TlRev_{}", id))
}

/// `*mut ty`: invariant in `ty`. `PhantomData<ty>` is covariant, so a Referrer's type with a
/// shorter lifetime (`&'a u8` for `&'static u8`, `dyn X + 'a` for `+ 'static`) in a covariant
/// position would pass for the original type. With `*mut`, the witness and the check compare the
/// types for equality, lifetimes included: each fails if the other's type is not the same.
pub(crate) fn invariant_in(mut ty: Type) -> Type {
    // `*mut dyn A + B` is ambiguous.
    if matches!(&ty, Type::TraitObject(object) if object.bounds.len() > 1) {
        parenthesized(&mut ty);
    }
    parse_quote!(*mut #ty)
}

/// Finds an elided lifetime that the witness cannot name: one outside the sugar of `Fn` and a
/// function pointer, where it is the binder's.
struct Elided(bool);

impl<'ast> Visit<'ast> for Elided {
    fn visit_type_reference(&mut self, i: &'ast TypeReference) {
        if i.lifetime.is_none() {
            self.0 = true;
        }
        syn::visit::visit_type_reference(self, i)
    }
    fn visit_lifetime(&mut self, i: &'ast Lifetime) {
        if i.ident == "_" {
            self.0 = true;
        }
    }
    fn visit_type_bare_fn(&mut self, _: &'ast TypeBareFn) {}
    fn visit_parenthesized_generic_arguments(&mut self, _: &'ast ParenthesizedGenericArguments) {}
}

/// Whether `output` has a std type whose lifetime is elided by its path (`::core::cell::Ref<u8>`,
/// F133): the output takes it from the inputs as if it were written.
fn hides_lifetime(output: &ReturnType) -> bool {
    struct Hides(bool);
    impl<'ast> Visit<'ast> for Hides {
        fn visit_path(&mut self, i: &'ast Path) {
            const NAMES: &[&str] = &[
                "Ref",
                "RefMut",
                "Iter",
                "IterMut",
                "Chars",
                "CharIndices",
                "Bytes",
                "Cow",
                "Split",
                "Lines",
            ];
            if let Some(last) = i.segments.last() {
                let named = matches!(&last.arguments, PathArguments::AngleBracketed(args)
                    if args.args.iter().any(|arg| matches!(arg, GenericArgument::Lifetime(_))));
                self.0 |= NAMES.contains(&last.ident.to_string().as_str()) && !named;
            }
            syn::visit::visit_path(self, i)
        }
        fn visit_type_bare_fn(&mut self, _: &'ast TypeBareFn) {}
        fn visit_parenthesized_generic_arguments(
            &mut self,
            _: &'ast ParenthesizedGenericArguments,
        ) {
        }
    }
    let mut hides = Hides(false);
    hides.visit_return_type(output);
    hides.0
}

fn has_elided(ty: &Type) -> bool {
    let mut elided = Elided(false);
    elided.visit_type(ty);
    elided.0
}

/// Whether a type or a path names a lifetime, or a reference (an elided lifetime).
struct NamesLifetime(bool);

impl<'ast> Visit<'ast> for NamesLifetime {
    fn visit_lifetime(&mut self, _: &'ast Lifetime) {
        self.0 = true;
    }
    fn visit_type_reference(&mut self, _: &'ast TypeReference) {
        self.0 = true;
    }
}

/// Finds `Self` and `Self::A` in the inputs of a function pointer or of the sugar of `Fn(..)`
/// whose output has an elided lifetime, which elision takes from the inputs.
#[derive(Default)]
struct SelfInElidedInputs {
    /// How many signatures with such an output the visit is in the inputs of.
    depth: usize,
    /// `Self` is in the inputs.
    bare: bool,
    /// `Self::A` is in the inputs.
    assoc: bool,
}

impl SelfInElidedInputs {
    fn signature<'ast>(
        &mut self,
        inputs: impl IntoIterator<Item = &'ast Type>,
        output: &'ast ReturnType,
    ) {
        let mut elided = Elided(false);
        elided.visit_return_type(output);
        let counts = usize::from(elided.0 || hides_lifetime(output));
        self.depth += counts;
        for input in inputs {
            self.visit_type(input);
        }
        self.depth -= counts;
        self.visit_return_type(output);
    }
}

impl<'ast> Visit<'ast> for SelfInElidedInputs {
    fn visit_type_bare_fn(&mut self, i: &'ast TypeBareFn) {
        self.signature(i.inputs.iter().map(|arg| &arg.ty), &i.output)
    }
    fn visit_parenthesized_generic_arguments(&mut self, i: &'ast ParenthesizedGenericArguments) {
        self.signature(&i.inputs, &i.output)
    }
    fn visit_type_path(&mut self, i: &'ast TypePath) {
        if self.depth > 0 && i.qself.is_none() && i.path.leading_colon.is_none() {
            if let Some(first) = i.path.segments.first().filter(|seg| seg.ident == "Self") {
                if i.path.segments.len() == 1 {
                    self.bare |= first.arguments.is_none();
                } else {
                    self.assoc = true;
                }
            }
        }
        syn::visit::visit_type_path(self, i)
    }
}

/// Whether the witness and the check of a position cannot write its `Self` out. They replace `Self`
/// by the type it is at the position (`SelfSubst`), and `Self::A` by `<Ty as Trait>::A`. Where that
/// has lifetimes (the type itself `S<'a>`, the self type of an impl, the lifetime parameters of
/// the trait), a function pointer or `Fn(..)` with `Self` or `Self::A` in its inputs and an elided
/// output has more input lifetimes than the original: rustc cannot tell which one the output has
/// (E0106, F15). The position is not compared, like one with an elided lifetime (`has_elided()`).
/// The library does not rewrite `Self` this way: the Repeater's impl for the implementors writes
/// `Self::A` as `<__S>::A`, and the Leaker rejects an item whose copy would, or leaks the whole
/// signature (`Visitor::with_self()`, F15).
fn self_breaks_elision(pos: &Position) -> bool {
    let sub = match &pos.self_sub {
        Some(sub) => sub,
        None => return false,
    };
    // The witness and the check have the generics around the position too.
    let mut found = SelfInElidedInputs::default();
    found.visit_type(&pos.ty);
    for layer in &pos.layers {
        found.visit_generics(layer);
    }
    let ty_lifetimes = || {
        let mut names = NamesLifetime(false);
        names.visit_type(&sub.ty);
        names.0
    };
    let trait_lifetimes = || {
        let mut names = NamesLifetime(false);
        if let Some(trait_ref) = &sub.trait_ref {
            names.visit_path(trait_ref);
        }
        names.0
    };
    (found.bare && ty_lifetimes()) || (found.assoc && (ty_lifetimes() || trait_lifetimes()))
}

/// Finds an argument-position `impl Trait`: its type is not a type that a witness can return.
struct HasImplTrait(bool);

impl<'ast> Visit<'ast> for HasImplTrait {
    fn visit_type_impl_trait(&mut self, _: &'ast TypeImplTrait) {
        self.0 = true;
    }
}

fn has_impl_trait(ty: &Type) -> bool {
    let mut found = HasImplTrait(false);
    found.visit_type(ty);
    found.0
}

/// Whether a position has no witness: it has an elided lifetime or an `impl Trait`, or `Self`
/// cannot be written out in it.
fn has_no_witness(pos: &Position) -> bool {
    has_elided(&pos.ty) || has_impl_trait(&pos.ty) || self_breaks_elision(pos)
}

// ---------------------------------------------------------------------------------------------
// The Referrer's side: rewriting a copy.
// ---------------------------------------------------------------------------------------------

/// Builds the path through the Repeater for an entry.
struct Projector<'a> {
    referrer: &'a Referrer,
    /// The Repeater of the Leaker, as the copy names it.
    projection: DigitProjection,
    /// The path of the Repeater module and the Leaker's id, which `projection` holds.
    module: Path,
    id: u64,
    root_params: Punctuated<GenericParam, Token![,]>,
    root_args: Vec<GenericArgument>,
    /// Writes the types at the site of `root_params` and `root_args`, which does not change.
    writer: std::cell::RefCell<crate::SiteWriter>,
    /// `Self` of an entry whose context bounds `Self` by the trait: the host type.
    bound_self: Option<Type>,
    /// `Self` of an entry whose context says what `Self` is: the type, as the Referrer names it.
    type_self: Option<Type>,
    /// The entries that the copy replaced.
    used: std::cell::RefCell<std::collections::BTreeSet<EntryId>>,
}

impl Projector<'_> {
    fn project(&self, ix: EntryId, context: &Context) -> Result<Type> {
        let self_ty: Type = match context.self_ty.as_ref() {
            Some(SelfRequirement::Bound(_)) => self
                .bound_self
                .clone()
                .ok_or_else(|| Error::new(Span::call_site(), "test macro: no host for Self"))?,
            Some(SelfRequirement::Type(_)) => self
                .type_self
                .clone()
                .ok_or_else(|| Error::new(Span::call_site(), "test macro: no type for Self"))?,
            // The default of a parameter of a trait analyzed as the item itself, or nested in the
            // analyzed syntax, whose generics have a bound that names `Self` (`trait Tr<T:
            // AsRef<Self>, U = Rel<T>>`): the Leaker analyzed it without `Self`, and the entry is
            // for any type that the bound holds for. The implementor is the host, which has it
            // (`T: AsRef<Host>`), not `()`.
            _ if !crate::needs_self(self.referrer, self.id, ix) => parse_quote!(()),
            _ if self.bound_self.is_some() && names_self(&context.generics) => {
                self.bound_self.clone().unwrap()
            }
            _ => parse_quote!(()),
        };
        self.project_with(ix, context, self_ty)
    }

    fn project_with(&self, ix: EntryId, context: &Context, self_ty: Type) -> Result<Type> {
        self.used.borrow_mut().insert(ix);
        // The entry by its own generics, then the arguments of the site in one pass: the type of
        // `Self` is written with the generics of the item (`Name<'a, T>`) too.
        let projection = self.projection.type_of(&self_ty, context, ix)?;
        Ok(self.writer.borrow_mut().write_type(&projection)?)
    }
}

/// The nested structs, enums and unions of `item` (`type_with_params()` as text) with the `mod` items
/// between the module that the Visitor's context is in and each, for [`nested_self()`].
fn nested_adts(item: &Item) -> Vec<(String, Vec<Ident>)> {
    #[derive(Default)]
    struct Adts {
        modules: Vec<Ident>,
        found: Vec<(String, Vec<Ident>)>,
    }
    impl Adts {
        fn add(&mut self, ident: &Ident, generics: &Generics) {
            // As the requirement writes it: `S`, not `S<>`, for no generics.
            let text = if generics.params.is_empty() {
                quote!(#ident).to_string()
            } else {
                let ty = type_with_params(ident, generics);
                quote!(#ty).to_string()
            };
            self.found.push((text, self.modules.clone()));
        }
    }
    impl<'ast> Visit<'ast> for Adts {
        fn visit_item_mod(&mut self, i: &'ast ItemMod) {
            self.modules.push(i.ident.clone());
            syn::visit::visit_item_mod(self, i);
            self.modules.pop();
        }
        fn visit_item_struct(&mut self, i: &'ast ItemStruct) {
            self.add(&i.ident, &i.generics);
            syn::visit::visit_item_struct(self, i);
        }
        fn visit_item_enum(&mut self, i: &'ast ItemEnum) {
            self.add(&i.ident, &i.generics);
            syn::visit::visit_item_enum(self, i);
        }
        fn visit_item_union(&mut self, i: &'ast ItemUnion) {
            self.add(&i.ident, &i.generics);
            syn::visit::visit_item_union(self, i);
        }
    }
    let mut adts = Adts::default();
    adts.visit_item(item);
    adts.found
}

/// The closure of `Visitor::with_nested_self()`: the self type that the Repeater's impl of an entry
/// that depends on the own `Self` of a nested item is for, in the Referrer's crate. The copy cannot
/// name it as `Self`: a struct, an enum or a union is `base::<modules>::Name<args>` (the Leaker's),
/// and a trait is the host. `base` is the module of the Leaker's crate that the Visitor's context is
/// in. A nested impl has none (its self type would have to be written out in the Leaker's crate,
/// which the generator does not make), nor has a name that two nested items have: the entries are
/// left as written then, and the Referrer's crate does not compile.
fn nested_self<'a>(
    projector: &'a Projector<'a>,
    base: &'a Path,
    adts: &'a [(String, Vec<Ident>)],
) -> impl FnMut(&SelfRequirement) -> Option<Type> + 'a {
    move |requirement| match requirement {
        SelfRequirement::Bound(_) => projector.bound_self.clone(),
        SelfRequirement::Type(Type::Path(TypePath { qself: None, path })) => {
            let name = quote!(#path).to_string();
            let mut found = adts.iter().filter(|(text, _)| *text == name);
            let (_, modules) = found.next()?;
            if found.next().is_some() {
                return None;
            }
            let mut full = base.clone();
            full.segments
                .extend(modules.iter().cloned().map(PathSegment::from));
            full.segments.extend(path.segments.iter().cloned());
            Some(Type::Path(TypePath {
                qself: None,
                path: full,
            }))
        }
        _ => None,
    }
}

/// Finishes a copy that the Visitor has written: each path through the Repeater that it wrote,
/// `<Self as Repeater::Repeater{N}<..>>::Type`, is written again for what the Leaker's impl of
/// the entry is for in this crate, with the arguments of the site.
///
/// The Visitor does not know that type. The Leaker's impl of an entry that names `Self` is for the
/// Leaker's own type or for the implementor of its trait (`Bound`), and the `Self` of the copy is
/// neither where a trait is declared again (`<Name>Copy`: its `Self` has not the Leaker's trait),
/// nor in an impl (a check has no `Self`). So the host of a trait and the type of an impl (its
/// alias, [`self_alias_type()`]) are written here, as the closure of the Visitor wrote them before
/// it held the `Projection`, and the entries that need no `Self` are for `()` (the host `()`). The
/// entries that depend on the own `Self` of a nested item are not touched when they are for its
/// own type (`Type`, `Bound`): `Visitor::with_nested_self()` wrote those ([`nested_self()`]). The
/// site is the instantiation of the item or the placeholder of a default (`rewrite_defaults()`):
/// its arguments go into the entry's arguments ([`substitute_type()`](crate::substitute_type)),
/// which the Visitor, which writes the item by its own generics, does not do. Every call it finds
/// is an entry that the copy replaced (`Projector::used`).
///
/// It also checks what the Visitor wrote outside the nested items: the call is what
/// `DigitProjection::type_of()` writes for the entry, with `Self` (or the host that `with_self()`
/// was given) as the self type.
struct Finish<'a> {
    projector: &'a Projector<'a>,
    /// What the Visitor was given for `Self` (`Visitor::with_self()`) outside nested items.
    host: Option<&'a Type>,
    /// How many items the visit is in, as the Visitor counts them: a nested item that declares
    /// `Self` has one of its own if this is not 0.
    depth: usize,
    /// In a nested item that has a `Self` of its own.
    nested: bool,
    /// The first error.
    error: Option<Error>,
}

impl<'a> Finish<'a> {
    /// `nested_item`: the visited item is a nested item of the scope `nested`.
    fn new(projector: &'a Projector<'a>, host: Option<&'a Type>, nested_item: bool) -> Self {
        Finish {
            projector,
            host,
            depth: usize::from(nested_item),
            nested: false,
            error: None,
        }
    }

    /// Visits what is in an item, which counts one more, and has a `Self` of its own if it declares
    /// one and is nested.
    fn within(&mut self, declares: bool, visit: impl FnOnce(&mut Self)) {
        let outer = self.nested;
        if self.depth > 0 && declares {
            self.nested = true;
        }
        self.depth += 1;
        visit(self);
        self.depth -= 1;
        self.nested = outer;
    }

    /// Whether `ty` is a path that the Visitor wrote through this Repeater: the entry it is for.
    fn written(&self, ty: &Type) -> Option<EntryId> {
        let (id, entry, path) = crate::projected_entry(ty)?;
        (id == self.projector.id && path == self.projector.module).then_some(entry)
    }

    fn finish(&mut self, ty: &mut Type, ix: EntryId) -> Result<()> {
        let projector = self.projector;
        let context = crate::entry_context(projector.referrer, ix);
        // What the hook wrote in a nested item: its own type, which the visitor does not decide.
        let hooked = self.nested
            && matches!(
                context.self_ty,
                Some(SelfRequirement::Type(_) | SelfRequirement::Bound(_))
            );
        if hooked {
            projector.used.borrow_mut().insert(ix);
            *ty = projector.writer.borrow_mut().write_type(ty)?;
            return Ok(());
        }
        // What the Visitor wrote: `DigitProjection::type_of()` with `Self`, or with the host given
        // to it.
        let of = |self_ty: &Type| projector.projection.type_of(self_ty, context, ix);
        let written = of(&parse_quote!(Self))?;
        let hosted = match self.host {
            Some(host) if !self.nested => Some(of(host)?),
            _ => None,
        };
        if *ty != written && hosted.as_ref() != Some(&*ty) {
            return Err(Error::new(
                Span::call_site(),
                format!(
                    "the visitor wrote `{}` for the entry {}, but `DigitProjection::type_of()` writes `{}`",
                    quote!(#ty),
                    ix,
                    quote!(#written)
                ),
            ));
        }
        *ty = match context.self_ty {
            // An entry for any type: the copy's own type, `Self`.
            Some(SelfRequirement::Any) if self.nested => {
                projector.project_with(ix, context, parse_quote!(Self))?
            }
            _ => projector.project(ix, context)?,
        };
        Ok(())
    }
}

impl VisitMut for Finish<'_> {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        let ix = match self.written(ty) {
            Some(ix) => ix,
            None => return syn::visit_mut::visit_type_mut(self, ty),
        };
        // An entry the copy cannot write is left as the Visitor wrote it: the check of the item
        // reports it (a nested item inside a module or a block cannot write its `Self`).
        if let Err(error) = self.finish(ty, ix) {
            self.error.get_or_insert(error);
        }
    }

    fn visit_item_mut(&mut self, item: &mut Item) {
        match item {
            Item::Mod(_) => {
                let outer = std::mem::take(&mut self.nested);
                self.depth += 1;
                syn::visit_mut::visit_item_mut(self, item);
                self.depth -= 1;
                self.nested = outer;
            }
            Item::Struct(_) | Item::Enum(_) | Item::Union(_) | Item::Trait(_) | Item::Impl(_) => {
                self.within(true, |this| syn::visit_mut::visit_item_mut(this, item))
            }
            Item::TraitAlias(_) | Item::Type(_) | Item::Fn(_) => {
                self.within(false, |this| syn::visit_mut::visit_item_mut(this, item))
            }
            _ => syn::visit_mut::visit_item_mut(self, item),
        }
    }
}

struct Rewritten {
    item: Item,
    /// The name of the host type of a trait.
    host: Option<Ident>,
    /// The host is `dyn <host>`, an unsized type (the implementor of the trait is not `Sized`).
    dyn_host: bool,
    /// The host is `<host><'host>` (`Args::host_lifetime`).
    host_lifetime: bool,
    /// The entries that the copy replaced through the Repeater.
    used: std::collections::BTreeSet<EntryId>,
}

/// The host type: a unit struct `Host`, `Host<'host>` with `lifetime`, or `dyn Host + 'static` if
/// the implementor must be unsized.
fn host_type(host: &Ident, dyn_host: bool, lifetime: bool) -> Type {
    if dyn_host {
        parse_quote!(dyn #host + 'static)
    } else if lifetime {
        parse_quote!(#host<'host>)
    } else {
        parse_quote!(#host)
    }
}

/// Visits `item`, a nested item of the scope `nested`, inside a module, where the visitor takes it
/// for a nested item with a `Self` of its own (it takes the outermost item for the scope itself),
/// and returns a file of the visited item.
fn visit_nested(visitor: &mut impl VisitMut, item: Item) -> File {
    let mut wrapper: ItemMod = parse_quote!(
        mod __tl_nested {}
    );
    wrapper.content = Some((Default::default(), vec![item]));
    let mut file = File {
        shebang: None,
        attrs: Vec::new(),
        items: vec![Item::Mod(wrapper)],
    };
    visitor.visit_file_mut(&mut file);
    let items = match file.items.remove(0) {
        Item::Mod(ItemMod {
            content: Some((_, items)),
            ..
        }) => items,
        _ => unreachable!("the wrapper is a module"),
    };
    File {
        shebang: None,
        attrs: Vec::new(),
        items,
    }
}

/// The path of the Repeater, from the path of a module of the Leaker's crate.
fn repeater_path(leaker_path: &Path) -> Path {
    let mut repeater = leaker_path.clone();
    repeater.segments = repeater.segments.iter().take(1).cloned().collect();
    repeater.segments.push(ident("Repeater").into());
    repeater
}

/// Rewrites a copy of `item`, which is in the module `leaker_path` of the Leaker's crate.
fn rewrite(
    referrer: &Referrer,
    context: ContextId,
    item: &Item,
    args: &Args,
    leaker_path: &Path,
    dyn_host: bool,
) -> Result<Rewritten> {
    rewrite_with(
        referrer,
        context,
        item,
        args,
        leaker_path,
        dyn_host,
        None,
        None,
        false,
    )
}

/// [`rewrite()`] for a use of the item at an instantiation of its generics (`inst`: the entries are
/// written with its arguments, the host of a trait is its own), or inside a module or a block that
/// declares names (`wrap`: the copy is the item, as the visitor leaves it there). With
/// `instance_host` the host of a trait is that of the instantiation, as with `inst`.
#[allow(clippy::too_many_arguments)]
fn rewrite_with(
    referrer: &Referrer,
    context: ContextId,
    item: &Item,
    args: &Args,
    leaker_path: &Path,
    dyn_host: bool,
    inst: Option<&Instance>,
    wrap: Option<&Wrap>,
    instance_host: bool,
) -> Result<Rewritten> {
    let repeater = repeater_path(leaker_path);
    let generics = match item {
        Item::Struct(i) => Some(&i.generics),
        Item::Enum(i) => Some(&i.generics),
        Item::Union(i) => Some(&i.generics),
        Item::Trait(i) => Some(&i.generics),
        Item::Impl(i) => Some(&i.generics),
        _ => None,
    };
    let id = args.repeater_id();
    let root_params: Punctuated<GenericParam, Token![,]> =
        generics.map(|g| g.params.clone()).unwrap_or_default();
    // The arguments of an instantiation are not written here: the visitor writes the entries by
    // the names of their generics, and the position of the copy gets the arguments in one pass
    // at the site (`instance_check_fn()`, `substituted_trait()`: `substitute_type()`), which
    // names the lifetime that an argument adds to the inputs of an elided signature (F70).
    let root_args: Vec<GenericArgument> = generics.map(identity_args).unwrap_or_default();
    let mut projector = Projector {
        referrer,
        projection: crate::projection(repeater.clone(), id),
        module: repeater,
        id,
        writer: crate::SiteWriter::new(crate::answers(&root_params, &root_args), None).into(),
        root_params,
        root_args,
        bound_self: None,
        type_self: None,
        used: Default::default(),
    };
    let host = matches!(item, Item::Trait(_)).then(|| match inst {
        Some(inst) => inst.host(),
        None if instance_host => ident(&format!("Host{}I", args.id)),
        None => ident(&format!("Host{}", args.id)),
    });
    // The host of an instantiation is its own, with no lifetime.
    let host_lifetime = args.host_lifetime && inst.is_none() && !instance_host && !args.nested();
    let mut self_ty = None;
    match item {
        Item::Struct(_) | Item::Enum(_) | Item::Union(_) => {
            let (name, generics) = match item {
                Item::Struct(i) => (&i.ident, &i.generics),
                Item::Enum(i) => (&i.ident, &i.generics),
                Item::Union(i) => (&i.ident, &i.generics),
                _ => unreachable!(),
            };
            let args = match inst {
                Some(inst) => inst.completed.clone(),
                None => identity_args(generics),
            };
            let ty: Type = parse_quote!(#leaker_path::#name<#(#args),*>);
            projector.type_self = Some(ty.clone());
            self_ty = Some(ty);
        }
        Item::Trait(_) => {
            // `Self` is the host in the copy, which is an impl for it.
            let ty = host_type(host.as_ref().unwrap(), dyn_host, host_lifetime);
            projector.bound_self = Some(ty.clone());
            // A host with a lifetime is given to the Visitor, which writes it for `Self`.
            self_ty = host_lifetime.then_some(ty);
        }
        Item::Impl(i) => {
            // The Leaker leaks no self type: the copy names the Leaker's by its alias.
            projector.type_self = Some(self_alias_type(args.id, i, leaker_path));
        }
        _ => (),
    }
    let error;
    let mut rewritten = item.clone();
    if let (Item::Impl(copy), Some(self_ty)) = (&mut rewritten, &projector.type_self) {
        *copy.self_ty = self_ty.clone();
    }
    {
        // The module of the Leaker's crate that the item is in.
        let base = leaker_path.clone();
        let visitor = referrer.visitor(context, &projector.projection);
        // The item of a scope `nested` is a nested item, which has a `Self` of its own.
        let host = match (&self_ty, args.nested()) {
            (Some(self_ty), false) => Some(self_ty),
            _ => None,
        };
        let visitor = match host {
            Some(host) => visitor.with_self(host.clone()),
            None => visitor,
        };
        // A struct, an enum, a union or a trait nested in the module (the item of a scope `nested`)
        // has a `Self` of its own, whose entries for its own type the hook writes.
        let adts = nested_adts(item);
        let mut visitor = visitor.with_nested_self(nested_self(&projector, &base, &adts));
        let mut finish = Finish::new(&projector, host, args.nested());
        match &mut rewritten {
            // The item inside a module or a block that declares names (`shadow_check()`).
            other if wrap.is_some() => {
                let wrap = wrap.unwrap();
                let mut file = File {
                    shebang: None,
                    attrs: Vec::new(),
                    items: vec![
                        wrap.around(std::mem::replace(other, Item::Verbatim(TokenStream::new())))
                    ],
                };
                visitor.visit_file_mut(&mut file);
                finish.visit_file_mut(&mut file);
                *other = wrap.inside(file.items.remove(0));
            }
            other if args.nested() => {
                let item = std::mem::replace(other, Item::Verbatim(TokenStream::new()));
                let mut file = visit_nested(&mut visitor, item);
                finish.visit_file_mut(&mut file);
                *other = file.items.remove(0);
            }
            other => {
                visitor.visit_item_mut(other);
                finish.visit_item_mut(other);
            }
        }
        error = finish.error;
    }
    // An item nested in a module or a block has a `Self` of its own: an impl cannot write it.
    if let (Some(e), None) = (error, wrap) {
        return Err(e);
    }
    if let (true, Item::Trait(original), Item::Trait(copy)) = (args.redeclare, item, &mut rewritten)
    {
        if !matches!(args.scope.as_str(), "" | "nested") {
            return Err(Error::new(
                Span::call_site(),
                "test macro: `redeclare` is for a trait analyzed as the item itself and for the traits of a scope `nested`",
            ));
        }
        rewrite_defaults(
            referrer,
            context,
            original,
            copy,
            &projector,
            (leaker_path, args.nested()),
        )?;
    }
    Ok(Rewritten {
        item: rewritten,
        host,
        dyn_host,
        host_lifetime,
        used: projector.used.into_inner(),
    })
}

// ---------------------------------------------------------------------------------------------
// Use sites with arguments, and names that hide entries.
// ---------------------------------------------------------------------------------------------

/// The choices of the macro, from the seed that the invocation carries (splitmix64).
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

/// What the macro counted of the copy (`inst`, `shadow`): a line on its stderr, which cargo passes on
/// and `tests/prop_cross_crate` reads: `TLCOUNT <what> <id> <n>`. (A lint of the output does not
/// reach it: the lints are not reported for the output of a macro of another crate.)
fn counted(what: &str, id: u64, n: usize) {
    eprintln!("TLCOUNT {} {} {}", what, id, n);
}

/// F125's counter: the relative paths that the final copy `copy` writes as written that no error of
/// the analysis lists and that no place of the Leaker's rule vouches for
/// ([`crate::cut::unlisted_paths()`]). `TLCOUNT <what> <id> <n>` for every copy, and, if there are
/// any, `TLLIST <what> <crate> <id> <path>;..` that `tests/prop_cross_crate` prints with the item. Not
/// a failure: the Leaker neither leaked those paths nor reported them, and the copy relies on them.
fn count_unlisted(what: &str, args: &Args, errors: &[ErrorItem], copy: &Item) {
    let fragments_only = args.scope == "impl";
    let mut unlisted =
        crate::cut::unlisted_paths(copy, errors, &config_of(args, None), fragments_only);
    // The host `Host<'host>` that `with_self()` writes is the copy's own (`Args::host_lifetime`).
    let host = format!("Host{}", args.id);
    unlisted.retain(|path| !(args.host_lifetime && *path == host));
    counted(what, args.id, unlisted.len());
    if !unlisted.is_empty() {
        eprintln!(
            "TLLIST {} {} {} {}",
            what,
            std::env::var("CARGO_PKG_NAME").unwrap_or_default(),
            args.id,
            unlisted.join(";")
        );
    }
}

/// The name of a generic parameter: `'a`, `T` or `N`.
fn param_name(param: &GenericParam) -> String {
    match param {
        GenericParam::Lifetime(l) => l.lifetime.to_string(),
        GenericParam::Type(t) => t.ident.to_string(),
        GenericParam::Const(c) => c.ident.to_string(),
    }
}

/// How many times the tokens name `name` as an identifier.
fn count_name(tokens: TokenStream, name: &str) -> usize {
    tokens
        .into_iter()
        .map(|tree| match tree {
            proc_macro2::TokenTree::Ident(ident) => usize::from(ident == name),
            proc_macro2::TokenTree::Group(group) => count_name(group.stream(), name),
            _ => 0,
        })
        .sum()
}

/// Replaces the host of an instantiation (`Host`, or `dyn Host + 'static`) by `__X`, wherever it
/// visits: the arguments as they are for another implementor of the trait.
struct HostAs<'a>(&'a Ident);

impl VisitMut for HostAs<'_> {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        let is_host = match &*ty {
            Type::Path(TypePath { qself: None, path }) => path.is_ident(self.0),
            Type::TraitObject(object) => object
                .bounds
                .iter()
                .any(|bound| matches!(bound, TypeParamBound::Trait(t) if t.path.is_ident(self.0))),
            _ => false,
        };
        if is_host {
            *ty = parse_quote!(__X);
        } else {
            syn::visit_mut::visit_type_mut(self, ty)
        }
    }
}

/// Maps the lifetimes of an instantiation (`'a` to `'static` or `'q0`) wherever it visits.
struct MapLifetimes<'a>(&'a [(Lifetime, Lifetime)]);

impl VisitMut for MapLifetimes<'_> {
    fn visit_lifetime_mut(&mut self, lifetime: &mut Lifetime) {
        if let Some((_, to)) = self.0.iter().find(|(from, _)| from == lifetime) {
            *lifetime = to.clone();
        }
    }
}

/// The marker traits and comparisons that every type of [`concrete_type()`] has: a parameter whose
/// bounds are these and lifetimes can be given any of them.
const FRIENDLY: &[&str] = &[
    "Sized",
    "Clone",
    "Copy",
    "Debug",
    "Default",
    "Send",
    "Sync",
    "Unpin",
    "PartialEq",
    "Eq",
    "PartialOrd",
    "Ord",
];

/// Adds the names of the bounds to `traits`, or says that one is not one of [`FRIENDLY`]
/// (`?Sized` is written `?Sized`).
fn friendly_bounds<'a>(
    bounds: impl IntoIterator<Item = &'a TypeParamBound>,
    traits: &mut std::collections::BTreeSet<String>,
) -> bool {
    for bound in bounds {
        match bound {
            TypeParamBound::Lifetime(_) => (),
            TypeParamBound::Trait(tb) if tb.lifetimes.is_none() && tb.paren_token.is_none() => {
                let seg = match tb.path.segments.last() {
                    Some(seg) if seg.arguments.is_none() => seg,
                    _ => return false,
                };
                let name = seg.ident.to_string();
                match tb.modifier {
                    TraitBoundModifier::Maybe(_) if name == "Sized" => {
                        traits.insert("?Sized".to_string());
                    }
                    TraitBoundModifier::None if FRIENDLY.contains(&name.as_str()) => {
                        traits.insert(name);
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    true
}

/// Looks for what the generics of an item need of a parameter `name` (`friendly_type()`,
/// `friendly_const()`): any bound or predicate of the item, at any level, that names it.
struct Needs<'a> {
    name: &'a Ident,
    /// The traits of the bounds on the parameter alone, if they are all of [`FRIENDLY`].
    traits: std::collections::BTreeSet<String>,
    /// A bound or a predicate names the parameter in another way.
    other: bool,
    /// A bound on the parameter alone is not one of [`FRIENDLY`].
    unfit: bool,
}

impl Needs<'_> {
    fn names(&self, node: impl ToTokens) -> bool {
        count_name(quote!(#node), &self.name.to_string()) > 0
    }
}

impl<'ast> Visit<'ast> for Needs<'_> {
    fn visit_predicate_type(&mut self, p: &'ast PredicateType) {
        let alone = matches!(&p.bounded_ty, Type::Path(TypePath { qself: None, path })
            if path.is_ident(self.name));
        if alone {
            if p.lifetimes.is_some() || !friendly_bounds(&p.bounds, &mut self.traits) {
                self.unfit = true;
            }
        } else if self.names(p) {
            self.other = true;
        }
    }

    fn visit_type_param(&mut self, t: &'ast TypeParam) {
        if t.ident == *self.name {
            if !friendly_bounds(&t.bounds, &mut self.traits) {
                self.unfit = true;
            }
        } else if self.names(&t.bounds) {
            self.other = true;
        }
    }

    fn visit_item_trait(&mut self, i: &'ast ItemTrait) {
        if self.names(&i.supertraits) {
            self.other = true;
        }
        syn::visit::visit_item_trait(self, i)
    }

    fn visit_trait_item_type(&mut self, i: &'ast TraitItemType) {
        if self.names(&i.bounds) {
            self.other = true;
        }
        syn::visit::visit_trait_item_type(self, i)
    }
}

/// Whether a bound or a predicate of the item names the parameter, other than its own declaration
/// (`T: Clone` in the generics): `U: Into<T>`, `where T: Clone` of a method.
fn bounded_elsewhere(item: &Item, param: &GenericParam) -> bool {
    let name = match param {
        GenericParam::Type(t) => &t.ident,
        GenericParam::Const(c) => &c.ident,
        GenericParam::Lifetime(_) => return false,
    };
    struct Elsewhere<'a>(&'a Ident, bool);
    impl<'ast> Visit<'ast> for Elsewhere<'_> {
        fn visit_predicate_type(&mut self, p: &'ast PredicateType) {
            self.1 |= count_name(quote!(#p), &self.0.to_string()) > 0;
        }
        fn visit_type_param(&mut self, t: &'ast TypeParam) {
            if t.ident != *self.0 {
                let bounds = &t.bounds;
                self.1 |= count_name(quote!(#bounds), &self.0.to_string()) > 0;
            }
        }
        fn visit_item_trait(&mut self, i: &'ast ItemTrait) {
            let supertraits = &i.supertraits;
            self.1 |= count_name(quote!(#supertraits), &self.0.to_string()) > 0;
            syn::visit::visit_item_trait(self, i)
        }
    }
    let mut found = Elsewhere(name, false);
    found.visit_item(item);
    found.1
}

/// The traits that the type parameter is bounded by, if it can be given a type of
/// [`concrete_type()`]: they are all of [`FRIENDLY`] (or lifetimes), and its name is in no other
/// bound or predicate of the item, in the generics or in a method (`U: Into<T>` and `Vec<T>:
/// Clone` need what they name, `T: Fn(A)` more than a type has).
fn friendly_type(item: &Item, t: &TypeParam) -> Option<std::collections::BTreeSet<String>> {
    let mut needs = Needs {
        name: &t.ident,
        traits: Default::default(),
        other: false,
        unfit: false,
    };
    needs.visit_item(item);
    (!needs.other && !needs.unfit).then_some(needs.traits)
}

/// A const parameter whose name is in no bound and no predicate of the item can be given any value.
fn friendly_const(item: &Item, c: &ConstParam) -> bool {
    let mut needs = Needs {
        name: &c.ident,
        traits: Default::default(),
        other: false,
        unfit: false,
    };
    needs.visit_item(item);
    !needs.other && !needs.unfit
}

/// A type that has the `traits` (the marker traits and comparisons of [`FRIENDLY`]): not a type
/// parameter, other than the generics (`Vec<u8>`, `(u8, u16)`), and unsized if `?Sized` allows it.
fn concrete_type(traits: &std::collections::BTreeSet<String>, draw: &mut Draw) -> Type {
    let mut choices: Vec<Type> = vec![
        parse_quote!(u8),
        parse_quote!(()),
        parse_quote!((u8, u16)),
        parse_quote!([u8; 2]),
        parse_quote!(&'static str),
        parse_quote!(bool),
        parse_quote!(char),
    ];
    if !traits.contains("Copy") {
        choices.push(parse_quote!(::std::vec::Vec<u8>));
        choices.push(parse_quote!(::std::string::String));
        choices.push(parse_quote!(::core::option::Option<u8>));
    }
    let unsized_ok = traits.contains("?Sized")
        && traits.iter().all(|t| {
            matches!(
                t.as_str(),
                "?Sized"
                    | "Debug"
                    | "PartialEq"
                    | "Eq"
                    | "PartialOrd"
                    | "Ord"
                    | "Send"
                    | "Sync"
                    | "Unpin"
            )
        });
    if unsized_ok {
        choices.push(parse_quote!(str));
        choices.push(parse_quote!([u8]));
    }
    choices.swap_remove(draw.below(choices.len()))
}

/// A type that holds a lifetime and has the marker traits and comparisons of [`FRIENDLY`], for a
/// parameter that [`friendly_type()`] allows: written into a function pointer or `Fn(..)` whose
/// output has an elided lifetime, it adds one to the inputs, which the copy must still name (the
/// `for<'e>` binder of the `Substitute`).
fn lifetime_type(draw: &mut Draw) -> Type {
    let mut choices: Vec<Type> = vec![
        parse_quote!(&'static str),
        parse_quote!((&'static str, u8)),
        parse_quote!(::core::option::Option<&'static str>),
        parse_quote!([&'static str; 2]),
        parse_quote!(&'static [u8]),
    ];
    choices.swap_remove(draw.below(choices.len()))
}

/// The lifetimes of the inputs of a signature as elision counts them: each elided one is its own,
/// the named ones count once. A function pointer or `Fn(..)` inside has its own, and so has a bound
/// with a `for<..>` binder for the lifetimes it declares.
#[derive(Default)]
struct SignatureLifetimes {
    elided: usize,
    named: Vec<Lifetime>,
    declared: Vec<Lifetime>,
}

impl<'ast> Visit<'ast> for SignatureLifetimes {
    fn visit_type_reference(&mut self, i: &'ast TypeReference) {
        if i.lifetime.is_none() {
            self.elided += 1;
        }
        syn::visit::visit_type_reference(self, i)
    }

    fn visit_lifetime(&mut self, i: &'ast Lifetime) {
        if i.ident == "_" {
            self.elided += 1;
        } else if !self.declared.contains(i) && !self.named.contains(i) {
            self.named.push(i.clone());
        }
    }

    fn visit_trait_bound(&mut self, i: &'ast TraitBound) {
        let outer = self.declared.len();
        if let Some(binder) = &i.lifetimes {
            for param in &binder.lifetimes {
                if let GenericParam::Lifetime(l) = param {
                    self.declared.push(l.lifetime.clone());
                }
            }
        }
        syn::visit::visit_trait_bound(self, i);
        self.declared.truncate(outer);
    }

    fn visit_type_bare_fn(&mut self, _: &'ast TypeBareFn) {}

    fn visit_parenthesized_generic_arguments(&mut self, _: &'ast ParenthesizedGenericArguments) {}
}

/// The names of the parameters among `names` that appear in the inputs of each signature of an item
/// (a function pointer, or the sugar of `Fn(..)`) whose output has an elided lifetime that the one
/// lifetime of its inputs gives: the signatures that a use site must keep valid by naming it
/// (the `Substitute`).
struct ElidedSignatures {
    names: Vec<String>,
    found: Vec<ElidedSignature>,
    /// The parameters named in the inputs of a signature whose output elides a lifetime that a path
    /// hides (`Fn(Chars, *const T) -> &u8`): the copy cannot name it, so an argument with a lifetime
    /// breaks it (F69).
    hidden: Vec<String>,
}

/// A signature that relies on elision and names type parameters in its inputs: which ones, and the
/// tokens of each input.
struct ElidedSignature {
    params: Vec<String>,
    inputs: Vec<String>,
}

impl ElidedSignatures {
    fn signature<'t>(
        &mut self,
        inputs: impl Iterator<Item = &'t Type> + Clone,
        output: &ReturnType,
    ) {
        let output = match output {
            ReturnType::Type(_, output) => output,
            ReturnType::Default => return,
        };
        let mut out = SignatureLifetimes::default();
        out.visit_type(output);
        if out.elided == 0 {
            return;
        }
        let mut lifetimes = SignatureLifetimes::default();
        for input in inputs.clone() {
            lifetimes.visit_type(input);
        }
        let shown = lifetimes.elided + lifetimes.named.len();
        if shown > 1 {
            return;
        }
        let named: Vec<String> = self
            .names
            .iter()
            .filter(|name| {
                inputs
                    .clone()
                    .any(|input| count_name(quote!(#input), name) > 0)
            })
            .cloned()
            .collect();
        if shown == 0 {
            // `Self` is the item at the use site, which holds every parameter: an argument with a
            // lifetime adds one to the inputs that a path hides.
            if inputs
                .clone()
                .any(|input| count_name(quote!(#input), "Self") > 0)
            {
                self.hidden.extend(self.names.iter().cloned());
            } else {
                self.hidden.extend(named);
            }
        } else if !named.is_empty() {
            self.found.push(ElidedSignature {
                params: named,
                inputs: inputs.map(|input| quote!(#input).to_string()).collect(),
            });
        }
    }
}

impl<'ast> Visit<'ast> for ElidedSignatures {
    fn visit_type_bare_fn(&mut self, i: &'ast TypeBareFn) {
        self.signature(i.inputs.iter().map(|arg| &arg.ty), &i.output);
        syn::visit::visit_type_bare_fn(self, i)
    }

    fn visit_parenthesized_generic_arguments(&mut self, i: &'ast ParenthesizedGenericArguments) {
        self.signature(i.inputs.iter(), &i.output);
        syn::visit::visit_parenthesized_generic_arguments(self, i)
    }
}

/// The signatures of `item` whose output elides a lifetime, with the type parameters of `generics`
/// they name in their inputs.
fn signatures_of(item: &Item, generics: &Generics) -> ElidedSignatures {
    let names: Vec<String> = generics
        .params
        .iter()
        .filter_map(|param| match param {
            GenericParam::Type(t) => Some(t.ident.to_string()),
            _ => None,
        })
        .collect();
    let mut found = ElidedSignatures {
        names,
        found: Vec::new(),
        hidden: Vec::new(),
    };
    found.visit_item(item);
    found
}

/// For each signature of `item` that relies on elision, the type parameters of `generics` it names
/// in its inputs.
fn elided_signatures(item: &Item, generics: &Generics) -> Vec<ElidedSignature> {
    signatures_of(item, generics).found
}

/// The type parameters of `generics` that a signature of `item` names in its inputs, whose output
/// elides a lifetime that a path hides: no type with a lifetime is given to them.
fn hidden_inputs(item: &Item, generics: &Generics) -> std::collections::HashSet<String> {
    signatures_of(item, generics).hidden.into_iter().collect()
}

/// The type parameters of `generics` that a signature of `item` which relies on elision names in its
/// inputs.
fn elided_inputs(item: &Item, generics: &Generics) -> std::collections::HashSet<String> {
    elided_signatures(item, generics)
        .into_iter()
        .flat_map(|signature| signature.params)
        .collect()
}

/// The pairs of a type parameter of `generics` and a signature of `item` that relies on elision and
/// names it in its inputs, where an argument with a lifetime breaks the copy unless it names the
/// elided lifetime (F69): a parameter that can be given any type ([`friendly_type()`]), with no path
/// hiding a lifetime of that signature ([`hidden_inputs()`]). With `replaced` (the tokens of each
/// entry that the copy replaced), only the signatures that have one in their inputs: the path
/// through the Repeater names the lifetime too (F70). A name for each pair.
fn elided_candidates(item: &Item, generics: &Generics, replaced: Option<&[String]>) -> Vec<String> {
    let hidden = hidden_inputs(item, generics);
    let friendly = |name: &String| {
        generics.params.iter().any(|param| match param {
            GenericParam::Type(t) => t.ident == *name && friendly_type(item, t).is_some(),
            _ => false,
        })
    };
    elided_signatures(item, generics)
        .into_iter()
        .filter(|signature| {
            replaced.is_none_or(|replaced| {
                signature
                    .inputs
                    .iter()
                    .any(|input| replaced.iter().any(|entry| input.contains(entry.as_str())))
            })
        })
        .flat_map(|signature| signature.params)
        .filter(|name| !hidden.contains(name) && friendly(name))
        .collect()
}

/// A value for a const parameter of the type `ty`, as an argument.
fn concrete_const(ty: &Type, draw: &mut Draw) -> GenericArgument {
    let text = match ty {
        Type::Path(TypePath { path, .. }) => path
            .segments
            .last()
            .map(|seg| seg.ident.to_string())
            .unwrap_or_default(),
        _ => String::new(),
    };
    let choices: &[&str] = match text.as_str() {
        "usize" => &["3", "0", "{ 2 + 1 }"],
        "bool" => &["true", "false"],
        "char" => &["'q'"],
        _ => &["7", "1"],
    };
    let value: Expr = parse_str(choices[draw.below(choices.len())]).unwrap();
    GenericArgument::Const(value)
}

/// A use of the item with arguments for its generics: `impl Tr<'static, u8, 3> for Host`, a field
/// of a `S<(u8, u16)>`, a method of `impl<T> S<T>` with a `T` of its own. The arguments are
///
/// - for a lifetime: `'static`, or a lifetime that the use site declares (`'q0`), all of them one
///   or the other;
/// - for a type parameter that only has marker bounds and appears in no other bound and predicate
///   ([`friendly_type()`]): a type of [`concrete_type()`], or one that holds a lifetime
///   ([`lifetime_type()`]) if a function pointer or `Fn(..)` whose output has an elided lifetime
///   names it in its inputs (always with `lifetime_args`, and with an entry in the inputs, [`elided_candidates()`]); for a
///   const parameter that appears
///   in no bound, a value; and otherwise the parameter itself, which the use site declares as the
///   item does;
/// - left out for the defaults at the end of the list (if no predicate or bound names them):
///   [`complete_defaults()`] gives them.
///
/// The copy is written with the arguments ([`DigitProjection::type_of()`],
/// [`substitute_type()`](crate::substitute_type)) and compared with the original at them: the
/// witness of each position is called with them.
pub(crate) struct Instance {
    id: u64,
    /// The generics of the item.
    params: Punctuated<GenericParam, Token![,]>,
    /// The arguments given, as the use site writes them (without the defaults it leaves out).
    given: Vec<GenericArgument>,
    /// All the arguments, the defaults completed.
    completed: Vec<GenericArgument>,
    /// What the use site declares: the parameters that it keeps, the lifetimes that it names, and
    /// the predicates that remain.
    declared: Generics,
    /// The lifetimes of the item and what they became.
    lifetimes: Vec<(Lifetime, Lifetime)>,
    /// The type and const parameters given a type or a value: they are not declared.
    concrete: std::collections::HashSet<String>,
    /// Writes the types at the use site ([`Instance::answers()`]) with `Self` left as it is.
    plain: std::cell::RefCell<Option<crate::SiteWriter>>,
}

impl Instance {
    /// The host of a trait at the instantiation: another one than the host of the generic copy,
    /// which implements the trait for any arguments.
    fn host(&self) -> Ident {
        ident(&format!("Host{}I", self.id))
    }

    /// The use site: the arguments of the parameters of the item.
    fn answers(&self) -> crate::Site {
        crate::answers(&self.params, &self.completed)
    }

    /// `ty` written at the use site, with `Self` left as it is: `substitute_type(ty, self.answers(),
    /// None)`, with the `Substitute` built once.
    fn write(&self, ty: &Type) -> std::result::Result<Type, DigitProjectionError> {
        let mut plain = self.plain.borrow_mut();
        let writer = plain.get_or_insert_with(|| crate::SiteWriter::new(self.answers(), None));
        writer.write_type(ty)
    }

    /// How many times a parameter that was given a type with a lifetime is named in the inputs of a
    /// signature of the item that relies on elision (a function pointer, `Fn(..)`): one for each
    /// pair. The copy at the instantiation must name the elided lifetime there. How many of them
    /// are in a signature that has an entry in its inputs that the copy replaced (`replaced`: the
    /// tokens of each): the path through the Repeater names the lifetime too. And how many pairs of
    /// each kind the generator could have made ([`elided_candidates()`]), those whose parameter
    /// the instantiation gives an argument: `[all, with_entry, all_candidates, entry_candidates]`.
    fn lifetime_args_in_elided_signatures(&self, item: &Item, replaced: &[String]) -> [usize; 4] {
        let generics = Generics {
            params: self.params.clone(),
            ..Default::default()
        };
        let holds_lifetime = |name: &String| {
            matches!(self.arg_of(name), Some(arg) if self.concrete.contains(name)
                && quote!(#arg).to_string().contains('\''))
        };
        let given = |name: &String| {
            self.params
                .iter()
                .position(|param| param_name(param) == *name)
                .is_some_and(|at| at < self.given.len())
        };
        let count = |pairs: &[String]| {
            (
                pairs.iter().filter(|name| holds_lifetime(name)).count(),
                pairs.iter().filter(|name| given(name)).count(),
            )
        };
        let (all, all_candidates) = count(&elided_candidates(item, &generics, None));
        let (with_entry, entry_pairs) = count(&elided_candidates(item, &generics, Some(replaced)));
        [all, with_entry, all_candidates, entry_pairs]
    }

    /// Sets what the use site declares from the generics of the copy (the entries in their bounds are
    /// replaced): the parameters that it keeps, the lifetimes that it names instead of the item's,
    /// and the predicates but those on a parameter that is given a type or a value.
    fn declare(&mut self, copy: &Generics) {
        let mut declared = Generics {
            lt_token: Some(Default::default()),
            gt_token: Some(Default::default()),
            ..Default::default()
        };
        for param in copy.params.iter().take(self.given.len()) {
            let mut param = param.clone();
            match &mut param {
                GenericParam::Lifetime(l) => {
                    let to = self
                        .lifetimes
                        .iter()
                        .find(|(from, _)| *from == l.lifetime)
                        .map(|(_, to)| to.clone())
                        .unwrap();
                    if to.to_string() == "'static" {
                        continue;
                    }
                    l.lifetime = to;
                    for bound in l.bounds.iter_mut() {
                        MapLifetimes(&self.lifetimes).visit_lifetime_mut(bound);
                    }
                }
                GenericParam::Type(t) => {
                    if self.concrete.contains(&t.ident.to_string()) {
                        continue;
                    }
                    t.eq_token = None;
                    t.default = None;
                    for bound in t.bounds.iter_mut() {
                        MapLifetimes(&self.lifetimes).visit_type_param_bound_mut(bound);
                    }
                }
                GenericParam::Const(c) => {
                    if self.concrete.contains(&c.ident.to_string()) {
                        continue;
                    }
                    c.eq_token = None;
                    c.default = None;
                }
            }
            declared.params.push(param);
        }
        if let Some(where_clause) = &copy.where_clause {
            let mut kept: Punctuated<WherePredicate, Token![,]> = Punctuated::new();
            for predicate in &where_clause.predicates {
                let on_concrete = matches!(predicate, WherePredicate::Type(p)
                    if matches!(&p.bounded_ty, Type::Path(TypePath { qself: None, path })
                        if path.get_ident().is_some_and(|i| self.concrete.contains(&i.to_string()))));
                if on_concrete {
                    continue;
                }
                let mut predicate = predicate.clone();
                MapLifetimes(&self.lifetimes).visit_where_predicate_mut(&mut predicate);
                kept.push(predicate);
            }
            if !kept.is_empty() {
                declared.where_clause = Some(WhereClause {
                    where_token: Default::default(),
                    predicates: kept,
                });
            }
        }
        self.declared = declared;
    }

    /// The argument that the instantiation gives the parameter of the item with this name.
    fn arg_of(&self, name: &str) -> Option<&GenericArgument> {
        let at = self.params.iter().position(|p| param_name(p) == name)?;
        self.completed.get(at)
    }
}

/// What `inst(N)` asks of the instantiation: the `seed` that draws it, and `lifetime_args`, which
/// gives every type parameter that can be given any type a type that holds a lifetime.
#[derive(Clone, Copy)]
struct InstAsk {
    seed: u64,
    lifetime_args: bool,
}

/// Plans the instantiation of `generics` that `ask` draws (see [`Instance`]), or `None` if it has
/// no generic. `visited` are the parameters of the visited copy, whose defaults name the leaked
/// types through the Repeater, for [`complete_defaults()`].
fn plan_instance(
    id: u64,
    item: &Item,
    generics: &Generics,
    visited: &Punctuated<GenericParam, Token![,]>,
    ask: InstAsk,
    replaced: &[String],
) -> Result<Option<Instance>> {
    let params: Vec<&GenericParam> = generics.params.iter().collect();
    let n = params.len();
    if n == 0 {
        return Ok(None);
    }
    let mut draw = Draw(ask.seed);
    let lifetime_args = ask.lifetime_args;
    let has_default = |param: &GenericParam| {
        matches!(
            param,
            GenericParam::Type(TypeParam {
                default: Some(_),
                ..
            })
        ) || matches!(
            param,
            GenericParam::Const(ConstParam {
                default: Some(_),
                ..
            })
        )
    };
    // The defaults at the end of the list are left out, if nothing else names them.
    let first_default = (0..n).find(|&i| params[i..].iter().all(|p| has_default(p)));
    let given_n = match first_default {
        // What rustc takes for a default is not a type that a bound or a predicate of the item,
        // outside the declaration of the parameter, would hold for.
        Some(first)
            if draw.chance(60) && !params[first..].iter().any(|p| bounded_elsewhere(item, p)) =>
        {
            first
        }
        _ => n,
    };
    let all_static = draw.chance(50);
    // The parameters that a signature relying on elision names: they are given a type that holds a
    // lifetime in a share of the instantiations, which that signature must still compile with.
    let elided = elided_inputs(item, generics);
    let hidden = hidden_inputs(item, generics);
    // Those that also have an entry in the inputs always are ([`elided_candidates()`]).
    let candidates: std::collections::HashSet<String> =
        elided_candidates(item, generics, Some(replaced))
            .into_iter()
            .collect();
    let mut lifetimes: Vec<(Lifetime, Lifetime)> = Vec::new();
    let mut given: Vec<GenericArgument> = Vec::new();
    let mut concrete = std::collections::HashSet::new();
    for (i, param) in params.iter().take(given_n).enumerate() {
        match param {
            GenericParam::Lifetime(l) => {
                let to: Lifetime = if all_static {
                    parse_quote!('static)
                } else {
                    Lifetime::new(&format!("'q{}", i), Span::call_site())
                };
                lifetimes.push((l.lifetime.clone(), to.clone()));
                given.push(GenericArgument::Lifetime(to));
            }
            GenericParam::Type(t) => match friendly_type(item, t) {
                Some(traits)
                    if lifetime_args
                        || draw.chance(75)
                        || candidates.contains(&t.ident.to_string()) =>
                {
                    concrete.insert(t.ident.to_string());
                    let ty = if lifetime_args
                        || (elided.contains(&t.ident.to_string()) && draw.chance(80))
                        || candidates.contains(&t.ident.to_string())
                    {
                        lifetime_type(&mut draw)
                    } else {
                        concrete_type(&traits, &mut draw)
                    };
                    // A lifetime that a path hides cannot be named, so the copy breaks if the argument
                    // adds one to that signature.
                    let ty = if hidden.contains(&t.ident.to_string())
                        && quote!(#ty).to_string().contains('\'')
                    {
                        parse_quote!(u8)
                    } else {
                        ty
                    };
                    given.push(GenericArgument::Type(ty));
                }
                _ => {
                    let ident = &t.ident;
                    given.push(GenericArgument::Type(parse_quote!(#ident)));
                }
            },
            GenericParam::Const(c) => {
                if friendly_const(item, c) {
                    concrete.insert(c.ident.to_string());
                    given.push(concrete_const(&c.ty, &mut draw));
                } else {
                    // A const parameter that a bound names is passed by its own name.
                    let ident = &c.ident;
                    given.push(GenericArgument::Type(parse_quote!(#ident)));
                }
            }
        }
    }
    let mut completed = complete_defaults(visited, &given)?;
    // A const parameter that is its own argument is written bare (`{ N }` is not allowed in the
    // arguments of a path where `N` is a generic).
    for (param, arg) in generics.params.iter().zip(completed.iter_mut()) {
        if let GenericParam::Const(c) = param {
            if names_param(arg, &c.ident) {
                let ident = &c.ident;
                *arg = GenericArgument::Type(parse_quote!(#ident));
            }
        }
    }
    Ok(Some(Instance {
        id,
        params: generics.params.clone(),
        given,
        completed,
        declared: Generics::default(),
        lifetimes,
        concrete,
        plain: Default::default(),
    }))
}

/// The arguments of the instantiation: `given`, and for each parameter left out the default of
/// the visited copy (its leaked types written through the host the Referrer chooses, which
/// `Referrer::complete_args()` cannot know), with the arguments before it written in.
fn complete_defaults(
    visited: &Punctuated<GenericParam, Token![,]>,
    given: &[GenericArgument],
) -> Result<Vec<GenericArgument>> {
    let mut completed = given.to_vec();
    for param in visited.iter().skip(given.len()) {
        let mut arg = match param {
            GenericParam::Type(TypeParam {
                default: Some(default),
                ..
            }) => GenericArgument::Type(default.clone()),
            GenericParam::Const(ConstParam {
                default: Some(default),
                ..
            }) => GenericArgument::Const(braced_unless_simple(default)),
            _ => {
                return Err(Error::new(
                    Span::call_site(),
                    format!(
                        "test macro: `{}` is left out and has no default",
                        param_name(param)
                    ),
                ))
            }
        };
        crate::substitute_arg(&mut arg, crate::answers(visited, &completed))
            .map_err(Error::from)?;
        completed.push(arg);
    }
    Ok(completed)
}

/// `expr` in braces, unless it is a literal or an identifier, which a path takes as it is.
fn braced_unless_simple(expr: &Expr) -> Expr {
    match expr {
        Expr::Lit(_) => expr.clone(),
        Expr::Path(ExprPath {
            qself: None, path, ..
        }) if path.get_ident().is_some() => expr.clone(),
        // `{ N }` is `N`, not `{ { N } }`.
        Expr::Block(ExprBlock {
            label: None, block, ..
        }) if block.stmts.len() == 1 => match &block.stmts[0] {
            Stmt::Expr(inner, None) => braced_unless_simple(inner),
            _ => parse_quote!({ #expr }),
        },
        _ => parse_quote!({ #expr }),
    }
}

/// Substitutes the instantiation in the syntax of a copy (a signature, an associated type): the
/// types by [`substitute_type()`](crate::substitute_type) and the lifetimes that appear outside a
/// type.
struct SiteSubst<'a> {
    inst: &'a Instance,
    /// What `Self` is written as (`None`: as it is).
    self_ty: Option<&'a Type>,
    /// Writes the types for a `self_ty` (`inst` writes them for `None`).
    writer: Option<crate::SiteWriter>,
    lifetimes: &'a [(Lifetime, Lifetime)],
    /// The const parameters of the item and their arguments: a bare name in the arguments of a path
    /// is parsed as a type.
    consts: Vec<(Ident, GenericArgument)>,
}

impl<'a> SiteSubst<'a> {
    fn new(self_ty: Option<&'a Type>, inst: &'a Instance) -> Self {
        let consts = inst
            .params
            .iter()
            .zip(&inst.completed)
            .filter_map(|(param, arg)| match param {
                GenericParam::Const(c) => Some((c.ident.clone(), arg.clone())),
                _ => None,
            })
            .collect();
        SiteSubst {
            inst,
            self_ty,
            writer: None,
            lifetimes: &inst.lifetimes,
            consts,
        }
    }
}

impl VisitMut for SiteSubst<'_> {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        let written = match self.self_ty {
            None => self.inst.write(ty),
            Some(self_ty) => {
                let inst = self.inst;
                let writer = self
                    .writer
                    .get_or_insert_with(|| crate::SiteWriter::new(inst.answers(), Some(self_ty)));
                writer.write_type(ty)
            }
        };
        *ty = written.unwrap_or_else(|e| {
            panic!(
                "test macro: the instance does not fit `{}`: {}",
                quote!(#ty),
                e
            )
        });
    }

    fn visit_generic_argument_mut(&mut self, arg: &mut GenericArgument) {
        if let GenericArgument::Type(Type::Path(TypePath { qself: None, path })) = arg {
            if let Some(ident) = path.get_ident() {
                if let Some((_, to)) = self.consts.iter().find(|(name, _)| name == ident) {
                    *arg = to.clone();
                    return;
                }
            }
        }
        syn::visit_mut::visit_generic_argument_mut(self, arg)
    }

    fn visit_lifetime_mut(&mut self, lifetime: &mut Lifetime) {
        MapLifetimes(self.lifetimes).visit_lifetime_mut(lifetime)
    }

    // The bodies are not copied at an instantiation.
    fn visit_block_mut(&mut self, _: &mut Block) {}
}

/// The trait of the copy at the instantiation: the types of the signatures and the associated items
/// written with the arguments. With `signatures`, it writes each signature with an elided output
/// that names no projection of a parameter (`T::Item`, which it writes `<V as Bound>::Item`, and a
/// supertrait of `Bound` may declare `Item`).
fn substituted_trait(
    copy: &ItemTrait,
    inst: &Instance,
    mut signatures: Option<&mut Substitute>,
) -> ItemTrait {
    let mut copy = copy.clone();
    let mut subst = SiteSubst::new(None, inst);
    let params: Vec<Ident> = (copy.generics.type_params())
        .map(|param| param.ident.clone())
        .collect();
    for trait_item in copy.items.iter_mut() {
        match (trait_item, signatures.as_deref_mut()) {
            (TraitItem::Fn(f), Some(signatures))
                if matches!(&f.sig.output, ReturnType::Type(_, ty) if has_elided(ty))
                    && !projects_param(&f.sig, &params) =>
            {
                signatures.visit_signature_mut(&mut f.sig)
            }
            (trait_item, _) => subst.visit_trait_item_mut(trait_item),
        }
    }
    copy
}

/// Whether `sig` names a projection of one of `params` (`T::Item`, `<T as Tr>::Item`).
fn projects_param(sig: &Signature, params: &[Ident]) -> bool {
    struct Projects<'a>(&'a [Ident], bool);
    impl<'ast> Visit<'ast> for Projects<'_> {
        fn visit_type_path(&mut self, i: &'ast TypePath) {
            let head = match &i.qself {
                Some(qself) => match &*qself.ty {
                    Type::Path(TypePath { qself: None, path }) => path.get_ident(),
                    _ => None,
                },
                None if i.path.segments.len() > 1 => Some(&i.path.segments[0].ident),
                None => None,
            };
            self.1 |= head.is_some_and(|head| self.0.contains(head));
            syn::visit::visit_type_path(self, i)
        }
    }
    let mut found = Projects(params, false);
    found.visit_signature(sig);
    found.1
}

/// Whether the argument is the parameter itself (`T`, or `N` as a type or as a const `{ N }`).
fn names_param(arg: &GenericArgument, name: &Ident) -> bool {
    let text = quote!(#arg).to_string().replace([' ', '{', '}'], "");
    name == text.as_str()
}

/// The function that compares a position of the copy at the instantiation with the original at the
/// same arguments: `fn __tl_ins_<id>_<j><declared>() -> PhantomData<*mut RewrittenAtArguments> {
/// witness::<arguments>() }`. The witness is the original's, called with the arguments of the
/// instantiation for the generics of the item.
fn instance_check_fn(
    id: u64,
    j: usize,
    pos: &Position,
    inst: &Instance,
    target: &Path,
    host: Option<&Type>,
) -> Option<TokenStream> {
    let (generics, ty) = lowered(pos, Implementor::Fixed);
    let ty = inst.write(&ty).unwrap_or_else(|e| {
        panic!(
            "test macro: the instance does not fit `{}`: {}",
            quote!(#ty),
            e
        )
    });
    let mut params: Punctuated<GenericParam, Token![,]> = Punctuated::new();
    let mut targs: Vec<TokenStream> = Vec::new();
    // A parameter of a method that is named like one of the item would hide it.
    let own: Vec<String> = pos
        .layers
        .iter()
        .skip(1)
        .flat_map(|layer| layer.params.iter().map(param_name))
        .collect();
    for param in generics.params.iter() {
        let name = param_name(param);
        let is_root = inst.params.iter().any(|p| param_name(p) == name);
        if is_root && own.contains(&name) {
            return None;
        }
        let arg = if is_root { inst.arg_of(&name) } else { None };
        let mut param = param.clone();
        match &mut param {
            GenericParam::Lifetime(l) => {
                if let Some(GenericArgument::Lifetime(to)) = arg {
                    if to.to_string() == "'static" {
                        continue;
                    }
                    l.lifetime = to.clone();
                }
                for bound in l.bounds.iter_mut() {
                    MapLifetimes(&inst.lifetimes).visit_lifetime_mut(bound);
                }
            }
            GenericParam::Type(t) => {
                // The argument that is the parameter itself keeps it; any other replaces it.
                let kept = match arg {
                    Some(arg) => {
                        targs.push(quote!(#arg));
                        names_param(arg, &t.ident)
                    }
                    None => {
                        let ident = &t.ident;
                        targs.push(quote!(#ident));
                        true
                    }
                };
                if !kept {
                    continue;
                }
            }
            GenericParam::Const(c) => {
                let kept = match arg {
                    Some(arg) => {
                        targs.push(quote!(#arg));
                        names_param(arg, &c.ident)
                    }
                    None => {
                        let ident = &c.ident;
                        targs.push(quote!(#ident));
                        true
                    }
                };
                if !kept {
                    continue;
                }
            }
        }
        params.push(param);
    }
    // The bounds name the types and the lifetimes of the item: written with the arguments.
    let mut subst = SiteSubst::new(None, inst);
    for param in params.iter_mut() {
        subst.visit_generic_param_mut(param);
    }
    let mut where_clause = generics.where_clause.clone();
    if let Some(wc) = &mut where_clause {
        let mut kept: Punctuated<WherePredicate, Token![,]> = Punctuated::new();
        for predicate in wc.predicates.iter() {
            let on_concrete = matches!(predicate, WherePredicate::Type(p)
                if matches!(&p.bounded_ty, Type::Path(TypePath { qself: None, path })
                    if path.get_ident().is_some_and(|i| inst.concrete.contains(&i.to_string()))));
            if on_concrete {
                continue;
            }
            let mut predicate = predicate.clone();
            subst.visit_where_predicate_mut(&mut predicate);
            kept.push(predicate);
        }
        wc.predicates = kept;
    }
    if pos.self_sub.as_ref().is_some_and(|sub| sub.bound) {
        let host = host.expect("a trait has a host");
        targs.push(quote!(#host));
    }
    let name = ident(&format!("__tl_ins_{}_{}", id, j));
    let witness = witness_name(id, j);
    let ty = invariant_in(ty);
    let path = target;
    Some(quote! {
        #[allow(non_snake_case, dead_code)]
        fn #name<#params>() -> ::core::marker::PhantomData<#ty> #where_clause {
            #path::#witness::<#(#targs),*>()
        }
    })
}

/// The check that the arguments that `complete_defaults()` gave for the defaults that the use
/// site left out are the defaults that rustc takes: for a struct, an enum or a union, `S<given>` is
/// `S<completed>` (a function takes one and returns the other); for a trait, the host that
/// implements `Tr<given>` implements `Tr<completed>`.
///
/// The check of a trait is two functions, as the bounds for `__X` and for the host cannot be in
/// one environment: a bound that fixes an associated type through `Self` (`T: Fn() -> &Self`) would
/// fix it twice (`&__X` and `&Host`, E0284).
///
/// - `__tl_need_N<.., __X: ?Sized + Tr<completed>>` has the bounds and the predicates of the trait
///   for `Self = __X`, and none for the host: the arguments are well-formed for any implementor
///   (rustc requires the predicates of the trait for a bound on it). A completed argument that
///   names the host (`<Host as Repeater<..>>::Type`, a default that is an entry for `Self`) names
///   `__X` instead, as it would for another implementor, and normalizes with the bounds for `__X`.
///   Nothing calls it.
/// - `__tl_host_N<..> where Host: Tr<completed>` has the bounds and the predicates for `Self =
///   Host`, and none for `__X`, and the predicate that the host implements the trait with the
///   arguments completed, which rustc assumes there. `__tl_def_N`, with the same generics, calls
///   it, so rustc proves the predicate from those bounds: `Host: Tr<given>` holds, and `Host:
///   Tr<completed>` only if the arguments are the defaults that rustc takes.
fn defaults_check(inst: &Instance, item: &Item, target: &Path, host: Option<&Type>) -> TokenStream {
    if inst.given.len() == inst.params.len() {
        return TokenStream::new();
    }
    let (given, completed) = (&inst.given, &inst.completed);
    let name = ident(&format!("__tl_def_{}", inst.id));
    // The generics that the use site declares, in a function: `Self` is the type or the host.
    let with_self = |self_ty: Type| -> (Punctuated<GenericParam, Token![,]>, Option<WhereClause>) {
        let mut subst = SiteSubst::new(Some(&self_ty), inst);
        let mut params = inst.declared.params.clone();
        for param in params.iter_mut() {
            subst.visit_generic_param_mut(param);
        }
        let mut where_clause = inst.declared.where_clause.clone();
        if let Some(where_clause) = &mut where_clause {
            subst.visit_where_clause_mut(where_clause);
        }
        (params, where_clause)
    };
    match item {
        Item::Struct(ItemStruct { ident: n, .. })
        | Item::Enum(ItemEnum { ident: n, .. })
        | Item::Union(ItemUnion { ident: n, .. }) => {
            let self_ty: Type = parse_quote!(#target::#n<#(#completed),*>);
            let (params, where_clause) = with_self(self_ty);
            quote! {
                #[allow(non_snake_case, dead_code)]
                fn #name<#params>(x: #target::#n<#(#given),*>) -> #target::#n<#(#completed),*> #where_clause {
                    x
                }
            }
        }
        Item::Trait(ItemTrait { ident: n, .. }) => {
            let host = host.expect("a trait has a host");
            let (params, where_clause) = with_self(host.clone());
            // Any implementor: the bounds of the trait for `__X` (`T: AsRef<__X>`), and the arguments
            // as they are for `__X` (the host is `__X`).
            let (mut need_params, need_where) = with_self(parse_quote!(__X));
            let mut for_any = completed.clone();
            for arg in for_any.iter_mut() {
                HostAs(&inst.host()).visit_generic_argument_mut(arg);
            }
            need_params
                .push(parse_quote!(__X: ?::core::marker::Sized + #target::#n<#(#for_any),*>));
            // The host: the bounds for the host, and the predicate that it implements the trait with
            // the arguments completed (a trait object is parenthesized as the bounded type).
            let mut bounded = host.clone();
            if matches!(bounded, Type::TraitObject(_)) {
                parenthesized(&mut bounded);
            }
            let mut host_where = where_clause.clone().unwrap_or_else(|| WhereClause {
                where_token: Default::default(),
                predicates: Punctuated::new(),
            });
            host_where
                .predicates
                .push(parse_quote!(#bounded: #target::#n<#(#completed),*>));
            let args: Vec<TokenStream> = params
                .iter()
                .filter_map(|param| match param {
                    GenericParam::Type(t) => {
                        let ident = &t.ident;
                        Some(quote!(#ident))
                    }
                    GenericParam::Const(c) => {
                        let ident = &c.ident;
                        Some(quote!(#ident))
                    }
                    GenericParam::Lifetime(_) => None,
                })
                .collect();
            let need = ident(&format!("__tl_need_{}", inst.id));
            let on_host = ident(&format!("__tl_host_{}", inst.id));
            quote! {
                #[allow(non_snake_case, dead_code)]
                fn #need<#need_params>() #need_where {}
                #[allow(non_snake_case, dead_code)]
                fn #on_host<#params>() #host_where {}
                #[allow(non_snake_case, dead_code)]
                fn #name<#params>() #where_clause {
                    #on_host::<#(#args),*>();
                }
            }
        }
        _ => TokenStream::new(),
    }
}

/// Checks the refusals of the arguments of the generics of the item. `Referrer::complete_args()`
/// takes the generics' own names, and refuses a list with one argument too many
/// (`UnexpectedArgument`), one with the last missing (`MissingArgument`, unless that parameter has a
/// default) and one of another kind in the first place.
fn check_refusals(
    referrer: &Referrer,
    top_level: Option<ContextId>,
    projection: &DigitProjection,
    params: &Punctuated<GenericParam, Token![,]>,
) -> Result<()> {
    let (first, last) = match (params.first(), params.last()) {
        (Some(first), Some(last)) => (first, last),
        _ => return Ok(()),
    };
    let generics = Generics {
        params: params.clone(),
        ..Default::default()
    };
    let valid = identity_args(&generics);
    let fail = |what: String| Error::new(Span::call_site(), format!("GENERIC_ARGS: {}", what));
    let mut extra = valid.clone();
    extra.push(GenericArgument::Lifetime(parse_quote!('static)));
    let mut wrong = valid.clone();
    wrong[0] = match first {
        GenericParam::Lifetime(_) => GenericArgument::Type(parse_quote!(u8)),
        _ => GenericArgument::Lifetime(parse_quote!('static)),
    };
    let mut short = valid.clone();
    short.pop();
    // A nested item (the scope `nested`) has no context of its own.
    if let Some(context) = top_level {
        let complete = |args: &[GenericArgument]| referrer.complete_args(context, args, projection);
        // The defaults of the item, if any, are left as they are.
        match complete(&valid) {
            Ok(mut substitute) => {
                // Each parameter, written by its own name, comes out as its own name.
                for (param, arg) in params.iter().zip(&valid) {
                    let mut written = own_name_arg(param);
                    substitute.visit_generic_argument_mut(&mut written);
                    let (written, arg) = (quote!(#written).to_string(), quote!(#arg).to_string());
                    if written.replace([' ', '{', '}'], "") != arg.replace([' ', '{', '}'], "") {
                        return Err(fail(format!(
                            "the arguments that are the generics' own names in the item gave `{}` for `{}`",
                            written, param_name(param)
                        )));
                    }
                }
            }
            Err(error) => {
                return Err(fail(format!(
                    "refused the arguments that are the generics' own names in the item: {:?}",
                    error
                )))
            }
        }
        match complete(&extra) {
            Err(DigitProjectionError::UnexpectedArgument(_)) => (),
            other => {
                return Err(fail(format!(
                    "one too many in the item is not an `UnexpectedArgument`: {:?}",
                    other.map(|_| "accepted")
                )))
            }
        }
        let has_default = match last {
            GenericParam::Lifetime(_) => false,
            GenericParam::Type(param) => param.default.is_some(),
            GenericParam::Const(param) => param.default.is_some(),
        };
        match (has_default, complete(&short)) {
            (false, Err(DigitProjectionError::MissingArgument(_))) | (true, Ok(_)) => (),
            (_, other) => {
                return Err(fail(format!(
                    "the last argument missing in the item (`{}` {}) gives {:?}",
                    param_name(last),
                    if has_default {
                        "has a default"
                    } else {
                        "has none"
                    },
                    other.map(|_| "accepted")
                )))
            }
        }
        if complete(&wrong).is_ok() {
            return Err(fail(format!(
                "one of another kind in the item (for `{}`) is accepted",
                param_name(first)
            )));
        }
    }
    Ok(())
}

/// The argument that passes `param` on by its own name: a lifetime, a type, or a const (a `Const`
/// argument, which the `Substitute` turns into what the site gives).
fn own_name_arg(param: &GenericParam) -> GenericArgument {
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

/// The names of the entries' types that a module or a block can declare again: the first segment of
/// the relative paths in them, which are no generic of the context of the entry.
fn shadowable(referrer: &Referrer, ix: EntryId) -> std::collections::BTreeSet<String> {
    struct Heads(std::collections::BTreeSet<String>);
    impl<'ast> Visit<'ast> for Heads {
        fn visit_path(&mut self, path: &'ast Path) {
            if path.leading_colon.is_none() {
                if let Some(seg) = path.segments.first() {
                    self.0.insert(seg.ident.to_string());
                }
            }
            syn::visit::visit_path(self, path)
        }
        // An item in a block of the type names its own generics, which no declaration around hides.
        fn visit_item(&mut self, item: &'ast Item) {
            let mut inside = Heads(Default::default());
            syn::visit::visit_item(&mut inside, item);
            let generics = match item {
                Item::Struct(i) => Some(&i.generics),
                Item::Enum(i) => Some(&i.generics),
                Item::Union(i) => Some(&i.generics),
                Item::Trait(i) => Some(&i.generics),
                Item::Type(i) => Some(&i.generics),
                Item::Impl(i) => Some(&i.generics),
                Item::Fn(i) => Some(&i.sig.generics),
                _ => None,
            };
            for param in generics.into_iter().flat_map(|g| &g.params) {
                inside.0.remove(&param_name(param));
            }
            self.0.extend(inside.0);
        }
    }
    let (ty, context) = (
        crate::entry_type(referrer, ix),
        crate::entry_context(referrer, ix),
    );
    let mut heads = Heads(Default::default());
    heads.visit_type(ty);
    for param in &context.generics.params {
        heads.0.remove(&param_name(param));
    }
    for name in ["Self", "self", "super", "crate"] {
        heads.0.remove(name);
    }
    heads.0
}

/// A module (`mod __tl_shadow { .. }`) or a block (`fn __tl_shadow() { .. }`) that declares `names`
/// around an item, as the copy of an item could be placed in one.
pub(crate) struct Wrap {
    block: bool,
    names: Vec<Ident>,
}

impl Wrap {
    fn around(&self, item: Item) -> Item {
        let stubs = self
            .names
            .iter()
            .map(|name| -> Item { parse_quote!(pub struct #name;) });
        let wrapper = ident("__tl_shadow");
        if self.block {
            let mut function: ItemFn = parse_quote!(fn #wrapper() {});
            function.block.stmts = stubs.chain(std::iter::once(item)).map(Stmt::Item).collect();
            Item::Fn(function)
        } else {
            let mut module: ItemMod = parse_quote!(mod #wrapper {});
            module.content = Some((
                Default::default(),
                stubs.chain(std::iter::once(item)).collect(),
            ));
            Item::Mod(module)
        }
    }

    /// The item that `around()` put in.
    fn inside(&self, wrapper: Item) -> Item {
        match wrapper {
            Item::Fn(function) => match function.block.stmts.into_iter().last() {
                Some(Stmt::Item(item)) => item,
                _ => unreachable!("the wrapper holds the item"),
            },
            Item::Mod(module) => module
                .content
                .and_then(|(_, items)| items.into_iter().last())
                .expect("the wrapper holds the item"),
            _ => unreachable!("the wrapper is a module or a function"),
        }
    }
}

/// The entries that a module or a block that declares a name hides, which the visitor must leave as
/// written inside it (`Visitor::shadow_items()`): the item is copied inside a module or a block
/// that declares some of the names its entries start with, and the entries that the visitor
/// replaces there are those it replaces in a module or a block that declares nothing, but for the
/// ones that name a declared name as the first segment of a relative path. Returns how many
/// entries were hidden.
fn shadow_check(
    referrer: &Referrer,
    context: ContextId,
    item: &Item,
    args: &Args,
    leaker_path: &Path,
    dyn_host: bool,
    seed: u64,
) -> Result<usize> {
    // An item of a scope `nested` is copied in a module of its own already.
    if args.nested() || args.via == "nested" || args.redeclare {
        return Ok(0);
    }
    let mut draw = Draw(seed);
    let shadowable: HashMap<EntryId, std::collections::BTreeSet<String>> = referrer
        .iter()
        .map(|(ix, _, _)| (ix, shadowable(referrer, ix)))
        .collect();
    let candidates: std::collections::BTreeSet<&String> = shadowable.values().flatten().collect();
    if candidates.is_empty() {
        return Ok(0);
    }
    let mut names: Vec<Ident> = candidates
        .iter()
        .filter(|_| draw.chance(60))
        .map(|name| ident(name))
        .collect();
    if names.is_empty() {
        names.push(ident(candidates.iter().next().unwrap()));
    }
    // The item declares its own name in the module or the block, which declares no other item of
    // that name, and its own name hides none of its entries inside it.
    let own = match item {
        Item::Struct(i) => Some(&i.ident),
        Item::Enum(i) => Some(&i.ident),
        Item::Union(i) => Some(&i.ident),
        Item::Trait(i) => Some(&i.ident),
        _ => None,
    };
    names.retain(|name| Some(name) != own);
    let block = draw.chance(50);
    let plain_wrap = Wrap {
        block,
        names: Vec::new(),
    };
    let shadowing = Wrap { block, names };
    let control = rewrite_with(
        referrer,
        context,
        item,
        args,
        leaker_path,
        dyn_host,
        None,
        Some(&plain_wrap),
        false,
    )?;
    let shadowed = rewrite_with(
        referrer,
        context,
        item,
        args,
        leaker_path,
        dyn_host,
        None,
        Some(&shadowing),
        false,
    )?;
    let declared: std::collections::HashSet<String> = shadowing
        .names
        .iter()
        .map(|name| name.to_string())
        .collect();
    let hidden = |ix: &EntryId| {
        (shadowable.get(ix)).is_some_and(|names| names.iter().any(|name| declared.contains(name)))
    };
    let expected: std::collections::BTreeSet<EntryId> = control
        .used
        .iter()
        .copied()
        .filter(|ix| !hidden(ix))
        .collect();
    let hides = control.used.iter().filter(|ix| hidden(ix)).count();
    let entry = |ix: &EntryId| {
        let ty = crate::entry_type(referrer, *ix);
        quote!(#ty).to_string()
    };
    // The visitor looks into an entry that a declaration hides: an entry in it is replaced, which
    // the copy without the declaration has whole.
    let bare = |ix: &EntryId| entry(ix).replace(char::is_whitespace, "");
    let is_id = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    let in_hidden = |ix: &EntryId| {
        let text = bare(ix);
        (control.used.iter()).any(|outer| {
            let outer_text = bare(outer);
            outer != ix
                && hidden(outer)
                && (outer_text.match_indices(&text)).any(|(at, _)| {
                    !is_id(outer_text[..at].chars().next_back())
                        && !is_id(outer_text[at + text.len()..].chars().next())
                })
        })
    };
    let replaced: Vec<&EntryId> = (shadowed.used.iter())
        .filter(|ix| !expected.contains(ix) && !in_hidden(ix))
        .collect();
    if !replaced.is_empty() || !expected.is_subset(&shadowed.used) {
        let list = |set: Vec<&EntryId>| set.into_iter().map(entry).collect::<Vec<_>>().join(", ");
        return Err(Error::new(
            Span::call_site(),
            format!(
                "SHADOWED ENTRIES (in {} that declares {:?}): the visitor replaced {} that a declaration of its first segment hides, and left {} that nothing hides",
                if block { "a block" } else { "a module" },
                declared,
                list(replaced),
                list(expected.iter().filter(|ix| !shadowed.used.contains(ix)).collect()),
            ),
        ));
    }
    Ok(hides)
}

/// What an invocation of the item with `inst(N)` adds: the checks at an instantiation of its
/// generics (see [`Instance`]) and of the arguments of the item that the library refuses
/// (`check_refusals()`). Returns the tokens, the number of positions checked at the instantiation,
/// and how many times the instantiation passed an
/// argument that holds a lifetime to a signature that relies on elision, how many of those have
/// a replaced entry in their inputs, and how many pairs of each kind it could have made
/// ([`Instance::lifetime_args_in_elided_signatures()`]). `item` is the copy's original (the cut item
/// with `TYPE_LEAK_PROP_CUT`), `whole` the item as the Leaker has it.
#[allow(clippy::too_many_arguments)]
fn instance_part(
    referrer: &Referrer,
    context: ContextId,
    item: &Item,
    whole: &Item,
    args: &Args,
    path: &Path,
    dyn_host: bool,
    ask: InstAsk,
) -> Result<(TokenStream, usize, [usize; 4])> {
    let generics = match item {
        Item::Struct(i) => &i.generics,
        Item::Enum(i) => &i.generics,
        Item::Union(i) => &i.generics,
        Item::Trait(i) => &i.generics,
        Item::Impl(i) => &i.generics,
        _ => return Ok((TokenStream::new(), 0, [0; 4])),
    };
    // The copy of a trait that is declared again passes `()` for its defaults.
    if generics.params.is_empty() || args.redeclare {
        return Ok((TokenStream::new(), 0, [0; 4]));
    }
    // The Referrer knows the defaults of the whole item, which a cut item has lost.
    let declared = match whole {
        Item::Struct(i) => &i.generics,
        Item::Enum(i) => &i.generics,
        Item::Union(i) => &i.generics,
        Item::Trait(i) => &i.generics,
        Item::Impl(i) => &i.generics,
        _ => generics,
    };
    check_refusals(
        referrer,
        (!args.nested()).then_some(context),
        &crate::projection(repeater_path(path), args.repeater_id()),
        &declared.params,
    )?;
    // The copy of the item, with the defaults of its parameters written by their own generics, and
    // the host of the instantiation for `Self`.
    let visited = rewrite_with(
        referrer, context, item, args, path, dyn_host, None, None, true,
    )?;
    let replaced: Vec<String> = visited
        .used
        .iter()
        .filter_map(|ix| referrer.iter().find(|(id, _, _)| id == ix))
        .map(|(_, entry, _)| quote!(#entry).to_string())
        .collect();
    let visited_params = match &visited.item {
        Item::Struct(i) => &i.generics.params,
        Item::Enum(i) => &i.generics.params,
        Item::Union(i) => &i.generics.params,
        Item::Trait(i) => &i.generics.params,
        Item::Impl(i) => &i.generics.params,
        _ => return Ok((TokenStream::new(), 0, [0; 4])),
    };
    let planned = plan_instance(args.id, item, generics, visited_params, ask, &replaced)?;
    let inst = match planned {
        Some(inst) => inst,
        None => return Ok((TokenStream::new(), 0, [0; 4])),
    };
    let mut inst = inst;
    let rewritten = rewrite_with(
        referrer,
        context,
        item,
        args,
        path,
        dyn_host,
        Some(&inst),
        None,
        false,
    )?;
    match &rewritten.item {
        Item::Struct(i) => inst.declare(&i.generics),
        Item::Enum(i) => inst.declare(&i.generics),
        Item::Union(i) => inst.declare(&i.generics),
        Item::Trait(i) => inst.declare(&i.generics),
        Item::Impl(i) => inst.declare(&i.generics),
        _ => (),
    }
    let host = host_arg(&rewritten, args, path);
    let host_ty = host.as_ref().map(|(ty, _)| ty);
    let mut out = TokenStream::new();
    let mut positions = 0;
    for check in comparable(&rewritten.item, item, args, host.as_ref()) {
        if let Some(function) =
            instance_check_fn(args.id, check.j, &check.pos, &inst, path, host_ty)
        {
            out.extend(function);
            positions += 1;
        }
    }
    if let (Item::Trait(copy), Item::Trait(original), Some(host)) =
        (&rewritten.item, item, rewritten.host.as_ref())
    {
        // The signatures of a trait analyzed as the item itself are written by the `Substitute` of
        // `complete_args()`, which names an elided output that an argument breaks (F142).
        let mut substitute = match args.nested() {
            false => {
                let projection = crate::projection(repeater_path(path), args.repeater_id());
                let given = &inst.given;
                let substitute = referrer.complete_args(context, given, &projection);
                Some(substitute.map_err(|e| Error::new(Span::call_site(), e.to_string()))?)
            }
            true => None,
        };
        let copy = substituted_trait(copy, &inst, substitute.as_mut());
        out.extend(host_impl(
            &copy,
            original,
            (host, dyn_host, false),
            path,
            false,
            Some(&inst),
        ));
    }
    out.extend(defaults_check(&inst, item, path, host_ty));
    let counts = inst.lifetime_args_in_elided_signatures(item, &replaced);
    Ok((out, positions, counts))
}

/// Rewrites the defaults of the type parameters of a trait for a declaration (`Args::redeclare`).
///
/// The Repeater's arguments of an entry that names the `Self` of the trait are the generics of
/// `Self: Tr<T, U>` too, the defaulted parameter among them. A default that passes `U` names the
/// parameter that it is the default of (E0128), so the copy passes `()` for the defaulted
/// parameters, and the host implements the Leaker's trait for any type of them. The result is the
/// same type: the entry does not depend on them.
fn rewrite_defaults(
    referrer: &Referrer,
    context: ContextId,
    original: &ItemTrait,
    copy: &mut ItemTrait,
    projector: &Projector<'_>,
    (base, module_scope): (&Path, bool),
) -> Result<()> {
    let first = original.generics.params.iter().position(|param| {
        matches!(
            param,
            GenericParam::Type(TypeParam {
                default: Some(_),
                ..
            })
        )
    });
    let first = match first {
        Some(first) => first,
        None => return Ok(()),
    };
    let mut root_args = projector.root_args.clone();
    for (arg, param) in root_args
        .iter_mut()
        .zip(&original.generics.params)
        .skip(first)
    {
        if matches!(param, GenericParam::Type(_)) {
            *arg = GenericArgument::Type(parse_quote!(()));
        }
    }
    let placeholder = Projector {
        referrer,
        projection: projector.projection.clone(),
        module: projector.module.clone(),
        id: projector.id,
        writer: crate::SiteWriter::new(crate::answers(&projector.root_params, &root_args), None)
            .into(),
        root_params: projector.root_params.clone(),
        root_args,
        bound_self: projector.bound_self.clone(),
        type_self: projector.type_self.clone(),
        used: Default::default(),
    };
    // The generics only: the same scope, and so the same entries, with no item to rewrite.
    let mut shell = original.clone();
    shell.items.clear();
    shell.supertraits.clear();
    let mut file = {
        let mut visitor = referrer
            .visitor(context, &placeholder.projection)
            .with_nested_self(nested_self(&placeholder, base, &[]));
        if module_scope {
            visit_nested(&mut visitor, Item::Trait(shell))
        } else {
            let mut file = File {
                shebang: None,
                attrs: Vec::new(),
                items: vec![Item::Trait(shell)],
            };
            visitor.visit_file_mut(&mut file);
            file
        }
    };
    let mut finish = Finish::new(&placeholder, None, module_scope);
    finish.visit_file_mut(&mut file);
    if let Some(e) = finish.error {
        return Err(e);
    }
    projector
        .used
        .borrow_mut()
        .extend(placeholder.used.into_inner());
    let shell = match file.items.remove(0) {
        Item::Trait(shell) => shell,
        _ => unreachable!(),
    };
    for (param, rewritten) in copy.generics.params.iter_mut().zip(shell.generics.params) {
        if let (GenericParam::Type(param), GenericParam::Type(rewritten)) = (param, rewritten) {
            param.default = rewritten.default;
        }
    }
    Ok(())
}

/// The value of an associated const of the host, whose type is `ty`.
fn const_value(ty: &Type) -> Expr {
    if let Type::Path(TypePath { qself: None, path }) = ty {
        match path.segments.last() {
            Some(seg) if seg.ident == "PhantomData" => {
                return parse_quote!(::core::marker::PhantomData)
            }
            Some(seg) if seg.ident == "bool" => return parse_quote!(false),
            _ => (),
        }
    }
    parse_quote!(0)
}

/// The host of a trait. For a struct, an enum or a union of the scope `nested` it is
/// the Leaker's type: the visitor leaves a `Self` that is not in an entry (`Vec<Self>` as a field,
/// or in an absolute type, `::p::W<Self>`, which no Referrer replaces: F38), which is the copy's
/// own type, and the check writes the Leaker's for it, as the witness does. (So the check cannot
/// tell the copy's `Self` from the Leaker's; the fixtures of `tests/crates/referrer/tests/cross_crate.rs` do.) The copy of a struct that is not nested has its `Self` replaced
/// (`Visitor::with_self()`).
fn host_arg(rewritten: &Rewritten, args: &Args, leaker_path: &Path) -> Option<Host> {
    if let Some(host) = &rewritten.host {
        // The checks have no `'host`: they compare the copy for `Host<'static>`.
        let ty = match host_type(host, rewritten.dyn_host, false) {
            _ if rewritten.host_lifetime => parse_quote!(#host<'static>),
            ty => ty,
        };
        return Some((ty, leaker_path.clone()));
    }
    if !args.nested() {
        return None;
    }
    let (ident, generics) = match &rewritten.item {
        Item::Struct(i) => (&i.ident, &i.generics),
        Item::Enum(i) => (&i.ident, &i.generics),
        Item::Union(i) => (&i.ident, &i.generics),
        _ => return None,
    };
    let params = identity_args(generics);
    let ty: Type = parse_quote!(#leaker_path::#ident<#(#params),*>);
    Some((ty, leaker_path.clone()))
}

/// An implementation of the Leaker's trait for the host, with the signatures of the copy.
///
/// `original` is the trait as the Leaker has it: the value of a constant depends on its type, which
/// the copy may have replaced. `host` is its name, and whether it is unsized or has a lifetime
/// ([`host_type()`]).
fn host_impl(
    item: &ItemTrait,
    original: &ItemTrait,
    (host, dyn_host, lifetime): (&Ident, bool, bool),
    leaker_path: &Path,
    bodies: bool,
    at: Option<&Instance>,
) -> TokenStream {
    // At an instantiation the impl declares what the use site declares, and names the arguments the
    // use site gives (the defaults of the trait are left to rustc).
    let (impl_generics, ty_generics, where_clause) = match at {
        Some(inst) => {
            let (impl_generics, _, where_clause) = inst.declared.split_for_impl();
            let given = &inst.given;
            let args = (!given.is_empty()).then(|| quote!(<#(#given),*>));
            (quote!(#impl_generics), quote!(#args), quote!(#where_clause))
        }
        None => {
            let (_, ty_generics, where_clause) = item.generics.split_for_impl();
            // The lifetime of the host is the impl's.
            let mut generics = item.generics.clone();
            if lifetime {
                generics.params.insert(0, parse_quote!('host));
            }
            let (impl_generics, _, _) = generics.split_for_impl();
            (
                quote!(#impl_generics),
                quote!(#ty_generics),
                quote!(#where_clause),
            )
        }
    };
    let name = &item.ident;
    let mut items = TokenStream::new();
    for (trait_item, original) in item.items.iter().zip(&original.items) {
        match (trait_item, original) {
            // With `bodies` the host has the default bodies and values of the copy (`Args::bodies`):
            // the rewritten types in them are checked as the ones of the signatures are.
            (TraitItem::Fn(f), _) => {
                let sig = &f.sig;
                match (&f.default, bodies) {
                    (Some(block), true) => items.extend(quote!(#sig #block)),
                    _ => items.extend(quote!(#sig { ::core::unimplemented!() })),
                }
            }
            (TraitItem::Const(c), TraitItem::Const(original)) => {
                let (name, ty) = (&c.ident, &c.ty);
                match (&c.default, bodies) {
                    (Some((_, value)), true) => items.extend(quote!(const #name: #ty = #value;)),
                    _ => {
                        let value = const_value(&original.ty);
                        items.extend(quote!(const #name: #ty = #value;));
                    }
                }
            }
            (TraitItem::Type(t), _) => {
                // A generic associated type keeps its parameters and its where clause.
                let (name, generics) = (&t.ident, &t.generics);
                let where_clause = &generics.where_clause;
                items.extend(quote!(type #name #generics = u8 #where_clause;));
            }
            _ => (),
        }
    }
    let host_ty = host_type(host, dyn_host, lifetime);
    // An unsized host is a trait object of a trait of its own: a local type, so that the impl of
    // the Leaker's trait for it is allowed in the Referrer's crate.
    let declaration = if dyn_host {
        quote!(pub trait #host {})
    } else if lifetime {
        quote! {
            #[derive(Debug, Clone, Default)]
            pub struct #host<'host>(::core::marker::PhantomData<&'host ()>);
        }
    } else {
        quote! {
            #[derive(Debug, Clone, Default)]
            pub struct #host;
        }
    };
    quote! {
        #declaration
        impl #impl_generics #leaker_path::#name #ty_generics for #host_ty #where_clause {
            #items
        }
    }
}

/// Without `Rules::primitive()`, `u8` is a relative path like any other (a module may
/// declare its own `u8`): the type that has it is an entry, and the copy replaces it. A copy that
/// keeps a primitive in a type position copies a name that means something else in the Referrer's
/// crate, whatever it is equal to there.
fn check_primitives_replaced(
    copy: &Item,
    original: &Item,
    args: &Args,
    host: Option<&Host>,
) -> Result<()> {
    if args.primitive {
        return Ok(());
    }
    const PRIMITIVES: &[&str] = &[
        "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize",
        "f32", "f64", "bool", "char", "str",
    ];
    /// A primitive type written as a path of one segment (not `str` of `::core::str::Chars`).
    struct Primitive(Option<String>);
    impl<'ast> Visit<'ast> for Primitive {
        fn visit_type_path(&mut self, i: &'ast TypePath) {
            if i.qself.is_none() && i.path.leading_colon.is_none() && i.path.segments.len() == 1 {
                let ident = i.path.segments[0].ident.to_string();
                if PRIMITIVES.contains(&ident.as_str()) {
                    self.0 = Some(ident);
                }
            }
            syn::visit::visit_type_path(self, i)
        }
    }
    let original = collect_positions(original, None, args);
    let copied = collect_positions(copy, host, args);
    for (orig, pos) in original.iter().zip(&copied) {
        if has_no_witness(orig) {
            continue;
        }
        let ty = &pos.ty;
        let text = quote!(#ty).to_string();
        let mut found = Primitive(None);
        found.visit_type(ty);
        if let Some(name) = found.0 {
            return Err(Error::new(
                Span::call_site(),
                format!(
                    "PRIMITIVE KEPT: the copy keeps `{}` in the type `{}`, which the Leaker does not allow (primitive = false) and so leaks",
                    name, text
                ),
            ));
        }
    }
    Ok(())
}

/// A position of the copy that is compared with the original.
pub(crate) struct Check {
    /// The index of the position (`collect_positions()`), or after the last one for the header of an
    /// impl.
    j: usize,
    /// The position in the copy.
    pos: Position,
    /// The header of an impl ([`header_position()`]), not a type position of the item.
    header: bool,
    /// The reverse trait compares it ([`reverse_impls()`]). Not a position of an impl with a
    /// projection of `Self` (`Self::A`): the impl's `Self` is a concrete type, so `<Self as
    /// Tr<'a, 'c>>::G<'c>` is normalized away in the signature that the trait would compare, and
    /// with it the outlives bounds that the trait's declaration gives the original (`'c: 'a`)
    /// and that the Repeater's arguments carry as `&'a &'c ()`: the copy would seem to demand
    /// more than the original. The check against the witness and the header still compare it.
    reverse: bool,
}

/// The header of an impl of a trait as a position: the self type, with the generics of the impl and
/// the trait reference as a where predicate (`SelfTy: Trait<..>`). The copy cannot be declared as an
/// impl (the orphan rules), but both crates can state the header: it holds in the Leaker's crate by
/// the impl itself, so a function there assumes it, and the copy's must follow from it, and the
/// other way round. The trait path and the lifetimes and constants of its arguments are compared
/// that way, besides the types, and so are the generics of the impl where no type position can be.
fn header_position(item: &Item, args: &Args) -> Option<Position> {
    let i = match item {
        Item::Impl(i) if args.scope.is_empty() => i,
        _ => return None,
    };
    let path = match &i.trait_ {
        Some((None, path, _)) => path,
        _ => return None,
    };
    let mut generics = i.generics.clone();
    generics
        .make_where_clause()
        .predicates
        .push(WherePredicate::Type(PredicateType {
            lifetimes: None,
            bounded_ty: (*i.self_ty).clone(),
            colon_token: Default::default(),
            bounds: std::iter::once(TypeParamBound::Trait(TraitBound {
                paren_token: None,
                modifier: TraitBoundModifier::None,
                lifetimes: None,
                path: path.clone(),
            }))
            .collect(),
        }));
    let mut elided = Elided(false);
    elided.visit_path(path);
    if elided.0 {
        return None;
    }
    Some(Position {
        layers: vec![generics],
        self_sub: Some(SelfSub {
            ty: (*i.self_ty).clone(),
            trait_ref: Some(path.clone()),
            bound: false,
            implied: false,
        }),
        ty: (*i.self_ty).clone(),
    })
}

/// The entries of the copy that rustc must normalize to use a bound, and the names around: not
/// those in an associated type (`Item = <entry>`, `-> <entry>`), which it takes as they are.
#[derive(Default)]
struct Entries {
    /// Every name seen.
    names: HashSet<String>,
    any: bool,
    /// The names in the arguments of the entries that have some.
    args: HashSet<String>,
}

impl<'ast> Visit<'ast> for Entries {
    fn visit_ident(&mut self, i: &'ast Ident) {
        self.names.insert(i.to_string());
    }
    fn visit_type(&mut self, i: &'ast Type) {
        // A path through the Repeater is an entry: the names in its host and arguments are seen,
        // those of the slot of a const as its value.
        if let Some(types) = crate::entry_types(i) {
            if is_entry(i) {
                self.any = true;
                // The arguments of the entry, the tuple after the host.
                let mut inner = Entries::default();
                for arg in types.iter().skip(1) {
                    inner.visit_type(arg);
                }
                self.args.extend(inner.names);
            }
            for ty in &types {
                self.visit_type(ty);
            }
            return;
        }
        syn::visit::visit_type(self, i)
    }
    fn visit_assoc_type(&mut self, _: &'ast AssocType) {}
    fn visit_parenthesized_generic_arguments(&mut self, i: &'ast ParenthesizedGenericArguments) {
        i.inputs.iter().for_each(|input| self.visit_type(input));
    }
}

/// Whether the header of the copy cannot be stated as a where predicate (`SelfTy: Trait`): it names
/// an entry with arguments, whose Repeater impl has the bounds of the generics it is given, and the
/// function states a bound on one of those through another entry (`T: AsRef<<X as
/// Repeater<..>>::Type>`). rustc normalizes the predicate with the bounds not yet normalized and
/// fails to prove the impl's (E0277, though the copy of the impl compiles: its self type is not in
/// its environment). The header is left out then, and the reverse trait's method of it.
fn header_cycles(header: &Position) -> bool {
    let mut generics = header.layers[0].clone();
    let predicate = generics.make_where_clause().predicates.pop();
    let mut in_header = Entries::default();
    in_header.visit_type(&header.ty);
    predicate
        .iter()
        .for_each(|p| in_header.visit_where_predicate(p.value()));
    let cycles = |visit: &dyn Fn(&mut Entries)| {
        let mut unit = Entries::default();
        visit(&mut unit);
        unit.any && unit.names.intersection(&in_header.args).next().is_some()
    };
    generics
        .type_params()
        .any(|p| cycles(&|e| e.visit_type_param(p)))
        || generics
            .where_clause
            .iter()
            .flat_map(|w| &w.predicates)
            .any(|p| cycles(&|e| e.visit_where_predicate(p)))
}

/// The header of the copy of an impl whose original has a witness, and whether it is left out
/// ([`header_cycles()`]).
fn header_of_copy(copy: &Item, item: &Item, args: &Args) -> Option<(Position, bool)> {
    match (header_position(copy, args), header_position(item, args)) {
        (Some(copied), Some(original)) if !has_no_witness(&original) => {
            let cycles = header_cycles(&copied);
            Some((copied, cycles))
        }
        _ => None,
    }
}

/// Whether the type or the generics of a position have a projection of `Self` (`Self::A`,
/// `<Self as Tr>::A`).
fn projects_self(pos: &Position) -> bool {
    struct Projects(bool);
    impl<'ast> Visit<'ast> for Projects {
        fn visit_type_path(&mut self, i: &'ast TypePath) {
            let is_self = |ty: &Type| matches!(ty, Type::Path(TypePath { qself: None, path }) if path.is_ident("Self"));
            match &i.qself {
                Some(qself) => self.0 |= is_self(&qself.ty),
                None => {
                    let first = i.path.segments.first();
                    self.0 |= i.path.leading_colon.is_none()
                        && i.path.segments.len() > 1
                        && first.is_some_and(|seg| seg.ident == "Self");
                }
            }
            syn::visit::visit_type_path(self, i)
        }
    }
    let mut projects = Projects(false);
    projects.visit_type(&pos.ty);
    for layer in &pos.layers {
        projects.visit_generics(layer);
    }
    projects.0
}

/// The type positions of the copy that can be checked, with their index, and the header of an impl.
///
/// `item` is the original, `copy` the rewritten item. A position with an elided lifetime has no
/// witness.
fn comparable(copy: &Item, item: &Item, args: &Args, host: Option<&Host>) -> Vec<Check> {
    let original = collect_positions(item, None, args);
    let copied = collect_positions(copy, host, args);
    assert_eq!(original.len(), copied.len(), "test macro: positions differ");
    let header = match header_of_copy(copy, item, args) {
        Some((copied, false)) => Some(Check {
            j: original.len(),
            pos: copied,
            header: true,
            reverse: true,
        }),
        _ => None,
    };
    let mut out = Vec::new();
    // The host `Host<'host>` that the Visitor wrote is the checks' `Host<'static>`
    // ([`host_arg()`]).
    let host_lifetime = [(parse_quote!('host), parse_quote!('static))];
    for (j, (mut pos, orig)) in copied.into_iter().zip(original).enumerate() {
        if has_no_witness(&orig) {
            continue;
        }
        without_added_lifetimes(&mut pos, &orig);
        MapLifetimes(&host_lifetime).visit_type_mut(&mut pos.ty);
        for layer in &mut pos.layers {
            MapLifetimes(&host_lifetime).visit_generics_mut(layer);
        }
        let impl_self = matches!(item, Item::Impl(_)) && projects_self(&orig);
        out.push(Check {
            j,
            pos,
            header: false,
            reverse: !impl_self,
        });
    }
    out.extend(header);
    out
}

/// Takes out of the generics of `pos` the lifetimes that the copy declared and `orig` has not: the
/// name of an elided output (`'__tl_e0`), which no position with a witness uses.
fn without_added_lifetimes(pos: &mut Position, orig: &Position) {
    for (layer, original) in pos.layers.iter_mut().zip(&orig.layers) {
        let declared: HashSet<String> = (original.lifetimes())
            .map(|param| param.lifetime.ident.to_string())
            .collect();
        layer.params = std::mem::take(&mut layer.params)
            .into_iter()
            .filter(|param| match param {
                GenericParam::Lifetime(param) => {
                    declared.contains(&param.lifetime.ident.to_string())
                }
                _ => true,
            })
            .collect();
    }
}

/// Whether the copy has an entry here: a path through the Repeater.
fn is_entry(ty: &Type) -> bool {
    crate::is_entry_path(ty)
}

pub(crate) fn check_fn(
    id: u64,
    j: usize,
    pos: &Position,
    target: &Path,
    host: Option<&Type>,
) -> TokenStream {
    let (generics, ty) = lowered(pos, Implementor::Fixed);
    let mut targs = type_args(&generics);
    if pos.self_sub.as_ref().is_some_and(|sub| sub.bound) {
        let host = host.expect("a trait has a host");
        targs.push(quote!(#host));
    }
    let name = ident(&format!("__tl_chk_{}_{}", id, j));
    let witness = witness_name(id, j);
    let (params, where_clause) = (&generics.params, &generics.where_clause);
    let path = target;
    // The type is the result: like the parameter of a method, it gives the implied bounds (`T: 'a`
    // for `&'a T`) that the original relies on. It is under a `*mut` as the witness has it
    // (`invariant_in()`), so the two types must be equal, not only one a subtype of the other.
    let ty = invariant_in(ty);
    quote! {
        #[allow(non_snake_case, dead_code)]
        fn #name<#params>() -> ::core::marker::PhantomData<#ty> #where_clause {
            #path::#witness::<#(#targs),*>()
        }
    }
}

/// The type and const arguments that a call passes on to a function with the generics (the
/// lifetimes are inferred).
fn type_args(generics: &Generics) -> Vec<TokenStream> {
    generics
        .params
        .iter()
        .filter_map(|param| match param {
            GenericParam::Type(t) => {
                let ident = &t.ident;
                Some(quote!(#ident))
            }
            GenericParam::Const(c) => {
                let ident = &c.ident;
                Some(quote!(#ident))
            }
            GenericParam::Lifetime(_) => None,
        })
        .collect()
}

/// The reverse of the checks, for the checks against the Leaker's witnesses.
///
/// A check (`check_fn()`) calls the witness, which has the original's generics, from a function
/// with the copy's: a copy with weaker bounds fails, one with stronger bounds does not. The other
/// way round needs a function with the original's generics that takes the copy's, and the
/// original's names are the Leaker's. So the witnesses are also the methods of a trait there
/// (`reverse_trait()`), and the Referrer's crate implements it for a type of its own with the
/// methods of the copy. rustc compares each method with the trait's: the bounds of the copy must
/// follow from the original's (E0276, outlives bounds included: a copy that turns `?Sized` into
/// `Sized`, or adds `'b: 'a` or a predicate, fails), the generics must be the same (E0049, E0195),
/// and the type it returns the same (`*mut`). For a trait the implementor is the host, as in the
/// checks: the copy is an impl for it.
fn reverse_impls(id: u64, target: &Path, checks: &[Check], host: Option<&Type>) -> TokenStream {
    let methods: Vec<TokenStream> = checks
        .iter()
        .filter(|c| c.reverse)
        .map(|check| {
            method(
                id,
                check.j,
                &check.pos,
                Implementor::Fixed,
                TokenStream::new(),
            )
        })
        .collect();
    if methods.is_empty() {
        return TokenStream::new();
    }
    let mut trait_path = target.clone();
    trait_path.segments.push(reverse_trait(id).into());
    let implementor = host.map(|host| quote!(<#host>));
    let probe = ident(&format!("__TlProbe_{}_0", id));
    quote! {
        #[allow(non_camel_case_types, dead_code)]
        struct #probe;
        impl #trait_path #implementor for #probe {
            #(#methods)*
        }
    }
}

/// `ty` with each lifetime of `generics` in it: `(&'a (), &'b (), ty)`. The functions have no
/// inputs, so a lifetime that the signature does not name would be free for a call to choose (a
/// bound on it would not be compared), and one that only a bound names is early-bound where one in
/// the type of the copy may not be (E0195 against the trait of the reverse check).
fn pinned(generics: &Generics, ty: Type) -> Type {
    let lifetimes: Vec<&Lifetime> = generics
        .params
        .iter()
        .filter_map(|param| match param {
            GenericParam::Lifetime(l) => Some(&l.lifetime),
            _ => None,
        })
        .collect();
    if lifetimes.is_empty() {
        return ty;
    }
    parse_quote!((#(&#lifetimes (),)* #ty))
}

// ---------------------------------------------------------------------------------------------
// Entry points.
// ---------------------------------------------------------------------------------------------

fn dollar() -> Punct {
    Punct::new('$', Spacing::Alone)
}

/// The errors of a rejection (`__tl_errors_<id>!`, after the report): each is its message, the
/// tokens it is about, its first note, its `Reason`, the kind of its syntax ([`syntax_kind()`]) and
/// its assumptions (joined with `, `), which `\u{1f}` separates, and `\u{1d}` separates the errors.
fn rejection_text(errors: &[ErrorItem]) -> String {
    let clean = |text: &str| -> String { text.replace(['\n', '|', '\u{1f}', '\u{1d}'], " ") };
    errors
        .iter()
        .map(|item| {
            let assumptions: Vec<String> = item
                .assumptions
                .iter()
                .map(|assumption| clean(&assumption.to_token_stream().to_string()))
                .collect();
            format!(
                "{}\u{1f}{}\u{1f}{}\u{1f}{:?}\u{1f}{}\u{1f}{}",
                clean(&item.message),
                clean(&item.syntax.to_string()),
                clean(item.notes.first().map(|(_, n)| n.as_str()).unwrap_or("")),
                item.reason,
                syntax_kind(item),
                assumptions.join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("\u{1d}")
}

/// The kind of the syntax of `error` as the reports of the property test name it (`Type`, `Trait`,
/// `Expr`, `Macro`, `Unreadable`), which the error does not carry: told from its reason, its syntax
/// and its first note, for the shapes that the generator writes.
///
/// - A macro: its path is written with its `!`.
/// - The trait of a trait object or of `impl Trait`: a note is at the object (`dyn Tr + 'a`).
/// - `NotAType`: a path in a value (its note says that the copy writes the value as it is), a
///   bound with a binder or in parentheses (`for<'h> Fn(..)`, unreadable), else a trait.
/// - `Unreadable`: the syntax itself (`cannot analyze ..`), else the type that holds it.
/// - `UnconstrainedLifetime`: a trait of a trait object that takes the lifetime, or one written
///   with `Fn(..)` or an associated type binding, else a type.
/// - Any other reason: a type.
fn syntax_kind(error: &ErrorItem) -> &'static str {
    let tokens: Vec<TokenTree> = error.syntax.clone().into_iter().collect();
    if matches!(tokens.last(), Some(TokenTree::Punct(punct)) if punct.as_char() == '!') {
        return "Macro";
    }
    let note = error.notes.first().map_or("", |(_, note)| note.as_str());
    let squashed = |tokens: &TokenStream| tokens.to_string().replace(char::is_whitespace, "");
    let syntax = squashed(&error.syntax);
    let object = error.notes.iter().any(|(at, _)| {
        let mut at = at.clone().into_iter();
        let keyword =
            matches!(at.next(), Some(TokenTree::Ident(ident)) if ident == "dyn" || ident == "impl");
        let rest = squashed(&at.collect());
        keyword && (rest == syntax || rest.starts_with(&format!("{}+", syntax)))
    });
    if object {
        return "Trait";
    }
    match error.reason {
        Reason::NotAType => {
            let bound_written = match tokens.first() {
                Some(TokenTree::Ident(ident)) => ident == "for",
                Some(TokenTree::Group(group)) => {
                    group.delimiter() == proc_macro2::Delimiter::Parenthesis
                }
                _ => false,
            };
            if note.contains(", which the copy writes as it is") {
                "Expr"
            } else if bound_written {
                "Unreadable"
            } else {
                "Trait"
            }
        }
        Reason::Unreadable if error.message.starts_with("cannot analyze") => "Unreadable",
        Reason::UnconstrainedLifetime => {
            let trait_written = match parse2::<TypePath>(error.syntax.clone()) {
                Ok(TypePath { qself: None, path }) => match path.segments.last() {
                    Some(seg) => match &seg.arguments {
                        PathArguments::Parenthesized(_) => true,
                        PathArguments::AngleBracketed(args) => args.args.iter().any(|arg| {
                            matches!(
                                arg,
                                GenericArgument::AssocType(_)
                                    | GenericArgument::AssocConst(_)
                                    | GenericArgument::Constraint(_)
                            )
                        }),
                        PathArguments::None => false,
                    },
                    None => false,
                },
                _ => false,
            };
            if note.starts_with("the lifetime of the trait object defaults to") || trait_written {
                "Trait"
            } else {
                "Type"
            }
        }
        _ => "Type",
    }
}

/// [`crate::allow_every_cause()`], which must drop every error (they are a flat list). If one
/// remains the macro panics, so the Leaker's crate does not build and the run fails (`ALLOW LEFT
/// ERRORS`, which `tests/prop_cross_crate` reads).
fn allow_all(result: Referrer, what: &str) -> Referrer {
    let allowed = crate::allow_every_cause(result);
    if !allowed.errors().iter().all(crate::written_by_host) {
        panic!(
            "ALLOW LEFT ERRORS: {}: allow() of the assumptions of every error left {}: {}",
            what,
            allowed.errors().len(),
            crate::messages(allowed.errors()).replace('\n', " ; ")
        );
    }
    allowed
}

/// What [`leak()`] does with an item that the Leaker rejects.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    /// `#[prop_leak]`: the item is not leaked (`rej`).
    Plain,
    /// `#[prop_leak_accept]`: accepted if `allow()` of every cause drops every error.
    Accept,
    /// `#[prop_leak_result]`: accepted with its errors, which the Referrer's macro allows or reports.
    Result,
}

/// `#[prop_leak(..)]`, and, with `accept`, `#[prop_leak_accept(..)]` (`TYPE_LEAK_PROP_ACCEPT`).
///
/// With `accept`, an item that the Leaker rejects is emitted with the Referrer of `finish()` as an
/// accepted item (the Repeater's impls, the witnesses, the macro of the Referrer, which copies the
/// part that conflicts as written), with the status `acc`. `Referrer::assume()` of the assumptions
/// of every error must drop every error ([`allow_all()`]: the macro panics otherwise). The errors are what the report says (and what
/// `family()` of the harness explains).
///
/// With `Mode::Result` the same item is emitted whatever the errors, and the macro of the Referrer
/// carries the Referrer with them in place of the recovered one.
///
/// With `Args::cut` (`TYPE_LEAK_PROP_CUT`) the copy is that of the cut item ([`cut_written()`]) and
/// the macro carries the Referrer with its errors in every mode: an item whose copy writes none of
/// them is emitted for the Referrer's crate that has none of the Leaker's names (the status `cut`,
/// or `ok` if it had no error), the others as `acc` (or rejected, with `Mode::Plain`).
pub(crate) fn leak(attr: TokenStream, item: TokenStream, mode: Mode) -> Result<TokenStream> {
    let accept = mode != Mode::Plain;
    let mut args: Args = parse2(attr)?;
    let original: Item = parse2(item)?;
    let id = args.id;
    let kind = kind_name(&original);
    let report_name = ident(&format!("__tl_report_{}", id));
    let errors_name = ident(&format!("__tl_errors_{}", id));
    let mac_name = ident(&format!("__tl_prop_{}", id));
    let dollar = dollar();
    let (result, context, assertions) = analyze(&original, &args);
    // The results of `View::check()` (`via = "check"`), which the copy must agree with.
    let checked = CHECKED.with(|checked| checked.take());
    // `TYPE_LEAK_PROP_FAST`: the analysis of every part gives what the scan and the analysis give.
    if args.fast && args.scope.is_empty() && args.via.is_empty() {
        fast_check(&original, &args, (&result, context, &assertions));
    }
    // Another call of the same API gives the same analysis as the plain scope. A call of a `View`
    // in `enter_generics(&Generics::default(), ..)` (`nested` and `view`) is compared with
    // `View::visit_item()` in the same outer scope (the scope `nested`), where the generics are
    // local on both sides.
    if !args.via.is_empty() {
        let mut plain_args = args.clone();
        plain_args.via = if args.via == "check" {
            "unchecked".to_string()
        } else {
            String::new()
        };
        if matches!(args.via.as_str(), "nested" | "view") {
            plain_args.scope = "nested".to_string();
        }
        let (plain, plain_context, plain_assertions) = analyze(&original, &plain_args);
        let plain = (&plain, plain_context, &plain_assertions);
        let same = same_analysis((&result, context, &assertions), plain, &args);
        // `intern_*` proves a bare name also by a type after it, a scope of `enter_*` only by one
        // before: the via is analyzed again with the names that the plain scope leaks alone vouched
        // to be types.
        let intern = plain_args.scope.is_empty() && plain_args.via.is_empty();
        if same.is_err() && !args.bare_types && intern {
            let proved = proved_names(plain.0);
            let rule = move |assumption: &Assumption| matches!(assumption, Assumption::IsType(path) if proved.contains(&quote!(#path).to_string()));
            let (got, got_context, got_assertions) =
                analyze_config(&original, &args, (config_of(&args, None), rule));
            same_analysis((&got, got_context, &got_assertions), plain, &args)?;
        } else {
            same?;
        }
    }
    // `allow_stages`: for each rule what the two stages leave, and the copies after them (nothing is
    // emitted otherwise).
    let mut stages_macro = TokenStream::new();
    let mut stage_copies: Vec<StageCopy> = Vec::new();
    if args.stages {
        for rule in Rule::ALL {
            let (copies, stages) = rule_stage(&original, &args, rule);
            stage_copies.extend(copies);
            stages_macro.extend(stages);
        }
    }
    // The bare spelling of a trait of the prelude: its twin in full gives the same entries if the
    // names of the prelude are allowed, and it is a relative path if they are not.
    let first = result
        .clone()
        .finished()
        .map(|referrer| (referrer, context, assertions.clone()));
    let twin = crate::bare::check(
        &original,
        args.scope == "impl",
        args.prelude,
        &first,
        |twin| analysis(twin, &args),
    )?;
    // The errors of the analysis (none if it succeeded).
    let errors: Vec<ErrorItem> = result.errors().to_vec();
    // `TYPE_LEAK_PROP_CUT`: the copy is that of the item with what crate B's macro cuts taken out
    // ([`crate::cut::cut_item()`]): its witnesses, its positions and its copy are those of `subject`;
    // the Leaker's crate keeps the whole item, and the analysis is that of the whole item.
    let subject = if args.cut {
        crate::cut::cut_item(&original)
    } else {
        original.clone()
    };
    // With `cut`, an item whose errors the cut copy does not write (`finish()` reports none after
    // it, which includes an item with no error) is copied in the Referrer's crate that has none of
    // the Leaker's names, whatever the mode: the copy must compile there. Else the item is left
    // alone as a rejection (`Mode::Plain`), or copied in the crate of the accepted items.
    //
    // F128's errors ([`crate::written_by_host()`]) are written only where the copy cannot name the
    // lifetime that the host breaks: without `cut`, an item whose whole copy writes no error is as
    // one without errors, and one whose copy writes such an error is rejected in every mode (no
    // rule drops it).
    let written = if args.cut {
        Some(cut_written(&result, context, &original, &args)?)
    } else if errors.iter().any(crate::written_by_host) {
        let dummy: Path = parse_quote!(::__dummy);
        Some(whole_reported(&result, context, &original, &args, &dummy, false)?.0)
    } else {
        None
    };
    let cut_clean = written.as_ref().is_some_and(Vec::is_empty);
    let host_written = (written.iter().flatten()).any(crate::written_by_host);
    // The report lists F128's errors only where the copy writes them.
    let shown: Vec<ErrorItem> = (errors.iter())
        .filter(|error| {
            !crate::written_by_host(error) || written.as_ref().is_none_or(|w| w.contains(error))
        })
        .cloned()
        .collect();
    // `__tl_carry_<id>!` hands the result, with its errors, to a macro of another crate
    // ([`carry()`]), with the tokens of the errors as the Leaker has them (those of the report).
    let carry_macro = {
        let carry_name = ident(&format!("__tl_carry_{}", id));
        let carried = result.to_token_stream();
        let expected = shown
            .iter()
            .map(|e| e.to_token_stream().to_string())
            .collect::<Vec<_>>()
            .join("\u{1d}");
        quote! {
            #[doc(hidden)]
            #[macro_export]
            macro_rules! #carry_name {
                (#dollar(#dollar t:tt)*) => {
                    #dollar crate::__macro::__prop_carry! {
                        { #carried } { #expected } #dollar(#dollar t)*
                    }
                };
            }
        }
    };
    if !errors.is_empty() {
        // With `accept`, every error is allowed by its assumptions, which must drop every error but
        // F128's: the Referrer is the recovered one either way.
        if accept {
            allow_all(result.clone(), &format!("item {}", id));
        }
        if (mode == Mode::Plain || host_written) && !cut_clean {
            // The item is not leaked: the Leaker's crate still has it.
            let reason = crate::messages(&shown).replace(['\n', '|'], " ");
            let report = format!("{}|{}|rej|{}", id, kind, reason);
            let errors = rejection_text(&shown);
            // The copy of `allow_stages` is made all the same, and compares with the witnesses,
            // which the item has no other output for.
            let (head, tail, stage_macros) = if stage_copies.is_empty() {
                (quote!(#original), TokenStream::new(), TokenStream::new())
            } else {
                let (mut impls, mut assertions, mut macros) =
                    (Vec::new(), TokenStream::new(), TokenStream::new());
                for stage in stage_copies {
                    impls.extend(stage.impls);
                    assertions.extend(stage.assertions);
                    macros.extend(stage.macros);
                }
                let (head, tail) = place(
                    &original,
                    impls,
                    &assertions,
                    witnesses_of(&original, &args),
                )?;
                (head, tail, macros)
            };
            return Ok(quote! {
                #head
                #tail
                #stage_macros
                #stages_macro
                #carry_macro
                #[doc(hidden)]
                #[macro_export]
                macro_rules! #report_name { () => { #report }; }
                #[doc(hidden)]
                #[macro_export]
                macro_rules! #errors_name { () => { #errors }; }
                #[doc(hidden)]
                #[macro_export]
                macro_rules! #mac_name { (#dollar(#dollar t:tt)*) => {}; }
            });
        }
        args.accepted = !cut_clean;
    }
    // What the macro of the Referrer carries: the result with its errors, or the Referrer. With
    // `cut` the Referrer's macro decides which errors its copy writes.
    let carried = (mode == Mode::Result || args.cut).then(|| result.to_token_stream());
    // The recovered Referrer: the parts that conflict are copied as written. `finish()` of the
    // result with every error allowed: if one stays, the macro panics (`ALLOW LEFT ERRORS`).
    let referrer = crate::recovered(result.clone());
    let carried = carried.unwrap_or_else(|| referrer.to_token_stream());

    let status = if args.accepted {
        "acc"
    } else if !shown.is_empty() && args.cut {
        "cut"
    } else {
        "ok"
    };
    let errors = rejection_text(&shown);
    // Count what the Referrer will check, by rewriting a copy here too.
    let counted = count_copy(&result, context, &subject, &args, status, twin, &checked)?;
    let mut impls = counted.impls;
    let report = counted.report;
    let witnesses = witnesses_of(&subject, &args);
    let mut assertions = assertions;
    let mut stage_macros = TokenStream::new();
    for stage in stage_copies {
        impls.extend(stage.impls);
        assertions.extend(stage.assertions);
        stage_macros.extend(stage.macros);
    }

    let (head, tail) = place(&original, impls, &assertions, witnesses)?;
    let args_tokens = args.tokens();
    Ok(quote! {
        #head
        #tail
        #stage_macros
        #stages_macro
        #carry_macro
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #report_name { () => { #report }; }
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #errors_name { () => { #errors }; }
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #mac_name {
            (#dollar(#dollar t:tt)*) => {
                #dollar crate::__macro::__prop_apply! {
                    { #carried , #context }
                    { #args_tokens }
                    { #original }
                    #dollar(#dollar t)*
                }
            };
        }
    })
}

/// The analysis through `via` and the one of the plain scope are the same: the context, the
/// Referrer, the errors (their tokens, spans aside) and the assertions. `View::check()` leaves
/// nothing in the Leaker, and the scopes given by parts or by other calls give what the walk gives.
fn same_analysis(
    got: (&Referrer, ContextId, &TokenStream),
    plain: (&Referrer, ContextId, &TokenStream),
    args: &Args,
) -> Result<()> {
    let errors = |result: &Referrer| -> Vec<String> {
        result
            .errors()
            .iter()
            .map(|e| e.to_token_stream().to_string())
            .collect()
    };
    // Only `intern_*` sees that an item is `pub`, which gives its `Self` the impls for any type
    // (`SelfRequirement::Public`): `enter_type()` gives `SelfRequirement::Type`.
    let referrer =
        |result: &Referrer| without_public_self(crate::recovered(result.clone()).to_token_stream());
    // `View::visit_item()` returns no context and interns none for the item, which the call of
    // `View::enter_*` (`nested`, `view`) does (the one it returns, that its copy uses): its Referrer
    // has one context more, and the numbers after it differ ([`ByDeclaration`]).
    let item_context = matches!(args.via.as_str(), "nested" | "view");
    let same_referrer = if item_context {
        let (mut got_named, plain_named) = (
            ByDeclaration::of(referrer(got.0)),
            ByDeclaration::of(referrer(plain.0)),
        );
        got_named.without_context(got.1);
        got_named == plain_named
    } else {
        referrer(got.0).to_string() == referrer(plain.0).to_string()
    };
    let same_assertions = if item_context {
        assertion_set(got.2) == assertion_set(plain.2)
    } else {
        got.2.to_string() == plain.2.to_string()
    };
    let what = if !item_context && got.1 != plain.1 {
        Some("the context")
    } else if !same_referrer {
        Some("the Referrer")
    } else if errors(got.0) != errors(plain.0) {
        Some("the errors")
    } else if !same_assertions {
        Some("the assertions")
    } else {
        None
    };
    match what {
        None => Ok(()),
        Some(what) => Err(Error::new(
            Span::call_site(),
            format!(
                "VIA DIFFERS: the analysis through `via = \"{}\"` of the scope `{}` gives another {} than the plain scope",
                args.via, args.scope, what
            ),
        )),
    }
}

/// The checks of [`Referrer::assertions()`], one per primitive name, sorted. `View::enter_*`
/// analyzes the parameter defaults after the walk and `View::visit_item()` before it, so the two
/// meet the names in another order; each check stands alone.
fn assertion_set(assertions: &TokenStream) -> Vec<String> {
    if assertions.is_empty() {
        return Vec::new();
    }
    let item: ItemConst = parse2(assertions.clone()).expect("the assertions are one const item");
    let mut checks: Vec<String> = match *item.expr {
        Expr::Block(block) => (block.block.stmts.iter())
            .map(|stmt| stmt.to_token_stream().to_string())
            .collect(),
        other => panic!("the assertions: {}", other.to_token_stream()),
    };
    checks.sort();
    checks
}

/// A serialized Referrer with each context named by its declaration (the tokens that declare it:
/// its generics, its `Self`) in place of its number. The contexts that no entry has are a sorted
/// list, as their order is that of the numbers. Two of them are equal if they differ only in the
/// numbers.
struct ByDeclaration {
    /// The text before the groups, the parts included (a part names its context by declaration), and
    /// the text after them.
    others: String,
    /// The declaration of each context, by number.
    names: std::collections::BTreeMap<usize, String>,
    /// The groups that have entries, in order: the declaration of the context and the entries.
    groups: Vec<String>,
    /// The declarations of the contexts without an entry, sorted.
    empty: Vec<String>,
}

impl PartialEq for ByDeclaration {
    fn eq(&self, other: &Self) -> bool {
        (&self.others, &self.groups, &self.empty) == (&other.others, &other.groups, &other.empty)
    }
}

impl ByDeclaration {
    /// Reads `tokens`, which are those of a Referrer (the grammar is at `FORMAT_TAG_PREFIX` in the
    /// library): the tag, the parts, `removed [..]`, `no_lifetimes [..]`, the number of groups, the
    /// groups, the errors.
    fn of(tokens: TokenStream) -> Self {
        let tokens: Vec<TokenTree> = tokens.into_iter().collect();
        let is_word = |at: usize, word: &str| matches!(tokens.get(at), Some(TokenTree::Ident(i)) if i == word);
        let is_punct = |at: usize, c: char| matches!(tokens.get(at), Some(TokenTree::Punct(p)) if p.as_char() == c);
        let group_of = |at: usize, delimiter: Delimiter| match tokens.get(at) {
            Some(TokenTree::Group(group)) if group.delimiter() == delimiter => Some(group.clone()),
            _ => None,
        };
        // The tag, the parts, `removed [..]` and `no_lifetimes [..]`, and the number of groups.
        let mut at = 1;
        let parts = group_of(at, Delimiter::Bracket);
        at += usize::from(parts.is_some());
        let mut words = Vec::new();
        for word in ["removed", "no_lifetimes"] {
            if is_word(at, word) {
                words.push(format!("{} {}", word, tokens[at + 1]));
                at += 2;
            }
        }
        if matches!(tokens.get(at), Some(TokenTree::Literal(_))) {
            at += 1;
        }
        // Each group is `[# id] [declaration] ( entries )`; a declaration ends with `;`.
        let (mut next, mut names, mut runs) = (0, std::collections::BTreeMap::new(), Vec::new());
        while at < tokens.len() && !is_punct(at, '@') {
            let mut id = next;
            if is_punct(at, '#') {
                id = tokens[at + 1]
                    .to_string()
                    .parse()
                    .expect("a context number");
                at += 2;
            }
            let start = at;
            while !(group_of(at, Delimiter::Parenthesis).is_some()
                && (at == start || is_punct(at - 1, ';')))
            {
                at += 1;
            }
            let declaration: TokenStream = tokens[start..at].iter().cloned().collect();
            names.entry(id).or_insert_with(|| declaration.to_string());
            let entries = group_of(at, Delimiter::Parenthesis).expect("the entries of a group");
            runs.push((id, entries.stream().to_string()));
            at += 1;
            next = id + 1;
        }
        let tail: TokenStream = tokens[at..].iter().cloned().collect();
        // A part names its context, and the context of its anchor after `in (..)`, by number.
        let name_of = |token: &TokenTree| match token {
            TokenTree::Literal(number) => {
                names[&number.to_string().parse::<usize>().unwrap()].clone()
            }
            _ => unreachable!("a context number"),
        };
        let parts = parts.map(|parts| {
            let inner: Vec<TokenTree> = parts.stream().into_iter().collect();
            // `KIND ( CAUSE ) id`, and `in ( Type ) id`.
            let named = |at: usize| {
                at >= 2
                    && matches!(&inner[at], TokenTree::Literal(_))
                    && matches!(&inner[at - 1], TokenTree::Group(g) if g.delimiter() == Delimiter::Parenthesis)
                    && matches!(&inner[at - 2], TokenTree::Ident(i)
                        if ["type", "trait", "unreadable", "in"].contains(&i.to_string().as_str()))
            };
            (inner.iter().enumerate())
                .map(|(at, token)| match named(at) {
                    true => format!("<{}>", name_of(token)),
                    false => token.to_string(),
                })
                .collect::<Vec<_>>()
                .join(" ")
        });
        let (mut groups, mut empty) = (Vec::new(), Vec::new());
        for (id, entries) in runs {
            if entries.is_empty() {
                empty.push(names[&id].clone());
            } else {
                groups.push(format!("{} ({})", names[&id], entries));
            }
        }
        empty.sort();
        ByDeclaration {
            others: format!(
                "{} {} {} {}",
                tokens[0],
                parts.unwrap_or_default(),
                words.join(" "),
                tail
            ),
            names,
            groups,
            empty,
        }
    }

    /// Leaves out the context `id` that `View::enter_*` returns for the item: it has no entry, and
    /// `View::visit_item()` interns none, unless it is the outer scope's own `declared < > ;`
    /// (an item with no generics, that no entry makes name its `Self`), which both have.
    fn without_context(&mut self, id: ContextId) {
        let declaration = self.declaration(id);
        if declaration != "declared < > ;" {
            let at = self.empty.iter().position(|name| name == declaration);
            let at = at.expect("the context of the item, without an entry");
            self.empty.remove(at);
        }
    }

    /// The declaration of the context `id`.
    fn declaration(&self, id: ContextId) -> &str {
        &self.names[&id.index()]
    }
}

/// The names that `referrer` leaks alone (`LEN`), as text.
fn proved_names(referrer: &Referrer) -> HashSet<String> {
    let alone = |ty: &Type| match ty {
        Type::Path(TypePath { qself: None, path }) => path.get_ident().map(|i| i.to_string()),
        _ => None,
    };
    referrer.iter().filter_map(|(_, ty, _)| alone(ty)).collect()
}

/// The serialized Referrer `tokens` with the `Self` of a `pub` item, `Self pub = T where .. ;`,
/// written as that of any other item, `Self = T ;`.
fn without_public_self(tokens: TokenStream) -> TokenStream {
    let tokens: Vec<TokenTree> = tokens.into_iter().collect();
    let mut written = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        let public = matches!(&tokens[at], TokenTree::Ident(i) if i == "Self")
            && matches!(tokens.get(at + 1), Some(TokenTree::Ident(i)) if i == "pub");
        if !public {
            written.push(tokens[at].clone());
            at += 1;
            continue;
        }
        written.push(tokens[at].clone());
        at += 2;
        // The type, then the inferred outlives bounds up to the `;`, which are left out.
        let mut bounds = false;
        while at < tokens.len() {
            match &tokens[at] {
                TokenTree::Punct(p) if p.as_char() == ';' => break,
                TokenTree::Ident(i) if i == "where" => bounds = true,
                token if !bounds => written.push(token.clone()),
                _ => (),
            }
            at += 1;
        }
    }
    written.into_iter().collect()
}

// ---------------------------------------------------------------------------------------------
// The fast path (`TYPE_LEAK_PROP_FAST`).
// ---------------------------------------------------------------------------------------------

/// What a caller of the Leaker can see of one analysis of an item, to compare with another: each
/// part as text under its name (the first difference names it), and the values that have an `==`.
struct Seen {
    parts: Vec<(&'static str, String)>,
    /// The Referrer after `allow()` of every error: `finish()` of the result if it has no error.
    referrer: Option<Referrer>,
    /// The errors, compared with `ErrorItem ==`.
    errors: Vec<ErrorItem>,
}

/// The text of a panic caught by [`guarded()`].
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    match (
        payload.downcast_ref::<String>(),
        payload.downcast_ref::<&str>(),
    ) {
        (Some(text), _) => text.clone(),
        (None, Some(text)) => text.to_string(),
        _ => "(no message)".to_string(),
    }
}

/// `f`, or the text of the panic that it ended with: a panic of a call is part of what a caller
/// sees, and one that only the scanned item or its twin has is a difference.
fn guarded<T>(f: impl FnOnce() -> T) -> std::result::Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| panic_text(&*p))
}

/// The impls of the Repeater, as text: the entry and the tokens of each, or the panic of the call.
fn impls_text(result: &Referrer, id: u64) -> String {
    let projection = crate::projection(parse_quote!(crate::Repeater), id);
    match guarded(|| result.repeater_impls(&projection)) {
        Err(panic) => format!("panic: {}", panic),
        Ok(impls) => (result.iter().zip(impls))
            .map(|((entry, _, _), r)| format!("{} {}", entry, r.to_token_stream()))
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

impl Seen {
    /// Everything that `Referrer` and `Referrer::assertions()` give for an analysis
    /// of the item with `args`: the context, the assertions (with their spans), the result as
    /// tokens, its errors (all that they say, and the spans of their diagnostics), the result
    /// after `allow()` of every cause, `finish()`, the helpers of the Referrer, `complete_args()`
    /// for the item's own generics, and `repeater_impls()` for the projections that the macro
    /// uses.
    fn of(args: &Args, result: &Referrer, context: ContextId, assertions: &TokenStream) -> Seen {
        let mut parts: Vec<(&'static str, String)> = Vec::new();
        parts.push(("the ContextId", format!("{:?}", context)));
        parts.push(("the assertions", assertions.to_string()));
        parts.push(("the spans of the assertions", format!("{:?}", assertions)));
        parts.push((
            "the result (Referrer and errors) as tokens",
            result.to_token_stream().to_string(),
        ));
        let errors: Vec<ErrorItem> = result.errors().to_vec();
        let error_text = |error: &ErrorItem| {
            let notes: Vec<String> = error
                .notes
                .iter()
                .map(|(tokens, note)| format!("{} => {}", tokens, note))
                .collect();
            let help = error
                .help
                .as_ref()
                .map(|(tokens, help)| format!("{} => {}", tokens, help));
            let paths: Vec<String> = error
                .assumptions
                .iter()
                .map(|assumption| assumption.to_token_stream().to_string())
                .collect();
            format!(
                "{} | {} | {} | {:?} | {:?} | {}",
                error.to_token_stream(),
                error.message,
                notes.join(" ; "),
                help,
                error.reason,
                paths.join(" , ")
            )
        };
        let texts: Vec<String> = errors.iter().map(error_text).collect();
        parts.push(("the errors", texts.join("\n")));
        let spans = guarded(|| {
            let spans: Vec<String> = errors
                .iter()
                .map(|error| format!("{:?}", error.to_compile_error()))
                .collect();
            spans.join("\n")
        });
        parts.push((
            "the spans of the errors",
            spans.unwrap_or_else(|panic| format!("panic: {}", panic)),
        ));
        let allowed = result.clone().assume(|_: &Assumption| true);
        parts.push((
            "the result after assume() of everything (the entries that need no Self removed)",
            allowed.to_token_stream().to_string(),
        ));
        let finished = match result.clone().finished() {
            Ok(referrer) => format!("Ok: {}", referrer.to_token_stream()),
            Err(error) => format!("Err: {} | {}", error, error.to_token_stream()),
        };
        parts.push(("finish()", finished));
        let referrer = crate::allow_every_cause(result.clone()).finished().ok();
        if let Some(referrer) = &referrer {
            parts.push((
                "the helpers of the Referrer",
                format!(
                    "is_empty={} has_self={} has_context={} entries={}",
                    referrer.is_empty(),
                    referrer.has_self(),
                    referrer.has_context(context),
                    referrer.iter().count()
                ),
            ));
            let projection = crate::projection(parse_quote!(crate::Repeater), args.id);
            let complete = guarded(|| {
                let given: [&GenericArgument; 0] = [];
                match referrer.complete_args(context, given, &projection) {
                    Ok(substitute) => format!("Ok({:?})", substitute),
                    Err(error) => format!("Err({})", error),
                }
            });
            parts.push((
                "complete_args() for the item's generics",
                complete.unwrap_or_else(|panic| format!("panic: {}", panic)),
            ));
        }
        // The impls of the Repeater (`repeater_impls()`).
        parts.push(("repeater_impls()", impls_text(result, args.id)));
        Seen {
            parts,
            referrer,
            errors,
        }
    }

    /// The name of the first part that differs, if any.
    fn differs(&self, other: &Seen) -> Option<&'static str> {
        if self.parts.len() != other.parts.len() {
            return Some("the parts that were observed");
        }
        for ((name, a), (_, b)) in self.parts.iter().zip(&other.parts) {
            if a != b {
                return Some(name);
            }
        }
        if self.referrer != other.referrer {
            return Some("the Referrer (==)");
        }
        if self.errors != other.errors {
            return Some("the errors (==)");
        }
        None
    }
}

/// What a second call on the same Leaker gives: the item given again (the results of any later call
/// must be the same, so the Leaker has to keep what the first one found in the same way). The
/// contexts of both calls, the assertions and the result as tokens.
fn later_call<A: Allow>(item: &Item, args: &Args, rule: A) -> Vec<(&'static str, String)> {
    let mut leaker = Leaker::with_rule(rule);
    leaker.check_values = args.values;
    leaker.check_bodies = args.values;
    let first = analyze_scope(&mut leaker, item, args);
    let second = analyze_scope(&mut leaker, item, args);
    let result = leaker.into_referrer();
    let assertions = result.assertions();
    vec![
        (
            "the ContextIds of two calls",
            format!("{:?} {:?}", first, second),
        ),
        ("the assertions after two calls", assertions.to_string()),
        (
            "the spans of the assertions after two calls",
            format!("{:?}", assertions),
        ),
        (
            "the result after two calls",
            result.to_token_stream().to_string(),
        ),
    ]
}

/// The name of the probes ([`marked()`]): plain, so the scan of the Leaker accepts them without
/// asking the rule, and the analysis asks about each that it reads.
const PROBE: &str = "tl_probe";

/// The name of the tags ([`marked()`]): raw, so the scan declines each part that has one, and the
/// analysis reads it and asks about the tag.
const TAG: &str = "r#tl_analyzed";

/// `item` with the attribute `#[{name}]` first, and `#[{name}_{n}]` last on its member `n`: its
/// fields (also those of the variants of an enum), and the items of a trait or of an impl.
fn marked(item: &Item, name: &str) -> (Item, usize) {
    let mut item = item.clone();
    let mut n = 0;
    let mut attr = |member: bool| -> Attribute {
        let text = if member {
            n += 1;
            format!("{}_{}", name, n - 1)
        } else {
            name.to_string()
        };
        let path: Path = parse_str(&text).unwrap();
        parse_quote!(#[#path])
    };
    match &mut item {
        Item::Struct(i) => {
            i.attrs.insert(0, attr(false));
            i.fields.iter_mut().for_each(|f| f.attrs.push(attr(true)));
        }
        Item::Enum(i) => {
            i.attrs.insert(0, attr(false));
            for variant in &mut i.variants {
                variant
                    .fields
                    .iter_mut()
                    .for_each(|f| f.attrs.push(attr(true)));
            }
        }
        Item::Union(i) => {
            i.attrs.insert(0, attr(false));
            i.fields
                .named
                .iter_mut()
                .for_each(|f| f.attrs.push(attr(true)));
        }
        Item::Trait(i) => {
            i.attrs.insert(0, attr(false));
            for member in &mut i.items {
                match member {
                    TraitItem::Fn(m) => m.attrs.push(attr(true)),
                    TraitItem::Type(m) => m.attrs.push(attr(true)),
                    TraitItem::Const(m) => m.attrs.push(attr(true)),
                    TraitItem::Macro(m) => m.attrs.push(attr(true)),
                    _ => (),
                }
            }
        }
        Item::Impl(i) => {
            i.attrs.insert(0, attr(false));
            for member in &mut i.items {
                match member {
                    ImplItem::Fn(m) => m.attrs.push(attr(true)),
                    ImplItem::Type(m) => m.attrs.push(attr(true)),
                    ImplItem::Const(m) => m.attrs.push(attr(true)),
                    ImplItem::Macro(m) => m.attrs.push(attr(true)),
                    _ => (),
                }
            }
        }
        _ => (),
    }
    (item, n + 1)
}

/// The rule `inner`, which notes the questions about the probes and the tags, and allows the tags.
struct Watched<R> {
    inner: R,
    asked: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
}

impl<R: Allow> Allow for Watched<R> {
    fn allow(&self, assumption: &Assumption) -> bool {
        // Only the paths of attributes have these names.
        if let Assumption::Resolves(path) = assumption {
            if let Some(ident) = path.get_ident() {
                let name = ident.to_string();
                if name.starts_with(PROBE) || name.starts_with(TAG) {
                    self.asked.borrow_mut().push(name.clone());
                }
                if name.starts_with(TAG) {
                    return true;
                }
            }
        }
        self.inner.allow(assumption)
    }
}

/// The rule of the Leaker for `args`, watched, and what it was asked.
fn watched(args: &Args) -> (impl Allow, std::rc::Rc<std::cell::RefCell<Vec<String>>>) {
    let asked = std::rc::Rc::default();
    let rule = Watched {
        inner: config_of(args, None),
        asked: std::rc::Rc::clone(&asked),
    };
    (rule, asked)
}

/// The text of a value that a failure shows: not more than `limit` characters.
fn clipped(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        text.to_string()
    } else {
        format!("{} ..", text.chars().take(limit).collect::<String>())
    }
}

/// Analyzes `item` with probes (`#[tl_probe]` on it, `#[tl_probe_0]`.. on its members) and its
/// tagged twin (`#[r#tl_analyzed]`, `#[r#tl_analyzed_0]`..), each on a fresh Leaker whose rule
/// allows the tags, and panics with `FAST PATH DIFFERS` (the item and both outputs) if the analysis
/// did not read every part of the twin, or if anything that a caller can see differs between them
/// or from `slow`, the macro's analysis of the item as written: [`Seen`], and what a second call on
/// the same Leaker gives ([`later_call()`]). A panic of either is a difference too. It counts the
/// item (`TLCOUNT fast_compared`) and whether the scan took it whole, without the analysis (`TLCOUNT
/// fast_accepted`, no probe asked).
fn fast_check(item: &Item, args: &Args, slow: (&Referrer, ContextId, &TokenStream)) {
    let (probed, _) = marked(item, PROBE);
    let (twin, tags) = marked(&probed, TAG);
    let run = |item: &Item| {
        let (rule, asked) = watched(args);
        let seen = guarded(|| analyze_config(item, args, rule));
        let asked = asked.take();
        (seen, asked)
    };
    let (scanned, read) = run(&probed);
    let (scanned, context, assertions) = match scanned {
        Ok(scanned) => scanned,
        Err(panic) => fast_differs(item, args, "the analysis (it panicked)", "no panic", &panic),
    };
    let (analyzed, asked) = run(&twin);
    let (analyzed, twin_context, twin_assertions) = match analyzed {
        Ok(analyzed) => analyzed,
        Err(panic) => fast_differs(
            item,
            args,
            "the analysis of the twin (it panicked)",
            "no panic",
            &panic,
        ),
    };
    let tags_asked = asked.iter().filter(|name| name.starts_with(TAG)).count();
    if tags_asked != tags {
        let read = format!("{} of {} parts read: {:?}", tags_asked, tags, asked);
        fast_differs(
            item,
            args,
            "the parts that the analysis read",
            "every part",
            &read,
        );
    }
    let seen = [
        Seen::of(args, slow.0, slow.1, slow.2),
        Seen::of(args, &scanned, context, &assertions),
        Seen::of(args, &analyzed, twin_context, &twin_assertions),
    ];
    for other in &seen[1..] {
        if let Some(name) = seen[0].differs(other) {
            let text = |seen: &Seen| {
                seen.parts
                    .iter()
                    .find(|(part, _)| *part == name)
                    .map_or_else(
                        || format!("{} errors", seen.errors.len()),
                        |(_, text)| text.clone(),
                    )
            };
            fast_differs(item, args, name, &text(&seen[0]), &text(other));
        }
    }
    let (before, after) = (
        guarded(|| later_call(&probed, args, watched(args).0)),
        guarded(|| later_call(&twin, args, watched(args).0)),
    );
    match (before, after) {
        (Ok(before), Ok(after)) => {
            for ((name, a), (_, b)) in before.iter().zip(&after) {
                if a != b {
                    fast_differs(item, args, name, a, b);
                }
            }
        }
        (Ok(_), Err(panic)) => fast_differs(
            item,
            args,
            "a second call of the twin (it panicked)",
            "no panic",
            &panic,
        ),
        // A second call that panics as written says nothing about the scan.
        (Err(_), _) => (),
    }
    counted("fast_compared", args.id, 1);
    let taken = !read.iter().any(|name| name.starts_with(PROBE));
    counted("fast_accepted", args.id, usize::from(taken));
}

/// The panic of [`fast_check()`]: the item and both outputs of the part `what` that differs (the
/// item as written, scanned, then its twin, analyzed). The harness reads the tag (`FAST PATH
/// DIFFERS`).
fn fast_differs(item: &Item, args: &Args, what: &str, scanned: &str, analyzed: &str) -> ! {
    panic!(
        "FAST PATH DIFFERS: item {} ({}), {} differs\n  item: {}\n  scanned: {}\n  analyzed: {}",
        args.id,
        kind_name(item),
        what,
        quote!(#item),
        clipped(scanned, 6000),
        clipped(analyzed, 6000)
    )
}

/// The type with each path through the Repeater (`<HOST as Repeater::Repeater{N}<(ARGS),
/// KEY>>::Type`) replaced by the entry that its `KEY` names (the index is in the low half).
fn unreplaced(referrer: &Referrer, ty: &Type) -> Type {
    struct Back<'a>(&'a Referrer);
    impl VisitMut for Back<'_> {
        fn visit_type_mut(&mut self, ty: &mut Type) {
            if let Some(written) = crate::written_path(ty) {
                if let Some((_, entry, _)) = self.0.iter().find(|(id, _, _)| *id == written.entry) {
                    *ty = entry.clone();
                    return;
                }
            }
            syn::visit_mut::visit_type_mut(self, ty);
        }
    }
    let mut back = ty.clone();
    Back(referrer).visit_type_mut(&mut back);
    back
}

/// What `View::check()` said of the positions it checked agrees with the copy of the item: a type
/// with no cause is as written in the copy, but for the entries in it (a type of another crate)
/// that the copy replaces; a type leaked whole is a projection; one with causes in its parts is
/// another type. A type with a cause that cannot be leaked, an elided lifetime and `Self` (the
/// copy replaces it) are not compared.
fn check_against_copy(
    referrer: &Referrer,
    checked: &[Checked],
    original: &Item,
    copy: &Item,
    args: &Args,
    host: Option<&Host>,
) -> Result<()> {
    if checked.is_empty() {
        return Ok(());
    }
    let orig = collect_positions(original, None, args);
    let copied = collect_positions(copy, host, args);
    let text = |ty: &Type| quote!(#ty).to_string();
    for c in checked {
        let (o, k) = (&orig[c.j], &copied[c.j]);
        let oty = &o.ty;
        if c.impossible > 0 || has_elided(&o.ty) || tokens_name_self(quote!(#oty)) {
            continue;
        }
        let same = text(&o.ty) == text(&k.ty);
        let whole = is_entry(&k.ty);
        let says = if c.must == 0 {
            (text(&o.ty) != text(&unreplaced(referrer, &k.ty)))
                .then_some("no cause, and the copy changed it")
        } else if c.is_own {
            (!whole).then_some("a type leaked whole, and the copy is no projection")
        } else {
            same.then_some("causes in its parts, and the copy is as written")
        };
        if let Some(says) = says {
            return Err(Error::new(
                Span::call_site(),
                format!(
                    "CHECK DISAGREES: `View::check()` of `{}` found {}: {}; the copy has `{}` ({})",
                    text(&o.ty),
                    c.must,
                    says,
                    text(&k.ty),
                    c.said
                ),
            ));
        }
    }
    Ok(())
}

/// The witnesses of the type positions of `original` and of the header of an impl, and the reverse
/// trait (`reverse_trait()`).
fn witnesses_of(original: &Item, args: &Args) -> Vec<TokenStream> {
    let mut positions = collect_positions(original, None, args);
    let header = header_position(original, args).filter(|pos| !has_no_witness(pos));
    let n = positions.len();
    positions.extend(header.clone());
    let witnessed: Vec<(usize, &Position)> = positions
        .iter()
        .enumerate()
        .filter(|(j, pos)| *j >= n || !has_no_witness(pos))
        .collect();
    let mut out: Vec<TokenStream> = witnessed
        .iter()
        .map(|(j, pos)| witness_fn(args.id, *j, pos))
        .collect();
    if let Item::Impl(i) = original {
        out.push(self_alias(args.id, i));
    }
    if !witnessed.is_empty() {
        let name = reverse_trait(args.id);
        let implementor = matches!(original, Item::Trait(_)).then(|| quote!(<__Self: ?Sized>));
        let methods = witnessed
            .iter()
            .map(|(j, pos)| method(args.id, *j, pos, Implementor::Where, TokenStream::new()));
        out.push(quote!(pub trait #name #implementor { #(#methods)* }));
    }
    out
}

/// The item and what is written next to it, as the tokens before the item and the tokens after it:
/// the Repeater's impls, the assertions and the witnesses.
fn place(
    original: &Item,
    impls: Impls,
    assertions: &TokenStream,
    witnesses: Vec<TokenStream>,
) -> Result<(TokenStream, TokenStream)> {
    Ok((
        quote!(#original),
        quote!(#assertions #(#impls)* #(#witnesses)*),
    ))
}

/// What the macro writes for the copy that a Referrer makes of `original` with `result`: the
/// Repeater's impls of its entries, and the report of what the macro counted.
struct Counted {
    impls: Impls,
    report: String,
}

/// Counts what the Referrer will check of the copy of `original` by rewriting a copy here too: the
/// entries, the type positions, those that a witness compares (`status` is `ok`, `acc` for an
/// item accepted by `allow()`, or `cut` for an item whose errors the cut took out). Fails if the
/// item has a shape that the macro cannot write. With `TYPE_LEAK_PROP_CUT`, `original` is the cut
/// item.
fn count_copy(
    result: &Referrer,
    context: ContextId,
    original: &Item,
    args: &Args,
    status: &str,
    twin: bool,
    checked: &[Checked],
) -> Result<Counted> {
    let referrer = &crate::recovered(result.clone());
    let (id, kind) = (args.id, kind_name(original));
    let impls = repeater_impls(result, args.repeater_id())?;
    let positions = collect_positions(original, None, args);
    let dummy: Path = parse_quote!(::__dummy);
    // The result is read back from its tokens, as the Referrer's macro gets it, with its errors:
    // the whole copy reports each ([`finished_copy()`]).
    let plain: Referrer = parse2(result.to_token_stream())?;
    let copy = rewrite(&plain, context, original, args, &dummy, false);
    if args.cut {
        // [`cut_written()`] made this copy, checked it and compared it with the whole copy.
        let _ = plain.finish();
    } else {
        finished_copy(plain, copy.as_ref().ok().map(|r| &r.item), None)?;
    }
    let report = match copy {
        Ok(rewritten) => {
            count_unlisted(
                if args.cut { "f125_cut" } else { "f125" },
                args,
                result.errors(),
                &rewritten.item,
            );
            let host = host_arg(&rewritten, args, &dummy);
            // The copy of an item accepted by `allow()` keeps the part that conflicts as written, and
            // so a primitive in it that the Leaker does not allow.
            if !args.accepted {
                check_primitives_replaced(&rewritten.item, original, args, host.as_ref())?;
                // The positions that `View::check()` numbered are those of the whole item.
                if !args.cut {
                    check_against_copy(
                        referrer,
                        checked,
                        original,
                        &rewritten.item,
                        args,
                        host.as_ref(),
                    )?;
                }
            }
            let checks = comparable(&rewritten.item, original, args, host.as_ref());
            let headers = checks.iter().filter(|c| c.header).count();
            let left_out = usize::from(
                header_of_copy(&rewritten.item, original, args).is_some_and(|(_, cycles)| cycles),
            );
            format!(
                "{}|{}|{}|entries={} positions={} checked={} twin={} headers={} header_cycles={}",
                id,
                kind,
                status,
                referrer.iter().count(),
                positions.len(),
                checks.len() - headers,
                u8::from(twin),
                headers,
                left_out
            )
        }
        Err(e) => format!(
            "{}|{}|{}|entries={} positions={} rewrite-error={}",
            id,
            kind,
            status,
            referrer.iter().count(),
            positions.len(),
            e.to_string().replace(['\n', '|'], " ")
        ),
    };
    Ok(Counted { impls, report })
}

/// What `TYPE_LEAK_PROP_FEATURES=allow_stages` adds to the output of an item for each [`Rule`] and
/// [`Side`]: the copy that a macro makes
///
/// - `Side::Result`: when it analyzes the item without the rule (the primitive types allowed, and the
///   names of the prelude too but for `Rule::Prelude`), gives the rule to the result, and allows the
///   cause of every error that remains, as `prop_leak_accept` does;
/// - `Side::Config`: when it analyzes the item with a config that has the rule, and allows the cause
///   of every error that remains.
struct StageCopy {
    /// The Repeater's impls of its entries, with an `ID` of their own ([`Args::repeater_id()`]).
    impls: Impls,
    /// The assertions of its analysis.
    assertions: TokenStream,
    /// `__tl_st_<rule>_<side>_report_<id>!`, the report in the form of `__tl_report_<id>!` and the
    /// errors that were allowed after it, and `__tl_st_<rule>_<side>_<id>!`, the macro that the
    /// Referrer's crates of the stage copies invoke (`gen::Case::stages`): it expands to nothing in
    /// the other crates, as the macro of an item accepted by `allow()` does. The names are those of
    /// [`Rule::names()`]. A crate of no Leaker's name invokes it with `clean` first, and gets the
    /// copy if the rule left no error and nothing otherwise.
    macros: TokenStream,
}

/// What the copy of a Referrer needs of it: the entries with their contexts, and the parts that
/// are whole, have an anchor or a mark.
fn copy_needs(referrer: &Referrer) -> (Vec<String>, Vec<String>) {
    use proc_macro2::{Delimiter, TokenTree};
    let entries = referrer
        .iter()
        .map(|(ix, ty, context)| format!("{} {} {:?}", ix, quote!(#ty), context))
        .collect();
    // The parts are in the bracket group after the format tag, divided by commas.
    let mut tokens = referrer.to_token_stream().into_iter();
    tokens.next();
    let mut parts = Vec::new();
    if let Some(TokenTree::Group(group)) = tokens.next() {
        if group.delimiter() == Delimiter::Bracket {
            let mut part = Vec::new();
            let mut done = |part: &mut Vec<TokenTree>| {
                let needed = part.iter().any(|token| {
                    matches!(token, TokenTree::Ident(word)
                        if word == "whole" || word == "sig" || word == "in")
                });
                if needed {
                    let text: TokenStream = part.drain(..).collect();
                    parts.push(text.to_string());
                }
                part.clear();
            };
            for token in group.stream() {
                match &token {
                    TokenTree::Punct(punct) if punct.as_char() == ',' => done(&mut part),
                    _ => part.push(token),
                }
            }
            done(&mut part);
        }
    }
    (entries, parts)
}

/// What the macro of an item makes for the rule `rule` of `allow_stages`: the two copies, and
/// `__tl_stages_<rule>_<id>!`, which tells what the stages leave. The text of the latter is
///
/// ```text
/// MATTERS \u{1f} PLAIN \u{1f} BEFORE \u{1f} AFTER \u{1f} BEFORE_CAUSES \u{1f} AFTER_CAUSES \u{1f} SAME_ERRORS \u{1f} SAME_REFERRER
/// ```
///
/// the number of errors without the rule, with the rule given to the config (`BEFORE`) and to the
/// result (`AFTER`), their causes, and whether the config and the result give the same errors
/// (their text, spans left out) and an equal Referrer.
///
/// `MATTERS` is whether the rule changes the analysis, which is whether the copies are made (the rule
/// `Prelude` is made for every item): it drops or trims
/// an error that the analysis without it found, or the config with the rule finds other errors than
/// the analysis without it, or another Referrer than the result with the rule.
fn rule_stage(original: &Item, args: &Args, rule: Rule) -> (Vec<StageCopy>, TokenStream) {
    /// The text of an error as the serialization writes it, inside its braces.
    fn error_text(error: &ErrorItem) -> String {
        use proc_macro2::{Delimiter, TokenTree};
        match error.to_token_stream().into_iter().next() {
            Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => {
                group.stream().to_string()
            }
            _ => panic!("test macro: an error is written as one brace group"),
        }
    }

    let id = args.id;
    // The primitive types are allowed, so that the rule is the only path rule that differs: with
    // `u8` relative, `Into<u8>` is an error with a relative path that no rule leaves out. The names
    // of the prelude are allowed too, but for the rule that is about them.
    let mut plain_args = args.clone();
    plain_args.primitive = true;
    plain_args.prelude = rule != Rule::Prelude;
    // The relative `std`, `core` and `alloc` of the generated items are allowed in the attribute, so
    // that the other analyses accept them: here it is the rule.
    if rule == Rule::StdCrates {
        plain_args.allow.retain(|path| !is_std_crate(path));
    }
    let (plain, plain_context, plain_assertions) = analyze(original, &plain_args);
    let (before, before_context, before_assertions) =
        analyze_with(original, &plain_args, Some(rule));
    let plain_errors = plain.errors().to_vec();
    let after = rule.on_result(plain.clone());
    let text = |errors: &[ErrorItem]| -> Vec<String> { errors.iter().map(error_text).collect() };
    let causes = |result: &Referrer| -> String {
        let text = |error: &ErrorItem| error.syntax.to_string();
        let joined = result
            .errors()
            .iter()
            .map(text)
            .collect::<Vec<_>>()
            .join(" ; ");
        joined.replace(['\n', '|', '\u{1f}', '\u{1d}', '\u{1e}'], " ")
    };
    let same_errors = text(before.errors()) == text(after.errors());
    let same_referrer = copy_needs(&crate::recovered(before.clone()))
        == copy_needs(&crate::recovered(after.clone()));
    let matters = rule == Rule::Prelude
        || text(plain.errors()) != text(after.errors())
        || text(plain.errors()) != text(before.errors())
        || !same_referrer;
    let stages_text = format!(
        "{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}",
        u8::from(matters),
        plain.errors().len(),
        before.errors().len(),
        after.errors().len(),
        causes(&before),
        causes(&after),
        u8::from(same_errors),
        u8::from(same_referrer)
    );
    let name = rule.stages_name(id);
    let stages = quote! {
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #name { () => { #stages_text }; }
    };
    let copies = vec![
        stage_copy(
            original,
            args,
            rule,
            Side::Result,
            &plain_errors,
            matters.then_some((after, plain_context, plain_assertions)),
        ),
        stage_copy(
            original,
            args,
            rule,
            Side::Config,
            &plain_errors,
            matters.then_some((before, before_context, before_assertions)),
        ),
    ];
    (copies, stages)
}

/// The copy of `allow_stages` of `original` on a side after the rule, from the analysis made for the
/// side (none: the rule does not matter for the item, and no copy is made): see [`StageCopy`].
///
/// The copy is made in the crate of its own, where the names of the prelude mean the prelude: that is
/// what allowing them is a promise of, and the generated crates declare no name of the prelude
/// (`tests/prop_cross_crate` checks it). The copy keeps the parts that conflict as written, the ones
/// that the rule drops and those that the cause allowed, so the Referrer's crate must resolve them:
/// it is the crate of the items accepted by `allow()`, or the one that makes only the names that the
/// rule allows resolve (`clean`).
///
/// The status of its report is `ok` if the analysis leaves no error, `acc` if the assumptions of the
/// errors were allowed (and dropped them all: [`allow_all()`]) and `skip` if the rule does not
/// matter. A macro error of the copy is no error of the Leaker's crate: it is a `rewrite-error` of
/// the report.
fn stage_copy(
    original: &Item,
    args: &Args,
    rule: Rule,
    side: Side,
    plain: &[ErrorItem],
    analysis: Option<(Referrer, ContextId, TokenStream)>,
) -> StageCopy {
    let (id, kind) = (args.id, kind_name(original));
    let (mac_name, report_name) = rule.names(side, id);
    let dollar = dollar();
    let noop = quote! {
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #mac_name { (#dollar(#dollar t:tt)*) => {}; }
    };
    // After the errors of the report, the errors of the analysis without the rule, which tell what the
    // rule dropped (`\u{1b}`): a copy that does not compile is explained by them.
    let plain_text = rejection_text(plain);
    let report_macro = |report: String, errors: String| {
        let text = format!("{}\u{1e}{}\u{1b}{}", report, errors, plain_text);
        quote! {
            #[doc(hidden)]
            #[macro_export]
            macro_rules! #report_name { () => { #text }; }
        }
    };
    let nothing = |report: String, errors: String| StageCopy {
        impls: Vec::new(),
        assertions: TokenStream::new(),
        macros: {
            let report = report_macro(report, errors);
            quote!(#report #noop)
        },
    };
    let (result, context, assertions) = match analysis {
        Some(analysis) => analysis,
        None => return nothing(format!("{}|{}|skip|", id, kind), String::new()),
    };
    // The errors that the rule does not drop are allowed by their causes, and so are those that
    // come up from inside them.
    let errors: Vec<ErrorItem> = result.errors().to_vec();
    let result = allow_all(
        result,
        &format!("item {}, the copy after the rule `{}`", id, rule.name()),
    );
    let status = if errors.is_empty() { "ok" } else { "acc" };
    // No rule drops F128's error: where the whole copy writes it, there is no stage copy.
    if result.errors().iter().any(crate::written_by_host) {
        let dummy: Path = parse_quote!(::__dummy);
        let written = whole_reported(&result, context, original, args, &dummy, false)
            .map_or_else(|_| Vec::new(), |(written, _)| written);
        if written.iter().any(crate::written_by_host) {
            return nothing(format!("{}|{}|skip|", id, kind), String::new());
        }
    }
    // The Referrer's crate of the stage copies: the arguments of the macro say so.
    let mut copy_args = args.clone();
    copy_args.primitive = true;
    copy_args.prelude = true;
    copy_args.stages = false;
    copy_args.stage = rule.number(side);
    copy_args.accepted = true;
    let referrer = result.clone();
    let text = rejection_text(&errors);
    let counted = match count_copy(&result, context, original, &copy_args, status, false, &[]) {
        Ok(counted) => counted,
        Err(e) => {
            let report = format!(
                "{}|{}|{}|entries={} positions=0 rewrite-error={}",
                id,
                kind,
                status,
                referrer.iter().count(),
                e.to_string().replace(['\n', '|'], " ")
            );
            return nothing(report, text);
        }
    };
    let (carried, args_tokens) = (referrer.to_token_stream(), copy_args.tokens());
    let report = report_macro(counted.report, text);
    let expansion = |more: TokenStream| {
        quote! {
            #dollar crate::__macro::__prop_apply! {
                { #carried , #context }
                { #args_tokens }
                { #original }
                #dollar(#dollar t)* #more
            }
        }
    };
    // `clean` first in the invocation: the copy is made only if no error remains after the rule.
    let clean = if status == "ok" {
        expansion(TokenStream::new())
    } else {
        TokenStream::new()
    };
    let ordinary = expansion(TokenStream::new());
    StageCopy {
        impls: counted.impls,
        assertions,
        macros: quote! {
            #report
            #[doc(hidden)]
            #[macro_export]
            macro_rules! #mac_name {
                (clean #dollar(#dollar t:tt)*) => { #clean };
                (#dollar(#dollar t:tt)*) => { #ordinary };
            }
        },
    }
}

/// What the Referrer's invocation allows of the errors it got (`allow(std_crates, trait Path, type
/// Ty)`).
enum AllowArg {
    /// `Rules::std_crates()`
    StdCrates,
    /// `Referrer::assume()` of `Assumption::Resolves` of the path: `trait Path` or `type Path`
    /// (the kind is no part of it).
    Resolves(Path),
    /// `all`: every error, by its assumptions ([`crate::allow_every_cause()`]), as `prop_leak_accept`
    /// does.
    Every,
}

impl Parse for AllowArg {
    fn parse(input: ParseStream) -> Result<Self> {
        if input.parse::<Option<Token![trait]>>()?.is_some() {
            return Ok(AllowArg::Resolves(input.parse()?));
        }
        if input.parse::<Option<Token![type]>>()?.is_some() {
            return Ok(AllowArg::Resolves(input.parse()?));
        }
        let word: Ident = input.parse()?;
        match word.to_string().as_str() {
            "std_crates" => Ok(AllowArg::StdCrates),
            "all" => Ok(AllowArg::Every),
            _ => Err(Error::new(
                word.span(),
                "expected `std_crates`, `trait <path>` or `type <type>`",
            )),
        }
    }
}

/// Input of `__prop_apply!`.
struct ApplyInput {
    /// A Referrer without errors reads as a result too.
    result: Referrer,
    context: ContextId,
    args: Args,
    item: Item,
    /// The module that contains the item, in the Leaker's crate.
    path: Path,
    /// The host of a trait is `dyn Host`.
    dyn_host: bool,
    /// The invocation is in the Referrer's crate of the items accepted by `allow()` (`accept`),
    /// where the names that such an item copies as written resolve as in the Leaker's crate: the
    /// copy is made there and not in the other crate, see [`apply()`].
    accept: bool,
    /// What the invocation allows of the errors of the result.
    allow: Vec<AllowArg>,
    /// `inst(N)`: the copy is also used at an instantiation of the generics of the item, which `N`
    /// seeds ([`Instance`]). The ordinary Referrer's crate only.
    inst: Option<u64>,
    /// `shadow(N)`: the copy is made again in a module and in a block that declare names the item
    /// leaks ([`shadow_check()`]). The ordinary Referrer's crate only.
    shadow: Option<u64>,
    /// `lifetime_args` (with `inst(N)`): every type parameter that [`friendly_type()`] allows is
    /// given a type that holds a lifetime ([`lifetime_type()`]), so the copy writes it into
    /// whatever signature of the item names the parameter, which a fixture asks for.
    lifetime_args: bool,
}

/// `(N)`: the number a flag of the invocation carries.
fn seed_arg(input: ParseStream) -> Result<u64> {
    let content;
    parenthesized!(content in input);
    content.parse::<LitInt>()?.base10_parse()
}

fn braced_parse<T: Parse>(input: ParseStream) -> Result<T> {
    let content;
    braced!(content in input);
    content.parse()
}

impl Parse for ApplyInput {
    fn parse(input: ParseStream) -> Result<Self> {
        let (result, context) = {
            let content;
            braced!(content in input);
            let result = content.parse()?;
            content.parse::<Token![,]>()?;
            (result, content.parse()?)
        };
        let args = braced_parse(input)?;
        let item = braced_parse(input)?;
        let key: Ident = input.parse()?;
        if key != "path" {
            return Err(Error::new(key.span(), "expected `path`"));
        }
        input.parse::<Token![=]>()?;
        let path = Path::parse_mod_style(input)?;
        // Flags after the path: `dyn_host` (the trait is implemented for `dyn Host`, an unsized
        // type, instead of a unit struct), `accept` and `allow(..)`.
        let (mut dyn_host, mut accept) = (false, false);
        let (mut inst, mut shadow) = (None, None);
        let mut lifetime_args = false;
        let mut allow = Vec::new();
        while input.parse::<Option<Token![,]>>()?.is_some() {
            let keyword: Ident = input.parse()?;
            match keyword.to_string().as_str() {
                "dyn_host" => dyn_host = true,
                "accept" => accept = true,
                "inst" => inst = Some(seed_arg(input)?),
                "shadow" => shadow = Some(seed_arg(input)?),
                "lifetime_args" => lifetime_args = true,
                "allow" => {
                    let content;
                    parenthesized!(content in input);
                    allow.extend(Punctuated::<AllowArg, Token![,]>::parse_terminated(&content)?);
                }
                _ => return Err(Error::new(
                    keyword.span(),
                    "expected `dyn_host`, `accept`, `inst(..)`, `lifetime_args`, `shadow(..)` or `allow(..)`",
                )),
            }
        }
        Ok(Self {
            result,
            context,
            args,
            item,
            path,
            dyn_host,
            accept,
            allow,
            inst,
            shadow,
            lifetime_args,
        })
    }
}

/// The errors that `finish()` reports for `referrer` after the copy of its item, which is the final
/// copy `copy` (`None`: the copy failed to be made, and the errors are those of the Referrer). It
/// takes the Referrer that visited the copy: a clone would not finish it.
///
/// - A whole copy (`whole` is `None`) reports each error, or `FINISH DIFFERS` (a hook of the visitor
///   missed an assumption that the copy writes).
/// - A cut copy (`TYPE_LEAK_PROP_CUT`; `whole` has the errors that `finish()` reported after the
///   whole copy of the same item, made on a Referrer of its own, [`whole_reported()`]) reports some
///   of them: `FINISH DIFFERS` if it reports one that the whole copy did not.
///
/// Then the oracle (`ORACLE DIFFERS`, [`crate::cut::oracle()`]): an error whose assumption a scan of
/// `copy` finds is among those that `finish()` reported. Returns the errors that `finish()`
/// reported.
fn finished_copy(
    referrer: Referrer,
    copy: Option<&Item>,
    whole: Option<&[ErrorItem]>,
) -> Result<Vec<ErrorItem>> {
    let errors = referrer.errors().to_vec();
    let written = match referrer.finish() {
        Ok(()) => Vec::new(),
        Err(errors) => errors.into_vec(),
    };
    let Some(copy) = copy else {
        return Ok(errors);
    };
    let differs = |what: String| Error::new(Span::call_site(), format!("FINISH DIFFERS: {}", what));
    // F128's errors are written only where the visitor could not name the lifetime: the build of the
    // copy tells.
    let expected: Vec<ErrorItem> = (errors.iter())
        .filter(|error| !crate::written_by_host(error) || written.contains(error))
        .cloned()
        .collect();
    match whole {
        None if written != expected => {
            let missed: Vec<String> = errors
                .iter()
                .filter(|error| !written.contains(error))
                .map(|error| error.syntax.to_string())
                .collect();
            return Err(differs(format!(
                "the whole copy reports {} of the {} errors; not: {}",
                written.len(),
                errors.len(),
                missed.join(" ; ")
            )));
        }
        Some(whole) => {
            let extra: Vec<String> = written
                .iter()
                .filter(|error| !whole.contains(error))
                .map(|error| error.syntax.to_string())
                .collect();
            if !extra.is_empty() {
                return Err(differs(format!(
                    "the cut copy reports {} of the {} errors, and {} that the whole copy does not report: {}",
                    written.len(),
                    errors.len(),
                    extra.len(),
                    extra.join(" ; ")
                )));
            }
        }
        None => (),
    }
    let found = crate::cut::oracle(&errors, &written, copy);
    if !found.misses.is_empty() {
        return Err(Error::new(
            Span::call_site(),
            format!(
                "ORACLE DIFFERS: the {} copy writes {} of its {} errors by a scan of its tokens, and finish() did not report {}: {}",
                if whole.is_some() { "cut" } else { "whole" },
                found.written,
                errors.len(),
                found.misses.len(),
                found.misses.join(" ; ")
            ),
        ));
    }
    Ok(written)
}

/// The errors that `finish()` reports after the whole copy of `whole` (`TYPE_LEAK_PROP_CUT`), made
/// on a Referrer read back from the tokens of `result`.
fn whole_reported(
    result: &Referrer,
    context: ContextId,
    whole: &Item,
    args: &Args,
    path: &Path,
    dyn_host: bool,
) -> Result<(Vec<ErrorItem>, Option<Item>)> {
    let fresh: Referrer = parse2(result.to_token_stream())?;
    let copy = rewrite(&fresh, context, whole, args, path, dyn_host).ok();
    let reported = finished_copy(fresh, copy.as_ref().map(|r| &r.item), None)?;
    Ok((reported, copy.map(|r| r.item)))
}

/// `TYPE_LEAK_PROP_CUT`: the errors that `finish()` reports after the copy of the cut `whole` item,
/// checked against the whole copy and the oracle ([`finished_copy()`]). The item is routed by it:
/// if none is reported, the copy writes nothing that no rule vouched for and must compile in the
/// Referrer's crate that has none of the Leaker's names; if some are, it goes where they resolve
/// and the macro assumes them. Counts the errors before the cut, those reported after it, and by
/// reason those the cut dropped (`TLCOUNT cut_*`, read by `tests/prop_cross_crate`).
fn cut_written(
    result: &Referrer,
    context: ContextId,
    whole: &Item,
    args: &Args,
) -> Result<Vec<ErrorItem>> {
    let dummy: Path = parse_quote!(::__dummy);
    let (whole_errors, whole_copy) = whole_reported(result, context, whole, args, &dummy, false)?;
    if let Some(copy) = &whole_copy {
        count_unlisted("f125", args, result.errors(), copy);
    }
    let subject = crate::cut::cut_item(whole);
    let fresh: Referrer = parse2(result.to_token_stream())?;
    let copy = rewrite(&fresh, context, &subject, args, &dummy, false);
    let made = copy.as_ref().ok().map(|rewritten| &rewritten.item);
    let reported = finished_copy(fresh, made, Some(&whole_errors))?;
    let (id, errors) = (args.id, result.errors());
    counted("cut_items", id, 1);
    counted("cut_errors", id, errors.len());
    counted("cut_reported", id, reported.len());
    for error in errors.iter().filter(|error| !reported.contains(error)) {
        counted(&format!("cut_dropped_{:?}", error.reason), id, 1);
    }
    if let Some(copy) = made {
        let found = crate::cut::oracle(errors, &reported, copy);
        counted("oracle_written", id, found.written);
    }
    Ok(reported)
}

/// `TYPE_LEAK_PROP_CUT`: `Referrer::assume()` of exactly what `finish()` reported
/// ([`crate::vouching()`]) drops each of the `written` errors, and removes only entries whose paths
/// it vouches for: what the copy writes is what is assumed, as in the accept mode.
fn assume_written(referrer: &Referrer, written: &[ErrorItem]) -> Result<()> {
    let rule = crate::vouching(written);
    let assumed = referrer.clone().assume(rule.clone());
    let left: Vec<String> = (assumed.errors().iter())
        .filter(|error| written.contains(error))
        .map(|error| error.syntax.to_string())
        .collect();
    let removed = crate::removed_unvouched(referrer, &assumed, &rule);
    if !left.is_empty() || removed.is_some() {
        return Err(Error::new(
            Span::call_site(),
            format!(
                "CUT ASSUME: assume() of the assumptions of the {} errors that finish() reported leaves {} of them ({}) and removes {}",
                written.len(),
                left.len(),
                left.join(" ; "),
                removed.as_deref().unwrap_or("no entry it should not")
            ),
        ));
    }
    Ok(())
}

/// `__prop_apply!`: the Referrer's side.
///
/// An item that the Leaker accepted only by `allow()` of the assumptions of its errors
/// (`Args::accepted`, `TYPE_LEAK_PROP_ACCEPT`) is copied in the crate that `tests/prop_cross_crate`
/// makes for those (the invocation says `accept`), and expands to nothing in the other one; every
/// other item is copied in the other one and expands to nothing in that one. The parts of an
/// accepted item that the copy keeps as written name the Leaker's items by the paths it has in the
/// Leaker's crate (`R0`, `self::R1`, `super::base::B1`, `crate::base::B1`, an import `I1`), which
/// the crate of those items has the modules for (`gen::Case::accept_referrer`). The other crate
/// has none of them: the copy of an ordinary item that kept such a path would not compile there.
///
/// The errors of the result (`#[prop_leak_result]`) that `allow(..)` of the invocation does not drop
/// are reported here, in the Referrer's crate, as `finish()` reports them after the copy, which is
/// that of the recovered Referrer either way.
pub(crate) fn apply(input: TokenStream) -> Result<TokenStream> {
    let ApplyInput {
        mut result,
        context,
        args,
        item,
        path,
        dyn_host,
        accept,
        allow,
        inst,
        shadow,
        lifetime_args,
    } = parse2(input)?;
    if args.accepted != accept {
        return Ok(TokenStream::new());
    }
    // `TYPE_LEAK_PROP_CUT`: the copy is that of the cut item; the errors are not assumed here, the
    // copy decides which it writes ([`cut_written()`]).
    let whole_item = item.clone();
    let item = if args.cut {
        crate::cut::cut_item(&item)
    } else {
        item
    };
    for allowed in if args.cut { Vec::new() } else { allow } {
        result = match allowed {
            AllowArg::StdCrates => result.assume(Rules::new().std_crates()),
            AllowArg::Resolves(path) => {
                let resolves = Assumption::Resolves(path);
                result.assume(move |a: &Assumption| *a == resolves)
            }
            AllowArg::Every => crate::allow_every_cause(result),
        };
    }
    // The copy is made with the Referrer that keeps its errors (its copy is that of the recovered
    // one): it is a whole copy, so `finish()` reports each error ([`finished_copy()`]). A clone
    // visits it, which `finished_copy()` finishes: `result` stays unvisited.
    let _ = crate::recovered(result.clone());
    let whole = if args.cut {
        Some(whole_reported(&result, context, &whole_item, &args, &path, dyn_host)?.0)
    } else {
        None
    };
    let visited = result.clone();
    let rewritten = rewrite(&visited, context, &item, &args, &path, dyn_host);
    let made = rewritten.as_ref().ok().map(|r| &r.item);
    let written = finished_copy(visited, made, whole.as_deref())?;
    let errors = if args.cut {
        // The Leaker's macro routed the item by the same copy: the crate where the Leaker's names
        // resolve takes it if the cut copy writes an error, and the macro assumes what it writes.
        if made.is_some() && written.is_empty() == args.accepted {
            return Err(Error::new(
                Span::call_site(),
                format!(
                    "CUT ROUTING: the cut copy of item {} reports {} errors here, but the Leaker's macro routed the item {} the crate of the accepted items",
                    args.id,
                    written.len(),
                    if args.accepted { "to" } else { "away from" }
                ),
            ));
        }
        if made.is_some() {
            assume_written(&result, &written)?;
        }
        Vec::new()
    } else {
        written
    };
    let rewritten = rewritten?;
    let id = args.id;

    // The checks call the witnesses by the path of the module of the item, in the Leaker's crate,
    // and the reverse trait of the witnesses is implemented ([`reverse_impls()`]).
    let host = host_arg(&rewritten, &args, &path);
    let host_ty = host.as_ref().map(|(ty, _)| ty);
    let all = comparable(&rewritten.item, &item, &args, host.as_ref());
    let mut checks = TokenStream::new();
    for check in &all {
        checks.extend(check_fn(id, check.j, &check.pos, &path, host_ty));
    }
    // A trait is the one with a host, and its reverse trait is generic over the implementor.
    checks.extend(reverse_impls(
        id,
        &path,
        &all,
        rewritten.host.as_ref().and(host_ty),
    ));
    let mut copy = rewritten.item.clone();
    let body = match &mut copy {
        Item::Trait(t) => {
            let host = rewritten.host.as_ref().unwrap();
            // The copy of a scope `nested` writes its own name as written in its signatures
            // (`<Self as Tr<N>>::A`).
            let name = &t.ident;
            let import = args.nested().then(|| quote!(use #path::#name;));
            match &item {
                Item::Trait(original) => {
                    let host = (host, dyn_host, rewritten.host_lifetime);
                    let host_impl = host_impl(t, original, host, &path, args.bodies, None);
                    // The Referrer's crate declares the copy, which has the defaults of the
                    // parameters rewritten (`rewrite_defaults()`).
                    let declared = args.redeclare.then(|| {
                        let mut declared = t.clone();
                        declared.ident = ident(&format!("{}Copy", t.ident));
                        quote!(#[allow(dead_code)] #declared)
                    });
                    quote!(#import #host_impl #declared)
                }
                _ => unreachable!(),
            }
        }
        Item::Impl(_) => TokenStream::new(),
        other => quote!(#other),
    };
    // Reported last: nothing is emitted (nightly) if the macro fails above.
    let errors = crate::report(&errors);
    // The copy at an instantiation of its generics, and inside a module and a block that declare the
    // names it leaks: the ordinary Referrer's crate only (the others do not ask for it).
    let mut more = TokenStream::new();
    if inst.is_some() || shadow.is_some() {
        // A cut copy here writes none of the errors, which assuming them would remove the entries
        // of (`Referrer::assume()`): its Referrer is as the copy's.
        let referrer = match args.cut {
            true => result.clone(),
            false => crate::recovered(result.clone()),
        };
        let made = (|| -> Result<()> {
            if let Some(seed) = inst {
                let ask = InstAsk {
                    seed,
                    lifetime_args,
                };
                let (tokens, n, [elided, entry, elided_pairs, entry_pairs]) = instance_part(
                    &referrer,
                    context,
                    &item,
                    &whole_item,
                    &args,
                    &path,
                    dyn_host,
                    ask,
                )?;
                more.extend(tokens);
                counted("inst", id, n);
                counted("inst_elided", id, elided);
                counted("inst_elided_entry", id, entry);
                counted("inst_elided_candidates", id, elided_pairs);
                counted("inst_elided_entry_candidates", id, entry_pairs);
            }
            if let Some(seed) = shadow {
                let hidden = shadow_check(&referrer, context, &item, &args, &path, dyn_host, seed)?;
                counted("shadow", id, hidden);
            }
            Ok(())
        })();
        // What `complete_args()` writes of the whole item's defaults, the cut copy does not: its
        // errors are not this copy's to report.
        if args.cut {
            let _ = referrer.finish();
        }
        made?;
    }
    // `TYPE_LEAK_PROP_DUMP=<id>` prints what the copy at an instantiation adds, to debug it.
    if std::env::var("TYPE_LEAK_PROP_DUMP").is_ok_and(|dump| dump == id.to_string()) {
        eprintln!("TYPE_LEAK_PROP_DUMP {}: {}", id, more);
    }
    Ok(quote! {
        #errors
        #body
        #checks
        #more
    })
}

/// `__prop_carry!`: the Referrer's side of the errors that the Leaker carries (`__tl_carry_<id>!`),
/// in a crate of their own (`tlp_e_NNN`, `gen::Case::errors_referrer`), where the errors that remain
/// are reported and the crate does not compile.
///
/// The result is read from its tokens (`Referrer`, the entries and the `@ [ {error} .. ]` list),
/// and its errors must be those that the Leaker had, tokens for tokens (spans aside: they are
/// compared as text). Then, by the number of the invocation (`carry(N)`), the errors are
///
/// - kept: all remain;
/// - allowed one: `Referrer::assume()` of the assumptions of the first error drops that error,
///   and no other that has an assumption of its own (an error without assumptions is a panic,
///   `ERROR WITHOUT ASSUMPTIONS`);
/// - allowed all: `allow()` of the assumptions of every error drops every one.
///
/// Each error that remains is reported with `ErrorItem::emit()`, whose tokens must be those of
/// the pure `ErrorItem::to_compile_error()` (a `compile_error!`, on the stable compiler). The
/// numbers go to the harness (`TLCOUNT carry_errors <n>` `TLCOUNT carry_reported <n>`), which counts
/// the diagnostics of the crate.
pub(crate) fn carry(input: TokenStream) -> Result<TokenStream> {
    struct CarryInput {
        result: Referrer,
        expected: String,
        seed: u64,
    }
    impl Parse for CarryInput {
        fn parse(input: ParseStream) -> Result<Self> {
            let result = braced_parse(input)?;
            let expected = braced_parse::<LitStr>(input)?.value();
            let mut seed = 0;
            if input.parse::<Option<Ident>>()?.is_some() {
                seed = seed_arg(input)?;
            }
            Ok(CarryInput {
                result,
                expected,
                seed,
            })
        }
    }
    let CarryInput {
        mut result,
        expected,
        seed,
    } = parse2(input)?;
    let fail = |what: String| Error::new(Span::call_site(), format!("CARRY: {}", what));
    let want: Vec<String> = expected
        .split('\u{1d}')
        .filter(|text| !text.is_empty())
        .map(String::from)
        .collect();
    // The spacing of the tokens depends on where they come from (`-32768` read back is `- 32768`),
    // so the texts are compared without whitespace.
    let bare = |text: &String| text.split_whitespace().collect::<String>();
    // F128's errors that the copy does not write are not in the report: they are left out here.
    let wanted: Vec<String> = want.iter().map(bare).collect();
    let listed = |e: &ErrorItem| {
        !crate::written_by_host(e) || wanted.contains(&bare(&e.to_token_stream().to_string()))
    };
    let texts = |result: &Referrer| -> Vec<String> {
        (result.errors().iter())
            .filter(|e| listed(e))
            .map(|e| e.to_token_stream().to_string())
            .collect()
    };
    let got = texts(&result);
    if got.len() != want.len() || got.iter().zip(&want).any(|(g, w)| bare(g) != bare(w)) {
        let first = got
            .iter()
            .zip(&want)
            .find(|(g, w)| bare(g) != bare(w))
            .map_or(String::new(), |(g, w)| {
                format!(":\n  read back: {}\n  Leaker's:  {}", g, w)
            });
        return Err(fail(format!(
            "the errors after the round trip differ from the Leaker's: {} against {}{}",
            got.len(),
            want.len(),
            first
        )));
    }
    let total = got.len();
    let mode = seed % 3;
    match mode {
        1 => {
            // No rule drops F128's error: it stays.
            let first = result.errors().first().cloned();
            if let Some(first) = first.filter(|first| !crate::written_by_host(first)) {
                let assumptions = first.assumptions.clone();
                let text = got[0].clone();
                if assumptions.is_empty() {
                    // No rule drops it: no error of an item has none (F127).
                    panic!(
                        "ERROR WITHOUT ASSUMPTIONS: no rule drops `{}`: {}",
                        first.syntax, first.message
                    );
                }
                result = result.assume(move |a: &Assumption| assumptions.contains(a));
                if texts(&result).contains(&text) {
                    return Err(fail(format!(
                        "`allow()` of the assumptions of the first error did not drop it: {}",
                        text
                    )));
                }
            }
        }
        2 => {
            result = crate::allow_every_cause(result);
            if !result.errors().iter().all(crate::written_by_host) {
                return Err(fail(
                    "`allow()` of the assumptions of every error left some".to_string(),
                ));
            }
        }
        _ => (),
    }
    let mut out = TokenStream::new();
    for error in result.errors().iter().filter(|e| listed(e)) {
        let pure = error.to_compile_error();
        if pure.to_string() != error.to_compile_error().to_string()
            || !pure.to_string().contains("compile_error")
        {
            return Err(fail(
                "`ErrorItem::to_compile_error()` is not pure, or no `compile_error!`".to_string(),
            ));
        }
        let emitted = error.emit();
        // The stable compiler gets the same tokens (the nightly one has emitted a diagnostic).
        if !emitted.is_empty() && emitted.to_string() != pure.to_string() {
            return Err(fail(
                "`ErrorItem::emit()` gives other tokens than `to_compile_error()`".to_string(),
            ));
        }
        out.extend(emitted);
    }
    // A Referrer with no error carries no `@ [ .. ]`.
    let reported = result.errors().iter().filter(|e| listed(e)).count();
    if total == 0 && reported != 0 {
        return Err(fail("errors out of none".to_string()));
    }
    eprintln!("TLCOUNT carry_errors 0 {}", total);
    eprintln!("TLCOUNT carry_reported 0 {}", reported);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A parameter that has marker bounds only, and is named by no other bound, can be given a type.
    #[test]
    fn friendly_parameters_are_those_no_other_bound_names() {
        let item: Item = parse_quote! {
            struct S<T: Clone + 'static, U: Into<T>, const N: usize, const M: usize, V>(T, U, V) where
                [u8; M]: Default;
        };
        let generics = match &item {
            Item::Struct(i) => &i.generics,
            _ => unreachable!(),
        };
        let types: Vec<&TypeParam> = generics
            .params
            .iter()
            .filter_map(|p| match p {
                GenericParam::Type(t) => Some(t),
                _ => None,
            })
            .collect();
        // `T` is named by the bound of `U`; `U` has a bound that is no marker; `V` has none.
        assert!(friendly_type(&item, types[0]).is_none());
        assert!(friendly_type(&item, types[1]).is_none());
        assert!(friendly_type(&item, types[2]).is_some());
        let consts: Vec<&ConstParam> = generics
            .params
            .iter()
            .filter_map(|p| match p {
                GenericParam::Const(c) => Some(c),
                _ => None,
            })
            .collect();
        assert!(friendly_const(&item, consts[0]));
        assert!(!friendly_const(&item, consts[1]));
        // A method that bounds a parameter by a trait that no type has makes it unfit.
        let item: Item = parse_quote! {
            trait Tr<T> { fn f<X>(&self) where T: Fn(X); }
        };
        let t = match &item {
            Item::Trait(i) => match i.generics.params.first() {
                Some(GenericParam::Type(t)) => t.clone(),
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        assert!(friendly_type(&item, &t).is_none());
    }

    /// The parameters that no type with a lifetime can be given to: those a signature names whose
    /// lifetime a path hides, and all of them if it names `Self` (or `Self::A`), which holds them.
    #[test]
    fn a_signature_that_names_self_hides_every_parameter() {
        let hidden = |src: &str| {
            let item: Item = parse_str(src).unwrap();
            let generics = match &item {
                Item::Struct(i) => &i.generics,
                _ => unreachable!(),
            };
            let mut hidden: Vec<String> = hidden_inputs(&item, generics).into_iter().collect();
            hidden.sort();
            hidden
        };
        // The inputs show no lifetime and name `U` only.
        assert_eq!(
            hidden("struct S<T, U>(fn(::core::str::Chars, U) -> &B1<T>);"),
            ["U"]
        );
        for input in ["Self", "Self::A", "Box<Self>", "(u8, <Self as Tr>::A)"] {
            let item = format!(
                "struct S<T, U>(fn(::core::str::Chars, {}) -> &B1<T>);",
                input
            );
            assert_eq!(hidden(&item), ["T", "U"], "{}", input);
        }
        // A lifetime in the inputs is the one the output takes: the copy can name it.
        assert!(hidden("struct S<T, U>(fn(&u8, Self) -> &B1<T>);").is_empty());
        // No lifetime in the output, nothing to elide.
        assert!(hidden("struct S<T, U>(fn(::core::str::Chars, Self) -> B1<T>);").is_empty());
    }

    /// The pairs where an argument with a lifetime meets a signature that relies on elision (with a
    /// replaced entry in the inputs, or any), but not the parameters that cannot be given any type
    /// or that a path hides a lifetime from.
    #[test]
    fn candidates_are_the_parameters_of_a_signature_that_relies_on_elision() {
        let candidates = |src: &str| {
            let item: Item = parse_str(src).unwrap();
            let generics = match &item {
                Item::Struct(i) => &i.generics,
                _ => unreachable!(),
            };
            let replaced = [quote!(::std::vec::Vec<T>).to_string()];
            elided_candidates(&item, generics, Some(&replaced))
        };
        // `V` is named by a signature without the entry, `W` by none.
        let item =
            "struct S<T, U, V, W>(fn(&::std::vec::Vec<T>, U) -> &u8, fn(&V) -> &u8, Option<W>);";
        assert_eq!(candidates(item), ["T", "U"]);
        let parsed: Item = parse_str(item).unwrap();
        let generics = match &parsed {
            Item::Struct(i) => &i.generics,
            _ => unreachable!(),
        };
        assert_eq!(elided_candidates(&parsed, generics, None), ["T", "U", "V"]);
        // One pair for each signature.
        assert_eq!(
            candidates("struct S<T>(fn(&::std::vec::Vec<T>) -> &u8, Box<dyn Fn(T, &::std::vec::Vec<T>) -> &u8>);"),
            ["T", "T"]
        );
        // `U` needs more than a type has, and a path hides a lifetime of the signature `V` is in.
        assert_eq!(
            candidates(
                "struct S<T, U: Iterator, V>(fn(&::std::vec::Vec<T>, U, V) -> &u8, fn(::core::str::Chars, V) -> &u8);"
            ),
            ["T"]
        );
        // And an output with no elided lifetime has nothing to name.
        assert!(candidates("struct S<T>(fn(&::std::vec::Vec<T>) -> u8);").is_empty());
    }

    /// An item put in a module or a block that declares names is found there again.
    #[test]
    fn a_wrapped_item_is_the_item_inside() {
        let item: Item = parse_quote!(
            pub struct S(R0);
        );
        for block in [false, true] {
            let wrap = Wrap {
                block,
                names: vec![ident("R0"), ident("R1")],
            };
            let wrapped = wrap.around(item.clone());
            assert_ne!(wrapped, item);
            assert_eq!(wrap.inside(wrapped), item);
        }
    }

    /// The defaults check of a trait: a bound that fixes `Output` through `Self` is in the function
    /// for any implementor with `__X`, and in the one for the host with the host, never both in one,
    /// and the argument that names the host names `__X` in the first. The host is a unit struct or
    /// `dyn Host`.
    #[test]
    fn the_defaults_check_keeps_the_bounds_for_x_and_for_the_host_apart() {
        for dyn_host in [false, true] {
            let item: ItemTrait = parse_quote!(
                trait Tr<T: for<'h> ::core::ops::Fn(&'h u8) -> &'h Self, U = D<T>> {}
            );
            let host: Type = host_type(&ident("Host7I"), dyn_host, false);
            let entry: Type = parse_quote!(<#host as ::k::Repeater::Repeater5<(T,), 5u128>>::Type);
            let mut inst = Instance {
                id: 7,
                params: item.generics.params.clone(),
                given: vec![parse_quote!(T)],
                completed: vec![parse_quote!(T), GenericArgument::Type(entry)],
                declared: Generics::default(),
                lifetimes: Vec::new(),
                concrete: Default::default(),
                plain: Default::default(),
            };
            inst.declare(&item.generics);
            let out = defaults_check(&inst, &Item::Trait(item), &parse_quote!(::k), Some(&host));
            let file: File = parse2(out).unwrap();
            let text = |name: &str| -> String {
                let found = file.items.iter().find_map(|item| match item {
                    Item::Fn(f) if f.sig.ident == name => Some(f),
                    _ => None,
                });
                let found = found.unwrap_or_else(|| panic!("no function `{}`", name));
                quote!(#found).to_string().replace(' ', "")
            };
            let case = format!("dyn_host: {}", dyn_host);
            // The bounds of `T` for `__X`: `__X` is the host in the argument, once, and the host is
            // named nowhere.
            let need = text("__tl_need_7");
            assert_eq!(need.matches("->&'h__X").count(), 1, "{}: {}", case, need);
            assert!(!need.contains("Host7I"), "{}: {}", case, need);
            assert!(
                need.contains(
                    "__X:?::core::marker::Sized+::k::Tr<T,<__Xas::k::Repeater::Repeater5<(T,),5u128>>::Type>"
                ),
                "{}: {}",
                case,
                need
            );
            // The bounds of `T` for the host and the predicate that the host implements the trait
            // with the arguments completed, and not `__X`; the caller has the bounds, and calls it.
            let on_host = text("__tl_host_7");
            let host_text = quote!(#host).to_string().replace(' ', "");
            let bounded = if dyn_host {
                format!("({})", host_text)
            } else {
                host_text.clone()
            };
            assert_eq!(
                on_host.matches(&format!("->&'h{}", bounded)).count(),
                1,
                "{}: {}",
                case,
                on_host
            );
            assert!(!on_host.contains("__X"), "{}: {}", case, on_host);
            let predicate = format!(
                "{}:::k::Tr<T,<{}as::k::Repeater::Repeater5<(T,),5u128>>::Type>",
                bounded, host_text
            );
            assert!(on_host.contains(&predicate), "{}: {}", case, on_host);
            let def = text("__tl_def_7");
            assert!(def.contains("->&'h"), "{}: {}", case, def);
            assert!(def.contains("__tl_host_7::<T>()"), "{}: {}", case, def);
            assert!(!def.contains("__X"), "{}: {}", case, def);
        }
    }

    /// The choices of the macro are those of the seed.
    #[test]
    fn the_draws_follow_the_seed() {
        let (mut a, mut b) = (Draw(7), Draw(7));
        for _ in 0..8 {
            assert_eq!(a.next(), b.next());
        }
        assert!((0..100).any(|_| a.chance(50)) && (0..100).any(|_| !a.chance(50)));
    }

    #[test]
    fn the_header_of_an_impl_assumes_its_trait_reference() {
        let args: Args = parse_str("id = 0, scope = \"\"").unwrap();
        let item: Item =
            parse_str("impl<'a, T: Clone> ::krate::m::Tr<'a, T> for &'static fn() {}").unwrap();
        let header = header_position(&item, &args).unwrap();
        let (generics, ty) = lowered(&header, Implementor::Fixed);
        let where_clause = &generics.where_clause;
        assert_eq!(
            quote!(#where_clause).to_string().replace(' ', ""),
            "where(&'staticfn()):::krate::m::Tr<'a,T>"
        );
        assert_eq!(
            quote!(#ty).to_string().replace(' ', ""),
            "(&'a(),&'staticfn())"
        );
        // An inherent impl has no trait reference, and the fragments of a scope are not the header.
        let inherent: Item = parse_str("impl Foo {}").unwrap();
        assert!(header_position(&inherent, &args).is_none());
        let scoped: Args = parse_str("id = 0, scope = \"impl\"").unwrap();
        assert!(header_position(&item, &scoped).is_none());
    }

    /// The header with an entry that has arguments is left out only if the generics state a bound
    /// on one of its arguments through another entry (E0277 in rustc 1.99 otherwise on the impl's
    /// bounds).
    #[test]
    fn a_header_is_left_out_only_where_rustc_cannot_normalize_it() {
        let args: Args = parse_str("id = 0, scope = \"\"").unwrap();
        let cycles = |bound: &str, selfty: &str| {
            let src = format!(
                "impl<T: Clone + {}, E> ::k::Tr<T> for ({}, E) {{}}",
                bound, selfty
            );
            let item: Item = parse_str(&src).unwrap();
            header_cycles(&header_position(&item, &args).unwrap())
        };
        // The path through `::k::Repeater` of the entry `ix` of the Leaker 1.
        let projection = crate::projection(parse_quote!(::k::Repeater), 1);
        let entry = |host: &str, args: &str, ix: EntryId| {
            let key = projection.key(ix);
            format!(
                "<{} as ::k::Repeater::Repeater0<({}), {}>>::Type",
                host, args, key
            )
        };
        let with_args = entry("u8", "T,", parse_quote!(2));
        let no_args = entry("u8", "", parse_quote!(2));
        let entry_bound = format!("AsRef<{}>", entry("u64", "", parse_quote!(1)));
        let (with_args, no_args, entry_bound) = (&*with_args, &*no_args, &*entry_bound);
        assert!(cycles(entry_bound, with_args));
        // A bound on a generic that the entry is not given does not matter, a where predicate does.
        let other = |generics: &str, where_clause: &str| {
            let src = format!(
                "impl<T: Clone, {}, E> ::k::Tr<T> for ({}, E) {} {{}}",
                generics, with_args, where_clause
            );
            let item: Item = parse_str(&src).unwrap();
            header_cycles(&header_position(&item, &args).unwrap())
        };
        assert!(!other(&format!("U: {}", entry_bound), ""));
        assert!(other("U", &format!("where T: {}", entry_bound)));
        let vec_entry = format!(
            "where Vec<(T, {})>: Clone",
            entry("u64", "", parse_quote!(1))
        );
        assert!(other("U", &vec_entry));
        // The associated types are taken as they are, and so are the bounds without an entry.
        let item = format!("Iterator<Item = {}>", entry("u16", "", parse_quote!(3)));
        assert!(!cycles(&item, with_args));
        assert!(!cycles("AsRef<Vec<u8>>", with_args));
        assert!(!cycles(entry_bound, no_args));
        // But the inputs of `Fn` are arguments.
        let call = format!("Fn({}) -> u8", entry("u16", "", parse_quote!(3)));
        assert!(cycles(&call, with_args));
    }

    /// The table of `nested_self()` names an item as its requirement does: `S`, not `S<>`, without
    /// generics (a name that differs leaves the entries as written), and an item in a module has
    /// the module.
    #[test]
    fn nested_adts_are_named_as_the_requirement_writes_them() {
        let found = |item: Item| -> Vec<(String, Vec<String>)> {
            nested_adts(&item)
                .into_iter()
                .map(|(name, modules)| (name, modules.iter().map(|m| m.to_string()).collect()))
                .collect()
        };
        assert_eq!(
            found(parse_quote!(
                pub struct S;
            )),
            [("S".to_string(), vec![])]
        );
        assert_eq!(
            found(parse_quote!(
                pub enum E<'a, T, const N: usize> {
                    A(&'a T, [u8; N]),
                }
            )),
            [("E < 'a , T , N >".to_string(), vec![])]
        );
        assert_eq!(
            found(parse_quote!(
                mod inner {
                    pub union U {
                        a: u8,
                    }
                }
            )),
            [("U".to_string(), vec!["inner".to_string()])]
        );
    }

    /// `finished_copy()`: a whole copy reports every error, a cut copy some of those that the whole
    /// copy reports; `FINISH DIFFERS` if it reports another, or if the whole copy misses one; the
    /// oracle finds an error that the copy writes and `finish()` did not report.
    #[test]
    fn a_cut_copy_reports_some_of_the_errors_of_the_whole_copy() {
        let item: ItemTrait = parse_quote!(
            trait Tr {
                fn f(&self) {
                    rel::f();
                }
                fn g(&self) -> Kept<'_>;
            }
        );
        let mut leaker = Leaker::new();
        leaker.check_bodies = true;
        let context = leaker.intern_trait(&item);
        let result = leaker.into_referrer();
        let all = result.errors().to_vec();
        assert_eq!(all.len(), 2);
        let projection = crate::projection(parse_quote!(::l::Repeater), 1);
        // The visited copy of `copy` on a Referrer of its own, read back from its tokens.
        let visit = |copy: &ItemTrait| -> (Referrer, Item) {
            let referrer: Referrer = parse2(result.to_token_stream()).unwrap();
            let mut copy = copy.clone();
            referrer
                .visitor(context, &projection)
                .visit_item_trait_mut(&mut copy);
            (referrer, Item::Trait(copy))
        };
        let (referrer, copy) = visit(&item);
        assert_eq!(finished_copy(referrer, Some(&copy), None).unwrap(), all);
        // The copy that failed to be made has the errors of the Referrer.
        let (referrer, _) = visit(&item);
        assert_eq!(finished_copy(referrer, None, None).unwrap(), all);
        let Item::Trait(cut) = crate::cut::cut_item(&Item::Trait(item)) else {
            unreachable!()
        };
        let (referrer, copy) = visit(&cut);
        let reported = finished_copy(referrer, Some(&copy), Some(&all)).unwrap();
        assert_eq!(reported, &all[1..]);
        // A whole copy that reported the other error only: the cut copy reports one it does not.
        let (referrer, copy) = visit(&cut);
        let error = finished_copy(referrer, Some(&copy), Some(&all[..1])).unwrap_err();
        assert!(error.to_string().starts_with("FINISH DIFFERS"), "{}", error);
        // A Referrer that no visitor of the copy wrote to (a copy of another item) is the oracle's:
        // `finish()` reports every error, so none is missed.
        let referrer: Referrer = parse2(result.to_token_stream()).unwrap();
        let other: Item = parse_quote!(
            struct Unrelated;
        );
        assert_eq!(
            finished_copy(referrer, Some(&other), Some(&all)).unwrap(),
            all
        );
    }

    /// `TYPE_LEAK_PROP_FAST`: the check passes while the scan and the analysis agree, sees a
    /// difference in any part of what a caller sees, and panics with the tag that the harness reads.
    #[test]
    fn the_fast_path_check_compares_what_a_caller_sees() {
        let args: Args = parse_quote!(id = 3, prelude = false, allow = "::std", fast = true);
        assert!(args.fast);
        let item: Item = parse_quote! {
            pub struct S<T>(::std::vec::Vec<T>, u8, Rel<T>);
        };
        let (result, context, assertions) = analyze(&item, &args);
        fast_check(&item, &args, (&result, context, &assertions));
        let seen = Seen::of(&args, &result, context, &assertions);
        assert!(seen
            .differs(&Seen::of(&args, &result, context, &assertions))
            .is_none());
        // Another item: the result, the contexts and the assertions differ.
        let other: Item = parse_quote! {
            pub struct S<T>(::std::vec::Vec<T>, u16, ::std::vec::Vec<Rel<T>>);
        };
        let (result, context, assertions) = analyze(&other, &args);
        let name = seen.differs(&Seen::of(&args, &result, context, &assertions));
        assert_eq!(name, Some("the assertions"));
        // The panic has the tag, the item and both outputs.
        let panic = guarded(|| fast_differs(&item, &args, "the part", "A", "B")).unwrap_err();
        assert!(
            panic.starts_with("FAST PATH DIFFERS: item 3 (struct), the part differs"),
            "{}",
            panic
        );
        assert!(
            panic.contains("scanned: A") && panic.contains("analyzed: B"),
            "{}",
            panic
        );
        assert!(panic.contains("pub struct S"), "{}", panic);
        // `guarded()` gives the text of a panic of either kind.
        assert_eq!(guarded(|| 1), Ok(1));
        assert_eq!(guarded(|| panic!("x {}", 1)).unwrap_err(), "x 1");
        assert_eq!(guarded(|| panic!("y")).unwrap_err(), "y");
        // The probes and the tags: one on the item, one on each member.
        let (twin, tags) = marked(&item, TAG);
        assert_eq!(tags, 4);
        assert_eq!(
            quote!(#twin).to_string(),
            "# [r#tl_analyzed] pub struct S < T > (# [r#tl_analyzed_0] :: std :: vec :: Vec < T > , \
             # [r#tl_analyzed_1] u8 , # [r#tl_analyzed_2] Rel < T >) ;"
        );
    }
}
