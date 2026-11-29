//! The [`Referrer`], which rewrites copies of the analyzed items.

use crate::analysis::{Anchoring, PartItem, SignatureFacts, SignatureMark};
use crate::analyze::{
    attribute_paths, is_binding, read_macro_tokens, use_tree_roots, MacroArguments,
};
use crate::context::{Context, ContextId, Enclosing, Gat, Scope, SelfRequirement};
use crate::elided::{after_fold, before_fold, merge_binders, FnSig, Lifetimeless, MethodSig};
use crate::error::{Allow, Answers, Assumption, ErrorItem, Key, ReferrerError, Syntax};
use crate::fastpath::vouched_entry;
use crate::graph::TypeKey;
#[cfg(doc)]
use crate::repeater::Repeater;
use crate::repeater::{DigitProjection, DigitProjectionError, Projection};
use crate::substitute::{complete_params, defaulted_params, with_static_bound, Substitute};
use crate::util::{
    bound_cause, declared_names, generic_param_name, has_lifetime, ident_name,
    parenthesize_bounded, parenthesize_leading_qualified_path, path_type, same_name, tidy,
    trait_head, type_mentions_self, type_names_with_items, ReplaceSelf, Sorted,
};
use proc_macro2::{Literal, Punct, Spacing, Span, TokenStream, TokenTree};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::{Rc, Weak};
use syn::ext::IdentExt;
use syn::fold::Fold;
use syn::parse::Parse;
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, quote_spanned, ToTokens};

/// What a [`Leaker`](crate::Leaker) found: the leaked types (entries), each with its [`Context`],
/// and the errors that remain. [`Leaker::into_referrer()`](crate::Leaker::into_referrer) returns
/// it.
///
/// - Crate A writes one Repeater impl for each entry
///   ([`repeater_impls()`](Referrer::repeater_impls)).
/// - Crate B rewrites its copy of the item with [`visitor()`](Referrer::visitor): each entry
///   becomes a path through the Repeater module of crate A
///   ([`Projection::type_of()`](crate::repeater::Projection::type_of)).
/// - [`assume()`](Referrer::assume) drops the errors that a rule vouches for, and removes the
///   entries that it vouches for. [`finish()`](Referrer::finish) reports the other errors that the
///   copy writes ([`errors()`](Referrer::errors) lists all that remain).
///
/// Crate A passes the Referrer, with its errors, and the [`ContextId`] of the item to crate B as
/// tokens ([`ToTokens`], [`Parse`]). Both macros must use the same
/// [format version](Referrer::FORMAT_VERSION). `examples/two-macros` is a complete pair.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// use quote::ToTokens;
///
/// let mut leaker = Leaker::new();
/// leaker.intern_struct(&parse_quote!(struct S<T>(Wrap<T>, MyType<'_>);));
/// let referrer = leaker.into_referrer();
/// assert_eq!(referrer.errors().len(), 1); // `MyType<'_>`
///
/// // Crate A writes it as tokens; crate B reads it back.
/// let tokens = referrer.to_token_stream();
/// assert_eq!(parse2::<Referrer>(tokens).unwrap(), referrer);
/// ```
pub struct Referrer {
    /// The type and context id of each entry, by index. `None`: removed by [`Referrer::assume()`];
    /// the index stays.
    entries: Vec<Option<(Type, ContextId)>>,
    contexts: BTreeMap<ContextId, Context>,
    /// The indices of the entries, keyed by tokens as in the Leaker, so a type in an invisible
    /// group is found too.
    by_tokens: Sorted<HashMap<TypeKey, Vec<usize>>>,
    /// The types and bounds copied as written ([`PartItem`]). Serialized after the format tag.
    parts: Vec<PartItem>,
    /// The indices in `parts`, by the part.
    parts_by_cause: Sorted<HashMap<Syntax, Vec<usize>>>,
    /// The indices in `parts` of the parts with an anchor (`within`), by the anchor as a
    /// `Syntax::Type`.
    parts_by_anchor: Sorted<HashMap<Syntax, Vec<usize>>>,
    /// The errors that remain, in the order found. Serialized after the groups.
    errors: Vec<ErrorItem>,
    /// The paths that a rule vouched to have no lifetime parameter ([`Assumption::NoLifetimes`]):
    /// the Leaker's and those of [`Referrer::assume()`]. The visitor names elided lifetimes knowing
    /// them. Serialized.
    lifetimeless: Vec<Path>,
    /// The primitive names that the copy writes as written, for [`Referrer::assertions()`]: the
    /// Leaker's and those in the entries that `assume()` removed. Not serialized, compared or
    /// printed.
    primitives: Vec<Ident>,
    /// What the visitors recorded ([`Referrer::finish()`]). An `Rc` for the `Weak` of
    /// [`BoundRecording`]. Not serialized, compared or printed.
    record: Rc<RefCell<Record>>,
}

/// A clone copies the record of what visitors wrote: finish each Referrer you visit.
impl Clone for Referrer {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            contexts: self.contexts.clone(),
            by_tokens: self.by_tokens.clone(),
            parts: self.parts.clone(),
            parts_by_cause: self.parts_by_cause.clone(),
            parts_by_anchor: self.parts_by_anchor.clone(),
            errors: self.errors.clone(),
            lifetimeless: self.lifetimeless.clone(),
            primitives: self.primitives.clone(),
            record: Rc::new(RefCell::new(self.record.borrow().clone())),
        }
    }
}

/// Prints the entries, the contexts, the parts and the errors, not what the visitors recorded.
impl std::fmt::Debug for Referrer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Referrer")
            .field("entries", &self.entries)
            .field("contexts", &self.contexts)
            .field("by_tokens", &self.by_tokens)
            .field("parts", &self.parts)
            .field("parts_by_cause", &self.parts_by_cause)
            .field("parts_by_anchor", &self.parts_by_anchor)
            .field("errors", &self.errors)
            .field("lifetimeless", &self.lifetimeless)
            .finish()
    }
}

/// Panics if a visitor recorded that the copy writes a remaining error and [`Referrer::finish()`]
/// was not called (not while the thread panics).
impl Drop for Referrer {
    fn drop(&mut self) {
        let record = self.record.borrow();
        if std::thread::panicking() || !record.visited {
            return;
        }
        if let Some(error) = (self.errors.iter()).find(|error| record.wrote(error)) {
            panic!(
                "type-leak: the copy writes `{}`, which no rule vouched for, and \
                 `Referrer::finish()` was not called: call it after visiting and emit its errors",
                tidy(&error.syntax)
            );
        }
    }
}

/// What the visitors record for [`Referrer::finish()`]. A visitor looks for the keys of the errors
/// when it is made; later, errors only go or lose assumptions, so no key is missed.
#[derive(Clone, Default)]
struct Record {
    /// A visitor of [`Referrer::visitor()`] was made (that of `complete_args()` does not count).
    visited: bool,
    /// The keys of the assumptions of the remaining errors that a visit left as written
    /// ([`Assumption::key()`](crate::Assumption)).
    seen: HashSet<Key>,
    /// A visitor wrote a host that breaks an elision it cannot name, or names it assuming that a
    /// path in the output hides none ([`after_fold()`]): this writes the errors of
    /// [`written_by_host()`].
    host_broke: bool,
}

impl Record {
    /// Returns `true` if the copy writes `error`: a visit met one of its assumptions, or a visitor
    /// was made and it has none.
    fn wrote(&self, error: &ErrorItem) -> bool {
        if written_by_host(error) {
            return self.host_broke;
        }
        if error.assumptions.is_empty() {
            return self.visited;
        }
        (error.assumptions.iter()).any(|assumption| self.seen.contains(&assumption.key()))
    }
}

/// Adds to `known` the `paths` that it does not have, by their names.
pub(crate) fn add_lifetimeless(known: &mut Vec<Path>, paths: Vec<Path>) {
    for path in paths {
        if !(&known[..]).holds(&path) {
            known.push(path);
        }
    }
}

/// Returns `true` for the error of a `Self` in a signature whose output takes the lifetime that a
/// path hides (syntax `Self`, only [`Assumption::NoLifetimes`], not `BoundCycle`). The copy is
/// wrong only if the host adds a lifetime that the visitor cannot name, or names it on that guess.
fn written_by_host(error: &ErrorItem) -> bool {
    let mut tokens = error.syntax.clone().into_iter();
    (error.assumptions.iter()).all(|assumption| matches!(assumption, Assumption::NoLifetimes(_)))
        && error.reason != crate::Reason::BoundCycle
        && matches!((tokens.next(), tokens.next()), (Some(TokenTree::Ident(ident)), None) if ident == "Self")
}

/// Equal if the entries, contexts, parts, errors and vouched paths are.
impl PartialEq for Referrer {
    fn eq(&self, other: &Self) -> bool {
        // The maps are made from the entries and the parts (`Referrer::new()`): not compared.
        let Self {
            entries,
            contexts,
            parts,
            errors,
            lifetimeless,
            ..
        } = self;
        // `Context::implied` is not part of the identity of a context, but of what it holds.
        let implied = |contexts: &BTreeMap<ContextId, Context>| -> Vec<Vec<WherePredicate>> {
            contexts
                .values()
                .map(|context| context.implied.clone())
                .collect()
        };
        *entries == other.entries
            && *contexts == other.contexts
            && implied(contexts) == implied(&other.contexts)
            && *parts == other.parts
            && *errors == other.errors
            && *lifetimeless == other.lifetimeless
    }
}

impl Eq for Referrer {}

/// The keys of the assumptions of the remaining errors ([`Assumption::key()`](crate::Assumption)),
/// which a visit looks for in the syntax that it leaves as written.
struct Pending {
    keys: HashSet<Key>,
    /// Some key is a path.
    paths: bool,
    /// Some key is tokens: the tokens of the syntax are compared too.
    tokens: bool,
    /// Some error is one of [`written_by_host()`].
    by_host: bool,
}

impl Pending {
    /// `None` if no error has an assumption or is one of [`written_by_host()`]: a visit then
    /// records nothing.
    fn of(errors: &[ErrorItem]) -> Option<Rc<Pending>> {
        let keys: HashSet<Key> = (errors.iter())
            .flat_map(|error| error.assumptions.iter().map(|assumption| assumption.key()))
            .collect();
        let by_host = errors.iter().any(written_by_host);
        if keys.is_empty() && !by_host {
            return None;
        }
        let paths = keys.iter().any(|key| matches!(key, Key::Path(_)));
        let tokens = keys.iter().any(|key| matches!(key, Key::Tokens(_)));
        Some(Rc::new(Pending {
            keys,
            paths,
            tokens,
            by_host,
        }))
    }
}

/// Records each key of [`Pending`] that a visit meets in the syntax that it leaves as written. One
/// method per kind of syntax, called by the visitor, its folder and the Recorder as a `Visit`
/// walker.
#[derive(Clone, Copy)]
struct Recorder<'a> {
    /// `None`: nothing to look for (no error has an assumption, or the visit is a probe).
    pending: Option<&'a Pending>,
    record: &'a RefCell<Record>,
}

impl<'a> Recorder<'a> {
    fn new(pending: Option<&'a Pending>, record: &'a RefCell<Record>) -> Self {
        Self { pending, record }
    }

    fn insert(&self, pending: &Pending, key: Key) {
        if pending.keys.contains(&key) {
            self.record.borrow_mut().seen.insert(key);
        }
    }

    /// The path by its names, and by its tokens.
    fn path(&self, path: &Path) {
        if let Some(pending) = self.pending {
            if pending.paths {
                self.insert(pending, Key::of_path(path));
            }
            if pending.tokens {
                self.insert(pending, Key::of_tokens(path.to_token_stream()));
            }
        }
    }

    /// The host broke an elision: see [`Record`].
    fn host_broke(&self) {
        if self.pending.map_or(false, |pending| pending.by_host) {
            self.record.borrow_mut().host_broke = true;
        }
    }

    /// A path of one name: a name in a pattern, or that a format string captures.
    fn name(&self, ident: &Ident) {
        if let Some(pending) = self.pending.filter(|pending| pending.paths) {
            self.insert(pending, Key::Path(ident_name(ident)));
        }
    }

    /// Syntax by its tokens, which `tokens` gives only if a key is tokens.
    fn tokens(&self, tokens: impl FnOnce() -> TokenStream) {
        if let Some(pending) = self.pending.filter(|pending| pending.tokens) {
            self.insert(pending, Key::of_tokens(tokens()));
        }
    }

    /// The trait of a qualified path: the first names of `path` (`Tr` of `<X as Tr>::A`).
    fn qualified(&self, qself: Option<&QSelf>, path: &Path) {
        if let Some(qself) = qself.filter(|q| q.as_token.is_some() && q.position > 0) {
            if self.pending.is_some() {
                self.path(&trait_head(path, qself.position));
            }
        }
    }

    fn expr_path(&self, i: &ExprPath) {
        self.qualified(i.qself.as_ref(), &i.path)
    }

    fn expr_struct(&self, i: &ExprStruct) {
        self.qualified(i.qself.as_ref(), &i.path)
    }

    fn pat_struct(&self, i: &PatStruct) {
        self.qualified(i.qself.as_ref(), &i.path)
    }

    fn pat_tuple_struct(&self, i: &PatTupleStruct) {
        self.qualified(i.qself.as_ref(), &i.path)
    }

    /// A type that is no entry, before `Self` in it is replaced: the trait of a qualified path,
    /// and its tokens (a projection, a type macro, unparsed syntax).
    fn ty(&self, ty: &Type) {
        if self.pending.is_none() {
            return;
        }
        if let Type::Path(TypePath { qself, path }) = ty {
            self.qualified(qself.as_ref(), path);
        }
        self.tokens(|| ty.to_token_stream());
    }

    /// Unparsed syntax, and a path read as a value (`Self::A` in a length).
    fn expr(&self, expr: &Expr) {
        match expr {
            Expr::Verbatim(tokens) => self.tokens(|| tokens.clone()),
            Expr::Path(_) => self.tokens(|| expr.to_token_stream()),
            _ => (),
        }
    }

    fn pat(&self, pat: &Pat) {
        if let Pat::Verbatim(tokens) = pat {
            self.tokens(|| tokens.clone())
        }
    }

    /// A name in a pattern that is no binding is a path ([`is_binding()`]).
    fn pat_ident(&self, pat: &PatIdent) {
        if self.pending.is_some() && !is_binding(pat) {
            self.name(&pat.ident);
        }
    }

    fn bound(&self, bound: &TypeParamBound) {
        if let TypeParamBound::Verbatim(tokens) = bound {
            self.tokens(|| tokens.clone())
        }
    }

    fn item(&self, item: &Item) {
        if let Item::Verbatim(tokens) = item {
            self.tokens(|| tokens.clone())
        }
    }

    fn impl_item(&self, item: &ImplItem) {
        if let ImplItem::Verbatim(tokens) = item {
            self.tokens(|| tokens.clone())
        }
    }

    fn trait_item(&self, item: &TraitItem) {
        if let TraitItem::Verbatim(tokens) = item {
            self.tokens(|| tokens.clone())
        }
    }

    fn foreign_item(&self, item: &ForeignItem) {
        if let ForeignItem::Verbatim(tokens) = item {
            self.tokens(|| tokens.clone())
        }
    }

    /// The roots of the paths of a `use` ([`use_tree_roots()`]), and the item (a glob import).
    fn item_use(&self, item: &ItemUse) {
        if self.pending.is_none() {
            return;
        }
        for root in use_tree_roots(&item.tree) {
            self.path(&Path {
                leading_colon: item.leading_colon,
                segments: std::iter::once(PathSegment::from(root.clone())).collect(),
            });
        }
        self.tokens(|| item.to_token_stream());
    }

    fn item_macro(&self, item: &ItemMacro) {
        self.tokens(|| item.to_token_stream());
    }

    /// A module, as `mod name`.
    fn item_mod(&self, item: &ItemMod) {
        let ident = &item.ident;
        self.tokens(|| quote!(mod #ident));
    }

    /// The path of a macro and what its arguments hold ([`read_macro_tokens()`]), before `Self` in
    /// them is replaced. It reads the arguments both ways: the visitor does not know whether the
    /// rule allows `std` (`std::cfg!`).
    fn macro_call(&self, mac: &Macro) {
        self.path(&mac.path);
        self.scan(|walker| {
            read_macro_tokens(mac, false, walker);
            read_macro_tokens(mac, true, walker);
        });
    }

    fn lifetime(&self, lifetime: &Lifetime) {
        self.tokens(|| lifetime.to_token_stream());
    }

    /// The paths that the Leaker reads for an attribute ([`attribute_paths()`]): a derive's.
    fn attribute(&self, attr: &Attribute) {
        if self.pending.is_some() {
            for read in attribute_paths(&attr.meta) {
                self.path(&read.path);
            }
        }
    }

    /// Records what `visit` walks: syntax that the visitor leaves as written without visiting it.
    fn scan(mut self, visit: impl FnOnce(&mut Self)) {
        if self.pending.is_some() {
            visit(&mut self);
        }
    }
}

/// The hooks of a walker that record what it leaves as written ([`Recorder`]) and walk on: one
/// `method: Node => record` line each, for a `Visit`, a `VisitMut` or a `Fold`.
macro_rules! recording {
    (visit $($method:ident: $node:ty => $record:ident,)*) => {
        // `self.expr(i)` would be `MacroArguments::expr()`.
        $(fn $method(&mut self, i: &'ast $node) {
            Recorder::$record(self, i);
            syn::visit::$method(self, i)
        })*
    };
    (visit_mut $($method:ident: $node:ty => $record:ident,)*) => {
        $(fn $method(&mut self, i: &mut $node) {
            self.recorder().$record(i);
            syn::visit_mut::$method(self, i)
        })*
    };
    (fold $($method:ident: $node:ty => $record:ident,)*) => {
        $(fn $method(&mut self, i: $node) -> $node {
            self.recorder.$record(&i);
            syn::fold::$method(self, i)
        })*
    };
}

impl<'ast> Visit<'ast> for Recorder<'_> {
    recording! {visit
        visit_type: Type => ty,
        visit_macro: Macro => macro_call,
        visit_path: Path => path,
        visit_lifetime: Lifetime => lifetime,
        visit_expr: Expr => expr,
        visit_expr_path: ExprPath => expr_path,
        visit_expr_struct: ExprStruct => expr_struct,
        visit_pat: Pat => pat,
        visit_pat_ident: PatIdent => pat_ident,
        visit_pat_struct: PatStruct => pat_struct,
        visit_pat_tuple_struct: PatTupleStruct => pat_tuple_struct,
        visit_type_param_bound: TypeParamBound => bound,
        visit_item: Item => item,
        visit_item_use: ItemUse => item_use,
        visit_item_macro: ItemMacro => item_macro,
        visit_item_mod: ItemMod => item_mod,
        visit_impl_item: ImplItem => impl_item,
        visit_trait_item: TraitItem => trait_item,
        visit_foreign_item: ForeignItem => foreign_item,
        visit_attribute: Attribute => attribute,
    }
}

/// The arguments of a macro, which the visitor leaves as written.
impl MacroArguments for Recorder<'_> {
    fn expr(&mut self, expr: &Expr) {
        self.visit_expr(expr)
    }
    fn matches(&mut self, expr: &Expr, pat: &Pat, guard: Option<&Expr>) {
        self.visit_expr(expr);
        self.visit_pat(pat);
        if let Some(guard) = guard {
            self.visit_expr(guard);
        }
    }
    fn captured(&mut self, name: &Ident) {
        self.name(name)
    }
    fn unreadable(&mut self, call: TokenStream) {
        self.tokens(|| call)
    }
}

/// Records, for a [`Substitute`] of [`Referrer::complete_args()`], each bound that it writes for
/// `T::A` (`<V as Bound>::A`): the copy writes it as written there.
#[derive(Clone)]
pub(crate) struct BoundRecording {
    /// The record of the Referrer, while it lives.
    record: Weak<RefCell<Record>>,
    pending: Rc<Pending>,
}

impl BoundRecording {
    /// Records `bound`, a bound of the generics after the visit of `complete_args()`.
    pub(crate) fn used(&self, bound: &Path) {
        if let Some(record) = self.record.upgrade() {
            let recorder = Recorder::new(Some(&self.pending), &record);
            recorder.scan(|walker| walker.visit_path(bound));
        }
    }
}

impl std::fmt::Debug for BoundRecording {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BoundRecording")
    }
}

/// The index of an entry in a [`Referrer`], counted from 0.
///
/// [`Referrer::iter()`] gives it. [`Projection`] and [`DigitProjection::key()`] take it. Only `Parse`
/// makes one from a number. `ToTokens` writes `3usize` (so `P<#ix>` is `P<3usize>`); `Parse` reads
/// `3` or `3usize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryId(usize);

impl EntryId {
    fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the index as a number.
    pub fn index(self) -> usize {
        self.0
    }
}

impl std::fmt::Display for EntryId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

impl ToTokens for EntryId {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        Literal::usize_suffixed(self.0).to_tokens(tokens)
    }
}

impl Parse for EntryId {
    fn parse(input: parse::ParseStream) -> Result<Self> {
        let lit: LitInt = input.parse()?;
        if !matches!(lit.suffix(), "" | "usize") {
            return Err(Error::new(
                lit.span(),
                "an entry id is an integer, with no suffix or `usize`",
            ));
        }
        Ok(Self(lit.base10_parse()?))
    }
}

/// How the visitor looks up the default of a type parameter, while it visits the generics of an
/// item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Defaults {
    /// Not in such generics: a type is looked up as anywhere.
    Plain,
    /// Without `Self` in the item's own scope, as the Leaker analyzes a default.
    WithoutSelf,
    /// A default of `WithoutSelf`, with the index of the item's scope: the entry analyzed with
    /// that scope [`Scope::without_self()`] first (that of a struct, an enum or a union, E0735),
    /// else the one with `Self` (a trait's).
    OwnDefault(usize),
    /// The generics of a trait nested in the visited syntax: the Leaker analyzed a default without
    /// `Self`, or with the trait's `Self` if it names it (`Rhs = Self`).
    OwnTrait,
    /// A default of `OwnTrait`, with the index of the trait's scope: the entry analyzed without
    /// `Self` first, else the trait's.
    OwnTraitDefault(usize),
}

/// Where the visited syntax is in the item, for the parts.
#[derive(Clone, Copy, Debug, Default)]
struct PartPlace {
    /// In a bound or a where predicate of the item, or in what is in them.
    in_predicate: bool,
    /// In an argument of a function, whose `impl Trait` bounds are predicates.
    in_fn_arg: bool,
    /// In a part: it is left as written, so no entry is looked up.
    protected: bool,
}

/// The generics in scope of a copied signature, for
/// [`unconstrained_in_copy()`](crate::analysis::unconstrained_in_copy).
struct SignatureScopes<'a>(&'a [Scope]);

impl Anchoring for SignatureScopes<'_> {
    fn is_generic(&self, ident: &Ident) -> bool {
        self.0
            .iter()
            .any(|scope| scope.declares(&ident_name(ident)))
    }
}

/// The items that `block` declares.
fn block_items(block: &Block) -> impl Iterator<Item = &Item> {
    block.stmts.iter().filter_map(|stmt| match stmt {
        Stmt::Item(item) => Some(item),
        _ => None,
    })
}

/// The type `()`: stands for a replaced type where only the types around it matter.
fn unit_type() -> Type {
    Type::Tuple(TypeTuple {
        paren_token: Default::default(),
        elems: Punctuated::new(),
    })
}

/// How `Referrer::find()` and `Referrer::part_of()` look a type up. The context of the type,
/// computed from the generics in scope and `self_ty`, must be the entry's.
#[derive(Clone, Copy)]
struct Lookup<'a> {
    /// What `Self` means here.
    self_ty: Option<&'a SelfRequirement>,
    /// `Self` means something else here, so no entry that names it matches.
    no_self: bool,
    /// `self_ty` is the `Self` of a struct, an enum or a union nested in the visited syntax, so a
    /// type that does not name it but has a bound that does is for any type
    /// ([`SelfRequirement::Any`]).
    nested_type: bool,
    /// The type is in a default of [`Defaults::OwnTraitDefault`]: the index of the trait's scope.
    without_self_first: Option<usize>,
    /// The type is in a default of [`Defaults::OwnDefault`]: the index of the item's scope.
    without_bounds_first: Option<usize>,
    /// The entries that a visited item hides (see `Visitor::shadow_items()`).
    hidden: &'a HashSet<usize>,
    /// Where the visited syntax is among the predicates of the item.
    place: PartPlace,
    /// The signature that the visited syntax is in, for the parts that a signature made.
    signature: Option<&'a SignatureFacts>,
}

impl Referrer {
    /// Adds the context 0 if there is none: the serialized form needs a group
    /// (`Leaker::new().into_referrer()` writes `"tag" ()`).
    pub(crate) fn new(
        entries: impl IntoIterator<Item = Option<(ContextId, Type)>>,
        mut contexts: BTreeMap<ContextId, Context>,
        parts: Vec<PartItem>,
        errors: Vec<ErrorItem>,
        primitives: Vec<Ident>,
        lifetimeless: Vec<Path>,
    ) -> Self {
        if contexts.is_empty() {
            contexts.insert(ContextId::new(0), Context::none());
        }
        let mut referrer = Self {
            entries: Vec::new(),
            contexts,
            by_tokens: Sorted::default(),
            parts,
            parts_by_cause: Sorted::default(),
            parts_by_anchor: Sorted::default(),
            errors,
            lifetimeless,
            primitives,
            record: Rc::default(),
        };
        referrer.index_parts();
        for (ix, entry) in entries.into_iter().enumerate() {
            let entry = entry.map(|(context, ty)| {
                referrer
                    .by_tokens
                    .entry(TypeKey::new(&ty))
                    .or_default()
                    .push(ix);
                (ty, context)
            });
            referrer.entries.push(entry);
        }
        referrer
    }

    fn index_parts(&mut self) {
        self.parts_by_cause.clear();
        self.parts_by_anchor.clear();
        for (ix, item) in self.parts.iter().enumerate() {
            let PartItem { part, within, .. } = item;
            self.parts_by_cause
                .entry(part.clone())
                .or_default()
                .push(ix);
            if let Some((anchor, _)) = within {
                let anchor = Syntax::Type(anchor.clone());
                self.parts_by_anchor.entry(anchor).or_default().push(ix);
            }
        }
    }

    /// Drops the parts that no lookup needs ([`PartItem::needed()`]), then the contexts in
    /// `orphaned` or of a dropped part that no entry, part or scope needs.
    pub(crate) fn drop_idle_parts(&mut self, mut orphaned: BTreeSet<ContextId>) {
        // The probe of a signature replaces a type that a signature made a part.
        let marked: HashSet<Syntax> = (self.parts.iter())
            .filter(|item| item.mark.is_some())
            .map(|item| item.part.clone())
            .collect();
        let by_tokens = &self.by_tokens;
        let found = |ty: &Type| {
            by_tokens.contains_key(&TypeKey::new(ty))
                || (!marked.is_empty() && marked.contains(&Syntax::Type(ty.clone())))
        };
        self.parts.retain(|item| {
            let needed = item.needed(found);
            if !needed {
                orphaned.insert(item.context);
                orphaned.extend(item.within.iter().map(|(_, anchor)| *anchor));
            }
            needed
        });
        self.index_parts();
        let mut needed: HashSet<ContextId> = self.entries.iter().flatten().map(|e| e.1).collect();
        for item in &self.parts {
            needed.insert(item.context);
            needed.extend(item.within.iter().map(|(_, anchor)| *anchor));
        }
        self.contexts
            .retain(|id, c| c.declared.is_some() || needed.contains(id) || !orphaned.contains(id));
        if self.contexts.is_empty() {
            self.contexts.insert(ContextId::new(0), Context::none());
        }
    }

    /// Returns `true` if there are no entries (a removed one is none).
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(Option::is_none)
    }

    /// Returns `true` if `context` is a context of this Referrer. [`visitor()`](Referrer::visitor)
    /// and [`complete_args()`](Referrer::complete_args) panic for any other.
    pub fn has_context(&self, context: ContextId) -> bool {
        self.contexts.contains_key(&context)
    }

    /// Returns the errors that remain, in the order found, whether the copy writes them or not.
    ///
    /// Check that it is empty in a macro that refuses any error (crate A), or that writes syntax of
    /// the item without a [`Visitor`]: [`finish()`](Referrer::finish) checks only what visitors
    /// visit.
    pub fn errors(&self) -> &[ErrorItem] {
        &self.errors
    }

    /// Vouches for what `rule` vouches for: drops the errors, and removes the entries, that the
    /// copy may then write as written. Call it in crate A before
    /// [`repeater_impls()`](Referrer::repeater_impls) and serializing, or in crate B before or
    /// after visiting. You promise that what the rule vouches for holds in the copy.
    ///
    /// - An error goes if the rule vouches for each of its [`assumptions`](ErrorItem::assumptions).
    ///   Else it stays, without the assumptions that were vouched for. An error without assumptions
    ///   stays.
    /// - An entry goes if it needs no `Self` and the rule vouches for each path in it that the
    ///   Leaker would ask about ([`Assumption::Resolves`] without generic arguments). It gets no
    ///   Repeater impl; its index and `KEY` stay. An entry that the Leaker reads on its own terms
    ///   (`dyn Tr`, `<T as Tr>::A`, a value that is not a literal or a generic, a path with
    ///   `$crate` or a raw name) stays.
    /// - The primitive names in a removed entry are added to
    ///   [`assertions()`](Referrer::assertions). Crate B gets no names from crate A, so an entry
    ///   that crate B removes relies on its rule: give the rule to the Leaker when crate A can.
    ///
    /// The rule is asked each question once per call ([`Allow`]). Compare an assumption with `==`,
    /// which ignores spans. A closure needs the type of its parameter.
    ///
    /// - The copy writes the whole part of an error, which may be larger than its syntax: in
    ///   `[u8; { let c = |a: u8| a; 3 }]` the error is about `u8`.
    /// - Vouching for an error does not make the copy compile
    ///   ([`Reason::BoundCycle`](crate::Reason::BoundCycle)).
    /// - A rule here is coarser than the same rule given to
    ///   [`Leaker::with_rule()`](crate::Leaker::with_rule), which also leaks the parts of a type
    ///   whose other parts it vouches for: an entry vouched for only in part stays whole
    ///   (`::std::vec::Vec<(Rel,)>` with only `::std` vouched).
    ///
    /// ```
    /// # use {syn::*, type_leak::*};
    /// let mut leaker = Leaker::new();
    /// let item = parse_quote!(struct S { a: ::p::W<'_, dyn RelTr>, b: ::p::X, c: Rel });
    /// leaker.intern_struct(&item);
    /// let referrer = leaker.into_referrer();
    /// let rel_tr = Assumption::Resolves(parse_quote!(RelTr));
    /// assert_eq!(referrer.errors()[0].assumptions, [rel_tr.clone()]);
    /// assert_eq!(referrer.iter().count(), 2); // `::p::X` and `Rel`
    ///
    /// // The copy writes the part of the error as written, and `finish()` is `Ok`.
    /// let referrer = referrer.assume(|assumption: &Assumption| *assumption == rel_tr);
    /// assert!(referrer.errors().is_empty());
    ///
    /// // Vouching for `::p` removes the entry `::p::X`.
    /// let referrer = referrer.assume(Rules::new().external_crates());
    /// assert_eq!(referrer.iter().count(), 1);
    /// assert!(referrer.finish().is_ok());
    /// ```
    pub fn assume(mut self, rule: impl Allow) -> Self {
        let mut answers = Answers::default();
        // The visitor names elided lifetimes knowing the paths without lifetime parameters.
        for error in &self.errors {
            for assumption in &error.assumptions {
                if let Assumption::NoLifetimes(path) = assumption {
                    answers.no_lifetimes(&rule, path);
                }
            }
        }
        add_lifetimeless(&mut self.lifetimeless, answers.take_lifetimeless());
        answers.filter(&rule, &mut self.errors);
        self.remove_vouched(&rule, &mut answers);
        self
    }

    /// Removes the entries that `rule` vouches for ([`vouched_entry()`]), the parts that only they
    /// needed, and the contexts that only these used.
    fn remove_vouched<A: Allow>(&mut self, rule: &A, answers: &mut Answers) {
        let mut vouched = Vec::new();
        for (id, ty, context) in self.iter() {
            if !context.needs_self() {
                if let Some(names) = vouched_entry(rule, answers, ty, &context.generics) {
                    vouched.push((id.index(), names));
                }
            }
        }
        if vouched.is_empty() {
            return;
        }
        let mut orphaned = BTreeSet::new();
        for (ix, names) in vouched {
            let (ty, context) = self.entries[ix].take().expect("a live entry");
            let key = TypeKey::new(&ty);
            if let Some(found) = self.by_tokens.get_mut(&key) {
                found.retain(|&known| known != ix);
                if found.is_empty() {
                    self.by_tokens.remove(&key);
                }
            }
            orphaned.insert(context);
            for ident in names {
                if !(self.primitives.iter()).any(|known| same_name(known, &ident)) {
                    self.primitives.push(ident);
                }
            }
        }
        self.drop_idle_parts(orphaned);
    }

    /// Returns a compile-time check that the primitive names that the copy writes as written are
    /// not shadowed in crate A: `u8` in `const N: u8`, those that
    /// [`Rules::primitive()`](crate::Rules::primitive) allows (also in the part of an error), and
    /// those in the entries that [`assume()`](Referrer::assume) removed. Each check has the span of
    /// its name, so rustc reports a shadowed name there. It is empty if there is none. Emit it in
    /// crate A, after `assume()`.
    ///
    /// The names are kept in memory, not serialized: a Referrer that crate B read has none until
    /// its own `assume()` removes an entry (see `assume()`).
    #[must_use]
    pub fn assertions(&self) -> TokenStream {
        if self.primitives.is_empty() {
            return TokenStream::new();
        }
        // The call-site span: rustc reads a path by the edition of its span, and a crate on edition
        // 2015 has no `::core` at its root.
        let path = quote!(::core::primitive::);
        let checks = self.primitives.iter().map(|ident| {
            let name = Ident::new(
                &format!("__type_leak_assert_{}_is_primitive", ident_name(ident)),
                ident.span(),
            );
            quote_spanned! {ident.span() =>
                fn #name(x: &#ident) -> &#path #ident { x }
            }
        });
        quote! {
            #[allow(dead_code, non_snake_case)]
            const _: () = {
                #(#checks)*
            };
        }
    }

    /// Returns `Ok` if the copy writes no remaining error, else those errors, in the order found.
    ///
    /// An error counts as written if a [`Visitor`] of this Referrer left one of its
    /// [`assumptions`](ErrorItem::assumptions) as written, or if it has none. A visitor records
    /// what the copy leaves as written; [`complete_args()`](Referrer::complete_args) records the
    /// defaults that the impl takes and the bounds that its [`Substitute`] writes. The error of a
    /// `Self` alone in a signature whose output takes the lifetime that a path hides
    /// (`T: Fn(Iter<u8>, Self) -> &u8`) counts only if a visitor wrote a host there and could not
    /// name that lifetime, or named it assuming that a path in the output hides none
    /// ([`Assumption::NoLifetimes`]). If no visitor was made, every remaining error counts: crate A
    /// reports them all.
    ///
    /// Call it last, after visiting and after the `Substitute` wrote the impl, and drop the errors
    /// that you accept with [`assume()`](Referrer::assume) first. In a proc macro, `?` turns the
    /// rest into one [`syn::Error`]. It covers the visitors of this Referrer only (a clone has its
    /// own record). It does not check syntax that a macro writes without a visitor: such a macro
    /// reports [`errors()`](Referrer::errors) itself.
    ///
    /// Dropping a Referrer panics if a visitor recorded a remaining error and `finish()` was not
    /// called. A macro that gives up after visiting calls `let _ = referrer.finish();`.
    ///
    /// ```
    /// # use {syn::*, type_leak::{repeater::*, *}};
    /// # use syn::visit_mut::VisitMut;
    /// let item: ItemTrait = parse_quote!(trait Tr { fn f(&self) { rel::f(); } });
    /// let mut leaker = Leaker::new();
    /// leaker.check_bodies = true;
    /// let context = leaker.intern_trait(&item);
    /// let referrer = leaker.into_referrer();
    /// assert_eq!(referrer.errors().len(), 1); // `rel::f`
    /// // Without a visitor, every error counts.
    /// assert!(referrer.clone().finish().is_err());
    ///
    /// // A copy that cuts the default body does not write `rel::f`.
    /// let projection = DigitRepeater::new(parse_quote!(::a::__repeater), 17).projection(7);
    /// let mut copy: ItemTrait = parse_quote!(trait Tr { fn f(&self); });
    /// referrer.visitor(context, &projection).visit_item_trait_mut(&mut copy);
    /// assert!(referrer.finish().is_ok());
    /// ```
    pub fn finish(mut self) -> std::result::Result<(), ReferrerError> {
        let mut written = std::mem::take(&mut self.errors);
        let record = self.record.borrow();
        if record.visited {
            written.retain(|error| record.wrote(error));
        }
        if written.is_empty() {
            Ok(())
        } else {
            Err(ReferrerError(written))
        }
    }

    /// The context `id`. Panics if there is none, as the methods that take a [`ContextId`] say.
    fn context(&self, id: ContextId) -> &Context {
        self.contexts
            .get(&id)
            .unwrap_or_else(|| panic!("the context {} is not one of this Referrer", id))
    }

    /// The type and the context of the entry `ix`, which is not removed.
    fn entry(&self, ix: usize) -> (&Type, &Context) {
        let (ty, context) = self.entries[ix]
            .as_ref()
            .unwrap_or_else(|| panic!("the entry {} is removed", ix));
        (ty, self.context(*context))
    }

    /// Returns the id, the type and the [`Context`] of each entry, in order. An entry that
    /// [`assume()`](Referrer::assume) removed is skipped, so an id may be missing. Entries with the
    /// same needs share one context.
    pub fn iter(&self) -> impl Iterator<Item = (EntryId, &Type, &Context)> {
        (self.entries.iter().enumerate()).filter_map(move |(ix, entry)| {
            let (ty, context) = entry.as_ref()?;
            Some((EntryId::new(ix), ty, self.context(*context)))
        })
    }

    /// Returns `true` if some entry needs `Self`: the entry names `Self` (`Self::Item` too), or its
    /// context does.
    ///
    /// An entry of a `pub` item's own `Self` counts, though its copy needs no host
    /// ([`SelfRequirement::Public`]).
    pub fn has_self(&self) -> bool {
        self.iter().any(|(_, _, context)| context.needs_self())
    }

    /// Returns a [`Visitor`] that rewrites a copy of an analyzed item.
    ///
    /// `context` is the [`ContextId`] that an `intern_*` or `enter_*` method returned for the item,
    /// and `projection` the one that crate A gave to
    /// [`repeater_impls()`](Referrer::repeater_impls). Each entry is written as
    /// `projection.type_of(Self, context, entry)` ([`Projection::type_of()`]). See [`Visitor`] for
    /// where it finds the entries. An entry that needs the `Self` of a struct, enum or union that
    /// is not `pub`, or of an impl, needs [`Visitor::with_self()`] where the copy's `Self` is
    /// another type; one of a `pub` item's own `Self` does not ([`SelfRequirement::Public`]).
    ///
    /// The type that replaces an entry has the location of the entry: an error that rustc finds
    /// there points at it.
    ///
    /// Call [`finish()`](Referrer::finish) after visiting. For an impl at a use site, visit the
    /// copy first, then write the arguments of the impl with the [`Substitute`] that
    /// [`complete_args()`](Referrer::complete_args) returns.
    ///
    /// If `type_of()` fails for an entry, the visitor leaves it as written, and rustc reports it.
    ///
    /// # Panics
    ///
    /// If `context` is not a context of this Referrer.
    pub fn visitor<'r, P: Projection + ?Sized>(
        &'r self,
        context: ContextId,
        projection: &'r P,
    ) -> Visitor<'r, P> {
        let visitor = self.visitor_with(context, projection, Pending::of(&self.errors));
        self.record.borrow_mut().visited = true;
        visitor
    }

    /// [`Referrer::visitor()`] without the mark that a visitor was made. It records the keys of
    /// `pending`.
    fn visitor_with<'r, P: Projection + ?Sized>(
        &'r self,
        context: ContextId,
        projection: &'r P,
        pending: Option<Rc<Pending>>,
    ) -> Visitor<'r, P> {
        let found = self.context(context);
        Visitor {
            referrer: self,
            projection,
            failed: Rc::default(),
            nested_self: None,
            pending,
            state: VisitorState {
                shadows: Shadows::default(),
                self_req: found.self_ty.clone(),
                scopes: vec![Scope::of_context(found)],
                outer_generics: false,
                written_self: None,
                item_depth: 0,
                own_self: OwnSelf::Context,
                defaults: Defaults::Plain,
                place: PartPlace::default(),
                signature: None,
            },
        }
    }

    /// Completes the arguments of an impl of the item at `context`. Returns the [`Substitute`] that
    /// writes them into the items of the copy.
    ///
    /// `context` is the [`ContextId`] that an `intern_*` or `enter_*` method returned for the item,
    /// usually a trait (a trait nested in an analyzed item has none: use
    /// [`View::enter_trait()`](crate::View::enter_trait)). `given` are the arguments of the impl
    /// (`'static, u8` in `impl Tr<'static, u8> for W`). `projection` is crate A's, as for
    /// [`visitor()`](Referrer::visitor).
    ///
    /// - Lifetimes go to the lifetime parameters, and the other arguments to the type and const
    ///   parameters, each in the declared order. Bindings (`Item = u8`) are skipped.
    /// - A parameter with no argument takes its default, with the earlier arguments written in. A
    ///   leaked type in a default is what the projection writes, with the host `Self` if it needs
    ///   `Self`. A default that names `Self` stays as written.
    /// - `T::A` in a default is `<V as Trait>::A`, where `Trait` is the one trait bound of `T`
    ///   (inline or in the where clause); without one, `<V>::A` if `V` is one identifier.
    ///
    /// Call [`finish()`](Referrer::finish) after the `Substitute` wrote the impl: it covers the
    /// defaults that the impl takes.
    ///
    /// # Errors
    ///
    /// The error of [`Projection::type_of()`] for a leaked type in a default, or, converted with
    /// `From`, [`DigitProjectionError::MissingArgument`] (no argument of its kind and no default),
    /// [`DigitProjectionError::UnexpectedArgument`] (an argument is left over or does not fit) or
    /// [`DigitProjectionError::AmbiguousAssociatedType`] (`T` does not have exactly one trait bound
    /// for `<V as Trait>::A`).
    ///
    /// # Panics
    ///
    /// If `context` is not a context of this Referrer, or no `intern_*` or `enter_*` method
    /// returned it.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use type_leak::repeater::*;
    /// # use syn::*;
    /// # use syn::visit_mut::VisitMut;
    /// let item: ItemTrait = parse_quote! {
    ///     trait Tr<K, D = Wrap<K>> { fn get(&self, key: K) -> D; }
    /// };
    /// let mut leaker = Leaker::new();
    /// let top_level = leaker.intern_trait(&item);
    /// let referrer = leaker.into_referrer();
    /// let projection = DigitRepeater::new(parse_quote!(::a::__repeater), 17).projection(7);
    ///
    /// // `impl Tr<u8> for Host`: `D` is `Wrap<u8>`, which the copy writes through the Repeater.
    /// let given: Vec<GenericArgument> = vec![parse_quote!(u8)];
    /// let mut substitute = referrer.complete_args(top_level, &given, &projection).unwrap();
    /// let mut sig: Signature = parse_quote!(fn get(&self, key: K) -> D);
    /// substitute.visit_signature_mut(&mut sig);
    /// let key = projection.key(referrer.iter().next().unwrap().0);
    /// let wrap: Type = parse_quote!(<() as ::a::__repeater::Repeater7<(u8,), #key>>::Type);
    /// assert_eq!(sig, parse_quote!(fn get(&self, key: u8) -> #wrap));
    /// ```
    pub fn complete_args<'a, P>(
        &self,
        context: ContextId,
        given: impl IntoIterator<Item = &'a GenericArgument>,
        projection: &P,
    ) -> std::result::Result<Substitute, P::Error>
    where
        P: Projection + ?Sized,
        P::Error: From<DigitProjectionError>,
    {
        let found = self.context(context);
        let declared = found.declared.clone().unwrap_or_else(|| {
            panic!(
                "the context {} has no generics as declared: pass the ContextId that an intern_* \
                 or enter_* method returned for the item",
                context
            )
        });
        // Visit the generics as those of a trait: the leaked types in the defaults and the bounds
        // are written through the Repeater by the names of the parameters, which the Substitute
        // replaces by arguments.
        let mut shell: ItemTrait = parse_quote!(
            trait __TypeLeakDeclared {}
        );
        shell.generics = declared;
        // Inside the copy `Self` is what an impl of the entry needs, whatever the Leaker chose. The
        // visit records nothing: only what the impl takes is written.
        let mut visitor = self.visitor_with(context, projection, None);
        visitor.visit_item_trait_mut(&mut shell);
        if let Some(error) = visitor.failed.take() {
            return Err(error);
        }
        let pending = Pending::of(&self.errors);
        let recording = pending.clone().map(|pending| BoundRecording {
            record: Rc::downgrade(&self.record),
            pending,
        });
        let given: Vec<&GenericArgument> = given.into_iter().collect();
        let substitute = complete_params(&shell.generics, given.iter().copied(), recording)?;
        // The defaults that the impl takes are written as the visit left them.
        let recorder = Recorder::new(pending.as_deref(), &self.record);
        for param in defaulted_params(&shell.generics, given.iter().copied()) {
            recorder.scan(|walker| match param {
                GenericParam::Type(TypeParam {
                    default: Some(ty), ..
                }) => walker.visit_type(ty),
                GenericParam::Const(ConstParam {
                    default: Some(expr),
                    ..
                }) => walker.visit_expr(expr),
                _ => (),
            });
        }
        Ok(substitute)
    }
}

// How a type is looked up: the entries and the parts that it may be.
impl Referrer {
    /// Returns the entry for `ty` that matches: the first of the least cost.
    fn find(
        &self,
        at: Lookup,
        ty: &Type,
        scopes: &[Scope],
        enclosing: &Enclosing,
    ) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for &ix in self.by_tokens.get(&TypeKey::new(ty))? {
            if at.hidden.contains(&ix) {
                continue;
            }
            let (entry_ty, entry) = self.entry(ix);
            if at.no_self && (entry.self_ty.is_some() || type_mentions_self(entry_ty)) {
                continue;
            }
            if let Some(cost) = Self::cost(at, ty, scopes, enclosing, entry) {
                if best.map_or(true, |(better, _)| cost < better) {
                    best = Some((cost, ix));
                }
            }
        }
        Some(best?.1)
    }

    /// Returns `true` if a part is left as written in a signature where the method lifetimes
    /// `unconstrained` are unconstrained ([`SignatureFacts::covers()`], before it knows the copy).
    fn marks_unconstrained(&self, unconstrained: &[Lifetime]) -> bool {
        !unconstrained.is_empty()
            && self.parts.iter().any(|item| match &item.mark {
                Some(SignatureMark::Unconstrained(lifetimes)) => lifetimes
                    .iter()
                    .all(|lifetime| has_lifetime(unconstrained, lifetime)),
                _ => false,
            })
    }

    /// Returns `true` if `ty` has the context `context` at `at`, in `scopes`, as an entry of that
    /// context would be found ([`Referrer::find()`]). A `Self` that means something else here
    /// (`no_self`) is ignored: a part is protected, not replaced.
    fn fits(
        &self,
        context: ContextId,
        ty: &Type,
        at: Lookup,
        scopes: &[Scope],
        enclosing: &Enclosing,
    ) -> bool {
        Self::cost(at, ty, scopes, enclosing, self.context(context)).is_some()
    }

    /// Whether `ty` is copied whole ([`PartItem::whole`]), if it is a part: one with its tokens, in
    /// a predicate as `at` says, with its context in `scopes`, and an `active` anchor
    /// ([`Referrer::anchors()`]) if any.
    fn part_of(
        &self,
        cause: &Syntax,
        ty: &Type,
        at: Lookup,
        scopes: &[Scope],
        enclosing: &Enclosing,
        active: &[usize],
    ) -> Option<bool> {
        let items = self.parts_by_cause.get(cause)?;
        let mut found = None;
        for &ix in items {
            let PartItem {
                context,
                in_predicate,
                within,
                mark,
                whole,
                ..
            } = &self.parts[ix];
            let matches = *in_predicate == at.place.in_predicate
                && (within.is_none() || active.contains(&ix))
                && match (mark, at.signature) {
                    (None, _) => true,
                    // Made by a signature: in the arguments of one that has the same fault.
                    (Some(mark), Some(facts)) => {
                        at.place.in_fn_arg && facts.covers(mark, self.context(*context))
                    }
                    (Some(_), None) => false,
                }
                && self.fits(*context, ty, at, scopes, enclosing);
            if matches {
                found = Some(found.unwrap_or(false) || *whole);
            }
        }
        found
    }

    /// Returns `true` if a part that a signature made has the same tokens as `ty` and the context
    /// that `ty` has in `scopes`, whatever signature it was made for: the Leaker leaked `ty` whole
    /// there, and leaks it here ([`SignatureFacts::inputs_probe()`]).
    fn is_part_of_signature(
        &self,
        ty: &Type,
        at: Lookup,
        scopes: &[Scope],
        enclosing: &Enclosing,
    ) -> bool {
        let items = self.parts_by_cause.get(&Syntax::Type(ty.clone()));
        items.map_or(false, |items| {
            items.iter().any(|&ix| {
                let PartItem {
                    context,
                    in_predicate,
                    mark,
                    ..
                } = &self.parts[ix];
                mark.is_some()
                    && *in_predicate == at.place.in_predicate
                    && self.fits(*context, ty, at, scopes, enclosing)
            })
        })
    }

    /// Pushes onto `active` the parts whose anchor `ty` is, as an entry would be found: they are
    /// left as written inside `ty`, and only there.
    fn anchors(
        &self,
        ty: &Type,
        at: Lookup,
        scopes: &[Scope],
        enclosing: &Enclosing,
        active: &mut Vec<usize>,
    ) {
        if self.parts_by_anchor.is_empty() {
            return;
        }
        let items = match self.parts_by_anchor.get(&Syntax::Type(ty.clone())) {
            Some(items) => items,
            None => return,
        };
        for &ix in items {
            if let Some((_, anchor)) = &self.parts[ix].within {
                if self.fits(*anchor, ty, at, scopes, enclosing) {
                    active.push(ix);
                }
            }
        }
    }

    /// Returns what `Self` is in a nested struct, enum or union of the copy that declares
    /// `requirement`: the [`SelfRequirement::Public`] of the Leaker's item of the same type, so a
    /// copy of the item in a module or a block finds its entries; else `requirement`.
    fn public_self(&self, requirement: &SelfRequirement) -> SelfRequirement {
        let ty = match requirement {
            SelfRequirement::Type(ty) => ty,
            _ => return requirement.clone(),
        };
        let public = SelfRequirement::Public(ty.clone());
        let known =
            (self.contexts.values()).any(|context| context.self_ty.as_ref() == Some(&public));
        if known {
            public
        } else {
            requirement.clone()
        }
    }

    /// Returns the entries that items declared together with the `names` hide.
    fn hidden_by(&self, names: &[Ident]) -> Vec<usize> {
        let mut hidden = Vec::new();
        for (key, entries) in self.by_tokens.iter() {
            let mut mentioned = HashSet::new();
            type_names_with_items(key.ty(), &mut mentioned);
            for &ix in entries {
                let (_, context) = self.entry(ix);
                // A generic of the entry's context is that name wherever the entry is found, and it
                // hides the item of the same name there (the Leaker does the same:
                // `starts_with_generic()`).
                let generic = |name: &String| {
                    (context.generics.params.iter()).any(|param| generic_param_name(param) == *name)
                };
                if (names.iter().map(ident_name))
                    .any(|name| mentioned.contains(&name) && !generic(&name))
                {
                    hidden.push(ix);
                }
            }
        }
        hidden
    }

    /// Returns the cost of `entry` for `ty`, or `None` if it does not match. It is `0` if the
    /// context of `ty` in `scopes` is `entry`'s.
    fn cost(
        at: Lookup,
        ty: &Type,
        scopes: &[Scope],
        enclosing: &Enclosing,
        entry: &Context,
    ) -> Option<usize> {
        let Lookup {
            self_ty,
            nested_type,
            without_self_first,
            without_bounds_first,
            ..
        } = at;
        let first = without_self_first.is_some() || without_bounds_first.is_some();
        if first {
            let mut scopes = scopes.to_vec();
            if let Some(own) = without_bounds_first {
                scopes[own].without_self();
            } else if let Some(own) = without_self_first {
                scopes[own].set_self(None);
            }
            let without_self = Context::of(ty, &scopes, None, false, enclosing);
            if without_self.map_or(false, |context| context == *entry) {
                return Some(0);
            }
        }
        // A bound that has no name here (see `Context::of()`) is in no entry. An entry for any type
        // has the `Self` of a nested struct, enum or union as the implementor, also where its type
        // names it.
        let any = nested_type && matches!(entry.self_ty, Some(SelfRequirement::Any));
        let context = Context::of_as(ty, scopes, self_ty, nested_type, any, enclosing)?;
        let after = usize::from(first);
        if context == *entry {
            Some(after)
        } else if context.is_entry_with_extra_self_predicates(entry) {
            Some(after + 1)
        } else {
            None
        }
    }
}

// The Repeater impls of the entries.
impl Referrer {
    /// Returns the Repeater impl of each entry, for crate A ([`Projection::impl_of()`]): one for
    /// each entry of [`iter()`](Referrer::iter), in that order. An entry that
    /// [`assume()`](Referrer::assume) removed has none.
    ///
    /// Write them next to the analyzed items. Give the projection of the id that crate B gives to
    /// [`visitor()`](Referrer::visitor), through the module as crate A names it (the
    /// [`Repeater`] that wrote it).
    ///
    /// It cannot fail: what an impl cannot have is an error ([`errors()`](Referrer::errors)).
    ///
    /// ```
    /// # use type_leak::*;
    /// # use type_leak::repeater::*;
    /// # use syn::*;
    /// let mut leaker = Leaker::new();
    /// leaker.intern_struct(&parse_quote!(struct S<T>(Wrap<T>);));
    /// let referrer = leaker.into_referrer();
    ///
    /// let projection = DigitRepeater::new(parse_quote!(crate::__repeater), 17).projection(7);
    /// let impls = referrer.repeater_impls(&projection);
    /// let key = projection.key(referrer.iter().next().unwrap().0);
    /// // `Wrap<T>` needs no `Self`: its impl is for `()`.
    /// assert_eq!(impls[0], parse_quote! {
    ///     #[doc(hidden)]
    ///     #[allow(deprecated, unknown_lints, non_local_definitions)]
    ///     impl<T> crate::__repeater::Repeater7<(T,), #key> for () {
    ///         type Type = Wrap<T>;
    ///     }
    /// });
    /// ```
    #[must_use]
    pub fn repeater_impls<P: Projection + ?Sized>(&self, projection: &P) -> Vec<ItemImpl> {
        (self.iter())
            .map(|(id, ty, context)| projection.impl_of(id, ty, context))
            .collect()
    }
}

/// A nested struct, enum, union, trait or impl, which declares its own `Self`.
#[derive(Debug)]
struct Nested {
    /// A struct, an enum or a union (`SelfScope::nested` of the Leaker), not a trait or an impl.
    adt: bool,
    /// What `Self` is in it, as the Leaker has it.
    requirement: SelfRequirement,
    /// The name of the item; an impl has none.
    name: Option<Ident>,
    /// What the closure of `Visitor::with_nested_self()` answered for `requirement`, once asked.
    answer: RefCell<Option<Option<Type>>>,
}

impl Nested {
    fn of_item(ident: &Ident, generics: &Generics) -> Self {
        Self {
            adt: true,
            requirement: SelfRequirement::of_item(ident, generics),
            name: Some(ident.clone()),
            answer: RefCell::default(),
        }
    }

    fn of_trait(ident: &Ident, generics: &Generics) -> Self {
        Self {
            adt: false,
            requirement: SelfRequirement::of_trait(ident, generics),
            name: Some(ident.clone()),
            answer: RefCell::default(),
        }
    }

    fn of_impl(self_ty: &Type) -> Self {
        Self {
            adt: false,
            requirement: SelfRequirement::Type(self_ty.clone()),
            name: None,
            answer: RefCell::default(),
        }
    }

    /// The self type to write for the entries of this item that depend on its own `Self`: what
    /// `nested_self` answers for the requirement (asked once), or `None` without it.
    fn self_ty<N: FnMut(&SelfRequirement) -> Option<Type>>(
        &self,
        nested_self: Option<&RefCell<N>>,
    ) -> Option<Type> {
        let mut answer = self.answer.borrow_mut();
        answer
            .get_or_insert_with(|| nested_self.and_then(|f| (*f.borrow_mut())(&self.requirement)))
            .clone()
    }
}

/// Folds a type, replacing the leaked types in it (see `Visitor::visit_type_mut()`).
struct EntryFolder<'a, 'b, P: Projection + ?Sized, N> {
    referrer: &'a Referrer,
    at: Lookup<'b>,
    scopes: &'a mut Vec<Scope>,
    projection: &'a P,
    /// The host that replaces `Self`, if any.
    self_ty: Option<&'a Type>,
    /// The first failure of `projection`.
    failed: &'a RefCell<Option<P::Error>>,
    /// The nested item that declares the `Self` in force, if the visit is in one.
    nested: Option<&'a Nested>,
    nested_self: Option<&'a RefCell<N>>,
    enclosing: Enclosing,
    /// The parts whose anchor is a type around the one being folded.
    active: Vec<usize>,
    /// Records the syntax that the fold leaves as written, before `Self` in it is replaced.
    recorder: Recorder<'a>,
    /// What the items declared around hide; `at.hidden` is its set.
    shadows: &'b Shadows,
    /// The visitor of the type, which visits the items of its blocks.
    visitor: &'a Visitor<'a, P, N>,
}

impl<'a, 'b, P, N> EntryFolder<'a, 'b, P, N>
where
    P: Projection + ?Sized,
    N: FnMut(&SelfRequirement) -> Option<Type>,
{
    /// Replaces `Self` by the host, if there is one ([`Visitor::with_self()`]).
    fn replace_self(&self) -> Option<ReplaceSelf<'a>> {
        self.self_ty.map(|self_ty| ReplaceSelf { self_ty })
    }

    /// Folds the signature `i` with `fold`, with its binder in scope, and names its elided lifetime
    /// where the copy breaks it: for the host that replaces `Self` before the fold
    /// ([`before_fold()`]), for the entries after it ([`after_fold()`]).
    fn fold_sig<S: FnSig>(&mut self, mut i: S, fold: impl FnOnce(&mut Self, S) -> S) -> S {
        let known = &mut &self.referrer.lifetimeless[..];
        let folding = before_fold(&mut i, self.self_ty, &self.scopes[..], known);
        let depth = self.scopes.len();
        self.scopes.extend(i.binder().map(Scope::binder));
        let mut i = fold(self, i);
        self.scopes.truncate(depth);
        if after_fold(&mut i, folding, &self.scopes[..]) {
            self.recorder.host_broke();
        }
        i
    }

    /// The entry that stands for `ty`, unless `ty` is a part, which is left as written, or
    /// is inside a whole part: nothing in it is looked up.
    fn entry_for(&mut self, ty: &Type, enclosing: &Enclosing) -> Option<usize> {
        if self.at.place.protected {
            return None;
        }
        if !self.referrer.parts_by_cause.is_empty() {
            if let Some(whole) = self.referrer.part_of(
                &Syntax::Type(ty.clone()),
                ty,
                self.at,
                self.scopes,
                enclosing,
                &self.active,
            ) {
                self.at.place.protected = whole;
                return None;
            }
        }
        self.referrer.find(self.at, ty, self.scopes, enclosing)
    }

    /// Returns `true` in the probe of a signature ([`SignatureFacts::inputs_probe()`]) if `ty`,
    /// which is no entry, is a part that a signature made: it is a type leaked whole, replaced.
    fn leaked_in_probe(&self, ty: &Type, enclosing: &Enclosing) -> bool {
        !self.at.place.protected
            && self.at.signature.map_or(false, SignatureFacts::probing)
            && self
                .referrer
                .is_part_of_signature(ty, self.at, self.scopes, enclosing)
    }

    /// The path through the Repeater for the entry `ix`, or `None` if it is left as written: it
    /// fails, which `failed` keeps, or it is for the own type of a nested item that has no self
    /// type to write. The probe of a signature writes `()`, which holds no lifetime.
    fn write(&self, ix: usize, original: &Type) -> Option<Type> {
        let (_, context) = self.referrer.entry(ix);
        let own;
        let given = match (self.nested, &context.self_ty) {
            // The impl of the entry is for the Leaker's item, which the copy's `Self` is not.
            (Some(nested), Some(SelfRequirement::Type(_) | SelfRequirement::Bound(_))) => {
                own = nested.self_ty(self.nested_self)?;
                &own
            }
            _ => match self.self_ty {
                Some(self_ty) => self_ty,
                None => {
                    own = parse_quote!(Self);
                    &own
                }
            },
        };
        if self.at.signature.map_or(false, SignatureFacts::probing) {
            return Some(unit_type());
        }
        let self_ty = entry_host(given, context);
        match self.projection.type_of(&self_ty, context, EntryId::new(ix)) {
            Ok(written) => Some(located_at(written, original)),
            Err(error) => {
                self.failed.borrow_mut().get_or_insert(error);
                None
            }
        }
    }
}

/// The host of an entry of `context`: `host` as given, but a bare trait object gets `+ 'static`
/// where the entry needs `Self: 'a`. `<dyn Tr as ..>` means what the impl's `dyn Tr` does, but
/// `&'a dyn Tr` takes `'a`.
fn entry_host<'t>(host: &'t Type, context: &Context) -> Cow<'t, Type> {
    match context.self_outlives.is_empty() {
        true => Cow::Borrowed(host),
        false => Cow::Owned(with_static_bound(host.clone())),
    }
}

/// Gives the type `written` the location of the type `original` that it replaces, so that an error
/// of rustc at it points at `original`: the first and last token take those of `original`, the
/// others its whole span. Each token keeps its resolution. `written` stays if it cannot parse.
fn located_at(written: Type, original: &Type) -> Type {
    // The spans are of one kind (`proc-macro2` decides once), so `located_at()` cannot panic.
    let tokens = original.to_token_stream();
    let whole = tokens.span();
    let mut trees = tokens.into_iter();
    let first = match trees.next() {
        Some(tree) => tree.span(),
        None => return written,
    };
    let last = trees.last().map_or(first, |tree| tree.span());
    let mut trees: Vec<TokenTree> = located_tokens(written.to_token_stream(), whole)
        .into_iter()
        .collect();
    let n = trees.len();
    for (at, place) in [(0, first), (n.saturating_sub(1), last)] {
        if let Some(tree) = trees.get_mut(at) {
            tree.set_span(tree.span().located_at(place));
        }
    }
    parse2(trees.into_iter().collect()).unwrap_or(written)
}

/// `tokens` with the place of each token (and the delimiters of each group) that of `place`.
fn located_tokens(tokens: TokenStream, place: Span) -> TokenStream {
    tokens
        .into_iter()
        .map(|mut tree| {
            if let TokenTree::Group(group) = &tree {
                let inside = located_tokens(group.stream(), place);
                let mut new = proc_macro2::Group::new(group.delimiter(), inside);
                new.set_span(group.span());
                tree = TokenTree::Group(new);
            }
            tree.set_span(tree.span().located_at(place));
            tree
        })
        .collect()
}

impl<'a, 'b, P, N> Fold for EntryFolder<'a, 'b, P, N>
where
    P: Projection + ?Sized,
    N: FnMut(&SelfRequirement) -> Option<Type>,
{
    fn fold_type(&mut self, ty: Type) -> Type {
        let enclosing = self.enclosing.clone();
        let outer = self.at.place;
        let active = self.active.len();
        let found = self.entry_for(&ty, &enclosing);
        let leaked = found.is_none() && self.leaked_in_probe(&ty, &enclosing);
        if found.is_none() && !leaked {
            self.recorder.ty(&ty);
            self.enclosing = enclosing.components_of(&ty, self.scopes.len());
            // A type that owns the cause of a conflict is the anchor of the part in it.
            if !self.at.place.protected {
                self.referrer
                    .anchors(&ty, self.at, self.scopes, &enclosing, &mut self.active);
            }
            // The bounds of an `impl Trait` argument are predicates of the item.
            if self.at.place.in_fn_arg && matches!(ty, Type::ImplTrait(_)) {
                self.at.place.in_predicate = true;
            }
        }
        let folded = match (found, self.replace_self()) {
            (None, _) if leaked => unit_type(),
            // A failure leaves the entry as written (with the host for `Self`). Nothing in it is
            // recorded, though the copy relies on its paths, and no error lists them: the entry is
            // one that `with_nested_self()` gives no type, or that `Projection::type_of()` refuses.
            (Some(ix), replace) => self.write(ix, &ty).unwrap_or_else(|| match replace {
                Some(mut replace) => replace.fold_type(ty),
                None => ty,
            }),
            (None, None) => syn::fold::fold_type(self, ty),
            (None, Some(replace)) => replace.fold_type_with(self, ty),
        };
        self.at.place = outer;
        self.active.truncate(active);
        self.enclosing = enclosing;
        folded
    }
    fn fold_expr(&mut self, expr: Expr) -> Expr {
        self.recorder.expr(&expr);
        // A type in an expression is not a component of the types around it.
        let enclosing = std::mem::take(&mut self.enclosing);
        let folded = match self.replace_self() {
            Some(replace) => replace.fold_expr_with(self, expr),
            None => syn::fold::fold_expr(self, expr),
        };
        self.enclosing = enclosing;
        folded
    }
    fn fold_macro(&mut self, i: Macro) -> Macro {
        self.recorder.macro_call(&i);
        match self.replace_self() {
            Some(mut replace) => replace.fold_macro(i),
            None => syn::fold::fold_macro(self, i),
        }
    }
    fn fold_type_bare_fn(&mut self, i: TypeBareFn) -> TypeBareFn {
        self.fold_sig(i, syn::fold::fold_type_bare_fn)
    }
    fn fold_trait_bound(&mut self, i: TraitBound) -> TraitBound {
        self.fold_sig(i, syn::fold::fold_trait_bound)
    }
    // The items of a block hide the entries that name them in it (`Visitor::visit_block_mut()`).
    fn fold_block(&mut self, i: Block) -> Block {
        let mut shadows = self.shadows.clone();
        shadows.push(
            self.referrer,
            block_items(&i).flat_map(declared_names).collect(),
        );
        let mut folder = EntryFolder {
            referrer: self.referrer,
            at: Lookup {
                hidden: &shadows.hidden,
                ..self.at
            },
            scopes: &mut *self.scopes,
            projection: self.projection,
            self_ty: self.self_ty,
            failed: self.failed,
            nested: self.nested,
            nested_self: self.nested_self,
            enclosing: self.enclosing.clone(),
            active: self.active.clone(),
            recorder: self.recorder,
            shadows: &shadows,
            visitor: self.visitor,
        };
        syn::fold::fold_block(&mut folder, i)
    }
    // An item of a block has its own generics and `Self`, as in the Leaker: the visitor visits it
    // as a nested item.
    fn fold_item(&mut self, mut i: Item) -> Item {
        let mut visitor = self.visitor.clone();
        visitor.state.scopes = self.scopes.clone();
        visitor.state.shadows = self.shadows.clone();
        visitor.state.place = self.at.place;
        visitor.state.defaults = Defaults::Plain;
        visitor.state.item_depth = visitor.state.item_depth.max(1);
        visitor.visit_item_mut(&mut i);
        i
    }
    // What the fold leaves as written is recorded ([`Recorder`]).
    recording! {fold
        fold_path: Path => path,
        fold_lifetime: Lifetime => lifetime,
        fold_expr_path: ExprPath => expr_path,
        fold_expr_struct: ExprStruct => expr_struct,
        fold_pat: Pat => pat,
        fold_pat_ident: PatIdent => pat_ident,
        fold_pat_struct: PatStruct => pat_struct,
        fold_pat_tuple_struct: PatTupleStruct => pat_tuple_struct,
        fold_type_param_bound: TypeParamBound => bound,
        fold_attribute: Attribute => attribute,
    }
}

/// Rewrites a copy of an analyzed item: each entry becomes what [`Projection::type_of()`] writes
/// for it.
///
/// Get it with [`Referrer::visitor()`], and visit the copy with its `VisitMut` methods. A type is
/// an entry only where its tokens and the generics in scope match the entry and its [`Context`]. So
/// visit the whole item, not a type cut out of it:
///
/// - Declare the generics as the item does, bounds included (`T` in
///   `impl<T: Clone> MyTrait<T> for ..`), or call
///   [`with_outer_generics()`](Visitor::with_outer_generics).
/// - Nest the same items as the item does. A nested struct, enum, union, trait or impl has its own
///   `Self`: the entries that name it need [`with_nested_self()`](Visitor::with_nested_self). In a
///   `mod`, the items are nested items, and `Self` has no meaning.
///
/// It also follows these rules:
///
/// - A part that the Leaker copies as written because of an error ([`ErrorItem`]) stays as written.
/// - An item or import declared in a block, a `mod` or a `File` hides the entries that name it
///   there. The name of a nested struct, enum, union or trait hides no entry inside that item.
/// - A type in a value or a body is an entry only if the Leaker read it
///   ([`Leaker::check_values`](crate::Leaker::check_values),
///   [`Leaker::check_bodies`](crate::Leaker::check_bodies)).
/// - Where the written types add lifetimes to the inputs of a `fn(..)` or `Fn(..)`, its elided
///   output lifetime gets a fresh binder: `for<'__tl_e0> fn(&'__tl_e0 ..) -> &'__tl_e0 u8`. In a
///   method it gets a lifetime of the method (`fn g<'__tl_e0>(..)`).
///
/// It records what the copy leaves as written, for [`Referrer::finish()`]. `P` is the type of the
/// projection, and `N` that of the closure of [`with_nested_self()`](Visitor::with_nested_self).
///
/// ```
/// # use type_leak::*;
/// # use type_leak::repeater::*;
/// # use syn::*;
/// use syn::visit_mut::VisitMut;
/// let mut item: ItemTrait = parse_quote!(trait Tr { fn f(&self) -> Rel<Self>; });
/// let mut leaker = Leaker::new();
/// let top_level = leaker.intern_trait(&item);
/// let referrer = leaker.into_referrer();
/// let projection = DigitRepeater::new(parse_quote!(::a::__repeater), 17).projection(7);
///
/// // Rewrite the whole trait, with the `ContextId` that the Leaker returned for it.
/// referrer.visitor(top_level, &projection).visit_item_trait_mut(&mut item);
/// let key = projection.key(parse_quote!(0));
/// assert_eq!(item, parse_quote! {
///     trait Tr { fn f(&self) -> <Self as ::a::__repeater::Repeater7<(), #key>>::Type; }
/// });
/// ```
#[must_use]
pub struct Visitor<
    'r,
    P: Projection + ?Sized = DigitProjection,
    N = fn(&SelfRequirement) -> Option<Type>,
> {
    referrer: &'r Referrer,
    projection: &'r P,
    /// The first error of `Projection::type_of()`, with the visitors made from this one. The entry
    /// is left as written; `complete_args()` reads it.
    failed: Rc<RefCell<Option<P::Error>>>,
    /// The closure of [`Visitor::with_nested_self()`], if it was called.
    nested_self: Option<Rc<RefCell<N>>>,
    /// The keys to record ([`Pending`]). `None`: record nothing.
    pending: Option<Rc<Pending>>,
    state: VisitorState,
}

/// Where a [`Visitor`] is in the visited syntax; a nested visitor starts from a copy.
#[derive(Clone, Debug)]
struct VisitorState {
    /// What the items declared in the visited syntax hide.
    shadows: Shadows,
    /// What `Self` means here: in the context, or in the nested item that declares it. Each scope
    /// in `scopes` keeps the one in force where it was declared.
    self_req: Option<SelfRequirement>,
    /// The generics in scope, innermost last. The first are those of the context.
    scopes: Vec<Scope>,
    /// See [`Visitor::with_outer_generics()`].
    outer_generics: bool,
    /// What replaces `Self` in the copy ([`Visitor::with_self()`]).
    written_self: Option<Type>,
    /// How many items the visit is in. The outermost item visited is the scope itself (`0`).
    item_depth: usize,
    /// Whose `Self` is in force here.
    own_self: OwnSelf,
    /// While the generics of a scope that this visit declares are visited: how the defaults of
    /// their parameters are looked up (see `Visitor::visit_type_param_mut()`).
    defaults: Defaults,
    /// Where the visited syntax is among the predicates of the item.
    place: PartPlace,
    /// The signature being visited (not its body), for the parts that a signature made.
    signature: Option<Rc<SignatureFacts>>,
}

/// Whose `Self` is in force where a [`Visitor`] is.
#[derive(Clone, Debug)]
enum OwnSelf {
    /// That of the context: the visit is in no nested item that declares its own.
    Context,
    /// That of a nested struct, enum, union, trait or impl. A function, type alias, trait alias,
    /// const or static keeps the `Self` around, as in the Leaker.
    Nested(Rc<Nested>),
    /// None: in a `mod` inside a nested item.
    InMod,
}

/// The entries that the items declared in the visited syntax hide (`Visitor::shadow_items()`).
#[derive(Clone, Debug, Default)]
struct Shadows {
    /// The entries hidden.
    hidden: Rc<Sorted<HashSet<usize>>>,
    /// The names that each container around declares, outermost first: `hidden` is what they hide.
    names: Rc<Vec<Vec<Ident>>>,
}

impl Shadows {
    /// Adds the `names` that the items of a container declare together, and hides the entries
    /// that they hide (`Referrer::hidden_by()`).
    fn push(&mut self, referrer: &Referrer, names: Vec<Ident>) {
        if !names.is_empty() {
            let hidden = referrer.hidden_by(&names);
            if !hidden.is_empty() {
                Rc::make_mut(&mut self.hidden).extend(hidden);
            }
        }
        Rc::make_mut(&mut self.names).push(names);
    }

    /// Drops the innermost container's declaration of `name`, for the visit of the nested item
    /// `name`: its own name hides none of its entries.
    fn unshadow(&mut self, referrer: &Referrer, name: &Ident) {
        let own = ident_name(name);
        let declares = |names: &Vec<Ident>| names.iter().any(|n| ident_name(n) == own);
        if !self.names.last().map_or(false, declares) {
            return;
        }
        let shadows = Rc::make_mut(&mut self.names);
        if let Some(names) = shadows.last_mut() {
            names.retain(|n| ident_name(n) != own);
        }
        let mut hidden = HashSet::new();
        for names in shadows.iter().filter(|names| !names.is_empty()) {
            hidden.extend(referrer.hidden_by(names));
        }
        self.hidden = Rc::new(Sorted(hidden));
    }
}

impl<'r, P: Projection + ?Sized, N> Clone for Visitor<'r, P, N> {
    fn clone(&self) -> Self {
        Self {
            referrer: self.referrer,
            projection: self.projection,
            failed: self.failed.clone(),
            nested_self: self.nested_self.clone(),
            pending: self.pending.clone(),
            state: self.state.clone(),
        }
    }
}

impl<'r, P: Projection + std::fmt::Debug + ?Sized, N> std::fmt::Debug for Visitor<'r, P, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Visitor")
            .field("referrer", &self.referrer)
            .field("projection", &self.projection)
            .field("state", &self.state)
            .finish()
    }
}

impl<'r, P, N> Visitor<'r, P, N>
where
    P: Projection + ?Sized,
    N: FnMut(&SelfRequirement) -> Option<Type>,
{
    /// Takes the generics of the outermost visited item as those of the context, whatever their
    /// bounds.
    ///
    /// Use it if the copy declares the generics of the item with other bounds
    /// (`impl<T: Clone> MyTrait<T> for ..`). The generics of inner items (a method) must still be
    /// declared as the item does.
    pub fn with_outer_generics(mut self) -> Self {
        self.state.outer_generics = true;
        self
    }

    /// Writes `self_ty` for `Self`: in the types of the copy, and as the `self_ty` of
    /// [`Projection::type_of()`] for each entry.
    ///
    /// Use it where `Self` in the copy is not the type that the entries are for
    /// ([`SelfRequirement::Type`]). Parts copied as written get `self_ty` too. Receivers (`&self`),
    /// `Self` in bodies (`Self::new()`) and the own `Self` of a nested item stay (see
    /// [`with_nested_self()`](Visitor::with_nested_self)). The entries of a `pub` item's own `Self`
    /// are written with `()` whatever `self_ty` is ([`SelfRequirement::Public`]); a bound of the
    /// copy that names `Self` still gets `self_ty`.
    ///
    /// `self_ty` is written as given (behind `&` in the copy, a bare `dyn Tr` takes the lifetime of
    /// the reference). For an entry that needs `Self: 'a`, a trait object with no lifetime bound is
    /// written `(dyn Tr + 'static)`, what it means as the self type of an impl; a host whose trait
    /// has its own lifetime bound must be written with it (`dyn Inner<'a> + 'a`).
    pub fn with_self(mut self, self_ty: Type) -> Self {
        self.state.written_self = Some(self_ty);
        self
    }

    /// Gives the self type for the entries that name the own `Self` of a nested item.
    ///
    /// A struct, enum, union, trait or impl nested in the copy has its own `Self`. The Repeater
    /// impl of an entry that names it ([`SelfRequirement::Type`], [`SelfRequirement::Bound`]) is
    /// for the item in crate A, not for the copy's `Self`. For each nested item with such entries,
    /// the visitor calls `self_ty` once with the item's requirement. On `Some(ty)` it writes each
    /// of these entries as `projection.type_of(&ty, ..)`, with `ty` as the host (a trait object
    /// with no lifetime bound gets `+ 'static` for an entry that needs `Self: 'a`). On `None`, or
    /// without this method, they stay as written. An entry for any type ([`SelfRequirement::Any`])
    /// needs no closure: it is always written with `Self`.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use type_leak::repeater::*;
    /// # use syn::*;
    /// # use syn::visit::Visit;
    /// # use syn::visit_mut::VisitMut;
    /// // A struct nested in a scope has its own `Self`.
    /// let nested: Item = parse_quote!(struct N(Wrap<Self>););
    /// let mut leaker = Leaker::new();
    /// let (scope, ()) =
    ///     leaker.enter_generics(&Generics::default(), |view| view.visit_item(&nested));
    /// let referrer = leaker.into_referrer();
    /// let projection = DigitRepeater::new(parse_quote!(::a::__repeater), 17).projection(7);
    ///
    /// // The copy nests it in a module. The impl of `Wrap<Self>` is for crate A's `N`, `::a::N`.
    /// let mut item: ItemMod = parse_quote!(mod m { struct N(Wrap<Self>); });
    /// referrer
    ///     .visitor(scope, &projection)
    ///     .with_nested_self(|requirement| match requirement {
    ///         SelfRequirement::Type(ty) => Some(parse_quote!(::a::#ty)),
    ///         _ => None,
    ///     })
    ///     .visit_item_mod_mut(&mut item);
    /// let wrap = projection.key(parse_quote!(0));
    /// assert_eq!(item, parse_quote! {
    ///     mod m { struct N(<::a::N as ::a::__repeater::Repeater7<(), #wrap>>::Type); }
    /// });
    /// ```
    pub fn with_nested_self<M: FnMut(&SelfRequirement) -> Option<Type>>(
        self,
        self_ty: M,
    ) -> Visitor<'r, P, M> {
        Visitor {
            referrer: self.referrer,
            projection: self.projection,
            failed: self.failed,
            nested_self: Some(Rc::new(RefCell::new(self_ty))),
            pending: self.pending,
            state: self.state,
        }
    }

    /// Hides the entries that the `items` declared together hide (`Referrer::hidden_by()`): their
    /// names are what the Leaker takes for local in the values of a block ([`declared_names()`]).
    fn shadow_items<'a>(&mut self, items: impl IntoIterator<Item = &'a Item>) {
        let names = items.into_iter().flat_map(declared_names).collect();
        self.state.shadows.push(self.referrer, names);
    }

    /// Returns `true` if `cause`, a bound whose trait path conflicts, is a part: it is no type.
    /// `path` stands for it as a type, to give it its context.
    fn is_part_bound(&self, cause: impl FnOnce() -> Syntax, path: &Path) -> bool {
        if self.referrer.parts_by_cause.is_empty() || self.state.place.protected {
            return false;
        }
        self.referrer
            .part_of(
                &cause(),
                &path_type(path),
                self.lookup(),
                &self.state.scopes,
                &Enclosing::default(),
                &[],
            )
            .is_some()
    }

    /// Returns how a type is looked up here.
    fn lookup(&self) -> Lookup<'_> {
        // In a nested item, the entries that name its own `Self` are found: one for any type is
        // written with `Self`, the others for the answer of `with_nested_self()` or as written. In
        // a `mod` inside it `Self` means nothing: no entry that names it is found.
        Lookup {
            self_ty: self.state.self_req.as_ref(),
            no_self: matches!(self.state.own_self, OwnSelf::InMod),
            nested_type: self.nested_type(),
            without_self_first: match self.state.defaults {
                Defaults::OwnTraitDefault(own) => Some(own),
                _ => None,
            },
            without_bounds_first: match self.state.defaults {
                Defaults::OwnDefault(own) => Some(own),
                _ => None,
            },
            hidden: &self.state.shadows.hidden,
            place: self.state.place,
            signature: self.state.signature.as_deref(),
        }
    }

    /// Returns `true` in a nested struct, enum or union.
    fn nested_type(&self) -> bool {
        matches!(&self.state.own_self, OwnSelf::Nested(nested) if nested.adt)
    }

    /// What records the syntax that the visit leaves as written.
    fn recorder(&self) -> Recorder<'_> {
        Recorder::new(self.pending.as_deref(), &self.referrer.record)
    }

    /// Returns what replaces `Self` here ([`Visitor::with_self()`]), unless a nested item declares
    /// its own `Self`.
    fn replaced_self(&self) -> Option<&Type> {
        self.state
            .written_self
            .as_ref()
            .filter(|_| matches!(self.state.own_self, OwnSelf::Context))
    }

    /// Runs `visit`, which visits a part that is left as written: no entry is looked up in it.
    fn protected(&mut self, visit: impl FnOnce(&mut Self)) {
        let outer = std::mem::replace(&mut self.state.place.protected, true);
        visit(self);
        self.state.place.protected = outer;
    }

    fn visit_attrs(&mut self, attrs: &mut [Attribute]) {
        for attr in attrs {
            self.visit_attribute_mut(attr);
        }
    }

    /// `generics` are those of the context, in any order and with the bounds anywhere.
    fn is_context_generics(&self, generics: &Generics) -> bool {
        let canonical = Context::new(generics.clone(), None);
        let canonical = Scope::new(&canonical.generics, None);
        matches!(self.state.scopes.first(), Some(first) if first.same_generics(&canonical))
    }

    /// Visits the attributes and returns a nested visitor with `generics` visited and in scope.
    /// `item`: an item, not an associated one. `declares`: what `Self` is in a struct, an enum, a
    /// union, a trait or an impl, as the Leaker has it; other items keep the `Self` around.
    fn enter(
        &mut self,
        attrs: &mut [Attribute],
        generics: &mut Generics,
        declares: Option<Nested>,
        item: bool,
    ) -> Self {
        self.visit_attrs(attrs);
        let mut visitor = self.clone();
        visitor.state.item_depth += 1;
        // Only a nested item that declares `Self` has one of its own: the Leaker keeps the `Self`
        // around for a function or an alias. The layer of the item is the Leaker's: entries that
        // name its `Self` exist (`AnalyzeVisitor::with_item()`).
        let mut own_trait = false;
        if self.state.item_depth > 0 {
            if let Some(nested) = declares {
                if let Some(name) = &nested.name {
                    visitor.state.shadows.unshadow(visitor.referrer, name);
                }
                own_trait = matches!(nested.requirement, SelfRequirement::Bound(_));
                visitor.state.self_req = Some(if nested.adt {
                    self.referrer.public_self(&nested.requirement)
                } else {
                    nested.requirement.clone()
                });
                visitor.state.own_self = OwnSelf::Nested(Rc::new(nested));
            }
        }
        // Declare before visiting: every parameter is in scope of each other's bounds. The
        // outermost item is the scope itself if it declares the generics of the context as they
        // are, or if `with_outer_generics()` says so: they are not declared again.
        let outermost = item && self.state.item_depth == 0;
        let declared =
            !(outermost && (self.state.outer_generics || self.is_context_generics(generics)));
        if declared {
            let declared_for = visitor.state.self_req.clone();
            visitor
                .state
                .scopes
                .push(Scope::new(generics, declared_for));
        }
        // How the defaults of the generics are looked up: see `Defaults`.
        visitor.state.defaults = if own_trait {
            Defaults::OwnTrait
        } else {
            Defaults::WithoutSelf
        };
        visitor.visit_generics_mut(generics);
        visitor.state.defaults = Defaults::Plain;
        visitor
    }

    /// Returns the inputs of `sig` as the copy writes them, but with each type leaked whole (an
    /// entry, or a part that a signature made: [`SignatureFacts::inputs_probe()`]) replaced by
    /// `()`, which holds no lifetime. No projection is written.
    fn inputs_without_entries(&self, sig: &Signature) -> Vec<FnArg> {
        let mut probe = self.clone();
        // The probe writes nothing of the copy.
        probe.pending = None;
        probe.state.signature = Some(Rc::new(SignatureFacts::inputs_probe()));
        sig.inputs
            .iter()
            .cloned()
            .map(|mut input| {
                probe.visit_fn_arg_mut(&mut input);
                input
            })
            .collect()
    }

    /// Visits the signature and returns the visitor for its body.
    fn enter_signature(
        &mut self,
        attrs: &mut [Attribute],
        sig: &mut Signature,
        item: bool,
    ) -> Self {
        let mut visitor = self.enter(attrs, &mut sig.generics, None, item);
        let mut facts = SignatureFacts::of(sig, &visitor.state.scopes);
        // A part with a mark is left as written where the copy leaves the lifetime unconstrained,
        // not where an input keeps it: that is found out for the signatures that such a part may be
        // in.
        if self.referrer.marks_unconstrained(facts.unconstrained()) {
            let copy = visitor.inputs_without_entries(sig);
            facts = facts.in_copy(&mut SignatureScopes(&visitor.state.scopes), sig, &copy);
        }
        // The elided lifetime that the host or the entries break is named as one of the function.
        let known = &mut &visitor.referrer.lifetimeless[..];
        let mut method = MethodSig { sig, binder: None };
        let scopes = &visitor.state.scopes[..];
        let folding = before_fold(&mut method, visitor.replaced_self(), scopes, known);
        let binder = method.binder;
        let depth = visitor.state.scopes.len();
        visitor
            .state
            .scopes
            .extend(binder.as_ref().map(Scope::binder));
        for input in sig.inputs.iter_mut() {
            visitor.state.signature = Some(Rc::new(facts.for_input(input)));
            visitor.visit_fn_arg_mut(input);
        }
        if let Some(variadic) = &sig.variadic {
            (visitor.recorder()).scan(|c| c.visit_variadic(variadic));
        }
        visitor.state.signature = Some(Rc::new(facts));
        visitor.visit_return_type_mut(&mut sig.output);
        visitor.state.signature = None;
        visitor.state.scopes.truncate(depth);
        let mut method = MethodSig { sig, binder };
        if after_fold(&mut method, folding, &visitor.state.scopes[..]) {
            visitor.recorder().host_broke();
        }
        method.declare();
        visitor
    }
}

impl<'r, P, N> VisitMut for Visitor<'r, P, N>
where
    P: Projection + ?Sized,
    N: FnMut(&SelfRequirement) -> Option<Type>,
{
    fn visit_type_mut(&mut self, i: &mut Type) {
        // The lookup reads the rest of the visitor, so the scopes are lent from outside it.
        let mut scopes = std::mem::take(&mut self.state.scopes);
        let nested = match &self.state.own_self {
            OwnSelf::Nested(nested) => Some(&**nested),
            _ => None,
        };
        *i = EntryFolder {
            referrer: self.referrer,
            at: self.lookup(),
            scopes: &mut scopes,
            projection: self.projection,
            // In a nested item there is no host: `Self` is the item's own.
            self_ty: self.replaced_self(),
            failed: &self.failed,
            nested,
            nested_self: self.nested_self.as_deref(),
            enclosing: Enclosing::default(),
            active: Vec::new(),
            recorder: self.recorder(),
            shadows: &self.state.shadows,
            visitor: self,
        }
        .fold_type(i.clone());
        self.state.scopes = scopes;
    }
    fn visit_fn_arg_mut(&mut self, i: &mut FnArg) {
        // An `impl Trait` in an argument is a generic of the function, whose bounds are predicates
        // of the item (the Leaker's `in_fn_arg`).
        let outer = std::mem::replace(&mut self.state.place.in_fn_arg, true);
        syn::visit_mut::visit_fn_arg_mut(self, i);
        self.state.place.in_fn_arg = outer;
    }
    fn visit_type_param_bound_mut(&mut self, i: &mut TypeParamBound) {
        self.recorder().bound(i);
        // A bound that is not in a type is a predicate of the item (the Leaker's `env_depth`). A
        // type is visited whole by `visit_type_mut()`, so a bound visited here is not in one.
        let outer = std::mem::replace(&mut self.state.place.in_predicate, true);
        syn::visit_mut::visit_type_param_bound_mut(self, i);
        self.state.place.in_predicate = outer;
    }
    fn visit_receiver_mut(&mut self, i: &mut Receiver) {
        if self.replaced_self().is_none() {
            return syn::visit_mut::visit_receiver_mut(self, i);
        }
        // The receiver type stays: rustc does not accept an associated type path there.
        self.visit_attrs(&mut i.attrs);
        self.recorder().scan(|c| c.visit_receiver(i));
    }
    fn visit_predicate_type_mut(&mut self, i: &mut PredicateType) {
        let depth = self.state.scopes.len();
        self.state
            .scopes
            .extend(i.lifetimes.as_ref().map(Scope::binder));
        let outer = std::mem::replace(&mut self.state.place.in_predicate, true);
        syn::visit_mut::visit_predicate_type_mut(self, i);
        self.state.place.in_predicate = outer;
        self.state.scopes.truncate(depth);
        merge_binders(i);
        // What replaced the bounded type (`Self`, an entry) may need parentheses there.
        parenthesize_bounded(&mut i.bounded_ty);
    }
    // What replaced the bounded type of the first predicate (`Self::A`) may need parentheses.
    fn visit_where_clause_mut(&mut self, i: &mut WhereClause) {
        syn::visit_mut::visit_where_clause_mut(self, i);
        parenthesize_leading_qualified_path(i);
    }
    fn visit_trait_bound_mut(&mut self, i: &mut TraitBound) {
        // A bound of the generics is not in a type, which the same rewriting handles. A bound whose
        // trait path the Leaker could not leak is copied as written, with the types in it.
        let part = self.is_part_bound(|| bound_cause(i), &i.path);
        let known = &mut &self.referrer.lifetimeless[..];
        let folding = before_fold(i, self.replaced_self(), &self.state.scopes[..], known);
        let depth = self.state.scopes.len();
        self.state
            .scopes
            .extend(i.lifetimes.as_ref().map(Scope::binder));
        if part {
            self.protected(|visitor| syn::visit_mut::visit_trait_bound_mut(visitor, i));
        } else {
            syn::visit_mut::visit_trait_bound_mut(self, i);
        }
        self.state.scopes.truncate(depth);
        if after_fold(i, folding, &self.state.scopes[..]) {
            self.recorder().host_broke();
        }
    }
    fn visit_type_param_mut(&mut self, i: &mut TypeParam) {
        let defaults = self.state.defaults;
        if matches!(
            defaults,
            Defaults::Plain | Defaults::OwnTraitDefault(_) | Defaults::OwnDefault(_)
        ) {
            return syn::visit_mut::visit_type_param_mut(self, i);
        }
        // The default is looked up apart from the bounds, which keep `self.defaults`.
        let default = i.default.take();
        syn::visit_mut::visit_type_param_mut(self, i);
        i.default = default;
        let default = match &mut i.default {
            Some(default) => default,
            None => return,
        };
        if defaults == Defaults::OwnTrait {
            // An entry of either kind is found, the one without `Self` first (it is what an impl
            // of the trait can use, for `complete_args()`): see `Defaults::OwnTrait`.
            self.state.defaults = Defaults::OwnTraitDefault(self.state.scopes.len() - 1);
            self.visit_type_mut(default);
            self.state.defaults = Defaults::OwnTrait;
        } else {
            // The default is looked up without `Self`: see `Defaults::OwnDefault`.
            let self_req = self.state.self_req.take();
            let own = self.state.scopes.last().cloned();
            if let Some(scope) = self.state.scopes.last_mut() {
                scope.set_self(None);
            }
            self.state.defaults = Defaults::OwnDefault(self.state.scopes.len() - 1);
            self.visit_type_mut(default);
            self.state.defaults = defaults;
            if let (Some(scope), Some(own)) = (self.state.scopes.last_mut(), own) {
                *scope = own;
            }
            self.state.self_req = self_req;
        }
    }
    fn visit_const_param_mut(&mut self, i: &mut ConstParam) {
        // The type of a const parameter cannot be an associated type path, so it stays.
        self.visit_attrs(&mut i.attrs);
        self.recorder().scan(|c| c.visit_type(&i.ty));
        if let Some(expr) = &mut i.default {
            self.visit_expr_mut(expr);
        }
    }
    fn visit_item_struct_mut(&mut self, i: &mut ItemStruct) {
        self.visit_visibility_mut(&mut i.vis);
        let declares = Nested::of_item(&i.ident, &i.generics);
        self.enter(&mut i.attrs, &mut i.generics, Some(declares), true)
            .visit_fields_mut(&mut i.fields);
    }
    fn visit_item_enum_mut(&mut self, i: &mut ItemEnum) {
        self.visit_visibility_mut(&mut i.vis);
        let declares = Nested::of_item(&i.ident, &i.generics);
        let mut visitor = self.enter(&mut i.attrs, &mut i.generics, Some(declares), true);
        for variant in i.variants.iter_mut() {
            visitor.visit_variant_mut(variant);
        }
    }
    fn visit_item_trait_mut(&mut self, i: &mut ItemTrait) {
        self.visit_visibility_mut(&mut i.vis);
        let declares = Nested::of_trait(&i.ident, &i.generics);
        let gats = Gat::of_items(&i.items);
        let depth = self.state.scopes.len();
        let mut visitor = self.enter(&mut i.attrs, &mut i.generics, Some(declares), true);
        // The scope of the trait knows what its generic associated types require, as the Leaker's
        // does. If the trait does not declare its generics (they are those of the context), the
        // scope of the context has them.
        if visitor.state.scopes.len() > depth {
            if let Some(scope) = visitor.state.scopes.last_mut() {
                scope.set_gats(gats);
            }
        }
        for supertrait in i.supertraits.iter_mut() {
            visitor.visit_type_param_bound_mut(supertrait);
        }
        for item in i.items.iter_mut() {
            visitor.visit_trait_item_mut(item);
        }
    }
    fn visit_item_trait_alias_mut(&mut self, i: &mut ItemTraitAlias) {
        self.visit_visibility_mut(&mut i.vis);
        let mut visitor = self.enter(&mut i.attrs, &mut i.generics, None, true);
        for bound in i.bounds.iter_mut() {
            visitor.visit_type_param_bound_mut(bound);
        }
    }
    fn visit_item_union_mut(&mut self, i: &mut ItemUnion) {
        self.visit_visibility_mut(&mut i.vis);
        let declares = Nested::of_item(&i.ident, &i.generics);
        self.enter(&mut i.attrs, &mut i.generics, Some(declares), true)
            .visit_fields_named_mut(&mut i.fields);
    }
    fn visit_item_type_mut(&mut self, i: &mut ItemType) {
        self.visit_visibility_mut(&mut i.vis);
        self.enter(&mut i.attrs, &mut i.generics, None, true)
            .visit_type_mut(&mut i.ty);
    }
    fn visit_signature_mut(&mut self, i: &mut Signature) {
        // The signature is visited on the way; the visitor inside it is not needed.
        let _ = self.enter_signature(&mut [], i, true);
    }
    fn visit_item_impl_mut(&mut self, i: &mut ItemImpl) {
        let declares = Nested::of_impl(&i.self_ty);
        let mut visitor = self.enter(&mut i.attrs, &mut i.generics, Some(declares), true);
        if let Some((_, path, _)) = &mut i.trait_ {
            // Copied as written, with the types in it, as a bound is.
            if visitor.is_part_bound(|| Syntax::Trait(path.clone()), path) {
                visitor.protected(|visitor| visitor.visit_path_mut(path));
            } else {
                visitor.visit_path_mut(path);
            }
        }
        visitor.visit_type_mut(&mut i.self_ty);
        for item in i.items.iter_mut() {
            visitor.visit_impl_item_mut(item);
        }
    }
    fn visit_impl_item_fn_mut(&mut self, i: &mut ImplItemFn) {
        self.visit_visibility_mut(&mut i.vis);
        let mut visitor = self.enter_signature(&mut i.attrs, &mut i.sig, false);
        visitor.visit_block_mut(&mut i.block);
    }
    fn visit_impl_item_type_mut(&mut self, i: &mut ImplItemType) {
        self.visit_visibility_mut(&mut i.vis);
        self.enter(&mut i.attrs, &mut i.generics, None, false)
            .visit_type_mut(&mut i.ty);
    }
    fn visit_item_mod_mut(&mut self, i: &mut ItemMod) {
        self.recorder().item_mod(i);
        self.visit_attrs(&mut i.attrs);
        self.visit_visibility_mut(&mut i.vis);
        if let Some((_, items)) = &mut i.content {
            let mut visitor = self.clone();
            // A module has no generics: it only makes its items nested. `Self` has no meaning in
            // it.
            visitor.state.item_depth += 1;
            visitor.state.self_req = None;
            if let OwnSelf::Nested(_) = visitor.state.own_self {
                visitor.state.own_self = OwnSelf::InMod;
            }
            visitor.shadow_items(items.iter());
            for item in items.iter_mut() {
                visitor.visit_item_mut(item);
            }
        }
    }
    fn visit_item_fn_mut(&mut self, i: &mut ItemFn) {
        self.visit_visibility_mut(&mut i.vis);
        let mut visitor = self.enter_signature(&mut i.attrs, &mut i.sig, true);
        visitor.visit_block_mut(i.block.as_mut());
    }
    fn visit_trait_item_fn_mut(&mut self, i: &mut TraitItemFn) {
        let mut visitor = self.enter_signature(&mut i.attrs, &mut i.sig, false);
        if let Some(block) = &mut i.default {
            visitor.visit_block_mut(block);
        }
    }
    fn visit_trait_item_type_mut(&mut self, i: &mut TraitItemType) {
        let mut visitor = self.enter(&mut i.attrs, &mut i.generics, None, false);
        for bound in i.bounds.iter_mut() {
            visitor.visit_type_param_bound_mut(bound);
        }
        if let Some((_, ty)) = &mut i.default {
            visitor.visit_type_mut(ty);
        }
    }
    fn visit_trait_item_const_mut(&mut self, i: &mut TraitItemConst) {
        let mut visitor = self.enter(&mut i.attrs, &mut i.generics, None, false);
        visitor.visit_type_mut(&mut i.ty);
        if let Some((_, expr)) = &mut i.default {
            visitor.visit_expr_mut(expr);
        }
    }
    // What the visit leaves as written is recorded ([`Recorder`]). A type is recorded by its
    // folder, which knows the entries.
    recording! {visit_mut
        visit_path_mut: Path => path,
        visit_lifetime_mut: Lifetime => lifetime,
        visit_macro_mut: Macro => macro_call,
        visit_expr_mut: Expr => expr,
        visit_expr_path_mut: ExprPath => expr_path,
        visit_expr_struct_mut: ExprStruct => expr_struct,
        visit_pat_mut: Pat => pat,
        visit_pat_ident_mut: PatIdent => pat_ident,
        visit_pat_struct_mut: PatStruct => pat_struct,
        visit_pat_tuple_struct_mut: PatTupleStruct => pat_tuple_struct,
        visit_item_mut: Item => item,
        visit_item_use_mut: ItemUse => item_use,
        visit_item_macro_mut: ItemMacro => item_macro,
        visit_impl_item_mut: ImplItem => impl_item,
        visit_trait_item_mut: TraitItem => trait_item,
        visit_foreign_item_mut: ForeignItem => foreign_item,
        visit_attribute_mut: Attribute => attribute,
    }
    fn visit_file_mut(&mut self, i: &mut File) {
        // The items of a file are declared together, as those of a module.
        let mut visitor = self.clone();
        visitor.shadow_items(i.items.iter());
        syn::visit_mut::visit_file_mut(&mut visitor, i)
    }
    fn visit_block_mut(&mut self, i: &mut Block) {
        let mut visitor = self.clone();
        visitor.shadow_items(block_items(i));
        for stmt in i.stmts.iter_mut() {
            visitor.visit_stmt_mut(stmt);
        }
    }
}

// The serialized form of a Referrer, as its `ToTokens` writes it and its `Parse` reads it:
//
//     referrer    = tag [parts] [removed] [lifetimeless] [count] group .. [errors]
//     tag         = "type-leak-format-N"        (N is `FORMAT_VERSION`)
//     parts       = [ part , .. ]               (only if there is a part)
//     part        = KIND ( CAUSE ) id [whole] [sig ( mark )] [predicate] [in ( Type ) id]
//                                               (with `whole`, `sig` or `in`)
//     mark        = elided | 'x , ..
//     removed     = removed [ N , .. ]          (only if an entry is removed)
//     lifetimeless = no_lifetimes [ PATH , .. ] (only if a rule vouched for one)
//     count       = the number of groups        (only if it is not 1)
//     group       = [# id] [declaration] ( Type , .. )
//     declaration = [< generics > where .. ; | declared < params > where .. ;]
//                   [Self : path ; | Self = Type ; | Self pub = Type [where ..] ; | Self ;]
//                   [Self : 'a + 'b ;]
//                   [type G < 'b > where Self : 'b ; ..]
//     errors      = @ [ { error } .. ]          (only if there is an error)
//     error       = ( SYNTAX ) Reason "message" notes [( tokens ) "help"] [assumptions [..]]
//
// - The groups hold the entries that are left, in the order of their indices: a group is a run of
//   the entries of one context. A context is declared by its first group; its other groups have no
//   declaration: `[# id] ( Type , .. )`. `# id` is written only if `id` is not the one after the
//   group before (the first group is expected to have `0`). A context with no entry has one group,
//   `()`, before the first group of a larger id.
// - `removed [ N , .. ]` lists the indices of the entries that `Referrer::assume()` removed:
//   strictly rising, not empty, each one of the entries (the groups' and the removed). A removed
//   entry is not written and keeps its index, so no `KEY` changes: the entries in the groups take,
//   in order, the indices that are not listed. A context whose entries are all removed is not
//   written, unless it is the top-level context of a scope (`declared`) or the context of a part.
// - `< generics > where .. ;` is the generics of the context in canonical form (sorted, the bounds
//   of a parameter in its own, no defaults). The top-level context of a scope writes
//   `declared < params > where .. ;` instead: the generics of the item as written (order, kinds,
//   defaults, bounds, where clause), with `<` `>` when there are no parameters. The parser computes
//   the canonical form from it, and refuses a declaration with both. The generics as written are
//   part of the identity of the context.
// - `Self pub = Type` is the `Self` of a `pub` struct, enum or union (`SelfRequirement::Public`).
//   Its `where` clause holds the outlives bounds that rustc infers for the type
//   (`Context::implied`), as `T: 'a` and `'b: 'a`, sorted.
// - The `KIND ( CAUSE )` of a part is the kind of its syntax (`type`, `trait` or `unreadable`) and
//   the syntax. Its `id` is that of its context, and after `in ( Type )` that of the context of its
//   anchor. A bracket cannot start a group, so `parts` needs no marker. The count lets other tokens
//   follow the Referrer.
// - A part is written only if a lookup may need it (`PartItem::needed()`): a signature made it, or
//   an entry has the tokens of its type, or of a type in it if it is whole.
// - A part needs `whole`, `sig` or `in`: the parser refuses a type whose head alone conflicts.
// - The errors that remain follow the groups, in the order found. In an error, `notes` is
//   `[ ( tokens ) "note" , .. ]`, even if empty, and `Reason` is the name of a `crate::Reason`
//   variant. An assumption is `resolves ( PATH )`, `is_type ( PATH )`, `projection ( Type )`,
//   `tokens ( .. )` or `no_lifetimes ( PATH )`. The parser refuses any other word in an error.
// - `no_lifetimes [ .. ]` lists the paths that a rule vouched to have no lifetime parameter
//   (`Assumption::NoLifetimes`), without arguments: the visitor names elided lifetimes knowing
//   them.

const FORMAT_TAG_PREFIX: &str = "type-leak-format-";

impl Referrer {
    /// The version of the token form of a [`Referrer`], the tag `"type-leak-format-N"` at its
    /// start. [`Parse`] refuses another version or no tag: the macros of both crates must use a
    /// `type-leak` with the same `FORMAT_VERSION`.
    // Bump when an old serialized Referrer would behave differently: the syntax, what a context
    // holds, how an entry is found, how enclosing lifetimes pass on, which paths are associated
    // type paths. Docs and error texts need no bump. A change that is not serialized needs a bump
    // too if both macros must agree on it: what `DigitProjection::type_of()` writes and the impls
    // of `impl_of()`, the layout of `DigitProjection::key()`, the choice of the trait, and the
    // slots of `DigitRepeater::define()` and `slot_const()`.
    pub const FORMAT_VERSION: u32 = 18;
}

/// Reads a [`Referrer`] that [`ToTokens`] wrote, with its errors; the entries keep their
/// [`EntryId`]s. It leaves the tokens after it (a brace group, say). Fails if the format tag
/// ([`Referrer::FORMAT_VERSION`]) is missing or different, or the tokens are not a valid Referrer.
impl Parse for Referrer {
    fn parse(input: parse::ParseStream) -> Result<Self> {
        read_tag(input)?;
        let (parts, part_contexts) = read_parts(input)?;
        let removed = read_removed(input)?;
        let lifetimeless = read_lifetimeless(input)?;
        let n_groups = if input.peek(LitInt) {
            input.parse::<LitInt>()?.base10_parse::<usize>()?
        } else {
            1
        };
        let mut reader = Reader::default();
        for _ in 0..n_groups {
            reader.group(input)?;
        }
        reader.check(&part_contexts)?;
        let errors = read_errors(input)?;
        // The groups hold the entries that are not removed, which take the indices that are free.
        let total = reader.entries.len() + removed.len();
        if let Some(&(span, ix)) = removed.iter().find(|&&(_, ix)| ix >= total) {
            return Err(Error::new(
                span,
                format!(
                    "the removed entry {} is not one of the {} entries: the groups have {} and \
                     {} are removed",
                    ix,
                    total,
                    reader.entries.len(),
                    removed.len()
                ),
            ));
        }
        let mut removed = removed.into_iter().map(|(_, ix)| ix).peekable();
        let mut live = reader.entries.into_iter();
        let entries: Vec<Option<(ContextId, Type)>> = (0..total)
            .map(|ix| match removed.next_if_eq(&ix) {
                Some(_) => None,
                None => live.next(),
            })
            .collect();
        Ok(Self::new(
            entries,
            reader.contexts,
            parts,
            errors,
            Vec::new(),
            lifetimeless,
        ))
    }
}

/// Reads the errors of `@ [ {error} .. ]` if they follow.
fn read_errors(input: parse::ParseStream) -> Result<Vec<ErrorItem>> {
    let mut errors = Vec::new();
    if input.peek(Token![@]) && input.peek2(token::Bracket) {
        input.parse::<Token![@]>()?;
        let list;
        bracketed!(list in input);
        while !list.is_empty() {
            if !list.peek(token::Brace) {
                return Err(list.error("expected an error `{ .. }` in `@ [ .. ]`"));
            }
            errors.push(list.parse()?);
        }
    }
    Ok(errors)
}

/// Reads `removed [ N , .. ]` if it follows: the indices of the removed entries, each with its
/// span, in strictly rising order.
fn read_removed(input: parse::ParseStream) -> Result<Vec<(Span, usize)>> {
    fn index(input: parse::ParseStream) -> Result<(Span, usize)> {
        Ok((input.span(), input.parse::<EntryId>()?.index()))
    }
    if !read_word(input, "removed")? {
        return Ok(Vec::new());
    }
    let list;
    bracketed!(list in input);
    let removed: Vec<_> = Punctuated::<_, Token![,]>::parse_terminated_with(&list, index)?
        .into_iter()
        .collect();
    if removed.is_empty() {
        return Err(Error::new(
            list.span(),
            "expected the index of a removed entry in `removed [ .. ]`",
        ));
    }
    for pair in removed.windows(2) {
        let ((_, last), (span, ix)) = (pair[0], pair[1]);
        if ix <= last {
            return Err(Error::new(
                span,
                format!(
                    "the removed entries are not in order: {} comes after {}",
                    ix, last
                ),
            ));
        }
    }
    Ok(removed)
}

/// Reads `no_lifetimes [ PATH , .. ]` if it follows: paths without arguments, not empty.
fn read_lifetimeless(input: parse::ParseStream) -> Result<Vec<Path>> {
    if !read_word(input, "no_lifetimes")? {
        return Ok(Vec::new());
    }
    let list;
    bracketed!(list in input);
    let paths = Punctuated::<Path, Token![,]>::parse_terminated_with(&list, Path::parse_mod_style)?;
    if paths.is_empty() {
        return Err(Error::new(
            list.span(),
            "expected a path in `no_lifetimes [ .. ]`",
        ));
    }
    Ok(paths.into_iter().collect())
}

/// Reads the identifier `word` if it is next, and returns whether it was.
fn read_word(input: parse::ParseStream, word: &str) -> Result<bool> {
    let found = (input.cursor().ident()).map_or(false, |(ident, _)| ident == word);
    if found {
        input.call(Ident::parse_any)?;
    }
    Ok(found)
}

/// Reads the format tag, and fails if it is not the one of this version.
fn read_tag(input: parse::ParseStream) -> Result<()> {
    let span = input.span();
    let tag = input.parse::<Option<LitStr>>()?;
    let value = tag.as_ref().map(LitStr::value);
    let expected = format!("{}{}", FORMAT_TAG_PREFIX, Referrer::FORMAT_VERSION);
    if value.as_deref() != Some(expected.as_str()) {
        let found = match &value {
            None => "no format tag".to_string(),
            Some(value) => match value.strip_prefix(FORMAT_TAG_PREFIX) {
                Some(number) if !number.is_empty() => format!("format {}", number),
                _ => format!("an unrecognized tag {:?}", value),
            },
        };
        return Err(Error::new(
            tag.map_or(span, |tag| tag.span()),
            format!(
                "this data was serialized by an incompatible type-leak ({}, expected {}): \
                 the macros which emit and parse it must use the same version of type-leak",
                found,
                Referrer::FORMAT_VERSION
            ),
        ));
    }
    Ok(())
}

/// The contexts that the tokens name, each with its span: they are checked when all the contexts
/// are known.
type ContextRefs = Vec<(Span, ContextId)>;

/// Reads the parts copied as written, if any, and the contexts they name.
fn read_parts(input: parse::ParseStream) -> Result<(Vec<PartItem>, ContextRefs)> {
    let mut parts = Vec::new();
    let mut part_contexts = Vec::new();
    if input.peek(token::Bracket) {
        let list: parse::ParseBuffer<'_>;
        bracketed!(list in input);
        while !list.is_empty() {
            let span = list.span();
            let item: PartItem = list.parse()?;
            part_contexts.push((span, item.context));
            part_contexts.extend(item.within.iter().map(|(_, anchor)| (span, *anchor)));
            parts.push(item);
            if !list.is_empty() {
                list.parse::<Token![,]>()?;
            }
        }
    }
    Ok((parts, part_contexts))
}

/// Reads what a group has before its entries when it declares `context`.
fn read_declaration(input: parse::ParseStream, context: ContextId) -> Result<Context> {
    let has_generics = input.peek(Token![<]) || input.peek(Token![where]);
    let mut generics = Generics::default();
    if has_generics {
        generics = input.parse()?;
        generics.where_clause = input.parse()?;
        input.parse::<Token![;]>()?;
    }
    // The generics as written, in the top-level context of a scope. They give the generics of
    // the context, so a declaration has one of the two forms.
    let declared_span = input.span();
    let mut declared = None;
    if read_word(input, "declared")? {
        if has_generics {
            return Err(Error::new(
                declared_span,
                format!(
                    "the declaration of the context {} has both `< generics >` and \
                     `declared < .. >`: `declared` gives the generics, so write only one",
                    context
                ),
            ));
        }
        if !input.peek(Token![<]) {
            return Err(input.error("expected `<` after `declared`"));
        }
        let mut written: Generics = input.parse()?;
        written.where_clause = input.parse()?;
        input.parse::<Token![;]>()?;
        declared = Some(written);
    }
    // `Self: 'a + 'b ;` is told from `Self: path ;` by the lifetime.
    let mut self_ty = None;
    let mut self_outlives = Vec::new();
    let mut implied = Vec::new();
    while input.peek(Token![Self]) {
        input.parse::<Token![Self]>()?;
        if input.peek(Token![;]) {
            self_ty = Some(SelfRequirement::Any);
        } else if input.parse::<Option<Token![pub]>>()?.is_some() {
            // `Self pub = Type where 'b: 'a, T: 'a ;`: the outlives bounds that rustc infers.
            input.parse::<Token![=]>()?;
            self_ty = Some(SelfRequirement::Public(input.parse()?));
            if let Some(clause) = input.parse::<Option<WhereClause>>()? {
                implied = clause.predicates.into_iter().collect();
            }
        } else if input.parse::<Option<Token![:]>>()?.is_none() {
            input.parse::<Token![=]>()?;
            self_ty = Some(SelfRequirement::Type(input.parse()?));
        } else if input.peek(Lifetime) {
            self_outlives = Punctuated::<Lifetime, Token![+]>::parse_separated_nonempty(input)?
                .into_iter()
                .collect();
        } else {
            self_ty = Some(SelfRequirement::Bound(input.parse()?));
        }
        input.parse::<Token![;]>()?;
    }
    // The associated types of the trait of the scope, with the outlives they require.
    let mut gats = Vec::new();
    let gats_span = input.span();
    while input.peek(Token![type]) {
        gats.push(Gat::parse(input)?);
    }
    if !gats.is_empty() && !matches!(self_ty, Some(SelfRequirement::Bound(_))) {
        return Err(Error::new(
            gats_span,
            "the associated types of a trait need `Self: Trait ;` before them",
        ));
    }
    // As the Leaker makes it: `Context::new()` gives the canonical generics.
    let mut found = match declared {
        Some(declared) => Context::new(declared.clone(), self_ty).with_declared(declared),
        None => Context::new(generics, self_ty),
    };
    found.implied = implied;
    Ok(found.with_self_outlives(self_outlives).with_gats(gats))
}

/// What the parser has read of the groups.
#[derive(Default)]
struct Reader {
    /// The entries read, each with the id of its context.
    entries: Vec<(ContextId, Type)>,
    /// The contexts read.
    contexts: BTreeMap<ContextId, Context>,
    /// The id of a group that writes no `#`.
    next: usize,
}

impl Reader {
    /// Reads a group: `[# id] [declaration] ( Type , .. )`.
    fn group(&mut self, input: parse::ParseStream) -> Result<()> {
        let span = input.span();
        let context = if input.parse::<Option<Token![#]>>()?.is_some() {
            input.parse()?
        } else {
            ContextId::new(self.next)
        };
        self.next = context
            .index()
            .checked_add(1)
            .ok_or_else(|| Error::new(span, "the id of the context is too large"))?;
        if self.contexts.contains_key(&context) {
            // Another group of a declared context: the entries only.
            if !input.peek(token::Paren) {
                return Err(Error::new(
                    input.span(),
                    format!(
                        "the context {} is declared already: expected its entries `( .. )`",
                        context
                    ),
                ));
            }
            return self.read_entries(input, context);
        }
        let declared = read_declaration(input, context)?;
        self.contexts.insert(context, declared);
        self.read_entries(input, context)
    }

    /// Reads the entries `( Type , .. )` of a group of `context`. Fails if `context` has a const
    /// parameter whose type has no slot: the Leaker gives such a context no entry, and its impl
    /// could not be written.
    fn read_entries(&mut self, input: parse::ParseStream, context: ContextId) -> Result<()> {
        let content: parse::ParseBuffer<'_>;
        parenthesized!(content in input);
        if !content.is_empty() {
            let declared = &self.contexts[&context];
            if let Some(param) = declared.consts_without_slot().next() {
                return Err(Error::new(
                    content.span(),
                    format!(
                        "the context {} has entries, but its const parameter `{}` has a type \
                         without a slot: the Leaker gives such a context no entry",
                        context,
                        tidy(&quote!(#param))
                    ),
                ));
            }
        }
        // Types, separated by commas.
        while !content.is_empty() {
            self.entries.push((context, content.parse::<Type>()?));
            if !content.is_empty() {
                content.parse::<Token![,]>()?;
            }
        }
        Ok(())
    }

    /// Checks what refers to a context, now that all the contexts are known: the contexts of the
    /// parts.
    fn check(&self, part_contexts: &[(Span, ContextId)]) -> Result<()> {
        for (span, context) in part_contexts {
            if !self.contexts.contains_key(context) {
                return Err(Error::new(
                    *span,
                    format!(
                        "the context {} of a part is not one of the contexts",
                        context
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Reads a part written by its [`ToTokens`] implementation.
impl Parse for PartItem {
    fn parse(input: parse::ParseStream) -> Result<Self> {
        let span = input.span();
        let kind = input.call(Ident::parse_any)?;
        let cause;
        parenthesized!(cause in input);
        let part = Syntax::parse(&kind, &cause)?;
        let context = input.parse()?;
        // The words, each at most once and in this order.
        let whole = read_word(input, "whole")?;
        let mut mark = None;
        if read_word(input, "sig")? {
            let content;
            parenthesized!(content in input);
            mark = Some(content.parse()?);
        }
        let in_predicate = read_word(input, "predicate")?;
        // The anchor: the type that owns the cause of the conflict, in its context.
        let mut within = None;
        if input.parse::<Option<Token![in]>>()?.is_some() {
            let anchor;
            parenthesized!(anchor in input);
            within = Some((anchor.parse()?, input.parse()?));
        }
        if let Some(word) = input.parse::<Option<Ident>>()? {
            return Err(Error::new(
                word.span(),
                format!(
                    "unexpected `{}`: the words of a part are `whole`, `sig (..)`, `predicate` \
                     and `in (..)`, each at most once and in this order",
                    word
                ),
            ));
        }
        // A type whose head alone conflicts is no part: no entry has its tokens and context.
        if !whole && mark.is_none() && within.is_none() {
            return Err(Error::new(
                span,
                "a part needs `whole`, `sig (..)` or `in (..)`",
            ));
        }
        Ok(PartItem {
            part,
            whole,
            context,
            in_predicate,
            within,
            mark,
        })
    }
}

/// Writes the part as tokens, to be read back by its [`Parse`] implementation.
impl ToTokens for PartItem {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let PartItem {
            part,
            whole,
            context,
            in_predicate,
            within,
            mark,
        } = self;
        let kind = Ident::new(part.kind(), Span::call_site());
        tokens.extend(quote! {
            #kind (#part) #context
            #(if *whole) { whole }
            #(if let Some(mark) = mark) { sig (#mark) }
            #(if *in_predicate) { predicate }
            #(if let Some((anchor, anchor_context)) = within) {
                in (#anchor) #anchor_context
            }
        });
    }
}

/// Reads `elided`, or lifetimes separated by commas, with none twice.
impl Parse for SignatureMark {
    fn parse(input: parse::ParseStream) -> Result<Self> {
        if input.peek(Ident) {
            let word: Ident = input.parse()?;
            if word != "elided" || !input.is_empty() {
                return Err(Error::new(word.span(), "expected `elided` or lifetimes"));
            }
            return Ok(Self::Elided);
        }
        let mut lifetimes: Vec<Lifetime> = Vec::new();
        loop {
            let lifetime: Lifetime = input.parse()?;
            if has_lifetime(&lifetimes, &lifetime) {
                return Err(Error::new(lifetime.span(), "the lifetime is written twice"));
            }
            lifetimes.push(lifetime);
            if input.is_empty() {
                return Ok(Self::Unconstrained(lifetimes));
            }
            input.parse::<Token![,]>()?;
        }
    }
}

impl ToTokens for SignatureMark {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Elided => tokens.extend(quote!(elided)),
            Self::Unconstrained(lifetimes) => {
                tokens.extend(quote!(#(for lifetime in lifetimes), { #lifetime }))
            }
        }
    }
}

/// Writes the [`Referrer`] as tokens, with its errors, for [`Parse`].
///
/// The tokens start with the format tag ([`Referrer::FORMAT_VERSION`]). Do not depend on the
/// rest: it may change in another version.
impl ToTokens for Referrer {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        // The grammar is above, at `FORMAT_TAG_PREFIX`.
        let groups = self.groups();
        let tag = format!("{}{}", FORMAT_TAG_PREFIX, Self::FORMAT_VERSION);
        let n_groups = groups.len();
        let removed: Vec<Literal> = (0..self.entries.len())
            .filter(|&ix| self.entries[ix].is_none())
            .map(Literal::usize_unsuffixed)
            .collect();
        tokens.extend(quote! {
            #tag
            #(if !self.parts.is_empty()) { [#(for item in &self.parts), { #item }] }
            #(if !removed.is_empty()) { removed [#(for ix in &removed), { #ix }] }
            #(if !self.lifetimeless.is_empty()) {
                no_lifetimes [#(for path in &self.lifetimeless), { #path }]
            }
            // The group count lets other tokens follow the Referrer.
            #(if n_groups > 1) { #{Literal::usize_unsuffixed(n_groups)} }
        });
        let mut next = 0;
        let mut declared = HashSet::new();
        for (context, run) in groups {
            tokens.extend(quote! {
                // `#` cannot be written in `quote!`, where it interpolates.
                #(if context.index() != next) { #{Punct::new('#', Spacing::Alone)} #context }
            });
            if declared.insert(context) {
                self.write_declaration(context, tokens);
            }
            tokens.extend(quote! {
                (#(for ix in run), { #{self.entry(ix).0} })
            });
            next = context.index() + 1;
        }
        if !self.errors.is_empty() {
            tokens.extend(quote! {
                @ [#(for error in &self.errors) { #error }]
            });
        }
    }
}

impl Referrer {
    /// Returns the groups to write, each with its context and the entries it holds (not the
    /// removed ones): the runs of the entries of one context, and, for each context with no entry,
    /// a group with none, before the first group of a larger id.
    fn groups(&self) -> Vec<(ContextId, Vec<usize>)> {
        let mut runs: Vec<(ContextId, Vec<usize>)> = Vec::new();
        for (ix, entry) in self.entries.iter().enumerate() {
            if let Some((_, context)) = entry {
                match runs.last_mut() {
                    Some((last, run)) if last == context => run.push(ix),
                    _ => runs.push((*context, vec![ix])),
                }
            }
        }
        let used: HashSet<ContextId> = runs.iter().map(|(context, _)| *context).collect();
        let mut empty = self
            .contexts
            .keys()
            .copied()
            .filter(|context| !used.contains(context))
            .peekable();
        let mut groups = Vec::new();
        for (context, run) in runs {
            while let Some(skipped) = empty.next_if(|skipped| *skipped < context) {
                groups.push((skipped, Vec::new()));
            }
            groups.push((context, run));
        }
        groups.extend(empty.map(|context| (context, Vec::new())));
        groups
    }

    /// Writes what a group has before its entries when it declares `context`.
    fn write_declaration(&self, context: ContextId, tokens: &mut TokenStream) {
        let found = self.context(context);
        let (generics, outlives) = (&found.generics, &found.self_outlives);
        match &found.declared {
            // The parser computes the generics of the context from them.
            Some(declared) => {
                let (params, where_clause) = (&declared.params, &declared.where_clause);
                tokens.extend(quote!(declared < #params > #where_clause ;));
            }
            None => tokens.extend(quote! {
                #(if !generics.params.is_empty() || generics.where_clause.is_some()) {
                    #generics #{&generics.where_clause} ;
                }
            }),
        }
        match &found.self_ty {
            None => (),
            Some(SelfRequirement::Bound(path)) => tokens.extend(quote!(Self : #path ;)),
            Some(SelfRequirement::Type(ty)) => tokens.extend(quote!(Self = #ty ;)),
            Some(SelfRequirement::Public(ty)) => {
                let implied = &found.implied;
                tokens.extend(quote! {
                    Self pub = #ty #(if !implied.is_empty()) { where #(#implied),* } ;
                })
            }
            Some(SelfRequirement::Any) => tokens.extend(quote!(Self ;)),
        }
        if !outlives.is_empty() {
            tokens.extend(quote!(Self : #(for lifetime in outlives)+ { #lifetime } ;));
        }
        for gat in &found.gats {
            tokens.extend(quote!(#gat));
        }
    }
}
