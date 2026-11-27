//! The [`Referrer`], which rewrites copies of the analyzed items.

use crate::analysis::{Anchoring, PartItem, SignatureFacts, SignatureMark};
use crate::analyze::{
    attribute_paths, is_binding, read_macro_tokens, use_tree_roots, MacroArguments,
};
use crate::context::{Context, ContextId, Enclosing, Gat, Scope, SelfRequirement};
use crate::elided::{after_fold, before_fold, FnSig};
use crate::encode::{
    complete_params, defaulted_params, encode_self_outlives, EncodeError, Substitute,
};
use crate::error::{ErrorItem, Key, Syntax};
use crate::fastpath::vouched_entry;
use crate::graph::TypeKey;
#[cfg(doc)]
use crate::repeater::repeater_definition;
use crate::repeater::{check_repeater_path, is_call, located_at, Projection, RepeaterImpl};
use crate::result::{filter, Allow, Answers, ReferrerError};
use crate::util::{
    bound_cause, declared_names, generic_param_name, has_lifetime, ident_name, mentions_idents,
    parenthesize_bounded, parenthesize_leading_qualified_path, path_type, same_name, tidy,
    trait_head, type_mentions_self, ReplaceSelf, Sorted,
};
use proc_macro2::{Literal, Punct, Spacing, Span, TokenStream};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::{Rc, Weak};
use syn::ext::IdentExt;
use syn::fold::Fold;
use syn::parse::Parse;
use syn::punctuated::Punctuated;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, quote_spanned, ToTokens};

/// What a [`Leaker`](crate::Leaker) found: the leaked types, each with its [`Context`], and the
/// errors that remain.
///
/// [`Leaker::into_referrer()`](crate::Leaker::into_referrer) returns it.
///
/// - Crate A writes one Repeater impl for each entry
///   ([`repeater_impls()`](Referrer::repeater_impls)).
/// - Crate B rewrites its copy of the item with [`visitor()`](Referrer::visitor): each entry
///   becomes a call of the projection macro of crate A
///   ([`Projection::of()`](crate::Projection::of)).
/// - [`assume()`](Referrer::assume) drops the errors that a rule vouches for, and removes the
///   entries that it vouches for (the copy writes them as written), and
///   [`finish()`](Referrer::finish) reports the other errors that the copy writes
///   ([`errors()`](Referrer::errors)). Call it after visiting: if a visited copy writes an error
///   and `finish()` is never called, dropping the Referrer panics.
///
/// The macro of crate A passes the Referrer, with its errors, and the [`ContextId`] of the item to
/// the macro of crate B as tokens ([`ToTokens`], [`Parse`]). Both macros must use the same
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
/// // Crate A writes the Referrer into the input of the macro of crate B, which reads it back.
/// let tokens = referrer.to_token_stream();
/// assert_eq!(parse2::<Referrer>(tokens).unwrap(), referrer);
/// ```
#[derive(Clone)]
pub struct Referrer {
    /// The type of each entry and the id of its context (a key of `contexts`), by index. `None`: the
    /// entry is removed ([`Referrer::assume()`]), and keeps its index.
    entries: Vec<Option<(Type, ContextId)>>,
    /// Every context, by id.
    contexts: BTreeMap<ContextId, Context>,
    /// The indices of the entries, keyed by tokens as in the Leaker, so a type in an invisible
    /// group is found too.
    by_tokens: Sorted<HashMap<TypeKey, Vec<usize>>>,
    /// The types and bounds copied as written ([`PartItem`]): each is whole, or has an anchor, a
    /// mark or the place `self_type`. Serialized after the format tag.
    parts: Vec<PartItem>,
    /// The indices in `parts`, by the part.
    parts_by_cause: Sorted<HashMap<Syntax, Vec<usize>>>,
    /// The indices in `parts` of the parts with an anchor (`within`), by the anchor, as a
    /// `Syntax::Type`.
    parts_by_anchor: Sorted<HashMap<Syntax, Vec<usize>>>,
    /// The errors that remain, in the order found. Serialized after the groups.
    pub(crate) errors: Vec<ErrorItem>,
    /// The primitive names that the copy writes as written, for [`Referrer::assertions()`]: those
    /// that the Leaker met, and those in the entries that [`Referrer::assume()`] removed, the first
    /// of each name. Not serialized, not compared, not printed.
    primitives: Vec<Ident>,
    /// What the visitors of this Referrer and of its clones recorded, shared by the clones. Not
    /// serialized, not compared, not printed.
    record: Rc<RefCell<Record>>,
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
            .finish()
    }
}

/// Panics if a visitor of the Referrer, or of a clone, recorded that the copy writes a remaining
/// error, and nobody called [`Referrer::finish()`] after that: the copy may rely on a path that no
/// rule vouched for. Only the last clone checks, and not while the thread panics.
impl Drop for Referrer {
    fn drop(&mut self) {
        if std::thread::panicking() || Rc::strong_count(&self.record) > 1 {
            return;
        }
        let record = match self.record.try_borrow() {
            Ok(record) => record,
            Err(_) => return,
        };
        if record.visited.is_none() {
            return;
        }
        // A `finish()` covers what was recorded before it, not a later visit.
        let since = record.finished.unwrap_or(0);
        if let Some(error) = (self.errors.iter()).find(|error| record.wrote_since(error, since)) {
            panic!(
                "type-leak: the copy writes `{}`, which no rule vouched for, and \
                 `Referrer::finish()` was not called: call it after visiting and emit its errors",
                tidy(&error.syntax)
            );
        }
    }
}

/// What the visitors of a Referrer and of its clones record ([`Referrer::finish()`]). A clock
/// dates each visitor made and each key met, so that the drop guard tells what a `finish()` saw.
#[derive(Default)]
pub(crate) struct Record {
    /// The number of events so far: visitors made and keys met.
    clock: u64,
    /// When the last visitor of [`Referrer::visitor()`] was made, if one was. That of
    /// `complete_args()` does not count.
    visited: Option<u64>,
    /// The keys that the visitors look for: those of the assumptions of the remaining errors of
    /// their Referrers, when each was made ([`Assumption::key()`](crate::Assumption)).
    watched: HashSet<Key>,
    /// The keys of the assumptions of the remaining errors that a visit met where it left the
    /// syntax as written, each with when it was last met.
    seen: HashMap<Key, u64>,
    /// When [`Referrer::finish()`] was last called, on the Referrer or a clone.
    finished: Option<u64>,
}

impl Record {
    /// Advances the clock, and returns the time of the new event.
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Returns `true` if the copy counts as writing `error` through what happened after the time
    /// `since` (`0`: ever): a visit met one of its assumptions, or a visitor was made and the error
    /// has no assumption, or one that no visitor looked for (a clone visited after `assume()`
    /// dropped it).
    fn wrote_since(&self, error: &ErrorItem, since: u64) -> bool {
        let visited = self.visited.map_or(false, |at| at > since);
        if error.assumptions.is_empty() {
            return visited;
        }
        error.assumptions.iter().any(|assumption| {
            let key = assumption.key();
            self.seen.get(&key).map_or(false, |&at| at > since)
                || (visited && !self.watched.contains(&key))
        })
    }
}

/// Two Referrers are equal if they have the same entries, contexts, parts copied as written and
/// errors.
impl PartialEq for Referrer {
    fn eq(&self, other: &Self) -> bool {
        // The maps are made from the entries and the parts (`Referrer::new()`): not compared.
        let Self {
            entries,
            contexts,
            parts,
            errors,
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
}

impl Pending {
    /// The keys of the assumptions of `errors`, or `None` if they have none: a visit then records
    /// nothing.
    fn of(errors: &[ErrorItem]) -> Option<Rc<Pending>> {
        let keys: HashSet<Key> = (errors.iter())
            .flat_map(|error| error.assumptions.iter().map(|assumption| assumption.key()))
            .collect();
        if keys.is_empty() {
            return None;
        }
        let paths = keys.iter().any(|key| matches!(key, Key::Path(_)));
        let tokens = keys.iter().any(|key| matches!(key, Key::Tokens(_)));
        Some(Rc::new(Pending {
            keys,
            paths,
            tokens,
        }))
    }
}

/// Records each key of [`Pending`] that a visit meets in the syntax that it leaves as written,
/// into the record of the Referrer. One method for each kind of syntax: the visitor, its folder
/// and [`Collector`] call them, so all three read syntax the same way, as the Leaker does (its
/// readers of macros, attributes, `use` items and patterns are shared).
#[derive(Clone, Copy)]
struct Recorder<'a> {
    /// `None`: nothing to look for (no error has an assumption, or the visit is a probe).
    pending: Option<&'a Pending>,
    record: &'a RefCell<Record>,
}

impl<'a> Recorder<'a> {
    fn insert(&self, pending: &Pending, key: Key) {
        if pending.keys.contains(&key) {
            let mut record = self.record.borrow_mut();
            let at = record.tick();
            record.seen.insert(key, at);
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

    /// A path of one name: a name in a pattern, or that a format string captures.
    fn name(&self, ident: &Ident) {
        if let Some(pending) = self.pending.filter(|pending| pending.paths) {
            self.insert(pending, Key::of_name(ident));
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

    /// A macro in item position, as a whole.
    fn item_macro(&self, item: &ItemMacro) {
        self.tokens(|| item.to_token_stream());
    }

    /// A module, as `mod name`.
    fn item_mod(&self, item: &ItemMod) {
        let ident = &item.ident;
        self.tokens(|| quote!(mod #ident));
    }

    /// The path of a macro and what its arguments hold, read as the Leaker reads them in a value
    /// ([`read_macro_tokens()`]), before `Self` in them is replaced. The Leaker reads `std::cfg!`
    /// as the library's only if its rule allows `std`, which the visitor does not know: it reads
    /// the arguments both ways.
    fn macro_call(&self, mac: &Macro) {
        if self.pending.is_none() {
            return;
        }
        self.path(&mac.path);
        let mut collector = Collector {
            recorder: *self,
            skip_calls: false,
        };
        read_macro_tokens(mac, false, &mut collector);
        read_macro_tokens(mac, true, &mut collector);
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

    /// Records what `visit` visits with a [`Collector`]: syntax that the visitor leaves as written
    /// without visiting it (a receiver, the type of a const parameter).
    fn scan(&self, visit: impl FnOnce(&mut Collector<'a>)) {
        if self.pending.is_some() {
            visit(&mut Collector {
                recorder: *self,
                skip_calls: false,
            });
        }
    }

    /// Like [`Recorder::scan()`], for syntax that a visitor wrote: its projection calls are no
    /// syntax of the item.
    fn scan_written(&self, visit: impl FnOnce(&mut Collector<'a>)) {
        if self.pending.is_some() {
            visit(&mut Collector {
                recorder: *self,
                skip_calls: true,
            });
        }
    }
}

/// Records what a node holds with a [`Recorder`], as if a visitor left all of it as written.
struct Collector<'a> {
    recorder: Recorder<'a>,
    /// Skip the calls of a projection macro: a visitor wrote them.
    skip_calls: bool,
}

impl<'ast> Visit<'ast> for Collector<'_> {
    fn visit_path(&mut self, i: &'ast Path) {
        self.recorder.path(i);
        syn::visit::visit_path(self, i)
    }
    fn visit_type(&mut self, i: &'ast Type) {
        if let Type::Macro(TypeMacro { mac }) = i {
            if self.skip_calls && is_call(mac) {
                return;
            }
        }
        self.recorder.ty(i);
        syn::visit::visit_type(self, i)
    }
    fn visit_expr(&mut self, i: &'ast Expr) {
        self.recorder.expr(i);
        syn::visit::visit_expr(self, i)
    }
    fn visit_expr_path(&mut self, i: &'ast ExprPath) {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::visit::visit_expr_path(self, i)
    }
    fn visit_expr_struct(&mut self, i: &'ast ExprStruct) {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::visit::visit_expr_struct(self, i)
    }
    fn visit_pat(&mut self, i: &'ast Pat) {
        self.recorder.pat(i);
        syn::visit::visit_pat(self, i)
    }
    fn visit_pat_ident(&mut self, i: &'ast PatIdent) {
        self.recorder.pat_ident(i);
        syn::visit::visit_pat_ident(self, i)
    }
    fn visit_pat_struct(&mut self, i: &'ast PatStruct) {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::visit::visit_pat_struct(self, i)
    }
    fn visit_pat_tuple_struct(&mut self, i: &'ast PatTupleStruct) {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::visit::visit_pat_tuple_struct(self, i)
    }
    fn visit_type_param_bound(&mut self, i: &'ast TypeParamBound) {
        self.recorder.bound(i);
        syn::visit::visit_type_param_bound(self, i)
    }
    fn visit_item(&mut self, i: &'ast Item) {
        self.recorder.item(i);
        syn::visit::visit_item(self, i)
    }
    fn visit_item_use(&mut self, i: &'ast ItemUse) {
        self.recorder.item_use(i);
        syn::visit::visit_item_use(self, i)
    }
    fn visit_item_macro(&mut self, i: &'ast ItemMacro) {
        self.recorder.item_macro(i);
        syn::visit::visit_item_macro(self, i)
    }
    fn visit_item_mod(&mut self, i: &'ast ItemMod) {
        self.recorder.item_mod(i);
        syn::visit::visit_item_mod(self, i)
    }
    fn visit_impl_item(&mut self, i: &'ast ImplItem) {
        if let ImplItem::Verbatim(tokens) = i {
            self.recorder.tokens(|| tokens.clone());
        }
        syn::visit::visit_impl_item(self, i)
    }
    fn visit_trait_item(&mut self, i: &'ast TraitItem) {
        if let TraitItem::Verbatim(tokens) = i {
            self.recorder.tokens(|| tokens.clone());
        }
        syn::visit::visit_trait_item(self, i)
    }
    fn visit_foreign_item(&mut self, i: &'ast ForeignItem) {
        if let ForeignItem::Verbatim(tokens) = i {
            self.recorder.tokens(|| tokens.clone());
        }
        syn::visit::visit_foreign_item(self, i)
    }
    fn visit_macro(&mut self, i: &'ast Macro) {
        if self.skip_calls && is_call(i) {
            return;
        }
        self.recorder.macro_call(i);
        syn::visit::visit_macro(self, i)
    }
    fn visit_lifetime(&mut self, i: &'ast Lifetime) {
        self.recorder.lifetime(i);
        syn::visit::visit_lifetime(self, i)
    }
    fn visit_attribute(&mut self, i: &'ast Attribute) {
        self.recorder.attribute(i);
        syn::visit::visit_attribute(self, i)
    }
}

/// The arguments of a macro, which the visitor leaves as written.
impl MacroArguments for Collector<'_> {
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
        self.recorder.name(name)
    }
    fn unreadable(&mut self, call: TokenStream) {
        self.recorder.tokens(|| call)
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
            let recorder = Recorder {
                pending: Some(&self.pending),
                record: &record,
            };
            recorder.scan_written(|collector| collector.visit_path(bound));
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
/// [`Referrer::iter()`] and [`RepeaterImpl::entry`](crate::RepeaterImpl::entry) give it.
/// [`Projection::key()`](crate::Projection::key) and [`Projection::of()`](crate::Projection::of)
/// take it. Only `Parse` makes one from a number.
///
/// `ToTokens` writes `3usize`, so `P<#ix>` is `P<3usize>`. `Parse` reads `3` or `3usize`.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// use quote::ToTokens;
///
/// // A macro gets an `EntryId` from `Referrer::iter()`; `Parse` makes one too.
/// let ix: EntryId = parse_quote!(1);
/// assert_eq!(ix.index(), 1);
/// assert_eq!(ix.to_token_stream().to_string(), "1usize");
/// assert_eq!(parse_str::<EntryId>("1usize").unwrap(), ix);
/// ```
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
    /// Without `Self` in the item's own scope (the scopes around keep theirs), as the Leaker
    /// analyzes a default. A nested struct, enum or union also drops its bounds that name its
    /// `Self`: its copy cannot write `Self` in a default (E0735).
    WithoutSelf,
    /// The generics of a trait nested in the visited syntax: the Leaker analyzed a default without
    /// `Self`, or with the trait's `Self` if it names it (`Rhs = Self`).
    OwnTrait,
    /// Visiting a default of `OwnTrait`: the entry analyzed without `Self` first, else the one of
    /// the trait's `Self`.
    OwnTraitDefault,
}

/// How [`Referrer::find()`] compares the context of a type with those of the entries.
///
/// The context of the type, computed from the generics in scope and `self_ty`, must be the entry's.
#[derive(Clone, Copy)]
struct Matching<'a> {
    /// What `Self` means here.
    self_ty: Option<&'a SelfRequirement>,
    /// `Self` means something else here, so no entry that names it matches.
    no_self: bool,
    /// `self_ty` is the `Self` of a struct, an enum or a union nested in the visited syntax, so a
    /// type that does not name it but has a bound that does is for any type
    /// ([`SelfRequirement::Any`]).
    nested_type: bool,
    /// The type is the default of a parameter of a nested trait, whose entry is the one analyzed
    /// without `Self` if there is one (see [`Defaults::OwnTrait`]).
    without_self_first: bool,
}

/// Where the visited syntax is in the item, for the parts: among its predicates, in an argument
/// of a function, in a part, in the self type of an impl.
#[derive(Clone, Copy, Debug, Default)]
struct PartPlace {
    /// In a bound or a where predicate of the item, or in what is in them.
    in_predicate: bool,
    /// In an argument of a function, whose `impl Trait` bounds are predicates.
    in_fn_arg: bool,
    /// In a part: it is left as written, so no entry is looked up.
    protected: bool,
    /// In the self type of an impl, or in what is in it: set by `visit_item_impl_mut()` around the
    /// self type, kept for its whole subtree, and cleared in a nested item.
    in_self_type: bool,
}

/// The generics in scope of a signature that a copy writes, for the scan of its inputs for the
/// occurrences of a lifetime
/// ([`unconstrained_in_copy()`](crate::analysis::unconstrained_in_copy)).
struct SignatureScopes<'a>(&'a [Scope]);

impl Anchoring for SignatureScopes<'_> {
    fn is_projection(&self, path: &Path) -> bool {
        path.segments.len() > 1
            && path.leading_colon.is_none()
            && matches!(path.segments.first(), Some(seg)
                if seg.ident == "Self"
                    || self.0.iter().any(|scope| scope.declares(&ident_name(&seg.ident))))
    }

    /// The copy replaces every entry, so no type is left to the Referrer.
    fn is_optional_type(&mut self, _: &Type) -> bool {
        false
    }
}

/// The type `()`, which stands for a type that is replaced where only what is left of the types
/// around matters.
fn unit_type() -> Type {
    Type::Tuple(TypeTuple {
        paren_token: Default::default(),
        elems: Punctuated::new(),
    })
}

/// How `Referrer::find()` and `Referrer::part_of()` look a type up.
#[derive(Clone, Copy)]
struct Lookup<'a> {
    /// How the context of the type is compared with the entries'.
    matching: Matching<'a>,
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
            primitives,
            record: Rc::default(),
        };
        for (ix, item) in referrer.parts.iter().enumerate() {
            let PartItem { part, within, .. } = item;
            referrer
                .parts_by_cause
                .entry(part.clone())
                .or_default()
                .push(ix);
            if let Some((anchor, _)) = within {
                let anchor = Syntax::Type(anchor.clone());
                referrer.parts_by_anchor.entry(anchor).or_default().push(ix);
            }
        }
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

    /// Returns `true` if there are no entries (a removed one is none).
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(Option::is_none)
    }

    /// Returns `true` if `context` is a context of this Referrer.
    ///
    /// [`visitor()`](Referrer::visitor) and [`complete_args()`](Referrer::complete_args) panic for
    /// any other context.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// let mut leaker = Leaker::new();
    /// let context = leaker.intern_struct(&parse_quote!(struct S<T>(Rel<T>);));
    /// let referrer = leaker.into_referrer();
    /// assert!(referrer.has_context(context));
    /// ```
    pub fn has_context(&self, context: ContextId) -> bool {
        self.contexts.contains_key(&context)
    }

    /// Returns the errors that remain, in the order found, whether the copy writes them or not.
    ///
    /// A macro that refuses any error (in crate A) checks that it is empty. So does a macro that
    /// writes syntax of the item without a [`Visitor`]: [`finish()`](Referrer::finish) checks only
    /// what visitors visit.
    pub fn errors(&self) -> &[ErrorItem] {
        &self.errors
    }

    /// Vouches for what `rule` vouches for: drops the errors, and removes the entries, that the
    /// copy may then write as written. Call it in crate A before
    /// [`repeater_impls()`](Referrer::repeater_impls) and serializing, or in crate B before or
    /// after visiting.
    ///
    /// - An error goes if the rule vouches for each of its
    ///   [`assumptions`](ErrorItem::assumptions) at its [`place`](ErrorItem::place); the others stay
    ///   without the assumptions that it vouches for. An error without assumptions stays. The copy
    ///   writes the part of each dropped error as written.
    /// - An entry goes if it needs no `Self`, and the rule vouches, at every [`Place`](crate::Place), for each
    ///   path in it that the Leaker would ask about ([`Assumption::Resolves`](crate::Assumption::Resolves) of the path without
    ///   its generic arguments). The copy writes it as written, and it gets no Repeater impl. Its
    ///   index and `KEY` stay: the others do not change, also if crate A wrote their impls before.
    ///   An entry that has a kind of type that the Leaker reads on its own terms (`dyn Tr`,
    ///   `<T as Tr>::A`, a value that is not a literal or a generic, a path with `$crate` or a raw
    ///   name) stays. [`Rules::values()`](crate::Rules::values) and
    ///   [`Rules::defaults()`](crate::Rules::defaults) vouch at one place only, so they remove no
    ///   entry.
    /// - The primitive names in a removed entry are added to
    ///   [`assertions()`](Referrer::assertions), which crate A emits after its `assume()`. Crate B
    ///   gets no names from crate A: if crate B removes an entry that has a primitive name, crate A
    ///   never checked that name (the entry went through the Repeater there), and crate B relies on
    ///   the promise of its rule. Give the rule to the Leaker when crate A can.
    ///
    /// See [`Allow`]: in one call, the rule is asked each question at most once. Compare an
    /// assumption with `==`, which compares the variant and the tokens, not the spans. A closure
    /// needs the type of its first parameter, also when written in the call. You promise that
    /// what the rule vouches for holds in the copy.
    ///
    /// - The part of an error may be larger than the syntax of the error: in `[u8; { let c = |a:
    ///   u8| a; 3 }]`, the error is about `u8`, and the copy writes the whole array as written.
    /// - Vouching for an error does not make the copy compile
    ///   ([`Reason::BoundCycle`](crate::Reason::BoundCycle)).
    /// - A rule here is coarser than the same rule given to
    ///   [`Leaker::with_rule()`](crate::Leaker::with_rule), which also leaks the parts of a type
    ///   whose other parts it vouches for. An entry that the rule vouches for only in part stays
    ///   whole (`::std::vec::Vec<(Rel,)>` with only `::std` vouched), and an error that was about a
    ///   vouched path may stay. Give rules to the Leaker when you can.
    ///
    /// ```
    /// # use {syn::*, type_leak::*};
    /// let mut leaker = Leaker::new();
    /// leaker.intern_struct(&parse_quote!(struct S { a: ::p::W<'_, dyn RelTr>, b: ::p::X, c: Rel }));
    /// let referrer = leaker.into_referrer();
    /// let rel_tr = Assumption::Resolves(parse_quote!(RelTr));
    /// assert_eq!(referrer.errors()[0].assumptions, [rel_tr.clone()]);
    /// assert_eq!(referrer.iter().count(), 2); // `::p::X` and `Rel`
    ///
    /// // The copy writes the part of the error as written, and `finish()` is `Ok`.
    /// let referrer = referrer.assume(|assumption: &Assumption, _: Place| *assumption == rel_tr);
    /// assert!(referrer.errors().is_empty());
    /// assert_eq!(referrer.iter().count(), 2);
    ///
    /// // The same crate in both: `::p::X` is written as written, and has no entry.
    /// let referrer = referrer.assume(Rules::new().external_crates());
    /// let (_, ty, _) = referrer.iter().next().unwrap();
    /// assert_eq!(*ty, parse_quote!(Rel));
    /// assert_eq!(referrer.iter().count(), 1);
    /// assert!(referrer.finish().is_ok());
    /// ```
    pub fn assume(mut self, rule: impl Allow) -> Self {
        let mut answers = Answers::default();
        filter(
            &mut |assumption, place| answers.allow_assumption(&rule, assumption, place),
            &mut self.errors,
        );
        self.remove_vouched(&rule, &mut answers);
        self
    }

    /// Removes the entries that `rule` vouches for ([`vouched_entry()`]), and the contexts that
    /// only they used.
    fn remove_vouched<A: Allow>(&mut self, rule: &A, answers: &mut Answers) {
        let mut vouched = Vec::new();
        for ix in self.live() {
            let (ty, context) = self.entry(ix);
            if !context.needs_self() {
                if let Some(names) = vouched_entry(rule, answers, ty, &context.generics) {
                    vouched.push((ix, names));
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
        // A context stays if an entry, a part or a scope needs it.
        let mut needed: HashSet<ContextId> = self.entries.iter().flatten().map(|e| e.1).collect();
        for item in &self.parts {
            needed.insert(item.context);
            needed.extend(item.within.iter().map(|(_, anchor)| *anchor));
        }
        for context in orphaned {
            let scope = self
                .contexts
                .get(&context)
                .map_or(true, |c| c.declared.is_some());
            if !scope && !needed.contains(&context) {
                self.contexts.remove(&context);
            }
        }
        if self.contexts.is_empty() {
            self.contexts.insert(ContextId::new(0), Context::none());
        }
    }

    /// Returns a compile-time check that the primitive names that the copy writes as written (`u8`
    /// in `const N: u8`, those that [`Rules::primitive()`](crate::Rules::primitive) allows, also in
    /// the part of an error, and those in the entries that [`assume()`](Referrer::assume) removed)
    /// are not shadowed in crate A. Each check has the span of its name, so rustc reports a
    /// shadowed name there. It is empty if there is none. Emit it in crate A, after `assume()`.
    ///
    /// The names are kept in memory, not serialized: a Referrer that crate B read has none until its
    /// own `assume()` removes an entry, and what crate B emits checks crate B only, not the item of
    /// crate A. So an entry that crate B removes with a primitive name in it relies on the promise of
    /// its rule: crate A checked the name only if it wrote it as written (in its own `assume()`, or
    /// by the rule of its Leaker).
    ///
    /// ```
    /// # use {syn::*, type_leak::*};
    /// let mut leaker = Leaker::with_rule(Rules::new().primitive());
    /// leaker.intern_struct(&parse_quote!(struct S { a: u8, b: Rel }));
    /// let referrer = leaker.into_referrer();
    /// assert!(referrer.assertions().to_string().contains("__type_leak_assert_u8_is_primitive"));
    ///
    /// // `assume()` adds the names of the entries that it removes.
    /// let mut leaker = Leaker::new();
    /// leaker.intern_struct(&parse_quote!(struct S { a: ::p::W<u16>, b: Rel }));
    /// let referrer = leaker.into_referrer();
    /// assert!(referrer.assertions().is_empty());
    /// let referrer = referrer.assume(Rules::new().primitive().external_crates());
    /// let checks = referrer.assertions().to_string();
    /// assert!(checks.contains("__type_leak_assert_u16_is_primitive"));
    /// ```
    #[must_use]
    pub fn assertions(&self) -> TokenStream {
        if self.primitives.is_empty() {
            return TokenStream::new();
        }
        let checks = self.primitives.iter().map(|ident| {
            let name = Ident::new(
                &format!("__type_leak_assert_{}_is_primitive", ident_name(ident)),
                ident.span(),
            );
            quote_spanned! {ident.span() =>
                fn #name(x: &#ident) -> &::core::primitive::#ident { x }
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
    /// An error counts as written if a [`Visitor`] of this Referrer or of a clone left one of its
    /// [`assumptions`](ErrorItem::assumptions) as written, if no visitor looked for one of them (a
    /// clone visited after `assume()` dropped the error), or if it has none. If no visitor was
    /// made, every remaining error counts: in crate A, it reports them all. Drop the errors that
    /// you accept with [`assume()`](Referrer::assume), and report the others. In a proc macro, `?`
    /// turns them into one [`syn::Error`] that holds them all.
    ///
    /// Call it last: after visiting, after the [`Substitute`] of
    /// [`complete_args()`](Referrer::complete_args) wrote the impl. It takes the Referrer; a
    /// clone's `finish()` covers what the visitors of all clones recorded until then. Syntax that a
    /// macro writes without a visitor is not checked: such a macro reports
    /// [`errors()`](Referrer::errors) itself.
    ///
    /// If a visitor recorded a remaining error and `finish()` is not called after it, dropping the
    /// last clone panics. A macro that gives up after visiting calls `let _ = referrer.finish();`.
    ///
    /// ```
    /// # use {syn::*, type_leak::*};
    /// # use syn::visit_mut::VisitMut;
    /// use quote::ToTokens;
    ///
    /// let item: ItemTrait = parse_quote!(trait Tr { fn f(&self) { rel::f(); } });
    /// let mut leaker = Leaker::new();
    /// leaker.check_bodies = true;
    /// let context = leaker.intern_trait(&item);
    /// let referrer = leaker.into_referrer();
    /// assert_eq!(referrer.errors().len(), 1); // `rel::f`
    /// // Without a visitor, every error counts.
    /// assert!(referrer.clone().finish().is_err());
    ///
    /// // Crate B reads the Referrer, and cuts the default body: the copy does not write `rel::f`.
    /// let tokens = referrer.to_token_stream();
    /// let projection = Projection::unused();
    /// let referrer: Referrer = parse2(tokens.clone()).unwrap();
    /// let mut copy: ItemTrait = parse_quote!(trait Tr { fn f(&self); });
    /// referrer.visitor(context, &projection).visit_item_trait_mut(&mut copy);
    /// assert!(referrer.finish().is_ok());
    ///
    /// // The whole copy does.
    /// let referrer: Referrer = parse2(tokens).unwrap();
    /// let mut copy = item.clone();
    /// referrer.visitor(context, &projection).visit_item_trait_mut(&mut copy);
    /// assert_eq!(referrer.finish().unwrap_err().len(), 1);
    /// ```
    pub fn finish(mut self) -> std::result::Result<(), ReferrerError> {
        let errors = std::mem::take(&mut self.errors);
        let mut record = self.record.borrow_mut();
        let written: Vec<ErrorItem> = if record.visited.is_some() {
            errors
                .into_iter()
                .filter(|error| record.wrote_since(error, 0))
                .collect()
        } else {
            errors
        };
        record.finished = Some(record.clock);
        drop(record);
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

    /// The id of the context of the entry `ix`, which is not removed.
    fn entry_context(&self, ix: usize) -> ContextId {
        self.entries[ix]
            .as_ref()
            .unwrap_or_else(|| panic!("the entry {} is removed", ix))
            .1
    }

    /// The index of each entry that is not removed, in order.
    fn live(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.entries.len()).filter(move |&ix| self.entries[ix].is_some())
    }

    /// The type and the context of the entry `ix`, which is not removed.
    fn entry(&self, ix: usize) -> (&Type, &Context) {
        let (ty, context) = self.entries[ix]
            .as_ref()
            .unwrap_or_else(|| panic!("the entry {} is removed", ix));
        (ty, self.context(*context))
    }

    /// Returns the id, the type and the [`Context`] of each entry, in order, not the entries that
    /// [`assume()`](Referrer::assume) removed: an id may be missing.
    ///
    /// Entries with the same needs share one context.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// let mut leaker = Leaker::new();
    /// leaker.intern_struct(&parse_quote!(struct S<T>(Wrap<T>);));
    /// let referrer = leaker.into_referrer();
    ///
    /// let (ix, ty, context) = referrer.iter().next().unwrap();
    /// assert_eq!(ix.index(), 0);
    /// assert_eq!(*ty, parse_quote!(Wrap<T>));
    /// assert_eq!(context.generics, parse_quote!(<T>)); // the entry uses `T`
    /// ```
    pub fn iter(&self) -> impl Iterator<Item = (EntryId, &Type, &Context)> {
        self.live().map(move |ix| {
            let (ty, context) = self.entry(ix);
            (EntryId::new(ix), ty, context)
        })
    }

    /// Returns `true` if some entry needs `Self`: the entry names `Self` (`Self::Item` too), or its
    /// context does.
    ///
    /// An entry of a `pub` item's own `Self` counts, though its copy needs no host
    /// ([`SelfRequirement::Public`]).
    pub fn has_self(&self) -> bool {
        self.live().any(|ix| self.needs_self(ix))
    }

    /// Returns `true` if the entry `ix` needs what `Self` stands for, as its context says
    /// ([`Context::needs_self()`]).
    fn needs_self(&self, ix: usize) -> bool {
        self.entry(ix).1.needs_self()
    }

    /// Returns a [`Visitor`] that rewrites a copy of an analyzed item.
    ///
    /// `context` is the [`ContextId`] that an `intern_*` or `enter_*` method returned for the item.
    /// `projection` is the one that crate A gave to
    /// [`repeater_impls()`](Referrer::repeater_impls). The visitor writes each entry as
    /// `projection.of(Self, context, entry)` ([`Projection::of()`]). See [`Visitor`] for where it
    /// finds the entries, and for how to visit an impl. An entry that needs the `Self` of a struct,
    /// enum or union that is not `pub`, or of an impl, needs [`Visitor::with_self()`] where the
    /// copy's `Self` is another type; one of a `pub` item's own `Self` does not
    /// ([`SelfRequirement::Public`]).
    ///
    /// The call that replaces a type has the location of that type. On rustc 1.94 and newer, an
    /// error that rustc finds in the copy at the call points at that type; on older rustc, it
    /// points at the macro invocation.
    ///
    /// The visitor records the [`assumptions`](ErrorItem::assumptions) of the errors that the copy
    /// writes as written, for [`finish()`](Referrer::finish), which you call after visiting. The
    /// visitors of a Referrer and of its clones share the record.
    ///
    /// For an impl at a use site, visit the copy first. Then write the arguments of the impl with
    /// the [`Substitute`] that [`complete_args()`](Referrer::complete_args) returns.
    ///
    /// If `Projection::of()` fails for an entry, the visitor leaves the entry as written, and rustc
    /// reports it. With the projection of crate A, this happens only for a type that the closure of
    /// [`Visitor::with_nested_self()`] returns (`dyn Inner<'a>` without `+ 'a`).
    ///
    /// # Panics
    ///
    /// - `context` is not a context of this Referrer.
    /// - The path of `projection` has arguments.
    /// - `projection` is [`Projection::unused()`], and this Referrer has an entry.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// # use syn::visit_mut::VisitMut;
    /// let item: ItemTrait = parse_quote!(trait Tr<T> { fn f(&self, t: T) -> Wrap<T>; });
    /// let mut leaker = Leaker::new();
    /// let top_level = leaker.intern_trait(&item);
    /// let referrer = leaker.into_referrer();
    /// let projection = Projection::new(parse_quote!(::a::__repeater), 7);
    ///
    /// // `impl Tr<u8> for W`: write the entries, then the arguments of the impl.
    /// let mut imp: ItemImpl = parse_quote! {
    ///     impl Tr<u8> for W { fn f(&self, t: T) -> Wrap<T> { todo!() } }
    /// };
    /// referrer.visitor(top_level, &projection).visit_item_impl_mut(&mut imp);
    /// let given: Vec<GenericArgument> = vec![parse_quote!(u8)];
    /// let mut substitute = referrer.complete_args(top_level, &given, &projection).unwrap();
    /// substitute.visit_item_impl_mut(&mut imp);
    ///
    /// let key = projection.key(parse_quote!(0));
    /// assert_eq!(imp, parse_quote! {
    ///     impl Tr<u8> for W {
    ///         fn f(&self, t: u8) -> ::a::__repeater_proj!(3 0 5 4 () #key (u8,)) { todo!() }
    ///     }
    /// });
    /// ```
    pub fn visitor<'r>(&'r self, context: ContextId, projection: &'r Projection) -> Visitor<'r> {
        let pending = Pending::of(&self.errors);
        let visitor = self.visitor_with(context, projection, pending.clone());
        let mut record = self.record.borrow_mut();
        record.visited = Some(record.tick());
        if let Some(pending) = pending {
            record.watched.extend(pending.keys.iter().cloned());
        }
        drop(record);
        visitor
    }

    /// The visitor of [`Referrer::visitor()`], which records the keys of `pending`, without the
    /// mark that a visitor was made.
    fn visitor_with<'r>(
        &'r self,
        context: ContextId,
        projection: &'r Projection,
        pending: Option<Rc<Pending>>,
    ) -> Visitor<'r> {
        projection.check_entries(!self.is_empty());
        check_repeater_path(&projection.path);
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
    /// usually a trait. A trait nested in an analyzed item has none: analyze it with
    /// [`View::enter_trait()`](crate::View::enter_trait). `given` are the arguments of the impl
    /// (`'static, u8` in `impl Tr<'static, u8> for W`). `projection` is the one that crate A gave
    /// to [`repeater_impls()`](Referrer::repeater_impls).
    ///
    /// - Lifetimes go to the lifetime parameters, and the other arguments to the type and const
    ///   parameters, each in the declared order. Bindings (`Item = u8`) are skipped.
    /// - A parameter with no argument takes its default, with the earlier arguments written in.
    /// - A leaked type in a default is written as a call of the projection macro
    ///   (`::a::__repeater_proj!(D0 D1 D2 D3 () KEY (u8,))`), with the host `Self` if it needs
    ///   `Self`. A default that names `Self` stays as written.
    /// - `T::A` in a default is `<V>::A` if the argument `V` of `T` is one identifier. Otherwise it
    ///   is `<V as Trait>::A`, where `Trait` is the one trait bound of `T` (inline or in the where
    ///   clause).
    ///
    /// For [`finish()`](Referrer::finish), it records the defaults that the impl takes, and the
    /// [`Substitute`] the bounds that it writes for `T::A`; it is no visitor of the copy. Call
    /// `finish()` after the `Substitute` wrote the impl.
    ///
    /// # Errors
    ///
    /// - [`EncodeError::MissingArgument`]: a parameter has no argument of its kind and no default.
    /// - [`EncodeError::UnexpectedArgument`]: an argument is left over, or does not fit its
    ///   parameter (a const for a type parameter).
    /// - [`EncodeError::AmbiguousAssociatedType`]: a default needs `<V as Trait>::A`, but `T` does
    ///   not have exactly one trait bound.
    /// - An error of [`Projection::of()`] for a leaked type in a default.
    ///
    /// # Panics
    ///
    /// - `context` is not a context of this Referrer, or no `intern_*` or `enter_*` method returned
    ///   it.
    /// - The path of `projection` has arguments.
    /// - `projection` is [`Projection::unused()`], and this Referrer has an entry.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// # use syn::visit_mut::VisitMut;
    /// let item: ItemTrait = parse_quote! {
    ///     trait Tr<K, D = Wrap<K>> { fn get(&self, key: K) -> D; }
    /// };
    /// let mut leaker = Leaker::new();
    /// let top_level = leaker.intern_trait(&item);
    /// let referrer = leaker.into_referrer();
    ///
    /// // `impl Tr<u8> for Host`: `D` is `Wrap<u8>`, which the copy writes through the Repeater.
    /// let projection = Projection::new(parse_quote!(::a::__repeater), 7);
    /// let given: Vec<GenericArgument> = vec![parse_quote!(u8)];
    /// let mut substitute = referrer
    ///     .complete_args(top_level, &given, &projection)
    ///     .unwrap();
    /// let mut sig: Signature = parse_quote!(fn get(&self, key: K) -> D);
    /// substitute.visit_signature_mut(&mut sig);
    /// let (entry, _, _) = referrer.iter().next().unwrap();
    /// let key = projection.key(entry);
    /// assert_eq!(
    ///     sig,
    ///     parse_quote!(fn get(&self, key: u8) -> ::a::__repeater_proj!(3 0 5 4 () #key (u8,)))
    /// );
    ///
    /// // `K` has no default.
    /// let err = referrer.complete_args(top_level, &[], &projection).unwrap_err();
    /// assert!(matches!(err, EncodeError::MissingArgument(_)));
    /// ```
    pub fn complete_args<'a>(
        &self,
        context: ContextId,
        given: impl IntoIterator<Item = &'a GenericArgument>,
        projection: &Projection,
    ) -> std::result::Result<Substitute, EncodeError> {
        projection.check_entries(!self.is_empty());
        check_repeater_path(&projection.path);
        let found = self.context(context);
        let declared = found.declared.clone().unwrap_or_else(|| {
            panic!(
                "the context {} has no generics as declared: pass the ContextId that an intern_* \
                 or enter_* method returned for the item",
                context
            )
        });
        // The generics are visited as the generics of a trait are: the leaked types in the
        // defaults and the bounds are written through the Repeater, by the names of the parameters
        // that the Substitute replaces by their arguments.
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
        if let Some(pending) = pending.as_deref() {
            let recorder = Recorder {
                pending: Some(pending),
                record: &self.record,
            };
            for param in defaulted_params(&shell.generics, given.iter().copied()) {
                recorder.scan_written(|collector| match param {
                    GenericParam::Type(TypeParam {
                        default: Some(ty), ..
                    }) => collector.visit_type(ty),
                    GenericParam::Const(ConstParam {
                        default: Some(expr),
                        ..
                    }) => collector.visit_expr(expr),
                    _ => (),
                });
            }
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
        let Lookup {
            matching, hidden, ..
        } = at;
        let no_self = matching.no_self;
        let mut best: Option<(usize, usize)> = None;
        for &ix in self.by_tokens.get(&TypeKey::new(ty))? {
            if hidden.contains(&ix) {
                continue;
            }
            let (entry_ty, entry) = self.entry(ix);
            if no_self && (entry.self_ty.is_some() || type_mentions_self(entry_ty)) {
                continue;
            }
            if let Some(cost) = Self::cost(matching, ty, scopes, enclosing, entry) {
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
    /// context would be found ([`Referrer::find()`]). `Self` that means something else here
    /// (`no_self`) does not matter: a part is protected, not replaced.
    fn fits(
        &self,
        context: ContextId,
        ty: &Type,
        at: Lookup,
        scopes: &[Scope],
        enclosing: &Enclosing,
    ) -> bool {
        Self::cost(at.matching, ty, scopes, enclosing, self.context(context)).is_some()
    }

    /// Whether `ty` is copied whole ([`PartItem::whole`]), if it is a part: one with its tokens, in
    /// a predicate and in the self type of an impl as `at` says, with its context in `scopes`, and
    /// with an `active` anchor ([`Referrer::anchors()`]) if it has one.
    ///
    /// A part cut from the self type of an impl (`self_type`) matches there only: the same tokens
    /// and context elsewhere are an entry. It matches the self type of any impl with that header in
    /// the Referrer (another impl with the same header gets its self type written as written too).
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
                self_type,
                within,
                mark,
                whole,
                ..
            } = &self.parts[ix];
            let matches = *in_predicate == at.place.in_predicate
                && (!*self_type || at.place.in_self_type)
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

    /// Returns what `Self` is in a nested item of the copy that declares `requirement`: the
    /// [`SelfRequirement::Public`] of the Leaker's item if it is of the same type, so that a copy of
    /// the item placed in a module or a block finds its entries, else `requirement`.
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
            if !mentions_idents(key.ty(), names) {
                continue;
            }
            for &ix in entries {
                let (_, context) = self.entry(ix);
                // A generic of the entry's context is the name in the type wherever the entry is
                // found, and it hides the item of the same name there (the Leaker does not
                // take it for the item either: `starts_with_generic()`).
                let items = names.iter().filter(|name| {
                    let name = ident_name(name);
                    !context
                        .generics
                        .params
                        .iter()
                        .any(|param| generic_param_name(param) == name)
                });
                if mentions_idents(key.ty(), &items.cloned().collect::<Vec<_>>()) {
                    hidden.push(ix);
                }
            }
        }
        hidden
    }

    /// Returns the cost of `entry` for `ty`, or `None` if it does not match. It is `0` if the
    /// context of `ty` in `scopes` is `entry`'s.
    fn cost(
        matching: Matching,
        ty: &Type,
        scopes: &[Scope],
        enclosing: &Enclosing,
        entry: &Context,
    ) -> Option<usize> {
        let Matching {
            self_ty,
            nested_type,
            without_self_first,
            ..
        } = matching;
        if without_self_first {
            let mut scopes = scopes.to_vec();
            if let Some(last) = scopes.last_mut() {
                last.set_self(None);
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
        let after = usize::from(without_self_first);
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
    /// Returns the Repeater impl of each entry, for crate A, not of the entries that
    /// [`assume()`](Referrer::assume) removed.
    ///
    /// Write one impl for every entry, next to the analyzed items. The impls come in the order of
    /// [`Referrer::iter()`]. Each has its [`EntryId`] in [`RepeaterImpl::entry`], and the `KEY` of
    /// that id, whatever entries were removed before or after.
    ///
    /// Give the `projection` of the same id that crate B gives to [`Projection::of()`], with the
    /// path of the Repeater module in crate A (`crate::__repeater`, the path that
    /// [`repeater_definition()`] got). Its [`path`](Projection::path) and [`id`](Projection::id)
    /// give the trait and the `KEY` of each impl ([`RepeaterImpl`]). Each impl is for `()` if the
    /// call of its entry has the host `()` ([`Projection::of()`]): the entry needs no `Self`, or it
    /// is of a `pub` item's own `Self` ([`SelfRequirement::Public`]), whose impl writes the item's
    /// type for `Self`. Else it is for the item's type if its `Self` is a struct, an enum or a
    /// union ([`SelfRequirement::Type`]), else for a parameter `__S`, which has the trait as its
    /// bound for the `Self` of a trait.
    ///
    /// It cannot fail: the analysis finds what an impl cannot have, as an error
    /// ([`errors()`](Referrer::errors)).
    ///
    /// # Panics
    ///
    /// If the path of `projection` has arguments (`crate::__repeater<u8>`): it must name the module
    /// alone, or with an empty `<>`. Also if `projection` is [`Projection::unused()`] and there is
    /// an entry.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// let mut leaker = Leaker::new();
    /// leaker.intern_struct(&parse_quote!(struct S<T>(Wrap<T>);));
    /// let referrer = leaker.into_referrer();
    ///
    /// let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    /// let impls = referrer.repeater_impls(&projection);
    /// assert_eq!(impls[0].ty, parse_quote!(Wrap<T>));
    /// // `Wrap<T>` needs no `Self`: its impl is for `()`.
    /// assert_eq!(impls[0].self_ty, parse_quote!(()));
    /// // `path` names the trait of the entry, without the `KEY`: `ToTokens` writes the one of the
    /// // id 7.
    /// assert_eq!(impls[0].path, parse_quote!(crate::__repeater::Repeater9<(T,)>));
    /// ```
    #[must_use]
    pub fn repeater_impls(&self, projection: &Projection) -> Vec<RepeaterImpl> {
        projection.check_entries(!self.is_empty());
        check_repeater_path(&projection.path);
        self.live()
            .map(|ix| {
                let (ty, context) = self.entry(ix);
                projection.impl_of(EntryId::new(ix), ty, context)
            })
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

/// How the folder writes an entry: `projection.of(self_ty, ..)`, with `Self` unless a host stands
/// for it, or in a nested item what `nested_self` answers for its own `Self` (`Type`, `Bound`).
/// Without an answer, or on a failure (the first is kept in `failed`), it is left as written.
struct EntryProjector<'a, N> {
    projection: &'a Projection,
    self_ty: Option<&'a Type>,
    failed: &'a RefCell<Option<EncodeError>>,
    /// The nested item that declares the `Self` in force, if the visit is in one.
    nested: Option<&'a Nested>,
    nested_self: Option<&'a RefCell<N>>,
}

/// Folds a type, replacing the leaked types in it (see `Visitor::visit_type_mut()`).
struct EntryFolder<'a, 'b, N> {
    referrer: &'a Referrer,
    at: Lookup<'b>,
    scopes: &'a mut Vec<Scope>,
    projector: EntryProjector<'a, N>,
    enclosing: Enclosing,
    /// The parts whose anchor is a type around the one being folded.
    active: Vec<usize>,
    /// What records the syntax that the fold leaves as written: what it does not replace by an
    /// entry, before `Self` in it is replaced.
    recorder: Recorder<'a>,
}

impl<'a, 'b, N: FnMut(&SelfRequirement) -> Option<Type>> EntryFolder<'a, 'b, N> {
    /// Replaces `Self` by the host, if there is one ([`Visitor::with_self()`]).
    fn replace_self(&self) -> Option<ReplaceSelf<'a>> {
        self.projector
            .self_ty
            .map(|self_ty| ReplaceSelf { self_ty })
    }

    /// Folds the signature `i` with `fold`, with its binder in scope, and names its elided lifetime
    /// where the copy would break it: before the binder is in scope for the host that replaces
    /// `Self` ([`before_fold()`]), after the fold for the entries ([`after_fold()`]).
    fn fold_sig<S: FnSig>(&mut self, mut i: S, fold: impl FnOnce(&mut Self, S) -> S) -> S {
        let elision = before_fold(&mut i, self.projector.self_ty, &self.scopes[..]);
        let depth = self.scopes.len();
        self.scopes.extend(i.binder().map(Scope::binder));
        let mut i = fold(self, i);
        self.scopes.truncate(depth);
        after_fold(&mut i, elision, &self.scopes[..]);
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
        let EntryProjector {
            projection,
            self_ty,
            failed,
            nested,
            nested_self,
        } = &self.projector;
        let own;
        let self_ty = match (nested, &context.self_ty) {
            // The impl of the entry is for the Leaker's item, which the copy's `Self` is not.
            (Some(nested), Some(SelfRequirement::Type(_) | SelfRequirement::Bound(_))) => {
                own = nested.self_ty(*nested_self)?;
                &own
            }
            _ => match self_ty {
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
        match projection.of(self_ty, context, EntryId::new(ix)) {
            Ok(written) => Some(located_at(written, original)),
            Err(error) => {
                failed.borrow_mut().get_or_insert(error);
                None
            }
        }
    }
}

impl<'a, 'b, N: FnMut(&SelfRequirement) -> Option<Type>> Fold for EntryFolder<'a, 'b, N> {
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
            // recorded, though the copy relies on its paths, and no error lists them (not yet
            // reported: an entry that `with_nested_self()` gives no type, or that
            // `Projection::of()` refuses).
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
    // What the fold leaves as written is recorded ([`Recorder`]).
    fn fold_path(&mut self, i: Path) -> Path {
        self.recorder.path(&i);
        syn::fold::fold_path(self, i)
    }
    fn fold_lifetime(&mut self, i: Lifetime) -> Lifetime {
        self.recorder.lifetime(&i);
        syn::fold::fold_lifetime(self, i)
    }
    fn fold_expr_path(&mut self, i: ExprPath) -> ExprPath {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::fold::fold_expr_path(self, i)
    }
    fn fold_expr_struct(&mut self, i: ExprStruct) -> ExprStruct {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::fold::fold_expr_struct(self, i)
    }
    fn fold_pat(&mut self, i: Pat) -> Pat {
        self.recorder.pat(&i);
        syn::fold::fold_pat(self, i)
    }
    fn fold_pat_ident(&mut self, i: PatIdent) -> PatIdent {
        self.recorder.pat_ident(&i);
        syn::fold::fold_pat_ident(self, i)
    }
    fn fold_pat_struct(&mut self, i: PatStruct) -> PatStruct {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::fold::fold_pat_struct(self, i)
    }
    fn fold_pat_tuple_struct(&mut self, i: PatTupleStruct) -> PatTupleStruct {
        self.recorder.qualified(i.qself.as_ref(), &i.path);
        syn::fold::fold_pat_tuple_struct(self, i)
    }
    fn fold_type_param_bound(&mut self, i: TypeParamBound) -> TypeParamBound {
        self.recorder.bound(&i);
        syn::fold::fold_type_param_bound(self, i)
    }
    fn fold_item(&mut self, i: Item) -> Item {
        self.recorder.item(&i);
        syn::fold::fold_item(self, i)
    }
    fn fold_item_use(&mut self, i: ItemUse) -> ItemUse {
        self.recorder.item_use(&i);
        syn::fold::fold_item_use(self, i)
    }
    fn fold_item_macro(&mut self, i: ItemMacro) -> ItemMacro {
        self.recorder.item_macro(&i);
        syn::fold::fold_item_macro(self, i)
    }
    fn fold_item_mod(&mut self, i: ItemMod) -> ItemMod {
        self.recorder.item_mod(&i);
        syn::fold::fold_item_mod(self, i)
    }
    fn fold_impl_item(&mut self, i: ImplItem) -> ImplItem {
        if let ImplItem::Verbatim(tokens) = &i {
            self.recorder.tokens(|| tokens.clone());
        }
        syn::fold::fold_impl_item(self, i)
    }
    fn fold_trait_item(&mut self, i: TraitItem) -> TraitItem {
        if let TraitItem::Verbatim(tokens) = &i {
            self.recorder.tokens(|| tokens.clone());
        }
        syn::fold::fold_trait_item(self, i)
    }
    fn fold_foreign_item(&mut self, i: ForeignItem) -> ForeignItem {
        if let ForeignItem::Verbatim(tokens) = &i {
            self.recorder.tokens(|| tokens.clone());
        }
        syn::fold::fold_foreign_item(self, i)
    }
    fn fold_attribute(&mut self, i: Attribute) -> Attribute {
        self.recorder.attribute(&i);
        syn::fold::fold_attribute(self, i)
    }
}

/// Rewrites a copy of an analyzed item: each entry becomes a call of the projection macro of the
/// Repeater module ([`Projection::of()`]).
///
/// Get it with [`Referrer::visitor()`], and visit the copy with its `VisitMut` methods.
///
/// A type is an entry only where its tokens and the generics in scope match the entry and its
/// [`Context`]. So visit the whole item, not a type cut out of it:
///
/// - Declare the generics as the item does, bounds included (`T` in
///   `impl<T: Clone> MyTrait<T> for ..`). Or call
///   [`with_outer_generics()`](Visitor::with_outer_generics).
/// - Nest the same items as the item does. A nested struct, enum, union, trait or impl has its own
///   `Self`: the entries that name it need [`with_nested_self()`](Visitor::with_nested_self).
/// - In a `mod`, the items are nested items, and `Self` has no meaning.
///
/// Other rules:
///
/// - The parts that the Leaker copies as written because of an error
///   ([`ErrorItem`]) stay as they are. A part of the self type of an impl stays
///   so only there, not where an entry has the same tokens and context (`x: S<T>` in a method), and
///   the Visitor knows it is there only if it visits the impl with `visit_item_impl_mut()`. Visit
///   an impl through it, or leave its header alone (write it by hand, as `examples/two-macros`
///   does). The self type visited alone with `visit_type_mut()` is replaced where an entry has its
///   tokens and context.
/// - An item or import declared in a block, a `mod` or a `File` hides the entries that name it
///   there. The name of a nested struct, enum, union or trait hides no entry inside that item.
/// - Values and bodies are visited too. A type there is an entry only if the Leaker read it
///   ([`Leaker::check_values`](crate::Leaker::check_values),
///   [`Leaker::check_bodies`](crate::Leaker::check_bodies)).
/// - An entry that [`Referrer::assume()`] removed is no entry here: the visitor leaves its type as
///   written, and looks inside it as in any type that is no entry.
/// - Where the written types add lifetimes to the inputs of a `fn(..)` or `Fn(..)`, its elided
///   output lifetime gets a fresh binder: `for<'__tl_e0> fn(&'__tl_e0 ..) -> &'__tl_e0 u8`. The
///   lifetimes in the host and the arguments of a call count.
///
/// It records what the copy writes as written that an error of the Referrer assumes (a path, the
/// trait of a qualified path, the root of a `use`, a name in a pattern, a path in the arguments of
/// a macro or in an attribute, syntax that `syn` does not parse, `Self::A` before a host replaces
/// it), for [`Referrer::finish()`]. Syntax that a macro writes without the visitor is not
/// recorded.
///
/// `N` is the type of the closure of [`with_nested_self()`](Visitor::with_nested_self).
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// use syn::visit_mut::VisitMut;
/// let mut item: ItemTrait = parse_quote!(trait Tr { fn f(&self) -> Rel<Self>; });
/// let mut leaker = Leaker::new();
/// let top_level = leaker.intern_trait(&item);
/// let referrer = leaker.into_referrer();
/// let projection = Projection::new(parse_quote!(::a::__repeater), 7);
///
/// // Rewrite the whole trait, with the `ContextId` that the Leaker returned for it.
/// referrer.visitor(top_level, &projection).visit_item_trait_mut(&mut item);
/// let key = projection.key(parse_quote!(0));
/// assert_eq!(item, parse_quote! {
///     trait Tr { fn f(&self) -> ::a::__repeater_proj!(3 0 5 4 Self #key ()); }
/// });
/// ```
#[must_use]
pub struct Visitor<'r, N = fn(&SelfRequirement) -> Option<Type>> {
    referrer: &'r Referrer,
    projection: &'r Projection,
    /// The first error of `Projection::of()`, with the visitors made from this one. The entry is
    /// left as written; `complete_args()` reads it.
    failed: Rc<RefCell<Option<EncodeError>>>,
    /// The closure of [`Visitor::with_nested_self()`], if it was called.
    nested_self: Option<Rc<RefCell<N>>>,
    /// The keys of the assumptions of the errors, which the visit records where it meets them in
    /// what it leaves as written. `None`: it records nothing.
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

impl<'r, N> Clone for Visitor<'r, N> {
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

impl<'r, N> std::fmt::Debug for Visitor<'r, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Visitor")
            .field("referrer", &self.referrer)
            .field("projection", &self.projection)
            .field("state", &self.state)
            .finish()
    }
}

impl<'r, N: FnMut(&SelfRequirement) -> Option<Type>> Visitor<'r, N> {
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
    /// [`Projection::of()`] for each entry.
    ///
    /// Use it where `Self` in the copy is not the type that the entries are for (see
    /// [`SelfRequirement::Type`]). Parts copied as written get `self_ty` too. Receivers (`&self`)
    /// and `Self` in expressions (`Self::new()`) stay. The own `Self` of a nested struct, enum,
    /// union, trait or impl stays too (see [`with_nested_self()`](Visitor::with_nested_self)).
    ///
    /// The entries of a `pub` item's own `Self` need no host ([`SelfRequirement::Public`]): they
    /// are written with `()` whatever `self_ty` is. A bound of the copy that names `Self` still
    /// gets `self_ty`.
    ///
    /// # Errors
    ///
    /// [`EncodeError::UnboundedTraitObject`] if `self_ty` is a trait object with no lifetime bound
    /// (`dyn Tr`), and an entry for this `Self` needs `Self: 'a` ([`Context::self_outlives`]).
    /// Write a bound: `dyn Tr + 'static`. The entries of nested items are not checked here.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// let item: ItemTrait = parse_quote! {
    ///     pub trait Tr<'a> where Self: 'a { fn f(&self) -> Rel<'a, Self>; }
    /// };
    /// let mut leaker = Leaker::new();
    /// let top_level = leaker.intern_trait(&item);
    /// let referrer = leaker.into_referrer();
    /// let projection = Projection::new(parse_quote!(::a::__repeater), 7);
    ///
    /// // `dyn Shape` has no lifetime bound, which `Self: 'a` needs.
    /// let visitor = referrer.visitor(top_level, &projection);
    /// let error = visitor.with_self(parse_quote!(dyn Shape)).unwrap_err();
    /// assert!(matches!(error, EncodeError::UnboundedTraitObject(_)));
    ///
    /// let visitor = referrer.visitor(top_level, &projection);
    /// assert!(visitor.with_self(parse_quote!(dyn Shape + 'static)).is_ok());
    /// ```
    pub fn with_self(mut self, self_ty: Type) -> std::result::Result<Self, EncodeError> {
        for ix in self.referrer.live() {
            let (_, context) = self.referrer.entry(ix);
            // The host is written only for the `Self` of the visited context: an entry of another
            // `Self` (another item of the Leaker, a nested item) is never found with it, and the
            // call of an entry of a `pub` item's own `Self` has none.
            if context.self_ty == self.state.self_req
                && context.needs_host()
                && !context.self_outlives.is_empty()
            {
                let params: Vec<&GenericParam> = context.generics.params.iter().collect();
                encode_self_outlives(&params, &self_ty, &context.self_outlives)?;
            }
        }
        self.state.written_self = Some(self_ty);
        Ok(self)
    }

    /// Gives the self type for the entries that name the own `Self` of a nested item.
    ///
    /// A struct, enum, union, trait or impl nested in the copy has its own `Self`. The Repeater
    /// impl of an entry that names it ([`SelfRequirement::Type`], [`SelfRequirement::Bound`]) is
    /// for the item in crate A, not for the copy's `Self`. For each nested item with such entries,
    /// the visitor calls `self_ty` once with the item's requirement. If it returns `Some(ty)`, the
    /// visitor writes each of these entries as `projection.of(&ty, ..)`, with `ty` as the host. If
    /// it returns `None`, or without this method, these entries stay as written.
    ///
    /// An entry for any type ([`SelfRequirement::Any`]) needs no closure: the visitor always
    /// writes it with `Self`.
    ///
    /// ```
    /// # use type_leak::*;
    /// # use syn::*;
    /// # use syn::visit::Visit;
    /// # use syn::visit_mut::VisitMut;
    /// // A struct nested in a scope has its own `Self`.
    /// let nested: Item = parse_quote!(struct N<T>(Wrap<Self>, Rel<T>););
    /// let mut leaker = Leaker::new();
    /// let (scope, ()) =
    ///     leaker.enter_generics(&Generics::default(), |view| view.visit_item(&nested));
    /// let referrer = leaker.into_referrer();
    /// let projection = Projection::new(parse_quote!(::a::__repeater), 7);
    ///
    /// // The copy nests it in a module. The impl of `Wrap<Self>` is for crate A's `N<T>`, which is
    /// // `::a::N<T>` here.
    /// let mut item: ItemMod = parse_quote!(mod m { struct N<T>(Wrap<Self>, Rel<T>); });
    /// referrer
    ///     .visitor(scope, &projection)
    ///     .with_nested_self(|requirement| match requirement {
    ///         SelfRequirement::Type(ty) => Some(parse_quote!(::a::#ty)),
    ///         _ => None,
    ///     })
    ///     .visit_item_mod_mut(&mut item);
    /// let (wrap, rel) = (projection.key(parse_quote!(0)), projection.key(parse_quote!(1)));
    /// assert_eq!(item, parse_quote! {
    ///     mod m {
    ///         struct N<T>(
    ///             ::a::__repeater_proj!(3 0 5 4 (::a::N<T>) #wrap (T,)),
    ///             ::a::__repeater_proj!(0 4 3 5 () #rel (T,))
    ///         );
    ///     }
    /// });
    /// ```
    pub fn with_nested_self<M: FnMut(&SelfRequirement) -> Option<Type>>(
        self,
        self_ty: M,
    ) -> Visitor<'r, M> {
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
            matching: Matching {
                self_ty: self.state.self_req.as_ref(),
                no_self: matches!(self.state.own_self, OwnSelf::InMod),
                nested_type: self.nested_type(),
                without_self_first: self.state.defaults == Defaults::OwnTraitDefault,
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
        Recorder {
            pending: self.pending.as_deref(),
            record: &self.referrer.record,
        }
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
        visitor.state.place.in_self_type = false;
        // Only an item nested in the visited syntax that declares `Self` has one of its own: the
        // Leaker keeps the `Self` around for a function, a type alias or a trait alias. The layer
        // of the item is the Leaker's: entries that name its `Self` exist
        // (`AnalyzeVisitor::with_item()`).
        let mut own_trait = false;
        if self.state.item_depth > 0 {
            if let Some(nested) = declares {
                if let Some(name) = &nested.name {
                    visitor.state.shadows.unshadow(visitor.referrer, name);
                }
                own_trait = matches!(nested.requirement, SelfRequirement::Bound(_));
                visitor.state.self_req = Some(self.referrer.public_self(&nested.requirement));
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
        let mut facts = SignatureFacts::of(sig);
        // A part with a mark is left as written where the copy leaves the lifetime unconstrained,
        // not where an input keeps it: that is found out for the signatures that such a part may be
        // in.
        if self.referrer.marks_unconstrained(facts.unconstrained()) {
            let copy = visitor.inputs_without_entries(sig);
            facts = facts.in_copy(&mut SignatureScopes(&visitor.state.scopes), sig, &copy);
        }
        for input in sig.inputs.iter_mut() {
            visitor.state.signature = Some(Rc::new(facts.for_input(input)));
            visitor.visit_fn_arg_mut(input);
        }
        if let Some(variadic) = &sig.variadic {
            visitor.recorder().scan(|c| c.visit_variadic(variadic));
        }
        visitor.state.signature = Some(Rc::new(facts));
        visitor.visit_return_type_mut(&mut sig.output);
        visitor.state.signature = None;
        visitor
    }
}

impl<'r, N: FnMut(&SelfRequirement) -> Option<Type>> VisitMut for Visitor<'r, N> {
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
            projector: EntryProjector {
                projection: self.projection,
                // In a nested item there is no host: `Self` is the item's own.
                self_ty: self.replaced_self(),
                failed: &self.failed,
                nested,
                nested_self: self.nested_self.as_deref(),
            },
            enclosing: Enclosing::default(),
            active: Vec::new(),
            recorder: self.recorder(),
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
        let elision = before_fold(i, self.replaced_self(), &self.state.scopes[..]);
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
        after_fold(i, elision, &self.state.scopes[..]);
    }
    fn visit_type_param_mut(&mut self, i: &mut TypeParam) {
        let defaults = self.state.defaults;
        if matches!(defaults, Defaults::Plain | Defaults::OwnTraitDefault) {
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
            self.state.defaults = Defaults::OwnTraitDefault;
            self.visit_type_mut(default);
            self.state.defaults = Defaults::OwnTrait;
        } else {
            // The default is looked up without `Self`: see `Defaults::WithoutSelf`.
            let nested_type = self.nested_type();
            let self_req = self.state.self_req.take();
            let own = self.state.scopes.last().cloned();
            if let Some(scope) = self.state.scopes.last_mut() {
                scope.set_self(None);
                if nested_type {
                    scope.without_self();
                }
            }
            self.visit_type_mut(default);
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
            visitor.visit_path_mut(path);
        }
        // A part cut from the self type applies in it only.
        visitor.state.place.in_self_type = true;
        visitor.visit_type_mut(&mut i.self_ty);
        visitor.state.place.in_self_type = false;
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
    fn visit_path_mut(&mut self, i: &mut Path) {
        self.recorder().path(i);
        syn::visit_mut::visit_path_mut(self, i)
    }
    fn visit_lifetime_mut(&mut self, i: &mut Lifetime) {
        self.recorder().lifetime(i);
        syn::visit_mut::visit_lifetime_mut(self, i)
    }
    fn visit_macro_mut(&mut self, i: &mut Macro) {
        self.recorder().macro_call(i);
        syn::visit_mut::visit_macro_mut(self, i)
    }
    fn visit_expr_mut(&mut self, i: &mut Expr) {
        self.recorder().expr(i);
        syn::visit_mut::visit_expr_mut(self, i)
    }
    fn visit_expr_path_mut(&mut self, i: &mut ExprPath) {
        self.recorder().qualified(i.qself.as_ref(), &i.path);
        syn::visit_mut::visit_expr_path_mut(self, i)
    }
    fn visit_expr_struct_mut(&mut self, i: &mut ExprStruct) {
        self.recorder().qualified(i.qself.as_ref(), &i.path);
        syn::visit_mut::visit_expr_struct_mut(self, i)
    }
    fn visit_pat_mut(&mut self, i: &mut Pat) {
        self.recorder().pat(i);
        syn::visit_mut::visit_pat_mut(self, i)
    }
    fn visit_pat_ident_mut(&mut self, i: &mut PatIdent) {
        self.recorder().pat_ident(i);
        syn::visit_mut::visit_pat_ident_mut(self, i)
    }
    fn visit_pat_struct_mut(&mut self, i: &mut PatStruct) {
        self.recorder().qualified(i.qself.as_ref(), &i.path);
        syn::visit_mut::visit_pat_struct_mut(self, i)
    }
    fn visit_pat_tuple_struct_mut(&mut self, i: &mut PatTupleStruct) {
        self.recorder().qualified(i.qself.as_ref(), &i.path);
        syn::visit_mut::visit_pat_tuple_struct_mut(self, i)
    }
    fn visit_item_mut(&mut self, i: &mut Item) {
        self.recorder().item(i);
        syn::visit_mut::visit_item_mut(self, i)
    }
    fn visit_item_use_mut(&mut self, i: &mut ItemUse) {
        self.recorder().item_use(i);
        syn::visit_mut::visit_item_use_mut(self, i)
    }
    fn visit_item_macro_mut(&mut self, i: &mut ItemMacro) {
        self.recorder().item_macro(i);
        syn::visit_mut::visit_item_macro_mut(self, i)
    }
    fn visit_impl_item_mut(&mut self, i: &mut ImplItem) {
        if let ImplItem::Verbatim(tokens) = i {
            self.recorder().tokens(|| tokens.clone());
        }
        syn::visit_mut::visit_impl_item_mut(self, i)
    }
    fn visit_trait_item_mut(&mut self, i: &mut TraitItem) {
        if let TraitItem::Verbatim(tokens) = i {
            self.recorder().tokens(|| tokens.clone());
        }
        syn::visit_mut::visit_trait_item_mut(self, i)
    }
    fn visit_foreign_item_mut(&mut self, i: &mut ForeignItem) {
        if let ForeignItem::Verbatim(tokens) = i {
            self.recorder().tokens(|| tokens.clone());
        }
        syn::visit_mut::visit_foreign_item_mut(self, i)
    }
    fn visit_attribute_mut(&mut self, i: &mut Attribute) {
        self.recorder().attribute(i);
        syn::visit_mut::visit_attribute_mut(self, i)
    }
    fn visit_file_mut(&mut self, i: &mut File) {
        // The items of a file are declared together, as those of a module.
        let mut visitor = self.clone();
        visitor.shadow_items(i.items.iter());
        syn::visit_mut::visit_file_mut(&mut visitor, i)
    }
    fn visit_block_mut(&mut self, i: &mut Block) {
        let mut visitor = self.clone();
        visitor.shadow_items(i.stmts.iter().filter_map(|stmt| match stmt {
            Stmt::Item(item) => Some(item),
            _ => None,
        }));
        for stmt in i.stmts.iter_mut() {
            visitor.visit_stmt_mut(stmt);
        }
    }
}

// The serialized form of a Referrer, as its `ToTokens` writes it and its `Parse` reads it:
//
//     referrer    = tag [parts] [removed] [count] group .. [errors]
//     tag         = "type-leak-format-N"        (N is `FORMAT_VERSION`)
//     parts       = [ part , .. ]               (only if there is a part)
//     part        = KIND ( CAUSE ) id [whole] [sig ( mark )] [predicate] [self_type] [in ( Type ) id]
//                                               (with `whole`, `sig`, `self_type` or `in`)
//     mark        = elided | 'x , ..
//     removed     = removed [ N , .. ]          (only if an entry is removed)
//     count       = the number of groups        (only if it is not 1)
//     group       = [# id] [declaration] ( Type , .. )
//     declaration = [< generics > where .. ; | declared < params > where .. ;]
//                   [Self : path ; | Self = Type ; | Self pub = Type [where ..] ; | Self ;]
//                   [Self : 'a + 'b ;]
//                   [type G < 'b > where Self : 'b ; ..]
//     errors      = @ [ { error } .. ]          (only if there is an error)
//     error       = ( SYNTAX ) Reason "message" notes [help] [value] [default] [assumptions [..]]
//
// - The groups hold the entries that are left in the order of their indices: a group is a run of the
//   entries of one context. A context is declared by its first group. Its other groups (the
//   entries of a context need not be together) have no declaration: `[# id] ( Type , .. )`.
// - `removed [ N , .. ]` lists the indices of the entries that `Referrer::assume()` removed, strictly
//   rising. A removed entry is not written, and keeps its index: the entries in the groups take, in
//   order, the indices that are not listed, so no `KEY` changes. An index must be one of the
//   entries (those of the groups and the removed ones), and the list is not empty. A context whose
//   entries are all removed is not written, unless it is the top-level context of a scope
//   (`declared`) or the context of a part.
// - `# id` is written only if `id` is not the one after that of the group before (the first group
//   is expected to have `0`).
// - A context with no entry has one group, `()`, before the first group of a larger id.
// - `< generics > where .. ;` is the generics of the context in their canonical form (sorted, the
//   bounds of a parameter in its own, no defaults). The top-level context of a scope writes
//   `declared < params > where .. ;` instead: the generics of the item as written (their order,
//   kinds, defaults, bounds and where clause), with `<` `>` when there are no parameters. The
//   parser computes the canonical form from it, and refuses a declaration that has both. The
//   generics as written are part of the identity of the context.
// - `Self pub = Type` is the `Self` of a `pub` struct, enum or union (`SelfRequirement::Public`),
//   and its `where` clause holds the outlives bounds that rustc infers for the type
//   (`Context::implied`), as `T: 'a` and `'b: 'a`, sorted.
// - The `KIND ( CAUSE )` of a part is the kind of its syntax (`type`, `trait`, `expr`, `macro`,
//   `lifetime`, `unknown`, `unreadable`) and the syntax; its `id` is that of its context, and
//   after `in ( Type )` that of the context of its anchor. A bracket cannot start a group, so
//   `parts` needs no marker. The count lets other tokens follow the Referrer.
// - `self_type` is a part cut from the self type of an impl: the visitor leaves it as written only
//   while it visits the self type (`visit_item_impl_mut()`), whole or not, and finds the same
//   tokens and context elsewhere an entry. A type whose head alone conflicts, with no anchor, mark
//   or place, is no part (no entry has its tokens and context), and the parser refuses it.
// - The errors that remain follow the groups, in the order found. In an error, `notes` is
//   `[ ( tokens ) "note" , .. ]`, even if empty, `Reason` is one of `NotAType`, `ElidedLifetime`,
//   `ImplTrait`, `Inferred`, `UnknownTrait`, `UnconstrainedLifetime`, `UnknownKind`, `BoundCycle`,
//   `DefaultNeedsItself`, `ConstWithoutSlot`, `Unreadable`, and each assumption is
//   `resolves ( PATH )`, `is_type ( PATH )`, `projection ( Type )` or `tokens ( .. )`. The parser
//   refuses any other word in an error (`id`, `part` and `inner` too).

const FORMAT_TAG_PREFIX: &str = "type-leak-format-";

impl Referrer {
    /// The version of the token form of a [`Referrer`].
    ///
    /// The tokens start with the tag `"type-leak-format-N"`. [`Parse`] refuses tokens of another
    /// version (older or newer) or with no tag. So the macros of both crates must use a `type-leak`
    /// with the same `FORMAT_VERSION`.
    // Bump by hand when an old serialized Referrer would behave differently: the syntax, what a
    // context holds, how enclosing lifetimes pass on, which paths are associated type paths, or how
    // an entry is found. Docs and error texts need no bump.
    //
    // 1: first tagged, contexts carry the bounds enclosing types imply.
    // 2: modules are contexts (`mod 3 ;`, `mod { .. } ;`), no `Self = # 0 ;`.
    // 3: the top-level context of a scope keeps what `Self` means and the module the scope is in,
    //    for `Referrer::visitor()`.
    // 4: it keeps `Self` also when an outer bound was rewritten for it (`T: Tr<Self>` as
    //    `T: Tr<S<T>>`). The tokens look the same, but the data of 3 would not find those entries
    //    the same way.
    // 5: the context of `&'a Self::A` in a trait has the where predicate `Self::A: 'a`, which the
    //    Referrer computes for a copy too, so the entries of 4 are not found.
    // 6: so has that of `&'a T::A` or `&'a <T as Tr>::A` with `T` a generic (`T::A: 'a`, and no
    //    `T: 'a`).
    // 7: so have those of `&'a <Self as Tr<..>>::A` and `&'a Self::A<'b>` (the predicate, and no
    //    `'b: 'a` or `T: 'a`), and of a `Self::A` that a where clause equates (what it equals is
    //    mentioned); no projection of `Self` records `Self: 'a` any more.
    // 8: the top-level context of a trait scope carries its generic associated types with outlives
    //    (`type G<'b> where Self: 'b ;`), and the context of an entry that names one has what its
    //    where clause requires (`Self: 'x`), as the Referrer computes it for a copy.
    // 9: the Referrer computes the context of a type from the first segment of a relative path
    //    only, so `inner::U` next to a generic `U` is found.
    // 10: the Referrer finds an entry of no module that names a generic of its context also where
    //    the copy declares an item of the same name (`crate::base::B1<X>` next to `fn f<X>` in a
    //    module that declares `X`).
    // 11: the context of an entry that does not name the `Self` of a struct, an enum or a union
    //    nested in the analyzed syntax, but has a bound that does, is `Self ;` (any type), and the
    //    Referrer finds it only in the item that declares that `Self`.
    // 12: an absolute type that names the `Self` of such an item is no optional entry any more (it
    //    is copied as written, so its `Self` is the copy's own), and a strict Referrer replaces
    //    less.
    // 13: the default of a parameter of a trait nested in the analyzed syntax is looked up with the
    //    trait's `Self` too (`U = Rel<T>` with `T: AsRef<Self>`), and that of the item itself
    //    without `Self`, as the Leaker analyzes it.
    // 14: the context of an entry in the default of a parameter of a struct, an enum or a union
    //    nested in the analyzed syntax has no bound of the generics that names the item's `Self`
    //    (`U = Wrap<T>` with `T: Clone + AsRef<Self>` is `T: Clone`, any type), which the Referrer
    //    computes for a copy, so the entries of 13 are not found the same way; and an entry that
    //    is for any type may name `Self` in its type (`NestedSelfInBounds`), which the Referrer
    //    finds too.
    // 15: the context of an entry leaves out a bound of a generic that names the generic in the
    //    arguments of its path (`T: Fn(Alias<T>)`), if another bound of it fixes an associated
    //    type (`T: Iterator<Item = u8>`), which the Referrer computes for a copy, so the entries of
    //    14 are not found the same way.
    // 16:
    //    - The Referrer carries the types that the Leaker copies as written, the parts (see the
    //      grammar above), and the visitor does not look each up as an entry; in a `whole` one
    //      nothing is looked up. A part that is whole, has an anchor or a mark is needed by the
    //      copy; a type copied as written whose head alone conflicts is a part too if an error is
    //      about it, but the visitor does not look at it until `LeakerResult::ignore()` makes it
    //      whole (an entry of its tokens and context would have the same conflict, and the types
    //      in it are replaced as any entry is). A part that a signature made has a mark:
    //      `sig ('x)`, the method lifetimes of the type that the output names and no bound does
    //      (E0195), where the copy leaves one unconstrained: only types leaked whole hold it, and
    //      no input keeps it as written; `sig (elided)`, the signature relies on elision (E0106).
    //      It is left only in the arguments of a signature that has the same fault, which the
    //      Referrer computes at each.
    //    - The context of an entry that depends on `Self` only through a bound or an outlives
    //      predicate (`Self: 'x`) keeps whole the bounds of the generics that the description of
    //      `Self` names (`Tr<T>`) and leaves out those of the others (15 kept all), which the
    //      Referrer computes for a copy.
    //    - The context of an entry has the bounds that a scope inside the item (a method, a generic
    //      associated type) writes on a generic of the item (`fn m(&self, a: Cl<T>) where T:
    //      Clone` gives `<T: Clone>`), which the Referrer computes for a copy.
    //    - A `LeakerResult` writes its errors after the Referrer as `@ [ {error} .. ]`, in one
    //      bracket group, so that a brace group after it is left to the caller.
    //    - An entry carries no list of the crates it names (15 wrote `@[a, b]` before its type)
    //      and no mark of its kind (it was `[?] Type`, `?` for an optional one), so it is `Type`:
    //      the Referrer does not tell a kind, and every entry is replaced.
    //    - The groups follow the entries in the order of their indices, which the parser keeps: a
    //      context whose entries are not together (the required ones come first) is declared by
    //      its first group and written again as `[# id] ( .. )`, and the number before the groups
    //      is the number of groups.
    //    - An error writes each of its paths with its kind (`paths [type (Rel), trait (Tr), ..]`;
    //      a path of unknown kind is `unknown (p)`).
    //    - An error writes what it is about in the Referrer, for `LeakerResult::ignore()`: the part
    //      (`part N`) or the entry (`entry N`), the errors inside the part (`inner [N, ..]`, each
    //      written with its `id N`).
    //    - An entry that `LeakerResult::ignore()` removed is written `- Type` in its group: it
    //      keeps its index, has no impl, and the copy writes its type as written.
    //    - The top-level context of a scope carries the generics of the item as written
    //      (`declared < .. > ;`, see the grammar above), for `Referrer::complete_args()`, in place
    //      of its canonical generics, which the parser computes from them. They are part of the
    //      identity of the context, so that two traits with the same canonical generics and
    //      other declarations (`<T, U = u8>` and `<T, U = u16>`) are two contexts: the top-level
    //      context of a scope is no more the context of an entry that has its generics, and the
    //      ids of the contexts that come after it are one more.
    //    - Modules are no contexts any more: a declaration has no `mod id ;` and no
    //      `mod { path = [..], hint = "..", parent = id } ;` (2 brought them), and a context is no
    //      module's, so the entries of 15 that a module keys are not found.
    //    - Not serialized: the Repeater has one `KEY: u128` (`Projection::key()`) instead of
    //      `ID: u64, NTH: usize`, and a `U64` slot instead of the `U128` one (a `u128` const goes
    //      in `KEY`), so the impls and projections of 15 do not match.
    // 17: The copies of 16 do not match the impls:
    //    - The Repeater is a module of 17 traits and a projection macro (`repeater_definition()`).
    //      The copy writes each entry as a call of the macro,
    //      `CRATE::MODULE_proj!(D0 D1 D2 D3 HOST KEY (ARGS))` (the macro is at the root of
    //      crate A: `CRATE` is the first name of the module's path, `MODULE` its last one, so a
    //      module in `crate::detail` has `crate::MODULE_proj`): the digits are the base-6 digits
    //      (the least significant first) of the finalizer of splitmix64 of the id and the entry,
    //      which the arms of the macro map to a trait; HOST is what `Self` is for an entry that
    //      needs it, else `()`, as one token tree (`()`, `Self` or a name as it is, any other
    //      type in parentheses); ARGS are the elements of the tuple of 16, each with a comma, in
    //      one parenthesized tuple. The digits, HOST, KEY and ARGS are flat tokens, matched by
    //      arms of a fixed width (`0 0 $x0:tt $x1:tt $h:tt $k:tt $a:tt`).
    //    - A const of a type with a slot is `CRATE::MODULE_proj!(@const PRIM VALUE)` in ARGS, which
    //      the macro writes in the slot of `Repeater0`, as the impls do.
    //    - `ImplSelf` is gone: an entry whose call has the host `()` (it needs no `Self`, or it is
    //      of a `pub` item's own `Self`) has an impl `impl<..> TRAIT<..> for ()` in the trait of
    //      its digits, with no parameter for `Self`; a bucket type or a marker is never the self
    //      type.
    //    - `Self pub = Type [where ..] ;` (the only change of the tokens): the `Self` of a `pub`
    //      struct, enum or union. Its entries' impls write the type for `Self` and are for `()`,
    //      so HOST is `()`; `Self: 'a` is `&'a (..)` of the lifetime and type arguments of
    //      the type, and each outlives bound of the `where` clause (what rustc infers for the type)
    //      adds `&'a T` or `&'a &'b ()` after the other elements.
    //    - Serialized: a context with a const parameter whose type has no slot (an alias) has no
    //      entries: the parser refuses them, as no impl or call could be written for them.
    //    - Serialized: an error writes the syntax that it is about as `( SYNTAX )`, without a kind,
    //      and what the copy assumes as `assumptions [resolves (P), projection (T), tokens (..)]`
    //      in place of `paths [type (P), ..]` (`Cause` gave way to `Assumption`); the parser
    //      refuses the old words.
    //    - Serialized: the reason of an error names what keeps its part from being an entry:
    //      `NotAType`, `ElidedLifetime`, `ImplTrait`, `Inferred`, `UnknownTrait`,
    //      `UnconstrainedLifetime`, `UnknownKind`, `BoundCycle`, `DefaultNeedsItself`,
    //      `ConstWithoutSlot`, `Unreadable`. The parser refuses the names of 16 (`RelativePath`,
    //      `MaybeConst`, `SelfProjection`, `UnnameableSelf`, `SelfInDefault`,
    //      `NestedSelfInBounds`, `UnprovableBound`, `SelfInTraitPredicate`, `SelfInImplSelfType`,
    //      `SelfWithoutMeaning`). No error is about an entry any more, so an error has no
    //      `entry N` and a group no `- Type` (an entry that `LeakerResult::ignore()` removed): the
    //      parser refuses both.
    //    - Serialized: a part always has a context. The word `unwritable` in its place (a part
    //      whose context names the `Self` of another scope, which only Rust that rustc refuses
    //      makes, E0401) is gone, and the parser refuses it.
    //    - Serialized: a part cut from the self type of an impl (the type at fault in a bound that
    //      names `Self`, or whose bound names a leaked type while `Self` is in a predicate) has the
    //      word `self_type` after `predicate`, and the visitor leaves it as written only at the
    //      self type of an impl: the same tokens and context in a method are an entry (a head-only
    //      part was inert, and the visitor replaced the self type with that entry).
    //    - Serialized: `removed [N, ..]` after the parts: the entries that `Referrer::assume()`
    //      removed, as tombstones (see the grammar above). They keep their indices, so the `KEY`s of
    //      the other entries stay, and the groups do not write them.
    //    - Serialized: the errors are part of the Referrer (`LeakerResult` is gone): they follow
    //      the groups as `@ [ { error } .. ]`, as `LeakerResult` wrote them, and a Referrer
    //      without errors is written as before. An error has no `id N`, `part N` or
    //      `inner [N, ..]` (`LeakerResult::ignore()` is gone), and a type whose head alone
    //      conflicts is no part (16 wrote it for the `part N` of an error, inert): the parser
    //      refuses those words and such a part.
    //
    // Not serialized, but both macros must agree on it: the hash and its digits, the grammar of
    // the call, the layout of `Projection::key()`, and the slots of `repeater_definition()` and
    // `slot_const()` (which const type goes where) must not change without a bump. The number of
    // traits and the partition of the digits are crate A's alone (its impls and its macro come
    // from `digit_patterns()`), but a change still needs a bump: a Referrer does not say which
    // module wrote it.
    pub const FORMAT_VERSION: u32 = 17;
}

/// Reads a [`Referrer`] that [`ToTokens`] wrote, with its errors. The entries keep their
/// [`EntryId`]s.
///
/// It reads only the Referrer, and leaves the tokens after it (a brace group, for example). Fails
/// if the format tag ([`Referrer::FORMAT_VERSION`]) is missing or different, or if the tokens are
/// not a valid Referrer.
impl Parse for Referrer {
    fn parse(input: parse::ParseStream) -> Result<Self> {
        read_tag(input)?;
        let (parts, part_contexts) = read_parts(input)?;
        let removed = read_removed(input)?;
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
    let mut removed: Vec<(Span, usize)> = Vec::new();
    if !peek_word(input, "removed") {
        return Ok(removed);
    }
    input.parse::<Ident>()?;
    if !input.peek(token::Bracket) {
        return Err(input.error("expected `[` after `removed`"));
    }
    let list;
    bracketed!(list in input);
    if list.is_empty() {
        return Err(Error::new(
            list.span(),
            "expected the index of a removed entry in `removed [ .. ]`",
        ));
    }
    while !list.is_empty() {
        let span = list.span();
        let ix = list.parse::<EntryId>()?.index();
        if let Some(&(_, last)) = removed.last() {
            if ix == last {
                return Err(Error::new(
                    span,
                    format!("the entry {} is removed twice", ix),
                ));
            }
            if ix < last {
                return Err(Error::new(
                    span,
                    format!(
                        "the removed entries are not in order: {} comes after {}",
                        ix, last
                    ),
                ));
            }
        }
        removed.push((span, ix));
        if !list.is_empty() {
            list.parse::<Token![,]>()?;
        }
    }
    if peek_word(input, "removed") {
        return Err(input.error("`removed` is written twice: list every removed entry in one"));
    }
    Ok(removed)
}

/// Returns `true` if the next token is the identifier `word`.
fn peek_word(input: parse::ParseStream, word: &str) -> bool {
    input
        .cursor()
        .ident()
        .map_or(false, |(ident, _)| ident == word)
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
    if peek_word(input, "declared") {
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
        input.parse::<Ident>()?;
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
        let mut mark = None;
        let (mut whole, mut in_predicate, mut self_type) = (false, false, false);
        // `whole`, `sig (..)`, `predicate` and `self_type`, in this order: what the words so far
        // allow is next.
        let mut stage = 0;
        while stage < 4 && input.peek(Ident) {
            // After `predicate` only `self_type` may come, and the caller reads what follows.
            if stage == 3 && input.fork().parse::<Ident>()? != "self_type" {
                break;
            }
            let word: Ident = input.parse()?;
            match (word.to_string().as_str(), stage) {
                ("whole", 0) => {
                    whole = true;
                    stage = 1;
                }
                ("sig", 0 | 1) => {
                    let content;
                    parenthesized!(content in input);
                    mark = Some(content.parse()?);
                    stage = 2;
                }
                ("predicate", 0..=2) => {
                    in_predicate = true;
                    stage = 3;
                }
                ("self_type", 0..=3) => {
                    self_type = true;
                    stage = 4;
                }
                _ => {
                    let expected = match stage {
                        0 => "expected `whole`, `sig`, `predicate`, `self_type`, `in` or `,`",
                        1 => "expected `sig`, `predicate`, `self_type`, `in` or `,`",
                        _ => "expected `predicate`, `self_type`, `in` or `,`",
                    };
                    return Err(Error::new(word.span(), expected));
                }
            }
        }
        // The anchor: the type that owns the cause of the conflict, in its context.
        let mut within = None;
        if input.parse::<Option<Token![in]>>()?.is_some() {
            let anchor;
            parenthesized!(anchor in input);
            within = Some((anchor.parse()?, input.parse()?));
        }
        // A type whose head alone conflicts is no part: no entry has its tokens and context.
        if !whole && mark.is_none() && !self_type && within.is_none() {
            return Err(Error::new(
                span,
                "a part needs `whole`, `sig (..)`, `self_type` or `in (..)`",
            ));
        }
        Ok(PartItem {
            part,
            whole,
            context,
            in_predicate,
            self_type,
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
            self_type,
            within,
            mark,
        } = self;
        let kind = Ident::new(part.kind(), Span::call_site());
        tokens.extend(quote! {
            #kind (#part) #context
            #(if *whole) { whole }
            #(if let Some(mark) = mark) { sig (#mark) }
            #(if *in_predicate) { predicate }
            #(if *self_type) { self_type }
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
        for ix in self.live() {
            let context = self.entry_context(ix);
            match runs.last_mut() {
                Some((last, run)) if *last == context => run.push(ix),
                _ => runs.push((context, vec![ix])),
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
