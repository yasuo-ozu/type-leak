//! What the analysis of the [`Leaker`] found: the [`Checked`] of a type, and the effects of
//! visiting it, which the [`Analysis`] turns into the graph of the entries; and the facts of a
//! signature that the mark of a part is about ([`SignatureFacts`]).

use crate::context::{Context, ContextId, Contexts, SelfRequirement};
use crate::elided::Elision;
#[cfg(doc)]
use crate::error::Assumption;
use crate::error::{report, ErrorItem, Reason, Syntax};
use crate::graph::{NodeKey, TypeGraph};
#[cfg(doc)]
use crate::leaker::Leaker;
use crate::result::Place;
use crate::util::{
    binder_declares, has_lifetime, has_lifetime_bound, ident_name, is_named, is_whole_reference,
    names_in, push_once, same_lifetime, tokens_text, trait_object_of,
};
#[cfg(doc)]
use crate::view::View;
use proc_macro2::TokenStream;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use syn::visit::Visit;
use syn::{
    FnArg, GenericArgument, Ident, Lifetime, Macro, Path, PathArguments, ReturnType, Signature,
    Type, TypeGroup, TypeParamBound, TypeParen, TypePath, TypePtr, TypeSlice,
};
use template_quote::ToTokens;

/// What [`View::check()`] found in a type: the syntax that makes it need to be leaked, and the
/// syntax that keeps it from being leaked, each as written, with its spans.
///
/// The first of `must` is usually the syntax of the [`ErrorItem`] that reports a conflict
/// ([`ErrorItem::syntax`](crate::ErrorItem::syntax)).
///
/// - Both empty: the copy writes the type as written.
/// - Only `must`: leak the type if `is_own` (`MyType`), else only its parts (`(MyType, Rel)`).
/// - Only `impossible`: the type cannot be leaked, and need not be (`impl ::path::Trait`).
/// - Both: a conflict (`MyType<'_>`). Unless `is_own`, the parts can be leaked instead.
///
/// `Self` where it has no meaning is in `impossible` too. A type with a relative path that names it
/// is a conflict, and the copy writes it as written; rustc reports the `Self`, so the conflict is
/// no error if nothing else keeps the type from being leaked whole.
///
/// ```
/// # use type_leak::*;
/// # use syn::*;
/// let mut leaker = Leaker::new();
/// let (_, (rel, conflict)) = leaker.enter_generics(&Generics::default(), |view| {
///     (view.check(&parse_quote!(Rel)), view.check(&parse_quote!(Rel<'_>)))
/// });
/// // Leak `Rel`, the path of the type itself.
/// assert!(rel.is_own && rel.must.len() == 1 && rel.impossible.is_empty());
/// // `Rel<'_>` is a conflict: its path depends on where it is written, and `'_` cannot be leaked.
/// assert_eq!(conflict.must[0].to_string(), "Rel < '_ >");
/// assert_eq!(conflict.impossible[0].to_string(), "'_");
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CheckResult {
    /// The syntax that depends on where it is written (`A` and `B` in `::path::Wrap<A, B>`): the
    /// outermost first, then in order of appearance. In a conflict, the paths inside a type that is
    /// leaked alone are not listed.
    pub must: Vec<TokenStream>,
    /// The syntax that cannot be leaked (an elided lifetime, `impl Trait`, a `Self` that has no
    /// meaning), in order of appearance, or the const parameters of the context whose type is not
    /// a primitive type (`const N: Size`).
    pub impossible: Vec<TokenStream>,
    /// `true` if the type is leaked whole, so a conflict cannot be solved by leaking its parts
    /// (`MyType<'_>`); `false` if `must` is empty or only the parts are leaked
    /// (`::path::Wrap<'_, MyType>`). A bare identifier argument counts as syntax of the type that
    /// holds it, so `::ext::W<Rel>` is leaked whole
    /// ([Bare identifiers and consts](crate::Leaker#bare-identifiers-and-consts)).
    pub is_own: bool,
    /// `true` if the type is only a type of another crate (`::path::X`): it holds nothing of its
    /// own in `must`. It is an entry unless a rule vouches for its path ([`Allow`](crate::Allow)).
    /// `must` holds only the syntax in its parts.
    pub optional: bool,
    /// Explains the conflict where `must` and `impossible` do not (why `Self` cannot be leaked, or
    /// has no meaning). The error shows it first.
    pub note: Option<String>,
    /// What to write instead. If it is `None`, the [`ErrorItem`] suggests the absolute path of the
    /// first of `must` ([`ErrorItem::help`](crate::ErrorItem::help)).
    pub help: Option<String>,
    /// The message of the [`ErrorItem`] if the fault is not a relative path. If it is `None`, the
    /// message is `use absolute path: '..'`, and the notes of the error say why the type cannot
    /// be leaked whole (`MyType<'_>`, E0106).
    pub headline: Option<String>,
}

/// What the analysis found in a type ([`CheckResult`], with the causes by their kind): the causes
/// that make it need to be leaked, those that keep it from being leaked, and, for a conflict that
/// is an error, what the error needs ([`report()`](crate::error::report)).
#[derive(Clone, Debug)]
pub(crate) struct Checked {
    /// See [`CheckResult::must`].
    pub(crate) must: Vec<Syntax>,
    /// See [`CheckResult::impossible`].
    pub(crate) impossible: Vec<Syntax>,
    /// What each cause of `impossible` is, in the same order: the [`Reason`] of the error.
    pub(crate) obstacles: Vec<Obstacle>,
    /// See [`CheckResult::is_own`].
    pub(crate) is_own: bool,
    /// See [`CheckResult::optional`].
    pub(crate) optional: bool,
    /// See [`CheckResult::note`].
    pub(crate) note: Option<String>,
    /// See [`CheckResult::help`].
    pub(crate) help: Option<String>,
    /// See [`CheckResult::headline`].
    pub(crate) headline: Option<String>,
    /// The cause of the [`ErrorItem`] if it is not the first of `must` (the default of a parameter
    /// that names `Self` is reported whole, with the note at the `Self` in it).
    pub(crate) cause: Option<Syntax>,
    /// The [`Reason`] that goes with `headline`. If it is `None`, the reason is that of the
    /// `obstacles` ([`Checked::reason()`]).
    pub(crate) reason: Option<Reason>,
    /// The obstacle that `note` tells and no cause of `impossible` holds: a `for<..>` lifetime or an
    /// elided one that keeps the types in the type from being leaked alone, so the type would be
    /// leaked whole for them. It counts after the obstacles.
    pub(crate) advice_obstacle: Option<Reason>,
    /// The part that the conflict leaves as written, if the Referrer has to know it.
    pub(crate) part: Option<Part>,
    /// Where the conflict was found ([`ErrorItem::place`]). Set where it is recorded as an error.
    pub(crate) place: Place,
    /// The relative paths that the copy writes as they are, with their kinds and without their
    /// arguments: the heads of the type that conflicts (the [`Assumption::Resolves`] of
    /// [`ErrorItem::assumptions`]).
    pub(crate) paths: Vec<Syntax>,
    /// Which conflict this is, and inside which, so that
    /// [`LeakerResult::ignore()`](crate::LeakerResult::ignore) finds them in the result.
    pub(crate) origin: Origin,
    /// The const parameters whose type has no slot that keep the type from being an entry
    /// ([`Reason::ConstWithoutSlot`]): each gets an error of its own too.
    pub(crate) without_slot: Vec<Ident>,
}

/// What keeps a type from being leaked whole, as a cause of [`Checked::impossible`] records
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Obstacle {
    /// The reason of the error. `None` for a fault that rustc reports in crate A (a `Self` without
    /// meaning, E0411, E0401; `Self` in the default of a parameter of a struct, E0735): no error.
    pub(crate) reason: Option<Reason>,
    /// A bare identifier beside it is an error, not leaked as a type (`Impossibles` in
    /// analyze.rs); the reason of an error is that of the first hard obstacle, if there is one.
    pub(crate) hard: bool,
}

impl Obstacle {
    /// A hard obstacle with the error `reason`.
    pub(crate) fn hard(reason: Reason) -> Self {
        Self {
            reason: Some(reason),
            hard: true,
        }
    }

    /// A soft obstacle with the error `reason`.
    pub(crate) fn soft(reason: Reason) -> Self {
        Self {
            reason: Some(reason),
            hard: false,
        }
    }

    /// A soft obstacle that rustc reports in crate A: no error.
    pub(crate) fn rustc() -> Self {
        Self {
            reason: None,
            hard: false,
        }
    }
}

/// What links a conflict to the others and to the Referrer.
#[derive(Clone, Debug, Default)]
pub(crate) struct Origin {
    /// Names the conflict: its clones share it, and no other conflict has it. Only the address is
    /// compared.
    pub(crate) token: Rc<()>,
    /// The `token` of the conflict that holds this one inside its part: the innermost one.
    pub(crate) outer: Option<Rc<()>>,
}

/// A type that the Leaker copies as written, which the Referrer must not look up as an entry. It
/// becomes a [`PartItem`] when its effect is applied, if it is [`recorded()`](Part::recorded), or
/// when an error is about it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Part {
    /// The type, as a [`Syntax::Type`], or the bound whose trait path conflicts (it is no type, and
    /// whole).
    pub(crate) cause: Syntax,
    /// Nothing in it is leaked (`Wrap<N>` with a bare `N` that may be a const, a reference, a type
    /// in a predicate of the item, a type that holds a trait object that takes its lifetime from
    /// it). Else only its own path is written as it is, and the analysis went on inside it.
    pub(crate) whole: bool,
    /// The context that an entry of it would have.
    pub(crate) context: Context,
    /// In a bound or where predicate of the item (`Position::env_depth > 0`).
    pub(crate) in_predicate: bool,
    /// Cut from the self type of an impl (`cut_conflicts()`): left as written only there, not
    /// where an entry of the same type and context is written elsewhere.
    pub(crate) self_type: bool,
    /// The innermost type around it that owns the cause of the conflict, with its context
    /// ([`anchor_parts()`]); the part is left as written only inside it.
    pub(crate) within: Option<(Type, Context)>,
    /// The signature that made it a part, if one did.
    pub(crate) mark: Option<SignatureMark>,
    /// The primitive names in a whole part, which the copy writes as they are
    /// ([`Leaker::assertions()`]).
    pub(crate) primitives: Vec<Ident>,
}

impl Part {
    /// A part with no anchor and no mark.
    pub(crate) fn new(
        cause: Syntax,
        whole: bool,
        context: Context,
        in_predicate: bool,
        primitives: Vec<Ident>,
    ) -> Self {
        Self {
            cause,
            whole,
            context,
            in_predicate,
            self_type: false,
            within: None,
            mark: None,
            primitives,
        }
    }

    /// The part as the Referrer carries it, with its contexts interned.
    pub(crate) fn item(&self, contexts: &mut Contexts) -> PartItem {
        PartItem {
            part: self.cause.clone(),
            whole: self.whole,
            context: contexts.intern(self.context.clone()),
            in_predicate: self.in_predicate,
            self_type: self.self_type,
            within: self
                .within
                .as_ref()
                .map(|(ty, context)| (ty.clone(), contexts.intern(context.clone()))),
            mark: self.mark.clone(),
        }
    }

    /// Returns `true` if the Referrer needs to know the part: it is whole, or only its anchor,
    /// signature or place (the self type of an impl) tells it from an entry. Any other part has no
    /// entry of the same tokens and context, so the visitor finds nothing to replace at its head
    /// anyway.
    fn recorded(&self) -> bool {
        self.whole || self.within.is_some() || self.mark.is_some() || self.self_type
    }
}

/// A part that the Referrer leaves as written, with its contexts interned ([`Part::recorded()`];
/// the grammar is above `FORMAT_TAG_PREFIX` in referrer.rs). One that is not recorded is there for
/// an error only, and the visitor skips it until `LeakerResult::ignore()` makes it whole.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PartItem {
    /// A [`Syntax::Type`].
    pub(crate) part: Syntax,
    /// No entry is looked up in it. Else only the type itself is not looked up, and the types in
    /// it are.
    pub(crate) whole: bool,
    /// The context that an entry of it would have.
    pub(crate) context: ContextId,
    /// In a bound or where predicate of the item.
    pub(crate) in_predicate: bool,
    /// The part is left as written only in the self type of an impl.
    pub(crate) self_type: bool,
    /// The type that owns the cause of the conflict, with its context: the part is left as written
    /// only inside it.
    pub(crate) within: Option<(Type, ContextId)>,
    /// The part is left as written only in the arguments of a signature that this covers.
    pub(crate) mark: Option<SignatureMark>,
}

/// The parts that the Referrer leaves as written, in order and distinct, with their positions by
/// hash: finding one compares only those of its hash.
#[derive(Default)]
pub(crate) struct PartList {
    items: Vec<PartItem>,
    index: HashMap<u64, Vec<usize>>,
}

impl PartList {
    fn hash_of(item: &PartItem) -> u64 {
        let mut hasher = DefaultHasher::new();
        item.hash(&mut hasher);
        hasher.finish()
    }

    /// Pushes `item` unless it is there, and returns its position.
    pub(crate) fn push_once(&mut self, item: PartItem) -> usize {
        let items = &mut self.items;
        let bucket = self.index.entry(Self::hash_of(&item)).or_default();
        if let Some(at) = bucket.iter().copied().find(|&at| items[at] == item) {
            return at;
        }
        bucket.push(items.len());
        items.push(item);
        items.len() - 1
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, PartItem> {
        self.items.iter()
    }

    pub(crate) fn into_vec(self) -> Vec<PartItem> {
        self.items
    }
}

/// What a signature must have for a part to be copied as written in it: the fault that the
/// signature gives the type ([`SignatureFacts`]; the grammar is above `FORMAT_TAG_PREFIX` in
/// referrer.rs).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SignatureMark {
    /// The method lifetimes of the type that the output names and no bound does: the copy would
    /// leave one unconstrained (E0195, [`unconstrained_in_copy()`]).
    Unconstrained(Vec<Lifetime>),
    /// The output relies on elision, and the type adds lifetimes to the inputs (E0106).
    Elided,
}

/// The facts about a signature that a [`SignatureMark`] is about, from the signature alone: the
/// Leaker computes them where it makes a part, the Referrer at each signature it visits, adding
/// [`SignatureFacts::in_copy()`].
#[derive(Debug)]
pub(crate) struct SignatureFacts {
    /// The method lifetimes that the output names and no bound does.
    unconstrained: Vec<Lifetime>,
    /// Of `unconstrained`, those that the copy leaves unconstrained: no input keeps them as
    /// written once the leaked types are replaced. `None` where it is not known (the Leaker, which
    /// decides it by its own check).
    in_copy: Option<Vec<Lifetime>>,
    /// What the output keeps by elision, if it relies on it.
    elision: Option<Elision>,
    /// The facts of a probe ([`SignatureFacts::inputs_probe()`]).
    probing: bool,
}

impl SignatureFacts {
    pub(crate) fn of(sig: &Signature) -> Self {
        Self {
            unconstrained: unconstrained_in_output(sig),
            in_copy: None,
            elision: Elision::of_signature(sig),
            probing: false,
        }
    }

    /// The facts for the probe of the inputs of a signature ([`SignatureFacts::in_copy()`]): it
    /// covers no part ([`SignatureFacts::covers()`]), so the visitor takes a part that a signature
    /// made for a leaked type.
    pub(crate) fn inputs_probe() -> Self {
        Self {
            unconstrained: Vec::new(),
            in_copy: None,
            elision: None,
            probing: true,
        }
    }

    /// Returns `true` for the facts of a probe ([`SignatureFacts::inputs_probe()`]).
    pub(crate) fn probing(&self) -> bool {
        self.probing
    }

    /// The facts for the types in `input`, an argument of the signature: elision counts the
    /// lifetimes of each apart ([`Elision::for_input()`]).
    pub(crate) fn for_input(&self, input: &FnArg) -> Self {
        Self {
            unconstrained: self.unconstrained.clone(),
            in_copy: self.in_copy.clone(),
            elision: self
                .elision
                .as_ref()
                .map(|elision| elision.for_input(input_type(input))),
            probing: self.probing,
        }
    }

    /// The facts with the lifetimes that the copy leaves unconstrained, from `copy`: the inputs of
    /// the signature with the leaked types replaced ([`unconstrained_in_copy()`]).
    pub(crate) fn in_copy(
        mut self,
        scope: &mut impl Anchoring,
        sig: &Signature,
        copy: &[FnArg],
    ) -> Self {
        self.in_copy = Some(unconstrained_in_copy(scope, sig, copy));
        self
    }

    /// The method lifetimes that the output names and no bound does.
    pub(crate) fn unconstrained(&self) -> &[Lifetime] {
        &self.unconstrained
    }

    /// The mark of a type that names the lifetimes `named`: those that the output names and no
    /// bound does.
    pub(crate) fn unconstrained_mark(&self, named: &[Lifetime]) -> SignatureMark {
        SignatureMark::Unconstrained(
            self.unconstrained
                .iter()
                .filter(|lifetime| has_lifetime(named, lifetime))
                .cloned()
                .collect(),
        )
    }

    /// Returns `true` if the part with `mark` and `context` has the same fault in this signature,
    /// so it is copied as written in its arguments. Where `in_copy` is known, the copy must leave
    /// one of the mark's lifetimes unconstrained.
    pub(crate) fn covers(&self, mark: &SignatureMark, context: &Context) -> bool {
        match mark {
            SignatureMark::Unconstrained(lifetimes) => {
                lifetimes
                    .iter()
                    .all(|lifetime| has_lifetime(&self.unconstrained, lifetime))
                    && self.in_copy.as_ref().map_or(true, |left| {
                        lifetimes
                            .iter()
                            .any(|lifetime| has_lifetime(left, lifetime))
                    })
            }
            SignatureMark::Elided => self
                .elision
                .as_ref()
                .map_or(false, |elision| !elision.added(context).is_empty()),
        }
    }
}

/// The type of an argument of a signature (of a receiver, the type it stands for).
pub(crate) fn input_type(input: &FnArg) -> &Type {
    match input {
        FnArg::Receiver(receiver) => &receiver.ty,
        FnArg::Typed(arg) => &arg.ty,
    }
}

/// What a scan for the occurrences of a lifetime ([`scan_anchors()`]) found and keeps track of.
pub(crate) struct OutputUse {
    /// The lifetime that the scan looks for.
    pub(crate) lifetime: Lifetime,
    /// Each constraining occurrence in the inputs, as the types from the input down to it.
    pub(crate) anchors: Vec<Vec<usize>>,
    /// The addresses of the types from the input down to the one being scanned.
    chain: Vec<usize>,
    /// An external type that the Leaker does not allow, which the Referrer may replace, holds no
    /// occurrence. Else the occurrences are those that rustc sees as constraining.
    careful: bool,
    /// With `careful`: the types that the scan did not enter, by address.
    pub(crate) stopped: Vec<usize>,
    /// With `careful`: the types that the scan enters although the Referrer may replace them,
    /// because they are no optional entries, by address.
    entered: Vec<usize>,
}

impl OutputUse {
    pub(crate) fn new(lifetime: Lifetime, careful: bool, entered: Vec<usize>) -> Self {
        Self {
            lifetime,
            anchors: Vec::new(),
            chain: Vec::new(),
            careful,
            stopped: Vec::new(),
            entered,
        }
    }
}

/// What a scan for the occurrences of a lifetime ([`scan_anchors()`]) asks about the place it is
/// made in: the analysis of the Leaker, or the scopes of the signature that a Referrer writes.
pub(crate) trait Anchoring {
    /// Returns `true` if `path` is an associated item of a generic in scope or of `Self` (`T::A`).
    fn is_projection(&self, path: &Path) -> bool;

    /// Returns `true` if the Referrer may replace `ty` as an optional entry, so a careful scan
    /// finds no anchor in it (a path of an external crate, an external trait object, an array
    /// whose length names a crate, or a reference to such an object).
    fn is_optional_type(&mut self, ty: &Type) -> bool;
}

/// Scans the inputs of a signature for the occurrences of `lifetime` (see [`scan_anchors()`]).
pub(crate) fn scan_inputs<'a>(
    scope: &mut impl Anchoring,
    inputs: impl IntoIterator<Item = &'a FnArg>,
    lifetime: &Lifetime,
    careful: bool,
    entered: &[usize],
) -> OutputUse {
    let mut used = OutputUse::new(lifetime.clone(), careful, entered.to_vec());
    for input in inputs {
        match input {
            FnArg::Receiver(receiver) => {
                if receiver
                    .lifetime()
                    .map_or(false, |own| same_lifetime(own, lifetime))
                {
                    used.anchors.push(Vec::new());
                }
                scan_anchors(scope, &receiver.ty, &mut used)
            }
            FnArg::Typed(arg) => scan_anchors(scope, &arg.ty, &mut used),
        }
    }
    used
}

/// Finds the occurrences of `used.lifetime` in `ty` that constrain it (not in an associated type
/// path, an array length, `impl Trait` or a type macro), each with its chain of types: it anchors
/// only if no type on it is leaked whole. See [Binder lifetimes](crate::Leaker#binder-lifetimes).
pub(crate) fn scan_anchors(scope: &mut impl Anchoring, ty: &Type, used: &mut OutputUse) {
    let address = ty as *const Type as usize;
    if used.careful && !used.entered.contains(&address) && scope.is_optional_type(ty) {
        used.stopped.push(address);
        return;
    }
    used.chain.push(address);
    match ty {
        Type::Reference(reference) => {
            let lifetime = reference.lifetime.as_ref();
            if lifetime.map_or(false, |lifetime| same_lifetime(lifetime, &used.lifetime)) {
                used.anchors.push(used.chain.clone());
            }
            scan_anchors(scope, &reference.elem, used);
        }
        Type::Ptr(TypePtr { elem, .. })
        | Type::Slice(TypeSlice { elem, .. })
        | Type::Paren(TypeParen { elem, .. })
        | Type::Group(TypeGroup { elem, .. }) => scan_anchors(scope, elem, used),
        Type::Array(array) => scan_anchors(scope, &array.elem, used),
        Type::Tuple(tuple) => {
            for elem in &tuple.elems {
                scan_anchors(scope, elem, used);
            }
        }
        Type::Path(TypePath { qself: None, path }) if !scope.is_projection(path) => {
            if let Some(seg) = path.segments.last() {
                scan_arguments(scope, &seg.arguments, used);
            }
        }
        Type::BareFn(f) if !binder_declares(f.lifetimes.as_ref(), &used.lifetime) => {
            for arg in &f.inputs {
                scan_anchors(scope, &arg.ty, used);
            }
            scan_output(scope, &f.output, used);
        }
        Type::TraitObject(object) => {
            for bound in &object.bounds {
                match bound {
                    TypeParamBound::Trait(bound)
                        if !binder_declares(bound.lifetimes.as_ref(), &used.lifetime) =>
                    {
                        if let Some(seg) = bound.path.segments.last() {
                            scan_arguments(scope, &seg.arguments, used);
                        }
                    }
                    TypeParamBound::Lifetime(lifetime)
                        if same_lifetime(lifetime, &used.lifetime) =>
                    {
                        used.anchors.push(used.chain.clone())
                    }
                    _ => (),
                }
            }
        }
        _ => (),
    }
    used.chain.pop();
}

fn scan_arguments(scope: &mut impl Anchoring, arguments: &PathArguments, used: &mut OutputUse) {
    match arguments {
        PathArguments::AngleBracketed(args) => {
            for arg in &args.args {
                match arg {
                    GenericArgument::Lifetime(lifetime)
                        if same_lifetime(lifetime, &used.lifetime) =>
                    {
                        used.anchors.push(used.chain.clone())
                    }
                    GenericArgument::Type(ty) => scan_anchors(scope, ty, used),
                    GenericArgument::AssocType(binding) => scan_anchors(scope, &binding.ty, used),
                    _ => (),
                }
            }
        }
        PathArguments::Parenthesized(args) => {
            for ty in &args.inputs {
                scan_anchors(scope, ty, used);
            }
            scan_output(scope, &args.output, used);
        }
        PathArguments::None => (),
    }
}

fn scan_output(scope: &mut impl Anchoring, output: &ReturnType, used: &mut OutputUse) {
    if let ReturnType::Type(_, ty) = output {
        scan_anchors(scope, ty, used);
    }
}

/// Pushes the lifetimes that `ty` (an input) keeps constrained as written in the copy. A
/// reference to a trait object without a lifetime bound, or an array, keeps none if `unsure` says
/// the copy may not write the object or the array as it is.
pub(crate) fn kept_lifetimes(
    ty: &Type,
    kept: &mut Vec<Lifetime>,
    unsure: &mut impl FnMut(&Type) -> bool,
) {
    match ty {
        Type::Reference(reference) => {
            let unbounded = trait_object_of(&reference.elem)
                .map_or(false, |object| !has_lifetime_bound(object))
                && unsure(&reference.elem);
            if !unbounded {
                kept.extend(reference.lifetime.clone());
            }
            kept_lifetimes(&reference.elem, kept, unsure);
        }
        Type::Array(array) => {
            if !unsure(ty) {
                kept_lifetimes(&array.elem, kept, unsure)
            }
        }
        Type::Ptr(TypePtr { elem, .. })
        | Type::Slice(TypeSlice { elem, .. })
        | Type::Paren(TypeParen { elem, .. })
        | Type::Group(TypeGroup { elem, .. }) => kept_lifetimes(elem, kept, unsure),
        Type::Tuple(tuple) => {
            for elem in &tuple.elems {
                kept_lifetimes(elem, kept, unsure);
            }
        }
        _ => (),
    }
}

/// The lifetimes that a visit finds, also those in the tokens of a macro.
#[derive(Default)]
pub(crate) struct Lifetimes(pub(crate) Vec<Lifetime>);

impl<'ast> Visit<'ast> for Lifetimes {
    fn visit_lifetime(&mut self, i: &'ast Lifetime) {
        self.0.push(i.clone());
    }
    fn visit_macro(&mut self, i: &'ast Macro) {
        let names = names_in(&i.tokens);
        self.0.extend(
            names
                .iter()
                .filter(|name| name.starts_with('\''))
                .map(|name| Lifetime::new(name, proc_macro2::Span::call_site())),
        );
    }
}

/// Returns the lifetimes that the return type of `sig` mentions, and those that a bound names:
/// `'b: 'c` (both), `T: 'b` and `T: Tr<'b>`. A lifetime in a bound is early-bound.
fn output_and_bounded(sig: &Signature) -> (Lifetimes, Lifetimes) {
    let mut output = Lifetimes::default();
    output.visit_return_type(&sig.output);
    let mut bounded = Lifetimes::default();
    for param in sig.generics.lifetimes() {
        if !param.bounds.is_empty() {
            bounded.0.push(param.lifetime.clone());
        }
        for bound in &param.bounds {
            bounded.visit_lifetime(bound);
        }
    }
    for param in sig.generics.type_params() {
        for bound in &param.bounds {
            bounded.visit_type_param_bound(bound);
        }
    }
    if let Some(where_clause) = &sig.generics.where_clause {
        bounded.visit_where_clause(where_clause);
    }
    (output, bounded)
}

/// The lifetimes of the method `sig` that its output names and no bound does: where only types
/// leaked whole hold them in the inputs, the copy leaves them unconstrained (E0195).
pub(crate) fn unconstrained_in_output(sig: &Signature) -> Vec<Lifetime> {
    let (output, bounded) = output_and_bounded(sig);
    sig.generics
        .lifetimes()
        .map(|param| param.lifetime.clone())
        .filter(|lifetime| has_lifetime(&output.0, lifetime) && !has_lifetime(&bounded.0, lifetime))
        .collect()
}

/// The lifetimes of `unconstrained_in_output()` that some input of the method `sig` anchors
/// ([`scan_anchors()`]) and no input of `copy` does: `copy` is the inputs with the leaked types
/// replaced by types that hold no lifetime.
pub(crate) fn unconstrained_in_copy(
    scope: &mut impl Anchoring,
    sig: &Signature,
    copy: &[FnArg],
) -> Vec<Lifetime> {
    fn anchored<'a>(
        scope: &mut impl Anchoring,
        inputs: impl IntoIterator<Item = &'a FnArg>,
        lifetime: &Lifetime,
    ) -> bool {
        !scan_inputs(scope, inputs, lifetime, false, &[])
            .anchors
            .is_empty()
    }
    unconstrained_in_output(sig)
        .into_iter()
        .filter(|lifetime| {
            anchored(scope, &sig.inputs, lifetime) && !anchored(scope, copy, lifetime)
        })
        .collect()
}

/// A type that may be an entry, which [`Analysis::apply()`] adds to the graph.
pub(crate) struct PendingType {
    /// The type.
    pub(crate) ty: Type,
    /// The address of the type in the visited syntax, which `ty` is a copy of.
    pub(crate) address: usize,
    /// A required entry: its own path is a cause, so it is leaked whole.
    pub(crate) required: bool,
    /// It may be a required entry: it or a part is a cause.
    pub(crate) required_candidate: bool,
    /// An optional entry if the Referrer replaces it: its own path names an external crate.
    pub(crate) optional: bool,
    /// It may be an optional entry: it or a part is `optional`.
    pub(crate) optional_candidate: bool,
    /// The context that an entry of it would have.
    pub(crate) context: Context,
    /// A bare identifier argument that may be a const. Its parent is leaked whole if possible; if
    /// it cannot be because of a hard cause (see `Impossibles`), it is a conflict.
    pub(crate) ambiguous: bool,
    /// It cannot be a required entry, but its components can: the copy would be cyclic, or the
    /// type names the `Self` of a nested item.
    pub(crate) no_required_entry: bool,
    /// Like `no_required_entry` for an optional entry.
    pub(crate) no_optional_entry: bool,
    /// The type is in a bound or where predicate of the item.
    pub(crate) in_predicate: bool,
    /// The relative paths the type depends on, if it is an entry ([`Checked::paths`]).
    pub(crate) paths: Vec<Syntax>,
    /// The primitive names in a type that is leaked whole, which `components` does not hold: they
    /// are assumed if the type is copied as written instead ([`Part::primitives`]).
    pub(crate) primitives: Vec<Ident>,
    /// The effects of the types in it that are leaked on their own.
    pub(crate) components: Vec<Effect>,
    /// For a type leaked whole, the effects of the types in it, which `components` does not hold:
    /// the copy keeps them if the type is copied as written instead.
    pub(crate) inside: Vec<Effect>,
    /// A type in it is not leaked alone, and its meaning depends on this type (a trait object that
    /// takes its lifetime from the path): copied as written, this type is whole.
    pub(crate) adopted: bool,
}

impl PendingType {
    pub(crate) fn new(ty: &Type, context: Context, components: Vec<Effect>) -> Self {
        Self {
            ty: ty.clone(),
            address: ty as *const Type as usize,
            required: false,
            required_candidate: false,
            optional: false,
            optional_candidate: false,
            context,
            ambiguous: false,
            no_required_entry: false,
            no_optional_entry: false,
            in_predicate: false,
            paths: Vec::new(),
            primitives: Vec::new(),
            components,
            inside: Vec::new(),
            adopted: false,
        }
    }

    /// Returns `true` if the type may become an entry, of either kind.
    fn may_be_entry(&self) -> bool {
        self.required_candidate || self.optional_candidate
    }

    /// Returns `true` if a bare identifier argument in it may be a const, so the type is copied
    /// whole where it is copied as written: not a group or parentheses.
    pub(crate) fn holds_bare_ident(&self) -> bool {
        !matches!(self.ty, Type::Group(_) | Type::Paren(_))
            && !(ambiguous_types(&self.inside).is_empty()
                && ambiguous_types(&self.components).is_empty())
    }

    /// Returns `true` if the copy writes the type whole as written, whatever the caller says
    /// ([`PendingType::part()`]).
    fn is_whole(&self) -> bool {
        self.adopted || self.in_predicate || is_whole_reference(&self.ty)
    }

    /// Returns `true` if the copy writes the type whole where it writes it as written instead of
    /// leaking it ([`PendingType::part()`] with a bare identifier in it as the caller's reason).
    pub(crate) fn written_whole(&self) -> bool {
        self.holds_bare_ident() || self.is_whole()
    }

    /// Returns `true` if the type is a required entry, or a reference with a required part, which
    /// is copied whole as written instead of leaked if an obstacle takes it from the graph.
    pub(crate) fn is_must(&self) -> bool {
        self.required_candidate && (self.required || is_whole_reference(&self.ty))
    }

    /// The effects of the types in it: `inside`, then `components`.
    pub(crate) fn into_inner(self) -> Vec<Effect> {
        let mut inner = self.inside;
        inner.extend(self.components);
        inner
    }

    /// The type with its context, as the analysis names an optional entry.
    fn optional_key(&self) -> (Context, String) {
        let ty = &self.ty;
        (self.context.clone(), tokens_text(ty))
    }

    /// The part that the Referrer leaves as written if the type is copied so instead of leaked: a
    /// reference is copied whole, as its parts cannot stand for it ([`is_whole_reference()`]), and
    /// so is a type in a predicate, a type that holds one that depends on it, and one that the
    /// caller says is `whole`.
    pub(crate) fn part(&self, whole: bool) -> Part {
        let whole = whole || self.is_whole();
        let mut primitives = Vec::new();
        if whole {
            primitives = self.primitives.clone();
            primitives.extend(primitive_names(&self.components));
        }
        Part::new(
            Syntax::Type(self.ty.clone()),
            whole,
            self.context.clone(),
            self.in_predicate,
            primitives,
        )
    }
}

impl Checked {
    /// What [`View::check()`] returns: the causes as written.
    pub(crate) fn public(self) -> CheckResult {
        let tokens = |causes: Vec<Syntax>| causes.iter().map(Syntax::to_token_stream).collect();
        CheckResult {
            must: tokens(self.must),
            impossible: tokens(self.impossible),
            is_own: self.is_own,
            optional: self.optional,
            note: self.note,
            help: self.help,
            headline: self.headline,
        }
    }

    /// The conflict of a type leaked whole, with the causes `must`, and `impossible` with their
    /// obstacles. Its reason is that of the obstacles. The caller sets what else it has (`note`,
    /// `help`, `headline`, `paths`).
    pub(crate) fn blocked(must: Vec<Syntax>, impossible: Vec<(Syntax, Obstacle)>) -> Self {
        let (impossible, obstacles) = impossible.into_iter().unzip();
        Self {
            must,
            impossible,
            obstacles,
            is_own: true,
            optional: false,
            note: None,
            help: None,
            headline: None,
            cause: None,
            reason: None,
            advice_obstacle: None,
            part: None,
            place: Place::default(),
            paths: Vec::new(),
            origin: Origin::default(),
            without_slot: Vec::new(),
        }
    }

    /// Like [`Checked::blocked()`], with the error `reason`: the causes of `impossible` are
    /// hard obstacles of it.
    pub(crate) fn conflict(must: Vec<Syntax>, impossible: Vec<Syntax>, reason: Reason) -> Self {
        let impossible = impossible
            .into_iter()
            .map(|cause| (cause, Obstacle::hard(reason)))
            .collect();
        Self {
            reason: Some(reason),
            ..Self::blocked(must, impossible)
        }
    }

    /// The correction of a part copied as written for a fault that another error tells. It has no
    /// cause that depends on the context, so `report()` gives no error for it.
    fn corrected() -> Self {
        Self::blocked(Vec::new(), Vec::new())
    }

    /// Adds `cause`, an `obstacle`, after the others.
    pub(crate) fn push_impossible(&mut self, cause: Syntax, obstacle: Obstacle) {
        self.impossible.push(cause);
        self.obstacles.push(obstacle);
    }

    /// Adds `cause`, an `obstacle`, before the others.
    pub(crate) fn insert_impossible(&mut self, cause: Syntax, obstacle: Obstacle) {
        self.impossible.insert(0, cause);
        self.obstacles.insert(0, obstacle);
    }

    /// Keeps the causes of `impossible` (and their obstacles) for which `keep` holds.
    pub(crate) fn retain_impossible(&mut self, mut keep: impl FnMut(&Syntax) -> bool) {
        let kept: Vec<bool> = self.impossible.iter().map(&mut keep).collect();
        let mut at = kept.iter();
        self.impossible.retain(|_| at.next() == Some(&true));
        let mut at = kept.iter();
        self.obstacles.retain(|_| at.next() == Some(&true));
    }

    /// Returns `true` if the conflict has obstacles and rustc reports each in crate A: it is no
    /// error.
    pub(crate) fn left_to_rustc(&self) -> bool {
        self.advice_obstacle.is_none()
            && !self.obstacles.is_empty()
            && self.obstacles.iter().all(|o| o.reason.is_none())
    }

    /// The reason of the error of the conflict, `None` if rustc reports every obstacle in crate A
    /// (then it is no error). It is `reason` if set, else that of the first hard obstacle, else
    /// that of the first soft one, else `advice_obstacle`.
    pub(crate) fn reason(&self) -> Option<Reason> {
        // Every fault is one that rustc reports: nothing else to tell.
        if self.left_to_rustc() {
            return None;
        }
        if self.reason.is_some() {
            return self.reason;
        }
        let first = |hard: bool| {
            self.obstacles
                .iter()
                .find(|obstacle| obstacle.hard == hard && obstacle.reason.is_some())
                .and_then(|obstacle| obstacle.reason)
        };
        let reason = first(true)
            .or_else(|| first(false))
            .or(self.advice_obstacle);
        assert!(
            reason.is_some(),
            "a conflict with a cause has a reason or an obstacle"
        );
        reason
    }
}

pub(crate) enum Effect {
    Type(Box<PendingType>),
    Error(Box<Checked>),
    Primitive(Ident),
}

/// What the effects of the analysis add up to. It borrows the primitive names of the effects.
#[derive(Default)]
pub(crate) struct Analysis<'e> {
    /// The types that may be entries.
    pub(crate) types: TypeGraph,
    /// The primitive names that the copy writes as they are.
    pub(crate) primitives: Vec<&'e Ident>,
    /// The parts that the Referrer leaves as written, in order and distinct.
    pub(crate) parts: PartList,
}

impl<'e> Analysis<'e> {
    /// Adds the types among `effects` that may be entries to the graph, and records the parts and
    /// primitive names. A type that may be none is not added; its components hang on `parent`.
    /// Returns `true` if a type that depends on the context was added, or hangs on `parent`.
    pub(crate) fn apply(
        &mut self,
        contexts: &mut Contexts,
        effects: &'e [Effect],
        parent: Option<&NodeKey>,
    ) -> bool {
        let mut holds_required = false;
        for effect in effects {
            match effect {
                Effect::Type(pending) if !pending.may_be_entry() => {
                    // Never an entry: not added, but the assumptions of its components stay.
                    holds_required |= self.apply(contexts, &pending.components, parent);
                }
                Effect::Type(pending) => {
                    let context = contexts.intern(pending.context.clone());
                    let key = self.types.add(context, &pending.ty, parent);
                    let types = &mut self.types;
                    if pending.required {
                        types.required.insert(key.clone());
                    }
                    if pending.optional {
                        types.optional.insert(key.clone());
                    }
                    if pending.required_candidate {
                        types.required_candidates.insert(key.clone());
                    }
                    if pending.optional_candidate {
                        types.optional_candidates.insert(key.clone());
                    }
                    let below = self.apply(contexts, &pending.components, Some(&key));
                    // The kind of the type is what it covers: only the flag of that kind counts.
                    let required = pending.required || below;
                    let no_entry = match required {
                        true => pending.required_candidate && pending.no_required_entry,
                        false => pending.optional_candidate && pending.no_optional_entry,
                    };
                    if no_entry {
                        self.types.no_entry.insert(key);
                    }
                    holds_required |= required;
                }
                Effect::Error(error) => {
                    // The contexts are interned as an entry's is.
                    if let Some(part) = &error.part {
                        self.primitives.extend(&part.primitives);
                        if part.recorded() {
                            self.parts.push_once(part.item(contexts));
                        }
                    }
                }
                Effect::Primitive(ident) => self.primitives.push(ident),
            }
        }
        holds_required
    }
}

/// Returns the errors of an analysis in the order found: the conflicts among `effects`, then the
/// cycles in `conflicts`. Each is linked to the errors inside its part ([`link_errors()`]).
pub(crate) fn scope_errors(effects: &[Effect], conflicts: &[Checked]) -> Vec<ErrorItem> {
    let mut errors = Vec::new();
    collect_errors(effects, &mut errors);
    errors.extend(conflicts.iter().cloned());
    let mut items: Vec<ErrorItem> = Vec::new();
    // The token of the conflict of each item, and that of the conflict around it.
    let mut origins: Vec<Held> = Vec::new();
    // The conflicts that are no error, by token, each with the conflict around it.
    let mut silent: HashMap<*const (), Option<Rc<()>>> = HashMap::new();
    // A conflict without a cause that depends on the context, or whose every fault rustc reports,
    // is no error: `report()` gives none.
    for conflict in &errors {
        let origin = &conflict.origin;
        match report(conflict) {
            Some(item) => {
                items.push(item);
                origins.push((Some(origin.token.clone()), origin.outer.clone()));
            }
            None => {
                silent.insert(Rc::as_ptr(&origin.token), origin.outer.clone());
            }
        }
    }
    link_errors(&mut items, &origins, &silent);
    items
}

/// The token of an error's conflict, and the token of the conflict that holds it inside its part.
type Held = (Option<Rc<()>>, Option<Rc<()>>);

/// Links each error to the errors revealed inside its part, those that it holds directly or
/// through another: `inner` of the error, by the `id` of each, which an error gets if some error
/// holds it. The ids are the positions in `items`. A conflict that is no error (`silent`, with the
/// conflict around it) passes what it holds on to the conflict around it.
fn link_errors(
    items: &mut [ErrorItem],
    origins: &[Held],
    silent: &HashMap<*const (), Option<Rc<()>>>,
) {
    let positions: HashMap<*const (), usize> = origins
        .iter()
        .enumerate()
        .filter_map(|(at, (token, _))| Some((Rc::as_ptr(token.as_ref()?), at)))
        .collect();
    let mut inner: Vec<Vec<usize>> = vec![Vec::new(); items.len()];
    let mut held = vec![false; items.len()];
    for (at, (_, outer)) in origins.iter().enumerate() {
        let mut around = outer.clone();
        // The chain is as long as the nesting is deep, and cannot make a cycle.
        for _ in 0..origins.len() + silent.len() {
            let token = match &around {
                Some(token) => Rc::as_ptr(token),
                None => break,
            };
            let holder = match positions.get(&token) {
                Some(&holder) if holder != at => holder,
                Some(_) => break,
                None => match silent.get(&token) {
                    Some(outer) => {
                        around = outer.clone();
                        continue;
                    }
                    None => break,
                },
            };
            inner[holder].push(at);
            held[at] = true;
            around = origins[holder].1.clone();
        }
    }
    for (at, item) in items.iter_mut().enumerate() {
        item.link.id = held[at].then(|| at);
        item.link.inner = std::mem::take(&mut inner[at]);
    }
}

/// Makes the errors among `effects` that no conflict holds yet errors revealed inside the part of
/// the conflict `token`, which copies them as written ([`Origin::outer`]). The innermost conflict
/// holds an error, as the types inside are decided first.
pub(crate) fn adopt(effects: &mut [Effect], token: &Rc<()>) {
    for effect in effects {
        match effect {
            Effect::Error(error) => {
                error.origin.outer.get_or_insert_with(|| token.clone());
            }
            Effect::Type(pending) => adopt(&mut pending.components, token),
            Effect::Primitive(_) => (),
        }
    }
}

/// Copies as written the types among `effects` (outermost first) that `corrected` gives a part:
/// each becomes an error that reports nothing and holds the part. A whole part keeps only the
/// conflicts and primitive names inside it; else the types inside are corrected in turn.
pub(crate) fn correct_effects(
    effects: Vec<Effect>,
    corrected: &mut impl FnMut(&PendingType) -> Option<Part>,
) -> Vec<Effect> {
    let mut found = Vec::new();
    for effect in effects {
        match effect {
            Effect::Type(mut pending) => match corrected(&pending) {
                Some(part) => {
                    let whole = part.whole;
                    let mut error = Checked::corrected();
                    error.part = Some(part);
                    found.push(Effect::Error(Box::new(error)));
                    let inner = pending.into_inner();
                    if whole {
                        written(inner, true, &mut |pending| pending.components, &mut found);
                    } else {
                        found.extend(correct_effects(inner, corrected));
                    }
                }
                None => {
                    let components = std::mem::take(&mut pending.components);
                    pending.components = correct_effects(components, corrected);
                    found.push(Effect::Type(pending));
                }
            },
            other => found.push(other),
        }
    }
    found
}

/// Returns `true` if an error is among `effects` or in the parts of the types in it.
pub(crate) fn has_error(effects: &[Effect]) -> bool {
    effects.iter().any(|effect| match effect {
        Effect::Error(_) => true,
        Effect::Type(pending) => has_error(&pending.components),
        Effect::Primitive(_) => false,
    })
}

/// Gives the parts among `effects` that have no anchor yet `ty` in `context` as their anchor: the
/// innermost type that owns the cause wins, as types visited first are inside it.
pub(crate) fn anchor_parts(effects: &mut [Effect], ty: &Type, context: &Context) {
    for effect in effects {
        match effect {
            Effect::Error(error) => {
                if let Some(part) = error.part.as_mut().filter(|part| part.within.is_none()) {
                    part.within = Some((ty.clone(), context.clone()));
                }
            }
            Effect::Type(pending) => anchor_parts(&mut pending.components, ty, context),
            Effect::Primitive(_) => (),
        }
    }
}

fn collect_errors(effects: &[Effect], errors: &mut Vec<Checked>) {
    for effect in effects {
        match effect {
            Effect::Error(error) => errors.push((**error).clone()),
            Effect::Type(pending) => collect_errors(&pending.components, errors),
            Effect::Primitive(_) => (),
        }
    }
}

/// Returns `true` if a type that may become an entry (of either kind), or a part copied as written,
/// names `Self` or keeps the bounds of the item whose `Self` `declared` is, so the Referrer needs to
/// know what `Self` is to find it.
pub(crate) fn names_self(effects: &[Effect], declared: &SelfRequirement) -> bool {
    effects.iter().any(|effect| match effect {
        Effect::Type(pending) => {
            (pending.may_be_entry() && depends_on_self(&pending.context, declared))
                || names_self(&pending.components, declared)
        }
        Effect::Error(error) => part_names_self(error, declared),
        Effect::Primitive(_) => false,
    })
}

/// Returns `true` if the part of `error`, if any, has a context that depends on `Self`: the
/// Referrer then needs `Self` to find it. That holds for a part that is not recorded too, as
/// `ignore()` may make it whole.
pub(crate) fn part_names_self(error: &Checked, declared: &SelfRequirement) -> bool {
    (error.part.as_ref()).map_or(false, |part| depends_on_self(&part.context, declared))
}

fn depends_on_self(context: &Context, declared: &SelfRequirement) -> bool {
    context.self_ty.is_some() || context.substitutes(declared)
}

/// Makes the types in `keys` (with their contexts) no optional entries.
pub(crate) fn drop_optional(effects: &mut [Effect], keys: &HashSet<(Context, String)>) {
    each_pending_mut(effects, &mut |pending| {
        if pending.optional && keys.contains(&pending.optional_key()) {
            pending.optional = false;
        }
    });
}

/// Returns the types, with their contexts, that are optional entries in `effects`.
pub(crate) fn optional_keys(effects: &[Effect]) -> Vec<(Context, String)> {
    let mut keys = Vec::new();
    each_pending(effects, &mut |pending| {
        if pending.optional {
            keys.push(pending.optional_key());
        }
    });
    keys
}

/// Makes the optional entries among `effects` whose type is at one of `addresses` no optional
/// entries, and adds their keys to `found` ([`drop_optional()`]).
pub(crate) fn block_optional(
    effects: &mut [Effect],
    addresses: &HashSet<usize>,
    found: &mut Vec<(Context, String)>,
) {
    each_pending_mut(effects, &mut |pending| {
        if pending.optional && addresses.contains(&pending.address) {
            found.push(pending.optional_key());
            pending.optional = false;
        }
    });
}

/// Calls `visit` on the types among `effects`, each before the types in its components.
pub(crate) fn each_pending(effects: &[Effect], visit: &mut impl FnMut(&PendingType)) {
    for effect in effects {
        if let Effect::Type(pending) = effect {
            visit(pending);
            each_pending(&pending.components, visit);
        }
    }
}

/// Like [`each_pending()`], for `visit` that changes the types.
pub(crate) fn each_pending_mut(effects: &mut [Effect], visit: &mut impl FnMut(&mut PendingType)) {
    for effect in effects {
        if let Effect::Type(pending) = effect {
            visit(pending);
            each_pending_mut(&mut pending.components, visit);
        }
    }
}

pub(crate) fn has_optional_candidate(effects: &[Effect]) -> bool {
    effects
        .iter()
        .any(|effect| matches!(effect, Effect::Type(pending) if pending.optional_candidate))
}

/// Returns the bare identifiers among `effects` that may be consts, also those in a group.
pub(crate) fn ambiguous_types(effects: &[Effect]) -> Vec<Type> {
    let mut found = Vec::new();
    for effect in effects {
        if let Effect::Type(pending) = effect {
            if pending.ambiguous {
                found.push(pending.ty.clone());
            } else if matches!(pending.ty, Type::Group(_)) {
                found.extend(ambiguous_types(&pending.components));
            }
        }
    }
    found
}

/// What `effects` become if the copy writes their syntax whole, as it is: only the errors stay,
/// without their parts. The relative paths of the required entries are pushed to `paths`, the
/// paths of the error of the syntax ([`Checked::paths`]).
pub(crate) fn as_written(effects: Vec<Effect>, paths: &mut Vec<Syntax>) -> Vec<Effect> {
    let mut found = Vec::new();
    let mut enter = |pending: PendingType| {
        if pending.required {
            for path in &pending.paths {
                if !paths.contains(path) {
                    paths.push(path.clone());
                }
            }
        }
        pending.into_inner()
    };
    written(effects, false, &mut enter, &mut found);
    found
}

/// Pushes to `paths` the relative paths that the copy writes as written in `effects`, the types
/// that the caller does not leak: those of the required entries in them, as [`as_written()`] pushes
/// them, and those of the errors in them if `errors` (the caller drops them: their types are in
/// the type that it copies whole).
pub(crate) fn written_paths(effects: &[Effect], errors: bool, paths: &mut Vec<Syntax>) {
    for effect in effects {
        match effect {
            Effect::Type(pending) => {
                if pending.required {
                    for path in &pending.paths {
                        push_once(paths, path.clone());
                    }
                }
                written_paths(&pending.inside, errors, paths);
                written_paths(&pending.components, errors, paths);
            }
            Effect::Error(error) if errors => {
                for path in &error.paths {
                    push_once(paths, path.clone());
                }
            }
            Effect::Error(_) | Effect::Primitive(_) => (),
        }
    }
}

/// Pushes to `found` the errors among `effects` without their parts (the copy writes the syntax
/// they are about as it is), and the primitive names if `primitives`. A type is replaced by what
/// `enter` returns for it: its components, or more.
fn written(
    effects: Vec<Effect>,
    primitives: bool,
    enter: &mut impl FnMut(PendingType) -> Vec<Effect>,
    found: &mut Vec<Effect>,
) {
    for effect in effects {
        match effect {
            Effect::Error(mut error) => {
                error.part = None;
                found.push(Effect::Error(error));
            }
            Effect::Type(pending) => written(enter(*pending), primitives, enter, found),
            Effect::Primitive(_) if primitives => found.push(effect),
            Effect::Primitive(_) => (),
        }
    }
}

/// The primitive names in `effects`, each once, also in the parts and in the types leaked whole:
/// the names that a copy of the syntax as written holds ([`Part::primitives`]).
pub(crate) fn primitive_names(effects: &[Effect]) -> Vec<Ident> {
    let mut found = Vec::new();
    collect_primitive_names(effects, &mut found);
    found
}

fn collect_primitive_names(effects: &[Effect], found: &mut Vec<Ident>) {
    let add = |found: &mut Vec<Ident>, names: &[Ident]| {
        for ident in names {
            let name = ident_name(ident);
            if !found.iter().any(|known| is_named(known, &name)) {
                found.push(ident.clone());
            }
        }
    };
    for effect in effects {
        match effect {
            Effect::Primitive(ident) => add(found, std::slice::from_ref(ident)),
            Effect::Type(pending) => {
                add(found, &pending.primitives);
                collect_primitive_names(&pending.components, found);
            }
            Effect::Error(error) => {
                if let Some(part) = &error.part {
                    add(found, &part.primitives);
                }
            }
        }
    }
}

pub(crate) fn primitive_effects(effects: Vec<Effect>) -> Vec<Effect> {
    let mut found = Vec::new();
    for effect in effects {
        match effect {
            Effect::Primitive(_) => found.push(effect),
            Effect::Type(pending) => found.extend(primitive_effects(pending.components)),
            Effect::Error(_) => (),
        }
    }
    found
}
