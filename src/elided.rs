//! The elided lifetime of a signature ([`Elision`]): what the Leaker keeps of it, and how a copy
//! names it where what it writes in the inputs adds lifetimes (E0106).
//!
//! A copy writes the host for `Self`, an argument for a type parameter and a path through the
//! Repeater for an entry. With the host `::p::S<'a>`, `fn(&Self) -> &u8` becomes
//! `for<'e> fn(&'e ::p::S<'a>) -> &'e u8`, and a method gets `'e` as a lifetime of its own
//! ([`MethodSig`]). A signature is named where its inputs show their one
//! lifetime ([`AnalyzeVisitor::self_elision_broken()`]), and, for the host, where one path that the
//! copy leaves as written may hide it ([`hiding_input()`], [`output_paths()`]). See
//! [Elided lifetimes](crate::Leaker#elided-lifetimes).

#[cfg(doc)]
use crate::analyze::AnalyzeVisitor;
use crate::context::{Context, Scope};
use crate::error::{Key, Syntax};
use crate::util::{
    binder_declares, binder_lifetimes, has_lifetime, ident_name, is_bare_self, is_named,
    is_std_crate_path, lifetime_name, names_in, primitive_index, same_lifetime, tidy, token_names,
    tokens_text, type_mentions_self, unwrap_type_group, without_arguments, ReplaceSelf,
};
use proc_macro2::{Span, TokenStream};
use std::collections::HashSet;
use syn::fold::Fold;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};

/// A source of the lifetime that a copy binds.
trait Fresh {
    /// Returns a lifetime that nothing at the place of the signature names, and that `binder` does
    /// not declare.
    fn fresh(&mut self, binder: Option<&BoundLifetimes>) -> Lifetime;
}

/// What a copy writes for the types in the inputs of a signature, before it folds them.
trait Writer: Fresh {
    /// Returns `ty` as the copy writes it. It may be called more than once for a type.
    fn written(&mut self, ty: &Type) -> Type;
}

/// The first lifetime `'<prefix><n>` that none of the generics in `scopes` declares, nor `binder`,
/// and that is not in `taken`: what the Visitor binds (`'__tl_e<n>`, `'__tl_h<n>`).
fn visitor_lifetime(
    prefix: &str,
    scopes: &[Scope],
    taken: &HashSet<String>,
    binder: Option<&BoundLifetimes>,
) -> Lifetime {
    (0..)
        .map(|n| Lifetime::new(&format!("{}{}", prefix, n), Span::call_site()))
        .find(|name| {
            let text = name.to_string();
            !scopes.iter().any(|scope| scope.declares(&text))
                && !taken.contains(&text)
                && !binder_declares(binder, name)
        })
        .expect("an unbounded range")
}

/// The `Writer` of `Visitor::with_self()`: `Self` is `self_ty`, and the generics in `scopes` are in
/// scope, whose lifetimes the binder must not shadow.
struct SelfWriter<'a> {
    self_ty: &'a Type,
    scopes: &'a [Scope],
}

impl Fresh for SelfWriter<'_> {
    fn fresh(&mut self, binder: Option<&BoundLifetimes>) -> Lifetime {
        visitor_lifetime("'__tl_e", self.scopes, &HashSet::new(), binder)
    }
}

impl Writer for SelfWriter<'_> {
    fn written(&mut self, ty: &Type) -> Type {
        ReplaceSelf {
            self_ty: self.self_ty,
        }
        .fold_type(ty.clone())
    }
}

/// The fresh lifetimes `'__tl_e<n>` of a signature that the Visitor wrote, with the paths through
/// the Repeater in it: none that the signature names already (a binder inside what it wrote is not
/// in `scopes`).
struct WrittenNames<'a> {
    scopes: &'a [Scope],
    taken: HashSet<String>,
}

impl Fresh for WrittenNames<'_> {
    fn fresh(&mut self, binder: Option<&BoundLifetimes>) -> Lifetime {
        visitor_lifetime("'__tl_e", self.scopes, &self.taken, binder)
    }
}

/// The fresh lifetimes `'__tl_s<n>` of a copy at a use site: the first `n` that nothing
/// [reserved](FreshLifetimes::reserve) takes. It counts the signatures around, so a signature in
/// the binder of another gets another name (E0496).
#[derive(Clone, Default)]
pub(crate) struct FreshLifetimes {
    taken: HashSet<String>,
    next: usize,
}

impl FreshLifetimes {
    /// Notes the lifetimes that `tokens` name, so that no fresh name is one of them.
    pub(crate) fn reserve(&mut self, tokens: impl ToTokens) {
        token_names(tokens.into_token_stream(), &mut self.taken);
    }

    /// Returns `true` if `lifetime` is a name that this made and has not given back: the library's
    /// own binder, which a site is not asked about.
    pub(crate) fn made(&self, lifetime: &Lifetime) -> bool {
        let ident = ident_name(&lifetime.ident);
        ident
            .strip_prefix("__tl_s")
            .and_then(|n| n.parse::<usize>().ok())
            .map_or(false, |n| {
                n < self.next && !self.taken.contains(&format!("'{}", ident))
            })
    }

    /// Returns the count of the signatures around, to give the names back with
    /// [`FreshLifetimes::release()`] after the signature being copied.
    fn mark(&self) -> usize {
        self.next
    }

    fn release(&mut self, mark: usize) {
        self.next = mark;
    }

    /// Returns a name that is not taken and that `binder` does not declare, and counts it.
    fn next_name(&mut self, binder: Option<&BoundLifetimes>) -> Lifetime {
        loop {
            let name = format!("'__tl_s{}", self.next);
            self.next += 1;
            if !self.taken.contains(&name)
                && !binder_lifetimes(binder).any(|declared| lifetime_name(&declared) == name)
            {
                return Lifetime::new(&name, Span::call_site());
            }
        }
    }
}

/// A substitution that writes a copy at a use site: it replaces names in the types it folds, and
/// names the elided lifetime of a signature where that adds lifetimes to its inputs
/// ([`fold_bare_fn()`], [`fold_bound()`]).
pub(crate) trait Site: Fold + Sized {
    fn names(&mut self) -> &mut FreshLifetimes;
}

impl<S: Site> Fresh for S {
    fn fresh(&mut self, binder: Option<&BoundLifetimes>) -> Lifetime {
        self.names().next_name(binder)
    }
}

impl<S: Site> Writer for S {
    fn written(&mut self, ty: &Type) -> Type {
        // The names that the trial takes are given back: the real fold takes them again.
        let mark = self.names().mark();
        let written = self.fold_type(ty.clone());
        self.names().release(mark);
        written
    }
}

/// Folds the function pointer `i` for [`Site`], with its elided lifetime named if needed.
pub(crate) fn fold_bare_fn(site: &mut impl Site, mut i: TypeBareFn) -> TypeBareFn {
    let mark = site.names().mark();
    name_elided(site, &mut i);
    let i = syn::fold::fold_type_bare_fn(site, i);
    site.names().release(mark);
    i
}

/// Like [`fold_bare_fn()`], for a bound that may be the sugar of `Fn(..) -> R`.
pub(crate) fn fold_bound(site: &mut impl Site, mut i: TraitBound) -> TraitBound {
    let mark = site.names().mark();
    name_elided(site, &mut i);
    let i = syn::fold::fold_trait_bound(site, i);
    site.names().release(mark);
    i
}

/// The binder, the inputs and the output of a signature.
type SigParts<'a> = (
    &'a mut Option<BoundLifetimes>,
    Vec<&'a mut Type>,
    &'a mut ReturnType,
);

/// A function pointer, or a bound that may be `Fn(..) -> R`: a signature whose output may take its
/// elided lifetime from its inputs.
pub(crate) trait FnSig: ToTokens {
    fn binder(&self) -> Option<&BoundLifetimes>;

    /// Its parts, or `None` for a bound that is not `Fn(..) -> R`.
    fn parts(&mut self) -> Option<SigParts<'_>>;
}

impl FnSig for TypeBareFn {
    fn binder(&self) -> Option<&BoundLifetimes> {
        self.lifetimes.as_ref()
    }

    fn parts(&mut self) -> Option<SigParts<'_>> {
        let inputs = self.inputs.iter_mut().map(|arg| &mut arg.ty).collect();
        Some((&mut self.lifetimes, inputs, &mut self.output))
    }
}

impl FnSig for TraitBound {
    fn binder(&self) -> Option<&BoundLifetimes> {
        self.lifetimes.as_ref()
    }

    fn parts(&mut self) -> Option<SigParts<'_>> {
        match self.path.segments.last_mut().map(|seg| &mut seg.arguments) {
            Some(PathArguments::Parenthesized(args)) => Some((
                &mut self.lifetimes,
                args.inputs.iter_mut().collect(),
                &mut args.output,
            )),
            _ => None,
        }
    }
}

/// The signature of a function or a method, whose elided lifetime the copy names as a lifetime of
/// its own ([`MethodSig::declare()`]). Its inputs are the typed arguments. Not named where a
/// receiver has a lifetime: the output takes it (`&self`).
pub(crate) struct MethodSig<'a> {
    pub(crate) sig: &'a mut Signature,
    /// The lifetimes that the copy names, until [`MethodSig::declare()`].
    pub(crate) binder: Option<BoundLifetimes>,
}

impl MethodSig<'_> {
    /// Declares the lifetimes that the copy named after the lifetimes of the function.
    pub(crate) fn declare(self) {
        let lifetimes = match self.binder {
            Some(binder) => binder.lifetimes,
            None => return,
        };
        let generics = &mut self.sig.generics;
        let at = (generics.params.iter())
            .take_while(|param| matches!(param, GenericParam::Lifetime(_)))
            .count();
        for (n, param) in lifetimes.into_iter().enumerate() {
            generics.params.insert(at + n, param);
        }
        generics.lt_token.get_or_insert_with(Default::default);
        generics.gt_token.get_or_insert_with(Default::default);
    }
}

/// Writes the types of `sig` as one function pointer with `write`, which names its elided lifetime
/// as it does for a function pointer ([`fold_bare_fn()`]): the name is declared on the function.
/// Returns `false`, writing nothing, where a receiver has a lifetime.
pub(crate) fn write_as_fn_pointer(sig: &mut Signature, write: impl FnOnce(&mut Type)) -> bool {
    // The pointer declares the function's lifetimes while it is written: no name is made twice.
    let own: syn::punctuated::Punctuated<GenericParam, Token![,]> = (sig.generics.lifetimes())
        .map(|param| GenericParam::Lifetime(LifetimeParam::new(param.lifetime.clone())))
        .collect();
    let mut method = MethodSig { sig, binder: None };
    let mut ty = match method.parts() {
        Some((_, inputs, output)) => Type::BareFn(TypeBareFn {
            lifetimes: (!own.is_empty()).then(|| BoundLifetimes {
                lifetimes: own.clone(),
                ..Default::default()
            }),
            unsafety: None,
            abi: None,
            fn_token: Default::default(),
            paren_token: Default::default(),
            inputs: (inputs.iter())
                .map(|input| BareFnArg {
                    attrs: Vec::new(),
                    name: None,
                    ty: (**input).clone(),
                })
                .collect(),
            variadic: None,
            output: output.clone(),
        }),
        None => return false,
    };
    write(&mut ty);
    let written = match ty {
        Type::BareFn(written) => written,
        _ => unreachable!("a function pointer is written as one"),
    };
    if let Some((_, inputs, output)) = method.parts() {
        for (input, arg) in inputs.into_iter().zip(written.inputs) {
            *input = arg.ty;
        }
        *output = written.output;
    }
    method.binder = written.lifetimes.and_then(|mut binder| {
        binder.lifetimes = binder.lifetimes.into_iter().skip(own.len()).collect();
        Some(binder).filter(|binder| !binder.lifetimes.is_empty())
    });
    method.declare();
    true
}

impl ToTokens for MethodSig<'_> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        self.binder.to_tokens(tokens);
        self.sig.to_tokens(tokens);
    }
}

impl FnSig for MethodSig<'_> {
    fn binder(&self) -> Option<&BoundLifetimes> {
        self.binder.as_ref()
    }

    fn parts(&mut self) -> Option<SigParts<'_>> {
        let receiver_lifetime = self.sig.inputs.iter().any(|input| match input {
            FnArg::Receiver(receiver) => !InputLifetimes::of(Some(&*receiver.ty)).is_empty(),
            FnArg::Typed(_) => false,
        });
        if receiver_lifetime {
            return None;
        }
        let inputs = (self.sig.inputs.iter_mut())
            .filter_map(|input| match input {
                FnArg::Typed(arg) => Some(&mut *arg.ty),
                FnArg::Receiver(_) => None,
            })
            .collect();
        Some((&mut self.binder, inputs, &mut self.sig.output))
    }
}

/// What [`before_fold()`] read of a signature, for [`after_fold()`].
#[derive(Default)]
pub(crate) struct Folding {
    /// The elision that the entries may break.
    elision: Option<Elision>,
    /// The host breaks an elision whose lifetime a path hides, in the inputs or the output.
    hidden: Option<Hidden>,
}

/// How the copy names the lifetime that a path hides, where the host breaks its elision.
struct Hidden {
    /// What to name; `None` if [`name_elided()`] did, or if the copy cannot (`broken`).
    naming: Option<Naming>,
    /// The inputs may hide it where the copy cannot name it ([`Hiding::Unsure`]).
    broken: bool,
    /// The paths in the output that may hide it, which the copy assumes to hide none
    /// ([`Assumption::NoLifetimes`](crate::Assumption::NoLifetimes)).
    unsure: Vec<Path>,
}

/// How the copy names the lifetime that a path hides ([`after_fold()`]).
struct Naming {
    /// What gives the lifetime in the inputs.
    input: Given,
    /// The paths in the output that take it (std types of [`ONE_LIFETIME`], without arguments),
    /// each with how many times the output has it.
    output: Vec<(Path, usize)>,
}

/// What gives the output its lifetime in the inputs of a signature.
enum Given {
    /// The paths that may hide it ([`hiding_input()`]): the copy names the one that it writes as
    /// written.
    Paths(Vec<Path>),
    /// The one lifetime that the inputs name, or the name that the copy gave their one elided
    /// lifetime ([`name_elided()`]).
    Named(Lifetime),
    /// The one elided lifetime of the inputs.
    Elided,
}

/// Before the Visitor folds `sig` in `scopes`: names its elided lifetime if the host `self_ty` adds
/// lifetimes to its inputs, and reads what [`after_fold()`] needs before the entries are written.
/// `known`: the paths known to hide no lifetime.
pub(crate) fn before_fold(
    sig: &mut impl FnSig,
    self_ty: Option<&Type>,
    scopes: &[Scope],
    known: &mut impl Lifetimeless,
) -> Folding {
    let mut folding = Folding::default();
    if let Some(self_ty) = self_ty {
        let named = name_elided(&mut SelfWriter { self_ty, scopes }, sig);
        folding.hidden = hidden_naming(sig, self_ty, scopes, named, known);
    }
    if let Some((_, inputs, output)) = sig.parts() {
        folding.elision = Elision::of_copy(inputs.iter().map(|input| &**input), output);
    }
    folding
}

/// How the copy names the elided lifetime of `sig` that the host `self_ty` breaks where a path hides
/// it, in the inputs (`Fn(Iter<u8>, Self) -> &u8`) or the output (`-> Ref<u8>`): `None` if there is
/// none, or the inputs have none (E0106 in the original). `named`: what [`name_elided()`] gave.
fn hidden_naming(
    sig: &mut impl FnSig,
    self_ty: &Type,
    scopes: &[Scope],
    named: Option<Lifetime>,
    known: &mut impl Lifetimeless,
) -> Option<Hidden> {
    let (_, inputs, output) = sig.parts()?;
    let inputs: Vec<&Type> = inputs.iter().map(|input| &**input).collect();
    let elision = self_adds_lifetimes(&inputs, output, self_ty, scopes, known)?;
    let OutputPaths {
        named: paths,
        unsure,
    } = output_paths(output, scopes, known);
    let mut hidden = Hidden {
        naming: None,
        broken: false,
        unsure,
    };
    if !elision.hidden && paths.is_empty() {
        // `name_elided()` named it.
        return (!hidden.unsure.is_empty()).then(|| hidden);
    }
    let input = match (elision.hidden, elision.kept, named) {
        (true, ..) => match hiding_input(&inputs, scopes, known) {
            Hiding::Nothing => return None,
            Hiding::Paths(paths) => Given::Paths(paths),
            Hiding::Unsure => {
                hidden.broken = true;
                return Some(hidden);
            }
        },
        (false, Some(kept), _) => Given::Named(kept),
        (false, None, Some(named)) => Given::Named(named),
        (false, None, None) => Given::Elided,
    };
    hidden.naming = Some(Naming {
        input,
        output: paths,
    });
    Some(hidden)
}

/// After the Visitor folded `sig` in `scopes`: names the elided lifetime that the entries or the
/// host would break. Returns `true` if the host breaks one that it cannot name, or names it only
/// if a path that the copy leaves as written in the output hides no lifetime.
pub(crate) fn after_fold(sig: &mut impl FnSig, folding: Folding, scopes: &[Scope]) -> bool {
    if let Some(elision) = folding.elision {
        let taken = names_in(&*sig);
        let mut names = WrittenNames { scopes, taken };
        elision.name_written(&mut names, sig);
    }
    let hidden = match folding.hidden {
        Some(hidden) => hidden,
        None => return false,
    };
    let named = match hidden.naming {
        Some(naming) => name_hidden(sig, naming, scopes),
        None => !hidden.broken,
    };
    // An entry that replaced a path hides no lifetime: crate A's impl writes it alone (E0106).
    let assumed = match sig.parts() {
        Some((_, _, ReturnType::Type(_, output))) => {
            (hidden.unsure.iter()).any(|path| count_paths(&mut [&mut **output], path) > 0)
        }
        _ => false,
    };
    !named || assumed
}

/// Names the lifetime of `naming` in `sig`, if the copy left as written the paths that it names: a
/// fresh `'__tl_h<n>` that the binder of `sig` declares, unless the inputs name it, is the first
/// argument of those paths, and the output takes it.
fn name_hidden(sig: &mut impl FnSig, naming: Naming, scopes: &[Scope]) -> bool {
    let taken = names_in(&*sig);
    let (binder, mut inputs, output) = sig.parts().expect("the signature of an elision");
    let output = match output {
        ReturnType::Type(_, output) => &mut **output,
        ReturnType::Default => return false,
    };
    // Each path in the output is still there, as many times as it was.
    if !(naming.output.iter()).all(|(path, n)| count_paths(&mut [&mut *output], path) == *n) {
        return false;
    }
    let hider = match &naming.input {
        Given::Paths(paths) => match &left_as_written(paths, &mut inputs)[..] {
            // Entries replaced them all: the inputs had no lifetime to give (E0106 in crate A).
            [] => return true,
            [(path, 1)] => Some(path.clone()),
            _ => return false,
        },
        _ => None,
    };
    let name = match naming.input {
        Given::Named(name) => name,
        _ => {
            let name = visitor_lifetime("'__tl_h", scopes, &taken, binder.as_ref());
            bind(binder, &name);
            match hider {
                Some(path) => name_paths(&mut inputs, &path, &name),
                None => inputs
                    .iter_mut()
                    .for_each(|input| Name(&name).visit_type_mut(input)),
            }
            name
        }
    };
    for (path, _) in &naming.output {
        name_paths(&mut [&mut *output], path, &name);
    }
    Name(&name).visit_type_mut(output);
    true
}

/// For a signature `head(inputs) -> output` whose output takes the lifetime that a path in its
/// inputs hides: that path, if it is the only one that may ([`hiding_input()`]) and the output can
/// be named ([`output_paths()`]), with the signature written with that lifetime named.
fn hidden_example(
    head: TokenStream,
    inputs: &[&Type],
    output: &ReturnType,
    scopes: &[Scope],
    known: &mut impl Lifetimeless,
) -> Option<(Path, String)> {
    let (hider, paths) = match (
        hiding_input(inputs, scopes, known),
        output_paths(output, scopes, known),
    ) {
        (Hiding::Paths(mut hiders), OutputPaths { named, unsure })
            if hiders.len() == 1 && unsure.is_empty() =>
        {
            (hiders.remove(0), named)
        }
        _ => return None,
    };
    let mut inputs: Vec<Type> = inputs.iter().map(|&input| input.clone()).collect();
    let mut output = output.clone();
    let taken = names_in(quote!(#(#inputs)* #output));
    let name = (0..)
        .map(|n| match n {
            0 => "'r".to_string(),
            n => format!("'r{}", n),
        })
        .find(|name| !taken.contains(name) && !scopes.iter().any(|scope| scope.declares(name)))
        .map(|name| Lifetime::new(&name, Span::call_site()))
        .expect("an unbounded range");
    name_paths(&mut inputs.iter_mut().collect::<Vec<_>>(), &hider, &name);
    if let ReturnType::Type(_, output) = &mut output {
        for (path, _) in &paths {
            name_paths(&mut [&mut **output], path, &name);
        }
    }
    Name(&name).visit_return_type_mut(&mut output);
    let inputs: Vec<String> = inputs.iter().map(|input| tidy(&quote!(#input))).collect();
    let example = format!(
        "for<{}> {}({}) {}",
        name,
        tidy(&head),
        inputs.join(", "),
        tidy(&quote!(#output))
    );
    // `tidy()` joins `'r ::core`.
    let joined = format!("{}::", name);
    Some((hider, example.replace(&joined, &format!("{} ::", name))))
}

/// What may hide the lifetime that the output of a signature takes from its inputs
/// ([`hiding_input()`]).
enum Hiding {
    /// Nothing: the inputs have no lifetime to give (E0106 in the original).
    Nothing,
    /// The paths that may hide it.
    Paths(Vec<Path>),
    /// What the copy cannot name.
    Unsure,
}

/// Returns the paths in `inputs` that may hide their one lifetime (not in a projection: E0582), or
/// `Unsure` for what else may (`impl Trait`, a macro). None hides in a generic, `Self`, a projection,
/// a signature or a std type of [`NO_LIFETIME`]; a lone std type of [`ONE_LIFETIME`] is the hider.
fn hiding_input(inputs: &[&Type], scopes: &[Scope], known: &mut impl Lifetimeless) -> Hiding {
    let mut scan = Hiders::new(scopes, known, false);
    for input in inputs {
        scan.ty(input);
    }
    let one: Vec<&Path> = (scan.found.iter())
        .filter(|path| has_one_lifetime(path))
        .collect();
    match (scan.sure, scan.found.is_empty(), &one[..]) {
        (false, ..) => Hiding::Unsure,
        (true, true, _) => Hiding::Nothing,
        (true, false, [one]) => Hiding::Paths(vec![(*one).clone()]),
        (true, false, _) => Hiding::Paths(scan.found),
    }
}

/// The paths in `output` that may hide a lifetime ([`hiding_input()`]), without their arguments.
struct OutputPaths {
    /// The std types of [`ONE_LIFETIME`], each with how many times it is there: the copy names
    /// the lifetime there.
    named: Vec<(Path, usize)>,
    /// The others: nothing proves that `Wrap<u8>` has a lifetime parameter (E0107 if the copy
    /// gave it one), so the copy assumes it has none.
    unsure: Vec<Path>,
}

fn output_paths(
    output: &ReturnType,
    scopes: &[Scope],
    known: &mut impl Lifetimeless,
) -> OutputPaths {
    let mut scan = Hiders::new(scopes, known, true);
    if let ReturnType::Type(_, output) = output {
        scan.ty(output);
    }
    let mut paths = OutputPaths {
        named: Vec::new(),
        unsure: Vec::new(),
    };
    for found in &scan.found {
        let path = without_arguments(found);
        if !has_one_lifetime(&path) {
            if !paths.unsure.contains(&path) {
                paths.unsure.push(path);
            }
            continue;
        }
        match paths.named.iter_mut().find(|(known, _)| *known == path) {
            Some((_, n)) => *n += 1,
            None => paths.named.push((path, 1)),
        }
    }
    paths
}

/// The absolute std types (after `::std`, `::core` or `::alloc`) whose only lifetime parameter is
/// their first: the copy names the elided lifetime of an output there.
const ONE_LIFETIME: [&str; 10] = [
    "borrow::Cow",
    "cell::Ref",
    "cell::RefMut",
    "fmt::Arguments",
    "fmt::Formatter",
    "slice::Iter",
    "slice::IterMut",
    "str::Bytes",
    "str::CharIndices",
    "str::Chars",
];

/// The absolute std types (after `::std`, `::core` or `::alloc`) that have no lifetime parameter,
/// besides `primitive::*`: those that signatures often name. Not `time::Duration`, which the tests
/// use as a path that the Leaker does not know.
const NO_LIFETIME: [&str; 101] = [
    "any::TypeId",
    "boxed::Box",
    "cell::Cell",
    "cell::OnceCell",
    "cell::RefCell",
    "cell::UnsafeCell",
    "cmp::Ordering",
    "cmp::Reverse",
    "collections::BTreeMap",
    "collections::BTreeSet",
    "collections::BinaryHeap",
    "collections::HashMap",
    "collections::HashSet",
    "collections::LinkedList",
    "collections::VecDeque",
    "collections::binary_heap::BinaryHeap",
    "collections::btree_map::BTreeMap",
    "collections::btree_set::BTreeSet",
    "collections::hash_map::DefaultHasher",
    "collections::hash_map::HashMap",
    "collections::hash_map::RandomState",
    "collections::hash_set::HashSet",
    "collections::linked_list::LinkedList",
    "collections::vec_deque::VecDeque",
    "ffi::CString",
    "ffi::OsString",
    "fmt::Error",
    "fs::File",
    "io::Error",
    "marker::PhantomData",
    "marker::PhantomPinned",
    "mem::ManuallyDrop",
    "mem::MaybeUninit",
    "num::NonZeroI128",
    "num::NonZeroI16",
    "num::NonZeroI32",
    "num::NonZeroI64",
    "num::NonZeroI8",
    "num::NonZeroIsize",
    "num::NonZeroU128",
    "num::NonZeroU16",
    "num::NonZeroU32",
    "num::NonZeroU64",
    "num::NonZeroU8",
    "num::NonZeroUsize",
    "num::ParseFloatError",
    "num::ParseIntError",
    "num::TryFromIntError",
    "num::Wrapping",
    "ops::Bound",
    "ops::ControlFlow",
    "ops::Range",
    "ops::RangeFrom",
    "ops::RangeFull",
    "ops::RangeInclusive",
    "ops::RangeTo",
    "ops::RangeToInclusive",
    "option::IntoIter",
    "option::Option",
    "path::PathBuf",
    "pin::Pin",
    "ptr::NonNull",
    "rc::Rc",
    "rc::Weak",
    "result::IntoIter",
    "result::Result",
    "str::Utf8Error",
    "string::FromUtf8Error",
    "string::String",
    "sync::Arc",
    "sync::Barrier",
    "sync::Condvar",
    "sync::Mutex",
    "sync::Once",
    "sync::OnceLock",
    "sync::RwLock",
    "sync::Weak",
    "sync::atomic::AtomicBool",
    "sync::atomic::AtomicI16",
    "sync::atomic::AtomicI32",
    "sync::atomic::AtomicI64",
    "sync::atomic::AtomicI8",
    "sync::atomic::AtomicIsize",
    "sync::atomic::AtomicPtr",
    "sync::atomic::AtomicU16",
    "sync::atomic::AtomicU32",
    "sync::atomic::AtomicU64",
    "sync::atomic::AtomicU8",
    "sync::atomic::AtomicUsize",
    "sync::mpsc::Receiver",
    "sync::mpsc::Sender",
    "sync::mpsc::SyncSender",
    "task::Poll",
    "task::Waker",
    "thread::JoinHandle",
    "thread::Thread",
    "thread::ThreadId",
    "time::Instant",
    "time::SystemTime",
    "vec::IntoIter",
    "vec::Vec",
];

/// Tells whether the type that a path names has no lifetime parameter, besides the std types of
/// [`NO_LIFETIME`] ([`Assumption::NoLifetimes`](crate::Assumption::NoLifetimes)).
pub(crate) trait Lifetimeless {
    /// Returns `true` if the type of `path` (without arguments) has no lifetime parameter.
    fn holds(&mut self, path: &Path) -> bool;
}

/// A closure that tells it.
impl<F: FnMut(&Path) -> bool> Lifetimeless for F {
    fn holds(&mut self, path: &Path) -> bool {
        self(path)
    }
}

/// The paths that a rule vouched for, which a Referrer keeps.
impl Lifetimeless for &[Path] {
    fn holds(&mut self, path: &Path) -> bool {
        let key = Key::of_path(path);
        self.iter().any(|known| Key::of_path(known) == key)
    }
}

/// The walk of [`hiding_input()`] and [`output_paths()`].
struct Hiders<'a, K> {
    scopes: &'a [Scope],
    known: &'a mut K,
    /// The paths that may hide a lifetime.
    found: Vec<Path>,
    /// Nothing else may hide one.
    sure: bool,
    /// The walk is of an output, whose lifetime may be in a projection.
    output: bool,
}

impl<'a, K: Lifetimeless> Hiders<'a, K> {
    fn new(scopes: &'a [Scope], known: &'a mut K, output: bool) -> Self {
        Self {
            scopes,
            known,
            found: Vec::new(),
            sure: true,
            output,
        }
    }

    fn ty(&mut self, ty: &Type) {
        match ty {
            Type::Path(TypePath { qself: None, path }) => self.path(path),
            Type::Path(TypePath {
                qself: Some(qself),
                path,
            }) => self.projection(qself, path),
            Type::Array(TypeArray { elem, .. })
            | Type::Group(TypeGroup { elem, .. })
            | Type::Paren(TypeParen { elem, .. })
            | Type::Ptr(TypePtr { elem, .. })
            | Type::Reference(TypeReference { elem, .. })
            | Type::Slice(TypeSlice { elem, .. }) => self.ty(elem),
            Type::Tuple(tuple) => tuple.elems.iter().for_each(|elem| self.ty(elem)),
            Type::BareFn(_) | Type::Never(_) => (),
            // Elision counts no lifetime of an `impl Trait` argument (rustc).
            Type::ImplTrait(_) if !self.output => (),
            Type::TraitObject(object) if object.bounds.iter().all(is_signature_bound) => (),
            _ => self.sure = false,
        }
    }

    fn path(&mut self, path: &Path) {
        let first = (path.segments.first()).map_or_else(String::new, |seg| ident_name(&seg.ident));
        let alone = path.segments.len() == 1 && path.segments[0].arguments.is_none();
        if path.leading_colon.is_none()
            && (first == "Self" || self.scopes.iter().any(|scope| scope.declares_type(&first)))
        {
            // `T` and `T::A` hide none: a lifetime of a GAT cannot be elided (E0107).
            let arguments: Vec<_> = path.segments.iter().map(|seg| &seg.arguments).collect();
            match arguments[..] {
                [PathArguments::None] => (),
                [PathArguments::None, arguments] if self.output => self.arguments(arguments),
                [PathArguments::None, _] => (),
                _ => self.sure = false,
            }
            return;
        }
        if path.leading_colon.is_none() && alone && primitive_index(&first).is_some() {
            return;
        }
        // A path that names its lifetimes hides none.
        let named = (path.segments.last()).map_or(false, |seg| match &seg.arguments {
            PathArguments::AngleBracketed(args) => {
                (args.args.iter()).any(|arg| matches!(arg, GenericArgument::Lifetime(_)))
            }
            _ => false,
        });
        // The std lists are known; the rule is asked about the others.
        let bare = without_arguments(path);
        if !named
            && (has_one_lifetime(&bare)
                || !(std_without_lifetimes(path, false) || self.known.holds(&bare)))
        {
            self.found.push(path.clone());
        }
        self.segments(&path.segments.iter().collect::<Vec<_>>());
    }

    /// `<Q as Tr>::A` or `<Q>::A`: it hides none itself, as `T::A`. In an output, the paths in `Q`
    /// and in the arguments may (rustc counts what they hide), not the trait.
    fn projection(&mut self, qself: &QSelf, path: &Path) {
        let segments: Vec<&PathSegment> = path.segments.iter().collect();
        let (trait_path, rest) = segments.split_at(qself.position.min(segments.len()));
        match rest {
            [name] if self.output => {
                self.ty(&qself.ty);
                self.segments(trait_path);
                self.arguments(&name.arguments);
            }
            [_] => (),
            _ => self.sure = false,
        }
    }

    /// The arguments of a path with `segments`: only its last name may have some.
    fn segments(&mut self, segments: &[&PathSegment]) {
        for (n, seg) in segments.iter().enumerate() {
            if n + 1 == segments.len() {
                self.arguments(&seg.arguments);
            } else {
                self.sure &= seg.arguments.is_none();
            }
        }
    }

    fn arguments(&mut self, arguments: &PathArguments) {
        let args = match arguments {
            PathArguments::AngleBracketed(args) => &args.args,
            _ => {
                self.sure &= arguments.is_none();
                return;
            }
        };
        for arg in args {
            match arg {
                GenericArgument::Type(ty) => self.ty(ty),
                GenericArgument::Const(_) | GenericArgument::Lifetime(_) => (),
                _ => self.sure = false,
            }
        }
    }
}

/// `true` for a bound of a trait object that hides no lifetime: `Fn(..)`, with its own elision.
fn is_signature_bound(bound: &TypeParamBound) -> bool {
    matches!(bound, TypeParamBound::Trait(bound)
        if matches!(bound.path.segments.last().map(|seg| &seg.arguments),
            Some(PathArguments::Parenthesized(_))))
}

/// `true` if `path` is a std type of [`NO_LIFETIME`] or a primitive (`::core::primitive::u8`),
/// absolute, or also relative (`std::vec::Vec`) if `relative`.
pub(crate) fn std_without_lifetimes(path: &Path, relative: bool) -> bool {
    std_path(path, relative).map_or(false, |rest| is_lifetimeless_std(&rest))
}

/// `true` for the names after the crate of a std type of [`NO_LIFETIME`] or of a primitive
/// (`vec::Vec`, `primitive::u8`).
pub(crate) fn is_lifetimeless_std(rest: &str) -> bool {
    NO_LIFETIME.contains(&rest)
        || (rest.strip_prefix("primitive::")).map_or(false, |name| primitive_index(name).is_some())
}

/// `true` if `path` is an absolute std type of [`ONE_LIFETIME`].
fn has_one_lifetime(path: &Path) -> bool {
    std_path(path, false).map_or(false, |rest| ONE_LIFETIME.contains(&rest.as_str()))
}

/// The names of the std path `path` after its crate, joined by `::`, if it is absolute, or
/// `relative`.
fn std_path(path: &Path, relative: bool) -> Option<String> {
    let names: Vec<String> = (path.segments.iter().skip(1))
        .map(|seg| ident_name(&seg.ident))
        .collect();
    ((relative || path.leading_colon.is_some()) && is_std_crate_path(path))
        .then(|| names.join("::"))
}

/// How many times `types` have the path `hider` (without arguments) as written, not in a signature
/// inside.
fn count_paths(types: &mut [&mut Type], hider: &Path) -> usize {
    let mut find = Hider {
        hider: without_arguments(hider),
        count: 0,
        lifetime: None,
    };
    types.iter_mut().for_each(|ty| find.visit_type_mut(ty));
    find.count
}

/// The paths of `hiders` (without arguments) that `inputs` have as written, each with how many
/// times. An entry that replaced one hides no lifetime: crate A's impl writes its type alone, where
/// an elided lifetime is E0106.
fn left_as_written(hiders: &[Path], inputs: &mut [&mut Type]) -> Vec<(Path, usize)> {
    let mut left: Vec<(Path, usize)> = Vec::new();
    for hider in hiders.iter().map(without_arguments) {
        if !left.iter().any(|(known, _)| *known == hider) {
            let n = count_paths(inputs, &hider);
            if n > 0 {
                left.push((hider, n));
            }
        }
    }
    left
}

/// Writes `lifetime` as the first argument of the paths `hider` of [`count_paths()`].
fn name_paths(types: &mut [&mut Type], hider: &Path, lifetime: &Lifetime) {
    let mut find = Hider {
        hider: without_arguments(hider),
        count: 0,
        lifetime: Some(lifetime),
    };
    types.iter_mut().for_each(|ty| find.visit_type_mut(ty));
}

/// Counts the paths `hider` (without arguments), and writes `lifetime` as their first argument.
struct Hider<'a> {
    hider: Path,
    count: usize,
    lifetime: Option<&'a Lifetime>,
}

impl VisitMut for Hider<'_> {
    fn visit_path_mut(&mut self, i: &mut Path) {
        if without_arguments(i) == self.hider {
            self.count += 1;
            if let Some(lifetime) = self.lifetime {
                add_lifetime(i, lifetime);
            }
        }
        syn::visit_mut::visit_path_mut(self, i)
    }
    fn visit_type_bare_fn_mut(&mut self, _: &mut TypeBareFn) {}
    fn visit_parenthesized_generic_arguments_mut(&mut self, _: &mut ParenthesizedGenericArguments) {
    }
    fn visit_expr_mut(&mut self, _: &mut Expr) {}
}

/// Writes `lifetime` as the first argument of `path`.
fn add_lifetime(path: &mut Path, lifetime: &Lifetime) {
    let last = path.segments.last_mut().expect("a path has a name");
    let arg = GenericArgument::Lifetime(lifetime.clone());
    match &mut last.arguments {
        PathArguments::AngleBracketed(args) => args.args.insert(0, arg),
        arguments => {
            *arguments = PathArguments::AngleBracketed(AngleBracketedGenericArguments {
                colon2_token: None,
                lt_token: Default::default(),
                args: std::iter::once(arg).collect(),
                gt_token: Default::default(),
            })
        }
    }
}

/// Moves into the `for<..>` of `predicate` the lifetimes that the copy declared on its bounds: a
/// bound in such a predicate has no binder of its own (E0316). The same name declared twice is one
/// lifetime there, as `for<'e> T: A<'e> + B<'e>` means what the two binders meant.
pub(crate) fn merge_binders(predicate: &mut PredicateType) {
    let outer = match &mut predicate.lifetimes {
        Some(outer) => outer,
        None => return,
    };
    for bound in predicate.bounds.iter_mut() {
        if let TypeParamBound::Trait(TraitBound {
            lifetimes: lifetimes @ Some(_),
            ..
        }) = bound
        {
            for param in lifetimes
                .take()
                .into_iter()
                .flat_map(|binder| binder.lifetimes)
            {
                let declared =
                    (outer.lifetimes.iter()).any(|known| tokens_text(known) == tokens_text(&param));
                if !declared {
                    outer.lifetimes.push(param);
                }
            }
        }
    }
}

/// Declares `name` in `binder`, which is made if there is none.
fn bind(binder: &mut Option<BoundLifetimes>, name: &Lifetime) {
    let param = GenericParam::Lifetime(LifetimeParam::new(name.clone()));
    match binder {
        Some(binder) => binder.lifetimes.push(param),
        None => {
            *binder = Some(BoundLifetimes {
                for_token: Default::default(),
                lt_token: Default::default(),
                lifetimes: std::iter::once(param).collect(),
                gt_token: Default::default(),
            })
        }
    }
}

/// Names the elided lifetime of `sig`, if what `writer` writes for its inputs adds lifetimes to
/// them, and returns the name.
fn name_elided(writer: &mut impl Writer, sig: &mut impl FnSig) -> Option<Lifetime> {
    let (binder, inputs, output) = sig.parts()?;
    let elision = Elision::of_copy(inputs.iter().map(|input| &**input), output)?;
    // The inputs of the copy must show that lifetime in one input and no other: rustc counts the
    // lifetimes of each input apart.
    let written: Vec<Type> = inputs.iter().map(|input| writer.written(input)).collect();
    let with_lifetimes = (written.iter())
        .filter(|input| !InputLifetimes::of(std::iter::once(*input)).is_empty())
        .count();
    if InputLifetimes::of(&written).is_one() && with_lifetimes == 1 {
        return None;
    }
    elision.name(writer, binder, inputs, output)
}

/// A signature (a function pointer, `Fn(..) -> R` or a method) whose output takes its elided
/// lifetime from the one lifetime of the inputs, which a copy that adds lifetimes to them breaks
/// (E0106). See [Elided lifetimes](crate::Leaker#elided-lifetimes).
#[derive(Clone, Debug)]
pub(crate) struct Elision {
    /// The depth of the type holding the signature, which is leaked whole instead (0 for a method
    /// or a bound, which no type holds).
    pub(crate) owner: usize,
    /// The only lifetime of the inputs as written, `None` if it is elided or hidden.
    pub(crate) kept: Option<Lifetime>,
    /// The inputs show no lifetime, so the one that the output has is hidden by a path
    /// (`Ref<u8>` for `Ref<'a, u8>`), which the Leaker does not see: any lifetime that the copy
    /// adds to the inputs breaks the elision.
    pub(crate) hidden: bool,
    /// The signature of a function pointer or of `Fn(..)`, whose elided lifetime the Referrer can
    /// name with a `for<'e>` binder where `Visitor::with_self()` adds lifetimes to its inputs (see
    /// [`AnalyzeVisitor::self_elision_broken()`]). A method has none.
    pub(crate) binder: bool,
    /// The input being visited names `kept` ([`Elision::for_input()`]).
    in_kept: bool,
    /// The only path that may hide the lifetime, with the signature written with it named
    /// ([`Elision::with_example()`]).
    pub(crate) example: Option<(Path, String)>,
    /// No path in the inputs may hide a lifetime: the output has none to take (E0106 in the
    /// original), and no copy breaks it ([`Elision::with_example()`]).
    pub(crate) lifetimeless: bool,
    /// The output shows no elided lifetime, but a path in it may hide one (`Ref<u8>`):
    /// [`Elision::of_any()`].
    pub(crate) output_hidden: bool,
    /// The paths in the output that may hide the lifetime, where `output_hidden`
    /// ([`Elision::output_elided()`]).
    output_paths: Vec<Path>,
    /// Where `hidden`, the paths in the inputs that may hide their one lifetime; `None` if something
    /// else may ([`Elision::inputs_hold()`]).
    input_paths: Option<Vec<Path>>,
    /// For a function whose copy names the lifetime ([`Elision::named_by_copy()`]), the paths in
    /// the output that may hide one; `None` where the copy does not name it.
    method_paths: Option<Vec<Path>>,
    /// The signature is in a bound or a where predicate, where the copy writes an optional type as
    /// written.
    pub(crate) in_predicate: bool,
    /// For the copy of `Self`, the paths in the output that may hide a lifetime that it cannot name:
    /// it assumes they hide none ([`OutputPaths::unsure`]). Empty where the inputs hide theirs in
    /// more than one path or where it cannot name it ([`Elision::with_example()`]).
    pub(crate) unsure: Vec<Path>,
    /// The output, which has the elided lifetime.
    pub(crate) output: Syntax,
}

impl Elision {
    /// The elision of a signature with these `inputs` and `output`, if its output has an elided
    /// lifetime and the inputs show exactly one lifetime, or none (a path hides it). `binder`: a
    /// function pointer or `Fn(..)`.
    pub(crate) fn of<'a>(
        owner: usize,
        binder: bool,
        inputs: impl IntoIterator<Item = &'a Type>,
        output: &ReturnType,
    ) -> Option<Self> {
        let output = match output {
            ReturnType::Type(_, ty) if output_is_elided(output) => ty,
            _ => return None,
        };
        Self::of_inputs(owner, binder, inputs, output)
    }

    /// `Elision::of()`, or else, where a path in the output may hide a lifetime
    /// ([`output_paths()`]), the elision that it would have (`output_hidden`). Where the inputs name
    /// `Self`, `known` (the paths known to hide none) is asked now, for `unsure`.
    pub(crate) fn of_any<'a>(
        owner: usize,
        binder: bool,
        inputs: impl IntoIterator<Item = &'a Type> + Clone,
        output: &ReturnType,
        scopes: &[Scope],
        known: &mut impl Lifetimeless,
    ) -> Option<Self> {
        let names_self = inputs_name_self(inputs.clone());
        let all = inputs.clone();
        let elision = match Self::of(owner, binder, inputs.clone(), output) {
            Some(elision) if names_self => Some(Self {
                unsure: output_paths(output, scopes, known).unsure,
                ..elision
            }),
            Some(elision) => Some(elision),
            None if names_self => {
                Self::of_hidden(owner, binder, inputs, output, scopes, known, true)
            }
            None => Self::of_hidden(owner, binder, inputs, output, scopes, &mut &[][..], false),
        };
        elision.map(|elision| elision.with_input_paths(all, scopes))
    }

    /// This with `input_paths` read from `inputs` in `scopes`, without asking.
    fn with_input_paths<'a>(
        mut self,
        inputs: impl IntoIterator<Item = &'a Type>,
        scopes: &[Scope],
    ) -> Self {
        if self.hidden {
            let mut known: &[Path] = &[];
            let mut scan = Hiders::new(scopes, &mut known, false);
            inputs.into_iter().for_each(|input| scan.ty(input));
            let found = scan.found.iter().map(without_arguments).collect();
            self.input_paths = scan.sure.then(|| found);
        }
        self
    }

    /// Returns `true` if the inputs may hold the lifetime that the output takes: they show one, or a
    /// path in them that `known` does not clear may hide one. Else a valid item has no elided output.
    pub(crate) fn inputs_hold(&self, known: &mut impl Lifetimeless) -> bool {
        !self.hidden
            || (self.input_paths.as_ref()).map_or(true, |paths| {
                paths
                    .iter()
                    .any(|path| has_one_lifetime(path) || !known.holds(path))
            })
    }

    /// The elision of an output that shows no elided lifetime where a path in it may hide one.
    /// `unsure`: keep the paths that `known` does not vouch for in `unsure`.
    fn of_hidden<'a>(
        owner: usize,
        binder: bool,
        inputs: impl IntoIterator<Item = &'a Type>,
        output: &ReturnType,
        scopes: &[Scope],
        known: &mut impl Lifetimeless,
        unsure: bool,
    ) -> Option<Self> {
        let OutputPaths {
            named,
            unsure: paths,
        } = output_paths(output, scopes, known);
        let output = match output {
            ReturnType::Type(_, ty) if !named.is_empty() || !paths.is_empty() => ty,
            _ => return None,
        };
        let elision = Self::of_inputs(owner, binder, inputs, output)?;
        Some(Self {
            output_hidden: true,
            output_paths: (named.into_iter().map(|(path, _)| path))
                .chain(paths.iter().cloned())
                .collect(),
            unsure: if unsure { paths } else { Vec::new() },
            ..elision
        })
    }

    /// Returns `true` if the copy names the elided lifetime of this function as one of its own
    /// (`fn f<'e>(x: S<'a>, y: &'e u8) -> &'e u8`, [`MethodSig`]): the inputs show their one
    /// lifetime, no receiver has one, and no path in the output may hide one (`known` clears them).
    pub(crate) fn named_by_copy(&self, known: &mut impl Lifetimeless) -> bool {
        (self.method_paths.as_ref()).map_or(false, |paths| {
            (paths.iter()).all(|path| !has_one_lifetime(path) && known.holds(path))
        })
    }

    /// Returns `true` if the output has an elided lifetime, or a path in it may hide one: a std type
    /// of [`ONE_LIFETIME`], or one that `known` does not clear (asked only here, where it counts).
    pub(crate) fn output_elided(&self, known: &mut impl Lifetimeless) -> bool {
        !self.output_hidden
            || (self.output_paths.iter()).any(|path| has_one_lifetime(path) || !known.holds(path))
    }

    /// The elision of a signature with `inputs` and an `output` that takes the one lifetime of the
    /// inputs.
    fn of_inputs<'a>(
        owner: usize,
        binder: bool,
        inputs: impl IntoIterator<Item = &'a Type>,
        output: &Type,
    ) -> Option<Self> {
        let mut lifetimes = InputLifetimes::of(inputs);
        let (kept, hidden) = match (lifetimes.elided, lifetimes.named.len()) {
            (1, 0) => (None, false),
            (0, 1) => (lifetimes.named.pop(), false),
            // An elided output with no lifetime in the inputs: the one a path hides.
            (0, 0) => (None, true),
            _ => return None,
        };
        Some(Self {
            owner,
            kept,
            hidden,
            binder,
            in_kept: false,
            example: None,
            lifetimeless: false,
            output_hidden: false,
            output_paths: Vec::new(),
            input_paths: None,
            method_paths: None,
            in_predicate: false,
            unsure: Vec::new(),
            output: Syntax::Type(output.clone()),
        })
    }

    /// This with the example of [`hidden_example()`] for the signature `head(inputs) -> output`
    /// in `scopes`, if a path hides the lifetime.
    pub(crate) fn with_example(
        mut self,
        head: TokenStream,
        inputs: &[&Type],
        output: &ReturnType,
        scopes: &[Scope],
        known: &mut impl Lifetimeless,
    ) -> Self {
        // Only the error of `Self` reads the example where the output may hide the lifetime.
        if self.hidden && (!self.output_hidden || inputs_name_self(inputs.iter().copied())) {
            match hiding_input(inputs, scopes, known) {
                Hiding::Nothing => self.lifetimeless = true,
                Hiding::Paths(paths) if paths.len() == 1 => (),
                // The copy may give up in the inputs, whatever a rule vouches for the output.
                _ => self.unsure.clear(),
            }
            self.example = hidden_example(head, inputs, output, scopes, known);
        }
        self
    }

    /// Returns this for the types in `input`, an input of the signature. rustc counts the
    /// lifetimes of each input apart, so `kept` in the copy of a type in another input is one more.
    pub(crate) fn for_input(&self, input: &Type) -> Self {
        let lifetimes = InputLifetimes::of(std::iter::once(input));
        Self {
            in_kept: self
                .kept
                .as_ref()
                .map_or(false, |kept| has_lifetime(&lifetimes.named, kept)),
            ..self.clone()
        }
    }

    /// `Elision::of_any()` for a method in `scopes`, without asking: none if the receiver has a
    /// reference to `Self` (`&self`), which gives the output its lifetime. Any other receiver is left
    /// out of the count, as rustc before 1.81 does (`self: &Box<Self>`).
    pub(crate) fn of_signature(sig: &Signature, scopes: &[Scope]) -> Option<Self> {
        if let ReturnType::Default = sig.output {
            return None;
        }
        let mut inputs: Vec<&Type> = Vec::new();
        let mut receiver_lifetime = false;
        for input in &sig.inputs {
            match input {
                FnArg::Receiver(receiver) => {
                    let mut references = RefersToSelf(receiver.reference.is_some());
                    references.visit_type(&receiver.ty);
                    if references.0 {
                        return None;
                    }
                    receiver_lifetime |= !InputLifetimes::of(Some(&*receiver.ty)).is_empty();
                }
                FnArg::Typed(arg) => inputs.push(&arg.ty),
            }
        }
        let elision = Self::of(0, false, inputs.iter().copied(), &sig.output).or_else(|| {
            let none = &mut &[][..];
            Self::of_hidden(
                0,
                false,
                inputs.iter().copied(),
                &sig.output,
                scopes,
                none,
                false,
            )
        });
        let named =
            |elision: &Self| !(receiver_lifetime || elision.hidden || elision.output_hidden);
        elision.map(|mut elision| {
            if named(&elision) {
                let mut known: &[Path] = &[];
                let mut scan = Hiders::new(scopes, &mut known, true);
                if let ReturnType::Type(_, output) = &sig.output {
                    scan.ty(output);
                }
                let found = scan.found.iter().map(without_arguments).collect();
                elision.method_paths = scan.sure.then(|| found);
            }
            elision.with_input_paths(inputs, scopes)
        })
    }

    /// Returns the lifetimes that the copy of a type with `context` adds to the input it is in
    /// ([`Elision::for_input()`]): those it names, not `kept` in the input that names it.
    pub(crate) fn added(&self, context: &Context) -> Vec<Lifetime> {
        let lifetimes = (context.generics.lifetimes())
            .map(|param| &param.lifetime)
            .chain(&context.self_outlives);
        self.not_kept(lifetimes.cloned(), Vec::new())
    }

    /// Returns the lifetimes that a copy adds to the input it is in ([`Elision::for_input()`]) by
    /// writing `self_ty` for `Self` (`Visitor::with_self()`): those it names, or an elided one
    /// (`'_`), not `kept` in the input that names it.
    pub(crate) fn added_by_self(&self, self_ty: &Type) -> Vec<Lifetime> {
        let lifetimes = InputLifetimes::of(std::iter::once(self_ty));
        let elided = (lifetimes.elided > 0).then(|| Lifetime::new("'_", Span::call_site()));
        self.not_kept(lifetimes.named, elided.into_iter().collect())
    }

    /// Adds to `added` each of `lifetimes` that it does not have, unless it is `kept` in this input.
    fn not_kept(
        &self,
        lifetimes: impl IntoIterator<Item = Lifetime>,
        mut added: Vec<Lifetime>,
    ) -> Vec<Lifetime> {
        for lifetime in lifetimes {
            let kept = self.in_kept
                && (self.kept.as_ref()).map_or(false, |kept| same_lifetime(kept, &lifetime));
            if !kept && !has_lifetime(&added, &lifetime) {
                added.push(lifetime);
            }
        }
        added
    }

    /// `Elision::of()` of a function pointer or `Fn(..)`, unless a path hides the lifetime
    /// (`Ref<u8>`): only the host gets that one named ([`before_fold()`]).
    fn of_copy<'a>(
        inputs: impl IntoIterator<Item = &'a Type>,
        output: &ReturnType,
    ) -> Option<Self> {
        Self::of(0, true, inputs, output).filter(|elision| !elision.hidden)
    }

    /// Names the elided lifetime of `sig`, which the copy has written (what the paths through the
    /// Repeater are in it), unless its inputs show the original's one lifetime alone.
    fn name_written(&self, fresh: &mut impl Fresh, sig: &mut impl FnSig) {
        let (binder, inputs, output) = match sig.parts() {
            Some(parts) => parts,
            None => return,
        };
        let shown = InputLifetimes::of(inputs.iter().map(|input| &**input));
        // rustc counts the lifetimes of each input apart.
        let with_lifetimes = (inputs.iter())
            .filter(|input| !InputLifetimes::of(Some(&***input)).is_empty())
            .count();
        // The one lifetime shown must be the original's: an entry writes the lifetimes of its
        // context in place of `'static`. rustc before about 1.65 leaves a lifetime only in a
        // projection unconstrained (E0581), unless the output names it.
        let original = match &self.kept {
            Some(kept) => has_lifetime(&shown.named, kept) && !only_in_projections(&inputs, kept),
            None => shown.elided == 1,
        };
        if shown.is_one() && with_lifetimes == 1 && original {
            return;
        }
        match &self.kept {
            // The lifetime that the inputs named is in what the Visitor wrote (the entry held it),
            // as the site writes it: what the output takes is not known, but for `'static`.
            Some(kept) if !has_lifetime(&shown.named, kept) && !is_named(&kept.ident, "static") => {
                return
            }
            // Only the one elided lifetime that the original had can be named: what was written
            // may have an elided lifetime of its own (`&str` in an argument), which cannot be told
            // from it, and naming both would make them one.
            None if shown.elided != 1 => return,
            _ => (),
        }
        self.name(fresh, binder, inputs, output);
    }

    /// Names the elided lifetime: the output takes the lifetime that the inputs name, else it and
    /// the elided one of the inputs get a lifetime that `binder` declares. Returns the name.
    fn name(
        &self,
        fresh: &mut impl Fresh,
        binder: &mut Option<BoundLifetimes>,
        mut inputs: Vec<&mut Type>,
        output: &mut ReturnType,
    ) -> Option<Lifetime> {
        let output = match output {
            ReturnType::Type(_, output) => output,
            ReturnType::Default => return None,
        };
        let name = match &self.kept {
            Some(kept) => kept.clone(),
            None => {
                let name = fresh.fresh(binder.as_ref());
                bind(binder, &name);
                for input in &mut inputs {
                    Name(&name).visit_type_mut(input);
                }
                name
            }
        };
        Name(&name).visit_type_mut(output);
        Some(name)
    }
}

/// Returns `true` if writing `self_ty` for `Self` in `types` or `generics` (bounds, where clause)
/// breaks the elision of a function pointer or `Fn(..) -> R` there (E0106): `Self` in its inputs,
/// where `self_ty` adds a lifetime ([`self_adds_lifetimes()`]), even if a path hides theirs.
pub(crate) fn self_breaks_elision<'a>(
    types: impl IntoIterator<Item = &'a Type>,
    generics: &Generics,
    self_ty: &Type,
    known: &mut impl Lifetimeless,
) -> bool {
    struct Breaks<'a, K> {
        self_ty: &'a Type,
        scopes: Vec<Scope>,
        known: &'a mut K,
        broken: bool,
    }
    impl<K: Lifetimeless> Breaks<'_, K> {
        fn check<'t>(&mut self, inputs: impl IntoIterator<Item = &'t Type>, output: &ReturnType) {
            let inputs: Vec<&Type> = inputs.into_iter().collect();
            self.broken |=
                self_adds_lifetimes(&inputs, output, self.self_ty, &self.scopes, self.known)
                    .is_some();
        }
    }
    impl<'ast, K: Lifetimeless> Visit<'ast> for Breaks<'_, K> {
        fn visit_type_bare_fn(&mut self, i: &'ast TypeBareFn) {
            self.check(i.inputs.iter().map(|arg| &arg.ty), &i.output);
            syn::visit::visit_type_bare_fn(self, i)
        }
        fn visit_parenthesized_generic_arguments(
            &mut self,
            i: &'ast ParenthesizedGenericArguments,
        ) {
            self.check(&i.inputs, &i.output);
            syn::visit::visit_parenthesized_generic_arguments(self, i)
        }
        fn visit_expr(&mut self, _: &'ast Expr) {}
    }
    let mut breaks = Breaks {
        self_ty,
        scopes: vec![Scope::new(generics, None)],
        known,
        broken: false,
    };
    for ty in types {
        breaks.visit_type(ty);
    }
    breaks.visit_generics(generics);
    breaks.broken
}

/// `true` if `inputs` name `Self`, not in a signature inside.
pub(crate) fn inputs_name_self<'a>(inputs: impl IntoIterator<Item = &'a Type>) -> bool {
    inputs.into_iter().any(|input| {
        let mut shown = ShownSelf(false);
        shown.visit_type(input);
        shown.0
    })
}

/// The elision of a signature with `inputs` and `output` if its inputs name `Self` (not in a
/// signature inside) and writing `self_ty` for it adds a lifetime to them
/// ([`Elision::added_by_self()`]).
fn self_adds_lifetimes(
    inputs: &[&Type],
    output: &ReturnType,
    self_ty: &Type,
    scopes: &[Scope],
    known: &mut impl Lifetimeless,
) -> Option<Elision> {
    let elision = Elision::of_any(0, true, inputs.iter().copied(), output, scopes, known)?;
    let adds = inputs.iter().any(|input| {
        inputs_name_self(Some(*input))
            && !elision.for_input(input).added_by_self(self_ty).is_empty()
    });
    adds.then(|| elision)
}

/// `Self` in an input as elision counts its lifetimes: not in a signature inside.
struct ShownSelf(bool);

impl<'ast> Visit<'ast> for ShownSelf {
    fn visit_path(&mut self, i: &'ast Path) {
        self.0 |= i.leading_colon.is_none()
            && i.segments.first().map_or(false, |seg| seg.ident == "Self");
        syn::visit::visit_path(self, i)
    }
    fn visit_type_bare_fn(&mut self, _: &'ast TypeBareFn) {}
    fn visit_parenthesized_generic_arguments(&mut self, _: &'ast ParenthesizedGenericArguments) {}
    fn visit_expr(&mut self, _: &'ast Expr) {}
}

/// Returns `true` if `output` has a reference without a lifetime or `'_`: the elision of the
/// signature, which a leaked type can break. A function pointer or `Fn(..)` inside has its own.
pub(crate) fn output_is_elided(output: &ReturnType) -> bool {
    matches!(output, ReturnType::Type(_, ty) if {
        let mut lifetimes = InputLifetimes {
            output: true,
            ..InputLifetimes::default()
        };
        lifetimes.visit_type(ty);
        lifetimes.elided > 0
    })
}

/// The lifetimes of the inputs of a signature as elision counts them: each elided one is its own, a
/// name once. Not those of a signature inside, of an `impl Trait` argument, of an expression (an
/// array length, a body of its own), nor those that a `for<..>` inside declares.
#[derive(Default)]
struct InputLifetimes {
    /// Counts an `impl Trait` too, as in an output.
    output: bool,
    elided: usize,
    named: Vec<Lifetime>,
    declared: Vec<Lifetime>,
}

impl InputLifetimes {
    fn of<'a>(inputs: impl IntoIterator<Item = &'a Type>) -> Self {
        let mut lifetimes = Self::default();
        for input in inputs {
            lifetimes.visit_type(input);
        }
        lifetimes
    }

    /// `true` if the lifetimes are one, as elision counts them: an elided one, or a name (used any
    /// number of times).
    fn is_one(&self) -> bool {
        self.elided + self.named.len() == 1
    }

    fn is_empty(&self) -> bool {
        self.elided + self.named.len() == 0
    }
}

impl<'ast> Visit<'ast> for InputLifetimes {
    fn visit_type_reference(&mut self, i: &'ast TypeReference) {
        if i.lifetime.is_none() {
            self.elided += 1;
        }
        syn::visit::visit_type_reference(self, i)
    }
    fn visit_lifetime(&mut self, i: &'ast Lifetime) {
        if i.ident == "_" {
            self.elided += 1;
        } else if !has_lifetime(&self.declared, i) && !has_lifetime(&self.named, i) {
            self.named.push(i.clone());
        }
    }
    fn visit_trait_bound(&mut self, i: &'ast TraitBound) {
        let outer = self.declared.len();
        self.declared.extend(binder_lifetimes(i.lifetimes.as_ref()));
        syn::visit::visit_trait_bound(self, i);
        self.declared.truncate(outer);
    }
    fn visit_type_impl_trait(&mut self, i: &'ast TypeImplTrait) {
        if self.output {
            syn::visit::visit_type_impl_trait(self, i)
        }
    }
    fn visit_type_bare_fn(&mut self, _: &'ast TypeBareFn) {}
    fn visit_parenthesized_generic_arguments(&mut self, _: &'ast ParenthesizedGenericArguments) {}
    fn visit_expr(&mut self, _: &'ast Expr) {}
}

/// Returns `true` if `inputs` name `lifetime`, and only in qualified paths (`<X as Tr<'a>>::A`).
fn only_in_projections(inputs: &[&mut Type], lifetime: &Lifetime) -> bool {
    struct Outside<'a>(&'a Lifetime, bool);
    impl<'ast> Visit<'ast> for Outside<'_> {
        fn visit_type_path(&mut self, i: &'ast TypePath) {
            if i.qself.is_none() {
                syn::visit::visit_type_path(self, i)
            }
        }
        fn visit_lifetime(&mut self, i: &'ast Lifetime) {
            self.1 |= same_lifetime(i, self.0);
        }
    }
    let mut outside = Outside(lifetime, false);
    for input in inputs {
        outside.visit_type(input);
    }
    !outside.1
        && has_lifetime(
            &InputLifetimes::of(inputs.iter().map(|i| &**i)).named,
            lifetime,
        )
}

/// `true` if the type of a receiver has a reference to `Self` (`self: Pin<&mut Self>`), or to
/// another type, taken for the type of the impl (`&S`). A reference to a type that holds `Self`
/// (`&Box<Self>`) is not one before rustc 1.81.
struct RefersToSelf(bool);

impl<'ast> Visit<'ast> for RefersToSelf {
    fn visit_type_reference(&mut self, i: &'ast TypeReference) {
        let elem = unwrap_type_group(&i.elem);
        self.0 |= is_bare_self(elem) || !type_mentions_self(elem);
        syn::visit::visit_type_reference(self, i)
    }
}

/// Replaces the elided lifetimes that elision counts for the signature around (`&` with none,
/// `'_`) with a name. A function pointer or `Fn(..)` inside has its own, and an expression is a
/// body of its own.
struct Name<'a>(&'a Lifetime);

impl<'a> VisitMut for Name<'a> {
    fn visit_type_reference_mut(&mut self, i: &mut TypeReference) {
        if i.lifetime.is_none() {
            i.lifetime = Some(self.0.clone());
        }
        syn::visit_mut::visit_type_reference_mut(self, i)
    }
    fn visit_lifetime_mut(&mut self, i: &mut Lifetime) {
        if i.ident == "_" {
            *i = self.0.clone();
        }
    }
    fn visit_type_bare_fn_mut(&mut self, _: &mut TypeBareFn) {}
    fn visit_parenthesized_generic_arguments_mut(&mut self, _: &mut ParenthesizedGenericArguments) {
    }
    fn visit_expr_mut(&mut self, _: &mut Expr) {}
}
