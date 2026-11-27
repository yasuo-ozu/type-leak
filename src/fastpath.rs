//! The scan that is sure that the analysis of a part of an item finds no entry and no error, and
//! that finds the primitive names that the analysis records for [`Referrer::assertions()`], in its
//! order. The same scan decides which entries [`Referrer::assume()`] removes
//! ([`vouched_entry()`]).
//!
//! Each `intern_*` method scans the whole item first, in the order of the analysis: the header,
//! each node, then the defaults of the type parameters. If the scan accepts every part, the Leaker
//! records the item without analyzing it. Else the analysis runs, and records each part that the
//! scan accepted by its primitive names, without analyzing it ([`Members`]):
//!
//! - The *header*: the attributes, the visibility and the generics (with the where clause) of the
//!   item, the supertraits of a trait, and the trait and the self type of an impl. The analysis
//!   reads the defaults of the type parameters last, but they are part of the header: the analysis
//!   reads both or neither.
//! - A *node*: a field (of a struct, a union or a variant of an enum), or an item of a trait or of
//!   an impl. The analysis scans each node that the scan of the whole item did not reach.
//!
//! The scan decides no error: when it is not sure, it declines, and the analysis runs. It asks the
//! rule what the analysis asks about the paths that it accepts (the same cause at the same place),
//! through the answers of the call. It accepts a part if all of these hold where the analysis
//! reads it (a new source of an entry, an error, a part or a primitive name in the analysis must
//! be declined here):
//!
//! - A type is a path, a reference, a raw pointer, a slice, an array, a tuple, `!`, a type in
//!   parentheses or in a group, or a function pointer without `for<..>`, `...` and attributes. The
//!   output of a function pointer or of `Fn(..)` has no reference without a lifetime and no `'_`.
//! - A type path has no `<T as Tr>`, and is one of:
//!   - an absolute path of `::core`, or of a crate whose path the rule allows;
//!   - a relative path that the rule allows (a primitive name only alone);
//!   - `Self` alone, or `Self::A` in a trait;
//!   - a generic in scope alone, or `T::A`.
//!
//!   `Self`, `Self::A` and `T::A` have no arguments, and are not in a default or in the arguments
//!   of a trait (of a bound or of an impl). The arguments of a path are lifetimes, types, values
//!   and `Name = Type` bindings.
//! - A lifetime is `'static` or one in scope.
//! - A bound is a lifetime, a bare `?Sized`, or a trait path that is absolute or that the rule
//!   allows (no primitive name, `Self` or generic), without `for<..>` and parentheses.
//! - A where predicate bounds a lifetime, a generic in scope, or `Self` in a trait, without
//!   `for<..>`.
//! - A value (an array length, a discriminant, a const argument, the default of a const parameter,
//!   and with `check_values` the value of an associated const) is a literal, a generic in scope, an
//!   operation on these, or a block that holds only one.
//! - The type of a const parameter is a primitive that a const parameter can have (`u8`, `usize`).
//! - An attribute has a path without arguments that is no primitive name, and a literal if it has
//!   a value. A visibility is not `pub(in ..)`.
//! - A method is not `async` and has no `...`. Its arguments are a name (not `ref`) or `_`. With
//!   `check_bodies`, it has no body. Its type parameters have no defaults.
//! - An associated type or const has no generics, and an associated type no default. A trait or
//!   an impl has no macro item.
//! - No name is written raw (`r#u8`).

use crate::analyze::is_relaxed_sized;
#[cfg(doc)]
use crate::referrer::Referrer;
use crate::repeater::is_const_param_ty;
use crate::result::{Allow, Answers, Place, ALL_PLACES};
use crate::util::{first, primitive_index, unwrap_type_group, IdentText};
use std::borrow::Cow;
use syn::punctuated::{Pair, Punctuated};
use syn::visit::Visit;
use syn::*;

/// An item that an `intern_*` method is given, which it scans first.
pub(crate) enum Fast<'a> {
    Struct(&'a ItemStruct),
    Enum(&'a ItemEnum),
    Union(&'a ItemUnion),
    Trait(&'a ItemTrait),
    Impl(&'a ItemImpl),
}

/// What the scan of a whole item found.
pub(crate) enum Scanned {
    /// It is sure that the analysis finds no entry and no error: the primitive names that the
    /// analysis records, the first of each name, in its order.
    Clean(Vec<Ident>),
    /// It declined a part: what the analysis needs to record the parts that it accepted.
    Partial(Members),
    /// A generic of the item is written raw: the scan accepts no part.
    Unscanned,
}

impl<'a> Fast<'a> {
    fn kind(&self) -> Kind {
        match self {
            Fast::Trait(_) => Kind::Trait,
            Fast::Impl(_) => Kind::Impl,
            _ => Kind::Type,
        }
    }

    fn generics(&self) -> &'a Generics {
        match self {
            Fast::Struct(item) => &item.generics,
            Fast::Enum(item) => &item.generics,
            Fast::Union(item) => &item.generics,
            Fast::Trait(item) => &item.generics,
            Fast::Impl(item) => &item.generics,
        }
    }

    /// Scans the whole item: the header, the nodes until one is declined, and the defaults of the
    /// type parameters if it accepted the rest of the header. `rule` is the Leaker's, asked through
    /// `answers`.
    pub(crate) fn scan<A: Allow>(
        &self,
        rule: &A,
        answers: &mut Answers,
        check_values: bool,
        check_bodies: bool,
    ) -> Scanned {
        let generics = self.generics();
        let names = match Names::of(generics, generics.params.len()) {
            Some(names) => names,
            None => return Scanned::Unscanned,
        };
        let kind = self.kind();
        let mut scan = Scan::new(rule, answers, kind, (check_values, check_bodies), &names);
        // The header without the defaults, which the analysis reads at the end.
        let head = self.header(&mut scan).is_some();
        let header_end = scan.found.len();
        let nodes = head && self.nodes(&mut scan).is_some();
        // The names of a node that the scan declined are not recorded for it.
        let nodes_end = scan.nodes.last().map_or(header_end, |&(_, end)| end);
        scan.found.truncate(nodes_end);
        scan.seen = bits(&scan.found);
        let header = head && scan.defaults(generics).is_some();
        if header && nodes {
            return Scanned::Clean(scan.found.iter().map(|&(_, ident)| ident.clone()).collect());
        }
        let Scan {
            found,
            nodes: known,
            declined_node,
            ..
        } = scan;
        let mut members = Members {
            kind,
            names,
            check_values,
            check_bodies,
            header: None,
            defaults: None,
            known: Vec::new(),
            primitives: Vec::new().into_iter(),
            declined_node: None,
            met: 0,
            taken: 0,
            declined: 0,
            recorded: 0,
        };
        if header {
            let idents = |found: &[(usize, &Ident)]| -> Vec<Ident> {
                found.iter().map(|&(_, ident)| ident.clone()).collect()
            };
            members.header = Some(idents(&found[..header_end]));
            members.defaults = Some(idents(&found[nodes_end..]));
            members.recorded = bits(&found[..header_end]);
        }
        if head {
            // The analysis meets the accepted nodes in order, after the header.
            members.taken = header_end;
            members.primitives = found[header_end..nodes_end]
                .iter()
                .map(|&(index, ident)| (index, ident.clone()))
                .collect::<Vec<_>>()
                .into_iter();
            members.known = known;
            members.declined_node = declined_node;
        }
        Scanned::Partial(members)
    }

    /// Scans the header of the item: what its analysis visits before the first node, in its order.
    fn header<A: Allow>(&self, scan: &mut Scan<'a, '_, A>) -> Option<()> {
        match self {
            Fast::Struct(ItemStruct {
                attrs,
                vis,
                generics,
                ..
            })
            | Fast::Enum(ItemEnum {
                attrs,
                vis,
                generics,
                ..
            })
            | Fast::Union(ItemUnion {
                attrs,
                vis,
                generics,
                ..
            }) => {
                scan.attrs(attrs)?;
                scan.vis(vis)?;
                scan.generics(generics, true)
            }
            Fast::Trait(item) => {
                scan.attrs(&item.attrs)?;
                scan.vis(&item.vis)?;
                scan.generics(&item.generics, true)?;
                each(&item.supertraits).try_for_each(|bound| scan.bound(bound))
            }
            Fast::Impl(item) => {
                scan.attrs(&item.attrs)?;
                scan.generics(&item.generics, true)?;
                if let Some((_, path, _)) = &item.trait_ {
                    scan.trait_path(path)?;
                }
                scan.ty(&item.self_ty)
            }
        }
    }

    /// Scans the nodes of the item in order, with what the analysis reads between them (the
    /// attributes and the discriminant of a variant), until it declines one.
    fn nodes<A: Allow>(&self, scan: &mut Scan<'a, '_, A>) -> Option<()> {
        match self {
            Fast::Struct(item) => scan.fields(each_field(&item.fields)),
            Fast::Enum(item) => each(&item.variants).try_for_each(|variant| {
                scan.attrs(&variant.attrs)?;
                scan.fields(each_field(&variant.fields))?;
                match &variant.discriminant {
                    Some((_, discriminant)) => scan.value(discriminant),
                    None => Some(()),
                }
            }),
            Fast::Union(item) => scan.fields(each(&item.fields.named)),
            Fast::Trait(item) => item
                .items
                .iter()
                .try_for_each(|item| scan.item_node(Node::of_trait_item(item)?)),
            Fast::Impl(item) => item
                .items
                .iter()
                .try_for_each(|item| scan.item_node(Node::of_impl_item(item)?)),
        }
    }
}

/// Scans the type `ty` of an entry whose context has the generics `generics`, and returns the
/// primitive names in it (the first of each), if it is sure that a copy may write the type as it is:
///
/// - it has no `Self`, and holds only the kinds of type and value that [`Scan`] accepts, with the
///   names of `generics` as the generics in scope;
/// - `rule` vouches, at every [`Place`], for each path in it that the Leaker asks about.
///
/// It returns `None` when it is not sure: the entry stays.
pub(crate) fn vouched_entry<A: Allow>(
    rule: &A,
    answers: &mut Answers,
    ty: &Type,
    generics: &Generics,
) -> Option<Vec<Ident>> {
    let names = Names::of(generics, generics.params.len())?;
    let mut scan = Scan::new(rule, answers, Kind::Entry, (false, false), &names);
    scan.ty(ty)?;
    Some(scan.found.iter().map(|&(_, ident)| ident.clone()).collect())
}

/// The [`primitive_index()`] of each of `found`, as bits.
fn bits(found: &[(usize, &Ident)]) -> u64 {
    found.iter().fold(0, |bits, &(index, _)| bits | 1 << index)
}

/// A node of the item (see the module docs), as the analysis meets it.
#[derive(Clone, Copy)]
pub(crate) enum Node<'a> {
    Field(&'a Field),
    TraitFn(&'a TraitItemFn),
    TraitType(&'a TraitItemType),
    TraitConst(&'a TraitItemConst),
    ImplFn(&'a ImplItemFn),
    ImplType(&'a ImplItemType),
    ImplConst(&'a ImplItemConst),
}

impl<'a> Node<'a> {
    /// The node that the item of a trait `item` is, if it is one (not a macro).
    pub(crate) fn of_trait_item(item: &'a TraitItem) -> Option<Self> {
        match item {
            TraitItem::Fn(item) => Some(Node::TraitFn(item)),
            TraitItem::Type(item) => Some(Node::TraitType(item)),
            TraitItem::Const(item) => Some(Node::TraitConst(item)),
            _ => None,
        }
    }

    /// The node that the item of an impl `item` is, if it is one (not a macro).
    pub(crate) fn of_impl_item(item: &'a ImplItem) -> Option<Self> {
        match item {
            ImplItem::Fn(item) => Some(Node::ImplFn(item)),
            ImplItem::Type(item) => Some(Node::ImplType(item)),
            ImplItem::Const(item) => Some(Node::ImplConst(item)),
            _ => None,
        }
    }

    /// The address of its syntax, which tells it apart in the item.
    fn address(self) -> usize {
        match self {
            Node::Field(node) => node as *const Field as usize,
            Node::TraitFn(node) => node as *const TraitItemFn as usize,
            Node::TraitType(node) => node as *const TraitItemType as usize,
            Node::TraitConst(node) => node as *const TraitItemConst as usize,
            Node::ImplFn(node) => node as *const ImplItemFn as usize,
            Node::ImplType(node) => node as *const ImplItemType as usize,
            Node::ImplConst(node) => node as *const ImplItemConst as usize,
        }
    }
}

/// What the analysis of an item that the scan declined needs to record the parts of the item that
/// the scan accepts: what `Self` is, the generics of the item, the flags, and what the scan of the
/// whole item accepted.
pub(crate) struct Members {
    kind: Kind,
    /// The names of the generics of the item.
    names: Names,
    check_values: bool,
    check_bodies: bool,
    /// The primitive names of the header without the defaults of the type parameters, if the scan
    /// accepted the header.
    header: Option<Vec<Ident>>,
    /// The primitive names of the defaults of the type parameters, if the scan accepted the header.
    defaults: Option<Vec<Ident>>,
    /// The nodes that the scan of the whole item accepted, in order: the address of each, and the
    /// number of names that the header and the nodes up to its end gave.
    known: Vec<(usize, usize)>,
    /// The primitive names of the `known` nodes, one node after the other, each with its
    /// [`primitive_index()`]: only the first of each name.
    primitives: std::vec::IntoIter<(usize, Ident)>,
    /// The address of the node that the scan of the whole item declined, if it declined one: the
    /// same scan would decline it again.
    declined_node: Option<usize>,
    /// The number of `known` nodes that the analysis met.
    met: usize,
    /// The number of names of the header and those nodes.
    taken: usize,
    /// The number of nodes in a row that the scan declined, or that it did not scan: after
    /// [`DECLINED`] of them, it scans only every [`DECLINED`]th node until it accepts one.
    declined: usize,
    /// The [`primitive_index()`] of each name that the header and the recorded nodes gave, as
    /// bits: the Leaker keeps only the first of each name, so a later node leaves these out.
    recorded: u64,
}

/// See [`Members::declined`]: a scan that declines costs what it read, and saves nothing.
const DECLINED: usize = 8;

impl Members {
    /// Returns `true` if the scan accepted the header.
    pub(crate) fn has_header(&self) -> bool {
        self.header.is_some()
    }

    /// The primitive names that the analysis of the header records before the nodes, in its order,
    /// if the scan accepted the header. Only the first call gets them.
    pub(crate) fn take_header(&mut self) -> Option<Vec<Ident>> {
        self.header.take()
    }

    /// The primitive names that the analysis of the defaults of the type parameters records (each
    /// alone, at the end), in its order, if the scan accepted the header.
    pub(crate) fn take_defaults(&mut self) -> Option<Vec<Ident>> {
        self.defaults.take()
    }

    /// Takes from `items` the nodes that the scan is sure of, one after the other, and gives
    /// `record` the primitive names that their analysis records, in its order. Returns the first
    /// other item (one that `node` makes no node of, or that the scan declines), or `None` at the
    /// end. A name that the header or an earlier recorded node gave is left out
    /// ([`Members::recorded`]).
    ///
    /// The analysis gives it the members of the item in the order of its walk, where it is directly
    /// in the scope of the item: there a node depends only on itself, the generics of the item and
    /// `Self`.
    pub(crate) fn clean_run<'n, T: 'n, A: Allow>(
        &mut self,
        rule: &A,
        answers: &mut Answers,
        items: &mut impl Iterator<Item = &'n T>,
        node: impl Fn(&'n T) -> Option<Node<'n>>,
        mut record: impl FnMut(Ident),
    ) -> Option<&'n T> {
        let Members {
            kind,
            names,
            check_values,
            check_bodies,
            known,
            primitives,
            declined_node,
            met,
            taken,
            declined,
            recorded,
            ..
        } = self;
        // One scan for the run: it keeps no state of a node that it accepted but `seen`.
        let mut scan = Scan::new(rule, answers, *kind, (*check_values, *check_bodies), names);
        scan.seen = *recorded;
        for item in items {
            let node = match node(item) {
                Some(node) => node,
                None => return Some(item),
            };
            if let Some(&(address, end)) = known.get(*met) {
                if address == node.address() {
                    let count = end - *taken;
                    *met += 1;
                    *taken = end;
                    for (index, ident) in primitives.by_ref().take(count) {
                        if first(recorded, index) {
                            record(ident);
                        }
                    }
                    scan.seen = *recorded;
                    continue;
                }
            }
            *declined += 1;
            if *declined > DECLINED && *declined % DECLINED != 0 {
                return Some(item);
            }
            if *declined_node == Some(node.address()) || scan.node(node).is_none() {
                return Some(item);
            }
            *declined = 0;
            *recorded = scan.seen;
            for (_, ident) in scan.found.drain(..) {
                record(ident.clone());
            }
        }
        None
    }
}

/// What `Self` is in the item.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A struct, an enum or a union.
    Type,
    /// The implementor of a trait.
    Trait,
    /// The self type of an impl.
    Impl,
    /// A type that is an entry of a Referrer: it has no `Self`, and the rule is asked at every
    /// place.
    Entry,
}

/// The names that a scope declares.
#[derive(Clone, Default)]
struct Names {
    /// The type and const parameters.
    params: Vec<String>,
    /// The lifetimes, with their `'`.
    lifetimes: Vec<String>,
}

impl Names {
    /// The names of the first `n` parameters of `generics`, or `None` if one is written raw.
    fn of(generics: &Generics, n: usize) -> Option<Self> {
        let mut names = Names::default();
        for param in each(&generics.params).take(n) {
            let ident = match param {
                GenericParam::Type(param) => &param.ident,
                GenericParam::Const(param) => &param.ident,
                GenericParam::Lifetime(param) => &param.lifetime.ident,
            };
            let text = IdentText::of(ident);
            let name = plain(&text)?;
            match param {
                GenericParam::Lifetime(_) => names.lifetimes.push(format!("'{}", name)),
                _ => names.params.push(name.to_string()),
            }
        }
        Some(names)
    }
}

/// The name in `text` (an identifier's), or `None` if it is written raw (`r#u8`) or is `$crate`.
fn plain(text: &IdentText) -> Option<&str> {
    let name = text.as_str();
    (!name.starts_with("r#") && !name.starts_with('$')).then(|| name)
}

/// The elements of `p`: `Punctuated::iter()` allocates.
fn each<T, P>(p: &Punctuated<T, P>) -> impl Iterator<Item = &T> {
    p.pairs().map(Pair::into_value)
}

/// The first element of `p`, without an allocation.
fn head<T, P>(p: &Punctuated<T, P>) -> Option<&T> {
    p.pairs().next().map(Pair::into_value)
}

/// The fields of `fields`, without an allocation.
pub(crate) fn each_field(fields: &Fields) -> impl Iterator<Item = &Field> {
    let fields = match fields {
        Fields::Named(fields) => Some(&fields.named),
        Fields::Unnamed(fields) => Some(&fields.unnamed),
        Fields::Unit => None,
    };
    fields.into_iter().flat_map(each)
}

/// `Some(())` if `ok`.
fn ensure(ok: bool) -> Option<()> {
    if ok {
        Some(())
    } else {
        None
    }
}

/// Returns `true` if `output` has a reference without a lifetime or `'_`: the elision of the
/// signature, which a leaked type can break.
fn output_is_elided(output: &ReturnType) -> bool {
    struct Elided(bool);
    impl<'ast> Visit<'ast> for Elided {
        fn visit_type_reference(&mut self, i: &'ast TypeReference) {
            self.0 |= i.lifetime.is_none();
            syn::visit::visit_type_reference(self, i);
        }

        fn visit_lifetime(&mut self, i: &'ast Lifetime) {
            self.0 |= i.ident == "_";
        }
    }
    let mut elided = Elided(false);
    elided.visit_return_type(output);
    elided.0
}

/// The scan of a node or of a whole item, whose syntax lives for `'a`.
struct Scan<'a, 's, A> {
    /// The Leaker's rule.
    rule: &'s A,
    /// The answers of the rule in the call.
    answers: &'s mut Answers,
    /// What `Self` is.
    kind: Kind,
    /// The Leaker reads the values of associated consts.
    check_values: bool,
    /// The Leaker reads the bodies of methods.
    check_bodies: bool,
    /// The names of the generics of the item in scope: all, or those before a default.
    item: Cow<'s, Names>,
    /// The names of the generics of the method being scanned.
    method: Option<Names>,
    /// In the arguments of a trait path of a bound or of an impl, where `Self` and `T::A` are left
    /// to the analysis.
    in_bound: bool,
    /// In the default of a type parameter, which the analysis reads alone at the end, at a place
    /// in a default.
    in_default: bool,
    /// The [`primitive_index()`] of each name that `found` has, or that is recorded already, as
    /// bits.
    seen: u64,
    /// The primitive names that the analysis records, in its order, each with its
    /// [`primitive_index()`]: only the first of each name (see `seen`).
    found: Vec<(usize, &'a Ident)>,
    /// In the scan of a whole item, the nodes accepted: the address of each, and the length of
    /// `found` at its end.
    nodes: Vec<(usize, usize)>,
    /// In the scan of a whole item, the address of the node that it declined, if any.
    declined_node: Option<usize>,
}

impl<'a, 's, A: Allow> Scan<'a, 's, A> {
    /// A scan of a part of an item of `kind` with the generics `names`, with the flags
    /// `check_values` and `check_bodies`.
    fn new(
        rule: &'s A,
        answers: &'s mut Answers,
        kind: Kind,
        (check_values, check_bodies): (bool, bool),
        names: &'s Names,
    ) -> Self {
        Scan {
            rule,
            answers,
            kind,
            check_values,
            check_bodies,
            item: Cow::Borrowed(names),
            method: None,
            in_bound: false,
            in_default: false,
            seen: 0,
            found: Vec::new(),
            nodes: Vec::new(),
            declined_node: None,
        }
    }

    /// Asks the rule about `path` where the scan is: as the analysis does, without the arguments.
    /// `first` is the name of its first segment.
    fn ask(&mut self, path: &Path, first: &str) -> Option<()> {
        if self.kind == Kind::Entry {
            // An entry is written wherever a copy has its type: in a value and in a default too.
            return ensure(
                ALL_PLACES
                    .iter()
                    .all(|&place| self.answers.allow_path(self.rule, path, Some(first), place)),
            );
        }
        let place = Place {
            in_value: false,
            in_default: self.in_default,
        };
        ensure(self.answers.allow_path(self.rule, path, Some(first), place))
    }

    /// Records the primitive name `ident` (`name`), copied as written.
    fn primitive(&mut self, ident: &'a Ident, name: &str) -> Option<()> {
        let index = primitive_index(name)?;
        self.found_primitive(index, ident);
        Some(())
    }

    /// Notes the primitive name `ident`, of the [`primitive_index()`] `index`, if it is the first.
    fn found_primitive(&mut self, index: usize, ident: &'a Ident) {
        if first(&mut self.seen, index) {
            self.found.push((index, ident));
        }
    }

    fn names(&self) -> impl Iterator<Item = &Names> {
        std::iter::once(&*self.item).chain(&self.method)
    }

    fn is_param(&self, name: &str) -> bool {
        self.names()
            .any(|names| names.params.iter().any(|param| param == name))
    }

    /// Scans the node `node`.
    #[inline(always)]
    fn node(&mut self, node: Node<'a>) -> Option<()> {
        match node {
            Node::Field(field) => self.field(field),
            Node::TraitFn(item) => self.trait_fn(item),
            Node::TraitType(item) => self.trait_type(item),
            Node::TraitConst(item) => self.trait_const(item),
            Node::ImplFn(item) => self.impl_fn(item),
            Node::ImplType(item) => self.impl_type(item),
            Node::ImplConst(item) => self.impl_const(item),
        }
    }

    /// Scans the node `node` of the whole item, and notes it accepted or declined.
    fn item_node(&mut self, node: Node<'a>) -> Option<()> {
        if self.node(node).is_none() {
            self.declined_node = Some(node.address());
            return None;
        }
        self.nodes.push((node.address(), self.found.len()));
        Some(())
    }

    /// Runs `f` with the generics `generics` of a method in scope.
    fn with_generics(
        &mut self,
        generics: &'a Generics,
        f: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        self.method = Some(Names::of(generics, generics.params.len())?);
        let result = self.generics(generics, false).and_then(|()| f(self));
        self.method = None;
        result
    }

    /// Scans the defaults of the type parameters of the item's `generics`, as the analysis reads
    /// them: each alone, at the end, with the parameters before it, at a place in a default.
    fn defaults(&mut self, generics: &'a Generics) -> Option<()> {
        for (index, param) in each(&generics.params).enumerate() {
            if let GenericParam::Type(TypeParam {
                default: Some(default),
                ..
            }) = param
            {
                self.item = Cow::Owned(Names::of(generics, index)?);
                self.in_default = true;
                self.ty(default)?;
                self.in_default = false;
            }
        }
        Some(())
    }

    /// The fields of the whole item, each a node.
    fn fields(&mut self, fields: impl IntoIterator<Item = &'a Field>) -> Option<()> {
        for field in fields {
            self.item_node(Node::Field(field))?;
        }
        Some(())
    }

    fn field(&mut self, field: &'a Field) -> Option<()> {
        self.attrs(&field.attrs)?;
        self.vis(&field.vis)?;
        self.ty(&field.ty)
    }

    fn trait_const(&mut self, item: &'a TraitItemConst) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.no_generics(&item.generics)?;
        self.ty(&item.ty)?;
        match &item.default {
            Some((_, value)) if self.check_values => self.value(value),
            _ => Some(()),
        }
    }

    fn trait_fn(&mut self, item: &'a TraitItemFn) -> Option<()> {
        self.attrs(&item.attrs)?;
        ensure(!(self.check_bodies && item.default.is_some()))?;
        self.signature(&item.sig)
    }

    fn trait_type(&mut self, item: &'a TraitItemType) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.no_generics(&item.generics)?;
        ensure(item.default.is_none())?;
        for bound in each(&item.bounds) {
            self.bound(bound)?;
        }
        Some(())
    }

    fn impl_const(&mut self, item: &'a ImplItemConst) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.no_generics(&item.generics)?;
        self.ty(&item.ty)?;
        if self.check_values {
            self.value(&item.expr)?;
        }
        Some(())
    }

    fn impl_fn(&mut self, item: &'a ImplItemFn) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        ensure(!self.check_bodies)?;
        self.signature(&item.sig)
    }

    fn impl_type(&mut self, item: &'a ImplItemType) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.no_generics(&item.generics)?;
        self.ty(&item.ty)
    }

    fn no_generics(&self, generics: &Generics) -> Option<()> {
        ensure(generics.params.is_empty() && generics.where_clause.is_none())
    }

    fn signature(&mut self, sig: &'a Signature) -> Option<()> {
        ensure(sig.asyncness.is_none() && sig.variadic.is_none())?;
        self.with_generics(&sig.generics, |scan| {
            for input in each(&sig.inputs) {
                match input {
                    // `&'a self` is `&'a Self`.
                    FnArg::Receiver(receiver) => {
                        scan.attrs(&receiver.attrs)?;
                        scan.ty(&receiver.ty)?;
                    }
                    FnArg::Typed(arg) => {
                        scan.attrs(&arg.attrs)?;
                        scan.pat(&arg.pat)?;
                        scan.ty(&arg.ty)?;
                    }
                }
            }
            scan.return_type(&sig.output)
        })
    }

    fn pat(&self, pat: &Pat) -> Option<()> {
        match pat {
            Pat::Ident(PatIdent {
                attrs,
                by_ref: None,
                subpat: None,
                ..
            })
            | Pat::Wild(PatWild { attrs, .. }) => ensure(attrs.is_empty()),
            _ => None,
        }
    }

    /// The parameters of `generics` and its where clause. Only the item's type parameters have a
    /// default (`item`), which [`Scan::defaults()`] scans.
    fn generics(&mut self, generics: &'a Generics, item: bool) -> Option<()> {
        for param in each(&generics.params) {
            match param {
                GenericParam::Lifetime(param) => {
                    self.attrs(&param.attrs)?;
                    for bound in each(&param.bounds) {
                        self.lifetime(bound)?;
                    }
                }
                GenericParam::Type(param) => {
                    self.attrs(&param.attrs)?;
                    for bound in each(&param.bounds) {
                        self.bound(bound)?;
                    }
                    ensure(item || param.default.is_none())?;
                }
                GenericParam::Const(param) => {
                    self.attrs(&param.attrs)?;
                    // The analysis copies the type as written, and records its primitive name.
                    match unwrap_type_group(&param.ty) {
                        ty @ Type::Path(TypePath { qself: None, path })
                            if is_const_param_ty(ty) =>
                        {
                            if let Some(ident) = path.get_ident() {
                                let text = IdentText::of(ident);
                                self.primitive(ident, plain(&text)?)?;
                            }
                        }
                        _ => return None,
                    }
                    if let Some(default) = &param.default {
                        self.value(default)?;
                    }
                }
            }
        }
        for predicate in generics
            .where_clause
            .iter()
            .flat_map(|w| each(&w.predicates))
        {
            self.predicate(predicate)?;
        }
        Some(())
    }

    fn predicate(&mut self, predicate: &'a WherePredicate) -> Option<()> {
        match predicate {
            WherePredicate::Type(predicate) => {
                ensure(predicate.lifetimes.is_none())?;
                let bounded = match &predicate.bounded_ty {
                    Type::Path(TypePath { qself: None, path }) => path.get_ident(),
                    _ => None,
                };
                let text = IdentText::of(bounded?);
                let name = plain(&text)?;
                if name == "Self" {
                    ensure(self.kind == Kind::Trait)?;
                } else {
                    ensure(self.is_param(name))?;
                }
                for bound in each(&predicate.bounds) {
                    self.bound(bound)?;
                }
                Some(())
            }
            WherePredicate::Lifetime(predicate) => {
                self.lifetime(&predicate.lifetime)?;
                for bound in each(&predicate.bounds) {
                    self.lifetime(bound)?;
                }
                Some(())
            }
            _ => None,
        }
    }

    fn bound(&mut self, bound: &'a TypeParamBound) -> Option<()> {
        match bound {
            TypeParamBound::Trait(bound) => {
                ensure(bound.lifetimes.is_none() && bound.paren_token.is_none())?;
                match bound.modifier {
                    TraitBoundModifier::None => self.trait_path(&bound.path),
                    // The language's: the analysis asks nothing.
                    _ => ensure(is_relaxed_sized(bound)),
                }
            }
            TypeParamBound::Lifetime(lifetime) => self.lifetime(lifetime),
            _ => None,
        }
    }

    /// The trait of a bound or of an impl, which the analysis checks like a relative path, then
    /// its arguments.
    fn trait_path(&mut self, path: &'a Path) -> Option<()> {
        let text = IdentText::of(&head(&path.segments)?.ident);
        let name = plain(&text)?;
        if path.leading_colon.is_none() {
            ensure(name != "Self" && !self.is_param(name) && primitive_index(name).is_none())?;
            self.ask(path, name)?;
        }
        let outer = std::mem::replace(&mut self.in_bound, true);
        let result = self.arguments(path);
        self.in_bound = outer;
        result
    }

    fn ty(&mut self, ty: &'a Type) -> Option<()> {
        match ty {
            Type::Path(TypePath { qself: None, path }) => self.type_path(path),
            Type::Reference(reference) => {
                if let Some(lifetime) = &reference.lifetime {
                    self.lifetime(lifetime)?;
                }
                self.ty(&reference.elem)
            }
            Type::Ptr(ptr) => self.ty(&ptr.elem),
            Type::Slice(slice) => self.ty(&slice.elem),
            Type::Array(array) => {
                self.ty(&array.elem)?;
                self.value(&array.len)
            }
            Type::Tuple(tuple) => each(&tuple.elems).try_for_each(|elem| self.ty(elem)),
            Type::Never(_) => Some(()),
            Type::Paren(paren) => self.ty(&paren.elem),
            Type::Group(group) => self.ty(&group.elem),
            Type::BareFn(f) => {
                ensure(f.lifetimes.is_none() && f.variadic.is_none())?;
                ensure(!output_is_elided(&f.output))?;
                for arg in each(&f.inputs) {
                    ensure(arg.attrs.is_empty())?;
                    self.ty(&arg.ty)?;
                }
                self.return_type(&f.output)
            }
            _ => None,
        }
    }

    fn return_type(&mut self, output: &'a ReturnType) -> Option<()> {
        match output {
            ReturnType::Type(_, ty) => self.ty(ty),
            ReturnType::Default => Some(()),
        }
    }

    fn type_path(&mut self, path: &'a Path) -> Option<()> {
        let first = head(&path.segments)?;
        let text = IdentText::of(&first.ident);
        let name = plain(&text)?;
        let len = path.segments.len();
        if path.leading_colon.is_some() {
            // `::core` is never an entry. Another crate is an optional entry, unless the rule
            // allows it.
            if name != "core" {
                self.ask(path, name)?;
            }
            return self.arguments(path);
        }
        // A projection of a generic or `Self` is left to the analysis where it follows the bounds:
        // in a bound or a default.
        let plain_projection = !self.in_bound
            && !self.in_default
            && each(&path.segments).all(|seg| seg.arguments.is_none());
        if name == "Self" {
            return ensure(
                self.kind != Kind::Entry
                    && !self.in_bound
                    && !self.in_default
                    && first.arguments.is_none()
                    && (len == 1 || (len == 2 && self.kind == Kind::Trait && plain_projection)),
            );
        }
        if self.is_param(name) {
            return ensure(
                first.arguments.is_none() && (len == 1 || (len == 2 && plain_projection)),
            );
        }
        // A relative path: the rule decides. A primitive name is copied as written.
        let primitive = primitive_index(name);
        ensure(primitive.is_none() || (len == 1 && first.arguments.is_none()))?;
        self.ask(path, name)?;
        if let Some(index) = primitive {
            self.found_primitive(index, &first.ident);
        }
        self.arguments(path)
    }

    /// The arguments of the segments of `path`.
    fn arguments(&mut self, path: &'a Path) -> Option<()> {
        for seg in each(&path.segments) {
            match &seg.arguments {
                PathArguments::None => {}
                PathArguments::AngleBracketed(arguments) => {
                    for argument in each(&arguments.args) {
                        match argument {
                            GenericArgument::Lifetime(lifetime) => self.lifetime(lifetime)?,
                            GenericArgument::Type(ty) => self.ty(ty)?,
                            GenericArgument::Const(value) => self.value(value)?,
                            GenericArgument::AssocType(binding) if binding.generics.is_none() => {
                                self.ty(&binding.ty)?
                            }
                            _ => return None,
                        }
                    }
                }
                PathArguments::Parenthesized(arguments) => {
                    ensure(!output_is_elided(&arguments.output))?;
                    for input in each(&arguments.inputs) {
                        self.ty(input)?;
                    }
                    self.return_type(&arguments.output)?;
                }
            }
        }
        Some(())
    }

    fn lifetime(&self, lifetime: &Lifetime) -> Option<()> {
        let text = IdentText::of(&lifetime.ident);
        let name = plain(&text)?;
        ensure(
            name == "static"
                || self.names().any(|names| {
                    names
                        .lifetimes
                        .iter()
                        .any(|declared| declared[1..] == name[..])
                }),
        )
    }

    fn value(&mut self, value: &Expr) -> Option<()> {
        match value {
            Expr::Lit(ExprLit { attrs, lit }) => {
                ensure(attrs.is_empty() && !matches!(lit, Lit::Verbatim(_)))
            }
            Expr::Path(ExprPath {
                attrs,
                qself: None,
                path,
            }) => {
                let text = path.get_ident().map(IdentText::of);
                let name = text.as_ref().and_then(plain);
                ensure(attrs.is_empty() && name.map_or(false, |name| self.is_param(name)))
            }
            Expr::Paren(paren) => {
                ensure(paren.attrs.is_empty())?;
                self.value(&paren.expr)
            }
            Expr::Group(group) => {
                ensure(group.attrs.is_empty())?;
                self.value(&group.expr)
            }
            Expr::Unary(unary) => {
                ensure(unary.attrs.is_empty())?;
                self.value(&unary.expr)
            }
            Expr::Binary(binary) => {
                ensure(binary.attrs.is_empty())?;
                self.value(&binary.left)?;
                self.value(&binary.right)
            }
            Expr::Block(block) => {
                ensure(block.attrs.is_empty() && block.label.is_none())?;
                match block.block.stmts.as_slice() {
                    [Stmt::Expr(value, None)] => self.value(value),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The analysis reads the path of an attribute (the rule decides only whether it records a
    /// primitive name) and its value.
    fn attrs(&self, attrs: &[Attribute]) -> Option<()> {
        for attr in attrs {
            let path = attr.path();
            let text = IdentText::of(&head(&path.segments)?.ident);
            let name = plain(&text)?;
            ensure(
                primitive_index(name).is_none()
                    && each(&path.segments).all(|seg| seg.arguments.is_none()),
            )?;
            if let Meta::NameValue(meta) = &attr.meta {
                match &meta.value {
                    Expr::Lit(ExprLit { attrs, lit }) => {
                        ensure(attrs.is_empty() && !matches!(lit, Lit::Verbatim(_)))?
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn vis(&self, vis: &Visibility) -> Option<()> {
        match vis {
            Visibility::Restricted(restricted) => ensure(restricted.in_token.is_none()),
            _ => Some(()),
        }
    }
}
