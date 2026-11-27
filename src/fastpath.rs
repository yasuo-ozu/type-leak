//! The scan that is sure that the analysis of a part of an item finds no entry and no error, and
//! that finds the primitive names that the analysis records for [`Leaker::assertions()`], in its
//! order. One definition serves two uses:
//!
//! - A *node* is a member of the item that an `intern_*` method is given: a field (of a struct, a
//!   union or a variant of an enum), or an item of a trait or of an impl. The analysis records a
//!   node that the scan accepts by its primitive names, and does not analyze it ([`Members`]).
//! - The fast path ([`Leaker::enable_fast_path`]) scans the whole item: the parts around the nodes,
//!   each node, then the defaults of the type parameters. If it accepts every part, the Leaker
//!   records the item without analyzing it. Else the analysis takes the nodes that it accepted.
//!
//! The scan decides no error: when it is not sure, it declines, and the analysis runs. It asks the
//! rule what the analysis asks about the paths that it accepts (the same cause at the same place),
//! through the answers of the call. It accepts a part if all of these hold where the analysis
//! reads it:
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
//!   `check_bodies`, it has no body.
//! - An associated type or const has no generics, and an associated type no default. A trait or
//!   an impl has no macro item.
//! - Only the item's type parameters have defaults.
//! - No name is written raw (`r#u8`).

use crate::analyze::is_relaxed_sized;
#[cfg(doc)]
use crate::leaker::Leaker;
use crate::repeater::is_const_param_ty;
use crate::result::{Allow, Answers, Place};
use crate::util::{unwrap_type_group, Known, KNOWN_NAMES};
use std::borrow::Cow;
use syn::visit::Visit;
use syn::*;

/// An item that an `intern_*` method is given, which the fast path scans.
pub(crate) enum Fast<'a> {
    Struct(&'a ItemStruct),
    Enum(&'a ItemEnum),
    Union(&'a ItemUnion),
    Trait(&'a ItemTrait),
    Impl(&'a ItemImpl),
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

    /// What the analysis of the item needs to record the nodes that the scan accepts, or `None` if
    /// a generic of the item is written raw (then the scan accepts none).
    pub(crate) fn members(&self, check_values: bool, check_bodies: bool) -> Option<Members> {
        let generics = self.generics();
        Some(Members {
            kind: self.kind(),
            names: Names::of(generics, generics.params.len())?,
            check_values,
            check_bodies,
            known: Vec::new(),
            primitives: Vec::new().into_iter(),
            met: 0,
            taken: 0,
            declined: 0,
            recorded: 0,
        })
    }

    /// Scans the whole item for the fast path. Returns the primitive names that its analysis
    /// records, the first of each name, in its order, if the scan is sure that it finds no entry
    /// and no error. Else returns the [`Members`] for the analysis, with the nodes that the scan
    /// accepted. `rule` is the Leaker's, asked through `answers`.
    #[allow(clippy::result_large_err)]
    pub(crate) fn scan<A: Allow>(
        &self,
        rule: &A,
        answers: &mut Answers,
        check_values: bool,
        check_bodies: bool,
    ) -> std::result::Result<Vec<Ident>, Option<Members>> {
        let generics = self.generics();
        let names = match Names::of(generics, generics.params.len()) {
            Some(names) => names,
            None => return Err(None),
        };
        let mut scan = Scan {
            rule,
            answers,
            kind: self.kind(),
            check_values,
            check_bodies,
            item: Cow::Owned(names),
            method: None,
            in_bound: false,
            in_default: false,
            seen: 0,
            found: Vec::new(),
            nodes: Vec::new(),
        };
        let accepted = match self {
            Fast::Struct(item) => scan.item_struct(item),
            Fast::Enum(item) => scan.item_enum(item),
            Fast::Union(item) => scan.item_union(item),
            Fast::Trait(item) => scan.item_trait(item),
            Fast::Impl(item) => scan.item_impl(item),
        };
        if accepted.is_some() {
            return Ok(scan
                .found
                .into_iter()
                .map(|(_, ident)| ident.clone())
                .collect());
        }
        let mut members = self.members(check_values, check_bodies);
        if let Some(members) = &mut members {
            // The analysis meets the accepted nodes in order: the first node also gives the names
            // found before it.
            let end = scan.nodes.last().map_or(0, |&(_, end)| end);
            members.primitives = scan.found[..end]
                .iter()
                .map(|&(index, ident)| (index, ident.clone()))
                .collect::<Vec<_>>()
                .into_iter();
            members.known = scan.nodes;
        }
        Err(members)
    }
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

impl Node<'_> {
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

/// What the analysis of an item that an `intern_*` method is given needs to record the nodes of the
/// item that the scan accepts: what `Self` is, the generics of the item, the flags, and the nodes
/// that the scan of the whole item accepted before it declined.
pub(crate) struct Members {
    kind: Kind,
    /// The names of the generics of the item.
    names: Names,
    check_values: bool,
    check_bodies: bool,
    /// The nodes that the scan of the whole item accepted, in order: the address of each, and the
    /// number of `primitives` up to its end.
    known: Vec<(usize, usize)>,
    /// The primitive names of the `known` nodes, one node after the other, each with its
    /// [`primitive_index()`]: only the first of each name.
    primitives: std::vec::IntoIter<(usize, Ident)>,
    /// The number of `known` nodes that the analysis met.
    met: usize,
    /// The number of `primitives` of those nodes.
    taken: usize,
    /// The number of nodes in a row that the scan declined, or that it did not scan: after
    /// [`DECLINED`] of them, it scans only every [`DECLINED`]th node until it accepts one.
    declined: usize,
    /// The [`primitive_index()`] of each name that the recorded nodes gave, as bits: the Leaker
    /// keeps only the first of each name, so a later node leaves these out.
    recorded: u64,
}

/// See [`Members::declined`]: a scan that declines costs what it read, and saves nothing.
const DECLINED: usize = 8;

impl Members {
    /// Gives `record` the primitive names that the analysis of `node` records, in its order, and
    /// returns `true`, if the scan is sure that it finds no entry and no error there; else returns
    /// `false`. The analysis asks about each node of the item, in the order of its walk, where it
    /// is directly in the scope of the item. A name that an earlier recorded node gave is left out
    /// ([`Members::recorded`]).
    pub(crate) fn clean<A: Allow>(
        &mut self,
        rule: &A,
        answers: &mut Answers,
        node: Node<'_>,
        mut record: impl FnMut(Ident),
    ) -> bool {
        if let Some(&(address, end)) = self.known.get(self.met) {
            if address == node.address() {
                let count = end - self.taken;
                self.met += 1;
                self.taken = end;
                for (index, ident) in self.primitives.by_ref().take(count) {
                    if first(&mut self.recorded, index) {
                        record(ident);
                    }
                }
                return true;
            }
        }
        self.declined += 1;
        if self.declined > DECLINED && self.declined % DECLINED != 0 {
            return false;
        }
        let mut scan = Scan {
            rule,
            answers,
            kind: self.kind,
            check_values: self.check_values,
            check_bodies: self.check_bodies,
            item: Cow::Borrowed(&self.names),
            method: None,
            in_bound: false,
            in_default: false,
            seen: self.recorded,
            found: Vec::new(),
            nodes: Vec::new(),
        };
        if scan.node(node).is_none() {
            return false;
        }
        self.declined = 0;
        self.recorded = scan.seen;
        for &(_, ident) in &scan.found {
            record(ident.clone());
        }
        true
    }
}

/// Returns `true` if `index` is not among the bits of `seen` yet, and adds it.
fn first(seen: &mut u64, index: usize) -> bool {
    let bit = 1 << index;
    let first = *seen & bit == 0;
    *seen |= bit;
    first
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
        for param in generics.params.iter().take(n) {
            match param {
                GenericParam::Type(param) => names.params.push(plain(&param.ident)?),
                GenericParam::Const(param) => names.params.push(plain(&param.ident)?),
                GenericParam::Lifetime(param) => {
                    let name = plain(&param.lifetime.ident)?;
                    names.lifetimes.push(format!("'{}", name));
                }
            }
        }
        Some(names)
    }
}

/// The name of `ident`, or `None` if it is written raw (`r#u8`) or is `$crate`.
fn plain(ident: &Ident) -> Option<String> {
    let name = ident.to_string();
    (!name.starts_with("r#") && !name.starts_with('$')).then(|| name)
}

/// The number of primitive names in [`KNOWN_NAMES`].
const PRIMITIVE_COUNT: usize = {
    let (mut count, mut at) = (0, 0);
    while at < KNOWN_NAMES.len() {
        if let Known::Primitive = KNOWN_NAMES[at].2 {
            count += 1;
        }
        at += 1;
    }
    count
};

/// The primitive names of [`KNOWN_NAMES`], in its order.
const PRIMITIVES: [&str; PRIMITIVE_COUNT] = {
    let (mut names, mut count, mut at) = ([""; PRIMITIVE_COUNT], 0, 0);
    while at < KNOWN_NAMES.len() {
        if let Known::Primitive = KNOWN_NAMES[at].2 {
            names[count] = KNOWN_NAMES[at].0;
            count += 1;
        }
        at += 1;
    }
    names
};

/// The index of `name` among the primitive names of [`KNOWN_NAMES`], if it is one.
fn primitive_index(name: &str) -> Option<usize> {
    PRIMITIVES.iter().position(|known| *known == name)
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
}

impl<'a, A: Allow> Scan<'a, '_, A> {
    /// Asks the rule about `path`, a trait if `trait_`, else a type, where the scan is: as the
    /// analysis does, without the arguments. `first` is the name of its first segment.
    fn ask(&mut self, trait_: bool, path: &Path, first: &str) -> Option<()> {
        let place = Place {
            in_value: false,
            in_default: self.in_default,
        };
        ensure(
            self.answers
                .allow_path(self.rule, trait_, path, first, place),
        )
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

    /// Scans the node `node` of the whole item, and notes it accepted.
    fn item_node(&mut self, node: Node<'a>) -> Option<()> {
        self.node(node)?;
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

    /// Scans the item with the generics `generics` (in scope already) by `f`, then the defaults of
    /// its type parameters, as the analysis reads them: each alone, at the end, with the
    /// parameters before.
    fn item(
        &mut self,
        generics: &'a Generics,
        f: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        self.generics(generics, true)?;
        f(self)?;
        for (index, param) in generics.params.iter().enumerate() {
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

    fn item_struct(&mut self, item: &'a ItemStruct) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| scan.fields(&item.fields))
    }

    fn item_enum(&mut self, item: &'a ItemEnum) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| {
            for variant in &item.variants {
                scan.attrs(&variant.attrs)?;
                scan.fields(&variant.fields)?;
                if let Some((_, discriminant)) = &variant.discriminant {
                    scan.value(discriminant)?;
                }
            }
            Some(())
        })
    }

    fn item_union(&mut self, item: &'a ItemUnion) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| scan.fields(&item.fields.named))
    }

    fn item_trait(&mut self, item: &'a ItemTrait) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.vis(&item.vis)?;
        self.item(&item.generics, |scan| {
            for bound in &item.supertraits {
                scan.bound(bound)?;
            }
            for item in &item.items {
                let node = match item {
                    TraitItem::Fn(item) => Node::TraitFn(item),
                    TraitItem::Type(item) => Node::TraitType(item),
                    TraitItem::Const(item) => Node::TraitConst(item),
                    _ => return None,
                };
                scan.item_node(node)?;
            }
            Some(())
        })
    }

    fn item_impl(&mut self, item: &'a ItemImpl) -> Option<()> {
        self.attrs(&item.attrs)?;
        self.item(&item.generics, |scan| {
            if let Some((_, path, _)) = &item.trait_ {
                scan.trait_path(path)?;
            }
            scan.ty(&item.self_ty)?;
            for item in &item.items {
                let node = match item {
                    ImplItem::Fn(item) => Node::ImplFn(item),
                    ImplItem::Type(item) => Node::ImplType(item),
                    ImplItem::Const(item) => Node::ImplConst(item),
                    _ => return None,
                };
                scan.item_node(node)?;
            }
            Some(())
        })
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
        for bound in &item.bounds {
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
            for input in &sig.inputs {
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
    /// default, which [`Scan::item()`] scans.
    fn generics(&mut self, generics: &'a Generics, item: bool) -> Option<()> {
        for param in &generics.params {
            match param {
                GenericParam::Lifetime(param) => {
                    self.attrs(&param.attrs)?;
                    for bound in &param.bounds {
                        self.lifetime(bound)?;
                    }
                }
                GenericParam::Type(param) => {
                    self.attrs(&param.attrs)?;
                    for bound in &param.bounds {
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
                                self.primitive(ident, &plain(ident)?)?;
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
        for predicate in generics.where_clause.iter().flat_map(|w| &w.predicates) {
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
                let name = plain(bounded?)?;
                if name == "Self" {
                    ensure(self.kind == Kind::Trait)?;
                } else {
                    ensure(self.is_param(&name))?;
                }
                for bound in &predicate.bounds {
                    self.bound(bound)?;
                }
                Some(())
            }
            WherePredicate::Lifetime(predicate) => {
                self.lifetime(&predicate.lifetime)?;
                for bound in &predicate.bounds {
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
        let first = path.segments.first()?;
        let name = plain(&first.ident)?;
        if path.leading_colon.is_none() {
            ensure(name != "Self" && !self.is_param(&name) && primitive_index(&name).is_none())?;
            self.ask(true, path, &name)?;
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
            Type::Tuple(tuple) => tuple.elems.iter().try_for_each(|elem| self.ty(elem)),
            Type::Never(_) => Some(()),
            Type::Paren(paren) => self.ty(&paren.elem),
            Type::Group(group) => self.ty(&group.elem),
            Type::BareFn(f) => {
                ensure(f.lifetimes.is_none() && f.variadic.is_none())?;
                ensure(!output_is_elided(&f.output))?;
                for arg in &f.inputs {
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
        let first = path.segments.first()?;
        let name = plain(&first.ident)?;
        let len = path.segments.len();
        if path.leading_colon.is_some() {
            // `::core` is never an entry. Another crate is an optional entry, unless the rule
            // allows it.
            if name != "core" {
                self.ask(false, path, &name)?;
            }
            return self.arguments(path);
        }
        // A projection of a generic or `Self` is left to the analysis where it follows the bounds:
        // in a bound or a default.
        let plain_projection = !self.in_bound
            && !self.in_default
            && path.segments.iter().all(|seg| seg.arguments.is_none());
        if name == "Self" {
            return ensure(
                !self.in_bound
                    && !self.in_default
                    && first.arguments.is_none()
                    && (len == 1 || (len == 2 && self.kind == Kind::Trait && plain_projection)),
            );
        }
        if self.is_param(&name) {
            return ensure(
                first.arguments.is_none() && (len == 1 || (len == 2 && plain_projection)),
            );
        }
        // A relative path: the rule decides. A primitive name is copied as written.
        let primitive = primitive_index(&name);
        ensure(primitive.is_none() || (len == 1 && first.arguments.is_none()))?;
        self.ask(false, path, &name)?;
        if let Some(index) = primitive {
            self.found_primitive(index, &first.ident);
        }
        self.arguments(path)
    }

    /// The arguments of the segments of `path`.
    fn arguments(&mut self, path: &'a Path) -> Option<()> {
        for seg in &path.segments {
            match &seg.arguments {
                PathArguments::None => {}
                PathArguments::AngleBracketed(arguments) => {
                    for argument in &arguments.args {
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
                    for input in &arguments.inputs {
                        self.ty(input)?;
                    }
                    self.return_type(&arguments.output)?;
                }
            }
        }
        Some(())
    }

    fn lifetime(&self, lifetime: &Lifetime) -> Option<()> {
        let name = plain(&lifetime.ident)?;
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
                let name = path.get_ident().and_then(plain);
                ensure(attrs.is_empty() && name.map_or(false, |name| self.is_param(&name)))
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
            let name = plain(&path.segments.first()?.ident)?;
            ensure(
                primitive_index(&name).is_none()
                    && path.segments.iter().all(|seg| seg.arguments.is_none()),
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
