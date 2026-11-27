//! The scan that every `intern_*` method makes first: it records a part of an item that certainly
//! has no entry and no error (the whole item, its header with the defaults of its type parameters,
//! or a member) by its primitive names, without analyzing it. Everything that the Leaker gives back
//! must be what it gives when the analysis reads every part: the context ids, `assertions()`, the
//! result (its tokens, its `Debug`, its errors, `finish()` and `repeater_impls()`), also after later
//! calls. Only the rule may be asked fewer times.
//!
//! Attributes tell what the analysis read. The scan accepts a plain attribute without asking the
//! rule, and declines a raw one; the analysis asks the rule about every attribute path:
//!
//! - A *probe* (`#[tl_probe]` on the item, `#[tl_probe_0]`, `#[tl_probe_1]`, .. on its members)
//!   is asked if the analysis read that part: the item's if it read the header (with the defaults
//!   of the type parameters). No probe is asked if the scan took the item whole.
//! - A *tag* (`#[r#tl_analyzed]`, `#[r#tl_analyzed_0]`, ..) makes the scan decline that part, so
//!   the analysis reads every part of a tagged item. The tests assert that it asked about every
//!   tag.
//!
//! The tests compare each item with its tagged twin, and pin what the scan takes whole and what it
//! leaves to the analysis, so that they cannot pass by taking nothing. The spans of the assertions
//! need `span-locations` (tests/crates/spans compares them).

use crate::common;

use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path as FsPath, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};
use syn::visit::Visit;
use syn::*;
use template_quote::ToTokens;
use type_leak::*;

/// The name of the probes, plain.
const PROBE: &str = "tl_probe";

/// The name of the tags, written raw.
const TAG: &str = "r#tl_analyzed";

/// The rule `inner`, which notes the questions about probes and tags, and allows the tags.
#[derive(Clone)]
struct Probed<R> {
    inner: R,
    asked: Rc<RefCell<Vec<String>>>,
}

impl<R: Allow> Allow for Probed<R> {
    fn allow(&self, cause: &Cause, place: Place) -> bool {
        if let Cause::Unknown(path) = cause {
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
        self.inner.allow(cause, place)
    }
}

/// `item` with the attribute that `attr` makes for the item (`None`) first, and for each member
/// (`Some(n)`, in order) last: its fields (also those of the variants of an enum), and the items of
/// a trait or of an impl (also a macro, which the analysis always reads).
fn marked(mut item: Item, attr: impl Fn(Option<usize>) -> Attribute) -> Item {
    let mut n = 0;
    let mut next = || {
        n += 1;
        attr(Some(n - 1))
    };
    match &mut item {
        Item::Struct(item) => {
            item.attrs.insert(0, attr(None));
            item.fields.iter_mut().for_each(|f| f.attrs.push(next()));
        }
        Item::Enum(item) => {
            item.attrs.insert(0, attr(None));
            for variant in &mut item.variants {
                variant.fields.iter_mut().for_each(|f| f.attrs.push(next()));
            }
        }
        Item::Union(item) => {
            item.attrs.insert(0, attr(None));
            item.fields
                .named
                .iter_mut()
                .for_each(|f| f.attrs.push(next()));
        }
        Item::Trait(item) => {
            item.attrs.insert(0, attr(None));
            for member in &mut item.items {
                match member {
                    TraitItem::Fn(member) => member.attrs.push(next()),
                    TraitItem::Type(member) => member.attrs.push(next()),
                    TraitItem::Const(member) => member.attrs.push(next()),
                    TraitItem::Macro(member) => member.attrs.push(next()),
                    _ => (),
                }
            }
        }
        Item::Impl(item) => {
            item.attrs.insert(0, attr(None));
            for member in &mut item.items {
                match member {
                    ImplItem::Fn(member) => member.attrs.push(next()),
                    ImplItem::Type(member) => member.attrs.push(next()),
                    ImplItem::Const(member) => member.attrs.push(next()),
                    ImplItem::Macro(member) => member.attrs.push(next()),
                    _ => (),
                }
            }
        }
        _ => panic!("not an item for an `intern_*` method"),
    }
    item
}

/// The attribute `#[{name}]` for the item, `#[{name}_{n}]` for its member `n`.
fn attribute(name: &str, at: Option<usize>) -> Attribute {
    let name = match at {
        Some(n) => format!("{}_{}", name, n),
        None => name.to_string(),
    };
    let path: Path = parse_str(&name).unwrap();
    parse_quote!(#[#path])
}

/// `item` with probes.
fn probed(item: Item) -> Item {
    marked(item, |at| attribute(PROBE, at))
}

/// `item` with tags: the analysis reads every part of it.
fn tagged(item: &Item) -> Item {
    marked(item.clone(), |at| attribute(TAG, at))
}

/// The number of tags of a tagged item: on the item and on each member.
fn tags(item: &Item) -> usize {
    let tags = std::cell::Cell::new(0);
    marked(item.clone(), |_| {
        tags.set(tags.get() + 1);
        parse_quote!(#[a])
    });
    tags.get()
}

/// [`probed()`] of `source`.
fn item(source: &str) -> Item {
    probed(parse_str(source).unwrap_or_else(|e| panic!("{}: {}", source, e)))
}

/// What the Leaker reads, whether it reduces its graph after each item, and whether it interns the
/// items a second time (the later calls find what the first left).
#[derive(Clone, Copy, Debug)]
struct Flags {
    values: bool,
    bodies: bool,
    reduce: bool,
    again: bool,
}

const fn flags(values: bool, bodies: bool) -> Flags {
    Flags {
        values,
        bodies,
        reduce: false,
        again: true,
    }
}

/// `flags` without the second round of calls: for the sweeps, in which the items of a file are a
/// sequence of calls already.
const fn once(flags: Flags) -> Flags {
    Flags {
        again: false,
        ..flags
    }
}

const FLAGS: [Flags; 4] = [
    flags(false, false),
    flags(true, false),
    flags(false, true),
    flags(true, true),
];

/// Everything that a Leaker gives back after it interned some items, as text.
#[derive(Debug, PartialEq)]
struct Observed {
    /// The ids that the calls returned (each item twice: the second call finds what the first
    /// left), and that of a scope entered after them.
    ids: Vec<String>,
    assertions: String,
    tokens: String,
    debug: String,
    errors: Vec<String>,
    finish: String,
    impls: String,
}

/// What interning `items` in one Leaker (twice if `flags.again`) gives back (or the message of its
/// panic), and for each item of the first round the probes and tags that the rule was asked about.
fn observe<R: Allow + Clone>(
    items: &[Item],
    rule: &R,
    flags: Flags,
) -> (std::result::Result<Observed, String>, Vec<Vec<String>>) {
    let asked = Rc::new(RefCell::new(Vec::new()));
    let mut read = Vec::new();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut leaker = Leaker::with_rule(Probed {
            inner: rule.clone(),
            asked: asked.clone(),
        });
        leaker.check_values = flags.values;
        leaker.check_bodies = flags.bodies;
        let mut ids = Vec::new();
        for round in 0..1 + usize::from(flags.again) {
            for item in items {
                asked.borrow_mut().clear();
                ids.push(common::intern_item(&mut leaker, item).to_string());
                if round == 0 {
                    read.push(asked.borrow_mut().split_off(0));
                }
                if flags.reduce {
                    leaker.reduce_roots();
                }
            }
        }
        // A later scope, which finds what the calls left.
        let (id, ()) = leaker.enter_generics(&parse_quote!(<T>), |view| {
            view.visit_type(&parse_quote!(Rel<T, u8>))
        });
        ids.push(id.to_string());
        let assertions = leaker.assertions().to_string();
        let result = leaker.result();
        let impls = match result.repeater_impls(common::test_projection()) {
            Ok(impls) => impls
                .iter()
                .map(|r| r.to_token_stream().to_string())
                .collect::<Vec<_>>()
                .join("\n"),
            Err(error) => format!("{:?}", error),
        };
        let tokens = result.to_token_stream().to_string();
        let debug = format!("{:?}", result);
        let errors = result
            .errors()
            .iter()
            .map(|error| format!("{:?}", error))
            .collect();
        let finish = match result.finish() {
            Ok(referrer) => referrer.to_token_stream().to_string(),
            Err(errors) => errors.to_token_stream().to_string(),
        };
        Observed {
            ids,
            assertions,
            tokens,
            debug,
            errors,
            finish,
            impls,
        }
    }));
    let outcome = outcome.map_err(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    });
    (outcome, read)
}

/// Interns `items` (with probes) in one Leaker and their tagged twins in another, asserts that the
/// analysis read every part of the twins, and panics if anything differs. Returns, for each item,
/// the probes that the rule was asked about: none if the scan took the item whole.
fn compare<R: Allow + Clone>(
    items: &[Item],
    rule: &R,
    flags: Flags,
    what: &str,
) -> Vec<Vec<String>> {
    let twins: Vec<Item> = items.iter().map(tagged).collect();
    let (analyzed, read) = observe(&twins, rule, flags);
    if analyzed.is_ok() {
        for (twin, read) in twins.iter().zip(&read) {
            let tags = read.iter().filter(|name| name.starts_with(TAG)).count();
            assert_eq!(
                tags,
                self::tags(twin),
                "the analysis did not read every part ({}): {}",
                what,
                twin.to_token_stream()
            );
        }
    }
    let (scanned, read) = observe(items, rule, flags);
    if scanned != analyzed {
        // The first item that differs alone, for the message.
        let culprit = items.iter().find(|item| {
            let one = std::slice::from_ref(*item);
            observe(one, rule, flags).0 != observe(&[tagged(item)], rule, flags).0
        });
        panic!(
            "the scan differs from the analysis ({}, {:?}){}\nscanned: {:#?}\nanalyzed: {:#?}",
            what,
            flags,
            culprit.map_or_else(String::new, |item| format!(
                " for {}",
                item.to_token_stream()
            )),
            scanned,
            analyzed
        );
    }
    read
}

/// Whether the scan takes each of `items` whole, after checking that it changes nothing.
fn taken_all<R: Allow + Clone>(items: &[Item], rule: &R, flags: Flags, what: &str) -> Vec<bool> {
    let read = compare(items, rule, flags, what);
    read.iter().map(|read| read.is_empty()).collect()
}

/// Whether the scan takes `source` whole under `rule` with `flags`, after checking that it changes
/// nothing.
fn taken<R: Allow + Clone>(source: &str, rule: &R, flags: Flags) -> bool {
    taken_all(&[item(source)], rule, flags, source)[0]
}

// ── The items of the crate ──

/// Gathers the items of the kinds of the `intern_*` methods, also those in modules and bodies.
#[derive(Default)]
struct Gather(Vec<Item>);

impl<'ast> Visit<'ast> for Gather {
    fn visit_item(&mut self, i: &'ast Item) {
        if matches!(
            i,
            Item::Struct(_) | Item::Enum(_) | Item::Union(_) | Item::Trait(_) | Item::Impl(_)
        ) {
            self.0.push(probed(i.clone()));
        }
        syn::visit::visit_item(self, i);
    }
}

/// The `.rs` files under `dir`, if it exists: the published package has no tests/crates/ and no
/// examples/.
fn rust_files(dir: &FsPath, found: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(entries) => entries.map(|entry| entry.unwrap().path()).collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{}: {}", dir.display(), e),
    };
    entries.sort();
    for path in entries {
        if path.is_dir() {
            if path.file_name().map_or(false, |name| name != "target") {
                rust_files(&path, found);
            }
        } else if path.extension().map_or(false, |ext| ext == "rs") {
            found.push(path);
        }
    }
}

/// Whether the corpus has the test crates: the floors of the sweeps are measured on it, not on the
/// published package.
fn whole_corpus() -> bool {
    FsPath::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/crates")
        .is_dir()
}

/// The items of each `.rs` file of src/, tests/crates/ and examples/, by file, with probes.
fn corpus() -> Vec<(String, Vec<Item>)> {
    let root = FsPath::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for dir in ["src", "tests/crates", "examples"] {
        rust_files(&root.join(dir), &mut files);
    }
    let mut corpus = Vec::new();
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        let file = parse_file(&text).unwrap_or_else(|e| panic!("{}: {}", path.display(), e));
        let mut gather = Gather::default();
        gather.visit_file(&file);
        let name = path.strip_prefix(root).unwrap().display().to_string();
        corpus.push((name, gather.0));
    }
    corpus
}

/// A rule that answers by the length of the first name of a path, the other way in a default:
/// the scan must ask what the analysis asks, at the same place.
fn odd_rule(cause: &Cause, place: Place) -> bool {
    let even = cause.path().map_or(false, |path| {
        path.segments
            .first()
            .map_or(false, |seg| seg.ident.to_string().len() % 2 == 0)
    });
    even != place.in_default
}

fn std_rule() -> Rules {
    Rules::new().primitive().prelude().std_crates()
}

/// Compares every item of `corpus` with its twin under `rule` and `flags`, the items of a file in
/// one Leaker. Returns how many items the scan took whole, and how many there are.
fn sweep<R: Allow + Clone>(
    corpus: &[(String, Vec<Item>)],
    rule: &R,
    flags: Flags,
    name: &str,
) -> (usize, usize) {
    let (mut taken, mut items) = (0, 0);
    for (file, file_items) in corpus {
        let what = format!("{} in {}", name, file);
        taken += taken_all(file_items, rule, flags, &what)
            .into_iter()
            .filter(|&taken| taken)
            .count();
        items += file_items.len();
    }
    println!("{}, {:?}: {} of {} items taken", name, flags, taken, items);
    (taken, items)
}

/// The items of the crate under the rule that takes the most, the items of a file in one Leaker.
#[test]
fn the_items_of_the_crate() {
    let rule = std_rule().external_crates().crate_paths();
    let (taken, items) = sweep(&corpus(), &rule, once(FLAGS[0]), "crate");
    assert!(
        !whole_corpus() || taken * 8 >= items,
        "{} of {}",
        taken,
        items
    );
}

/// Of the items of the crate that have no entry and no error, the scan takes most whole (no probe
/// is asked). `the_items_of_the_crate()` compares them with their twins.
#[test]
fn the_scan_takes_most_items_without_entries_and_errors() {
    let rule = std_rule().external_crates().crate_paths();
    let (mut clean, mut taken) = (0, 0);
    for (_, items) in corpus() {
        for item in &items {
            let asked = Rc::new(RefCell::new(Vec::new()));
            let mut leaker = Leaker::with_rule(Probed {
                inner: rule.clone(),
                asked: asked.clone(),
            });
            common::intern_item(&mut leaker, item);
            let result = leaker.result();
            if result.errors().is_empty() && result.finish().unwrap().iter().next().is_none() {
                clean += 1;
                taken += usize::from(asked.borrow().is_empty());
            }
        }
    }
    println!(
        "{} of {} items without entries and errors taken",
        taken, clean
    );
    assert!(
        !whole_corpus() || (clean >= 100 && taken * 10 >= clean * 8),
        "{} of {}",
        taken,
        clean
    );
}

/// The items of the crate under more rules and flags. Run it with
/// `cargo test --test leaker fast_path -- --ignored`.
#[test]
#[ignore = "a broad sweep; the_items_of_the_crate() sweeps the corpus under one rule"]
fn the_items_of_the_crate_under_more_rules() {
    let corpus = corpus();
    let floor = |name: &str, (taken, items): (usize, usize), per: usize| {
        assert!(
            !whole_corpus() || taken * per >= items,
            "{}: {} of {}",
            name,
            taken,
            items
        );
    };
    // Only the paths of `::core` are free.
    floor("()", sweep(&corpus, &(), once(FLAGS[0]), "()"), 20);
    let primitive = Rules::new().primitive();
    floor(
        "primitive",
        sweep(&corpus, &primitive, once(FLAGS[0]), "primitive"),
        10,
    );
    let prelude = Rules::new().primitive().prelude();
    floor(
        "prelude",
        sweep(&corpus, &prelude, once(FLAGS[0]), "prelude"),
        8,
    );
    floor("std", sweep(&corpus, &std_rule(), once(FLAGS[0]), "std"), 8);
    floor(
        "values",
        sweep(&corpus, &std_rule(), once(FLAGS[3]), "values"),
        8,
    );
    let external = std_rule().external_crates();
    floor(
        "external",
        sweep(&corpus, &external, once(FLAGS[0]), "external"),
        8,
    );
    let odd = odd_rule as fn(&Cause, Place) -> bool;
    floor(
        "closure",
        sweep(&corpus, &odd, once(FLAGS[0]), "closure"),
        8,
    );
    sweep(&corpus, &odd, once(FLAGS[3]), "closure");
    // A second call of each item.
    sweep(&corpus, &std_rule(), FLAGS[0], "std");
}

// ── Pinned items ──

/// Items that the scan takes whole under [`std_rule()`].
const TAKEN: &[&str] = &[
    "struct S { a: u8, b: ::std::vec::Vec<u32>, c: Option<Box<str>>, d: [::core::primitive::u16; 4] }",
    "pub struct P<'a, T: Clone + ?Sized + 'a, const N: usize>(&'a T, [u8; N], ::core::marker::PhantomData<&'a T>) where T: ::core::fmt::Debug;",
    "#[derive(Clone, Debug)] #[doc = \"doc\"] pub(crate) struct A { #[doc = \"field\"] pub(super) x: u8 }",
    "struct L { next: Option<Box<Self>>, len: usize }",
    "enum E<T> { A, B(T, &'static str), C { x: (u8, i64), y: fn(u8) -> u16, z: *const [T] } }",
    "#[repr(u8)] enum D { A = 1, B = -2 + 3, C = (1 << 3) }",
    "enum V<const N: usize> { A(u8), #[doc = \"b\"] B(u16) = N, C { c: u32 }, D = 4, E(i8) }",
    "union U<T: Copy> { a: u32, b: f32, c: ::core::mem::ManuallyDrop<T> }",
    "pub trait Tr: Clone + Sized + 'static {
        type A: Default + Into<u8>;
        const N: usize;
        fn f(&self, x: u8) -> Self::A;
        fn g<'a>(&'a self, s: &'a str) -> &'a str where Self: Sized;
        fn h(&mut self, f: fn(u8) -> u16) -> Option<Self> { None }
        unsafe extern \"C\" fn i(self: Box<Self>, _: !) -> ::std::string::String;
    }",
    "trait Gen<T, U = Vec<T>, const N: usize = 3> { fn get(&self, i: [T; N]) -> Option<&U>; }",
    "trait Conv<T: Iterator<Item = u8>> where T: Clone { fn first(it: T) -> T::Item; fn all<F: Fn(u8) -> bool>(f: F) -> bool; }",
    "trait Values<const N: usize> { const A: usize = N * 2 + 1; const B: [u8; { N }]; }",
    "impl<T: Clone> ::core::clone::Clone for ::std::vec::Vec<T> { fn clone(&self) -> Self { ::core::unimplemented!() } }",
    "impl ::core::default::Default for ::std::string::String { const X: u8 = 3; fn default() -> Self { Self::new() } }",
    "impl<'a, T> ::core::iter::Iterator for ::std::slice::Iter<'a, T> { type Item = &'a T; fn next(&mut self) -> Option<&'a T> { None } }",
    // The primitive names in the order of the analysis: the generics with the where clause, the
    // rest, then the defaults.
    "struct O<T = u16, const N: u8 = 1>(u32, [u64; N], T, u8);",
    "trait O<T = i16>: Into<u64> where T: Into<u32> { fn f(&self, x: i8) -> u16; }",
    "impl<T: Into<u8>> ::core::convert::From<u16> for ::std::vec::Vec<(T, u32)> where T: Into<u64> { const X: i8 = 1; }",
];

/// Items that the scan does not take whole under [`std_rule()`], one for each form that it does
/// not take, with the form.
const LEFT: &[(&str, &str)] = &[
    ("a relative path", "struct S(Local);"),
    ("a path of another crate", "struct S(::serde::Value);"),
    ("a relative trait", "struct S<T: Local>(T);"),
    ("`Self` in a default", "trait Tr<Rhs = Self> {}"),
    ("`Self` in a bound", "trait Tr: PartialEq<Self> {}"),
    ("`Self` in the trait of an impl", "impl PartialEq<Self> for ::std::string::String {}"),
    (
        "`Self::A` outside a trait",
        "impl ::core::iter::Iterator for ::std::vec::IntoIter<u8> { type Item = u8; fn next(&mut self) -> Option<Self::Item> { None } }",
    ),
    ("a predicate on `Self` outside a trait", "struct S(u8) where Self: Sized;"),
    ("a predicate on a type", "struct S<T>(T) where ::std::vec::Vec<T>: Clone;"),
    ("a predicate on a projection", "struct S<T: Iterator>(T) where T::Item: Clone;"),
    ("a projection in a bound", "struct S<T: Iterator, U: From<T::Item>>(T, U);"),
    ("a projection in a default", "struct S<T: Iterator, U = T::Item>(T, U);"),
    ("a projection with arguments", "trait Tr<T: Iterator> { fn f(&self) -> T::Item<u8>; }"),
    ("`'_`", "struct S(::core::cell::Ref<'_, u8>);"),
    ("a lifetime that is not declared", "struct S(&'a u8);"),
    ("the elided output of a function pointer", "struct S(fn(&u8) -> &u8);"),
    ("the elided output of `Fn(..)`", "struct S<F: Fn(&u8) -> &u8>(F);"),
    ("a function pointer with `for<..>`", "struct S(for<'a> fn(&'a u8) -> &'a u8);"),
    ("a bound with `for<..>`", "struct S<F: for<'a> Fn(&'a u8)>(F);"),
    ("a predicate with `for<..>`", "struct S<F>(F) where for<'a> F: Fn(&'a u8);"),
    ("a bound in parentheses", "struct S<T: (Clone)>(T);"),
    ("a trait object", "struct S(Box<dyn ::core::any::Any>);"),
    ("`impl Trait`", "trait Tr { fn f(&self, x: impl Clone); }"),
    ("`_`", "struct S(Vec<_>);"),
    ("a type macro", "struct S(m!());"),
    ("a qualified path", "struct S<T: Iterator>(<T as Iterator>::Item);"),
    ("a generic associated type", "trait Tr { type A<'a>; }"),
    ("a bound of an associated type", "struct S<T: Iterator<Item: Clone>>(T);"),
    ("the default of an associated type", "trait Tr { type A = u8; }"),
    ("a raw name", "struct S(r#u8);"),
    ("a path in a value", "struct S([u8; LEN]);"),
    ("a relative discriminant", "enum E { A = 1, B(u8) = LEN, C }"),
    ("a call in a value", "struct S([u8; ::core::mem::size_of::<u64>()]);"),
    ("an attribute in a value", "struct S([u8; { #[allow(unused)] 3 }]);"),
    ("a statement in a value", "struct S<const N: usize = { let n = 2; n }>;"),
    ("an attribute with an expression", "#[doc = concat!(\"a\")] struct S;"),
    ("an attribute named like a primitive", "#[u8] struct S;"),
    ("an attribute of a variant named like a primitive", "enum E { #[u8] A(u16), B }"),
    ("`pub(in ..)`", "pub(in crate::m) struct S;"),
    ("a const parameter of another type", "struct S<const N: ::my::Idx>;"),
    ("an `async` method", "trait Tr { async fn f(&self); }"),
    ("a C-variadic function pointer", "struct S(unsafe extern \"C\" fn(u8, ...));"),
    ("a pattern", "trait Tr { fn f(&self, (a, b): (u8, u8)); }"),
    ("a `ref` binding", "trait Tr { fn f(&self, ref a: u8); }"),
    ("the default of a method's parameter", "trait Tr { fn f<T = u8>(); }"),
    ("a macro item", "trait Tr { m!(); }"),
    ("a macro item of an impl", "impl ::core::clone::Clone for ::std::string::String { m!(); fn clone(&self) -> Self { todo!() } }"),
    ("a primitive with arguments", "struct S(u8<u8>);"),
    ("a generic with arguments", "struct S<T>(T<u8>);"),
];

#[test]
fn the_scan_takes_plain_items() {
    for source in TAKEN {
        for &flags in &FLAGS[..2] {
            assert!(
                taken(source, &std_rule(), flags),
                "{} ({:?})",
                source,
                flags
            );
        }
    }
}

/// The analysis runs for each: it reads a part with a probe, or it finds an entry, an error or a
/// primitive name (a discriminant and the attributes of a variant have no probe).
#[test]
fn the_scan_leaves_the_rest_to_the_analysis() {
    for (form, source) in LEFT {
        for &flags in &FLAGS {
            let item = item(source);
            let read = compare(std::slice::from_ref(&item), &std_rule(), flags, source);
            let mut leaker = Leaker::with_rule(std_rule());
            leaker.check_values = flags.values;
            leaker.check_bodies = flags.bodies;
            common::intern_item(&mut leaker, &item);
            let assumed = !leaker.assertions().is_empty();
            let result = leaker.result();
            let found = assumed
                || !result.errors().is_empty()
                || result.finish().unwrap().iter().count() > 0;
            assert!(!read[0].is_empty() || found, "{}: {}", form, source);
        }
    }
}

/// The rule decides, asked as the analysis asks: about the same path, at the same place.
#[test]
fn the_scan_asks_the_rule() {
    let cases: &[(&str, bool, bool)] = &[
        // (source, taken under `primitive()`, taken under `std_rule()`)
        ("struct S(u8, ::core::option::Option<u16>);", true, true),
        ("struct S(::std::vec::Vec<u8>);", false, true),
        ("struct S(Option<u8>);", false, true),
        ("struct S<T: Clone>(T);", false, true),
        ("struct S<T: ::core::clone::Clone>(T);", true, true),
        ("impl Clone for ::core::cell::Cell<u8> {}", false, true),
    ];
    for &(source, primitive, std) in cases {
        assert_eq!(
            taken(source, &Rules::new().primitive(), FLAGS[0]),
            primitive,
            "{}",
            source
        );
        assert_eq!(taken(source, &std_rule(), FLAGS[0]), std, "{}", source);
    }
    // A default is read at a place in a default.
    let defaults = Rules::new().defaults();
    assert!(taken("struct S<T = Local>(T);", &defaults, FLAGS[0]));
    assert!(!taken(
        "struct S<T = Local>(T, Local);",
        &defaults,
        FLAGS[0]
    ));
    assert!(!taken("struct S<T = Local>(T);", &std_rule(), FLAGS[0]));
    // A default is read with the parameters before it.
    assert!(taken("struct S<T, U = T>(T, U);", &defaults, FLAGS[0]));
    assert!(taken("struct S<U = T, T = u8>(T, U);", &defaults, FLAGS[0]));
    assert!(!taken(
        "struct S<U = T, T = u8>(T, U);",
        &std_rule(),
        FLAGS[0]
    ));
    // The same path in another place, or as a trait.
    let odd = odd_rule as fn(&Cause, Place) -> bool;
    assert!(taken("struct S<T = Abc>(T, Ab);", &odd, FLAGS[0]));
    assert!(!taken("struct S<T = Ab>(T, Ab);", &odd, FLAGS[0]));
    let types = |cause: &Cause, _: Place| matches!(cause, Cause::Type(_));
    assert!(taken("trait Tr { fn f(&self) -> Ab; }", &types, FLAGS[0]));
    assert!(!taken(
        "trait Tr { fn f(&self) -> Ab; type A: Ab; }",
        &types,
        FLAGS[0]
    ));
}

/// A value or a body is read only with its flag.
#[test]
fn the_scan_reads_values_and_bodies_with_their_flags() {
    let value = "trait Tr { const N: usize = helper(); }";
    let body = "trait Tr { fn f(&self) -> u8 { helper() } }";
    assert!(taken(value, &std_rule(), flags(false, true)));
    assert!(!taken(value, &std_rule(), flags(true, false)));
    assert!(taken(body, &std_rule(), flags(true, false)));
    assert!(!taken(body, &std_rule(), flags(false, true)));
    let impl_body = "impl Clone for ::std::string::String { fn clone(&self) -> Self { todo!() } }";
    assert!(taken(impl_body, &std_rule(), flags(true, false)));
    assert!(!taken(impl_body, &std_rule(), flags(false, true)));
}

/// The items taken and the others in one Leaker: the later calls find what the first left.
#[test]
fn the_scan_in_a_sequence_of_calls() {
    let items: Vec<Item> = [
        "struct A<T>(T, u16);",
        "struct B<T>(Local<T>, u8);",
        "trait C<T> { fn f(&self, x: u32) -> u16; }",
        "trait D<T>: Clone { fn f(&self, x: Rel<T>) -> u8; }",
        "impl<T> ::core::clone::Clone for ::std::vec::Vec<T> {}",
        "enum E { A(i8) = 1, B(u16) }",
        "enum F { A(i8) = X, B(u16), C(Local) }",
    ]
    .iter()
    .map(|source| item(source))
    .collect();
    for reduce in [false, true] {
        let flags = Flags { reduce, ..FLAGS[0] };
        let taken = taken_all(&items, &std_rule(), flags, "sequence");
        assert_eq!(taken, [true, false, true, false, true, true, false]);
    }
}

/// The parts that the scan accepts in an item that it declines: the analysis does not read them,
/// so it does not ask about their probes. The header (with the defaults) is the item's probe, then
/// each member's.
#[test]
fn the_analysis_skips_the_parts_that_the_scan_accepts() {
    let cases: &[(&str, &[&str])] = &[
        ("struct S { a: u8, b: Local, c: Option<u32> }", &["tl_probe_1"]),
        ("struct S<T: Local> { a: u8, b: T }", &["tl_probe"]),
        ("struct S<T, U = Local> { a: u8, b: T }", &["tl_probe"]),
        (
            "enum E { A(u8, Local), B { c: ::std::string::String } }",
            &["tl_probe_1"],
        ),
        (
            "enum E { A(u8), B(u16) = LEN, #[doc = \"c\"] C(u32, Local), D(i8) }",
            &["tl_probe_3"],
        ),
        (
            "trait Tr { fn f(&self, x: u8) -> u16; fn g(&self) -> Rel; type A: Clone; const N: Local; }",
            &["tl_probe_1", "tl_probe_3"],
        ),
        (
            "impl ::core::clone::Clone for Local { fn clone(&self) -> Self { todo!() } type A = u8; }",
            &["tl_probe"],
        ),
        (
            "impl ::core::clone::Clone for ::std::string::String { fn clone(&self) -> Self { todo!() } m!(); type A = Local; type B = u8; }",
            &["tl_probe_1", "tl_probe_2"],
        ),
    ];
    for &(source, expected) in cases {
        let read = compare(&[item(source)], &std_rule(), FLAGS[0], source);
        assert_eq!(read[0], expected, "{}", source);
    }
}

// ── Random items ──

/// Draws items of the forms that the scan takes, with some that it does not.
struct Draw(u64);

impl Draw {
    fn below(&mut self, n: usize) -> usize {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    fn pick<'a>(&mut self, choices: &[&'a str]) -> &'a str {
        choices[self.below(choices.len())]
    }

    /// A type of depth at most `depth`. `params` are the generics in scope, `trait_` tells
    /// whether `Self::A` may be named.
    fn ty(&mut self, depth: usize, params: &[&str], trait_: bool) -> String {
        let leaf = depth == 0 || self.below(3) == 0;
        if leaf {
            return match self.below(6) {
                0 if !params.is_empty() => self.pick(params).to_string(),
                1 => "Self".to_string(),
                2 if trait_ => "Self::A".to_string(),
                3 if !params.is_empty() => format!("{}::Item", self.pick(params)),
                _ => self
                    .pick(&[
                        "u8",
                        "usize",
                        "str",
                        "bool",
                        "Local",
                        "Ab",
                        "Abc",
                        "String",
                        "::core::primitive::u16",
                        "::std::string::String",
                        "::serde::Value",
                        "crate::Loc",
                        "!",
                        "()",
                    ])
                    .to_string(),
            };
        }
        let inner = |draw: &mut Self| draw.ty(depth - 1, params, trait_);
        match self.below(11) {
            0 => format!("&'a {}", inner(self)),
            1 => format!("&{}", inner(self)),
            2 => format!("*const {}", inner(self)),
            3 => format!("[{}]", inner(self)),
            4 => format!(
                "[{}; {}]",
                inner(self),
                self.pick(&["3", "N", "N + 1", "{ N }", "LEN"])
            ),
            5 => format!("({}, {})", inner(self), inner(self)),
            6 => format!("fn({}) -> {}", inner(self), inner(self)),
            _ => {
                let head = self.pick(&[
                    "Option",
                    "Vec",
                    "Box",
                    "Ab",
                    "Local",
                    "::core::option::Option",
                    "::std::vec::Vec",
                    "::alloc::boxed::Box",
                    "crate::W",
                    "::ext::W",
                ]);
                let args = (0..1 + self.below(2))
                    .map(|_| inner(self))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{}<{}>", head, args)
            }
        }
    }

    fn bound(&mut self, params: &[&str]) -> String {
        match self.below(9) {
            0 => "Clone".to_string(),
            1 => "::core::fmt::Debug".to_string(),
            2 => "'a".to_string(),
            3 => "?Sized".to_string(),
            4 => "Local".to_string(),
            5 => format!("Into<{}>", self.ty(1, params, false)),
            6 => format!(
                "Fn({}) -> {}",
                self.ty(1, params, false),
                self.ty(1, params, false)
            ),
            7 => format!("Iterator<Item = {}>", self.ty(1, params, false)),
            _ => format!("::core::convert::AsRef<{}>", self.ty(1, params, false)),
        }
    }

    /// Generics with `'a`, `T`, `U` and `N`, and a where clause, as the parameters and the clause.
    /// `T` and `U` may have defaults if `defaults`.
    fn generics(&mut self, defaults: bool) -> (String, String) {
        let params = ["T", "U", "N"];
        let mut list = vec!["'a".to_string()];
        let t_bound = self.bound(&params);
        let t_default = match self.below(4) {
            0 if defaults => format!(" = {}", self.ty(1, &["T"], false)),
            _ => String::new(),
        };
        list.push(format!("T: {}{}", t_bound, t_default));
        let u_default = match self.below(3) {
            0 if defaults => format!(" = {}", self.ty(1, &["T", "U"], false)),
            _ => String::new(),
        };
        list.push(format!("U{}", u_default));
        list.push(format!(
            "const N: {}",
            self.pick(&["usize", "u8", "bool", "::my::Idx"])
        ));
        let clause = match self.below(3) {
            0 => format!("where U: {}", self.bound(&params)),
            1 => format!("where {}: Clone", self.ty(1, &params, false)),
            _ => String::new(),
        };
        (list.join(", "), clause)
    }

    /// The members of a trait (`trait_`) or of an impl, with a macro among them at times.
    fn members(&mut self, params: &[&str], trait_: bool) -> String {
        (0..1 + self.below(4))
            .map(|i| match self.below(9) {
                0 => "m!();".to_string(),
                1 | 2 if trait_ => format!("type A: {};", self.bound(params)),
                1 | 2 => format!("const C{}: {} = 3;", i, self.ty(1, params, false)),
                3 => format!("const C{}: {} = 3;", i, self.ty(1, params, trait_)),
                _ if trait_ => format!(
                    "fn m{}<'b, V: {}>(&'b self, x: {}, v: V) -> {}{}",
                    i,
                    self.bound(params),
                    self.ty(3, params, true),
                    self.ty(3, params, true),
                    self.pick(&[";", " { todo!() }", " where Self: Sized;"]),
                ),
                _ => format!(
                    "fn m{}(&self, x: {}) -> {} {{ todo!() }}",
                    i,
                    self.ty(3, params, false),
                    self.ty(3, params, false)
                ),
            })
            .collect()
    }

    fn item(&mut self) -> String {
        let params = ["T", "U", "N"];
        let kind = self.below(6);
        let (generics, clause) = self.generics(kind < 5);
        let attrs = self.pick(&["", "#[derive(Clone)] ", "#[doc = \"x\"] ", "#[u8] "]);
        match kind {
            0 => {
                let fields = (0..1 + self.below(3))
                    .map(|i| format!("f{}: {},", i, self.ty(3, &params, false)))
                    .collect::<String>();
                format!(
                    "{}struct S<{}> {} {{ {} }}",
                    attrs, generics, clause, fields
                )
            }
            1 => {
                let variants = (0..1 + self.below(3))
                    .map(|i| format!("V{}({}),", i, self.ty(3, &params, false)))
                    .collect::<String>();
                format!(
                    "{}enum E<{}> {} {{ {} }}",
                    attrs, generics, clause, variants
                )
            }
            2 => {
                let discriminants = (0..1 + self.below(3))
                    .map(|i| format!("V{} = {},", i, self.pick(&["1", "-2", "1 << 3", "X"])))
                    .collect::<String>();
                format!("{}enum D {{ {} }}", attrs, discriminants)
            }
            // Variants with and without attributes and discriminants: the plain ones are a run.
            3 => {
                let variants = (0..1 + self.below(5))
                    .map(|i| {
                        let attr = self.pick(&["", "", "#[doc = \"v\"] ", "#[u16] "]);
                        let fields = match self.below(3) {
                            0 => String::new(),
                            1 => format!(
                                "({}, {})",
                                self.ty(2, &params, false),
                                self.ty(1, &params, false)
                            ),
                            _ => format!("{{ a: {} }}", self.ty(2, &params, false)),
                        };
                        let discriminant =
                            self.pick(&["", "", " = 1", " = N", " = X", " = { N + 1 }"]);
                        format!("{}V{}{}{},", attr, i, fields, discriminant)
                    })
                    .collect::<String>();
                format!(
                    "{}enum M<{}> {} {{ {} }}",
                    attrs, generics, clause, variants
                )
            }
            4 => {
                let items = self.members(&params, true);
                format!("{}trait Tr<{}> {} {{ {} }}", attrs, generics, clause, items)
            }
            _ => {
                let trait_ = self.pick(&[
                    "",
                    "Clone for ",
                    "::core::convert::From<u8> for ",
                    "Local for ",
                ]);
                let items = self.members(&params, false);
                format!(
                    "{}impl<{}> {}{} {} {{ {} }}",
                    attrs,
                    generics,
                    trait_,
                    self.ty(2, &params, false),
                    clause,
                    items
                )
            }
        }
    }
}

/// Items drawn by [`Draw`], with their twins, under several rules and flags.
/// `TYPE_LEAK_FAST_SEED` and `TYPE_LEAK_FAST_ITEMS` draw others.
#[test]
fn the_scan_changes_nothing_on_random_items() {
    let var = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |value| value.parse().expect(name))
    };
    let mut draw = Draw(var("TYPE_LEAK_FAST_SEED", 1));
    let count = var("TYPE_LEAK_FAST_ITEMS", 50) as usize;
    let mut items = Vec::new();
    while items.len() < count {
        let source = draw.item();
        if let Ok(item) = parse_str::<Item>(&source) {
            items.push((source, probed(item)));
        }
    }
    let defaults = Rules::new().primitive().prelude().defaults();
    let odd = odd_rule as fn(&Cause, Place) -> bool;
    let wide = std_rule().external_crates().crate_paths();
    let mut taken = [0; 4];
    let mut skipped = 0;
    for (source, item) in &items {
        let one = std::slice::from_ref(item);
        for (i, flags) in [once(FLAGS[0]), once(FLAGS[3])].iter().enumerate() {
            let mut count = |read: Vec<Vec<String>>| {
                skipped += usize::from(!read[0].is_empty() && read[0].len() < tags(item));
                usize::from(read[0].is_empty()) * (1 - i)
            };
            taken[0] += count(compare(one, &wide, *flags, source));
            taken[1] += count(compare(one, &defaults, *flags, source));
            taken[2] += count(compare(one, &odd, *flags, source));
            count(compare(one, &(), *flags, source));
        }
    }
    // A sequence of them.
    let all: Vec<Item> = items.iter().map(|(_, item)| item.clone()).collect();
    for chunk in all.chunks(20) {
        taken[3] += taken_all(chunk, &wide, FLAGS[0], "random sequence")
            .into_iter()
            .filter(|&taken| taken)
            .count();
        let flags = Flags {
            reduce: true,
            ..FLAGS[0]
        };
        compare(chunk, &std_rule(), flags, "random sequence, reduced");
    }
    println!(
        "random items taken: {:?} of {}; {} analyses skipped a part",
        taken,
        items.len(),
        skipped
    );
    assert!(
        taken.iter().all(|&taken| taken * 25 >= items.len()) && skipped * 10 >= items.len(),
        "{:?}, {}",
        taken,
        skipped
    );
}

// ── Speed ──

/// The best time of `runs` calls of `intern` on `item` under [`std_rule()`].
fn time(item: &Item, runs: usize) -> Duration {
    (0..runs)
        .map(|_| {
            let mut leaker = Leaker::with_rule(std_rule());
            let start = Instant::now();
            common::intern_item(&mut leaker, item);
            let elapsed = start.elapsed();
            assert!(leaker.result().finish().is_ok());
            elapsed
        })
        .min()
        .unwrap()
}

/// The time of large items that the scan takes whole, and of their tagged twins, which the
/// analysis reads. Run it with `cargo test --release --test leaker speed -- --ignored --nocapture`.
#[test]
#[ignore = "a measure, not a check"]
fn speed_of_large_items() {
    let fields = |n: usize| -> String {
        (0..n)
            .map(|i| {
                format!(
                    "f{}: Option<::std::vec::Vec<(u{}, &'a str)>>,",
                    i,
                    8 << (i % 4)
                )
            })
            .collect()
    };
    let methods = |n: usize| -> String {
        (0..n)
            .map(|i| {
                format!(
                    "fn m{}<'a>(&'a self, a: u32, b: &'a str, c: Option<T>) -> Option<::std::string::String>;",
                    i
                )
            })
            .collect()
    };
    let cases = [
        (
            "struct of 1000 fields",
            format!("struct S<'a> {{ {} }}", fields(1000)),
        ),
        (
            "trait of 200 methods",
            format!("trait Tr<T: Clone> {{ {} }}", methods(200)),
        ),
        (
            "trait of 1000 methods",
            format!("trait Tr<T: Clone> {{ {} }}", methods(1000)),
        ),
    ];
    for (name, source) in &cases {
        let item = item(source);
        assert!(taken(source, &std_rule(), FLAGS[0]));
        let runs = 20;
        let (scanned, analyzed) = (time(&item, runs), time(&tagged(&item), runs));
        println!(
            "{}: {:?} scanned, {:?} analyzed ({:.1}x)",
            name,
            scanned,
            analyzed,
            analyzed.as_secs_f64() / scanned.as_secs_f64()
        );
    }
}
