//! `Referrer::assume()` on entries: an entry goes when the rule vouches for everything that writing
//! it as written needs, at every place, and it needs no `Self`.
//!
//! - What is removed: a type whose every path the rule vouches for, relative or of another crate;
//!   a type that is only partly vouched stays whole; an entry that needs `Self` stays; a rule for a
//!   value or a default only (`Rules::values()`, `Rules::defaults()`) removes none.
//! - In crate A, a removed entry has no Repeater impl, the other impls are unchanged (same `KEY`),
//!   the tokens are shorter, and read back as an equal Referrer.
//! - In crate B, `assume()` after the impls were written changes no `KEY`: the Visitor writes the
//!   removed type as written, and the others by the index they had.
//! - `assertions()` has the primitive names of the removed entries in crate A, and none in crate B.

use crate::common;
use common::{s, Recovered};
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::ToTokens;
use type_leak::*;

/// The paths of the rules of the table, which differ in type.
#[derive(Clone, Copy, Debug)]
enum R {
    /// The relative paths `Wrap` and `Rel`.
    Names,
    /// Only `Rel`.
    Rel,
    External,
    Std,
    Primitive,
    Everything,
    PrimitivePreludeExternal,
}

fn named(names: &'static [&'static str]) -> impl Fn(&Assumption, Place) -> bool + Clone {
    move |assumption: &Assumption, _: Place| match assumption {
        Assumption::Resolves(path) => names.iter().any(|name| path.is_ident(name)),
        _ => false,
    }
}

fn assume(referrer: Referrer, rule: R) -> Referrer {
    match rule {
        R::Names => referrer.assume(named(&["Wrap", "Rel"])),
        R::Rel => referrer.assume(named(&["Rel"])),
        R::External => referrer.assume(Rules::new().external_crates()),
        R::Std => referrer.assume(Rules::new().std_crates()),
        R::Primitive => referrer.assume(Rules::new().primitive()),
        R::Everything => referrer.assume(|_: &Assumption, _: Place| true),
        R::PrimitivePreludeExternal => {
            referrer.assume(Rules::new().primitive().prelude().external_crates())
        }
    }
}

/// The Referrer of the analysis of `item` with a rule that vouches for nothing, and its context.
fn analyze(item: &Item) -> (Referrer, ContextId) {
    let mut leaker = Leaker::new();
    let top = common::intern_item(&mut leaker, item);
    (leaker.into_referrer(), top)
}

/// The id and the text of each entry.
fn entries(referrer: &Referrer) -> Vec<(usize, String)> {
    referrer
        .iter()
        .map(|(ix, ty, _)| (ix.index(), s(ty)))
        .collect()
}

/// The number of tokens of the Referrer, a group counting one for its delimiters and the tokens in
/// it.
fn tokens_len(referrer: &Referrer) -> usize {
    fn count(tokens: proc_macro2::TokenStream) -> usize {
        tokens
            .into_iter()
            .map(|tree| match tree {
                proc_macro2::TokenTree::Group(group) => 1 + count(group.stream()),
                _ => 1,
            })
            .sum()
    }
    count(referrer.to_token_stream())
}

fn trip(referrer: &Referrer) -> Referrer {
    parse2(referrer.to_token_stream()).unwrap()
}

/// What `assume()` removes: the entries of one item before and after a rule.
#[test]
fn the_entries_that_a_rule_vouches_for_whole_are_removed() {
    // The entries of this item, by index.
    let item: Item = parse_quote!(
        struct S<T>(
            Wrap<T>,
            Rel<u8>,
            ::p::X,
            ::p::Y<T>,
            Vec<Rel>,
            ::std::vec::Vec<(Rel,)>,
            [u8; 3],
            [Rel; N],
        );
    );
    let (analyzed, _) = analyze(&item);
    let all = entries(&analyzed);
    let texts: Vec<&str> = all.iter().map(|(_, text)| text.as_str()).collect();
    assert_eq!(
        texts,
        [
            "Wrap < T >",
            ":: std :: vec :: Vec < (Rel ,) >",
            "Rel < u8 >",
            "Vec < Rel >",
            "[Rel ; N]",
            "u8",
            ":: p :: Y < T >",
            ":: p :: X",
        ]
    );
    // The entries that stay, by their text, after each rule.
    let table: &[(&str, R, &[&str])] = &[
        // A relative type is removed when all its paths are vouched: `Wrap<T>` (`T` is a generic).
        (
            "relative names",
            R::Names,
            &[
                ":: std :: vec :: Vec < (Rel ,) >",
                "Rel < u8 >",
                "Vec < Rel >",
                "[Rel ; N]",
                "u8",
                ":: p :: Y < T >",
                ":: p :: X",
            ],
        ),
        // `Rel` is vouched, but the rest of the entry is not (`::std`, `Vec`, `u8`).
        (
            "only Rel",
            R::Rel,
            &[
                "Wrap < T >",
                ":: std :: vec :: Vec < (Rel ,) >",
                "Rel < u8 >",
                "Vec < Rel >",
                "[Rel ; N]",
                "u8",
                ":: p :: Y < T >",
                ":: p :: X",
            ],
        ),
        // A type of another crate is removed, the paths inside it vouched too (`T` is a generic).
        (
            "external crates",
            R::External,
            &[
                "Wrap < T >",
                ":: std :: vec :: Vec < (Rel ,) >",
                "Rel < u8 >",
                "Vec < Rel >",
                "[Rel ; N]",
                "u8",
            ],
        ),
        // `::std` is vouched, `Rel` in the tuple is not: the entry stays whole.
        (
            "std crates",
            R::Std,
            &[
                "Wrap < T >",
                ":: std :: vec :: Vec < (Rel ,) >",
                "Rel < u8 >",
                "Vec < Rel >",
                "[Rel ; N]",
                "u8",
                ":: p :: Y < T >",
                ":: p :: X",
            ],
        ),
        (
            "primitive",
            R::Primitive,
            &[
                "Wrap < T >",
                ":: std :: vec :: Vec < (Rel ,) >",
                "Rel < u8 >",
                "Vec < Rel >",
                "[Rel ; N]",
                ":: p :: Y < T >",
                ":: p :: X",
            ],
        ),
        (
            "primitive, prelude and external crates",
            R::PrimitivePreludeExternal,
            &[
                "Wrap < T >",
                ":: std :: vec :: Vec < (Rel ,) >",
                "Rel < u8 >",
                "Vec < Rel >",
                "[Rel ; N]",
            ],
        ),
        // Everything is vouched, at every place: only the entry with a path in a length stays
        // (`N` may be a const: the scan leaves a value that is not a literal or a generic).
        ("everything", R::Everything, &["[Rel ; N]"]),
    ];
    for &(name, rule, stay) in table {
        let (referrer, _) = analyze(&item);
        let after = assume(referrer, rule);
        let got: Vec<String> = entries(&after).into_iter().map(|(_, text)| text).collect();
        assert_eq!(got, stay, "{}", name);
        // An entry keeps the index it had.
        for (ix, text) in entries(&after) {
            assert_eq!(all[ix], (ix, text), "{}", name);
        }
        assert_eq!(trip(&after), after, "{}", name);
        assert_eq!(after.is_empty(), stay.is_empty(), "{}", name);
        // Removing one small entry costs as many tokens as it saves (`removed [N]`); more save.
        if stay.len() + 2 < all.len() {
            assert!(tokens_len(&after) < tokens_len(&analyzed), "{}", name);
        }
    }
}

/// An entry that needs `Self` stays: its `Self` in the type, in its context's bounds, or the `Self`
/// of the struct that is `pub`.
#[test]
fn an_entry_that_needs_self_stays() {
    let table: &[(&str, Item, &[&str])] = &[
        (
            "Self::A and Self in a trait",
            parse_quote!(
                trait Tr {
                    type A;
                    fn f(&self) -> Wrap<Self>;
                    fn g(&self) -> ::p::X<Self::A>;
                    fn h(&self) -> Rel;
                }
            ),
            &["Wrap < Self >", ":: p :: X < Self :: A >"],
        ),
        (
            "the Self of a pub struct",
            parse_quote!(
                pub struct S<T>(Wrap<Self>, Wrap<T>, ::p::X);
            ),
            &["Wrap < Self >"],
        ),
        (
            "the Self of an impl",
            parse_quote!(
                impl<T> S<T> {
                    fn f(&self) -> Rel<Self> {}
                }
            ),
            &["Rel < Self >"],
        ),
        (
            "a bound on Self in the context",
            parse_quote!(
                trait Tr<T: Into<Self>> {
                    fn f(&self) -> Wrap<T>;
                }
            ),
            &["Wrap < T >"],
        ),
    ];
    for (name, item, stay) in table {
        let (referrer, _) = analyze(item);
        assert!(referrer.has_self(), "{}", name);
        let after = assume(referrer, R::Everything);
        let got: Vec<String> = entries(&after).into_iter().map(|(_, text)| text).collect();
        assert_eq!(&got, stay, "{}", name);
        assert!(after.has_self(), "{}", name);
        // The context of each says `Self`, or its generics name it.
        for (_, _, context) in after.iter() {
            assert!(
                context.self_ty.is_some() || s(&context.generics).contains("Self"),
                "{}",
                name
            );
        }
    }
}

/// A rule for values or defaults vouches at one place only, so it removes no entry; one that
/// vouches at three places of the four removes none either, and at all four it removes them.
#[test]
fn a_rule_at_some_places_removes_no_entry() {
    let item: Item = parse_quote!(
        struct S<T>(Wrap<T>, ::p::X);
    );
    let (analyzed, _) = analyze(&item);
    assert_eq!(analyzed.iter().count(), 2);
    // Each rule vouches at some places only.
    let unchanged = |name: &str, rule: &dyn Fn(&Assumption, Place) -> bool| {
        let referrer = analyzed.clone().assume(rule);
        assert_eq!(referrer, analyzed, "{}", name);
    };
    unchanged("in a value", &|_, place| place.in_value);
    unchanged("in a default", &|_, place| place.in_default);
    unchanged("in neither", &|_, place| {
        !place.in_value && !place.in_default
    });
    unchanged("not in both", &|_, place| {
        !(place.in_value && place.in_default)
    });
    for rules in [
        Rules::new().values(),
        Rules::new().defaults(),
        Rules::new().values().defaults(),
    ] {
        assert_eq!(analyzed.clone().assume(rules), analyzed);
    }
    // The paths that the path rules vouch for, at every place.
    let after = analyzed
        .clone()
        .assume(Rules::new().external_crates().or_if(named(&["Wrap"])));
    assert!(after.is_empty());
    let after = analyzed.assume(|_: &Assumption, _: Place| true);
    assert!(after.is_empty());
}

/// In crate A, a removed entry has no impl and the other impls are those that the Referrer had,
/// with the same `KEY`; the tokens are shorter and read back as an equal Referrer.
#[test]
fn in_crate_a_a_removed_entry_has_no_impl_and_the_others_keep_their_keys() {
    let item: Item = parse_quote!(
        trait Tr<T> {
            type A;
            fn f(&self, a: Wrap<T>, b: ::p::X, c: Rel, d: Wrap<Self>) -> ::p::Y<T>;
        }
    );
    let (referrer, _) = analyze(&item);
    let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    let before = referrer.repeater_impls(&projection);
    assert_eq!(before.len(), 5);
    let after = assume(referrer.clone(), R::PrimitivePreludeExternal);
    let impls = after.repeater_impls(&projection);
    // `::p::X` and `::p::Y<T>` are removed; `Wrap<T>`, `Rel` and `Wrap<Self>` are not vouched.
    assert_eq!(impls.len(), 3);
    let kept: Vec<&RepeaterImpl> = before
        .iter()
        .filter(|imp| after.iter().any(|(ix, _, _)| ix == imp.entry))
        .collect();
    assert_eq!(kept.len(), 3);
    for (imp, was) in impls.iter().zip(kept) {
        assert_eq!(imp, was);
        assert_eq!(s(imp), s(was), "the impl of the entry {}", imp.entry);
    }
    // The KEY of each live entry is that of the Referrer without the rule.
    for (ix, _, _) in after.iter() {
        let key = projection.key(ix);
        let written = impls.iter().find(|imp| imp.entry == ix).expect("an impl");
        assert!(s(written).contains(&key.to_string()), "{}", ix);
    }
    // Shorter, and read back equal, with the same impls.
    assert!(tokens_len(&after) < tokens_len(&referrer));
    let read = trip(&after);
    assert_eq!(read, after);
    assert_eq!(read.repeater_impls(&projection), impls);
    assert_eq!(read.has_self(), after.has_self());
    assert!(!after.to_token_stream().to_string().contains(":: p ::"));
}

/// The context that only a removed entry used is not written, unless a scope declares it; and a
/// Referrer whose every entry is removed is written and read back.
#[test]
fn a_context_that_only_a_removed_entry_used_is_not_written() {
    let item: Item = parse_quote!(
        trait Tr<T> {
            fn f(&self, a: ::p::X<T>, b: Rel) -> ::p::Y;
        }
    );
    let (referrer, top) = analyze(&item);
    // `::p::X<T>` is in the context `<T>`, `::p::Y` and `Rel` in the one without generics.
    let text = referrer.to_token_stream().to_string();
    let groups = |text: &str| text.matches("< T >").count();
    assert_eq!(groups(&text), 3, "{}", text);
    let after = assume(referrer.clone(), R::External);
    let written = after.to_token_stream().to_string();
    assert!(written.contains("removed ["), "{}", written);
    // The declaration of the top-level context `declared < T >` stays; the context of `::p::X<T>`
    // is gone.
    assert_eq!(groups(&written), 1, "{}", written);
    assert!(written.contains("declared"), "{}", written);
    assert!(after.has_context(top));
    let read = trip(&after);
    assert_eq!(read, after);
    assert!(read.has_context(top));
    // Every entry removed: nothing but the contexts of the scope is left.
    let after = after.assume(
        Rules::new()
            .primitive()
            .prelude()
            .external_crates()
            .or_if(named(&["Rel"])),
    );
    assert!(after.is_empty());
    assert_eq!(trip(&after), after);
    assert!(after.has_context(top));

    // A Referrer with one entry and no scope, as tokens: removing the entry leaves a context 0.
    let referrer: Referrer = parse_str(&format!("\"{}\" (::p::X)", common::format_tag())).unwrap();
    let after = referrer.assume(Rules::new().external_crates());
    assert!(after.is_empty());
    let text = after.to_token_stream().to_string();
    assert!(text.ends_with("removed [0] ()"), "{}", text);
    assert_eq!(trip(&after), after);
}

/// In crate B, `assume()` after crate A wrote the impls changes no `KEY`: the copy writes a removed
/// entry as written, and the others as the entries that they were, by the index they had.
#[test]
fn in_crate_b_a_removed_entry_leaves_the_keys_of_the_others() {
    let item: ItemTrait = parse_quote!(
        trait Tr<T> {
            fn f(&self, a: ::p::X, b: Wrap<T>, c: ::p::Y<T>) -> Rel;
        }
    );
    let (referrer, top) = analyze(&Item::Trait(item.clone()));
    let tokens = referrer.to_token_stream();
    let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    // Crate A wrote the impls of the Referrer before any rule.
    let impls = referrer.repeater_impls(&projection);
    let key_of = |imp: &RepeaterImpl| s(imp);
    // Crate B reads the tokens, assumes, visits.
    let read: Referrer = parse2(tokens).unwrap();
    let read = assume(read, R::External);
    let live: Vec<usize> = read.iter().map(|(ix, _, _)| ix.index()).collect();
    assert_eq!(live.len(), 2, "`::p::X` and `::p::Y<T>` are removed");
    let mut copy = item.clone();
    common::visitor(&read, top, common::placeholder).visit_item_trait_mut(&mut copy);
    let expected: ItemTrait = {
        let mut expected = item.clone();
        let index = |text: &str| {
            let at = read.iter().find(|(_, ty, _)| s(*ty) == text);
            at.map(|(ix, _, _)| ix)
        };
        let wrap = index("Wrap < T >").expect("an entry");
        let rel = index("Rel").expect("an entry");
        let sig = match &mut expected.items[0] {
            TraitItem::Fn(f) => &mut f.sig,
            _ => unreachable!(),
        };
        sig.inputs[2] = parse_quote!(b: P<#wrap>);
        sig.output = parse_quote!(-> P<#rel>);
        expected
    };
    assert_eq!(copy, expected);
    // The impls that crate A wrote for the live entries are those of the Referrer in crate B.
    let after = read.repeater_impls(&projection);
    for imp in &after {
        let was = impls
            .iter()
            .find(|was| was.entry == imp.entry)
            .expect("an impl");
        assert_eq!(key_of(imp), key_of(was));
    }
    // With the real projection, the calls have the key of the index that the entry had.
    let mut copy = item.clone();
    read.visitor(top, &projection)
        .visit_item_trait_mut(&mut copy);
    let text = copy.to_token_stream().to_string();
    for (ix, _, _) in read.iter() {
        assert!(text.contains(&projection.key(ix).to_string()), "{}", ix);
    }
    let gone = referrer
        .iter()
        .map(|(ix, _, _)| ix)
        .find(|ix| !read.iter().any(|(live, _, _)| live == *ix))
        .expect("a removed entry");
    assert!(!text.contains(&projection.key(gone).to_string()));
    assert!(text.contains(":: p :: X") && text.contains(":: p :: Y < T >"));
    let _ = read.recovered();
}

/// `assertions()` has the primitive names of the entries that `assume()` removed, once each, with the
/// spans of the item; a parsed Referrer has none.
#[test]
fn assertions_cover_the_primitive_names_of_the_removed_entries() {
    let item: Item = parse_quote!(
        struct S {
            a: ::p::X<u8, [u16; 3]>,
            b: ::p::Y<u8>,
            c: ::p::Z<'static, Rel, bool>,
            d: Rel,
        }
    );
    let (referrer, _) = analyze(&item);
    assert!(referrer.assertions().is_empty());
    let after = assume(referrer.clone(), R::External);
    // `u16` is in the entry `::p::X<u8, [u16; 3]>`, but `u8` is vouched by no rule here.
    assert!(after.assertions().is_empty());
    let after = assume(referrer.clone(), R::PrimitivePreludeExternal);
    let checks = after.assertions().to_string();
    for name in ["u8", "u16"] {
        assert_eq!(
            checks
                .matches(&format!("__type_leak_assert_{}_is_primitive", name))
                .count(),
            1,
            "{}: {}",
            name,
            checks
        );
    }
    // `bool` is in an entry that stays (`Rel`), so it is not asserted.
    assert!(!checks.contains("bool"), "{}", checks);
    // In crate B nothing is known after a trip, with or without the removed entries. B's own
    // `assume()` adds the names of the entries that it removes.
    assert!(trip(&after).assertions().is_empty());
    let read: Referrer = parse2(referrer.to_token_stream()).unwrap();
    assert!(read.assertions().is_empty());
    let read = assume(read, R::PrimitivePreludeExternal);
    assert_eq!(read.assertions().to_string(), checks);
    // The assertions do not change `==`.
    assert_eq!(after, trip(&after));
    // Twice: each name once.
    let again = after
        .clone()
        .assume(Rules::new().primitive().prelude().external_crates());
    assert_eq!(again.assertions().to_string(), checks);
}
