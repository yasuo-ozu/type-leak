//! The removed entries of a `Referrer` (tombstones): `removed [N, ..]` in the tokens, and what the
//! Referrer does with them.
//!
//! A removed entry keeps its index, so the `KEY` of each other entry stays. The groups hold only
//! the entries that are left, which take the indices that are free. `iter()`, `repeater_impls()`,
//! `has_self()` and `is_empty()` skip a removed entry, and the Visitor does not find one: it leaves
//! the type as written and looks inside it, as inside any type that is no entry. The parser refuses
//! a `removed` list that is empty, repeats an index, is not in order or names an index that no
//! entry has, and the word twice.
//!
//! The tests here write the tokens by hand: the entry check that makes an entry removed is in
//! `assume_entries.rs`.

use crate::common;
use common::{id, s};
use proc_macro2::TokenStream;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::ToTokens;
use type_leak::*;

/// The tokens of a Referrer with the groups `groups` and the removed entries `removed`.
fn tokens(removed: &str, groups: &str) -> String {
    format!("\"{}\" {} {}", common::format_tag(), removed, groups)
}

fn read(text: &str) -> Result<Referrer> {
    parse_str(text)
}

/// The message of the error that reading `text` gives.
fn refused(text: &str) -> String {
    match read(text) {
        Ok(referrer) => panic!("read: {} as {}", text, s(&referrer)),
        Err(error) => error.to_string(),
    }
}

fn indices(referrer: &Referrer) -> Vec<usize> {
    referrer.iter().map(|(ix, _, _)| ix.index()).collect()
}

fn types(referrer: &Referrer) -> Vec<String> {
    referrer.iter().map(|(_, ty, _)| s(ty)).collect()
}

/// The entries that are left keep the indices of the Referrer before: the groups hold only them,
/// and the removed list names the free ones. Writing the Referrer again gives the same tokens, and
/// reading them gives an equal Referrer.
#[test]
fn the_groups_hold_the_entries_that_are_left_at_the_indices_that_are_free() {
    let text = tokens("removed [1, 3]", "(A, B, C)");
    let referrer = read(&text).unwrap();
    assert_eq!(indices(&referrer), [0, 2, 4]);
    assert_eq!(types(&referrer), ["A", "B", "C"]);
    assert!(!referrer.is_empty());

    let written = referrer.to_token_stream();
    assert_eq!(s(&written), s(&text.parse::<TokenStream>().unwrap()));
    assert_eq!(parse2::<Referrer>(written).unwrap(), referrer);
    // The index of an entry is part of what a Referrer is.
    assert_ne!(referrer, read(&tokens("", "(A, B, C)")).unwrap());
    assert_ne!(
        referrer,
        read(&tokens("removed [0, 1]", "(A, B, C)")).unwrap()
    );
    assert_ne!(
        referrer,
        read(&tokens("removed [1, 3]", "(A, B, D)")).unwrap()
    );
    // A removed entry may come first or last, or be all of them.
    let first = read(&tokens("removed [0]", "(A)")).unwrap();
    assert_eq!(indices(&first), [1]);
    let last = read(&tokens("removed [1]", "(A)")).unwrap();
    assert_eq!(indices(&last), [0]);
    let all = read(&tokens("removed [0, 1]", "()")).unwrap();
    assert!(all.is_empty() && all.iter().next().is_none());
    assert_eq!(parse2::<Referrer>(all.to_token_stream()).unwrap(), all);
}

/// The groups of several contexts keep their ids and take the entries in order, and a context may
/// have entries on both sides of a removed one.
#[test]
fn the_removed_entries_are_spread_over_the_groups_in_order() {
    let text = tokens("removed [0, 2]", "2 (A) <T> ; (B<T>, C<T>)");
    let referrer = read(&text).unwrap();
    assert_eq!(indices(&referrer), [1, 3, 4]);
    assert_eq!(types(&referrer), ["A", "B < T >", "C < T >"]);
    let contexts: Vec<String> = referrer.iter().map(|(_, _, c)| s(&c.generics)).collect();
    assert_eq!(contexts, ["", "< T >", "< T >"]);
    assert_eq!(
        parse2::<Referrer>(referrer.to_token_stream()).unwrap(),
        referrer
    );
    // The tokens after the Referrer are left to the caller.
    let rest = tokens("removed [0]", "(A) { rest }");
    let parsed = |input: parse::ParseStream| -> Result<(Referrer, TokenStream)> {
        Ok((input.parse()?, input.parse()?))
    };
    let (referrer, rest) = parse::Parser::parse_str(parsed, &rest).unwrap();
    assert_eq!(indices(&referrer), [1]);
    assert_eq!(s(&rest), "{ rest }");
}

/// The Repeater impls are written for the entries that are left, with the `KEY` of their index; a
/// removed entry has none, and the other entries' `KEY`s are those of the Referrer without it.
#[test]
fn a_removed_entry_has_no_impl_and_the_others_keep_their_keys() {
    let whole = read(&tokens("", "(A, B, C)")).unwrap();
    let removed = read(&tokens("removed [1]", "(A, C)")).unwrap();
    let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    let before = whole.repeater_impls(&projection);
    let after = removed.repeater_impls(&projection);
    assert_eq!(after.len(), 2);
    assert_eq!(after[0], before[0]);
    assert_eq!(after[1], before[2]);
    assert_eq!(after[1].entry.index(), 2);
    assert_eq!(s(&after[1]), s(&before[2]));
    assert_ne!(
        projection.key(after[0].entry),
        projection.key(after[1].entry)
    );
    assert_eq!(
        removed
            .iter()
            .map(|(ix, _, _)| projection.key(ix))
            .collect::<Vec<_>>(),
        [
            projection.key(parse_quote!(0)),
            projection.key(parse_quote!(2)),
        ]
    );
}

/// A Referrer with every entry removed is empty, has no impl and no `Self` entry, and takes a
/// projection that is unused.
#[test]
fn a_referrer_without_a_live_entry_is_empty() {
    let referrer = read(&tokens("removed [0, 1]", "()")).unwrap();
    assert!(referrer.is_empty());
    assert!(!referrer.has_self());
    assert!(referrer.iter().next().is_none());
    let unused = Projection::unused();
    assert!(referrer.repeater_impls(&unused).is_empty());
    // A Referrer that has a live entry has a `Self` entry only if one is left.
    let has_self = read(&tokens("removed [0]", "Self : Tr ; (Wrap<Self>)")).unwrap();
    assert!(has_self.has_self());
    let none_left = read(&tokens("removed [0]", "Self : Tr ; ()")).unwrap();
    assert!(!none_left.has_self() && none_left.is_empty());
}

/// The Visitor finds only the entries that are left, at their indices, and writes a type that a
/// removed entry had as written, looking inside it: an entry that is left there is replaced.
#[test]
fn the_visitor_leaves_what_a_removed_entry_was_and_replaces_the_rest() {
    // The entries 0 and 2 are left; the removed 1 was `Hole`, and the removed 3 was `W<A>`.
    let referrer = read(&tokens("removed [1, 3]", "(A, C)")).unwrap();
    let mut item: ItemStruct = parse_quote!(
        struct S(A, Hole, C, W<A>);
    );
    common::visitor(&referrer, id(0), common::placeholder).visit_item_struct_mut(&mut item);
    let expected: ItemStruct = parse_quote!(
        struct S(P<0usize>, Hole, P<2usize>, W<P<0usize>>);
    );
    assert_eq!(item, expected);
}

/// The parser refuses a `removed` list that is empty, has an index twice, is not in order, or names
/// an index that no entry has, and the word twice.
#[test]
fn the_parser_refuses_a_removed_list_that_is_not_in_order_or_in_range() {
    assert_eq!(
        refused(&tokens("removed []", "(A)")),
        "expected the index of a removed entry in `removed [ .. ]`"
    );
    assert_eq!(
        refused(&tokens("removed", "(A)")),
        "expected `[` after `removed`"
    );
    assert_eq!(
        refused(&tokens("removed [1, 1]", "(A)")),
        "the entry 1 is removed twice"
    );
    assert_eq!(
        refused(&tokens("removed [2, 1]", "(A)")),
        "the removed entries are not in order: 1 comes after 2"
    );
    // The entries are the groups' and the removed ones: three here, so 3 is one too many.
    assert_eq!(
        refused(&tokens("removed [3]", "(A, B)")),
        "the removed entry 3 is not one of the 3 entries: the groups have 2 and 1 are removed"
    );
    assert!(read(&tokens("removed [2]", "(A, B)")).is_ok());
    assert!(read(&tokens("removed [0]", "()")).is_ok());
    assert!(read(&tokens("removed [1]", "()")).is_err());
    assert_eq!(
        refused(&tokens("removed [0] removed [1]", "(A)")),
        "`removed` is written twice: list every removed entry in one"
    );
    // After the number of groups, or after a group, it is no `removed` list.
    assert!(read(&tokens("", "(A) removed [0]")).is_err());
    assert!(read(&tokens("2", "removed [0] (A) (B)")).is_err());
    // An index may be written with the `usize` that `EntryId` takes.
    assert!(read(&tokens("removed [0usize, 2usize]", "(A)")).is_ok());
}
