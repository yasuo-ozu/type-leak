//! Tests for `ContextId`: the ids of the contexts are assigned by the Leaker when the requirements
//! first appear, the top-level context of a call (the id of its generics) is returned by
//! `Leaker::enter_generics()` and its relatives, and the ids are not renumbered by
//! `Leaker::into_referrer()`, so the Referrer may have gaps. Equal declarations give equal
//! contexts (the types that two calls share, the order of bounds, the GATs of a trait).

use crate::common;
use crate::common::Clean;

use common::{id, s, AcceptSyntax, Recovered};
use proc_macro2::{TokenStream, TokenTree};
use std::collections::{BTreeSet, HashSet};
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::{ContextId, Leaker, Projection, Referrer, SelfRequirement};

fn ids(referrer: &Referrer) -> Vec<usize> {
    common::context_ids(referrer)
        .into_iter()
        .map(ContextId::index)
        .collect()
}

/// The Referrer of `struct S<T, U> { a: Rel0, b: (Rel1, T), c: Wrap<U> }`, together with the
/// top-level context returned by the Leaker. `Rel0` and `Rel1` use no generics (the context 0),
/// the tuple uses `T` (the context 1) and `Wrap<U>` uses `U` (the context 2), and the generics of
/// the struct `<T, U>` are the context 3. Only `Rel1` is interned for the tuple, so no type of
/// the context 1 is kept, and it is not top-level either.
fn gap_referrer() -> (Referrer, ContextId) {
    let item: ItemStruct = parse_quote! { struct S<T, U> { a: Rel0, b: (Rel1, T), c: Wrap<U> } };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&item);
    (leaker.into_referrer().clean(), top_level)
}

#[test]
fn context_id_tokens_parse_and_display() {
    let three: ContextId = parse_quote!(3);
    assert_eq!(three.index(), 3);
    assert_eq!(three.to_string(), "3");
    assert_eq!(format!("{:>3}", three), "  3");

    // It is written as an unsuffixed integer literal.
    let tokens = three.to_token_stream();
    assert_eq!(tokens.to_string(), "3");
    let tokens: Vec<TokenTree> = tokens.into_iter().collect();
    assert!(matches!(&tokens[..], [TokenTree::Literal(_)]));

    // It is parsed from an integer, with the suffix `usize` or without any.
    assert_eq!(parse_str::<ContextId>("3usize").unwrap(), three);
    assert_eq!(parse_str::<ContextId>("0").unwrap().index(), 0);
    let message = |text: &str| parse_str::<ContextId>(text).unwrap_err().to_string();
    assert_eq!(
        message("3u8"),
        "a context id is an integer, with no suffix or `usize`"
    );
    assert_eq!(
        message("3i64"),
        "a context id is an integer, with no suffix or `usize`"
    );
    assert!(parse_str::<ContextId>("-3").is_err());
    assert_eq!(message("three"), "expected integer literal");
    assert_eq!(message("3 4"), "unexpected token");
    assert_eq!(
        message(""),
        "unexpected end of input, expected integer literal"
    );
    // It can be followed by other tokens.
    struct Followed(ContextId, TokenStream);
    impl parse::Parse for Followed {
        fn parse(input: parse::ParseStream) -> Result<Self> {
            Ok(Self(input.parse()?, input.parse()?))
        }
    }
    let followed: Followed = parse2(quote!(#three struct Z;)).unwrap();
    assert_eq!(
        (followed.0, followed.1.to_string()),
        (three, "struct Z ;".to_string())
    );

    // The round trip, and the order of the numbers.
    for n in [0, 1, 7, 1000] {
        assert_eq!(parse2::<ContextId>(id(n).to_token_stream()).unwrap(), id(n));
    }
    assert!(id(1) < id(2));
    let set: BTreeSet<ContextId> = [id(2), id(0), id(1), id(2)].iter().copied().collect();
    assert_eq!(
        set.into_iter().map(ContextId::index).collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn the_scopes_return_the_top_level_context() {
    // The generics of the trait `<T>` are not those `Rel` uses (none), so the top-level context
    // has no entry, but it is in the Referrer, with those generics.
    let tr: ItemTrait = parse_quote! { trait Tr<T> { fn f(&self) -> Rel; } };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_trait(&tr);
    assert_eq!(top_level, id(1));
    let referrer = leaker.into_referrer().clean();
    assert_eq!(common::type_texts(&referrer), ["Rel"]);
    assert_eq!(common::entry_id(&referrer, 0), id(0));
    assert_eq!(ids(&referrer), [0, 1]);
    assert_eq!(s(&common::entry(&referrer, 0).generics), "");
    // It is written as an empty group with the generics as declared, and kept by the round trip.
    let tokens = referrer.to_token_stream();
    assert_eq!(
        tokens.to_string(),
        format!("\"{}\" 2 (Rel) declared < T > ; ()", common::format_tag())
    );
    let parsed: Referrer = parse2(tokens).unwrap();
    assert_eq!(parsed, referrer);
    assert_eq!(ids(&parsed), [0, 1]);

    // The generics are in the canonical form of the requirements (the bounds are moved to the
    // parameters, the parameters are sorted, and the defaults are removed), and the `Self` of a
    // predicate is not a requirement of any type.
    let tr: ItemTrait = parse_quote! {
        trait Tr<U: ::core::fmt::Debug, T = u8> where T: ::core::clone::Clone, Self: ::core::marker::Sized {
            fn f(&self) -> Rel<T, U>;
        }
    };
    let mut leaker = Leaker::new();
    leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    let generics = &common::entry(&referrer, 0).generics;
    let where_clause = &generics.where_clause;
    assert_eq!(
        s(&quote!(#generics #where_clause)),
        "< T : :: core :: clone :: Clone , U : :: core :: fmt :: Debug >"
    );
    assert_eq!(common::entry(&referrer, 0).self_ty.as_ref(), None);
    assert!(!referrer.has_self());
}

#[test]
fn top_level_context_is_its_own_apart_from_the_entries() {
    // The generics of `Wrap<T>` are those of the struct, but the top-level context is a context
    // of its own (it keeps the generics as declared), and the entry keeps the id it has.
    let item: ItemStruct = parse_quote! { struct S<T> { a: Wrap<T> } };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&item);
    assert_eq!(top_level, id(1));
    let referrer = leaker.into_referrer().clean();
    assert_eq!(common::entry_id(&referrer, 0), id(0));
    assert_ne!(common::entry_id(&referrer, 0), top_level);
    assert_eq!(ids(&referrer), [0, 1]);
    assert_eq!(
        referrer.to_token_stream().to_string(),
        format!(
            "\"{}\" 2 < T > ; (Wrap < T >) declared < T > ; ()",
            common::format_tag()
        )
    );

    // With the bounds, whichever way they are written, and an entry of no generics aside.
    let item: ItemStruct =
        parse_quote! { struct S<T> where T: ::core::clone::Clone { a: Rel, b: Wrap<T> } };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(common::type_texts(&referrer), ["Rel", "Wrap < T >"]);
    assert_eq!(top_level, id(2));
    assert_eq!(common::entry_id(&referrer, 0), id(0));
    assert_eq!(common::entry_id(&referrer, 1), id(1));
    assert_eq!(ids(&referrer), [0, 1, 2]);
}

#[test]
fn calls_with_the_same_declared_generics_return_the_same_id() {
    let mut leaker = Leaker::new();
    let mut call = |item: ItemStruct| leaker.intern_struct(&item);
    let first = call(parse_quote! { struct A<T> { x: Rel } });
    // `Rel` (the context 0) has no generics, and the generics `<T>` as declared are the context 1.
    assert_eq!(first, id(1));
    assert_eq!(call(parse_quote! { struct B<T> { y: RelB } }), first);
    // The defaults, the order and the way bounds are written are part of the generics as
    // declared, so each of these is a context of its own.
    let defaulted = call(parse_quote! { struct C<T = ::core::primitive::u8> { y: Rel } });
    assert_eq!(defaulted, id(2));
    assert_eq!(
        call(parse_quote! { struct C2<T = ::core::primitive::u8> { y: RelB } }),
        defaulted
    );
    assert_eq!(call(parse_quote! { struct D<U> { y: Rel } }), id(3));
    let bounded = call(parse_quote! { struct E<T: ::core::clone::Clone, U> { y: Rel } });
    assert_eq!(bounded, id(4));
    assert_eq!(
        call(parse_quote! { struct E2<T: ::core::clone::Clone, U> { y: RelB } }),
        bounded
    );
    let reordered = call(parse_quote! { struct F<U, T> where T: ::core::clone::Clone { y: Rel } });
    assert_eq!(reordered, id(5));
    // The generics of a call without any are a context of their own too, not that of the types
    // which use none.
    let none = call(parse_quote! { struct G { y: Rel } });
    assert_eq!(none, id(6));
    assert_eq!(call(parse_quote! { struct H { } }), none);
    // The names matter.
    assert_ne!(call(parse_quote! { struct I<T, V> { y: Rel } }), bounded);
    // The entries do not depend on how the generics are declared: one context for `Wrap<T>` of
    // `A2<T>` and of `C3<T = u8>`.
    assert_eq!(call(parse_quote! { struct A2<T> { y: Wrap<T> } }), first);
    assert_eq!(
        call(parse_quote! { struct C3<T = ::core::primitive::u8> { y: Wrap<T> } }),
        defaulted
    );
    let referrer = leaker.into_referrer().clean();
    assert_eq!(common::type_texts(&referrer), ["Rel", "RelB", "Wrap < T >"]);
    assert_eq!(common::entry_id(&referrer, 2), id(8));
    assert_eq!(ids(&referrer), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
}

/// The calls of `a_failed_call_takes_the_ids_it_would_if_its_causes_were_accepted()`: the ids they
/// return and the result.
fn failed_calls() -> (Vec<ContextId>, Referrer) {
    let mut leaker = Leaker::new();
    let a: ItemStruct = parse_quote! { struct A { x: RelA } };
    let mut ids = vec![leaker.intern_struct(&a)];
    // The generics of a call take their id after the entries found in it, failed or not.
    let bad: ItemStruct = parse_quote! { struct B<U> { y: Wrap<U>, z: RelB<'_> } };
    ids.push(leaker.intern_struct(&bad));
    // A scope which completes inside a failed call has taken its id by the time the call fails
    // (the ids are assigned when a nested scope is left), and keeps it.
    let (context, ()) = leaker.enter_generics(&parse_quote!(<U>), |view| {
        view.enter_generics(&parse_quote!(<W>), |view| {
            view.visit_type(&parse_quote!(Wrap<W>))
        });
        view.visit_type(&parse_quote!(RelB<'_>));
    });
    ids.push(context);
    let c: ItemStruct = parse_quote! { struct C<V> { y: Wrap<V> } };
    ids.push(leaker.intern_struct(&c));
    (ids, leaker.into_referrer())
}

// ── equal declarations give equal contexts ────────────────────────────────────────────────

#[test]
fn types_are_shared_by_calls() {
    // `Rel` is the same type in every call, so it is one entry.
    let a: ItemStruct = parse_quote!(
        struct A {
            a: Rel,
            b: RelA,
        }
    );
    let b: ItemStruct = parse_quote!(
        struct B<T> {
            a: Rel,
            b: RelB<u8>,
        }
    );
    let mut leaker = Leaker::new();
    let tops: Vec<_> = [&a, &b]
        .iter()
        .map(|item| leaker.intern_struct(item))
        .collect();
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        common::type_texts(&referrer),
        ["Rel", "RelA", "RelB < u8 >"]
    );
    // They use no generics, whichever the generics of the calls are: one context for the types,
    // and the generics of each call as declared (none for `A`, `<T>` for `B`) are a context of
    // its own without an entry.
    assert_eq!(common::entry(&referrer, 0).generics.params.len(), 0);
    assert_eq!(common::context_ids(&referrer).len(), 3);
    assert_eq!(
        (0..3)
            .map(|ix| common::entry_id(&referrer, ix).index())
            .collect::<Vec<_>>(),
        [0, 0, 0]
    );
    assert_eq!(
        tops.iter().map(|top| top.index()).collect::<Vec<_>>(),
        [1, 2]
    );
}
#[test]
fn equal_requirements_are_shared_and_different_ones_are_not() {
    let call = |generics: &str| -> ItemStruct {
        parse_str(&format!("struct S{} {{ a: Wrap<T> }}", generics)).unwrap()
    };
    let leak = |items: &[ItemStruct]| {
        let mut leaker = Leaker::new();
        for item in items {
            leaker.intern_struct(item);
        }
        leaker.into_referrer().clean()
    };
    // The same `<T>` (here with other generics unused by the type).
    let referrer = leak(&[call("<T>"), call("<T, U>"), call("<U, T>")]);
    assert_eq!(
        common::entries_with_generics(&referrer),
        [common::entry_with_generics(
            parse_quote!(Wrap<T>),
            parse_quote!(<T>)
        )]
    );
    // The same up to the order and the place of the bounds.
    let referrer = leak(&[
        call("<T: ::core::fmt::Debug + ::core::clone::Clone>"),
        call("<T> where T: ::core::clone::Clone + ::core::fmt::Debug"),
    ]);
    assert_eq!(referrer.iter().count(), 1);
    // `<T>` and `<const T: usize>` are different.
    let referrer = leak(&[call("<T>"), call("<const T: usize>")]);
    assert_eq!(
        common::entries_with_generics(&referrer),
        [
            common::entry_with_generics(parse_quote!(Wrap<T>), parse_quote!(<T>)),
            common::entry_with_generics(parse_quote!(Wrap<T>), parse_quote!(<const T: usize>)),
        ]
    );
    // Each call also has its generics as declared, a context of its own (the ids 1 and 3).
    assert_eq!(common::context_ids(&referrer).len(), 4);
    assert_eq!(
        (
            common::entry_id(&referrer, 0).index(),
            common::entry_id(&referrer, 1).index()
        ),
        (0, 2)
    );
    // The bounds are different.
    let referrer = leak(&[
        call("<T: ::core::clone::Clone>"),
        call("<T: ::core::marker::Copy>"),
    ]);
    assert_eq!(referrer.iter().count(), 2);
}

/// `SelfRequirement`s are equal if their tokens are, whatever the spacing and the spans, and equal
/// ones hash alike: a set holds each once.
#[test]
fn self_requirements_are_equal_and_hash_by_their_tokens() {
    let spaced = |text: &str| -> Type { parse_str(text).unwrap() };
    let pairs = [
        (
            SelfRequirement::Type(spaced("a :: B < u8 >")),
            SelfRequirement::Type(parse_quote!(a::B<u8>)),
        ),
        (
            SelfRequirement::Bound(parse_str(":: p :: Tr").unwrap()),
            SelfRequirement::Bound(parse_quote!(::p::Tr)),
        ),
        (
            SelfRequirement::Public(spaced("S < 'a , T >")),
            SelfRequirement::Public(parse_quote!(S<'a, T>)),
        ),
        (SelfRequirement::Any, SelfRequirement::Any),
    ];
    for (a, b) in &pairs {
        common::assert_eq_and_hash(a, b);
    }
    let set: HashSet<SelfRequirement> = (pairs.iter())
        .flat_map(|(a, b)| [a.clone(), b.clone()])
        .collect();
    assert_eq!(set.len(), pairs.len());
    // Another type, and the same type for another kind of `Self`, are different.
    let unequal = [
        (
            SelfRequirement::Type(parse_quote!(S<u8>)),
            SelfRequirement::Type(parse_quote!(S<u16>)),
        ),
        (
            SelfRequirement::Type(parse_quote!(S)),
            SelfRequirement::Public(parse_quote!(S)),
        ),
        (
            SelfRequirement::Bound(parse_quote!(Tr)),
            SelfRequirement::Type(parse_quote!(Tr)),
        ),
    ];
    for (a, b) in &unequal {
        assert_ne!(a, b);
        assert_eq!(HashSet::from([a.clone(), b.clone()]).len(), 2);
    }
}

/// `ContextId` docs, "equal declarations give equal contexts": the bounds of a lifetime parameter
/// are sorted, and a where predicate on a lifetime (`where 'b: 'a`) is the bound of the lifetime
/// (`'b: 'a`), as it is for a type parameter. Audit mutants `ctx_lifetime_bounds_unsorted` and
/// `ctx_where_lifetime_not_moved`.
#[test]
fn equal_lifetime_bounds_give_equal_contexts() {
    let leak = |generics: &[&str]| {
        let mut leaker = Leaker::new();
        for generics in generics {
            let item: ItemStruct =
                parse_str(&format!("struct S{} {{ a: Wrap<'a, 'b, 'c> }}", generics)).unwrap();
            leaker.intern_struct(&item);
        }
        leaker.into_referrer().clean()
    };
    // The order of the bounds of a lifetime.
    let referrer = leak(&["<'a, 'b, 'c: 'a + 'b>", "<'a, 'b, 'c: 'b + 'a>"]);
    assert_eq!(referrer.iter().count(), 1);
    // The entry has one context, and each call has the generics as it declared them: two more.
    assert_eq!(common::context_ids(&referrer).len(), 3);
    assert_eq!(
        s(&common::entry(&referrer, 0).generics),
        "< 'a , 'b , 'c : 'a + 'b >"
    );
    // A where predicate on a lifetime is its bound.
    let referrer = leak(&["<'a, 'b: 'a, 'c>", "<'a, 'b, 'c> where 'b: 'a"]);
    assert_eq!(referrer.iter().count(), 1);
    assert_eq!(
        s(&common::entry(&referrer, 0).generics),
        "< 'a , 'b : 'a , 'c >"
    );
    assert!(common::entry(&referrer, 0).generics.where_clause.is_none());
    // Different bounds are different contexts.
    let referrer = leak(&["<'a, 'b: 'a, 'c>", "<'a, 'b, 'c: 'a>"]);
    assert_eq!(referrer.iter().count(), 2);
}
/// `ContextId` docs: the output of the `Fn(..)` sugar is parenthesized only where a `+` would join
/// it (`Fn() -> (&dyn A) + B`), and however the source wrote it: equal declarations give equal
/// contexts. Audit mutants `fn_output_paren_always` and `fn_output_unparen_dropped`.
#[test]
fn the_output_of_the_fn_sugar_is_parenthesized_only_where_needed() {
    let leak = |bounds: &[&str]| {
        let mut leaker = Leaker::new();
        for bound in bounds {
            let item: ItemStruct =
                parse_str(&format!("struct S<F: {}> {{ a: Wrap<F> }}", bound)).unwrap();
            leaker.intern_struct(&item);
        }
        leaker.into_referrer().clean()
    };
    // Alone, with the parentheses of the source or without: no parentheses, one context. Its
    // entries are `Wrap<F>` and the trait object in the bound, which is the same type twice.
    let referrer = leak(&[
        "::core::ops::Fn() -> &'static dyn ::p::A",
        "::core::ops::Fn() -> (&'static dyn ::p::A)",
    ]);
    assert_eq!(referrer.iter().count(), 2);
    assert_eq!(
        s(&common::entry(&referrer, 0).generics),
        "< F : :: core :: ops :: Fn () -> & 'static dyn :: p :: A >"
    );
    // Before another bound the parentheses are needed, and kept.
    let referrer = leak(&[
        "::core::ops::Fn() -> (&'static dyn ::p::A) + ::zzz::Z",
        "::zzz::Z + ::core::ops::Fn() -> &'static (dyn ::p::A)",
    ]);
    assert_eq!(
        s(&common::entry(&referrer, 0).generics),
        "< F : :: core :: ops :: Fn () -> (& 'static dyn :: p :: A) + :: zzz :: Z >"
    );
}
/// `ContextId` docs: the generic associated types of the trait that `intern_trait()` analyzes
/// (with outlives bounds) are part of its top-level context, so two traits that differ only in
/// them have two contexts. Audit mutant `ctx_gats_not_in_identity`.
#[test]
fn the_gats_are_part_of_the_identity_of_the_top_level_context() {
    let mut leaker = Leaker::new();
    let with_gat = leaker.intern_trait(&parse_quote!(
        trait Tr {
            type G<'b>
            where
                Self: 'b;
            fn f(&self) -> Rel<Self>;
        }
    ));
    let without = leaker.intern_trait(&parse_quote!(
        trait Tr {
            fn f(&self) -> Rel<Self>;
        }
    ));
    let other_bound = leaker.intern_trait(&parse_quote!(
        trait Tr {
            type G<'b>
            where
                Self: 'b + 'static;
            fn f(&self) -> Rel<Self>;
        }
    ));
    let again = leaker.intern_trait(&parse_quote!(
        trait Tr {
            type G<'b>
            where
                Self: 'b;
            fn f(&self) -> Rel<Self>;
        }
    ));
    assert_ne!(with_gat, without);
    assert_ne!(with_gat, other_bound);
    assert_ne!(without, other_bound);
    // The same GAT is the same context.
    assert_eq!(with_gat, again);
    // The context of `Rel<Self>`, which names no GAT, and the three top-level contexts.
    assert_eq!(
        common::context_ids(&leaker.into_referrer().clean()).len(),
        4
    );
}

#[test]
fn a_failed_call_takes_the_ids_it_would_if_its_causes_were_accepted() {
    let (ids, result) = failed_calls();
    // Both failed calls report their error, in the order of the calls.
    let cause = s(&quote!(RelB<'_>));
    assert_eq!(result.errors().len(), 2);
    assert!(result
        .errors()
        .iter()
        .all(|error| s(&error.syntax) == cause));
    let referrer = result.clone().recovered();
    // Accepting the causes drops the errors, and neither the ids nor the Referrer change.
    let accepted = result.clone().accept_syntax(&quote!(RelB<'_>));
    assert!(accepted.errors().is_empty());
    let accepted_referrer = accepted.clean();
    assert_eq!(referrer, accepted_referrer);
    assert_eq!(
        referrer.to_token_stream().to_string(),
        accepted_referrer.to_token_stream().to_string()
    );
    // `RelA` takes the id 0 and the generics of `A` (none) the id 1; `Wrap<U>` of `B<U>` takes the
    // id 2 and its generics `<U>` the id 3; the generics `<U>` of the scope are declared the same,
    // so they are that context. The generics `<W>` of the scope inside it took the id 4 when it
    // was left and its `Wrap<W>` the id 5 when the call was recorded, which stay; `Wrap<V>` of the
    // call after them takes the id 6 and its generics `<V>` the id 7.
    assert_eq!(ids, [1, 3, 3, 7].iter().map(|&n| id(n)).collect::<Vec<_>>());
    assert_eq!(
        common::type_texts(&referrer),
        ["RelA", "Wrap < U >", "Wrap < W >", "Wrap < V >"]
    );
    assert_eq!(common::entry_id(&referrer, 2), id(5));
    assert_eq!(common::entry_id(&referrer, 3), id(6));
    assert_ne!(common::entry_id(&referrer, 3), ids[3]);
    assert_eq!(s(&common::entry(&referrer, 3).generics), "< V >");
}

#[test]
fn ids_of_dropped_contexts_are_gaps() {
    let (referrer, top_level) = gap_referrer();
    // The context 1 is that of the tuple, which is recorded, but not kept by `reduce_roots()`:
    // `Rel1` is interned instead, and the tuple is rebuilt around it. The generics of the struct
    // are the context 3, which has no entry.
    assert_eq!(top_level, id(3));
    assert_eq!(
        common::type_texts(&referrer),
        ["Rel0", "Rel1", "Wrap < U >"]
    );
    assert_eq!(ids(&referrer), [0, 2, 3]);
    assert_eq!(
        (0..3)
            .map(|ix| common::entry_id(&referrer, ix).index())
            .collect::<Vec<_>>(),
        [0, 0, 2]
    );
    // The ids are those of the Leaker, not renumbered.
    assert_eq!(s(&common::entry(&referrer, 2).generics), "< U >");
    for (_, _, context) in referrer.iter() {
        assert_eq!(context.self_ty.as_ref(), None);
    }
    assert_eq!(s(&common::entry(&referrer, 0).generics), "");

    // No type is left, but the generics of the call are in the Referrer.
    let item: ItemStruct = parse_quote! { struct S<T> { a: T } };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&item);
    assert_eq!(top_level, id(0));
    let referrer = leaker.into_referrer().clean();
    assert!(referrer.is_empty());
    assert_eq!(ids(&referrer), [0]);
    assert_eq!(
        referrer.to_token_stream().to_string(),
        format!("\"{}\" declared < T > ; ()", common::format_tag())
    );
}

#[test]
fn lookups_work_with_gaps() {
    let (referrer, top_level) = gap_referrer();
    let rewritten = common::expand(
        &referrer,
        top_level,
        parse_quote!((Rel1, T)),
        common::placeholder,
    );
    let expected: Type = parse_quote!((P<1usize>, T));
    assert_eq!(s(&rewritten), s(&expected));
    let rewritten = common::expand(
        &referrer,
        top_level,
        parse_quote!(Wrap<U>),
        common::placeholder,
    );
    let expected: Type = parse_quote!(P<2usize>);
    assert_eq!(s(&rewritten), s(&expected));
    assert_eq!(
        referrer
            .iter()
            .map(|(_, ty, context)| (ty, &context.generics))
            .map(|(ty, generics)| (s(ty), s(generics)))
            .collect::<Vec<_>>(),
        [
            ("Rel0".to_string(), "".to_string()),
            ("Rel1".to_string(), "".to_string()),
            ("Wrap < U >".to_string(), "< U >".to_string()),
        ]
    );

    // The item itself is rewritten, where `U` is declared as in the entry.
    let mut item: ItemStruct =
        parse_quote! { struct S<T, U> { a: Rel0, b: (Rel1, T), c: Wrap<U> } };
    common::visitor(&referrer, top_level, common::placeholder).visit_item_struct_mut(&mut item);
    let expected: ItemStruct =
        parse_quote! { struct S<T, U> { a: P<0usize>, b: (P<1usize>, T), c: P<2usize> } };
    assert_eq!(s(&item), s(&expected));

    // An item declared in a block shadows the entries mentioning it, wherever their context is.
    let mut item: ItemFn = parse_quote! {
        fn f<U>() { struct Wrap<X>(X); let _a: Wrap<U>; let _b: Rel0; }
    };
    common::visitor(&referrer, top_level, common::placeholder).visit_item_fn_mut(&mut item);
    let expected: ItemFn = parse_quote! {
        fn f<U>() { struct Wrap<X>(X); let _a: Wrap<U>; let _b: P<0usize>; }
    };
    assert_eq!(s(&item), s(&expected));
}

#[test]
fn serialization_of_a_single_context_has_no_count_and_no_id() {
    // One context, with the id 0: no number of groups, no id. The Referrer of a struct without
    // generics has two: the context of the types of no generics, and the top-level one, which has
    // its own group with the generics as declared (none) and no entry.
    let item: ItemStruct = parse_quote! { struct S { a: A, b: B } };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&item);
    assert_eq!(top_level, id(1));
    let referrer = leaker.into_referrer().clean();
    assert_eq!(common::entry_id(&referrer, 0), id(0));
    let tokens = referrer.to_token_stream();
    assert_eq!(
        tokens.to_string(),
        format!("\"{}\" 2 (A , B) declared < > ; ()", common::format_tag())
    );
    assert_eq!(parse2::<Referrer>(tokens).unwrap(), referrer);
    // Written by hand, the one context is written as before.
    let text = format!("\"{}\" (A , B)", common::format_tag());
    let single: Referrer = parse_str(&text).unwrap();
    assert_eq!(ids(&single), [0]);
    assert_eq!(single.to_token_stream().to_string(), text);

    // Contexts with consecutive ids from 0 carry no id either (the last one is that of the
    // generics of the struct, which has no entry).
    let item: ItemStruct = parse_quote! { struct S<T, U> { a: A, b: Wrap<T>, c: Wrap<U> } };
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    let tokens = referrer.to_token_stream();
    assert_eq!(
        tokens.to_string(),
        format!(
            "\"{}\" 4 (A) < T > ; (Wrap < T >) < U > ; (Wrap < U >) declared < T , U > ; ()",
            common::format_tag()
        )
    );
    assert_eq!(parse2::<Referrer>(tokens).unwrap(), referrer);

    // Neither has a Referrer without any call: there is the context of the types which use no
    // generics.
    let referrer = Leaker::new().into_referrer().clean();
    assert_eq!(ids(&referrer), [0]);
    assert_eq!(
        referrer.to_token_stream().to_string(),
        format!("\"{}\" ()", common::format_tag())
    );
}

#[test]
fn serialization_with_gaps() {
    // An id is written where it is not the expected one: after the previous id. The last group
    // is the generics of the struct as declared, which have no entry.
    let (referrer, _) = gap_referrer();
    let tokens = referrer.to_token_stream();
    assert_eq!(
        tokens.to_string(),
        format!(
            "\"{}\" 3 (Rel0 , Rel1) # 2 < U > ; (Wrap < U >) declared < T , U > ; ()",
            common::format_tag()
        )
    );
    let parsed: Referrer = parse2(tokens).unwrap();
    assert_eq!(parsed, referrer);

    // The first group may not have the id 0 (the first id is not 0 if the context 0 is dropped),
    // and the ids after a gap are expected to follow it.
    let item: ItemStruct = parse_quote! { struct S<T, U> { a: (Rel, T) } };
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    let tokens = referrer.to_token_stream();
    assert_eq!(
        tokens.to_string(),
        format!(
            "\"{}\" 2 # 1 (Rel) declared < T , U > ; ()",
            common::format_tag()
        )
    );
    assert_eq!(parse2::<Referrer>(tokens).unwrap(), referrer);
    // The context of the tuple (`<T>`, the id 0) has no entry and is dropped, as the generics of
    // the struct as declared are a context of their own (the id 2, after that of `Rel`).
    let item: ItemStruct = parse_quote! { struct S<T> { a: (Rel, T) } };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(top_level, id(2));
    assert_eq!(
        referrer.to_token_stream().to_string(),
        format!(
            "\"{}\" 2 # 1 (Rel) declared < T > ; ()",
            common::format_tag()
        )
    );

    let text = format!("\"{}\" 4 (A) # 2 (B) (C) # 7 (D)", common::format_tag());
    let referrer: Referrer = parse_str(&text).unwrap();
    assert_eq!(ids(&referrer), [0, 2, 3, 7]);
    assert_eq!(
        (0..4)
            .map(|ix| common::entry_id(&referrer, ix).index())
            .collect::<Vec<_>>(),
        [0, 2, 3, 7]
    );
    assert_eq!(referrer.to_token_stream().to_string(), text);
    assert_eq!(
        parse2::<Referrer>(referrer.to_token_stream()).unwrap(),
        referrer
    );

    // The ids are written the same however they are written (the integer may have a suffix).
    let explicit = format!("\"{}\" 2 # 0usize (A) # 1 (B)", common::format_tag());
    let implicit = format!("\"{}\" 2 (A) (B)", common::format_tag());
    let parsed: Referrer = parse_str(&explicit).unwrap();
    assert_eq!(parsed, parse_str::<Referrer>(&implicit).unwrap());
    assert_eq!(parsed.to_token_stream().to_string(), implicit);

    // (It can be followed by other tokens, see `tests/referrer/referrer.rs`.)
    let one: Referrer = parse_str(&format!("\"{}\" # 3 (A)", common::format_tag())).unwrap();
    assert_eq!(ids(&one), [3]);
}

#[test]
fn serialization_with_gaps_keeps_the_requirements() {
    // The generics and `Self` of a group are those of its id, whichever it is.
    let text = format!(
        "\"{}\" 4 # 1 (Rel) # 4 < T > ; Self : Tr < T > ; \
         (Wrap < T , Self >) # 6 Self = W ; (Rel2 < Self >) # 9 (Rel3)",
        common::format_tag()
    );
    let result: Referrer = parse_str(&text).unwrap();
    let referrer = result.clean();
    assert_eq!(ids(&referrer), [1, 4, 6, 9]);
    assert_eq!(referrer.to_token_stream().to_string(), text);
    assert_eq!(
        parse2::<Referrer>(referrer.to_token_stream()).unwrap(),
        referrer
    );
    let [c1, c4, c9] = [id(1), id(4), id(9)];
    assert_eq!(common::entry_id(&referrer, 0), c1);
    assert_eq!(common::entry_id(&referrer, 1), c4);
    assert_eq!(common::entry_id(&referrer, 3), c9);
    // The entries 0 to 3 are in the contexts 1, 4, 6 and 9.
    assert_eq!(s(&common::entry(&referrer, 1).generics), "< T >");
    assert_eq!(s(&common::entry(&referrer, 2).generics), "");
    assert!(matches!(
        common::entry(&referrer, 1).self_ty.as_ref(),
        Some(SelfRequirement::Bound(_))
    ));
    assert!(matches!(
        common::entry(&referrer, 2).self_ty.as_ref(),
        Some(SelfRequirement::Type(_))
    ));
    assert_eq!(common::entry(&referrer, 3).self_ty.as_ref(), None);

    // The requirements survive the removal of a context (here, one of a trait).
    let tr: ItemTrait = parse_quote! {
        trait Tr<T, U> { fn f(&self) -> Rel<Self>; fn g(&self, t: T) -> (RelB, T); }
    };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    // `Rel<Self>` uses `Self`, `T` and `U` (the context 0), the tuple uses `T` (the context 1),
    // and `RelB` nothing (2). The top-level context (3) has the generics of the trait as
    // declared and, as an entry names `Self`, what `Self` is: it is not the context 0.
    assert_eq!(top_level, id(3));
    assert_eq!(ids(&referrer), [0, 2, 3]);
    assert_eq!(
        referrer.to_token_stream().to_string(),
        format!(
            "\"{}\" 3 < T , U > ; Self : Tr < T , U > ; (Rel < Self >) # 2 (RelB) \
             declared < T , U > ; Self : Tr < T , U > ; ()",
            common::format_tag()
        )
    );
    let (with_self, without) = (
        referrer
            .iter()
            .position(|(_, ty, _)| s(ty) == "Rel < Self >"),
        referrer.iter().position(|(_, ty, _)| s(ty) == "RelB"),
    );
    let (with_self, without) = (with_self.unwrap(), without.unwrap());
    assert_eq!(common::entry_id(&referrer, with_self), id(0));
    assert_eq!(common::entry_id(&referrer, without), id(2));
    assert!(matches!(
        common::entry(&referrer, with_self).self_ty.as_ref(),
        Some(SelfRequirement::Bound(_))
    ));
    assert_eq!(common::entry(&referrer, without).self_ty.as_ref(), None);
    assert_eq!(
        s(&common::entry(&referrer, with_self).generics),
        "< T , U >"
    );
    let parsed: Referrer = parse2(referrer.to_token_stream()).unwrap();
    assert_eq!(parsed, referrer);
    for ((_, _, context), (_, _, read)) in referrer.iter().zip(parsed.iter()) {
        assert_eq!(read.self_ty.as_ref(), context.self_ty.as_ref());
    }
}

#[test]
fn the_top_level_generics_do_not_have_the_bounds_the_entries_imply() {
    // `&'a Rel<T>` implies `T: 'a`, which the trait does not declare: the generics of its entry
    // have the bound, and those of the top-level context do not, so a Repeater encoding the
    // generics of the trait for every entry does not carry it (the implementation of such an
    // entry is rejected with E0309), whereas the generics of the entry do. (A path with a
    // lifetime argument, `Rel<'a, T>`, implies none: it is not assumed to.)
    // `All` is an entry that uses the generics of the trait as they are: its context has them, and
    // is not the top-level context.
    let tr: ItemTrait = parse_quote! {
        trait Tr<'a, T, const N: usize> {
            fn f(&self, x: &'a Rel<T>) -> Wrap<N>;
            fn g(&self) -> All<'a, T, N>;
        }
    };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_trait(&tr);
    let result = leaker.into_referrer();
    let referrer = result.clone().clean();
    let ix = common::types(&referrer)
        .position(|ty| s(ty) == "& 'a Rel < T >")
        .unwrap();
    let all = common::types(&referrer)
        .position(|ty| s(ty) == "All < 'a , T , N >")
        .unwrap();
    assert_ne!(common::entry_id(&referrer, ix), top_level);
    assert_ne!(common::entry_id(&referrer, all), top_level);
    assert_ne!(
        common::entry_id(&referrer, ix),
        common::entry_id(&referrer, all)
    );
    assert_eq!(s(&common::entry(&referrer, ix).generics), "< 'a , T : 'a >");
    assert_eq!(
        s(&common::entry(&referrer, all).generics),
        "< 'a , T , const N : usize >"
    );
    let repeater = common::repeater();
    let r = result
        .repeater_impls(&Projection::new(repeater.clone(), 7))
        .remove(ix);
    // The impl of an entry without `Self` is for `()`: the generics declare no parameter for it.
    assert_eq!(s(&r.generics), "< 'a , T >");
    assert_eq!(s(&r.self_ty), "()");
}

/// What `common::context_ids()` and `common::entry_id()` read from the serialized form agrees with
/// the Leaker and with the Referrer: the ids are listed once and in order, those the Leaker
/// returned are among them, `visitor()` and `has_context()` take each listed id and no other up to
/// past the last, and the id of an entry is listed. `interned`: the contexts come from a Leaker, so
/// two entries have the same id exactly when their contexts are equal.
fn check_serialized_ids(shape: &str, referrer: &Referrer, returned: &[ContextId], interned: bool) {
    let ids = common::context_ids(referrer);
    assert!(ids.windows(2).all(|pair| pair[0] < pair[1]), "{}", shape);
    for context in returned {
        assert!(
            ids.contains(context),
            "{}: {} is not listed",
            shape,
            context
        );
    }
    let last = ids.last().unwrap().index();
    for n in 0..=last + 2 {
        let readable = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = common::visitor(referrer, id(n), common::placeholder);
        }))
        .is_ok();
        assert_eq!(ids.contains(&id(n)), readable, "{}: the id {}", shape, n);
        assert_eq!(
            referrer.has_context(id(n)),
            readable,
            "{}: has_context({})",
            shape,
            n
        );
    }
    let read = common::serialized_ids(referrer);
    assert_eq!(read.entries.len(), referrer.iter().count(), "{}", shape);
    for ix in 0..referrer.iter().count() {
        let entry = common::entry_id(referrer, ix);
        assert!(ids.contains(&entry), "{}: the entry {}", shape, ix);
    }
    if interned {
        let count = referrer.iter().count();
        for first in 0..count {
            for second in first + 1..count {
                assert_eq!(
                    common::entry_id(referrer, first) == common::entry_id(referrer, second),
                    common::entry(referrer, first) == common::entry(referrer, second),
                    "{}: the entries {} and {}",
                    shape,
                    first,
                    second
                );
            }
        }
    }
}

#[test]
fn the_ids_read_from_the_serialized_form_agree_with_the_referrer() {
    let from_text = |text: &str| -> Referrer {
        parse_str(&format!("\"{}\" {}", common::format_tag(), text)).unwrap()
    };
    let entries_of = |referrer: &Referrer| -> Vec<usize> {
        (0..referrer.iter().count())
            .map(|ix| common::entry_id(referrer, ix).index())
            .collect()
    };

    // Gaps: the context 1 is dropped, and an id is written where it is not the one after the
    // group before.
    let (gaps, top_level) = gap_referrer();
    check_serialized_ids("gaps", &gaps, &[top_level], true);
    // The first id is not 0.
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&parse_quote! { struct S<T, U> { a: (Rel, T) } });
    let first_dropped = leaker.into_referrer().clean();
    check_serialized_ids("first dropped", &first_dropped, &[top_level], true);
    assert_eq!(ids(&first_dropped), [1, 2]);
    assert_eq!(entries_of(&first_dropped), [1]);
    // The ids of a Referrer are not limited by their number.
    let far = from_text("2 # 70 (A) # 1000 (B)");
    assert_eq!(ids(&far), [70, 1000]);
    assert_eq!(entries_of(&far), [70, 1000]);

    // Interleaved groups: the required entries come first, then the optional ones, so the context
    // 0 is written again (`# 0 (..)`) after the contexts 1 and 2. The last group is the top-level
    // context, which has no entry.
    let item: ItemStruct = parse_quote! {
        struct S<T, U> { a: ::ext::X, b: Wrap<T>, c: ::ext::Z, d: Rel, e: Wrap2<U> }
    };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_struct(&item);
    let interleaved = leaker.into_referrer().clean();
    assert_eq!(
        interleaved.to_token_stream().to_string(),
        format!(
            "\"{}\" 5 (Rel) < T > ; (Wrap < T >) < U > ; (Wrap2 < U >) \
             # 0 (:: ext :: X , :: ext :: Z) # 3 declared < T , U > ; ()",
            common::format_tag()
        )
    );
    check_serialized_ids("interleaved", &interleaved, &[top_level], true);
    assert_eq!(top_level, id(3));
    assert_eq!(ids(&interleaved), [0, 1, 2, 3]);
    assert_eq!(entries_of(&interleaved), [0, 1, 2, 0, 0]);
    // The same written by hand. A group has no `#` where its id follows that of the group before,
    // also if the context is declared already (the last group of the second).
    let text = from_text("4 (A) (B) # 0 (C) # 3 (D)");
    check_serialized_ids("text", &text, &[], false);
    assert_eq!(ids(&text), [0, 1, 3]);
    assert_eq!(entries_of(&text), [0, 1, 0, 3]);
    let text = from_text("4 (A) (B) # 0 (C) (D)");
    assert_eq!(ids(&text), [0, 1]);
    assert_eq!(entries_of(&text), [0, 1, 0, 1]);
    // Contexts with no entry, between the others and at the end.
    let text = from_text("4 (A) () # 2 (B) ()");
    assert_eq!(ids(&text), [0, 1, 2, 3]);
    assert_eq!(entries_of(&text), [0, 2]);

    // The items of a declaration end at the `;` of the top level, whatever their groups hold: the
    // parentheses of `Fn(u8)`, the brackets of `[T; 3]`, `Self`, its outlives, and a GAT.
    let items: Vec<(&str, Item)> = vec![
        (
            "fn bound",
            parse_quote! { trait Tr<T: ::core::ops::Fn(u8) -> u8> { fn f(&self, t: T) -> Rel<T>; } },
        ),
        (
            "where, Self and GAT",
            parse_quote! {
                trait Tr<'a, T> where Self: 'a, [T; 3]: ::core::marker::Sized {
                    type G<'b> where Self: 'b;
                    fn f<'x>(&'x self, t: T) -> Rel<&'x Self, T, Self::G<'x>>;
                }
            },
        ),
        (
            "Self is a type",
            parse_quote! { struct S<T> { a: Rel<Self, T>, b: Wrap<(T, u8)> } },
        ),
        (
            "Self is any type",
            parse_quote! { struct N<T: ::core::convert::AsRef<Self>>(Rel<T>); },
        ),
    ];
    for (shape, item) in items {
        let mut leaker = Leaker::new();
        let top_level = match (&item, shape) {
            (Item::Trait(item), _) => leaker.intern_trait(item),
            // A struct nested in a scope, the only one with this `Self`.
            (Item::Struct(_), "Self is any type") => {
                leaker
                    .enter_generics(&Generics::default(), |view| view.visit_item(&item))
                    .0
            }
            (Item::Struct(item), _) => leaker.intern_struct(item),
            _ => unreachable!(),
        };
        let referrer = leaker.into_referrer().clean();
        assert!(referrer.iter().count() > 0, "{}", shape);
        let text = referrer.to_token_stream().to_string();
        match shape {
            "fn bound" => assert!(text.contains("Fn (u8)"), "{}", text),
            "where, Self and GAT" => assert!(text.contains("type G"), "{}", text),
            "Self is a type" => assert!(text.contains("Self = S < T >"), "{}", text),
            _ => assert!(text.contains("Self ;"), "{}", text),
        }
        check_serialized_ids(shape, &referrer, &[top_level], true);
    }

    // The parts (`[..]` after the tag), no group count, and no context but the first.
    let parts = from_text("[type (R) 0 in (& R) 0] (Rel)");
    check_serialized_ids("parts", &parts, &[], false);
    assert_eq!(ids(&parts), [0]);
    assert_eq!(entries_of(&parts), [0]);
    let empty = Leaker::new().into_referrer().clean();
    check_serialized_ids("empty", &empty, &[], false);
    assert_eq!(ids(&empty), [0]);
}

/// The reader fails for a shape it does not know, and for tokens after the groups.
#[test]
fn the_reader_of_the_serialized_form_does_not_guess() {
    let read = |text: &str| common::read_serialized_ids(parse_str(text).unwrap());
    let tag = common::format_tag();
    // What it reads.
    let ok = read(&format!("\"{}\" 3 (A) < T > ; (B) # 0 (C)", tag)).unwrap();
    assert_eq!(ok.declared, [id(0), id(1)]);
    assert_eq!(ok.entries, [id(0), id(1), id(0)]);
    // What it does not: another tag, none, an item out of its place or twice, no `;`, no entries,
    // the entries of an undeclared context after a declared one, and trailing tokens.
    for text in [
        "\"type-leak-format-1\" (A)".to_string(),
        "(A)".to_string(),
        format!("\"{}\" Self ; < T > ; (A)", tag),
        format!("\"{}\" < T > ; < U > ; (A)", tag),
        format!("\"{}\" < T > (A)", tag),
        format!("\"{}\" < T > ;", tag),
        format!("\"{}\" 2 (A) # 0 < T > ; (B)", tag),
        format!("\"{}\" (A) (B)", tag),
        format!("\"{}\" 2 (A) # x (B)", tag),
        format!("\"{}\" (A, , B)", tag),
        format!("\"{}\" ({{}})", tag),
    ] {
        assert!(read(&text).is_err(), "{}", text);
    }
}
