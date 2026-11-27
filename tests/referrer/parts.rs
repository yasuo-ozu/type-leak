//! The parts that the Referrer carries.
//!
//! The Referrer holds the entries, and its visitor finds an entry by its tokens and its context
//! wherever they are: also inside a part that the Leaker meant to copy as written. So the Referrer
//! carries the parts that were copied as written, and the visitor leaves a part as written (also
//! beside an entry with the same tokens) and looks up no entry in it. The tests are about where the
//! parts are made, how the visitor treats them, and how they are written and read back.

use crate::common;
use crate::common::Clean;

use common::{s, Kept, Recovered};
use proc_macro2::TokenStream;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::*;

/// `f` is a conflict: the lifetime of `Elided` is elided and `RelTr` is relative, so the type that
/// owns the lifetime is copied as written. `g` holds the same `dyn RelTr`, which is no conflict
/// there and is leaked.
fn elided_and_bare() -> ItemTrait {
    parse_quote!(
        trait Fg {
            fn f(&self, x: ::p::Elided<'_, dyn RelTr>);
            fn g(&self, x: ::core::marker::PhantomData<dyn RelTr>);
        }
    )
}

/// The result of the analysis of `item` and its context.
fn leak_trait<A: Allow>(config: A, item: &ItemTrait) -> (Referrer, ContextId) {
    let mut leaker = Leaker::with_rule(config);
    let context = leaker.intern_trait(item);
    (leaker.into_referrer(), context)
}

/// The Referrer of `item` and its context.
fn referrer_of<A: Allow>(config: A, item: &ItemTrait) -> (Referrer, ContextId) {
    let (result, context) = leak_trait(config, item);
    (result.recovered(), context)
}

/// [`referrer_of()`] with the errors kept ([`Kept`]): every entry stays.
fn kept_of<A: Allow>(config: A, item: &ItemTrait) -> (Referrer, ContextId) {
    let (result, context) = leak_trait(config, item);
    (result.kept(), context)
}

/// The copy of `item` in which each entry is replaced by `Entry<ix>`.
fn rewritten(referrer: &Referrer, context: ContextId, item: &ItemTrait) -> ItemTrait {
    let mut copy = item.clone();
    common::visitor(referrer, context, |_, ix, _| parse_quote!(Entry<#ix>))
        .visit_item_trait_mut(&mut copy);
    copy
}

/// The errors of `item` as text, with the reason.
fn errors_of<A: Allow>(config: A, item: &ItemTrait) -> Vec<(Reason, String)> {
    common::described(leak_trait(config, item).0.errors())
}

#[test]
fn the_referrer_carries_the_part_that_is_copied_and_the_entries_beside_it() {
    let (result, context) = leak_trait(Rules::new(), &elided_and_bare());
    assert_eq!(result.errors().len(), 1);
    assert_eq!(s(&result.errors()[0].syntax), s(&quote!(RelTr)));
    let referrer = result.recovered();
    // The part is the type that conflicts (the trait object, not the trait that is the cause),
    // inside the path that owns the elided lifetime. They are in the context of the types, which
    // use no generics (the id 0), not in the top-level one (the id 1).
    assert_eq!(context.index(), 1);
    assert_eq!(
        common::parts_of(&referrer),
        ["type (dyn RelTr) 0 in (:: p :: Elided < '_ , dyn RelTr >) 0".to_string()]
    );
    // `dyn RelTr` of `g` is an entry.
    assert_eq!(common::type_texts(&referrer), ["dyn RelTr".to_string()]);
}

#[test]
fn an_item_beside_the_conflict_in_the_same_context_is_still_replaced() {
    // Both are interned without generics, so they share the context 0: the `dyn RelTr` of `S` is
    // the entry that is found inside the part of `Fg`.
    let tr = elided_and_bare();
    let st: ItemStruct = parse_quote!(
        struct S {
            y: ::core::marker::PhantomData<dyn RelTr>,
        }
    );
    let mut leaker = Leaker::new();
    let in_struct = leaker.intern_struct(&st);
    let in_trait = leaker.intern_trait(&tr);
    assert_eq!(in_struct, in_trait);
    let result = leaker.into_referrer();
    assert_eq!(result.errors().len(), 1);
    let referrer = result.recovered();
    assert_eq!(common::parts_of(&referrer).len(), 1);
    let mut copy = st.clone();
    common::visitor(&referrer, in_struct, |_, ix, _| parse_quote!(Entry<#ix>))
        .visit_item_struct_mut(&mut copy);
    let expected: ItemStruct = parse_quote!(
        struct S {
            y: ::core::marker::PhantomData<Entry<0usize>>,
        }
    );
    assert_eq!(copy, expected);
    // The trait is as written in `f` beside it.
    let expected: ItemTrait = parse_quote!(
        trait Fg {
            fn f(&self, x: ::p::Elided<'_, dyn RelTr>);
            fn g(&self, x: ::core::marker::PhantomData<Entry<0usize>>);
        }
    );
    assert_eq!(rewritten(&referrer, in_trait, &tr), expected);
}

/// `a1` is an entry, and so is the `R1<Y>` in the bound of `ai`, but the copy cannot write it as a
/// path through the Repeater there: rustc proves the bound `Y: Fn(R0)` of its generics in an
/// environment where `R0` is not normalized yet (`BoundCycle`). The same tokens in the same
/// context, so the part differs from the entry by where it is.
fn r1_in_a_bound() -> ItemTrait {
    parse_quote!(
        trait Tr {
            fn m<Y: Clone>(&self, a1: R1<Y>, ai: impl Into<R1<Y>>)
            where
                Y: Fn(R0) -> u8;
        }
    )
}

#[test]
fn a_part_in_a_bound_is_told_from_the_entry_with_the_same_tokens() {
    let item = r1_in_a_bound();
    assert_eq!(
        errors_of(common::std_config(), &item),
        [(Reason::BoundCycle, "R1 < Y >".to_string())]
    );
    let (referrer, context) = kept_of(common::std_config(), &item);
    // `R0` and `R1<Y>` (in the context of the method, which holds `Y`).
    assert_eq!(
        common::type_texts(&referrer),
        ["R0".to_string(), "R1 < Y >".to_string()]
    );
    // The type that conflicts is the `R1<Y>` in the bound of the argument, inside the `impl
    // Into<R1<Y>>` that owns the cause (`impl Trait` cannot be leaked), which has the same
    // context.
    assert_eq!(
        common::parts_of(&referrer),
        [format!(
            "type (R1 < Y >) {} whole predicate in (impl Into < R1 < Y > >) {}",
            common::entry_id(&referrer, 1),
            common::entry_id(&referrer, 1)
        )]
    );
    let expected: ItemTrait = parse_quote!(
        trait Tr {
            fn m<Y: Clone>(&self, a1: Entry<1usize>, ai: impl Into<R1<Y>>)
            where
                Y: Fn(Entry<0usize>) -> u8;
        }
    );
    assert_eq!(rewritten(&referrer, context, &item), expected);
    let _ = referrer.finish();
}

#[test]
fn a_part_in_a_predicate_is_not_the_entry_outside_it() {
    // `R1<Y>` in the where predicate is a conflict (`BoundCycle`), whereas the argument is not.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn m<Y: Clone>(&self, a1: R1<Y>)
            where
                Y: Fn(R0) -> u8,
                Vec<R1<Y>>: Clone;
        }
    );
    assert_eq!(
        errors_of(common::std_config(), &item),
        [(Reason::BoundCycle, "R1 < Y >".to_string())]
    );
    let (referrer, context) = kept_of(common::std_config(), &item);
    // No type around it owns a cause of the conflict: no anchor.
    assert_eq!(
        common::parts_of(&referrer),
        [format!(
            "type (R1 < Y >) {} whole predicate",
            common::entry_id(&referrer, 1)
        )]
    );
    let expected: ItemTrait = parse_quote!(
        trait Tr {
            fn m<Y: Clone>(&self, a1: Entry<1usize>)
            where
                Y: Fn(Entry<0usize>) -> u8,
                Vec<R1<Y>>: Clone;
        }
    );
    assert_eq!(rewritten(&referrer, context, &item), expected);
    let _ = referrer.finish();
}

/// A `Self` without meaning and a method lifetime make parts that the copy writes as written.
#[test]
fn a_self_without_meaning_and_a_signature_make_parts_that_are_copied_as_written() {
    // (1) `Self` has no meaning: the type that names it is copied as written instead of being an
    // entry, with no error (rustc reports the `Self`).
    let mut leaker = Leaker::new();
    let (context, ()) = leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Rel));
        view.visit_type(&parse_quote!(Wrap<Self>));
    });
    let result = leaker.into_referrer();
    assert_eq!(common::described(result.errors()), []);
    let referrer = result.recovered();
    let mut copy: Vec<Type> = vec![parse_quote!(Rel), parse_quote!(Wrap<Self>)];
    let mut visitor = common::visitor(&referrer, context, |_, ix, _| parse_quote!(Entry<#ix>))
        .with_self(parse_quote!(Host));
    for ty in &mut copy {
        visitor.visit_type_mut(ty);
    }
    // `Self` in the part is still replaced when the caller asks.
    let expected: Vec<Type> = vec![parse_quote!(Entry<0usize>), parse_quote!(Wrap<Host>)];
    assert_eq!(copy, expected);

    // (2) A method lifetime that the copy leaves unconstrained.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'b>(&self, x: Held<'b>) -> &'b u8;
        }
    );
    let (result, context) = leak_trait(common::std_config(), &item);
    assert_eq!(result.errors().len(), 1);
    assert_eq!(result.errors()[0].reason, Reason::UnconstrainedLifetime);
    let referrer = result.recovered();
    assert_eq!(common::parts_of(&referrer).len(), 1);
    // `u8` is allowed and not an entry, and `Held<'b>` is not, so nothing is replaced.
    assert_eq!(rewritten(&referrer, context, &item), item);
}

#[test]
fn the_part_is_the_type_that_conflicts_and_the_types_beside_it_stay_entries() {
    // Only `dyn RelTr` is the cause of the error: it is copied as written, in the path that owns
    // the elided lifetime. `Rel` beside it is an entry, and replaced.
    let list = |ty: Type| -> (Vec<String>, Type) {
        let mut leaker = Leaker::with_rule(common::std_config());
        let (context, ()) =
            leaker.enter_generics(&Generics::default(), |view| view.visit_type(&ty));
        let result = leaker.into_referrer();
        let referrer = result.recovered();
        let entries = common::type_texts(&referrer);
        let mut copy = ty;
        common::visitor(&referrer, context, |_, ix, _| parse_quote!(Entry<#ix>))
            .visit_type_mut(&mut copy);
        (entries, copy)
    };
    let (entries, copy) = list(parse_quote!(::p::W<'_, dyn RelTr, Rel>));
    assert_eq!(entries, ["Rel".to_string()]);
    let expected: Type = parse_quote!(::p::W<'_, dyn RelTr, Entry<0usize>>);
    assert_eq!(copy, expected);
    // A type around the owner is no owner: the anchor is the path that holds the lifetime.
    let (entries, copy) = list(parse_quote!((Rel, ::p::W<'_, dyn RelTr>)));
    assert_eq!(entries, ["Rel".to_string()]);
    let expected: Type = parse_quote!((Entry<0usize>, ::p::W<'_, dyn RelTr>));
    assert_eq!(copy, expected);
    // So the same tokens beside the owner are an entry, inside the tuple that is no owner.
    let (entries, copy) = list(parse_quote!((
        ::p::W<'_, dyn RelTr>,
        ::core::marker::PhantomData<dyn RelTr>
    )));
    assert_eq!(entries[0], "dyn RelTr".to_string());
    let expected: Type = parse_quote!((
        ::p::W<'_, dyn RelTr>,
        ::core::marker::PhantomData<Entry<0usize>>
    ));
    assert_eq!(copy, expected);
    let (entries, copy) = list(parse_quote!(Vec<::p::W<'_, dyn RelTr>>));
    assert!(entries.is_empty());
    let expected: Type = parse_quote!(Vec<::p::W<'_, dyn RelTr>>);
    assert_eq!(copy, expected);
    // An elided reference owns its cause too.
    let (entries, copy) = list(parse_quote!((Rel, &dyn RelTr)));
    assert_eq!(entries, ["Rel".to_string()]);
    let expected: Type = parse_quote!((Entry<0usize>, &dyn RelTr));
    assert_eq!(copy, expected);
    // The innermost owner is the anchor.
    let (_, copy) = list(parse_quote!(::p::V<'_, ::p::W<'_, dyn RelTr, Rel>, Rel2>));
    let expected: Type =
        parse_quote!(::p::V<'_, ::p::W<'_, dyn RelTr, Entry<0usize>>, Entry<1usize>>);
    assert_eq!(copy, expected);
}

#[test]
fn a_bound_whose_trait_conflicts_is_a_part_with_the_types_in_it() {
    let item: ItemTrait = parse_quote!(
        trait Tr<T: RelTrait<R0>, F: for<'a> Fn(&'a R0) -> &'a R0>
        where
            T: Other<R0>,
        {
            fn f(&self, x: R0) -> R0;
        }
    );
    assert_eq!(
        errors_of(common::std_config(), &item),
        [
            (Reason::NotAType, "RelTrait < R0 >".to_string()),
            (Reason::NotAType, "Other < R0 >".to_string()),
        ]
    );
    let (referrer, context) = kept_of(common::std_config(), &item);
    // Only `R0` of `f` is an entry. The bounds are copied as written, whole, with the `R0` in
    // them: a bound is a predicate of the item, and a leaked type in it may not be normalized. They
    // name no generic, so their context is that of `R0`.
    assert_eq!(common::type_texts(&referrer), ["R0".to_string()]);
    let none = common::entry_id(&referrer, 0);
    assert_eq!(
        common::parts_of(&referrer),
        [
            format!("trait (RelTrait < R0 >) {} whole predicate", none),
            format!("trait (Other < R0 >) {} whole predicate", none)
        ]
    );
    let expected: ItemTrait = parse_quote!(
        trait Tr<T: RelTrait<R0>, F: for<'a> Fn(&'a Entry<0usize>) -> &'a Entry<0usize>>
        where
            T: Other<R0>,
        {
            fn f(&self, x: Entry<0usize>) -> Entry<0usize>;
        }
    );
    assert_eq!(rewritten(&referrer, context, &item), expected);
    let _ = referrer.finish();
}

#[test]
fn a_bound_with_a_binder_is_a_part_as_written() {
    // No node of the syntax holds a bound with a binder: its cause is its tokens, and so is the
    // part.
    let item: ItemTrait = parse_quote!(
        trait Tr<T: for<'a> RelTrait<'a, R0>> {
            fn f(&self, x: R0) -> R0;
        }
    );
    let config = common::std_config();
    let (result, context) = leak_trait(config, &item);
    assert_eq!(
        result.errors()[0].syntax.clone().to_string(),
        "for < 'a > RelTrait < 'a , R0 >"
    );
    let referrer = result.kept();
    let parts = common::parts_of(&referrer);
    assert_eq!(parts.len(), 1);
    assert!(
        parts[0].starts_with("unreadable (for < 'a > RelTrait < 'a , R0 >)")
            && parts[0].ends_with("whole predicate"),
        "{}",
        parts[0]
    );
    let expected: ItemTrait = parse_quote!(
        trait Tr<T: for<'a> RelTrait<'a, R0>> {
            fn f(&self, x: Entry<0usize>) -> Entry<0usize>;
        }
    );
    assert_eq!(rewritten(&referrer, context, &item), expected);
    let _ = referrer.finish();
}

#[test]
fn a_path_of_a_value_that_conflicts_is_written_as_it_is_and_the_types_in_it_are_leaked() {
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self, x: R0) -> R0 {
                inner::make::<R0>(x)
            }
        }
    );
    let leak = || {
        let mut leaker = Leaker::with_rule(common::std_config());
        leaker.check_values = true;
        leaker.check_bodies = true;
        let context = leaker.intern_trait(&item);
        (leaker.into_referrer(), context)
    };
    assert_eq!(
        common::described(leak().0.errors()),
        [(Reason::NotAType, "inner :: make :: < R0 >".to_string())]
    );
    let (result, context) = leak();
    let referrer = result.recovered();
    assert_eq!(common::type_texts(&referrer), ["R0".to_string()]);
    assert!(common::parts_of(&referrer).is_empty());
    let expected: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self, x: Entry<0usize>) -> Entry<0usize> {
                inner::make::<Entry<0usize>>(x)
            }
        }
    );
    assert_eq!(rewritten(&referrer, context, &item), expected);
}

#[test]
fn self_is_replaced_in_a_part_when_the_caller_asks() {
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self, x: ::p::Elided<'_, dyn RelTr<Self>>, y: Rel<Self>);
        }
    );
    let (referrer, context) = referrer_of(Rules::new(), &item);
    let mut copy = item.clone();
    common::visitor(&referrer, context, |_, ix, _| parse_quote!(Entry<#ix>))
        .with_self(parse_quote!(__S))
        .visit_item_trait_mut(&mut copy);
    // `Self` is replaced inside the part, which is otherwise as written, and the entry is replaced.
    let expected: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self, x: ::p::Elided<'_, dyn RelTr<__S>>, y: Entry<0usize>);
        }
    );
    assert_eq!(copy, expected);
}

#[test]
fn the_parts_are_serialized_with_the_referrer() {
    use syn::parse::Parser;
    let item: ItemTrait = parse_quote!(
        trait Tr<T: RelTrait<R0>> {
            fn f(&self, x: ::p::Elided<'_, dyn RelTr>, y: R0, z: Box<dyn RelTr>);
            fn m<Y: Clone>(&self, ai: impl Into<R1<Y>>, a1: R1<Y>)
            where
                Y: Fn(R0) -> u8;
        }
    );
    // The errors are kept, so are the entries in the parts: a part that holds no entry is not
    // written.
    let (referrer, context) = kept_of(common::std_config(), &item);
    // The two kinds of cause of a part (the path of a value is no part: it is written as it is, and
    // the types in it are analyzed), in a predicate or not, with an anchor or not, whole or not.
    let parts = common::parts_of(&referrer);
    assert!(parts.iter().any(|part| part.starts_with("trait (")));
    assert!(parts.iter().any(|part| part.starts_with("type (")));
    assert!(parts.iter().any(|part| part.contains(" predicate")));
    assert!(parts.iter().any(|part| part.contains(" in (")));
    assert!(parts.iter().any(|part| !part.contains("predicate")));
    assert!(parts.iter().any(|part| part.contains(" whole ")));
    assert!(parts.iter().any(|part| !part.contains(" whole ")));
    let tokens = quote!(#referrer, #context);
    let text = tokens.to_string();
    // The list follows the tag, and has neither `part` nor `cause` in front of an item.
    assert!(text.starts_with("\"type-leak-format-"), "{}", text);
    assert!(
        !text.contains("cause trait") && !text.contains("part type"),
        "{}",
        text
    );
    let read = (|input: parse::ParseStream| -> Result<(Referrer, ContextId)> {
        let referrer = input.parse()?;
        input.parse::<Token![,]>()?;
        Ok((referrer, input.parse()?))
    })
    .parse2(tokens.clone())
    .unwrap();
    assert_eq!(read.0, referrer);
    assert_eq!(read.1, context);
    assert_eq!(common::parts_of(&read.0), parts);
    // Writing it again gives the same tokens.
    assert_eq!(quote!(#{&read.0}, #context).to_string(), text);
    // The copy of the Referrer that was read leaves the same parts as written.
    assert_eq!(
        rewritten(&read.0, context, &item),
        rewritten(&referrer, context, &item)
    );
    // Other tokens may follow it.
    let followed = quote!(#referrer extra tokens);
    let rest = (|input: parse::ParseStream| -> Result<(Referrer, TokenStream)> {
        Ok((input.parse()?, input.parse()?))
    })
    .parse2(followed)
    .unwrap();
    assert_eq!(rest.0, referrer);
    assert_eq!(rest.1.to_string(), "extra tokens");
    let _ = read.0.finish();
    let _ = referrer.finish();
}

#[test]
fn a_part_is_written_only_if_a_type_in_it_has_the_tokens_of_an_entry() {
    // The bound is copied whole, so the copy must not replace the entry `R0` in it.
    let item: ItemTrait = parse_quote!(
        trait Tr<T: RelTrait<R0>> {
            fn f(&self, x: R0);
        }
    );
    let (result, _) = leak_trait(common::std_config(), &item);
    assert_eq!(common::parts_of(&result).len(), 1);
    // Without the entry, no lookup in the bound finds anything: it is no part.
    let alone: ItemTrait = parse_quote!(
        trait Tr<T: RelTrait<R0>> {}
    );
    let (alone, _) = leak_trait(common::std_config(), &alone);
    assert!(common::parts_of(&alone).is_empty());
    // `assume()` of the error removes the entry `R0` too, and so the part.
    assert!(common::parts_of(&result.recovered()).is_empty());
    // A part that is no bound and no type stays.
    let tag = format!("\"type-leak-format-{}\"", Referrer::FORMAT_VERSION);
    let text = format!(
        "{} [unreadable (+ +) 0 whole, type (W<Rel>) 0 whole] (Rel)",
        tag
    );
    let read: Referrer = parse_str(&text).unwrap();
    let read = read
        .assume(|assumption: &Assumption| *assumption == Assumption::Resolves(parse_quote!(Rel)));
    assert_eq!(common::parts_of(&read), ["unreadable (+ +) 0 whole"]);
    // The trait path of an impl and a parenthesized bound are parts while `R0` is an entry, and
    // are read back the same.
    let item: ItemImpl = parse_quote!(
        impl<T: Fn(R0) -> u8> Tr<R0, Rel3> for Holder<T, Rel3> {
            fn f(&self, x: R0) {}
        }
    );
    let mut leaker = Leaker::new();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer();
    let parts = common::parts_of(&referrer);
    assert!(
        parts
            .iter()
            .any(|part| part.starts_with("trait (Fn (R0) -> u8)")),
        "{:?}",
        parts
    );
    assert!(
        parts
            .iter()
            .any(|part| part.starts_with("trait (Tr < R0 , Rel3 >)")),
        "{:?}",
        parts
    );
    let read: Referrer = parse2(referrer.to_token_stream()).unwrap();
    assert_eq!(read, referrer);
    let mut copy = item.clone();
    common::visitor(&read, context, |_, ix, _| parse_quote!(Entry<#ix>))
        .visit_item_impl_mut(&mut copy);
    let expected: ItemImpl = parse_quote!(
        impl<T: Fn(R0) -> u8> Tr<R0, Rel3> for Entry<1usize> {
            fn f(&self, x: Entry<0usize>) {}
        }
    );
    assert_eq!(copy, expected);
    let _ = read.finish();
}

#[test]
fn a_referrer_without_parts_writes_no_list_of_parts() {
    let mut leaker = Leaker::new();
    leaker.intern_struct(&parse_quote!(
        struct S {
            a: Rel,
        }
    ));
    let referrer = leaker.into_referrer().clean();
    assert!(common::parts_of(&referrer).is_empty());
    let tag = format!("\"type-leak-format-{}\"", Referrer::FORMAT_VERSION);
    assert_eq!(
        referrer.to_token_stream().to_string(),
        format!("{} 2 (Rel) declared < > ; ()", tag)
    );
    // Referrers that differ by the parts are not equal.
    let (with, _) = referrer_of(Rules::new(), &elided_and_bare());
    let mut leaker = Leaker::new();
    leaker.intern_trait(&parse_quote!(
        trait Fg {
            fn g(&self, x: ::core::marker::PhantomData<dyn RelTr>);
        }
    ));
    let without = leaker.into_referrer().clean();
    assert!(common::parts_of(&without).is_empty());
    assert_ne!(with, without);
}

#[test]
fn the_parts_are_checked_when_they_are_read() {
    let tag = format!("\"type-leak-format-{}\"", Referrer::FORMAT_VERSION);
    let read = |text: &str| -> std::result::Result<Referrer, String> {
        parse_str::<Referrer>(&format!("{} {}", tag, text)).map_err(|error| error.to_string())
    };
    // What is written is read, and what is read is written the same: a trait and a type in the
    // context 0 (the only one), in a predicate or not, whole, with an anchor or at the self type.
    for (text, parts) in [
        (
            "[trait (RelTr) 0 whole predicate, type (Elided<'_, dyn RelTr>) 0 whole] (Rel)",
            2,
        ),
        ("[type (R1<Y>) 0 whole predicate] (Rel)", 1),
        (
            "[type (R) 0 predicate in (Elided<'_, R>) 0, type (R) 0 in (&R) 0] (Rel)",
            2,
        ),
        ("[type (R) 0 self_type] (Rel)", 1),
    ] {
        let good = read(text).unwrap_or_else(|error| panic!("{}: {}", text, error));
        assert_eq!(common::parts_of(&good).len(), parts, "{}", text);
        let written = good.to_token_stream().to_string();
        let again = parse_str::<Referrer>(&written).unwrap();
        assert_eq!(again, good);
        assert_eq!(again.to_token_stream().to_string(), written);
    }
    let anchored =
        read("[type (R) 0 predicate in (Elided<'_, R>) 0, type (R) 0 in (&R) 0] (Rel)").unwrap();
    let context = common::context_ids(&anchored).into_iter().next().unwrap();
    assert_eq!(
        common::parts_of(&anchored),
        [
            format!(
                "type (R) {} predicate in (Elided < '_ , R >) {}",
                context, context
            ),
            format!("type (R) {} in (& R) {}", context, context)
        ]
    );
    // The tokens of a cause are all of the parentheses; a trailing comma is accepted.
    assert!(read("[trait (RelTr) 0 whole,] (Rel)").is_ok());
    assert!(read("[type (R) 0 whole sig ('a) predicate in (&R) 0] (Rel)").is_ok());
    assert!(read("[] (Rel)").is_ok());
    for (text, message) in [
        // The words `cause` and `part` of the first form of the list are not read any more.
        ("[cause trait (RelTr) 0] (Rel)", "expected parentheses"),
        ("[part type (R) 0] (Rel)", "expected parentheses"),
        ("[what (R) 0] (Rel)", "unknown kind `what`"),
        ("[nope (R) 0] (Rel)", "unknown kind `nope`"),
        // A part is a type, a trait or unreadable syntax, never an expression.
        ("[expr (f::<T>) 0 whole] (Rel)", "unknown kind `expr`"),
        ("[type (R R) 0] (Rel)", "unexpected token in the cause"),
        // The context is an integer, and the words of a part are the known ones.
        ("[type (R)] (Rel)", "expected integer literal"),
        (
            "[type (R) 0 nope] (Rel)",
            "unexpected `nope`: the words of a part are `whole`, `sig (..)`, `predicate`, \
             `self_type` and `in (..)`, each at most once and in this order",
        ),
        ("[type (R) 0 in (&R)] (Rel)", "expected integer literal"),
        (
            "[type (R) 3 whole] (Rel)",
            "the context 3 of a part is not one of the contexts",
        ),
        // A type whose head alone conflicts is no part.
        (
            "[type (R) 0] (Rel)",
            "a part needs `whole`, `sig (..)`, `self_type` or `in (..)`",
        ),
        ("[trait (RelTr) 0 predicate] (Rel)", "a part needs `whole`"),
        // The anchor is a type in parentheses, with its context.
        ("[type (R) 0 in &R 0] (Rel)", "expected parentheses"),
        ("[type (R) 0 in (&R R) 0] (Rel)", "unexpected token"),
    ] {
        let error = read(text).err().unwrap_or_else(|| panic!("read: {}", text));
        assert!(error.contains(message), "{}: {}", text, error);
    }
}

#[test]
fn the_parts_are_deterministic() {
    let make = || {
        let (referrer, context) = referrer_of(Rules::new(), &elided_and_bare());
        (referrer.to_token_stream().to_string(), context)
    };
    assert_eq!(make(), make());
    let again = || {
        let (referrer, _) = referrer_of(common::std_config(), &r1_in_a_bound());
        referrer.to_token_stream().to_string()
    };
    assert_eq!(again(), again());
}

#[test]
fn a_part_with_an_anchor_is_left_as_written_only_inside_a_type_that_matches_it() {
    let tag = format!("\"type-leak-format-{}\"", Referrer::FORMAT_VERSION);
    // Two contexts: 0 has no generics, and the entry `dyn RelTr`; 1 has the generic `T`.
    let read = |anchor_context: usize| -> Referrer {
        parse_str(&format!(
            "{} [type (dyn RelTr) 0 in (::p::Elided<'_, dyn RelTr>) {}] 2 (dyn RelTr) < T > ; ()",
            tag, anchor_context
        ))
        .unwrap()
    };
    let replace = |_: Type, ix: EntryId, _: &Context| -> Type { parse_quote!(Entry<#ix>) };
    let anchor: Type = parse_quote!(::p::Elided<'_, dyn RelTr>);
    let other: Type = parse_quote!(::core::marker::PhantomData<dyn RelTr>);
    // The anchor has the context of the type that is visited: the part is left as written in it,
    // and not in a type that is not the anchor.
    let referrer = read(0);
    let context = common::context_ids(&referrer).into_iter().next().unwrap();
    assert_eq!(
        common::expand(&referrer, context, anchor.clone(), replace),
        anchor.clone()
    );
    let expected: Type = parse_quote!(::core::marker::PhantomData<Entry<0usize>>);
    assert_eq!(
        common::expand(&referrer, context, other.clone(), replace),
        expected
    );
    // The anchor has another context (it names `T`): the type is not it, and `dyn RelTr` is the
    // entry it is everywhere else.
    let referrer = read(1);
    let expected: Type = parse_quote!(::p::Elided<'_, Entry<0usize>>);
    assert_eq!(
        common::expand(&referrer, context, anchor.clone(), replace),
        expected
    );
    // The anchor around a type that is not the part: the other types in it are looked up as usual.
    let referrer: Referrer = parse_str(&format!(
        "{} [type (dyn RelTr) 0 in (::p::Elided<'_, dyn RelTr, Rel>) 0] (dyn RelTr, Rel)",
        tag
    ))
    .unwrap();
    let ty: Type = parse_quote!(::p::Elided<'_, dyn RelTr, Rel>);
    let expected: Type = parse_quote!(::p::Elided<'_, dyn RelTr, Entry<1usize>>);
    assert_eq!(common::expand(&referrer, context, ty, replace), expected);
    // Outside any anchor, the same type in the same context is an entry.
    let ty: Type = parse_quote!(::p::Elided<'_, dyn RelTr, Other>);
    let expected: Type = parse_quote!(::p::Elided<'_, Entry<0usize>, Other>);
    assert_eq!(common::expand(&referrer, context, ty, replace), expected);
}

#[test]
fn an_anchor_in_a_method_with_other_generics_does_not_activate() {
    // `ai` has the conflict of the first method, and its `impl Into<R1<Y>>` is the anchor of a
    // part. The second method has the same tokens in the same place, but `Y` has no bound that
    // names a leaked type there, so `R1<Y>` is another entry (another context) and no conflict.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn m<Y: Clone>(&self, a1: R1<Y>, ai: impl Into<R1<Y>>)
            where
                Y: Fn(R0) -> u8;
            fn n<Y: Clone>(&self, aj: impl Into<R1<Y>>);
        }
    );
    assert_eq!(errors_of(common::std_config(), &item).len(), 1);
    let (referrer, context) = kept_of(common::std_config(), &item);
    // `R0`, `R1<Y>` with the bound of `m`, and `R1<Y>` of `n`.
    assert_eq!(referrer.iter().count(), 3);
    assert_eq!(common::parts_of(&referrer).len(), 1);
    let expected: ItemTrait = parse_quote!(
        trait Tr {
            fn m<Y: Clone>(&self, a1: Entry<1usize>, ai: impl Into<R1<Y>>)
            where
                Y: Fn(Entry<0usize>) -> u8;
            fn n<Y: Clone>(&self, aj: impl Into<Entry<2usize>>);
        }
    );
    assert_eq!(rewritten(&referrer, context, &item), expected);
    let _ = referrer.finish();
}
