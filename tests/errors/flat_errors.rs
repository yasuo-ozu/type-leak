//! The errors are a flat list: a type whose own path conflicts is written as it is, and what is in
//! it is analyzed on its own.
//!
//! A type that cannot be leaked (`MyType<'_, Rel>`) and a path of a value are not copied whole:
//! only the path of the head is written as it is (it is the only path of its error), and the types
//! in its arguments are entries, or have errors of their own, after it. A bound with a relative
//! path, and a type in a predicate, are copied whole (a leaked type in a predicate may be
//! unprovable), the relative paths in them are paths of their error, and the errors in them are
//! listed after it as well. A rule after the analysis drops the errors it accepts and leaves the
//! others where they were, so
//!
//! - the reduced case of `tests/allow/allow_stages.rs` (D): `X: Into<Self::A0>` is an error for
//!   `Into` and, after it, one for `Self::A0`;
//! - every rule that drops the first leaves the second, on a config and on a result alike;
//! - a bound or a type with nothing wrong in its arguments has one error, or one for each of its
//!   heads where it has several (`Vec<Rel<'_>>`);
//! - the arguments of a path of a value are analyzed on their own;
//! - the serialization of an error has no nested errors, and a list of errors is filtered in order,
//!   identical errors included;
//! - `ErrorItem::assumptions`: each relative path that the copy writes as it is, as an
//!   `Assumption::Resolves` of the path without generic arguments, whatever its kind (a path in a
//!   type, the trait of a bound or of a qualified path, a path in a value, the path of a macro).
//!   Only the head of what conflicts is written as it is.

use crate::common;

use common::{
    accepting, allow_every_cause, analyze, analyze_values, assumptions_accepting, s, starts_with,
    AcceptSyntax, Recovered, Rule,
};
use proc_macro2::TokenStream;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::*;

/// The reduced case: the trait of `X: Into<Self::A0>` is relative, so it is written as it is, and
/// `T: ::p::BT1<String>` makes `Self::A0` unprovable in a predicate once `Into` is allowed.
fn reduced() -> ItemTrait {
    parse_quote!(
        trait Tr<T: ::p::BT1<String>> {
            type A0;
            fn m<X>(&self)
            where
                X: Into<Self::A0>;
        }
    )
}

/// The assumptions of the errors as `kind(path)`, those of an error in a list.
fn paths_of(result: &LeakerResult) -> Vec<Vec<String>> {
    result
        .errors()
        .iter()
        .map(|error| error.assumptions.iter().map(common::kinded).collect())
        .collect()
}

/// The assumptions of an error as `kind(path)`.
fn paths_of_error(error: &ErrorItem) -> Vec<String> {
    error.assumptions.iter().map(common::kinded).collect()
}

fn values() -> Leaker<Rules> {
    let mut leaker = Leaker::with_rule(Rules::new());
    leaker.check_values = true;
    leaker.check_bodies = true;
    leaker
}

/// The shape of the errors: `syntax [reason]`, in order.
fn shape(errors: &[ErrorItem]) -> String {
    errors
        .iter()
        .map(|error| format!("{} [{:?}]", s(&error.syntax), error.reason))
        .collect::<Vec<_>>()
        .join(", ")
}

fn into_cause() -> TokenStream {
    quote!(Into<Self::A0>)
}

fn a0_cause() -> TokenStream {
    quote!(Self::A0)
}

#[test]
fn a_bound_written_as_it_is_has_the_error_inside_it_after_it() {
    let result = analyze(&reduced(), Rules::new());
    // `String` is an entry, and the bound is an error for its path `Into`, with the error of
    // `Self::A0` after it.
    assert_eq!(result.errors().len(), 2);
    let (bound, inside) = (&result.errors()[0], &result.errors()[1]);
    assert_eq!(s(&bound.syntax), s(&into_cause()));
    assert_eq!(bound.reason, Reason::NotAType);
    assert_eq!(common::path_texts(bound), ["Into"]);
    // With `Into` allowed the analysis finds `Self::A0` unprovable.
    assert_eq!(s(&inside.syntax), s(&a0_cause()));
    assert_eq!(inside.reason, Reason::BoundCycle);
    // No path: the copy assumes the projection.
    assert_eq!(paths_of_error(inside), ["projection(Self :: A0)"]);
    assert!(!inside.place.in_value && !inside.place.in_default);
    // The same error as the analysis with an absolute `Into` reports in the first place.
    let absolute: ItemTrait = parse_quote!(
        trait Tr<T: ::p::BT1<String>> {
            type A0;
            fn m<X>(&self)
            where
                X: ::core::convert::Into<Self::A0>;
        }
    );
    let direct = analyze(&absolute, Rules::new());
    assert_eq!(direct.errors().len(), 1);
    // (The part that it is about is another one of another Referrer.)
    let same = &direct.errors()[0];
    assert_eq!(s(&same.syntax), s(&inside.syntax));
    assert_eq!(same.reason, inside.reason);
    assert_eq!(same.message, inside.message);
    assert_eq!(
        same.notes.iter().map(|(_, note)| note).collect::<Vec<_>>(),
        inside
            .notes
            .iter()
            .map(|(_, note)| note)
            .collect::<Vec<_>>()
    );
    assert_eq!(same.help_text(), inside.help_text());
    // The Referrer is the one of the absolute bound.
    assert_eq!(
        result.clone().recovered().iter().count(),
        direct.recovered().iter().count()
    );
}

#[test]
fn every_rule_that_drops_the_first_error_leaves_the_second() {
    // The syntax, the path, and the prelude (which has `Into`) drop the bound; the entry `String` is
    // there all the same, and the error left is the one inside the bound.
    let by_cause = analyze(&reduced(), Rules::new()).accept_syntax(&into_cause());
    let by_path = analyze(&reduced(), Rules::new()).allow(starts_with(parse_quote!(Into)));
    let by_prelude = analyze(&reduced(), Rules::new()).allow(Rules::new().prelude());
    for left in [&by_cause, &by_path, &by_prelude] {
        assert_eq!(shape(left.errors()), "Self :: A0 [BoundCycle]");
        assert_eq!(
            paths_of_error(&left.errors()[0]),
            ["projection(Self :: A0)"]
        );
    }
    // A rule that drops nothing leaves both.
    let other = analyze(&reduced(), Rules::new())
        .allow(Rules::new().primitive())
        .allow(Rules::new().std_crates());
    assert_eq!(
        shape(other.errors()),
        "Into < Self :: A0 > [NotAType], Self :: A0 [BoundCycle]"
    );
    // A config gives the same: the rule is applied when the analysis finishes.
    let plain = analyze(&reduced(), Rules::new());
    let config = Rules::new().or_if(accepting(plain.errors(), &into_cause()));
    assert_eq!(
        shape(analyze(&reduced(), config).errors()),
        "Self :: A0 [BoundCycle]"
    );
    // A config that allows `Into` makes it context-free: the analysis finds the same error.
    let config = Rules::new().or_if(starts_with(parse_quote!(Into)));
    assert_eq!(
        shape(analyze(&reduced(), config).errors()),
        "Self :: A0 [BoundCycle]"
    );
    // Allowing the assumption of the error that is left drops it, and nothing else is left.
    let (all, rounds) = allow_every_cause(by_cause.clone());
    assert_eq!(rounds, 1);
    assert!(all.errors().is_empty());
    // A result takes the rules after the trip as before it.
    let trip = parse2::<LeakerResult>(analyze(&reduced(), Rules::new()).to_token_stream()).unwrap();
    assert_eq!(
        shape(trip.allow(Rules::new().prelude()).errors()),
        "Self :: A0 [BoundCycle]"
    );
}

#[test]
fn the_rules_add_up_in_any_order() {
    // What a rule accepts is accepted whatever the other rules did before.
    let result = analyze(&reduced(), Rules::new()).accept_syntax(&a0_cause());
    assert_eq!(shape(result.errors()), "Into < Self :: A0 > [NotAType]");
    let result = result.allow(Rules::new().prelude());
    assert!(result.errors().is_empty());
    let other = analyze(&reduced(), Rules::new())
        .allow(Rules::new().prelude())
        .accept_syntax(&a0_cause());
    assert!(other.errors().is_empty());
    // And in one set, as a config has them.
    let config = Rules::new().prelude().or_if(accepting(
        analyze(&reduced(), Rules::new()).errors(),
        &a0_cause(),
    ));
    assert!(analyze(&reduced(), config).errors().is_empty());
}

#[test]
fn the_place_rules_are_the_same_before_and_after_the_analysis() {
    // The place rules drop the errors of their place at both stages, and what is inside a path of a
    // value is analyzed on its own: `Rel<'_>` in the turbofish has an error of its own.
    let item: ItemTrait = parse_quote!(
        trait Tr<T: ::p::BT1<String>> {
            type A0;
            fn m<X>(&self)
            where
                X: Into<Self::A0>;
            fn d(&self) {
                let _ = inner::f::<Rel<'_>>();
            }
        }
    );
    let base = Rules::new();
    let plain = analyze_values(&item, base.clone());
    // The error of `Self::A0` is a cycle: it is found apart from the others, and comes after them.
    assert_eq!(
        shape(plain.errors()),
        "Into < Self :: A0 > [NotAType], inner :: f :: < Rel < '_ > > [NotAType], \
         Rel < '_ > [ElidedLifetime], Self :: A0 [BoundCycle]"
    );
    assert_eq!(common::path_texts(&plain.errors()[1]), ["inner :: f"]);
    assert_eq!(common::path_texts(&plain.errors()[2]), ["Rel"]);
    for rule in [
        Rule::Assumptions(assumptions_accepting(plain.errors(), &into_cause())),
        Rule::Values,
        Rule::Default,
        Rule::Path(parse_quote!(Into)),
    ] {
        let before = rule.analyze_with(&item, base.clone(), true);
        let after = rule.on_result(analyze_values(&item, base.clone()));
        let both = |result: &LeakerResult| {
            result
                .errors()
                .iter()
                .map(|error| error.to_token_stream().to_string())
                .collect::<Vec<_>>()
        };
        match rule {
            // The config makes `Into` context-free in the analysis, and finds the errors in the
            // order of the analysis, as the result does.
            Rule::Path(_) | Rule::Assumptions(_) => {
                assert_eq!(
                    common::syntax_texts(before.errors()),
                    common::syntax_texts(after.errors()),
                    "path rule"
                )
            }
            _ => assert_eq!(both(&before), both(&after)),
        }
    }
    // `Rules::values()` drops the error in the body, and the bound stays with the error inside it.
    let result = analyze_values(&item, base.clone()).allow(Rules::new().values());
    assert_eq!(
        shape(result.errors()),
        "Into < Self :: A0 > [NotAType], Self :: A0 [BoundCycle]"
    );
    // The path of the value is an error of its own, and `Rel<'_>` in it is another.
    let result = analyze_values(&item, base).accept_syntax(&quote!(inner::f::<Rel<'_>>));
    assert_eq!(
        shape(result.errors()),
        "Into < Self :: A0 > [NotAType], Rel < '_ > [ElidedLifetime], \
         Self :: A0 [BoundCycle]"
    );
}

#[test]
fn a_type_in_the_arguments_of_a_bound_with_nothing_wrong_has_no_error() {
    let item: ItemTrait = parse_quote!(
        trait Tr: Clone {
            fn m<X>(&self)
            where
                X: Rel<u8>;
            fn n<Y: Other>(&self, a: Vec<Rel<'_>>, b: MyType<'_>);
        }
    );
    let config = Rules::new().primitive();
    let result = analyze(&item, config);
    // The supertrait, the bound, the other bound, `Vec` and the `Rel<'_>` inside it, and `MyType`:
    // one path each. The path of a bound is a trait, that of a type is a type.
    assert_eq!(
        common::syntax_texts(result.errors()),
        [
            "Clone",
            "Rel < u8 >",
            "Other",
            "Vec < Rel < '_ > >",
            "Rel < '_ >",
            "MyType < '_ >"
        ]
    );
    assert_eq!(
        paths_of(&result),
        [
            ["resolves(Clone)"],
            ["resolves(Rel)"],
            ["resolves(Other)"],
            ["resolves(Vec)"],
            ["resolves(Rel)"],
            ["resolves(MyType)"],
        ]
    );
    // Dropping them leaves nothing.
    assert_eq!(allow_every_cause(result.clone()).1, 1);
}

#[test]
fn an_error_about_a_self_has_the_path_of_the_type_around_it() {
    // The default of a parameter of a trait that names `Self`: the error has the relative path of
    // the type around it, `Wrap`.
    let item: ItemTrait = parse_quote!(
        trait Tr<T = Wrap<Self>> {}
    );
    let result = analyze(&item, Rules::new());
    assert_eq!(result.errors().len(), 1);
    assert_eq!(common::path_texts(&result.errors()[0]), ["Wrap"]);
    // `Self` where nothing declares it has no meaning: rustc reports it in crate A, and the type
    // around it is written as written with no error, with or without a relative path.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Wrap<Self>));
    });
    assert!(leaker.result().errors().is_empty());
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Self));
        view.visit_type(&parse_quote!(Self::Item));
        view.visit_type(&parse_quote!(::p::W<Self>));
    });
    assert!(leaker.result().errors().is_empty());
}

/// What a visit of types in `enter_generics()` finds: the errors as `cause [reason]` with the
/// relative paths of each, the entries, and the types as the Visitor writes them (each entry as
/// `Entry<n>`).
type Found = (String, Vec<String>, Vec<String>, Vec<String>);

fn found_in<A: Allow>(leaker: Leaker<A>, generics: &Generics, types: &[Type]) -> Found {
    use syn::visit_mut::VisitMut;
    let mut leaker = leaker;
    let (context, ()) = leaker.enter_generics(generics, |view| {
        for ty in types {
            view.visit_type(ty);
        }
    });
    let result = leaker.result();
    let errors = shape(result.errors());
    let paths = result
        .errors()
        .iter()
        .map(|error| common::path_texts(error).join(" "))
        .collect();
    let referrer = result.recovered();
    let entries = common::type_texts(&referrer);
    let mut copy: Vec<Type> = types.to_vec();
    let mut visitor = common::visitor(&referrer, context, |_, ix, _| parse_quote!(Entry<#ix>));
    for ty in &mut copy {
        visitor.visit_type_mut(ty);
    }
    (errors, paths, entries, copy.iter().map(s).collect())
}

/// A `Self` that no scope declares (`enter_generics()`, a `mod` inside an array length) is no error
/// of the Leaker's: rustc reports it. A type with a relative path that names it, or whose generics'
/// bound does, is not an entry: it is written as it is with no error, with the types in it that do
/// not name `Self` leaked. A rule that allows the path changes nothing.
#[test]
fn a_self_without_meaning_is_no_error_and_the_type_around_it_is_written_as_written() {
    // The generics, the types visited in them, and what is found with `Leaker::new()` and with a
    // rule that allows `Wrap`: the errors, the paths of each, the entries and the copy.
    type Row = (
        &'static str,
        Generics,
        Vec<Type>,
        (&'static str, &'static [&'static str]),
        &'static [&'static str],
        &'static [&'static str],
    );
    let rows: Vec<Row> = vec![
        (
            "a relative head around the Self",
            parse_quote!(<T>),
            vec![parse_quote!(Wrap<Self, Rel<T>>)],
            ("", &[]),
            &["Rel < T >"],
            &["Wrap < Self , Entry < 0usize > >"],
        ),
        (
            "Self",
            parse_quote!(<>),
            vec![parse_quote!(Self)],
            ("", &[]),
            &[],
            &["Self"],
        ),
        (
            "Self::Item",
            parse_quote!(<>),
            vec![parse_quote!(Self::Item)],
            ("", &[]),
            &[],
            &["Self :: Item"],
        ),
        (
            "a tuple",
            parse_quote!(<>),
            vec![parse_quote!((Self, u8))],
            ("", &[]),
            &["u8"],
            &["(Self , Entry < 0usize >)"],
        ),
        (
            "an absolute head",
            parse_quote!(<>),
            vec![parse_quote!(::p::W<Self>)],
            ("", &[]),
            &[],
            &[":: p :: W < Self >"],
        ),
        (
            "a bound of the generics that names Self",
            parse_quote!(<T: AsRef<Self>, U>),
            vec![parse_quote!(Wrap<T>), parse_quote!(Other<U>)],
            ("", &[]),
            &["Other < U >"],
            &["Wrap < T >", "Entry < 0usize >"],
        ),
        (
            "a mod inside an array length",
            parse_quote!(<>),
            vec![parse_str("Wrap<[u8; { mod m { pub fn f() -> Self { loop {} } } 3 }]>").unwrap()],
            ("", &[]),
            &["u8"],
            &["Wrap < [Entry < 0usize > ; { mod m { pub fn f () -> Self { loop { } } } 3 }] >"],
        ),
    ];
    for (name, generics, types, (errors, paths), entries, copy) in &rows {
        let allow_wrap = Rules::new().or_if(|assumption: &Assumption, _: Place| {
            assumption
                .path()
                .map_or(false, |path| path.is_ident("Wrap"))
        });
        // The same entries and the same copy with and without the rule, which drops the error.
        let expected: Found = (
            errors.to_string(),
            paths.iter().map(|path| path.to_string()).collect(),
            entries.iter().map(|ty| ty.to_string()).collect(),
            copy.iter().map(|ty| ty.to_string()).collect(),
        );
        let found = found_in(Leaker::new(), generics, types);
        assert_eq!(found, expected, "{}", name);
        let allowed = found_in(Leaker::with_rule(allow_wrap), generics, types);
        assert_eq!(
            allowed,
            (String::new(), Vec::new(), expected.2, expected.3),
            "{} with `Wrap` allowed",
            name
        );
    }
}

/// Where a part is copied whole.
enum Whole {
    Type(Type),
    Predicate(WhereClause),
}

/// A type that cannot be leaked because it names a `Self` without meaning is no error (rustc reports
/// the `Self`), and is written as it is, with the types in it that do not name `Self` leaked as
/// usual. In a predicate it is copied whole, and no entry is left inside; a reference that holds it
/// is not an entry, so its other parts are leaked. The Visitor leaves the type as written, with the
/// entries it has.
#[test]
fn a_type_with_a_self_without_meaning_is_written_as_it_is_with_the_entries_beside_it() {
    use syn::visit_mut::VisitMut;
    // The generics, the part, the entries left, and the copy as the Visitor writes it (`None`: as
    // written).
    type Case = (Generics, Whole, &'static [&'static str], Option<Whole>);
    let cases: Vec<Case> = vec![
        (
            parse_quote!(<'a>),
            Whole::Type(parse_quote!(&'a Rel<Self>)),
            &[],
            None,
        ),
        (
            parse_quote!(<'a, T>),
            Whole::Type(parse_quote!(&'a Wrap<T, Self>)),
            &[],
            None,
        ),
        (
            parse_quote!(<T>),
            Whole::Type(parse_quote!(&'static Rel<Self, T>)),
            &[],
            None,
        ),
        // `Other` and `Wrap` are entries: the reference is no entry, so its parts are leaked.
        (
            parse_quote!(<>),
            Whole::Type(parse_quote!(&'static (Other, Rel<Self, Wrap>))),
            &["Other", "Wrap"],
            Some(Whole::Type(parse_quote!(&'static (
                Entry<0usize>,
                Rel<Self, Entry<1usize>>
            )))),
        ),
        (
            parse_quote!(<>),
            Whole::Predicate(parse_quote!(where Rel<Self>: Sized)),
            &[],
            None,
        ),
        (
            parse_quote!(<T>),
            Whole::Predicate(parse_quote!(where Rel<Self, T>: Sized)),
            &[],
            None,
        ),
        (
            parse_quote!(<>),
            Whole::Predicate(parse_quote!(where Rel<Self, Other<u8>>: Sized)),
            &[],
            None,
        ),
        // Not whole: the types in it that do not name `Self` are leaked.
        (
            parse_quote!(<>),
            Whole::Type(parse_quote!(Rel<Self, Other>)),
            &["Other"],
            Some(Whole::Type(parse_quote!(Rel<Self, Entry<0usize>>))),
        ),
    ];
    for (generics, part, entries, copy) in cases {
        let mut written = match &part {
            Whole::Type(ty) => s(ty),
            Whole::Predicate(predicate) => s(predicate),
        };
        written.insert_str(0, &format!("{} ", s(&generics)));
        let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
        let (context, ()) = leaker.enter_generics(&generics, |view| match &part {
            Whole::Type(ty) => view.visit_type(ty),
            Whole::Predicate(predicate) => view.visit_where_clause(predicate),
        });
        let result = leaker.result();
        // No error: rustc reports the `Self`.
        assert_eq!(shape(result.errors()), "", "{}", written);
        let referrer = result.recovered();
        let found: Vec<String> = common::type_texts(&referrer);
        assert_eq!(found, entries, "{}", written);
        // The Visitor writes the part as it is, and the entries it has.
        let mut visitor = common::visitor(&referrer, context, |_, ix, _| parse_quote!(Entry<#ix>));
        match (part, copy) {
            (Whole::Type(mut ty), copy) => {
                let expected = match copy {
                    Some(Whole::Type(copy)) => copy,
                    _ => ty.clone(),
                };
                visitor.visit_type_mut(&mut ty);
                assert_eq!(ty, expected, "{}", written);
            }
            (Whole::Predicate(mut predicate), _) => {
                let expected = predicate.clone();
                visitor.visit_where_clause_mut(&mut predicate);
                assert_eq!(predicate, expected, "{}", written);
            }
        }
    }
}

#[test]
fn a_type_that_cannot_be_leaked_has_what_is_wrong_inside_it_listed_after_it() {
    // `::p::Tr<Rel<Self::A0>>` is leaked whole, and its entry `Rel<Self::A0>` is unprovable in a
    // predicate beside `T: ::p::BT1<String>`: copied as written, whole, it has `Self::A0` in it,
    // which is unprovable too. The error of the part itself is found as well, once.
    let item: ItemTrait = parse_quote!(
        trait Tr<T: ::p::BT1<String>> {
            type A0;
            fn m<X>(&self)
            where
                X: ::p::Tr<Rel<Self::A0>>;
        }
    );
    let result = analyze(&item, Rules::new());
    assert_eq!(
        shape(result.errors()),
        "Rel < Self :: A0 > [BoundCycle], Self :: A0 [BoundCycle]"
    );
    assert_eq!(common::path_texts(&result.errors()[0]), ["Rel"]);
    // The config that allows `Rel` has the second error and not the first, as the result does
    // after the rule.
    let result_after = result.clone().allow(starts_with(parse_quote!(Rel)));
    assert_eq!(shape(result_after.errors()), "Self :: A0 [BoundCycle]");
    let config = Rules::new().or_if(starts_with(parse_quote!(Rel)));
    assert_eq!(
        shape(analyze(&item, config).errors()),
        "Self :: A0 [BoundCycle]"
    );
}

#[test]
fn the_arguments_of_a_value_path_are_analyzed_on_their_own() {
    // The path of a value is written as it is, and the types in its arguments are analyzed: `Rel<'_>`
    // has an error of its own, and so has `Wrap<..>`, with `Rel2<'_>` in it.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn d(&self) {
                let _ = inner::f::<Rel<'_>, Wrap<Rel2<'_>>>();
            }
        }
    );
    let config = Rules::new();
    let result = analyze_values(&item, config);
    assert_eq!(
        common::syntax_texts(result.errors()),
        [
            "inner :: f :: < Rel < '_ > , Wrap < Rel2 < '_ > > >",
            "Rel < '_ >",
            "Wrap < Rel2 < '_ > >",
            "Rel2 < '_ >"
        ]
    );
    assert_eq!(common::path_texts(&result.errors()[0]), ["inner :: f"]);
    assert!(result.errors()[0].place.in_value);
    assert_eq!(common::path_texts(&result.errors()[1]), ["Rel"]);
    assert_eq!(common::path_texts(&result.errors()[2]), ["Wrap"]);
    assert_eq!(common::path_texts(&result.errors()[3]), ["Rel2"]);
    // The rules drop the errors one by one, each with its own path.
    let result = result.allow(starts_with(parse_quote!(inner)));
    assert_eq!(result.errors().len(), 3);
    let result = result.allow(starts_with(parse_quote!(Rel)));
    assert_eq!(
        common::syntax_texts(result.errors()),
        ["Wrap < Rel2 < '_ > >", "Rel2 < '_ >"]
    );
    let result = result.allow(starts_with(parse_quote!(Wrap)));
    assert_eq!(common::syntax_texts(result.errors()), ["Rel2 < '_ >"]);
    let result = result.allow(starts_with(parse_quote!(Rel2)));
    assert!(result.errors().is_empty());
    // The config that allows the path leaves the types in the arguments: the same errors.
    let config = Rules::new().or_if(starts_with(parse_quote!(inner)));
    assert_eq!(
        shape(analyze_values(&item, config).errors()),
        "Rel < '_ > [ElidedLifetime], Wrap < Rel2 < '_ > > [ElidedLifetime], \
         Rel2 < '_ > [ElidedLifetime]"
    );
}

// ── a const parameter without a slot ────────────────────────────────────────────────────────

/// The item of the design: `N` has an alias for its type, which the Repeater cannot pass.
fn sized() -> Item {
    parse_quote!(
        pub trait Tr<const N: Size> {
            fn f(&self) -> Rel<N, Local>;
            fn g(&self) -> Other;
        }
    )
}

/// What the analysis of an item gives: the shape of the errors, the entries, the copy with every
/// error allowed (`E<ix>` for the entry `ix`) and the number of Repeater impls.
type SlotOutcome = (String, Vec<String>, String, usize);

/// The [`SlotOutcome`] of `item` analyzed by `leaker`.
fn slot_outcome<A: Allow>(mut leaker: Leaker<A>, item: &Item) -> SlotOutcome {
    use syn::visit_mut::VisitMut;
    let top = common::intern_item(&mut leaker, item);
    let result = leaker.result();
    let impls = result.repeater_impls(common::test_projection()).len();
    let referrer = result.clone().recovered();
    let mut copy = item.clone();
    common::visitor(&referrer, top, |_, ix, _| {
        parse_str(&format!("E{}", ix.index())).unwrap()
    })
    .visit_item_mut(&mut copy);
    let entries = common::type_texts(&referrer);
    (shape(result.errors()), entries, s(&copy), impls)
}

/// A type that would be an entry, but whose context has a const without a slot, is written as
/// written, and what is in it is leaked on its own: `Rel` is written, `Local` is an entry. The
/// const has an error of its own, which a rule that allows its type drops.
#[test]
fn a_type_that_uses_a_const_without_a_slot_is_written_as_written() {
    let item = sized();
    let copy: Item = parse_quote!(
        pub trait Tr<const N: Size> {
            fn f(&self) -> Rel<N, E0>;
            fn g(&self) -> E1;
        }
    );
    let entries = ["Local", "Other"];
    let cases: Vec<(&str, SlotOutcome, &str)> = vec![
        (
            "nothing allowed",
            slot_outcome(Leaker::new(), &item),
            "Size [ConstWithoutSlot], Rel < N , Local > [ConstWithoutSlot], Size [ConstWithoutSlot]",
        ),
        (
            "Size allowed",
            slot_outcome(common::leaker_with(&[parse_quote!(Size)]), &item),
            "Rel < N , Local > [ConstWithoutSlot]",
        ),
        (
            "Size and Rel allowed",
            slot_outcome(
                common::leaker_with(&[parse_quote!(Size), parse_quote!(Rel)]),
                &item,
            ),
            "",
        ),
    ];
    for (name, (errors, found, written, impls), expected) in cases {
        assert_eq!(errors, expected, "{}", name);
        assert_eq!(found, entries, "{}", name);
        assert_eq!(written, s(&copy), "{}", name);
        assert_eq!(impls, 2, "{}", name);
    }
}

/// A const without a slot is no error where no type that would be an entry uses it: one that has
/// no path of its own (`[Local; N]`), or whose path the rule allows (`Wrap<N, L1, L2>`), leaves
/// its parts to be entries, and a type that does not use it is an entry as usual.
#[test]
fn a_const_without_a_slot_that_no_entry_needs_is_no_error() {
    let leaker = || common::leaker_with(&[parse_quote!(Size), parse_quote!(Wrap)]);
    let cases: Vec<(Item, Vec<&str>, Item)> = vec![
        (
            parse_quote!(
                pub trait Tr<const N: Size> {
                    fn g(&self) -> Other;
                }
            ),
            vec!["Other"],
            parse_quote!(
                pub trait Tr<const N: Size> {
                    fn g(&self) -> E0;
                }
            ),
        ),
        (
            parse_quote!(
                pub trait Tr<const N: Size> {
                    fn h(&self) -> [Local; N];
                }
            ),
            vec!["Local"],
            parse_quote!(
                pub trait Tr<const N: Size> {
                    fn h(&self) -> [E0; N];
                }
            ),
        ),
        // The graph would take the whole for its two parts: they are the entries instead.
        (
            parse_quote!(
                pub struct S<const N: Size>(Wrap<N, L1, L2>, Wrap<N, L1, L2>);
            ),
            vec!["L1", "L2"],
            parse_quote!(
                pub struct S<const N: Size>(Wrap<N, E0, E1>, Wrap<N, E0, E1>);
            ),
        ),
    ];
    for (item, entries, copy) in cases {
        let (errors, found, written, impls) = slot_outcome(leaker(), &item);
        assert_eq!(errors, "", "{}", s(&item));
        assert_eq!(found, entries, "{}", s(&item));
        assert_eq!(written, s(&copy), "{}", s(&item));
        assert_eq!(impls, entries.len(), "{}", s(&item));
    }
}

/// Each const without a slot has one error, at its type, whatever the number of types that it
/// keeps from being entries: two in one item have two, and so do two methods that declare the same
/// name. A default of the item and its fields share the parameter. A const of a primitive type,
/// written in any of its forms, is no error. (A relative type of a const is an error of its own
/// too, before the others: the copy writes the declaration as it is.)
#[test]
fn each_const_without_a_slot_has_one_error() {
    let cases: Vec<(Item, &str, Vec<&str>)> = vec![
        (
            parse_quote!(
                pub struct S<const N: Size, const M: Size2>(Rel<N>, Rel2<M>, Rel3<N, M>);
            ),
            "Size [ConstWithoutSlot], Size2 [ConstWithoutSlot], Rel < N > [ConstWithoutSlot], \
             Rel2 < M > [ConstWithoutSlot], Rel3 < N , M > [ConstWithoutSlot], \
             Size [ConstWithoutSlot], Size2 [ConstWithoutSlot]",
            vec![],
        ),
        (
            parse_quote!(
                pub trait Tr {
                    fn f<const M: Size>(&self) -> Rel<M>;
                    fn g<const M: Size>(&self) -> Rel<M>;
                }
            ),
            "Size [ConstWithoutSlot], Rel < M > [ConstWithoutSlot], Size [ConstWithoutSlot], \
             Rel < M > [ConstWithoutSlot], Size [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec![],
        ),
        (
            parse_quote!(
                pub struct S<const N: Size, T = Rel<N>>(Rel2<N>, T);
            ),
            "Size [ConstWithoutSlot], Rel2 < N > [ConstWithoutSlot], Rel < N > [ConstWithoutSlot], \
             Size [ConstWithoutSlot]",
            vec![],
        ),
        // The type may be any path, absolute too.
        (
            parse_quote!(
                pub struct S<const N: crate::Size>(Rel<N>, Local);
            ),
            "crate :: Size [ConstWithoutSlot], Rel < N > [ConstWithoutSlot], \
             crate :: Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
        (
            parse_quote!(
                pub struct S<const N: ::other::Size>(Rel<N>, Local);
            ),
            "Rel < N > [ConstWithoutSlot], :: other :: Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
        // A primitive, by any of its paths.
        (
            parse_quote!(
                pub struct S<const N: core::primitive::usize, const B: ::core::primitive::bool>(
                    Rel<N>,
                    Rel2<B>,
                );
            ),
            "",
            vec!["Rel < N >", "Rel2 < B >"],
        ),
    ];
    for (item, errors, entries) in cases {
        let (found, types, _, impls) = slot_outcome(common::leaker_with(&[]), &item);
        assert_eq!(found, errors, "{}", s(&item));
        assert_eq!(types, entries, "{}", s(&item));
        assert_eq!(impls, entries.len(), "{}", s(&item));
    }
}

/// Every kind of item and scope: the const of a struct, an enum, a union, an impl (its self type
/// too), a method and a generic associated type.
#[test]
fn a_const_without_a_slot_in_every_kind_of_item() {
    let cases: Vec<(Item, &str, Vec<&str>)> = vec![
        (
            parse_quote!(
                pub enum E<const N: Size> {
                    A(Rel<N>),
                    B(Local),
                }
            ),
            "Rel < N > [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
        (
            parse_quote!(
                pub union U<const N: Size> {
                    a: ::core::mem::ManuallyDrop<Rel<N>>,
                    b: Local,
                }
            ),
            "Rel < N > [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
        (
            parse_quote!(
                impl<const N: Size> S<N> {
                    pub fn f(&self) -> Rel<N> {
                        todo!()
                    }
                    pub fn g(&self) -> Local {
                        todo!()
                    }
                }
            ),
            "S < N > [ConstWithoutSlot], Rel < N > [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
        (
            parse_quote!(
                pub trait Tr {
                    fn f<const M: Size>(&self) -> (Rel<M>, Local);
                }
            ),
            "Rel < M > [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
        (
            parse_quote!(
                pub trait Tr {
                    type A<const M: Size>: ::core::convert::Into<Rel<M>>;
                    fn f(&self) -> Local;
                }
            ),
            "Rel < M > [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
        // `Self` of a trait names its const.
        (
            parse_quote!(
                pub trait Tr<const N: Size> {
                    fn f(&self) -> Rel<Self>;
                    fn g(&self) -> Local;
                }
            ),
            "Rel < Self > [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec!["Local"],
        ),
    ];
    for (item, errors, entries) in cases {
        let (found, types, _, impls) =
            slot_outcome(common::leaker_with(&[parse_quote!(Size)]), &item);
        // The rule allows `Size`: the analysis of the call drops its error. Without the rule it is
        // there, after the others.
        let expected: Vec<&str> = errors
            .split(", ")
            .filter(|error| !error.starts_with("Size "))
            .collect();
        assert_eq!(found, expected.join(", "), "{}", s(&item));
        assert_eq!(types, entries, "{}", s(&item));
        assert_eq!(impls, entries.len(), "{}", s(&item));
        let (found, _, _, _) = slot_outcome(common::leaker_with(&[]), &item);
        assert_eq!(
            found,
            format!("Size [ConstWithoutSlot], {}", errors),
            "{}",
            s(&item)
        );
    }
}

/// A type that is no entry for its own path stays as written too: an optional entry (`::ext::W`)
/// is written as it is, and a reference, which its parts cannot stand for, is written whole with
/// the relative paths in it. A bare identifier in a type that the const keeps from being an entry
/// is leaked as a type, as under an elided lifetime.
#[test]
fn an_optional_entry_a_reference_and_a_bare_identifier() {
    // The item, the errors after that of the declaration, their paths and the entries.
    type Case<'a> = (Item, &'a str, Vec<Vec<&'a str>>, Vec<&'a str>);
    let cases: Vec<Case> = vec![
        (
            parse_quote!(
                pub struct S<const N: Size>(::ext::W<N>, ::ext::X);
            ),
            "Size [ConstWithoutSlot]",
            vec![vec!["resolves(Size)"]],
            vec![":: ext :: X"],
        ),
        (
            parse_quote!(
                pub struct S<'a, const N: Size>(&'a [Local; N], Local);
            ),
            "& 'a [Local ; N] [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec![vec!["resolves(Local)"], vec!["resolves(Size)"]],
            vec!["Local"],
        ),
        (
            parse_quote!(
                pub struct S<const N: Size>(Rel<N, X>);
            ),
            "Rel < N , X > [ConstWithoutSlot], Size [ConstWithoutSlot]",
            vec![vec!["resolves(Rel)"], vec!["resolves(Size)"]],
            vec!["X"],
        ),
    ];
    for (item, errors, paths, entries) in cases {
        let mut leaker = Leaker::with_rule(common::std_config());
        common::intern_item(&mut leaker, &item);
        let result = leaker.result();
        // The declaration of `N` is an error too: `Size` is relative.
        let mut found = paths_of(&result);
        assert_eq!(found.remove(0), ["resolves(Size)"], "{}", s(&item));
        let shown = shape(&result.errors()[1..]);
        assert_eq!(shown, errors, "{}", s(&item));
        assert_eq!(found, paths, "{}", s(&item));
        let referrer = result.recovered();
        assert_eq!(common::type_texts(&referrer), entries, "{}", s(&item));
    }
}

/// The error of the const has no part and no entry: `allow()` of its type drops it, and so does
/// `ignore()`, with nothing else changed. It is written and read back with the result.
#[test]
fn the_error_of_a_const_without_a_slot_is_allowed_ignored_and_read_back() {
    let mut leaker = Leaker::new();
    common::intern_item(&mut leaker, &sized());
    let result = leaker.result();
    let error = result.errors()[2].clone();
    assert_eq!(error.reason, Reason::ConstWithoutSlot);
    assert_eq!(s(&error.syntax), "Size");
    assert_eq!(
        error.assumptions,
        [Assumption::Resolves(parse_quote!(Size))]
    );
    let others = shape(&result.errors()[..2]);
    // The tokens have no link: no part, no entry.
    let tokens = error.to_token_stream().to_string();
    assert!(
        tokens.ends_with("assumptions [resolves (Size)] }"),
        "{}",
        tokens
    );
    let entries = common::type_texts(&result.clone().recovered());
    for (name, after) in [
        (
            "allow()",
            result.clone().allow(starts_with(parse_quote!(Size))),
        ),
        ("ignore()", result.clone().ignore(&error)),
    ] {
        // The error of the declaration is also about `Size`: `allow()` drops it too.
        let left = match name {
            "allow()" => "Rel < N , Local > [ConstWithoutSlot]".to_string(),
            _ => others.clone(),
        };
        assert_eq!(shape(after.errors()), left, "{}", name);
        assert_eq!(
            common::type_texts(&after.clone().recovered()),
            entries,
            "{}",
            name
        );
    }
    // Read back, the result is the same.
    let read: LeakerResult = parse2(result.to_token_stream()).unwrap();
    assert_eq!(read.errors(), result.errors());
    assert_eq!(
        read.to_token_stream().to_string(),
        result.to_token_stream().to_string()
    );
    assert_eq!(common::type_texts(&read.recovered()), entries);
}

// ── a list of errors, written by hand ───────────────────────────────────────────────────────

/// A result with the errors `errors`, written by hand in the serialization.
fn with_errors(errors: &str) -> LeakerResult {
    let referrer = Leaker::new().result().to_token_stream();
    let mut all = referrer;
    all.extend(quote!(@ [#{errors.parse::<proc_macro2::TokenStream>().unwrap()}]));
    parse2(all).unwrap()
}

/// The error of the syntax `cause`, `BoundCycle`, with the message `m`, the note `(a) "n"` and the
/// help, and no assumption.
fn plain(cause: &str) -> String {
    format!(r#"{{ ( {cause} ) BoundCycle "m" [ ( a ) "n" ] ( h ) "help" }}"#)
}

/// The error of the syntax `cause`, which assumes that a relative path `P` resolves.
fn outer(cause: &str) -> String {
    format!(r#"{{ ( {cause} ) NotAType "o" [] assumptions [ resolves ( P ) ] }}"#)
}

#[test]
fn a_rule_drops_the_errors_it_accepts_and_leaves_the_others_in_order() {
    let (s, t) = (plain("S"), plain("T"));
    // The error with the path `P` goes, the others stay where they were.
    let result = with_errors(&format!(
        "{} {} {} {t} {s}",
        plain("A"),
        outer("O"),
        plain("C")
    ))
    .allow(starts_with(parse_quote!(P)));
    assert_eq!(
        shape(result.errors()),
        "A [BoundCycle], C [BoundCycle], T [BoundCycle], S [BoundCycle]"
    );
    // Errors that are identical are kept both: nothing is merged.
    let result =
        with_errors(&format!("{s} {s} {}", outer("O"))).allow(starts_with(parse_quote!(P)));
    assert_eq!(shape(result.errors()), "S [BoundCycle], S [BoundCycle]");
    let result = with_errors(&format!("{s} {s}")).allow(starts_with(parse_quote!(P)));
    assert_eq!(result.errors().len(), 2);
    // The analysis reports two identical errors side by side: both stay, with a rule that drops
    // nothing and with one that drops something else.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn m(&self, a: Wrap<'_>, b: Wrap<'_>);
        }
    );
    let result = analyze(&item, Rules::new());
    assert_eq!(result.errors().len(), 2);
    assert_eq!(
        common::s(&result.errors()[0]),
        common::s(&result.errors()[1])
    );
    let other = result
        .clone()
        .allow(Rules::new().prelude())
        .accept_syntax(&quote!(Other));
    assert_eq!(other.errors().len(), 2);
}

#[test]
fn a_path_rule_trims_the_paths_it_allows_from_the_errors_that_stay() {
    // An error with several paths stays until every path is allowed, by whatever rules, and keeps
    // those that are not.
    let several = r#"{ ( K ) NotAType "o" [] assumptions [ resolves ( P ) , resolves ( Q ) , resolves ( R ) ] }"#;
    let result = with_errors(several).allow(starts_with(parse_quote!(P)));
    assert_eq!(common::path_texts(&result.errors()[0]), ["Q", "R"]);
    let result = result.allow(starts_with(parse_quote!(R)));
    assert_eq!(common::path_texts(&result.errors()[0]), ["Q"]);
    let result = result.allow(starts_with(parse_quote!(Q)));
    assert!(result.errors().is_empty());
    // In one set, in any order, as a config has them.
    let first = with_errors(several)
        .allow(starts_with(parse_quote!(Q)))
        .allow(starts_with(parse_quote!(P)));
    let second = with_errors(several)
        .allow(starts_with(parse_quote!(P)))
        .allow(starts_with(parse_quote!(Q)));
    assert_eq!(shape(first.errors()), shape(second.errors()));
    assert_eq!(common::path_texts(&first.errors()[0]), ["R"]);
    // A rule on the place drops an error of that place, whatever its assumptions.
    let in_value = r#"{ ( K ) NotAType "o" [] value assumptions [ resolves ( P ) ] }"#;
    let result = with_errors(&format!("{in_value} {}", outer("O"))).allow(Rules::new().values());
    assert_eq!(shape(result.errors()), "O [NotAType]");
}

// ── serialization and reporting ─────────────────────────────────────────────────────────────

#[test]
fn an_error_is_written_with_its_assumptions_and_has_no_nested_errors() {
    let result = analyze(&reduced(), Rules::new());
    let error = &result.errors()[0];
    let tokens = error.to_token_stream().to_string();
    assert!(
        tokens.contains("assumptions [resolves (Into)]"),
        "{}",
        tokens
    );
    assert!(!tokens.contains("nested"), "{}", tokens);
}

// ── the paths of each kind ──────────────────────────────────────────────────────────────────

#[test]
fn the_trait_of_a_bound_and_of_a_trait_object_and_its_arguments_are_paths_to_resolve() {
    let item: ItemStruct = parse_quote!(
        struct S<T: RelTr<Arg>> {
            a: ::p::W<'_, dyn OtherTr<Item = Assoc>>,
            b: T,
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let result = leaker.result();
    // The bound is a predicate, so it is copied whole, `Arg` in it too: it is a path of its error. The
    // trait object is written as it is, and its argument is an entry.
    assert_eq!(
        paths_of(&result),
        [
            vec!["resolves(RelTr)", "resolves(Arg)"],
            vec!["resolves(OtherTr)"]
        ]
    );
    let referrer = result.recovered();
    let entries: Vec<String> = common::type_texts(&referrer);
    assert_eq!(entries, ["Assoc"]);
}

#[test]
fn the_qualified_path_in_the_arguments_of_what_conflicts_is_leaked() {
    let item: ItemStruct = parse_quote!(
        struct S {
            a: Wrap<'_, <Rel as m::Tr<u8>>::X>,
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let result = leaker.result();
    assert_eq!(paths_of(&result), [vec!["resolves(Wrap)"]]);
    let entries: Vec<String> = result
        .recovered()
        .iter()
        .map(|(_, ty, _)| ty.to_token_stream().to_string())
        .collect();
    assert_eq!(entries, ["< Rel as m :: Tr < u8 > > :: X"]);
}

#[test]
fn the_macro_of_a_type_is_no_path_of_the_error() {
    let item: ItemStruct = parse_quote!(
        struct S {
            a: Wrap<'_, m!(u8)>,
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let result = leaker.result();
    // The type macro is a type of its own, leaked whole: no `macro` path (that of a value is one,
    // see `tests/errors/error_items.rs`).
    assert_eq!(paths_of(&result), [vec!["resolves(Wrap)"]]);
}

#[test]
fn a_path_in_a_value_is_an_expression_and_its_arguments_are_leaked() {
    let item: ItemConst = parse_quote!(
        const C: u8 = rel::f::<Arg>(1);
    );
    let mut leaker = values();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_item(&Item::Const(item));
    });
    let result = leaker.result();
    assert_eq!(paths_of(&result), [vec!["resolves(rel :: f)"]]);
    let entries: Vec<String> = result
        .recovered()
        .iter()
        .map(|(_, ty, _)| ty.to_token_stream().to_string())
        .collect();
    // The type of the constant is leaked too.
    assert_eq!(entries, ["Arg", "u8"]);
}
