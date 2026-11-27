//! The errors of the Leaker as data (`ErrorItem`): what each is about (its syntax), why (`Reason`)
//! and what the copy assumes (`Assumption`), how it is written as tokens and read back, and how it
//! is reported.
//!
//! - One test for each `Reason`: an item that triggers it, the reason of the error, and the text
//!   of its syntax. The other kinds of syntax have a test of their own.
//! - `every_error_is_written_and_read_back` is a round trip of every error above: the tokens
//!   that are written again are the same, and so are the fields. `the_serialized_form_is_*` pin
//!   the grammar, and what the parser refuses.
//! - `to_compile_error()`, `emit()`, `From<ErrorItem> for syn::Error`, and the other ways to take
//!   an error as a whole.
//! - The inputs that cannot be leaked on stable Rust, and how the errors for them read (`limits`).
//! - The help of every kind of error (see the section at the end).
//!
//! The errors are reported at the same places after the round trip: see `tests/diagnostic.rs` (a
//! macro that does it, and rustc, with the nightly layout of a `help`, which has its own span) and
//! `tests/crates/spans` (the lines and the columns).

use crate::common;
use crate::common::Clean;

use common::{
    assumptions_accepting, errors_in, run, s, same_syntax, to_syn_error, AcceptSyntax, Recovered,
    Rule,
};
use proc_macro2::TokenStream;
use std::cell::RefCell;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::*;

thread_local! {
    /// The rules that `configured()` adds to the config of a trigger: the config stage of the
    /// tests that compare it with the `assume()` stage. Empty in the thread of any other test.
    static RULES: RefCell<Vec<Rule>> = RefCell::new(Vec::new());
}

/// `config`, with the rules of `with_rules()`.
fn configured<A: Allow>(config: A) -> impl Allow {
    let rules = RULES.with(|rules| rules.borrow().clone());
    (config, move |assumption: &Assumption, place: Place| {
        rules.iter().any(|rule| rule.allow(assumption, place))
    })
}

/// The Leaker of the triggers: `Leaker::with_rule()` of `config` and the rules of `with_rules()`.
fn leaker_from<A: Allow>(config: A) -> Leaker<impl Allow> {
    Leaker::with_rule(configured(config))
}

/// Runs `f` with `rules` added to the config of the triggers.
fn with_rules<R>(rules: &[Rule], f: impl FnOnce() -> R) -> R {
    RULES.with(|set| *set.borrow_mut() = rules.to_vec());
    let result = f();
    RULES.with(|set| set.borrow_mut().clear());
    result
}

fn allowing() -> Leaker<impl Allow> {
    leaker_from(common::p_config())
}

/// An analysis of an item that goes wrong.
type Trigger = fn() -> Referrer;

/// The errors of a trigger.
fn errors(trigger: Trigger) -> Vec<ErrorItem> {
    trigger().errors().to_vec()
}

/// The assumption that `path` resolves.
fn resolves(path: Path) -> Assumption {
    Assumption::Resolves(path)
}

/// Asserts the reason and the text of the syntax.
#[track_caller]
fn assert_item(item: &ErrorItem, reason: Reason, syntax: &str) {
    assert_eq!(item.reason, reason, "{}", item.message);
    assert_eq!(s(&item.syntax), syntax, "{}", item.message);
}

/// The notes of an item, as the text of the tokens they are about and the note.
fn notes_of(item: &ErrorItem) -> Vec<(String, String)> {
    item.notes
        .iter()
        .map(|(at, note)| (at.to_string(), note.clone()))
        .collect()
}

/// The text of the notes of an item.
fn note_texts(item: &ErrorItem) -> Vec<&str> {
    item.notes.iter().map(|(_, note)| note.as_str()).collect()
}

/// The help of an item, as the text of the tokens it is about and the help.
fn help_of(item: &ErrorItem) -> Option<(String, String)> {
    item.help
        .as_ref()
        .map(|(at, help)| (at.to_string(), help.clone()))
}

/// The analysis of a trait with these items. `check_values` reads the values too.
fn trait_referrer(source: &str, check_values: bool) -> Referrer {
    let item: ItemTrait = parse_str(source).unwrap();
    if check_values {
        let mut leaker = Leaker::with_rule(configured(common::std_config()));
        leaker.check_values = true;
        leaker.check_bodies = true;
        run(leaker, |leaker| leaker.intern_trait(&item))
    } else {
        run(leaker_from(common::p_config()), |leaker| {
            leaker.intern_trait(&item)
        })
    }
}

/// The errors that a trait with these items gives. `check_values` reads the values too.
fn trait_errors(source: &str, check_values: bool) -> Vec<ErrorItem> {
    trait_referrer(source, check_values).errors().to_vec()
}

// ── the triggers: an item for each reason ────────────────────────────────────────────────────

/// A trait in a bound and a type with an elided lifetime.
fn not_a_type_and_elided() -> Referrer {
    let item: ItemTrait = parse_quote!(
        trait Tr: Clone {
            fn f(&self, a: MyType<'_>);
        }
    );
    run(leaker_from(Rules::new()), |leaker| {
        leaker.intern_trait(&item)
    })
}

#[test]
fn reason_not_a_type_and_elided_lifetime() {
    let items = errors(not_a_type_and_elided);
    assert_eq!(items.len(), 2);
    assert_item(&items[0], Reason::NotAType, "Clone");
    assert_item(&items[1], Reason::ElidedLifetime, "MyType < '_ >");
    assert_eq!(items[0].message, "use absolute path: 'Clone'");
}

/// Types with a relative path around a `Self` that no scope declares: rustc reports the `Self` in
/// crate A, so the copy writes them as written with no error. Only a type with another fault has
/// one, with the reason of that fault.
fn self_without_meaning() -> Referrer {
    run(leaker_from(common::p_config()), |leaker| {
        leaker.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Rel<Self>));
            view.visit_type(&parse_quote!(Wrap<Self::Item>));
            view.visit_type(&parse_quote!(Self));
            view.visit_type(&parse_quote!(Self::Item));
            view.visit_type(&parse_quote!((Self, u8)));
            view.visit_type(&parse_quote!(::p::W<Self>));
            view.visit_type(&parse_quote!(Other<'_, Self>));
        })
    })
}

#[test]
fn a_self_without_meaning_is_no_error_but_another_fault_beside_it_is() {
    let items = errors(self_without_meaning);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::ElidedLifetime, "Other < '_ , Self >");
    assert_eq!(common::path_texts(&items[0]), ["Other"]);
    // The notes name both faults; the message and the help are about the path.
    assert_eq!(
        notes_of(&items[0]),
        [
            (
                "'_".to_string(),
                "it cannot be leaked as a whole because of `'_`".to_string()
            ),
            (
                "Self".to_string(),
                "it cannot be leaked as a whole because of `Self`".to_string()
            )
        ]
    );
    assert_eq!(items[0].message, "use absolute path: 'Other<'_, Self>'");
    assert_eq!(
        items[0].help_text(),
        Some("write `Other` with an absolute path (e.g. `::my_crate::Other`)")
    );
    // No type is an entry: each is written as written.
    assert_eq!(self_without_meaning().recovered().iter().count(), 0);
}

/// Syntax that the Leaker cannot read in a body, read with `check_values`.
fn unreadable() -> Referrer {
    trait_referrer(
        "trait Tr { fn f(&self) { macro_rules! m { () => {} } ::p::mac!(a b c); } }",
        true,
    )
}

#[test]
fn reason_unreadable() {
    let items = errors(unreadable);
    assert_eq!(items.len(), 2);
    assert_item(
        &items[0],
        Reason::Unreadable,
        "macro_rules ! m { () => { } }",
    );
    assert_item(&items[1], Reason::Unreadable, ":: p :: mac ! (a b c)");
    assert_eq!(
        items[0].message,
        "cannot analyze `macro_rules ! m { () => { } }` in the default body of `f`"
    );
}

/// A bare identifier that may be a const, in a path that names `Self::A`.
fn maybe_const() -> Referrer {
    let item: ItemStruct = parse_quote!(
        struct S {
            a: ::p::W<Self::A, LEN>,
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_struct(&item)
    })
}

#[test]
fn reason_maybe_const() {
    let items = errors(maybe_const);
    assert_eq!(items.len(), 1);
    // The bare identifier is the cause.
    assert_item(&items[0], Reason::UnknownKind, "LEN");
}

/// A lifetime of a method that the copy would leave unconstrained.
fn unconstrained_lifetime() -> Referrer {
    trait_referrer(
        "trait Tr { fn f<'b>(&self, x: Wrap<'b>) -> &'b u8; }",
        false,
    )
}

#[test]
fn reason_unconstrained_lifetime() {
    let items = errors(unconstrained_lifetime);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::UnconstrainedLifetime, "Wrap < 'b >");
    assert!(
        items[0].message.ends_with("(E0195)"),
        "{}",
        items[0].message
    );
    // The note says why.
    assert!(
        items[0].notes[0].1.starts_with("it names `'b`"),
        "{}",
        items[0].notes[0].1
    );
}

/// `Self::A` in an impl of a trait, where the Repeater's impl cannot write it.
fn self_projection() -> Referrer {
    let item: ItemImpl = parse_quote!(
        impl ::p::Tr for u8 {
            type A = u8;
            fn f(&self, x: Wrap<Self::A>) {}
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_impl(&item)
    })
}

#[test]
fn reason_self_projection() {
    let items = errors(self_projection);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::UnknownTrait, "Wrap < Self :: A >");
}

/// `Self` in the default of a parameter of a trait.
fn self_in_default() -> Referrer {
    trait_referrer("trait Tr<T: Default = Wrap<Self>> {}", false)
}

#[test]
fn reason_default_needs_itself() {
    let items = errors(self_in_default);
    assert_eq!(items.len(), 1);
    // The cause is the whole default, the note is at the `Self` in it.
    assert_item(&items[0], Reason::DefaultNeedsItself, "Wrap < Self >");
    assert_eq!(items[0].notes[0].0.to_string(), "Self");
}

/// Analyzes the input of the row `name` of `input_that_rustc_refuses_is_no_error_and_no_entry`.
fn refused<A: Allow>(leaker: &mut Leaker<A>, name: &str) -> ContextId {
    let item = |source: &str| -> Item { parse_str(source).unwrap() };
    let bound: Generics = parse_quote!(<T: ::p::Tr<Self>>);
    match name {
        "E0401 struct" => {
            (leaker.enter_type(&common::ident("S"), &bound, |v| {
                v.enter_impl(&Generics::default(), &parse_quote!(W), None, |v| {
                    v.visit_type(&parse_quote!(Rel<T>))
                });
            }))
            .0
        }
        "E0401 trait" | "E0401 whole" => {
            let nested = match name {
                "E0401 trait" => item("impl ::p::W for X { fn f(&self, x: Rel<T>) {} }"),
                _ => item("impl<'a> ::p::W for X { fn f(&self, x: ::p::W<'a, T, dyn RelTr>) {} }"),
            };
            (leaker.enter_trait(&common::ident("Tr"), &parse_quote!(<T: AsRef<Self>>), |v| {
                v.visit_item(&nested)
            }))
            .0
        }
        "E0401 Self::X" => {
            let generics: Generics = parse_quote!(<T: ::p::Tr<Self::X>>);
            (leaker.enter_impl(&generics, &parse_quote!(S<T>), None, |v| {
                v.enter_impl(&Generics::default(), &parse_quote!(W), None, |v| {
                    v.visit_type(&parse_quote!(Rel<T>))
                });
            }))
            .0
        }
        "E0401 E0411 nested default" => {
            let nested = item("struct D<U = Wrap<T>>(U);");
            leaker.enter_generics(&bound, |v| v.visit_item(&nested)).0
        }
        "E0735 nested" | "E0735 nested bound" | "valid nested" => {
            let nested = match name {
                "E0735 nested" => item("struct D<U = Rel<Self>>(U);"),
                "E0735 nested bound" => {
                    item("struct D<T: ::core::convert::AsRef<Self>, U = Rel2<Self, T>>(T, U);")
                }
                _ => item("struct D<T: ::core::convert::AsRef<Self>, U = Wrap<T>>(T, U);"),
            };
            (leaker.enter_generics(&Generics::default(), |v| v.visit_item(&nested))).0
        }
        "E0735 struct" | "E0735 enum" | "E0735 union" | "lint impl" => {
            let source = match name {
                "E0735 struct" => "struct S<T = Wrap<Self>>(T);",
                "E0735 enum" => "enum E<T: ::core::convert::AsRef<Self> = Wrap<Self>> { A(T) }",
                "E0735 union" => "union U<T: Copy = Wrap<Self>> { a: T }",
                _ => "impl<U = Rel<Self>> ::p::Tr<U> for ::p::W {}",
            };
            common::intern_item(leaker, &item(source))
        }
        "lint method" | "lint method Self" => {
            let (generics, self_ty, default): (Generics, Type, Generics) = match name {
                "lint method" => (bound, parse_quote!(S<T>), parse_quote!(<U = Rel<T>>)),
                _ => (
                    Generics::default(),
                    parse_quote!(::p::W),
                    parse_quote!(<U = Rel<Self>>),
                ),
            };
            (leaker.enter_impl(&generics, &self_ty, None, |v| {
                v.enter_generics(&default, |_| ());
            }))
            .0
        }
        "lint trait method" => {
            (leaker.enter_trait(&common::ident("Tr"), &bound, |v| {
                v.enter_generics(&parse_quote!(<U = Rel<T>>), |_| ());
            }))
            .0
        }
        _ => unreachable!("{}", name),
    }
}

#[test]
fn input_that_rustc_refuses_is_no_error_and_no_entry() {
    // Each input stands for Rust that rustc refuses: E0401 (a nested item uses a generic of the
    // item around), E0411 (a `Self` that no item declares), E0735 (`Self` in the default of a
    // parameter of a struct, an enum or a union), or the lint `invalid_type_param_default`, an
    // error unless allowed (a default of a parameter of a function or an impl). The Leaker gives no
    // error and no panic, makes no entry of the type that names the `Self`, and the copy writes it
    // as written. The last row is valid Rust: its default is an entry.
    let rows: [(&str, &str, &[&str], &str); 15] = [
        (
            "E0401 struct",
            "impl<T: ::p::Tr<Self>> Foo for S<T> { fn m() { impl W { fn f(y: Rel<T>) {} } } }",
            &[],
            "y : Rel < T >",
        ),
        (
            "E0401 trait",
            "trait Tr<T: AsRef<Self>> { fn m() { impl ::p::W for X { fn f(&self, x: Rel<T>) {} } } }",
            &["X"],
            "x : Rel < T >",
        ),
        (
            "E0401 whole",
            "trait Tr<T: AsRef<Self>> { fn m() { \
             impl<'a> ::p::W for X { fn f(&self, x: ::p::W<'a, T, dyn RelTr>) {} } } }",
            &["X"],
            "x : :: p :: W < 'a , T , dyn RelTr >",
        ),
        (
            "E0401 Self::X",
            "impl<T: ::p::Tr<Self::X>> Foo for S<T> { fn m() { impl W { fn f(y: Rel<T>) {} } } }",
            &[],
            "y : Rel < T >",
        ),
        (
            "E0401 E0411 nested default",
            "fn f<T: ::p::Tr<Self>>() { struct D<U = Wrap<T>>(U); }",
            &[],
            "U = Wrap < T >",
        ),
        (
            "E0735 struct",
            "struct S<T = Wrap<Self>>(T);",
            &[],
            "T = Wrap < Self >",
        ),
        (
            "E0735 enum",
            "enum E<T: ::core::convert::AsRef<Self> = Wrap<Self>> { A(T) }",
            &[],
            "= Wrap < Self >",
        ),
        (
            "E0735 union",
            "union U<T: Copy = Wrap<Self>> { a: T }",
            &[],
            "= Wrap < Self >",
        ),
        (
            "E0735 nested",
            "fn f() { struct D<U = Rel<Self>>(U); }",
            &[],
            "U = Rel < Self >",
        ),
        (
            "E0735 nested bound",
            "fn f() { struct D<T: ::core::convert::AsRef<Self>, U = Rel2<Self, T>>(T, U); }",
            &[],
            "U = Rel2 < Self , T >",
        ),
        (
            "lint impl",
            "impl<U = Rel<Self>> ::p::Tr<U> for ::p::W {}",
            &[],
            "U = Rel < Self >",
        ),
        (
            "lint method",
            "impl<T: ::p::Tr<Self>> S<T> { fn f<U = Rel<T>>() {} }",
            &[],
            "U = Rel < T >",
        ),
        (
            "lint method Self",
            "impl ::p::W { fn f<U = Rel<Self>>() {} }",
            &[],
            "U = Rel < Self >",
        ),
        (
            "lint trait method",
            "trait Tr<T: ::p::Tr<Self>> { fn f<U = Rel<T>>(); }",
            &[],
            "U = Rel < T >",
        ),
        (
            "valid nested",
            "fn f() { struct D<T: ::core::convert::AsRef<Self>, U = Wrap<T>>(T, U); }",
            &["Wrap < T >"],
            "U = P < 0usize >",
        ),
    ];
    for (name, copy, entries, written) in rows {
        let mut leaker = leaker_from(common::p_config());
        let context = refused(&mut leaker, name);
        let result = leaker.into_referrer();
        assert!(
            result.errors().is_empty(),
            "{}: {:?}",
            name,
            result.errors()
        );
        let referrer = result.clean();
        let found: Vec<String> = referrer.iter().map(|(_, ty, _)| s(ty)).collect();
        assert_eq!(found, entries, "{}", name);
        let mut copy: Item = parse_str(copy).unwrap();
        common::visitor(&referrer, context, common::placeholder).visit_item_mut(&mut copy);
        assert!(s(&copy).contains(written), "{}: {}", name, s(&copy));
    }
}

/// A type that names the `Self` of a nested struct, with a generic whose bound names it too.
fn nested_self_in_bounds() -> Referrer {
    run(leaker_from(common::p_config()), |leaker| {
        leaker.enter_generics(&Generics::default(), |view| {
            view.visit_item(&parse_quote!(
                struct S<T: ::core::convert::AsRef<Self>>(Rel2<Self, T>);
            ))
        })
    })
}

#[test]
fn a_type_that_names_a_nested_self_and_has_a_bound_that_does_is_an_entry_with_no_error() {
    // The entry is for any type, and the copy passes its own `Self`: the risk is in the
    // limitations of the Leaker, not an error.
    let result = nested_self_in_bounds();
    assert!(result.errors().is_empty());
    let referrer = result.recovered();
    let entries: Vec<(String, Option<SelfRequirement>)> = referrer
        .iter()
        .map(|(_, ty, context)| (s(ty), context.self_ty.clone()))
        .collect();
    assert_eq!(
        entries,
        [("Rel2 < Self , T >".to_string(), Some(SelfRequirement::Any))]
    );
}

/// A leaked type in a predicate whose generic has a leaked bound.
fn unprovable_bound() -> Referrer {
    let item: ItemTrait = parse_quote!(
        trait Tr<T: Fn(Rel)>
        where
            Wrap<T>: Sized,
        {
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_trait(&item)
    })
}

#[test]
fn reason_unprovable_bound() {
    let items = errors(unprovable_bound);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::BoundCycle, "Wrap < T >");
}

/// A type that names `Self` in a predicate of its trait.
fn self_in_trait_predicate() -> Referrer {
    let item: ItemTrait = parse_quote!(
        trait Tr
        where
            Rel<Self>: Sized,
        {
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_trait(&item)
    })
}

#[test]
fn reason_self_in_trait_predicate() {
    let items = errors(self_in_trait_predicate);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::BoundCycle, "Rel < Self >");
}

/// The self type of an impl whose bound names `Self`.
fn self_in_impl_self_type() -> Referrer {
    let item: ItemImpl = parse_quote!(
        impl<T> S<T> where T: AsRef<Option<Self>> {}
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_impl(&item)
    })
}

#[test]
fn reason_self_in_impl_self_type() {
    // The `Self` of the bound has no error of its own (F127): the self type is written as it is.
    let items = errors(self_in_impl_self_type);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::BoundCycle, "S < T >");
    assert_eq!(items[0].assumptions, [resolves(parse_quote!(S))]);
}

/// A required type in the self type of an impl, whose bound names a leaked type, and `Self` in the
/// bound of a method: the copy writes the type as it is, with an error of its own (F127).
fn self_in_impl_with_leaked_bound() -> Referrer {
    let item: ItemImpl = parse_quote!(
        impl<T: Into<R0>> S1<T> {
            fn m<Y: AsRef<Self>>(y: Y) {}
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_impl(&item)
    })
}

#[test]
fn reason_self_in_impl_with_leaked_bound() {
    let items = errors(self_in_impl_with_leaked_bound);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::BoundCycle, "S1 < T >");
    assert_eq!(items[0].assumptions, [resolves(parse_quote!(S1))]);
}

/// `Self` in a predicate of a scope entered with `enter_impl`, whose self type the Leaker does not
/// walk: it cannot write the self type as it is, so the error is about `Self`, and no promise makes
/// that copy compile. It is the one error without an assumption.
fn self_in_entered_impl() -> Referrer {
    let generics: Generics = parse_quote!(<T: Into<R0>>);
    let self_ty: Type = parse_quote!(S1<T>);
    let method: Item = parse_quote!(
        fn m<Y: AsRef<Self>>(y: Y) {}
    );
    let mut leaker = leaker_from(common::p_config());
    leaker.enter_impl(&generics, &self_ty, None, |view| view.visit_item(&method));
    leaker.into_referrer()
}

#[test]
fn reason_self_in_entered_impl_has_no_assumption() {
    let items = errors(self_in_entered_impl);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::BoundCycle, "Self");
    assert!(items[0].assumptions.is_empty());
}

/// A projection of `Self` in a predicate, where a bound of the generics names a leaked type.
fn self_projection_in_a_predicate() -> Referrer {
    let item: ItemTrait = parse_quote!(
        trait Tr<T: ::p::BT1<Rel>> {
            type A0;
            fn m<X>(&self)
            where
                X: ::core::convert::Into<Self::A0>;
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_trait(&item)
    })
}

#[test]
fn reason_self_projection_in_a_predicate() {
    let items = errors(self_projection_in_a_predicate);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::BoundCycle, "Self :: A0");
    // It has no path: the copy assumes the projection.
    assert_eq!(
        items[0].assumptions,
        [Assumption::ProjectionResolves(parse_quote!(Self::A0))]
    );
}

/// A const parameter whose type is an alias, which a type that would be an entry uses.
fn unsupported_const_type() -> Referrer {
    let item: ItemTrait = parse_quote!(
        trait Tr<const N: ::my_crate::Size> {
            fn f(&self) -> Rel<N, Local>;
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_trait(&item)
    })
}

#[test]
fn reason_const_without_slot() {
    let items = errors(unsupported_const_type);
    assert_eq!(items.len(), 2);
    // `Rel` is written as written, the only path of its error; `Local` is an entry.
    assert_item(&items[0], Reason::ConstWithoutSlot, "Rel < N , Local >");
    assert_eq!(items[0].assumptions, [resolves(parse_quote!(Rel))]);
    assert_eq!(
        note_texts(&items[0]),
        ["it cannot be leaked as a whole because of `const N : ::my_crate::Size`"]
    );
    // The error of the parameter is at its type, which is its only path.
    let item = &items[1];
    assert_item(item, Reason::ConstWithoutSlot, ":: my_crate :: Size");
    assert_eq!(item.assumptions, [resolves(parse_quote!(::my_crate::Size))]);
    assert_eq!(
        item.message,
        "the type `::my_crate::Size` of the const parameter `N` is not a primitive type"
    );
    assert_eq!(
        notes_of(item),
        [(
            ":: my_crate :: Size".to_string(),
            "the copy can pass `N` through the Repeater only as a value of a primitive type, \
             which `::my_crate::Size` does not show: a type that uses `N` is written as written, \
             not leaked (`Rel<N, Local>`)"
                .to_string()
        )]
    );
    assert_eq!(
        help_of(item),
        Some((
            ":: my_crate :: Size".to_string(),
            "write the primitive type that `::my_crate::Size` stands for (e.g. `const N: usize`)"
                .to_string()
        ))
    );
    assert!(!item.place.in_value && !item.place.in_default);
    // `Local` is the one entry.
    let referrer = unsupported_const_type().recovered();
    let types: Vec<String> = referrer.iter().map(|(_, ty, _)| s(ty)).collect();
    assert_eq!(types, ["Local"]);
}

/// `impl Trait` in a type.
fn impl_trait() -> Referrer {
    trait_referrer("trait Tr { fn f(&self, a: MyType<impl ::p::Tr>); }", false)
}

#[test]
fn reason_impl_trait() {
    let items = errors(impl_trait);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::ImplTrait, "MyType < impl :: p :: Tr >");
    assert_eq!(common::path_texts(&items[0]), ["MyType"]);
}

/// `_` in a type of a body.
fn inferred() -> Referrer {
    trait_referrer(
        "trait Tr { fn f(&self) { let v: MyType<_> = ::core::default::Default::default(); } }",
        true,
    )
}

#[test]
fn reason_inferred() {
    let items = errors(inferred);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::Inferred, "MyType < _ >");
    assert_eq!(common::path_texts(&items[0]), ["MyType"]);
}

// ── the other kinds of cause ─────────────────────────────────────────────────────────────────

/// A path in a const expression (the default of a const parameter) and a path in a value.
fn values() -> Referrer {
    trait_referrer(
        "trait Tr<const N: usize = SIZE> { fn f(&self) { let _ = inner::N; let _ = Rel::<u8>::f(); } }",
        true,
    )
}

#[test]
fn the_cause_of_a_path_in_a_value_is_a_value() {
    let items = errors(values);
    assert_eq!(items.len(), 3);
    assert_item(&items[0], Reason::NotAType, "SIZE");
    assert_item(&items[1], Reason::NotAType, "inner :: N");
    assert_item(&items[2], Reason::NotAType, "Rel :: < u8 > :: f");
}

/// The path of a macro in a value, and the trait of a qualified path.
fn macros_and_qualified_traits() -> Referrer {
    trait_referrer(
        "trait Tr { fn f(&self) { mac!(1); let _ = <u8 as Rel>::f(); } }",
        true,
    )
}

#[test]
fn the_cause_of_a_macro_is_its_path_and_that_of_a_qualified_trait_is_a_trait() {
    let items = errors(macros_and_qualified_traits);
    assert_eq!(items.len(), 2);
    assert_item(&items[0], Reason::NotAType, "mac !");
    assert_eq!(items[0].assumptions, [resolves(parse_quote!(mac))]);
    assert_item(&items[1], Reason::NotAType, "Rel");
    assert_eq!(items[0].message, "use absolute path: 'mac!'");
}

/// A lifetime that no scope declares, in a type that cannot be leaked (`_` has no meaning in the
/// impl of the Repeater).
fn lifetime() -> Referrer {
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self, x: ::p::W<'a, _>);
        }
    );
    run(leaker_from(common::p_config()), |leaker| {
        leaker.intern_trait(&item)
    })
}

#[test]
fn the_cause_of_a_bound_is_the_trait() {
    let items = trait_errors("trait Tr: MyBound { fn f<T: Other<u8>>(&self); }", false);
    assert_eq!(items.len(), 2);
    assert_item(&items[0], Reason::NotAType, "MyBound");
    assert_item(&items[1], Reason::NotAType, "Other < u8 >");
    assert_eq!(items[1].assumptions, [resolves(parse_quote!(Other))]);
}

// ── the kind of the cause is that of the syntax node which holds the part reported ──────────

/// The errors that a type gives in the generics `<T>`, where `Self` has no meaning.
fn type_errors<A: Allow>(mut leaker: Leaker<A>, ty: Type) -> Vec<ErrorItem> {
    leaker.enter_generics(&parse_quote!(<T>), |view| view.visit_type(&ty));
    leaker.into_referrer().errors().to_vec()
}

/// The note of an item at `at`, if it has one there.
fn note_at<'a>(item: &'a ErrorItem, at: &str) -> Option<&'a str> {
    item.notes
        .iter()
        .find(|(tokens, _)| tokens.to_string() == at)
        .map(|(_, note)| note.as_str())
}

#[test]
fn the_trait_of_a_dyn_type_is_a_trait() {
    // The error is reported at the trait, which is the path of a bound of the `dyn` type: the cause
    // is a trait, not a type. The note is at the `dyn` type as a whole.
    let items = type_errors(allowing(), parse_quote!(::p::W<'_, dyn RelTr>));
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::ElidedLifetime, "RelTr");
    assert_eq!(items[0].assumptions, [resolves(parse_quote!(RelTr))]);
    assert_eq!(
        note_at(&items[0], "dyn RelTr"),
        Some("it cannot be leaked as a whole because of `dyn RelTr`")
    );
    // A method whose lifetime the copy would leave unconstrained (E0195).
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'b>(&self, x: &'b dyn RelTr) -> &'b ();
        }
    );
    let mut leaker = allowing();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::UnconstrainedLifetime, "RelTr");
    assert!(
        items[0].notes[0]
            .1
            .starts_with("the lifetime of the trait object defaults to `'b`"),
        "{}",
        items[0].notes[0].1
    );
}

#[test]
fn the_trait_of_an_impl_type_is_a_trait() {
    let items = type_errors(allowing(), parse_quote!(impl MyTrait));
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::ImplTrait, "MyTrait");
    assert_eq!(
        note_at(&items[0], "impl MyTrait"),
        Some("it cannot be leaked as a whole because of `impl MyTrait`")
    );
}

#[test]
fn a_macro_call_in_an_array_length_is_a_macro() {
    let items = type_errors(allowing(), parse_quote!([u8; two!()]));
    assert_eq!(items.len(), 1);
    // The error is reported at the path, and the syntax writes the call with its `!`.
    assert_item(&items[0], Reason::Unreadable, "two !");
    assert_eq!(items[0].assumptions, [resolves(parse_quote!(two))]);
    assert_eq!(items[0].help.as_ref().unwrap().0.to_string(), "two");
    // A macro that is a type is a type, as a whole.
    let item: ItemTrait = parse_quote!(
        trait Tr: ::p::Sup<::p::m!(Self)> {}
    );
    let mut leaker = allowing();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::BoundCycle, ":: p :: m ! (Self)");
}

#[test]
fn a_type_in_a_turbofish_in_an_array_length_is_a_type() {
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(
                &self,
                x: [u8; {
                    let c = |_: ::p::U| ::p::f::<Big>();
                    3
                }],
            );
        }
    );
    let mut leaker = allowing();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::Unreadable, "Big");
}

#[test]
fn a_relative_type_in_an_absolute_holder_that_cannot_be_leaked_is_a_type() {
    // `Rel` is reported, not the holder `dyn ::p::Tr<Rel>` or the reference to it: the holder is
    // not at fault, and has no cause of its own that depends on the context.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'b>(&self, x: &'b dyn ::p::Tr<Rel>) -> &'b ();
        }
    );
    let mut leaker = allowing();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::UnknownKind, "Rel");
    // A bare identifier among the arguments of a holder that `Self::A` stops from being leaked.
    let mut leaker = allowing();
    leaker.enter_type(&common::ident("S"), &Generics::default(), |view| {
        view.visit_type(&parse_quote!(::l::W<[Self::A], ILEN>))
    });
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::UnknownKind, "ILEN");
    assert_eq!(
        note_at(&items[0], "Self :: A"),
        Some("it cannot be leaked as a whole because of `Self::A`")
    );
}

#[test]
fn the_part_reported_may_be_smaller_than_the_type_that_cannot_be_leaked() {
    // `u8` and `g` depend on the context (`a` is the closure's own name), and the array type cannot
    // be leaked whole because of the closure. The error is reported at the first, `u8`; the other is
    // a note.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(
                &self,
                x: [u8; {
                    let c = |a: u8| g(a);
                    3
                }],
            );
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::Unreadable, "u8");
    assert_eq!(
        note_at(&items[0], "g"),
        Some("`g` also depends on the type context")
    );
    // Where `u8` is allowed, `g` is the first. A closure cannot be written in the impl of the
    // Repeater, so it is an error naming the closure, and the array type is no entry.
    let mut leaker = allowing();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::Unreadable, "g");
    assert_eq!(note_at(&items[0], "g"), None);
    assert_eq!(items[0].message, "use absolute path: 'g'");
    assert_eq!(
        note_texts(&items[0]),
        ["it cannot be leaked as a whole because of `| a : u8 | g (a)`"]
    );
    // Without the closure the array type is an entry.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(
                &self,
                x: [u8; {
                    let c = 3;
                    g(c)
                }],
            );
        }
    );
    let mut leaker = allowing();
    leaker.intern_trait(&item);
    assert_eq!(leaker.into_referrer().clean().iter().count(), 1);
}

#[test]
fn a_bound_with_a_binder_is_unreadable() {
    // No node of the syntax is the bound as a whole: a path is the trait without the binder.
    let item: ItemTrait = parse_quote!(
        trait Tr<F>
        where
            F: for<'a> Fn(&'a u8),
        {
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::NotAType, "for < 'a > Fn (& 'a u8)");
}

#[test]
fn a_bound_in_parentheses_is_unreadable() {
    let item: ItemTrait = parse_quote!(
        trait Tr: (Clone) {}
    );
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let items = result.errors();
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::NotAType, "(Clone)");
}

#[test]
fn a_lifetime_is_a_lifetime() {
    // `'a` is not declared by any scope: the error is reported at it, as it always was.
    let items = errors(lifetime);
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::Inferred, "'a");
    assert_eq!(items[0].assumptions, [Assumption::SameTokens(quote!('a))]);
}

#[test]
fn the_path_of_a_qualified_type_is_unreadable() {
    // `Tr<u8>::X` is the trait with the name that follows the `>`: a path that is no node, and not
    // a type (`syn` has the `qself` and the path apart).
    let leak = |ty: Type| {
        let mut leaker = Leaker::new();
        leaker.enter_impl(&Generics::default(), &parse_quote!(B), None, |view| {
            view.visit_type(&ty)
        });
        leaker.into_referrer().errors().to_vec()
    };
    let items = leak(parse_quote!(<Self::A as super::Tr<u8>>::X));
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::UnknownTrait, "super :: Tr < u8 > :: X");
    // `Self::A` cannot be leaked, so the type cannot be leaked as a whole, and its trait is
    // relative. `u8` in the arguments of the trait is leaked alone: the notes do not name it.
    assert_eq!(
        items[0].message,
        "write `<Self as SomeTrait>::A` instead of `Self::A` in `<Self::A as super::Tr<u8>>::X`: \
         the copy cannot tell which trait `A` comes from"
    );
    assert_eq!(
        note_at(&items[0], "Self :: A"),
        Some("it cannot be leaked as a whole because of `Self::A`")
    );
    // The type around it is written as it is, `Rel` with it, and what it holds has an error of its
    // own (`Tr`, with `Self::A`).
    let items = leak(parse_quote!(Rel<<Self::A as Tr<u8>>::X>));
    assert_eq!(items.len(), 2);
    assert_eq!(
        items[0].message,
        "write `<Self as SomeTrait>::A` instead of `Self::A` in `Rel<<Self::A as Tr<u8>>::X>`: \
         the copy cannot tell which trait `A` comes from"
    );
    assert_eq!(
        items[1].message,
        "write `<Self as SomeTrait>::A` instead of `Self::A` in `<Self::A as Tr<u8>>::X`: the copy \
         cannot tell which trait `A` comes from"
    );
    for item in &items {
        assert_eq!(item.reason, Reason::UnknownTrait);
        assert_eq!(
            note_at(item, "Self :: A"),
            Some("it cannot be leaked as a whole because of `Self::A`")
        );
    }
    let items = type_errors(allowing(), parse_quote!(<T as RelTrait<'_>>::Ty));
    assert_eq!(items.len(), 1);
    assert_item(&items[0], Reason::ElidedLifetime, "RelTrait < '_ > :: Ty");
}

// ── the serialized form ──────────────────────────────────────────────────────────────────────

/// Every error above, by the name of the trigger, and the errors of the other kinds of cause.
fn every_trigger() -> Vec<(&'static str, Trigger)> {
    vec![
        ("not_a_type_and_elided", not_a_type_and_elided),
        ("self_without_meaning", self_without_meaning),
        ("unreadable", unreadable),
        ("maybe_const", maybe_const),
        ("unconstrained_lifetime", unconstrained_lifetime),
        ("self_projection", self_projection),
        ("self_in_default", self_in_default),
        ("unprovable_bound", unprovable_bound),
        ("self_in_trait_predicate", self_in_trait_predicate),
        ("self_in_impl_self_type", self_in_impl_self_type),
        (
            "self_in_impl_with_leaked_bound",
            self_in_impl_with_leaked_bound,
        ),
        (
            "self_projection_in_a_predicate",
            self_projection_in_a_predicate,
        ),
        ("unsupported_const_type", unsupported_const_type),
        ("impl_trait", impl_trait),
        ("inferred", inferred),
        ("values", values),
        ("macros", macros_and_qualified_traits),
        ("lifetime", lifetime),
    ]
}

/// The errors of every trigger.
fn every_error() -> Vec<(&'static str, Vec<ErrorItem>)> {
    every_trigger()
        .into_iter()
        .map(|(name, trigger)| (name, errors(trigger)))
        .collect()
}

/// Reads the items that were written one after the other.
fn read_all(tokens: proc_macro2::TokenStream) -> Result<Vec<ErrorItem>> {
    use syn::parse::Parser;
    (|input: parse::ParseStream| -> Result<Vec<ErrorItem>> {
        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }
        Ok(items)
    })
    .parse2(tokens)
}

#[test]
fn the_triggers_have_every_reason_and_every_assumption() {
    let items: Vec<ErrorItem> = every_error()
        .into_iter()
        .flat_map(|(_, items)| items)
        .collect();
    for reason in [
        Reason::NotAType,
        Reason::ElidedLifetime,
        Reason::ImplTrait,
        Reason::Inferred,
        Reason::UnknownTrait,
        Reason::UnconstrainedLifetime,
        Reason::UnknownKind,
        Reason::BoundCycle,
        Reason::DefaultNeedsItself,
        Reason::ConstWithoutSlot,
        Reason::Unreadable,
    ] {
        assert!(
            items.iter().any(|item| item.reason == reason),
            "{:?}",
            reason
        );
    }
    // Each assumption that the Leaker gives. No error of an item analyzed whole has none (F127).
    for expected in ["resolves", "projection", "tokens"] {
        assert!(
            items.iter().any(|item| item
                .assumptions
                .iter()
                .any(|a| common::assumption_kind(a) == expected)),
            "{}",
            expected
        );
    }
    assert!(items.iter().all(|item| !item.assumptions.is_empty()));
}

#[test]
fn every_error_is_written_and_read_back() {
    for (name, items) in every_error() {
        assert!(!items.is_empty(), "{}", name);
        for item in &items {
            let tokens = item.to_token_stream();
            let read: ErrorItem =
                parse2(tokens.clone()).unwrap_or_else(|e| panic!("{}: {}: {}", name, tokens, e));
            // The tokens that are written again are the same, and so are the fields.
            assert_eq!(
                read.to_token_stream().to_string(),
                tokens.to_string(),
                "{}",
                name
            );
            assert_eq!(read, *item, "{}", name);
        }
        // Several items follow one another, and are read in a loop.
        let all: proc_macro2::TokenStream = items.iter().map(ToTokens::to_token_stream).collect();
        let read = read_all(all.clone()).unwrap();
        assert_eq!(read.len(), items.len(), "{}", name);
        assert_eq!(read, items, "{}", name);
        let again: proc_macro2::TokenStream = read.iter().map(ToTokens::to_token_stream).collect();
        assert_eq!(again.to_string(), all.to_string(), "{}", name);
    }
}

#[test]
fn the_serialized_form_is_one_brace_group_for_each_item() {
    let items = errors(not_a_type_and_elided);
    // The tokens of the syntax, of the notes and of the help are written as they are, the message,
    // the notes and the help as string literals. The assumptions come last.
    assert_eq!(
        items[1].to_token_stream().to_string(),
        "{ (MyType < '_ >) ElidedLifetime \"use absolute path: 'MyType<'_>'\" \
         [('_) \"it cannot be leaked as a whole because of `'_`\"] \
         (MyType) \"write `MyType` with an absolute path (e.g. `::my_crate::MyType`)\" assumptions [resolves (MyType)] }"
    );
    // A serialization is not a report: it is no `compile_error!`.
    let all: proc_macro2::TokenStream = items.iter().map(ToTokens::to_token_stream).collect();
    assert!(!all.to_string().contains("compile_error"));
    assert_eq!(all.into_iter().count(), items.len());
}

/// Parses a hand-written item.
fn parse_item(source: &str) -> Result<ErrorItem> {
    parse_str(source)
}

#[test]
fn the_help_is_optional_and_so_are_the_notes() {
    let item = parse_item(r#"{ ( A ) NotAType "m" [] }"#).unwrap();
    assert_item(&item, Reason::NotAType, "A");
    assert!(item.notes.is_empty() && item.help.is_none());
    let item =
        parse_item(r#"{ ( A ) NotAType "m" [ ( B ) "why" , ( C D ) "also" , ] ( E ) "do" }"#)
            .unwrap();
    assert_eq!(
        notes_of(&item),
        [
            ("B".to_string(), "why".to_string()),
            ("C D".to_string(), "also".to_string())
        ]
    );
    assert_eq!(help_of(&item), Some(("E".to_string(), "do".to_string())));
    // And the items follow one another.
    let two = read_all(
        r#"{ ( A ) NotAType "m" [] } { ( B ) Unreadable "n" [] ( B ) "h" }"#
            .parse()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(two.len(), 2);
    assert_item(&two[1], Reason::Unreadable, "B");
}

#[test]
fn the_place_and_the_assumptions_follow_the_help_and_are_written_only_if_set() {
    // Neither is written for an error that has no place and no assumption.
    let plain = parse_item(r#"{ ( A ) NotAType "m" [] ( B ) "h" }"#).unwrap();
    assert!(!plain.place.in_value && !plain.place.in_default && plain.assumptions.is_empty());
    assert_eq!(
        plain.to_token_stream().to_string(),
        r#"{ (A) NotAType "m" [] (B) "h" }"#
    );
    // After the help, or after the notes if there is none, in this order.
    let placed = parse_item(
        r#"{ ( A ) NotAType "m" [] ( B ) "h" value default assumptions [ resolves ( a :: b ) , resolves ( :: c ) , is_type ( N ) , projection ( Self :: A ) , tokens ( use x :: * ; ) ] }"#,
    )
    .unwrap();
    assert!(placed.place.in_value && placed.place.in_default);
    let kinded: Vec<String> = placed.assumptions.iter().map(common::kinded).collect();
    assert_eq!(
        kinded,
        [
            "resolves(a :: b)",
            "resolves(:: c)",
            "is_type(N)",
            "projection(Self :: A)",
            "tokens(use x :: * ;)"
        ]
    );
    assert_eq!(
        placed.to_token_stream().to_string(),
        r#"{ (A) NotAType "m" [] (B) "h" value default assumptions [resolves (a :: b) , resolves (:: c) , is_type (N) , projection (Self :: A) , tokens (use x :: * ;)] }"#
    );
    let only_default = parse_item(r#"{ ( A ) NotAType "m" [] default }"#).unwrap();
    assert!(
        !only_default.place.in_value
            && only_default.place.in_default
            && only_default.help.is_none()
    );
    assert_eq!(
        only_default.to_token_stream().to_string(),
        r#"{ (A) NotAType "m" [] default }"#
    );
    // No assumptions are the same as none, in any order of the words.
    let empty = parse_item(r#"{ ( A ) NotAType "m" [] assumptions [] default value }"#).unwrap();
    assert!(empty.place.in_value && empty.place.in_default && empty.assumptions.is_empty());
    assert_eq!(
        empty.to_token_stream().to_string(),
        r#"{ (A) NotAType "m" [] value default }"#
    );
}

#[test]
fn the_syntax_and_every_assumption_are_read_whole() {
    let read = |syntax: &str| parse_item(&format!(r#"{{ ( {} ) NotAType "m" [] }}"#, syntax));
    // Any tokens, groups included.
    for (syntax, written) in [
        ("dyn A + B", "dyn A + B"),
        ("Fn(u8) -> u8", "Fn (u8) -> u8"),
        ("a :: mac !", "a :: mac !"),
        ("'a", "'a"),
        ("| a : u8 | a", "| a : u8 | a"),
        ("any [ tokens ] { ( here ) } ;", "any [tokens] { (here) } ;"),
    ] {
        let item = read(syntax).unwrap();
        assert_item(&item, Reason::NotAType, written);
        // Written again, it is read the same.
        let again: ErrorItem = parse2(item.to_token_stream()).unwrap();
        assert_eq!(again, item);
    }
    let read = |assumption: &str| -> Result<Assumption> {
        let item = parse_item(&format!(
            r#"{{ ( A ) NotAType "m" [] assumptions [ {} ] }}"#,
            assumption
        ))?;
        assert_eq!(item.assumptions.len(), 1);
        Ok(item.assumptions[0].clone())
    };
    assert_eq!(
        read("resolves ( :: a :: B )").unwrap(),
        Assumption::Resolves(parse_quote!(::a::B))
    );
    assert_eq!(
        read("is_type ( LEN )").unwrap(),
        Assumption::IsType(parse_quote!(LEN))
    );
    assert_eq!(
        read("projection ( < u8 as Tr < A > > :: X )").unwrap(),
        Assumption::ProjectionResolves(parse_quote!(<u8 as Tr<A>>::X))
    );
    assert_eq!(
        read("tokens ( any [ tokens ] , here )").unwrap(),
        Assumption::SameTokens(quote!(any[tokens], here))
    );
}

/// The names of the reasons of format 16, which format 17 replaced by what keeps a part from being
/// interned, are no reasons: an error of an older macro is refused. So are the kind of the syntax
/// and the paths of an older error.
#[test]
fn the_names_of_the_old_reasons_are_refused() {
    for name in [
        "RelativePath",
        "MaybeConst",
        "SelfProjection",
        "UnnameableSelf",
        "SelfInDefault",
        "NestedSelfInBounds",
        "UnprovableBound",
        "SelfInTraitPredicate",
        "SelfInImplSelfType",
        "UnsupportedConstType",
        "SelfWithoutMeaning",
    ] {
        let source = format!(r#"{{ ( A ) {} "m" [] }}"#, name);
        let error = parse_item(&source).unwrap_err().to_string();
        assert_eq!(error, format!("unknown reason `{}`", name));
    }
    // An error about an entry (`entry N`) is no more.
    let error = parse_item(r#"{ ( A ) NotAType "m" [] entry 0 }"#).unwrap_err();
    assert_eq!(error.to_string(), "unknown field `entry`");
    // The kind of the syntax, and the paths with their kinds.
    assert!(parse_item(r#"{ type ( A ) NotAType "m" [] }"#).is_err());
    let error = parse_item(r#"{ ( A ) NotAType "m" [] paths [ type ( a ) ] }"#).unwrap_err();
    assert_eq!(error.to_string(), "unknown field `paths`");
    let error = parse_item(r#"{ ( A ) NotAType "m" [] assumptions [ type ( a ) ] }"#).unwrap_err();
    assert_eq!(error.to_string(), "unknown assumption `type`");
}

#[test]
fn a_malformed_item_is_refused() {
    // The source, and a part of the message where the error says what is wrong.
    let refused: &[(&str, Option<&str>)] = &[
        // An unknown reason or field.
        (
            r#"{ ( A ) Nonsense "m" [] }"#,
            Some("unknown reason `Nonsense`"),
        ),
        (
            r#"{ ( A ) NotAType "m" [] values }"#,
            Some("unknown field `values`"),
        ),
        // Something after the help, a message that is no string, no group around the item.
        (r#"{ ( A ) NotAType "m" [] ( B ) "h" "x" }"#, None),
        (r#"{ ( A ) NotAType m [] }"#, None),
        (r#"( A ) NotAType "m" []"#, None),
        // An assumption that is not the whole content of its group, a path with arguments, no path,
        // an unknown word, no word.
        (
            r#"{ ( A ) NotAType "m" [] assumptions [ resolves ( a b ) ] }"#,
            Some("unexpected token in the assumption"),
        ),
        (
            r#"{ ( A ) NotAType "m" [] assumptions [ resolves ( a < b > ) ] }"#,
            Some("expected a path without arguments"),
        ),
        (
            r#"{ ( A ) NotAType "m" [] assumptions [ is_type ( a < b > ) ] }"#,
            Some("expected a path without arguments"),
        ),
        (
            r#"{ ( A ) NotAType "m" [] assumptions [ resolves ( & a ) ] }"#,
            None,
        ),
        (
            r#"{ ( A ) NotAType "m" [] assumptions [ projection ( A B ) ] }"#,
            None,
        ),
        (
            r#"{ ( A ) NotAType "m" [] assumptions [ path ( a ) ] }"#,
            Some("unknown assumption `path`"),
        ),
        (r#"{ ( A ) NotAType "m" [] assumptions [ a ] }"#, None),
        (r#"{ ( A ) NotAType "m" [] assumptions a }"#, None),
    ];
    for (source, message) in refused {
        let error = parse_item(source).expect_err(source);
        if let Some(message) = message {
            assert!(error.to_string().contains(message), "{}: {}", source, error);
        }
    }
    // Each assumption is read.
    for source in [
        r#"{ ( A ) NotAType "m" [] assumptions [ resolves ( a ) ] }"#,
        r#"{ ( A ) NotAType "m" [] assumptions [ is_type ( a ) ] }"#,
        r#"{ ( A ) NotAType "m" [] assumptions [ projection ( Self :: A ) ] }"#,
        r#"{ ( A ) NotAType "m" [] assumptions [ tokens ( a b ; ) ] }"#,
    ] {
        assert!(parse_item(source).is_ok(), "{}", source);
    }
}

// ── the report ───────────────────────────────────────────────────────────────────────────────

#[test]
fn an_item_has_a_message_notes_and_help_and_is_an_error() {
    let items = errors(not_a_type_and_elided);
    let item = &items[1];
    assert_eq!(item.to_string(), item.message);
    assert_eq!(
        item.notes.first().map(|(_, n)| n.as_str()),
        Some("it cannot be leaked as a whole because of `'_`")
    );
    assert_eq!(
        item.help_text(),
        Some("write `MyType` with an absolute path (e.g. `::my_crate::MyType`)")
    );
    // It is a `std::error::Error` (its `syn::Error`: `a_help_is_rendered_after_the_notes`).
    let error: Box<dyn std::error::Error> = Box::new(item.clone());
    assert_eq!(error.to_string(), item.message);
}

/// `to_compile_error()` is the error of `syn`, and it is pure; `emit()` is the same outside a proc
/// macro, on every toolchain (inside one, nightly's `emit()` reports a `Diagnostic` instead:
/// `tests/diagnostic.rs`).
#[test]
fn to_compile_error_is_the_error_of_syn_and_emit_is_the_same_outside_a_macro() {
    let items = errors(not_a_type_and_elided);
    for item in &items {
        let tokens = item.to_compile_error();
        let expected = syn::Error::from(item.clone()).to_compile_error();
        assert_eq!(tokens.to_string(), expected.to_string());
        assert!(tokens.to_string().contains("compile_error"));
        assert!(
            tokens.to_string().contains(item.help_text().unwrap()),
            "{}",
            tokens
        );
        assert_eq!(item.to_compile_error().to_string(), tokens.to_string());
        assert_eq!(item.emit().to_string(), tokens.to_string());
    }
}

#[test]
fn the_span_of_an_item_is_that_of_its_syntax() {
    let items = errors(not_a_type_and_elided);
    for item in &items {
        // Outside a proc macro the spans are all the call site: they are equal.
        assert_eq!(
            format!("{:?}", item.span()),
            format!(
                "{:?}",
                item.syntax.clone().into_iter().next().unwrap().span()
            )
        );
    }
}

// ── accepting the assumptions ────────────────────────────────────────────────────────────────

/// The messages of the errors, for a failure to say what is left.
fn messages(items: &[ErrorItem]) -> Vec<&str> {
    items.iter().map(|item| item.message.as_str()).collect()
}

/// The Referrer of a trigger after `assume()` of the assumptions of the errors of this syntax.
fn allowing_causes(trigger: Trigger, syntax: &[TokenStream]) -> Referrer {
    let mut result = trigger();
    for syntax in syntax {
        result = result.accept_syntax(syntax);
    }
    result
}

/// The syntax of the errors, each once.
fn syntax_of(errors: &[ErrorItem]) -> Vec<TokenStream> {
    let mut found: Vec<TokenStream> = Vec::new();
    for error in errors {
        if !found.iter().any(|known| same_syntax(known, &error.syntax)) {
            found.push(error.syntax.clone());
        }
    }
    found
}

/// Asserts that two Referrers are the same, as values and as tokens.
#[track_caller]
fn assert_same_referrer(recovered: &Referrer, allowed: &Referrer, what: &str) {
    assert_eq!(recovered, allowed, "{}", what);
    assert_eq!(
        recovered.to_token_stream().to_string(),
        allowed.to_token_stream().to_string(),
        "{}",
        what
    );
}

#[test]
fn assuming_the_assumptions_of_every_trigger_leaves_the_referrer_of_the_analysis() {
    for (name, trigger) in every_trigger() {
        let result = trigger();
        let items = result.errors().to_vec();
        let causes = syntax_of(&items);
        assert!(!causes.is_empty(), "{}", name);
        // The recovered Referrer is one like any other: it round-trips.
        let referrer = result.recovered();
        let parsed: Referrer = parse2(referrer.to_token_stream()).unwrap();
        assert_eq!(parsed, referrer, "{}", name);
        // Each syntax is needed: without it, its errors, and only they, are reported.
        for cause in &causes {
            let others: Vec<TokenStream> = causes
                .iter()
                .filter(|c| !same_syntax(*c, cause))
                .cloned()
                .collect();
            let result = allowing_causes(trigger, &others);
            let expected: Vec<&str> = items
                .iter()
                .filter(|item| same_syntax(&item.syntax, cause))
                .map(|item| item.message.as_str())
                .collect();
            assert_eq!(
                messages(result.errors()),
                expected,
                "{}: {}",
                name,
                s(cause)
            );
        }
    }
}

// ── the same rules before and after the analysis ────────────────────────────────────────────

/// The errors of a Referrer, as the tokens that serialize them.
fn serialized(result: &Referrer) -> Vec<String> {
    result
        .errors()
        .iter()
        .map(|error| error.to_token_stream().to_string())
        .collect()
}

/// Asserts that the rules give the same errors and the same entries given to the config of a
/// trigger and given to `assume()` of its Referrer. The Referrer of the config may have fewer parts: a rule that
/// allows a path (or a place) makes the analysis write it as it is without a conflict, where the
/// result found the conflict, dropped its error and kept the part.
#[track_caller]
fn assert_stages_agree(name: &str, trigger: Trigger, rules: &[Rule]) -> usize {
    let before = with_rules(rules, trigger);
    let mut after = trigger();
    let dropped = after.errors().len();
    for rule in rules {
        after = rule.on_referrer(after);
    }
    let dropped = dropped - after.errors().len();
    assert_eq!(serialized(&before), serialized(&after), "{}", name);
    let (before, after) = (before.recovered(), after.recovered());
    let entries = |referrer: &Referrer| -> Vec<String> { common::type_texts(referrer) };
    assert_eq!(entries(&before), entries(&after), "{}", name);
    let length = |referrer: &Referrer| referrer.to_token_stream().to_string().len();
    assert!(length(&before) <= length(&after), "{}", name);
    dropped
}

#[test]
fn the_assumption_value_and_default_rules_give_the_same_errors_before_and_after_the_analysis() {
    let (mut by_cause, mut by_value, mut by_default) = (0, 0, 0);
    for (name, trigger) in every_trigger() {
        // An error that assumes paths resolve is accepted by them, which are path rules in the
        // config too: `assume()` drops the error, and the config may find other errors
        // (`tests/allow/allow_stages.rs`). The other assumptions (a projection, tokens) are the
        // same rule at both stages: the analysis asks none of them.
        let errors = trigger().errors().to_vec();
        let paths_only = |error: &ErrorItem| {
            error
                .assumptions
                .iter()
                .all(|a| matches!(a, Assumption::Resolves(_)))
        };
        for error in errors.iter().filter(|error| paths_only(error)) {
            let left = trigger().accept_syntax(&error.syntax);
            assert!(
                left.errors()
                    .iter()
                    .all(|other| !same_syntax(&other.syntax, &error.syntax)),
                "{}: {}",
                name,
                s(&error.syntax)
            );
        }
        let causes: Vec<TokenStream> = errors
            .iter()
            .filter(|error| !paths_only(error))
            .map(|error| error.syntax.clone())
            .collect();
        for cause in &causes {
            let rule = Rule::Assumptions(assumptions_accepting(&errors, cause));
            by_cause += assert_stages_agree(name, trigger, &[rule]);
        }
        let all: Vec<Rule> = causes
            .iter()
            .map(|cause| Rule::Assumptions(assumptions_accepting(&errors, cause)))
            .collect();
        by_cause += assert_stages_agree(name, trigger, &all);
        by_value += assert_stages_agree(name, trigger, &[Rule::Values]);
        by_default += assert_stages_agree(name, trigger, &[Rule::Default]);
        let everything = [all, vec![Rule::Values, Rule::Default]].concat();
        assert_stages_agree(name, trigger, &everything);
    }
    // The test drops something with each kind of rule.
    assert!(by_cause > 0 && by_value > 0 && by_default > 0);
}

#[test]
fn a_path_rule_leaves_the_errors_that_have_a_path_it_does_not_allow() {
    // The paths of the errors of the triggers: a rule drops an error only if each is allowed.
    for (name, trigger) in every_trigger() {
        for error in trigger().errors() {
            let paths: Vec<String> = error.assumptions.iter().map(s).collect();
            // A path is relative: no leading `::`, no `Self`, no `$crate`. The path of a const
            // parameter's type is that type, which may be absolute.
            for path in error.assumptions.iter().filter_map(Assumption::path) {
                let entry = path;
                let absolute = error.reason == Reason::ConstWithoutSlot;
                assert!(
                    absolute || path.leading_colon.is_none(),
                    "{}: {:?}",
                    name,
                    paths
                );
                assert!(path.segments.iter().all(|seg| seg.arguments.is_empty()));
                assert_ne!(s(entry), "Self", "{}: {:?}", name, paths);
            }
        }
    }
}

// ── recovery ─────────────────────────────────────────────────────────────────────────────────

#[test]
fn recovery_keeps_the_entries_that_do_not_conflict() {
    let item: ItemStruct = parse_quote!(
        struct S {
            a: Rel,
            b: ::p::W<'_, dyn RelTr>,
        }
    );
    let mut leaker = allowing();
    let id = leaker.intern_struct(&item);
    let mut result = leaker.into_referrer();
    assert_eq!(result.errors().len(), 1);
    assert_eq!(s(&result.errors()[0].syntax), "RelTr");
    let referrer = result.clone().recovered();
    // `Rel` is an entry, and `dyn RelTr` is copied as written: a part, not an entry.
    let entries: Vec<String> = common::type_texts(&referrer);
    assert_eq!(entries, ["Rel"]);
    assert!(
        referrer
            .to_token_stream()
            .to_string()
            .contains("[type (dyn RelTr) "),
        "{}",
        referrer.to_token_stream()
    );
    let mut copy = item.clone();
    common::visitor(&referrer, id, |_, ix, _| parse_quote!(Entry<#ix>))
        .visit_item_struct_mut(&mut copy);
    let expected: ItemStruct = parse_quote!(
        struct S {
            a: Entry<0usize>,
            b: ::p::W<'_, dyn RelTr>,
        }
    );
    assert_eq!(copy, expected);
    // Allowing the cause drops the error and leaves the Referrer.
    result = result.accept_syntax(&quote!(RelTr));
    assert_same_referrer(&referrer, &result.clean(), "S");
}

// ── inputs that cannot be leaked ────────────────────────────────────────────────────────────

mod limits {
    //! Inputs that cannot be leaked, and how the errors for them read.
    //!
    //! - `limit_*`: inputs which cannot be leaked on stable Rust. `type-leak` must reject them with
    //!   [`ErrorItem`]s.
    //! - `limit_*`, recording behavior: inputs which cannot be handled exactly without name resolution
    //!   (e.g. shadowed primitive names), and how they are detected.

    use crate::common::{messages, Finished};
    use std::collections::BTreeSet;
    use syn::*;
    use template_quote::quote;
    use type_leak::*;

    fn leaker_config() -> Rules<impl Allow + Clone> {
        Rules::new().primitive().crate_paths()
    }

    /// Runs a Leaker on `item_trait`, returning the leaked types or the error message.
    fn leak_trait(item_trait: &ItemTrait) -> std::result::Result<BTreeSet<String>, String> {
        let mut leaker = Leaker::with_rule(leaker_config());
        leaker.intern_trait(item_trait);
        leaker.reduce_roots();
        let referrer = leaker
            .into_referrer()
            .finished()
            .map_err(|errors| messages(&errors))?;
        Ok(crate::common::types(&referrer)
            .map(|t| quote!(#t).to_string())
            .collect())
    }

    // ── limitations ──────────────────────────────────────────────────────────────

    #[test]
    fn limit_const_in_bound() {
        // A relative const in a trait bound cannot be leaked, because a const cannot be recovered
        // from an associated type in a generic context on stable Rust.
        let item: ItemTrait = parse2(quote! {
            pub trait MyTrait: crate::l::Sup<{ SIZE }> {
                fn f(&self);
            }
        })
        .unwrap();
        assert_eq!(
            leak_trait(&item),
            Err("use absolute path: 'SIZE'".to_string())
        );

        // The suggested fix works: an absolute path does not need to be leaked.
        let item: ItemTrait = parse2(quote! {
            pub trait MyTrait: crate::l::Sup<{ ::my_crate::SIZE }> {
                fn f(&self);
            }
        })
        .unwrap();
        assert_eq!(leak_trait(&item), Ok(BTreeSet::new()));
    }

    #[test]
    fn limit_shadowed_primitive() {
        // The type of a const parameter is recognized as a primitive only by its name, so a shadowed
        // primitive name (e.g. `type u8 = i32;` in the Leaker's context) is accepted and copied as it
        // is into the Referrer, where it means the real `u8`. This cannot be known without name
        // resolution, so `Leaker::assertions()` checks it at compile time in the Leaker's context
        // (it fails with "mismatched types" if the name is shadowed).
        // (Which names are asserted: `test_assertions_for_assumed_primitives` in
        // tests/leaker/leaker.rs.)
        let item: ItemTrait = parse2(quote! {
            pub trait MyTrait {
                fn f<const M: u8>(&self);
            }
        })
        .unwrap();
        let mut leaker = Leaker::new();
        leaker.intern_trait(&item);
        let referrer = leaker.into_referrer();
        let expected = quote! {
            #[allow(dead_code, non_snake_case)]
            const _: () = {
                fn __type_leak_assert_u8_is_primitive(x: &u8) -> &::core::primitive::u8 { x }
            };
        };
        let (actual, expected): (Item, Item) = (
            parse2(referrer.assertions()).unwrap(),
            parse2(expected).unwrap(),
        );
        assert_eq!(quote!(#actual).to_string(), quote!(#expected).to_string());
        assert!(referrer.errors().is_empty());
    }
}

// ── the help of every kind of error ──────────────────────────────────────────────────────────

// An error says what is wrong (`ErrorItem::message`), why (`ErrorItem::notes`) and what to write
// instead (`ErrorItem::help`). The help is the only part of an error that a user can act on, so
// every kind of error has one, with the tokens of the error in it:
//
// - `every_kind_of_error_has_a_help` is a table with one row per kind of error (the kinds of
//   `Reason`, and the ways to write a path): the headline and the exact help of each error of the
//   row;
// - `a_help_is_rendered_after_the_notes` asserts how the stable layout (`syn::Error`, which
//   `ErrorItem::to_compile_error()` renders as `compile_error!`) shows it, as `= help: ..` after
//   the `= note: ..`s.

/// One row: the kind of error, how to make it, and the headline and help of each of its errors.
struct Row {
    kind: &'static str,
    error: fn() -> Vec<ErrorItem>,
    items: &'static [(&'static str, &'static str)],
}

const ROWS: &[Row] = &[
    // ── a path that depends on the context ───────────────────────────────────────────────────
    Row {
        kind: "a relative name of the prelude",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: Clone {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Clone'",
            "use `::core::clone::Clone` instead of `Clone`",
        )],
    },
    Row {
        kind: "a primitive type in a const expression",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: ::my_crate::Sup<{ usize::MAX }> {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'usize::MAX'",
            "use `::core::primitive::usize` instead of `usize`",
        )],
    },
    Row {
        kind: "a relative path that is not in the prelude",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: MyBound {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'MyBound'",
            "write `MyBound` with an absolute path (e.g. `::my_crate::MyBound`)",
        )],
    },
    Row {
        // `crate::`, `self::` and `super::` name a place in the crate: the example leaves them out.
        kind: "a path of the crate",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: crate::m::Bound + super::Other {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[
            (
                "use absolute path: 'crate::m::Bound'",
                "write `crate::m::Bound` with an absolute path (e.g. `::my_crate::m::Bound`)",
            ),
            (
                "use absolute path: 'super::Other'",
                "write `super::Other` with an absolute path (e.g. `::my_crate::Other`)",
            ),
        ],
    },
    Row {
        kind: "a prelude name as the second segment of a relative path",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: my_mod::Clone {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'my_mod::Clone'",
            "write `my_mod::Clone` with an absolute path (e.g. `::my_crate::my_mod::Clone`)",
        )],
    },
    Row {
        kind: "a prelude trait in a bound of a method, with a binding",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr {
                    fn f<T: Iterator<Item = u8>>(&self, t: T);
                }
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Iterator<Item = u8>'",
            "use `::core::iter::Iterator` instead of `Iterator`",
        )],
    },
    Row {
        kind: "a prelude trait of a later edition, with an argument",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: TryFrom<u8> {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'TryFrom<u8>'",
            "use `::core::convert::TryFrom` instead of `TryFrom`",
        )],
    },
    Row {
        // The relative part of an `impl Trait` is reported, not the whole `impl Trait`.
        kind: "a prelude trait in an `impl Trait`",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr {
                    fn f(&self, x: impl Clone);
                }
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Clone'",
            "use `::core::clone::Clone` instead of `Clone`",
        )],
    },
    Row {
        // The offending tokens are a whole trait bound, not a path.
        kind: "a bound with a binder",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: for<'a> Fn(&'a u8) {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'for<'a> Fn (&'a u8)'",
            "use `::core::ops::Fn` instead of `Fn`",
        )],
    },
    Row {
        kind: "a bound in parentheses",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr: (Clone) {}
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: '(Clone)'",
            "use `::core::clone::Clone` instead of `Clone`",
        )],
    },
    Row {
        kind: "a type with an elided lifetime",
        error: || {
            let item: ItemStruct = parse_quote!(
                struct S {
                    a: MyType<'_>,
                }
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_struct(&item))
        },
        items: &[(
            "use absolute path: 'MyType<'_>'",
            "write `MyType` with an absolute path (e.g. `::my_crate::MyType`)",
        )],
    },
    Row {
        kind: "the type of a const parameter",
        error: || {
            let item: ItemStruct = parse_quote!(
                struct S<const N: Idx>(u8);
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_struct(&item))
        },
        items: &[(
            "use absolute path: 'Idx'",
            "write `Idx` with an absolute path (e.g. `::my_crate::Idx`)",
        )],
    },
    Row {
        // The holder and the trait object are written as they are, each with its error.
        kind: "a trait object of two relative traits, one with an elided lifetime",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr {
                    fn f(&self, x: Box<dyn RelA + RelB<'_>>);
                }
            );
            errors_in(Leaker::new(), |leaker| leaker.intern_trait(&item))
        },
        items: &[
            (
                "use absolute path: 'Box<dyn RelA + RelB<'_>>'",
                "use `::std::boxed::Box` instead of `Box`",
            ),
            (
                "use absolute path: 'RelA'",
                "write `RelA` with an absolute path (e.g. `::my_crate::RelA`)",
            ),
        ],
    },
    Row {
        kind: "a trait object that takes its lifetime from the reference around it",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr {
                    fn f(&self) -> &dyn RelTr;
                }
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'RelTr'",
            "write `RelTr` with an absolute path (e.g. `::my_crate::RelTr`), or name the lifetime of the trait object (e.g. \
             `&'a dyn Trait` or `dyn Trait + 'a`)",
        )],
    },
    // (A bare identifier that may be a const: `hard_causes_are_errors` and the others of
    // tests/leaker/bare_const.rs.)
    // ── `Self` ───────────────────────────────────────────────────────────────────────────────
    Row {
        kind: "a relative path around a `Self` that no scope declares and `'_`",
        error: || errors(self_without_meaning),
        items: &[(
            "use absolute path: 'Other<'_, Self>'",
            "write `Other` with an absolute path (e.g. `::my_crate::Other`)",
        )],
    },
    // (`Self::A` in an impl of a trait written relative, in a struct and in an inherent impl, and
    // the self type of an impl whose bound names `Self`: tests/errors/notes.rs.)
    Row {
        kind: "`Self::A` in an impl of a trait",
        error: || errors(self_projection),
        items: &[(
            "write `<Self as ::p::Tr>::A` instead of `Self::A` in `Wrap<Self::A>`: the copy \
             cannot tell which trait `A` comes from",
            "replace `Self::A` with `<Self as ::p::Tr>::A`",
        )],
    },
    Row {
        kind: "`Self::A` in a bound of the generics of an entry",
        error: || {
            let item: ItemStruct = parse_quote!(
                struct S<T: ::p::Tr<Self::A>>(Wrap<T>);
            );
            errors_in(allowing(), |leaker| leaker.intern_struct(&item))
        },
        items: &[
            (
                "write `<Self as SomeTrait>::A` instead of `Self::A` in a bound of the generics \
                 of `Wrap<T>`: the copy cannot tell which trait `A` comes from",
                "replace `Self::A` with `<Self as SomeTrait>::A`, naming the trait that defines \
                 `A` with its absolute path",
            ),
            // The bound is an error of its own: rustc cannot prove it while it checks the bounds.
            (
                "`Self::A` is in a bound or where predicate, and a bound of its generics names \
                 `Self::A`",
                "write the bound without `Self::A`, or use `Self::A` outside the bounds and \
                 where predicates",
            ),
        ],
    },
    Row {
        kind: "`Self` in the default of a parameter",
        error: || errors(self_in_default),
        items: &[(
            "`Wrap<Self>` is in the default of a parameter, and names `Self`",
            "name the type instead of `Self` in `Wrap<Self>`",
        )],
    },
    // ── bounds that name leaked types ────────────────────────────────────────────────────────
    Row {
        kind: "a leaked type in a predicate whose generic has a leaked bound",
        error: || errors(unprovable_bound),
        items: &[(
            "`Wrap<T>` is in a bound or where predicate, and a bound of its generics names a \
             leaked type",
            "write the leaked type of the bound with an absolute path, or use `Wrap<T>` outside \
             the bounds and where predicates",
        )],
    },
    Row {
        kind: "a bound that names an associated type of `Self`",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr {
                    type A0;
                    fn m<X>(&self)
                    where
                        X: Fn(&Self::A0) -> u8,
                        Rel<X>: Default;
                }
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "`Rel<X>` is in a bound or where predicate, and a bound of its generics names \
             `Self::A0`",
            "write the bound without `Self::A0`, or use `Rel<X>` outside the bounds and where \
             predicates",
        )],
    },
    Row {
        kind: "a type that names `Self` in a predicate of its trait",
        error: || errors(self_in_trait_predicate),
        items: &[(
            "`Rel<Self>` names `Self` in a bound or where predicate of its trait",
            "write the predicate of the trait without `Rel<Self>`, or use `Rel<Self>` outside \
             the predicates of the trait (in a method, a field or a signature)",
        )],
    },
    // ── lifetimes ────────────────────────────────────────────────────────────────────────────
    Row {
        kind: "a lifetime of a method that the copy would leave unconstrained",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr {
                    fn f<'b>(&self, x: Wrap<'b>) -> &'b u8;
                    fn g<'c>(&self, x: &'c dyn RelTrait) -> &'c u8;
                }
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[
            (
                "`Wrap<'b>` leaves the lifetime `'b` of the method unconstrained in the copy \
                 (E0195)",
                "keep `'b` in another argument of the method (for example `&'b self`), or write \
                 `Wrap<'b>` with an absolute path",
            ),
            (
                "`RelTrait` leaves the lifetime `'c` of the method unconstrained in the copy \
                 (E0195)",
                "keep `'c` in another argument of the method (for example `&'c self`), write \
                 `RelTrait` with an absolute path, or write the bound of the trait object \
                 (`dyn Trait + 'c`)",
            ),
        ],
    },
    Row {
        kind: "a `for<..>` lifetime of an output that no input keeps",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr {
                    fn f<F: for<'x> Fn(Rel<'x>) -> &'x u8>(&self, f: F);
                }
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Rel<'x>'",
            "keep an input that names `'x` as written (for example `&'x u8`), or write \
             `Rel<'x>` with an absolute path",
        )],
    },
    Row {
        kind: "an elided output lifetime of a method with no receiver",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr<'a, T: 'a> {
                    fn g(x: &Rel<T>) -> &u8;
                }
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Rel<T>'",
            "name the lifetime of the inputs and of the output, give the method a receiver \
             (`&self`), or write `Rel<T>` with an absolute path",
        )],
    },
    Row {
        kind: "an elided output lifetime of `Fn(..)` in a bound",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr<'a, T: 'a, F: Fn(&Rel<T>) -> &u8> {}
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Rel<T>'",
            "name the lifetime of the inputs and of the output, or write `Rel<T>` with an \
             absolute path",
        )],
    },
    Row {
        kind: "an elided output lifetime that a path hides",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr<'a, T: 'a, F: Fn(::p::WRef<u8>, Rel<T>) -> &u8> {}
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Rel<T>'",
            "write the lifetime that the path hides (`Ref<'x, u8>`), and name it in the output, \
             or write `Rel<T>` with an absolute path",
        )],
    },
    Row {
        kind: "an elided output lifetime whose holder cannot be leaked",
        error: || {
            let item: ItemTrait = parse_quote!(
                trait Tr<'a, T: 'a> {
                    fn f(&self, x: &dyn Fn(&Rel<T>) -> &u8);
                }
            );
            errors_in(allowing(), |leaker| leaker.intern_trait(&item))
        },
        items: &[(
            "use absolute path: 'Rel<T>'",
            "name the lifetime of the inputs and of the output, or write `Rel<T>` with an \
             absolute path",
        )],
    },
];

#[test]
fn every_kind_of_error_has_a_help() {
    for row in ROWS {
        let err = (row.error)();
        let items = &err;
        let got: Vec<(String, String)> = items
            .iter()
            .map(|item| {
                (
                    item.message.clone(),
                    item.help_text().unwrap_or_default().to_string(),
                )
            })
            .collect();
        let expected: Vec<(String, String)> = row
            .items
            .iter()
            .map(|(message, help)| (message.to_string(), help.to_string()))
            .collect();
        assert_eq!(got, expected, "{}", row.kind);
        for item in items {
            let (_, help) = item.help.as_ref().expect(row.kind);
            // The help says what to write, the notes why: it is none of them, and not the headline.
            assert!(!help.is_empty(), "{}", row.kind);
            assert_ne!(*help, item.message, "{}", row.kind);
            assert!(
                item.notes.iter().all(|(_, note)| note != help),
                "{}: {}",
                row.kind,
                help
            );
            // It starts like a sentence of rustc's help: in lower case, and with no full stop.
            assert!(
                help.starts_with(|c: char| c.is_lowercase()) && !help.ends_with('.'),
                "{}: {}",
                row.kind,
                help
            );
            // It has no colon of its own outside the code in backticks (a lead clause, a colon and
            // the instruction): a tool that prints "message: help" on one line would show two.
            assert!(
                help.split('`').step_by(2).all(|words| !words.contains(':')),
                "{}: {}",
                row.kind,
                help
            );
        }
        // The first error's help is what the accessors of the error tell.
        assert_eq!(err[0].help_text(), items[0].help_text(), "{}", row.kind);
    }
}

#[test]
fn a_help_is_rendered_after_the_notes() {
    for row in ROWS {
        let err = (row.error)();
        let items = &err;
        let errors: Vec<syn::Error> = to_syn_error(&err).into_iter().collect();
        assert_eq!(errors.len(), items.len(), "{}", row.kind);
        for (error, item) in errors.iter().zip(items) {
            let rendered = error.to_string();
            let help = item.help_text().unwrap();
            // The headline, a blank line, the notes (`= note: ..`), the help (`= help: ..`).
            let mut expected = format!("{}\n", item.message);
            expected += "\n";
            for (_, note) in &item.notes {
                expected += &format!("  = note: {}\n", note);
            }
            expected += &format!("  = help: {}\n", help);
            assert_eq!(rendered, expected, "{}", row.kind);
        }
        // And `to_compile_error()` renders the same errors, as `compile_error!`s.
        let tokens = err
            .iter()
            .map(ErrorItem::to_compile_error)
            .collect::<proc_macro2::TokenStream>()
            .to_string();
        assert_eq!(
            tokens.matches("compile_error").count(),
            items.len(),
            "{}: {}",
            row.kind,
            tokens
        );
        for item in items {
            assert!(
                tokens.contains(&format!("= help: {}", item.help_text().unwrap())),
                "{}: {}",
                row.kind,
                tokens
            );
        }
    }
}

/// The notes keep their words when a help is added: why, not what to write.
#[test]
fn a_note_that_is_not_about_the_fix_has_no_advice() {
    for row in ROWS {
        let err = (row.error)();
        for item in &err {
            for (_, note) in &item.notes {
                assert!(
                    !note.contains("Write the")
                        && !note.contains("name the lifetime of the inputs"),
                    "{}: {}",
                    row.kind,
                    note
                );
            }
        }
    }
}
