//! A bare identifier as an argument (`::l::W<ILEN>`) may be a type or a const, and `syn` cannot tell
//! which. The Leaker leaks the type that holds it as a whole, which is right for both. Where it
//! cannot, it leaks the identifier alone only if the rule vouches that it is a type
//! (`Assumption::IsType`, `Rules::bare_types()`): a const read as a type fails in the copy (rustc:
//! E0573 in the Repeater's impl, `type Type = ILEN;`, and E0747 where the copy passes the
//! projection as a const argument). Else the holder is written whole, with an error that lists the
//! identifier. See "Bare identifiers and consts" in the `Leaker` docs.
//!
//! - An elided lifetime or reference in the holder, `impl Trait`, a trait bound (which has no type
//!   to leak): an error, or the identifier leaked alone with the rule:
//!   `soft_causes_leak_the_identifier_only_if_the_rule_says_it_is_a_type`.
//! - Any other cause (`Self::A` of a type, the default of a parameter that names `Self`, a method
//!   lifetime that the copy would leave unconstrained, an expression): `hard_causes_are_errors`
//!   pins the text.
//! - The three steps of the rule, the rows of its table, and `Rules::bare_types()`:
//!   `the_rule_is_asked_in_three_steps`, `the_rows_of_the_bare_name_rule`,
//!   `bare_types_vouches_for_every_is_type_and_nothing_else`.
//! - A name that the item uses alone as a type is proved:
//!   `a_name_that_the_item_uses_alone_as_a_type_is_a_type` and the tests after it.
//! - The cases that are not affected: `unchanged_cases`.
//! - Every place with every cause, checked for the property that the identifier is an entry on its
//!   own only with the rule: `the_identifier_is_leaked_alone_only_where_the_rule_says_it_is_a_type`.
//!
//! The Referrer's crate of `tests/crates/referrer/tests/cross_crate.rs` (`kinds`, and a module)
//! compiles the copies: the path that holds a const (also with `Self` in it) is an entry as a
//! whole, a rejected one expands to nothing, and the macros' rule leaks the identifier alone.

use crate::common;
use crate::common::{Finished, Recovered};

use common::{intern_item, messages, shown, starts_with, Shown};
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::*;

/// Parses the tokens of an item.
macro_rules! item {
    ($($tokens:tt)*) => {{
        let item: Item = parse_quote!($($tokens)*);
        item
    }};
}

/// Analyzes `item` with the `intern_*` of its kind.
fn analyze_with<A: Allow>(
    mut leaker: Leaker<A>,
    item: &Item,
) -> std::result::Result<Referrer, ReferrerError> {
    intern_item(&mut leaker, item);
    leaker.into_referrer().finished()
}

fn analyze(item: &Item) -> std::result::Result<Referrer, ReferrerError> {
    // The absolute paths are allowed, so the types of `::l` are no entries: the entries are those
    // that depend on the context.
    let config = Rules::new().primitive().external_crates();
    analyze_with(Leaker::with_rule(config), item)
}

/// Like [`analyze()`], with a rule that vouches that bare names are types.
fn analyze_typed(item: &Item) -> std::result::Result<Referrer, ReferrerError> {
    let config = Rules::new().primitive().external_crates().bare_types();
    analyze_with(Leaker::with_rule(config), item)
}

/// The headline for `name`.
fn headline(name: &str) -> String {
    format!(
        "`{}` may be a const, and the type that holds it cannot be leaked as a whole",
        name
    )
}

/// The first way to fix it: an absolute path, which a const needs in braces. The rules here do not
/// vouch for `crate::` paths: the help has no form for this crate.
fn absolute(name: &str) -> String {
    format!(
        "write `{0}` with an absolute path (`::other::{0}` for another crate; a const needs braces, \
         `{{ ::other::{0} }}`)",
        name
    )
}

/// The note that says what the holder cannot be leaked because of.
fn because_of(cause: &str) -> String {
    format!(
        "it cannot be leaked as a whole because of `{}`",
        plain(cause)
    )
}

/// Tokens as a message writes them: `Wrap < T >` is `Wrap<T>`, and `Self :: A` is `Self::A`.
fn plain(text: &str) -> String {
    [
        (" :: ", "::"),
        (":: ", "::"),
        (" ::", "::"),
        (" <", "<"),
        ("< ", "<"),
        (" >", ">"),
        ("& ", "&"),
        (" ,", ","),
    ]
    .iter()
    .fold(text.to_string(), |text, (from, to)| text.replace(from, to))
}

/// The error for `name` with the notes and the help.
fn error(name: &str, notes: &[&str], help: &str) -> Shown {
    Shown {
        message: headline(name),
        tokens: name.to_string(),
        notes: notes.iter().map(|note| note.to_string()).collect(),
        help: help.to_string(),
    }
}

/// The note of an error whose cause is `Self::A` of a type.
const SELF_A_NOTE: &str = "`Self::A` is shorthand that rustc resolves through a trait that this \
                           type implements. In the copy it is written in an impl of the Repeater, \
                           which has no such trait (E0220, or E0223 ambiguous associated type), so \
                           the trait must be written out. `Self` itself is fine";

/// The error for the holder of `name` that names `Self::A` of a type.
fn self_a(name: &str) -> Shown {
    error(
        name,
        &[SELF_A_NOTE, &because_of("Self::A")],
        &format!(
            "{}, or replace `Self::A` with `<Self as SomeTrait>::A`, naming the trait that \
             defines `A` with its absolute path",
            absolute(name)
        ),
    )
}

// ---------------------------------------------------------------------------------------------
// The report: the holder of `ILEN` names `Self`.
// ---------------------------------------------------------------------------------------------

/// The shape of the report: a struct whose field names `Self` in a path that holds a bare
/// identifier. `Self` can be leaked, so the path is the entry: it holds `ILEN` for a type and for a
/// const. (`ILEN` was leaked alone as a type once, `type Type = ILEN;`, which does not compile if
/// it is a const.)
#[test]
fn a_bare_identifier_beside_self_is_leaked_as_a_whole() {
    let item = item!(
        struct S {
            a: ::l::W<[Self], ILEN>,
        }
    );
    let referrer = analyze(&item).unwrap();
    assert_eq!(
        common::type_texts(&referrer),
        [":: l :: W < [Self] , ILEN >"]
    );
    // Written so that it is no cause: an absolute path (a const needs braces), or an item that is
    // in scope.
    for item in [
        item!(
            struct S {
                a: ::l::W<[Self], ::my_crate::ILEN>,
            }
        ),
        item!(
            struct S {
                a: ::l::W<[Self], { ::my_crate::ILEN }>,
            }
        ),
        item!(
            struct S<const ILEN: usize> {
                a: ::l::W<[Self], ILEN>,
            }
        ),
    ] {
        let referrer = analyze(&item).unwrap();
        assert!(
            common::type_texts(&referrer).is_empty(),
            "{}",
            quote!(#item)
        );
    }
    // Allowed by the config: left as written, so it is no cause either.
    let config = Rules::new()
        .external_crates()
        .or_if(starts_with(parse_quote!(ILEN)));
    let referrer = analyze_with(Leaker::with_rule(config), &item).unwrap();
    assert!(common::type_texts(&referrer).is_empty());
}

/// Every kind of item, and every way the holder can name `Self`: the path that holds `ILEN` is the
/// entry.
#[test]
fn the_holder_that_names_self_is_the_entry_for_every_kind_of_item() {
    for item in [
        item!(
            struct S {
                a: ::l::W<Self, ILEN>,
            }
        ),
        item!(
            struct S {
                a: ::l::W<[Self; 2], ILEN>,
            }
        ),
        item!(
            struct S {
                a: <Self as ::l::Tr<ILEN>>::Out,
            }
        ),
        item!(
            enum E {
                A(::l::W<Self, ILEN>),
                B,
            }
        ),
        item!(
            union U {
                a: ::core::mem::ManuallyDrop<::l::W<Self, ILEN>>,
            }
        ),
        item!(
            impl ::l::Tr for ::l::Host {
                fn f(&self) -> ::l::W<Self, ILEN> {
                    loop {}
                }
            }
        ),
        item!(
            impl ::l::Host {
                fn f(&self, x: ::l::W<Self, ILEN>) {}
            }
        ),
        // A receiver is a type as well.
        item!(
            trait Tr {
                fn f(self: ::l::W<Self, ILEN>);
            }
        ),
        item!(
            trait Tr {
                type A;
                fn f(&self) -> ::l::W<Self::A, ILEN>;
            }
        ),
        item!(
            trait Tr {
                type G<'x>;
                fn f<'y>(&self, x: ::l::W<Self::G<'y>, ILEN>);
            }
        ),
    ] {
        let referrer =
            analyze(&item).unwrap_or_else(|err| panic!("{}: {}", quote!(#item), messages(&err)));
        let leaked = common::type_texts(&referrer);
        assert!(
            leaked.len() == 1 && leaked[0] != "ILEN" && leaked[0].contains("ILEN"),
            "{}: {:?}",
            quote!(#item),
            leaked
        );
    }
}

/// `Self::A` where `Self` is a type cannot be written in the Repeater's impl (E0220): the path is
/// not leaked, and `ILEN` is no type.
#[test]
fn an_associated_type_of_a_self_that_is_a_type_is_an_error() {
    for item in [
        item!(
            struct S {
                a: ::l::W<Self::A, ILEN>,
            }
        ),
        item!(
            impl ::l::Host {
                fn f(&self, x: ::l::W<Self::A, ILEN>) {}
            }
        ),
    ] {
        let err = analyze(&item).err().unwrap();
        assert_eq!(shown(&err), [self_a("ILEN")], "{}", quote!(#item));
    }
    // Written out with the trait, it is a path that is leaked as a whole.
    let item = item!(
        struct S {
            a: ::l::W<<Self as ::l::Tr>::A, ILEN>,
        }
    );
    let referrer = analyze(&item).unwrap();
    assert_eq!(
        common::type_texts(&referrer),
        [":: l :: W < < Self as :: l :: Tr > :: A , ILEN >"]
    );
}

/// The other causes: each is an error with the identifier as its cause.
#[test]
fn hard_causes_are_errors() {
    // The default of a parameter cannot depend on `Self`, so the path that holds the identifier is
    // not leaked.
    let item = item!(
        trait Tr<T = ::l::W<Self, ILEN>> {}
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(
        shown(&err),
        [error(
            "ILEN",
            &["a default of a parameter cannot depend on `Self`"],
            &format!(
                "{}, or name the type instead of `Self` in `::l::W<Self, ILEN>`",
                absolute("ILEN")
            )
        )]
    );

    // A bound of a generic that the path uses names `Self`: the path is leaked as a whole.
    let item = item!(
        struct S<T: ::core::convert::AsRef<Self>> {
            a: ::l::W<T, ILEN>,
        }
    );
    let referrer = analyze(&item).unwrap();
    assert_eq!(common::type_texts(&referrer), [":: l :: W < T , ILEN >"]);

    // A method lifetime that the copy would leave unconstrained (E0195): no other argument keeps
    // it as written.
    let item = item!(
        trait Tr {
            fn f<'b>(&self, y: &'b dyn ::core::convert::AsRef<ILEN>) -> &'b u8;
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(
        shown(&err),
        [error(
            "ILEN",
            &[
                "the lifetime of the trait object defaults to `'b`, a lifetime of the method \
                 which its return type mentions and no other argument keeps as written (e.g. \
                 `&'b self`), so the copy would have `'b` only in a projection, and rustc \
                 rejects the implementation of a method whose lifetime is early-bound where \
                 the trait's is late-bound (E0195)",
                &because_of("'b")
            ],
            &format!(
                "keep `'b` in another argument of the method (for example `&'b self`), {}, or \
                 write the bound of the trait object (`dyn Trait + 'b`)",
                absolute("ILEN")
            )
        )]
    );
    // Anchored, the reference is leaked as a whole.
    let anchored = item!(
        trait Tr {
            fn f<'b>(&'b self, y: &'b dyn ::core::convert::AsRef<ILEN>) -> &'b u8;
        }
    );
    let referrer = analyze(&anchored).unwrap();
    assert_eq!(
        common::type_texts(&referrer),
        ["& 'b dyn :: core :: convert :: AsRef < ILEN >"]
    );
    // The path names the lifetime itself, so it is the only input that keeps it (F122).
    let item = item!(
        trait Tr {
            fn f<'b>(&self, y: ::l::W<'b, ILEN>) -> &'b u8;
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(
        shown(&err),
        [error(
            "ILEN",
            &[
                "the type that holds it names `'b`, a lifetime of the method which its return \
                 type mentions and no other argument keeps as written (e.g. `&'b self`), so the \
                 copy would have `'b` only in a projection, and rustc rejects the implementation \
                 of a method whose lifetime is early-bound where the trait's is late-bound \
                 (E0195)",
                &because_of("'b")
            ],
            &format!(
                "keep `'b` in another argument of the method (for example `&'b self`), or {}",
                absolute("ILEN")
            )
        )]
    );

    // An expression that cannot be leaked, and a type-relative path.
    let item = item!(
        struct S {
            a: ::l::W<{ ::l::m!() }, ILEN>,
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(
        shown(&err),
        [error(
            "ILEN",
            &[&because_of("::l::m!()")],
            &absolute("ILEN")
        )]
    );
    let item = item!(
        struct S {
            a: ::l::W<<::l::V>::X, ILEN>,
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(
        shown(&err),
        [error("ILEN", &[&because_of("::l::V")], &absolute("ILEN"))]
    );
    // A rule that vouches for `crate::ILEN` gets that form, in braces for a const.
    let config = Rules::new().primitive().external_crates().crate_paths();
    let err = analyze_with(Leaker::with_rule(config), &item)
        .err()
        .unwrap();
    assert_eq!(
        shown(&err)[0].help,
        "write `ILEN` with an absolute path (`crate::ILEN` for this crate, `::other::ILEN` for \
         another crate; a const needs braces, `{ crate::ILEN }`)"
    );
}

/// Every identifier that may be a const is told, and an error in a part is not lost.
#[test]
fn every_identifier_is_told() {
    // Two identifiers of one path: the second is a note of the first.
    let item = item!(
        struct S {
            a: ::l::W<ILEN, Self::A, ILEN2>,
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(
        shown(&err),
        [Shown {
            notes: vec![
                SELF_A_NOTE.to_string(),
                because_of("Self::A"),
                "`ILEN2` also depends on the type context".to_string()
            ],
            ..self_a("ILEN")
        }]
    );
    // A path in a path: the inner one is an error, and so is the outer one, which holds `ILEN2`
    // and names `Self::A` in the inner one.
    let item = item!(
        struct S {
            a: ::l::W<::l::V<Self::A, ILEN>, ILEN2>,
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(shown(&err), [self_a("ILEN"), self_a("ILEN2")]);
    // The outer path holds no identifier: the inner one is the only error.
    let item = item!(
        struct S {
            a: ::l::W<::l::V<Self::A, ILEN>, u8>,
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(shown(&err), [self_a("ILEN")]);
    // And where the inner path is leaked as a whole, the outer path is copied as written.
    let item = item!(
        trait Tr {
            fn f(&self, x: ::l::W<::l::V<ILEN>, &()>);
        }
    );
    let referrer = analyze(&item).unwrap();
    assert_eq!(common::type_texts(&referrer), [":: l :: V < ILEN >"]);
}

/// `View::check()` says the same: the identifier is the cause of the path that holds it, which
/// cannot be leaked.
#[test]
fn check_agrees() {
    let mut leaker = Leaker::new();
    let ty: Type = parse_quote!(::l::W<Self::A, ILEN>);
    let (_, result) = leaker.enter_type(&parse_quote!(S), &Generics::default(), |view| {
        view.check(&ty)
    });
    assert!(result.is_own);
    assert_eq!(
        result
            .must
            .iter()
            .map(|cause| cause.to_token_stream().to_string())
            .collect::<Vec<_>>(),
        ["ILEN"]
    );
    assert_eq!(
        result
            .impossible
            .iter()
            .map(|cause| cause.to_token_stream().to_string())
            .collect::<Vec<_>>(),
        ["Self :: A"]
    );
    assert_eq!(result.headline.as_deref(), Some(headline("ILEN").as_str()));
    // `Self` itself can be leaked.
    let own: Type = parse_quote!(::l::W<[Self], ILEN>);
    let (_, result) = leaker.enter_type(&parse_quote!(S), &Generics::default(), |view| {
        view.check(&own)
    });
    assert!(result.is_own && result.impossible.is_empty());
    // And `visit_type()` of a scope fails with the error.
    let mut leaker = Leaker::new();
    leaker.enter_type(&parse_quote!(S), &Generics::default(), |view| {
        view.visit_type(&ty)
    });
    let result = leaker.into_referrer();
    let err = result.errors();
    assert_eq!(shown(err), [self_a("ILEN")]);
}

/// The errors of a row: the reason and the assumptions as `kind(path)`.
type Errors = Vec<(Reason, Vec<String>)>;

/// The errors and the entries of an analysis.
type Outcome = (Errors, Vec<String>);

/// The errors (the reason and the kinded assumptions) of the analysis of `items`, and its Referrer.
fn analysis<A: Allow>(
    rule: A,
    items: &[Item],
    (values, bodies): (bool, bool),
) -> (Errors, Referrer) {
    let mut leaker = Leaker::with_rule(rule);
    leaker.check_values = values;
    leaker.check_bodies = bodies;
    for item in items {
        intern_item(&mut leaker, item);
    }
    let referrer = leaker.into_referrer();
    let errors = (referrer.errors().iter())
        .map(|error| {
            let assumptions = error.assumptions.iter().map(common::kinded).collect();
            (error.reason, assumptions)
        })
        .collect();
    (errors, referrer)
}

// ---------------------------------------------------------------------------------------------
// Where the rule decides.
// ---------------------------------------------------------------------------------------------

/// The path that holds the identifier cannot be leaked because of an elided lifetime or `impl
/// Trait`, or there is no path (a trait bound, the trait of an impl): the identifier is an error
/// that assumes it resolves, and no entry. A rule that says it is a type leaks it alone (the copy
/// fails if it is a const).
#[test]
fn soft_causes_leak_the_identifier_only_if_the_rule_says_it_is_a_type() {
    // A group, like the one that `$t:ty` of a `macro_rules!` is parsed as, is transparent.
    let group = Type::Group(TypeGroup {
        group_token: Default::default(),
        elem: Box::new(parse_quote!(ILEN)),
    });
    let items = [
        // An elided lifetime, in a path and in a reference.
        item!(
            trait Tr {
                fn f(&self, x: &u8) -> ::l::W<'_, ILEN>;
            }
        ),
        item!(
            trait Tr {
                fn f(&self, x: ::l::W<ILEN, &()>);
            }
        ),
        item!(
            trait Tr {
                fn f(&self, x: &dyn ::l::Sup<ILEN>);
            }
        ),
        item!(
            trait Tr {
                fn f(&self) -> ::l::W<'_, #group>;
            }
        ),
        // `impl Trait`, as the type and in the path.
        item!(
            trait Tr {
                fn f(&self, x: impl ::l::Sup<ILEN>);
            }
        ),
        item!(
            trait Tr {
                fn f(&self, x: ::l::W<ILEN, impl ::l::Sup>);
            }
        ),
        // A trait bound is not a type.
        item!(
            trait Tr: ::l::Sup<ILEN> {}
        ),
        item!(
            trait Tr
            where
                Self: ::l::Sup<ILEN>,
            {
            }
        ),
        item!(
            trait Tr {
                fn f<T: ::l::Sup<ILEN>>(&self, x: T);
            }
        ),
        item!(
            struct S<T: ::l::Sup<ILEN>>(T);
        ),
        item!(
            impl ::l::Tr<ILEN> for ::l::Host {}
        ),
    ];
    for item in items {
        let err = analyze(&item)
            .err()
            .unwrap_or_else(|| panic!("{}", quote!(#item)));
        assert_eq!(err.len(), 1, "{}: {}", quote!(#item), messages(&err));
        assert_eq!(err[0].reason, Reason::UnknownKind, "{}", quote!(#item));
        assert_eq!(err[0].syntax.to_string(), "ILEN", "{}", quote!(#item));
        let ilen = Assumption::Resolves(parse_quote!(ILEN));
        assert_eq!(err[0].assumptions, [ilen], "{}", quote!(#item));
        let referrer = analyze_typed(&item)
            .unwrap_or_else(|err| panic!("{}: {}", quote!(#item), messages(&err)));
        assert_eq!(common::type_texts(&referrer), ["ILEN"], "{}", quote!(#item));
    }
}

/// An elided lifetime and `Self::A` together: `Self::A` is the cause that can be fixed.
#[test]
fn a_hard_cause_wins_over_a_soft_one() {
    let item = item!(
        impl ::l::Host {
            fn f(&self, x: &u8) -> ::l::W<'_, Self::A, ILEN> {
                loop {}
            }
        }
    );
    let err = analyze(&item).err().unwrap();
    let items = shown(&err);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].message, headline("ILEN"));
    assert!(items[0].notes.contains(&because_of("Self::A")));
    // Without `Self::A`, only the elided lifetime is left: the same error, and the rule that says
    // `ILEN` is a type leaks it alone.
    let item = item!(
        impl ::l::Host {
            fn f(&self, x: &u8) -> ::l::W<'_, Self, ILEN> {
                loop {}
            }
        }
    );
    let err = analyze(&item).err().unwrap();
    assert_eq!(shown(&err)[0].message, headline("ILEN"));
    assert!(shown(&err)[0].notes.contains(&because_of("'_")));
    let referrer = analyze_typed(&item).unwrap();
    assert_eq!(common::type_texts(&referrer), ["ILEN"]);
}

/// The three steps where the path cannot be leaked: a rule that vouches for `Resolves(ILEN)`
/// writes it as written, and is not asked if it is a type; one that vouches for `IsType(ILEN)`
/// leaks it alone, asked once in a call; else the holder is written whole, and its error lists
/// `ILEN` with the other paths in it.
#[test]
fn the_rule_is_asked_in_three_steps() {
    use std::cell::RefCell;
    use std::rc::Rc;
    use syn::visit_mut::VisitMut;
    let item = item!(
        trait Tr {
            fn f(&self, x: &u8) -> ::l::W<'_, ILEN, Rel<u8>>;
            fn g(&self, x: &u8) -> ::l::W<'_, ILEN>;
        }
    );
    let ilen = Assumption::Resolves(parse_quote!(ILEN));
    let is_type = Assumption::IsType(parse_quote!(ILEN));
    // The rule that vouches for `vouched`, and what it was asked.
    let run = |vouched: &Assumption| {
        let asked = Rc::new(RefCell::new(Vec::new()));
        let (seen, vouched) = (Rc::clone(&asked), vouched.clone());
        let rule = Rules::new().primitive().external_crates().or_if(move |a| {
            seen.borrow_mut().push(a.clone());
            *a == vouched
        });
        let mut leaker = Leaker::with_rule(rule);
        let context = intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer();
        let asked = asked.take();
        (referrer, context, asked)
    };
    // 1. `ILEN` resolves: as written, not asked as a type.
    let (referrer, _, asked) = run(&ilen);
    assert!(referrer.errors().is_empty());
    assert_eq!(common::type_texts(&referrer), ["Rel < u8 >"]);
    assert!(!asked.contains(&is_type), "{:?}", asked);
    // 2. `ILEN` is a type: leaked alone, and asked once.
    let (referrer, _, asked) = run(&is_type);
    assert!(referrer.errors().is_empty());
    assert_eq!(common::type_texts(&referrer), ["ILEN", "Rel < u8 >"]);
    assert_eq!(asked.iter().filter(|a| **a == is_type).count(), 1);
    // 3. Neither: each holder is written whole, and its error lists what it writes as written.
    let (referrer, context, _) = run(&Assumption::Resolves(parse_quote!(Other)));
    let errors: Vec<Vec<Assumption>> = (referrer.errors().iter())
        .map(|error| error.assumptions.clone())
        .collect();
    let rel = Assumption::Resolves(parse_quote!(Rel));
    assert_eq!(errors, [vec![ilen.clone(), rel], vec![ilen]]);
    let referrer = referrer.recovered();
    assert!(common::type_texts(&referrer).is_empty());
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_mut(&mut copy);
    assert_eq!(copy, item);
}

/// The rows of the rule's table, without the rule and with `Rules::bare_types()`: the errors (the
/// reason and the assumptions) and the entries.
#[test]
fn the_rows_of_the_bare_name_rule() {
    fn analyzed<A: Allow>(rule: A, item: &Item) -> Outcome {
        let (errors, referrer) = analysis(rule, std::slice::from_ref(item), (true, false));
        (errors, common::type_texts(&referrer.recovered()))
    }
    let found = |item: &Item, typed: bool| match typed {
        true => analyzed(common::p_config(), item),
        false => analyzed(common::strict_p_config(), item),
    };
    let resolves = |names: &[&str]| -> Vec<String> {
        names
            .iter()
            .map(|name| format!("resolves({})", name))
            .collect()
    };
    let len = || vec!["LEN".to_string()];
    let rows: Vec<(Item, Outcome, Outcome)> = vec![
        (
            item!(
                trait Tr {
                    fn f(&self, a: W<'_, LEN>);
                }
            ),
            (vec![(Reason::ElidedLifetime, resolves(&["W"]))], len()),
            (
                vec![(Reason::ElidedLifetime, resolves(&["W", "LEN"]))],
                vec![],
            ),
        ),
        (
            item!(
                trait Tr {
                    fn f(&self, a: ::p::W<'_, LEN>);
                }
            ),
            (vec![], len()),
            (vec![(Reason::UnknownKind, resolves(&["LEN"]))], vec![]),
        ),
        (
            item!(
                struct S<T: ::p::Tr<LEN>>(T);
            ),
            (vec![], len()),
            (vec![(Reason::UnknownKind, resolves(&["LEN"]))], vec![]),
        ),
        (
            item!(
                struct S(W<Self::A, LEN>);
            ),
            (vec![(Reason::UnknownTrait, resolves(&["W"]))], len()),
            (
                vec![(Reason::UnknownTrait, resolves(&["W", "LEN"]))],
                vec![],
            ),
        ),
        // F122.
        (
            item!(
                trait Tr {
                    fn f<'x>(&self, a: ::p::Wrap<'x, Local>) -> &'x u8;
                }
            ),
            (vec![], vec!["Local".to_string()]),
            (vec![(Reason::UnknownKind, resolves(&["Local"]))], vec![]),
        ),
    ];
    for (item, typed, strict) in rows {
        assert_eq!(found(&item, true), typed, "{}", quote!(#item));
        assert_eq!(found(&item, false), strict, "{}", quote!(#item));
    }
}

/// `Rules::bare_types()` vouches for every `IsType` and nothing else; no error has one, so it drops
/// no error of a Referrer.
#[test]
fn bare_types_vouches_for_every_is_type_and_nothing_else() {
    let rule = Rules::new().bare_types();
    assert!(rule.allow(&Assumption::IsType(parse_quote!(LEN))));
    assert!(rule.allow(&Assumption::IsType(parse_quote!(::p::LEN))));
    for other in [
        Assumption::Resolves(parse_quote!(LEN)),
        Assumption::ProjectionResolves(parse_quote!(Self::A)),
        Assumption::SameTokens(quote!(LEN)),
    ] {
        assert!(!rule.allow(&other), "{:?}", other);
    }
    let item = item!(
        trait Tr {
            fn f(&self, x: &u8) -> ::l::W<'_, ILEN, Rel<u8>>;
        }
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive().external_crates());
    intern_item(&mut leaker, &item);
    let referrer = leaker.into_referrer();
    let is_type = |a: &Assumption| matches!(a, Assumption::IsType(_));
    assert!(!referrer
        .errors()
        .iter()
        .flat_map(|e| &e.assumptions)
        .any(is_type));
    let errors = referrer.errors().to_vec();
    assert_eq!(referrer.assume(rule).errors(), errors);
}

/// A bare name that the analysis reads alone as a relative type (a field, an input, a tuple element,
/// a default, a type in a read body) is a type, wherever it is in the item: it is leaked alone with
/// no question. A generic, a local or a block item of that name, a generic argument, and another
/// call of the Leaker prove nothing. `Rules::bare_types()` gives the same entries.
#[test]
fn a_name_that_the_item_uses_alone_as_a_type_is_a_type() {
    fn analyzed<A: Allow>(rule: A, items: &[Item]) -> Outcome {
        let (errors, referrer) = analysis(rule, items, (false, true));
        (errors, common::type_texts(&referrer))
    }
    let texts = |names: &[&str]| -> Vec<String> { names.iter().map(|n| n.to_string()).collect() };
    let unproved = || vec![(Reason::UnknownKind, texts(&["resolves(LEN)"]))];
    let rows: Vec<(Vec<Item>, Outcome)> = vec![
        // The field after the bound, and in a where clause.
        (
            vec![item!(
                struct S<T: ::p::Tr<LEN>>(T, LEN);
            )],
            (vec![], texts(&["LEN"])),
        ),
        (
            vec![item!(
                struct S<T>(T, &'static LEN)
                where
                    T: ::p::Tr<LEN>;
            )],
            (vec![], texts(&["& 'static LEN", "LEN"])),
        ),
        // A method before or after the one with the bound.
        (
            vec![item!(
                trait Tr {
                    fn f(&self) -> LEN;
                    fn g<T: ::p::Tr<LEN>>(&self, t: T);
                }
            )],
            (vec![], texts(&["LEN"])),
        ),
        (
            vec![item!(
                trait Tr {
                    fn g<T: ::p::Tr<LEN>>(&self, t: T);
                    fn f(&self) -> LEN;
                }
            )],
            (vec![], texts(&["LEN"])),
        ),
        // In the same type, in a default, and in a read body.
        (
            vec![item!(
                trait Tr {
                    fn f(&self, a: (LEN, ::p::W<'_, LEN>));
                }
            )],
            (vec![], texts(&["LEN"])),
        ),
        (
            vec![item!(
                struct S<T: ::p::Tr<LEN> = LEN>(T);
            )],
            (vec![], texts(&["LEN"])),
        ),
        (
            vec![item!(
                trait Tr {
                    fn f(&self) -> usize {
                        let _x: LEN = ::p::g();
                        ::p::h::<LEN>()
                    }
                }
            )],
            (vec![], texts(&["LEN"])),
        ),
        // A generic or a block item of that name is another `LEN`.
        (
            vec![item!(
                trait Tr<T: ::p::Tr<LEN>> {
                    fn f<LEN>(&self, x: LEN);
                }
            )],
            (unproved(), vec![]),
        ),
        (
            vec![item!(
                struct S<T: ::p::Tr<LEN>>(
                    T,
                    [u8; {
                        struct LEN;
                        let _x: LEN = LEN;
                        0
                    }],
                );
            )],
            (unproved(), vec![]),
        ),
        // A generic argument may be a const too.
        (
            vec![item!(
                struct S<T: ::p::Tr<LEN>>(T, Rel<LEN>);
            )],
            (unproved(), texts(&["Rel < LEN >"])),
        ),
        // Another call.
        (
            vec![
                item!(
                    struct A(LEN);
                ),
                item!(
                    struct B<T: ::p::Tr<LEN>>(T);
                ),
            ],
            (unproved(), texts(&["LEN"])),
        ),
    ];
    for (items, strict) in rows {
        let what = (items.iter())
            .map(|item| quote!(#item).to_string())
            .collect::<Vec<_>>();
        assert_eq!(
            analyzed(common::strict_p_config(), &items),
            strict,
            "{:?}",
            what
        );
        // The rule leaks `LEN` alone where the proof is missing.
        let (errors, entries) = analyzed(common::p_config(), &items);
        let entries: std::collections::BTreeSet<String> = entries.into_iter().collect();
        let typed = strict.1.into_iter().chain(texts(&["LEN"])).collect();
        assert_eq!((errors, entries), (vec![], typed), "{:?}: bare_types", what);
    }
}

/// The rule is not asked about a name proved before it.
#[test]
fn a_proved_name_is_not_asked_about() {
    use std::cell::RefCell;
    use std::rc::Rc;
    let asked = Rc::new(RefCell::new(Vec::new()));
    let seen = Rc::clone(&asked);
    let rule = common::strict_p_config().or_if(move |a| {
        seen.borrow_mut().push(a.clone());
        false
    });
    let mut leaker = Leaker::with_rule(rule);
    intern_item(
        &mut leaker,
        &item!(
            trait Tr {
                fn f(&self) -> LEN;
                fn g<T: ::p::Tr<LEN>>(&self, t: T);
            }
        ),
    );
    assert!(leaker.into_referrer().errors().is_empty());
    let is_type = Assumption::IsType(parse_quote!(LEN));
    assert!(!asked.borrow().contains(&is_type));
}

/// The self type of an impl is not analyzed, but its bare names are types (a const is no self
/// type, E0573), as a generic argument of it is not: through `intern_impl()` and
/// `View::visit_item()`, with nothing asked of the rule about them.
#[test]
fn the_self_type_of_an_impl_proves_its_bare_names() {
    let unproved = || vec![(Reason::UnknownKind, vec!["resolves(Local)".to_string()])];
    let rows: Vec<(Item, Outcome)> = vec![
        (
            item!(
                impl ::p::Tr for Local {
                    fn f(&self, x: ::p::W<'_, Local>) {}
                }
            ),
            (vec![], vec!["Local".to_string()]),
        ),
        (
            item!(
                impl ::p::Tr<Local> for Local {}
            ),
            (vec![], vec!["Local".to_string()]),
        ),
        (
            item!(
                impl ::p::Tr for (u8, [&'static Local; 2]) {
                    fn f(&self, x: ::p::W<'_, Local>) {}
                }
            ),
            (vec![], vec!["Local".to_string()]),
        ),
        // A generic argument may be a const.
        (
            item!(
                impl ::p::Tr for ::p::S<Local> {
                    fn f(&self, x: ::p::W<'_, Local>) {}
                }
            ),
            (unproved(), vec![]),
        ),
    ];
    for (item, outcome) in rows {
        let (errors, referrer) = analysis(
            common::strict_p_config(),
            std::slice::from_ref(&item),
            (false, false),
        );
        assert_eq!(
            (errors, common::type_texts(&referrer)),
            outcome,
            "{}",
            quote!(#item)
        );
        // The same in a scope.
        let mut leaker = Leaker::with_rule(common::strict_p_config());
        leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
        let referrer = leaker.into_referrer();
        let errors: Errors = (referrer.errors().iter())
            .map(|error| {
                (
                    error.reason,
                    error.assumptions.iter().map(common::kinded).collect(),
                )
            })
            .collect();
        assert_eq!(
            (errors, common::type_texts(&referrer)),
            outcome,
            "{}: view",
            quote!(#item)
        );
    }
}

/// A scope of `enter_*` knows only the types visited before: the field proves the bound's `LEN`
/// only if it comes first.
#[test]
fn a_scope_proves_a_name_by_the_types_visited_before() {
    let item: ItemStruct = parse_quote!(
        struct S<T: ::p::Tr<LEN>>(T, LEN);
    );
    let visit = |fields_first: bool| {
        let mut leaker = Leaker::with_rule(common::strict_p_config());
        leaker.enter_type(&item.ident, &item.generics, |view| {
            let bound: TypeParamBound = parse_quote!(::p::Tr<LEN>);
            let field: Type = parse_quote!(LEN);
            if fields_first {
                view.visit_type(&field);
            }
            view.visit_type_param_bound(&bound);
            if !fields_first {
                view.visit_type(&field);
            }
        });
        leaker.into_referrer().errors().len()
    };
    assert_eq!(visit(true), 0);
    assert_eq!(visit(false), 1);
}

/// A relative trait path of an impl copied whole has one error with all its paths, as a relative
/// bound does.
#[test]
fn a_relative_trait_of_an_impl_has_one_error() {
    use syn::visit_mut::VisitMut;
    for item in [
        item!(impl Rel<LEN, Other<u8>> for ::p::S {}),
        item!(
            struct S<T: Rel<LEN, Other<u8>>>(T);
        ),
    ] {
        let mut leaker = Leaker::with_rule(common::strict_p_config());
        let context = intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer();
        let errors: Vec<(Reason, Vec<String>)> = (referrer.errors().iter())
            .map(|error| {
                (
                    error.reason,
                    error.assumptions.iter().map(common::kinded).collect(),
                )
            })
            .collect();
        let paths = vec!["resolves(Rel)", "resolves(LEN)", "resolves(Other)"];
        let paths: Vec<String> = paths.into_iter().map(String::from).collect();
        assert_eq!(errors, [(Reason::NotAType, paths)], "{}", quote!(#item));
        let referrer = referrer.recovered();
        assert!(
            common::type_texts(&referrer).is_empty(),
            "{}",
            quote!(#item)
        );
        let mut copy = item.clone();
        common::visitor(&referrer, context, common::placeholder).visit_item_mut(&mut copy);
        assert_eq!(copy, item);
    }
}

// ---------------------------------------------------------------------------------------------
// What does not change.
// ---------------------------------------------------------------------------------------------

#[test]
fn unchanged_cases() {
    // The path that holds the identifier is leaked as a whole, also with a lifetime and a generic.
    for item in [
        item!(
            struct S {
                a: ::l::W<ILEN>,
            }
        ),
        item!(
            struct S<'a, T> {
                a: ::l::W<'a, T, ILEN>,
            }
        ),
        item!(
            struct S<'a> {
                a: &'a ::l::W<ILEN>,
            }
        ),
        item!(
            struct S {
                a: ::l::W<fn(&u8) -> &u8, ILEN>,
            }
        ),
    ] {
        let referrer = analyze(&item).unwrap();
        assert_eq!(
            common::type_texts(&referrer).len(),
            1,
            "{}: {:?}",
            quote!(#item),
            common::type_texts(&referrer)
        );
        assert!(common::type_texts(&referrer)[0].contains("ILEN"));
    }
    // `Self` is in the entry: the trait's `Self` is the implementor.
    let item = item!(
        trait Tr {
            fn f(&self) -> ::l::W<Self, ILEN>;
        }
    );
    assert_eq!(
        common::type_texts(&analyze(&item).unwrap()),
        [":: l :: W < Self , ILEN >"]
    );
    // Only an identifier written as an argument may be a const: in a tuple, an array, a function
    // pointer, a binding or parentheses it is a type, which is leaked alone also where the path
    // cannot be leaked.
    for ty in [
        quote!(::l::W<(ILEN,), <::l::V>::X>),
        quote!(::l::W<[ILEN; 2], <::l::V>::X>),
        quote!(::l::W<fn(ILEN), <::l::V>::X>),
        quote!(::l::W<(ILEN), <::l::V>::X>),
        quote!((ILEN, <::l::V>::X)),
        quote!(dyn ::l::Tr<<::l::V>::X, Out = ILEN>),
        quote!(<ILEN as ::l::Tr<<::l::V>::X>>::Out),
    ] {
        let item = item!(
            struct S {
                a: #ty,
            }
        );
        let referrer = analyze(&item).unwrap_or_else(|err| panic!("{}: {}", ty, messages(&err)));
        assert_eq!(common::type_texts(&referrer), ["ILEN"], "{}", ty);
    }
}

// ---------------------------------------------------------------------------------------------
// Every place, with every cause.
// ---------------------------------------------------------------------------------------------

/// What a part of the path that holds the identifier does to it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Cause {
    /// Nothing: the path can be leaked as a whole.
    None,
    /// An elided lifetime, a reference or `impl Trait`: the path cannot be leaked.
    Soft,
    /// Any other: `Self::A`, a type-relative path, `Self` in the default of a parameter.
    Hard,
}

/// `::l::W<part, ILEN>` is analyzed in each place below, with `part` each of these. The identifier
/// is never an entry on its own without the rule, and with it only where the path cannot be leaked
/// (a cause in it or the place), whatever the place: that is the property, and the one a bug broke
/// before.
#[test]
fn the_identifier_is_leaked_alone_only_where_the_rule_says_it_is_a_type() {
    let parts = [
        ("u8", Cause::None),
        ("[u8; 3]", Cause::None),
        ("T", Cause::None),
        ("&'a u8", Cause::None),
        ("fn(&u8) -> &u8", Cause::None),
        ("<Self as ::l::Tr>::A", Cause::None),
        ("dyn ::l::Sup", Cause::None),
        ("&()", Cause::Soft),
        ("impl ::l::Sup", Cause::Soft),
        ("::l::V<'_>", Cause::Soft),
        ("&dyn ::l::Sup", Cause::Soft),
        ("Self", Cause::Hard),
        ("[Self]", Cause::Hard),
        ("(Self, u8)", Cause::Hard),
        ("&'a Self", Cause::Hard),
        ("Self::A", Cause::Hard),
        ("::l::V<Self>", Cause::Hard),
        ("fn(Self)", Cause::Hard),
        ("<::l::V>::X", Cause::Hard),
    ];
    // Where the path is: `$H` is `::l::W<part, ILEN>` or `::l::W<ILEN, part>`.
    let places = [
        "struct S<'a, T> { a: $H }",
        "struct S<'a, T>(Option<$H>);",
        "enum S<'a, T> { A($H), B }",
        "union S<'a, T: ::core::marker::Copy> { a: ::core::mem::ManuallyDrop<$H>, b: T }",
        "struct S<'a, T> { a: &'a $H }",
        "struct S<'a, T>(fn($H));",
        "struct S<'a, T>(Box<dyn ::l::Sup<$H>>);",
        "struct S<'a, T: ::l::Sup<$H>>(T);",
        "struct S<'a, T, F: ::core::ops::Fn($H)>(T, F);",
        "struct S<'a, T: ::core::convert::AsRef<Self>> { a: $H, b: T }",
        "trait S<'a, T> { fn f(&self) -> $H; }",
        "trait S<'a, T> { fn f(&self, x: $H); }",
        "trait S<'a, T> { fn f<'b>(&self, x: &'b $H) -> &'b u8; }",
        "trait S<'a, T> { fn f(&self, x: $H) -> &u8; }",
        "trait S<'a, T> { fn f(&self, x: for<'x> fn(&'x u8, $H) -> &'x u8); }",
        "trait S<'a, T> { fn f(&self) where $H: ::core::marker::Sized; }",
        "trait S<'a, T> where T: ::l::Sup<$H> {}",
        "trait S<'a, T = $H> {}",
        "trait S { fn f(&self, x: impl ::l::Sup<$H>); }",
        "trait S: ::l::Sup<$H> {}",
        "impl<'a, T> ::l::Tr for ::l::Host<'a, T> { type A = u8; fn f(&self, x: $H) {} }",
        "impl<'a, T> ::l::Host<'a, T> { fn f(&self, x: $H) {} }",
    ];
    let (mut leaked, mut rejected) = (0, 0);
    for place in places {
        for (part, cause) in &parts {
            for holder in [
                format!("::l::W<{}, ILEN>", part),
                format!("::l::W<ILEN, {}>", part),
            ] {
                let item: Item = syn::parse_str(&place.replace("$H", &holder))
                    .unwrap_or_else(|err| panic!("{} in {}: {}", holder, place, err));
                let seen = format!("{} in {}", holder, place);
                let alone = |referrer: &Referrer| {
                    common::type_texts(referrer)
                        .iter()
                        .any(|entry| entry == "ILEN")
                };
                let strict = analyze(&item);
                match &strict {
                    Err(_) => rejected += 1,
                    Ok(referrer) => assert!(!alone(referrer), "{}", seen),
                }
                if let Ok(referrer) = analyze_typed(&item) {
                    if alone(&referrer) {
                        leaked += 1;
                        // Only where the path cannot take it: without the rule, an error.
                        assert!(strict.is_err(), "{} ({:?})", seen, cause);
                    }
                }
            }
        }
    }
    // The test checks something: the rule leaks it, and some places and causes reject.
    assert!(leaked > 100 && rejected > 100, "{} {}", leaked, rejected);
}
