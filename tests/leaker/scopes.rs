//! The scopes of the `Leaker` (`enter_*()`) and the `View` they give to their closure: what each
//! scope declares, nested scopes, `Self`, and what a scope which fails keeps. One section pins
//! that the scopes of the items are a layer around `enter_generics()`, and the last one that the
//! `View` forwards exactly the `Visit` methods that the analysis overrides.

use crate::common;
use crate::common::Clean;

use common::{
    e, entries_with_generics as entries, id, messages, s, visit_function, AcceptSyntax, Recovered,
};
use syn::visit::Visit;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::{Allow, ContextId, ErrorItem, Leaker, Referrer, Rules, View};

/// The kinds of the scopes with a layer around their generics, and the generics alone.
const KINDS: [&str; 6] = ["struct", "enum", "union", "impl", "trait", "generics"];

/// The self type of an impl with the generics `generics`: `::p::W` with their parameters as
/// arguments.
fn self_type(generics: &Generics) -> Type {
    let args: Vec<String> = generics
        .params
        .iter()
        .map(|param| match param {
            GenericParam::Lifetime(param) => s(&param.lifetime),
            GenericParam::Type(param) => param.ident.to_string(),
            GenericParam::Const(param) => param.ident.to_string(),
        })
        .collect();
    if args.is_empty() {
        parse_quote!(::p::W)
    } else {
        parse_str(&format!("::p::W<{}>", args.join(", "))).unwrap()
    }
}

/// Enters the scope of `$kind` (one of [`KINDS`]) with the generics `$generics` on `$on`, which is
/// a `Leaker` or a `View`: the item is `S`, and the self type of the impl is that of
/// [`self_type()`], which is of the trait `::p::Tr` (its methods are compared with a trait's).
macro_rules! enter {
    ($on:expr, $kind:expr, $generics:expr, $f:expr) => {{
        let generics: &Generics = $generics;
        match $kind {
            "struct" | "enum" | "union" => $on.enter_type(&common::ident("S"), generics, $f),
            "impl" => {
                let trait_: Path = parse_quote!(::p::Tr);
                $on.enter_impl(generics, &self_type(generics), Some(&trait_), $f)
            }
            "trait" => $on.enter_trait(&common::ident("S"), generics, $f),
            "generics" => $on.enter_generics(generics, $f),
            kind => panic!("{}", kind),
        }
    }};
}

// ── what each scope declares ─────────────────────────────────────────────────────────────────

#[test]
fn generics_are_those_of_the_leaker() {
    let generics: Generics = parse_quote!(<T, U: ::core::marker::Copy>);
    let mut leaker = Leaker::new();
    let (context, value) = leaker.enter_generics(&generics, |view| {
        view.visit_type(&parse_quote!(Rel<T>));
        view.visit_type(&parse_quote!(Rel2<U>));
        view.visit_type(&parse_quote!(Rel3));
        view.visit_type(&parse_quote!(Rel4<T, U>));
        42
    });
    // The value of the closure is returned.
    assert_eq!(value, 42);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [
            e("Rel < T >", "< T >"),
            e("Rel2 < U >", "< U : :: core :: marker :: Copy >"),
            e("Rel3", ""),
            e("Rel4 < T , U >", "< T , U : :: core :: marker :: Copy >"),
        ]
    );
    // The top-level context has the generics as declared, and takes its id after those of the
    // entries: the entry that uses all of them has a context of its own.
    let all = common::types(&referrer)
        .position(|ty| s(ty) == "Rel4 < T , U >")
        .unwrap();
    assert_eq!(context, id(4));
    assert_eq!(common::entry_id(&referrer, all), id(3));
    assert!(common::context_ids(&referrer)
        .into_iter()
        .any(|c| c == context));
    // `Self` is declared by none of them.
    assert_eq!(common::self_of(&referrer, 0), "-");
}

#[test]
fn the_whole_item_methods_are_scopes_of_the_item() {
    // `intern_*()` analyze the item with its own generics as those of the Leaker, which is what
    // the scope of the item declares: only the fragments are analyzed there.
    let item: ItemStruct = parse_quote!(
        struct S<T> {
            a: Rel<T>,
            b: Wrap<Self>,
        }
    );
    let mut whole = Leaker::new();
    let top = whole.intern_struct(&item);
    let whole = whole.into_referrer().clean();

    let mut scope = Leaker::new();
    let fields = item.fields.clone();
    let (top_scope, ()) = scope.enter_type(&item.ident, &item.generics, |view| {
        for field in &fields {
            view.visit_type(&field.ty);
        }
    });
    let scope = scope.into_referrer().clean();
    assert_eq!(entries(&scope), entries(&whole));
    assert_eq!(top_scope, top);
    for ix in 0..2 {
        assert_eq!(common::self_of(&scope, ix), common::self_of(&whole, ix));
    }
    // The same for a trait, whose `Self` is the implementor.
    let item: ItemTrait = parse_quote!(
        trait Tr<T, const N: usize> {
            fn f(&self) -> Rel<Self::Item, T>;
        }
    );
    let mut whole = Leaker::new();
    whole.intern_trait(&item);
    let whole = whole.into_referrer().clean();
    let mut scope = Leaker::new();
    scope.enter_trait(&item.ident, &item.generics, |view| {
        view.visit_type(&parse_quote!(Rel<Self::Item, T>))
    });
    let scope = scope.into_referrer().clean();
    assert_eq!(entries(&scope), entries(&whole));
    assert_eq!(common::self_of(&scope, 0), "Self: Tr < T , N >");
    assert_eq!(common::self_of(&whole, 0), common::self_of(&scope, 0));
}

// ── the entry points of the view ─────────────────────────────────────────────────────────────

#[test]
fn the_entry_points_of_the_view() {
    let mut generics: Generics = parse_quote!(<T: ::p::Bound<Rel>>);
    generics.where_clause = Some(parse_quote!(where T: ::p::Tr<Rel6>));
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_generics(&generics, |view| {
        // A type.
        view.visit_type(&parse_quote!(Rel2<T>));
        // The arguments of a path, whose name is resolved elsewhere.
        view.visit_path_arguments(&PathArguments::AngleBracketed(parse_quote!(
            <Rel3, (T, Rel4)>
        )));
        // A path at the root (`Visit::visit_path()`): it is not checked nor leaked, its
        // arguments are.
        view.visit_path(&parse_quote!(::p::Tr::<Rel5>));
        // The where clause of the generics of the scope, and a bound.
        view.visit_where_clause(generics.where_clause.as_ref().unwrap());
        view.visit_type_param_bound(&parse_quote!(::p::Tr<Rel7>));
        // An item, whose generics are local ones.
        view.visit_item(&parse_quote!(
            fn f<V>(x: Rel8<V>) -> Rel9 {
                loop {}
            }
        ));
        // A signature (`Visit::visit_signature()`), whose generics are local ones as well.
        view.visit_signature(&parse_quote!(fn g<W>(x: Rel10<W>) -> Rel11));
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [
            e(
                "Rel2 < T >",
                "< T : :: p :: Bound < Rel > + :: p :: Tr < Rel6 > >"
            ),
            e("Rel11", ""),
            e("Rel3", ""),
            e("Rel4", ""),
            e("Rel5", ""),
            e("Rel6", ""),
            e("Rel7", ""),
            e("Rel9", ""),
            e("Rel8 < V >", "< V >"),
            e("Rel10 < W >", "< W >"),
        ]
    );
}

/// `View::visit_item()` gives a nested struct its own generics next to those around it.
#[test]
fn view_visit_item_keeps_the_generics_around_and_adds_the_local_ones() {
    let mut leaker = Leaker::new();
    leaker.enter_generics(&parse_quote!(<T>), |view| {
        // `T` is a generic of the scope, and `U` is local to the struct. Each type is an
        // entry with the generics it uses.
        view.visit_item(&parse_quote!(
            struct Inner<U> {
                a: Rel<U>,
                b: Wrap<T>,
            }
        ));
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(referrer.iter().count(), 2);
    for (_, _, context) in referrer.iter() {
        assert_eq!(context.generics.params.len(), 1);
    }
}

// ── `Self` ───────────────────────────────────────────────────────────────────────────────────

#[test]
fn self_has_no_meaning_in_generics_and_in_the_items_that_do_not_declare_it() {
    let ty: Type = parse_quote!(Rel<Self>);
    let mut leaker = Leaker::new();
    leaker.enter_generics(&parse_quote!(<T>), |view| view.visit_type(&ty));
    // Not even where it would not be leaked, or in a bound: no relative path is around it, so
    // nothing is reported (rustc reports the `Self`).
    for ty in [
        parse_quote!(Self),
        parse_quote!(Self::Item),
        parse_quote!(&'static Self),
    ] {
        let ty: Type = ty;
        leaker.enter_generics(&Generics::default(), |view| view.visit_type(&ty));
    }
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_where_clause(&parse_quote!(where Self: ::core::marker::Sized))
    });
    let result = leaker.into_referrer();
    // Nothing is reported: rustc reports each `Self`, and the type around it, `Rel<Self>` too, is
    // written as written.
    assert_eq!(messages(result.errors()), "");
    // No entry is left: the scopes recovered, and had none.
    assert!(result.recovered().is_empty());

    // The same in a type alias and in a function that a scope without generics visits (the items
    // which declare it have a `Self` of their own: `nested_items_have_a_self_of_their_own` in
    // tests/leaker/requirements.rs).
    let nested = |items: Vec<Item>| {
        common::run(Leaker::new(), |leaker| {
            leaker.enter_generics(&Generics::default(), |view| {
                for item in &items {
                    view.visit_item(item);
                }
            });
        })
    };
    let result = nested(vec![parse_quote!(
        pub type A = Rel<Self>;
    )]);
    assert_eq!(messages(result.errors()), "");
    assert!(result.clone().recovered().is_empty());
    let result = nested(vec![parse_quote!(
        pub fn f() -> Rel<Self> {
            loop {}
        }
    )]);
    assert!(result.clean().is_empty());
}

#[test]
fn self_is_kept_by_the_generics_in_a_scope_which_declares_it() {
    let impl_generics: Generics = parse_quote!(<T>);
    let method_generics: Generics = parse_quote!(<'a, U>);
    let mut leaker = Leaker::new();
    leaker.enter_impl(&impl_generics, &parse_quote!(::p::W<T>), None, |view| {
        view.enter_generics(&method_generics, |view| {
            view.visit_type(&parse_quote!(Rel<'a, Self, U>))
        });
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [e("Rel < 'a , Self , U >", "< 'a , T , U >")]
    );
    assert_eq!(common::self_of(&referrer, 0), "Self = :: p :: W < T >");
}

#[test]
fn self_is_accepted_in_the_whole_items() {
    // `Self` is no error in a whole item (`self_of_a_struct_enum_union_and_impl` in
    // tests/leaker/requirements.rs), nor in the default of a const parameter (an expression).
    let item: ItemStruct = parse_quote!(
        pub struct S<const N: usize = { Self::K }>(u8);
    );
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let result = leaker.into_referrer();
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    assert_eq!(entries(&result.clean()), [e("u8", "")]);
}

// ── nested scopes ────────────────────────────────────────────────────────────────────────────

#[test]
fn the_defaults_of_a_nested_scope_are_analyzed_with_the_parameters_before() {
    // As the defaults of the generics of the Leaker are: with the parameters before them as the
    // generics, so they are rewritten on their own where the Referrer omits the argument.
    let mut leaker = Leaker::new();
    let (_, (_, ())) = leaker.enter_generics(&parse_quote!(<T>), |view| {
        view.enter_generics(&parse_quote!(<A, B = Rel<A>>), |_| ())
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(entries(&referrer), [e("Rel < A >", "< A >")]);
    // The default is not among the generics, which are in the canonical form: the entries that use
    // all the generics of a scope have them so.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&parse_quote!(<T>), |view| {
        view.enter_generics(&parse_quote!(<A, B = Rel<A>>), |view| {
            view.visit_type(&parse_quote!(Both<A, B>))
        });
        view.visit_type(&parse_quote!(One<T>));
    });
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        [
            e("Both < A , B >", "< A , B >"),
            e("Rel < A >", "< A >"),
            e("One < T >", "< T >")
        ]
    );
    // The same for the generics of the Leaker.
    let mut other = Leaker::new();
    other.enter_generics(&parse_quote!(<A, B = Rel<A>>), |_| ());
    assert_eq!(entries(&other.into_referrer().clean()), entries(&referrer));
    // A default which is not internable is an error of the scope which declares it, which the
    // scope around has too (once).
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.enter_generics(&parse_quote!(<A, B = Bad<'_, A>>), |_| ());
    });
    assert_eq!(
        messages(leaker.into_referrer().errors()),
        "`Bad<'_, A>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"
    );
}

// ── recovery ─────────────────────────────────────────────────────────────────────────────────

#[test]
fn the_error_of_an_inner_scope_is_part_of_the_outer_one() {
    // The error of the inner scope is recorded once, in the list of the outermost call: the
    // closure cannot see it, and it is reported all the same.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Rel));
        view.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Bad<'_>))
        });
    });
    let result = leaker.into_referrer();
    assert_eq!(messages(result.errors()).lines().count(), 1);
    assert_eq!(messages(result.errors()), "`Bad<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name");
    assert_eq!(result.recovered().iter().count(), 1);

    // With nothing else in the outer scope, it has the error all the same.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Bad<'_>))
        });
    });
    let result = leaker.into_referrer();
    assert_eq!(messages(result.errors()), "`Bad<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name");
    assert!(result.recovered().is_empty());

    // The errors come in the order in which they were found, those of the inner scopes among the
    // errors of the outer one: before it entered them, in them, after.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Bad0<'_>));
        view.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Bad1<'_>));
            view.enter_generics(&Generics::default(), |view| {
                view.visit_type(&parse_quote!(Bad2<'_>))
            });
            view.visit_type(&parse_quote!(Bad3<'_>));
        });
        view.visit_type(&parse_quote!(Bad4<'_>));
    });
    let result = leaker.into_referrer();
    let heads: Vec<String> = result
        .errors()
        .iter()
        .map(|item| s(&item.syntax).replace(" < '_ >", ""))
        .collect();
    assert_eq!(heads, ["Bad0", "Bad1", "Bad2", "Bad3", "Bad4"]);

    // A scope which succeeds inside one which fails keeps its context, and the scope that fails
    // keeps the entries it found.
    let mut leaker = Leaker::new();
    let mut inner = None;
    leaker.enter_generics(&Generics::default(), |view| {
        inner = Some(
            view.enter_generics(&parse_quote!(<T>), |view| {
                view.visit_type(&parse_quote!(Rel<T>))
            })
            .0,
        );
        view.visit_type(&parse_quote!(Bad<'_>));
    });
    // The next scope takes the next ids.
    let (next, ()) = leaker.enter_generics(&parse_quote!(<U>), |view| {
        view.visit_type(&parse_quote!(RelU<U>))
    });
    assert_ne!(next, inner.unwrap());
    let result = leaker.into_referrer();
    assert_eq!(result.errors().len(), 1);
    let referrer = result.recovered();
    assert_eq!(
        entries(&referrer),
        [e("Rel < T >", "< T >"), e("RelU < U >", "< U >")]
    );
    // The scope's top-level context is a context of its own: it took its id when the scope was
    // left, before the context of the entry `Rel<T>`, which the outermost call records.
    assert_eq!(inner.unwrap(), id(0));
    assert_eq!(common::entry_id(&referrer, 0), id(1));
}

/// `Leaker::enter_generics()` docs: a scope keeps what it recorded when it has errors. The
/// top-level contexts of the scopes inside a scope that fails stay with it, so the Referrer has them
/// all, with the entries of the scope. Audit mutant `rb_leave_top_levels`.
#[test]
fn a_failed_scope_keeps_the_top_levels_of_its_inner_scopes() {
    let mut leaker = Leaker::new();
    let mut ids = Vec::new();
    let (top, ()) = leaker.enter_generics(&parse_quote!(<T>), |view| {
        let (failed, ()) = view.enter_generics(&parse_quote!(<U>), |view| {
            let (v, ()) = view.enter_generics(&parse_quote!(<V>), |view| {
                view.visit_type(&parse_quote!(Rel<V>))
            });
            let (v2, ()) = view.enter_generics(&parse_quote!(<V2>), |view| {
                view.visit_type(&parse_quote!(Rel<V2>))
            });
            ids.extend([v, v2]);
            view.visit_type(&parse_quote!(Rel2<'_>));
        });
        ids.push(failed);
    });
    ids.push(top);
    let result = leaker.into_referrer();
    assert_eq!(result.errors().len(), 1);
    let referrer = result.recovered();
    // The outermost context, the failed scope, and its inner scopes: the ids returned; and the
    // contexts of the two entries, which are not those of the scopes that made them. `Rel2<'_>`
    // is copied as written but is no part (its head alone conflicts), so it adds no context.
    assert_eq!(common::context_ids(&referrer).len(), 6);
    for id in &ids {
        assert!(common::context_ids(&referrer)
            .into_iter()
            .any(|context| context == *id));
    }
    assert_eq!(
        entries(&referrer),
        [e("Rel < V >", "< V >"), e("Rel < V2 >", "< V2 >")]
    );
}

/// `Leaker::enter_generics()` docs: what a failed inner scope found (a cycle of `Self` in its
/// bounds) is an error of the outermost call too. Audit mutant `rb_leave_env_errors`.
#[test]
fn the_cycle_of_a_failed_inner_scope_is_an_error_of_the_outer_one() {
    fn inner<A: Allow>(view: &mut View<'_, '_, A>) {
        // `Self::A0` in a predicate, whose context has the bound `V: ::p::BT1<Rel>` that names a
        // leaked type: a cycle of the inner scope.
        view.enter_trait(
            &parse_quote!(Tr),
            &parse_quote!(<V: ::p::BT1<Rel>>),
            |view| {
                view.visit_where_clause(&parse_quote!(where V: Into<Self::A0>));
            },
        );
    }
    let mut leaker = common::std_leaker();
    leaker.enter_generics(&parse_quote!(<T>), inner);
    let result = leaker.into_referrer();
    assert!(!result.errors().is_empty());
    let found = messages(result.errors());
    // The same scope on its own has the same error.
    let mut leaker = common::std_leaker();
    leaker.enter_generics(&Generics::default(), inner);
    assert_eq!(messages(leaker.into_referrer().errors()), found);
}

/// `Leaker::enter_generics()` docs: the decision that an entry of an external crate is not optional
/// (it is in a bound that would make a cycle) belongs to the scope that made it, and a failed
/// inner scope keeps it: the entry is one in the outer scope only where it is outside the
/// bounds of the failed scope. Audit mutant `rb_leave_not_optional`.
#[test]
fn a_failed_inner_scope_keeps_the_optional_entries_it_decided() {
    let mut leaker = common::std_leaker();
    leaker.enter_generics(&parse_quote!(<T: Fn(Rel)>), |view| {
        view.enter_generics(&parse_quote!(<T: Fn(Rel)>), |view| {
            view.visit_where_clause(&parse_quote!(where ::ext::W<T>: Sized));
            view.visit_type(&parse_quote!(Rel2<'_>));
        });
        view.visit_type(&parse_quote!(::ext::W<T>));
    });
    // The only error is that of the inner scope.
    let result = leaker.into_referrer();
    assert_eq!(result.errors().len(), 1);
    assert_eq!(s(&result.errors()[0].syntax), "Rel2 < '_ >");
    let referrer = result.recovered();
    assert_eq!(common::type_texts(&referrer), Vec::<String>::new());
}

#[test]
fn a_panic_after_a_recovery_rolls_back_the_scope_and_what_it_recovered() {
    // The scope that panics is rolled back whole, with the inner scope that recovered from an
    // error and the errors that it kept. The outer scope that catches the panic goes on, and its
    // errors are its own.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Kept));
        common::panic_message(|| {
            let _ = view.enter_generics(&parse_quote!(<T>), |view| {
                view.visit_type(&parse_quote!(RelLost<T>));
                let _ = view.enter_generics(&Generics::default(), |view| {
                    view.visit_type(&parse_quote!(Bad<'_>));
                });
                panic!("a closure panics");
            });
        });
        view.visit_type(&parse_quote!(Bad2<'_>));
    });
    let result = leaker.into_referrer();
    let err = result.errors();
    assert_eq!(err.len(), 1);
    assert!(messages(err).contains("Bad2"));
    let referrer = result.recovered();
    assert_eq!(entries(&referrer), [e("Kept", "")]);
    // Nothing of the scope that panicked is left, not its context either: the contexts are
    // that of `Kept` and the outer scope's own.
    assert!(!common::types(&referrer).any(|ty| s(ty).contains("RelLost") || s(ty).contains("Bad")));
    assert_eq!(common::context_ids(&referrer), [id(0), id(1)]);
}

// ── a panic in an outermost scope ────────────────────────────────────────────────────────────

/// A Leaker with contexts from earlier calls: a trait, and a struct with other generics.
fn leaker_with_contexts() -> (Leaker, Vec<ContextId>) {
    let mut leaker = Leaker::new();
    let first = leaker.intern_trait(&parse_quote!(
        trait Tr<T> {
            type A: ::p::X<Rel<T>>;
        }
    ));
    let second = leaker.intern_struct(&parse_quote!(
        struct S<U>(Rel2<U>);
    ));
    (leaker, vec![first, second])
}

/// What a scope that panics leaves behind, if the table of contexts were not rolled back: nested
/// scopes with their own contexts.
fn record_and_panic(view: &mut View<'_, '_>, message: &str) {
    view.visit_type(&parse_quote!(RelLost<V>));
    view.enter_generics(&Generics::default(), |_| ());
    view.enter_generics(&parse_quote!(<X, Y>), |_| ());
    panic!("{}", message);
}

/// The ids of the calls after the panic and the Referrer, with the panic (or without).
fn after_a_panic(panic: bool) -> (Vec<ContextId>, Referrer) {
    let (mut leaker, mut ids) = leaker_with_contexts();
    if panic {
        // A scope of each kind panics, and nothing of it is left.
        for kind in KINDS {
            let message = common::panic_message(|| {
                let _ = enter!(leaker, kind, &parse_quote!(<V>), |view| {
                    record_and_panic(view, "an outermost closure panics")
                });
            });
            assert_eq!(message, "an outermost closure panics", "{}", kind);
        }
    }
    // New contexts get the numbers they would get without the panic.
    ids.push(leaker.intern_struct(&parse_quote!(
        struct S3<W>(Rel3<W>);
    )));
    ids.push(
        leaker
            .enter_generics(&Generics::default(), |view| {
                view.visit_type(&parse_quote!(Rel4))
            })
            .0,
    );
    // The context of the earlier trait is still there: the same generics share it.
    ids.push(leaker.intern_struct(&parse_quote!(
        struct Again<T>(Rel5<T>);
    )));
    let result = leaker.into_referrer();
    result.clone().clean();
    (ids, result)
}

#[test]
fn a_panic_in_an_outermost_scope_keeps_the_earlier_contexts_and_ids() {
    let (ids, result) = after_a_panic(true);
    let (expected_ids, expected) = after_a_panic(false);
    let (referrer, expected) = (result.clone().clean(), expected.clean());
    assert_eq!(ids, expected_ids);
    assert_eq!(referrer, expected);
    assert_eq!(
        referrer.to_token_stream().to_string(),
        expected.to_token_stream().to_string()
    );
    // The earlier calls, then the new ones in order, and then `<T>` of the trait again.
    assert_eq!(ids, [id(1), id(3), id(5), id(7), id(1)]);
    // Each of the first four is the generics of its call as declared, taken after the context of
    // the entry that uses the same generics (0, 2, 4 and 6).
    let at = |text: &str| {
        common::types(&referrer)
            .position(|ty| s(ty) == text)
            .unwrap()
    };
    for (top, entry, ty, generics) in [
        (ids[0], 0, "Rel < T >", "< T >"),
        (ids[1], 2, "Rel2 < U >", "< U >"),
        (ids[2], 4, "Rel3 < W >", "< W >"),
        (ids[3], 6, "Rel4", ""),
    ] {
        assert_eq!(common::entry_id(&referrer, at(ty)), id(entry), "{}", ty);
        assert_eq!(top, id(entry + 1), "{}", ty);
        assert_eq!(s(&common::entry(&referrer, at(ty)).generics), generics);
    }
    assert_eq!(
        entries(&referrer),
        [
            e("Rel < T >", "< T >"),
            e("Rel5 < T >", "< T >"),
            e("Rel2 < U >", "< U >"),
            e("Rel3 < W >", "< W >"),
            e("Rel4", ""),
        ]
    );
}

/// A nested panic that nothing in the outermost scope catches ends at the Leaker. The payload is
/// the one of the closure, and the Leaker is as if the scope had not been entered.
fn after_a_nested_panic(panic: bool) -> (Vec<ContextId>, Referrer) {
    let (mut leaker, mut ids) = leaker_with_contexts();
    if panic {
        let message = common::panic_message(|| {
            let _ = leaker.enter_generics(&parse_quote!(<V>), |view| {
                view.visit_type(&parse_quote!(RelOuter<V>));
                view.enter_generics(&Generics::default(), |_| ());
                let _ = view.enter_type(&common::ident("N"), &parse_quote!(<N>), |view| {
                    view.visit_type(&parse_quote!(RelNested<N>));
                    // Two levels down: the scopes around are left in turn.
                    let _ = view.enter_impl(
                        &parse_quote!(<I>),
                        &parse_quote!(::p::W<I>),
                        None,
                        |view| record_and_panic(view, "a nested closure panics"),
                    );
                    unreachable!("the panic goes through the scopes around");
                });
                unreachable!("the panic goes through the scopes around");
            });
        });
        assert_eq!(message, "a nested closure panics");
    }
    ids.push(leaker.intern_struct(&parse_quote!(
        struct S3<W>(Rel3<W>);
    )));
    ids.push(
        leaker
            .enter_generics(&parse_quote!(<V>), |view| {
                view.visit_type(&parse_quote!(RelOuter<V>))
            })
            .0,
    );
    (ids, leaker.into_referrer().clean())
}

#[test]
fn a_nested_panic_not_caught_in_an_outermost_scope_ends_at_the_leaker_with_its_contexts() {
    let (ids, referrer) = after_a_nested_panic(true);
    let (expected_ids, expected) = after_a_nested_panic(false);
    assert_eq!(ids, expected_ids);
    assert_eq!(referrer, expected);
    // Each call takes the id of its generics after the context of its entry.
    assert_eq!(ids, [id(1), id(3), id(5), id(7)]);
    assert_eq!(
        entries(&referrer),
        [
            e("Rel < T >", "< T >"),
            e("Rel2 < U >", "< U >"),
            e("Rel3 < W >", "< W >"),
            e("RelOuter < V >", "< V >"),
        ]
    );
}

// ── `Self` in the generics of a scope ────────────────────────────────────────────────────────

/// The relative paths of the errors, as text, in order.
fn paths_of(err: &[ErrorItem]) -> Vec<String> {
    err.iter().flat_map(common::path_texts).collect()
}

#[test]
fn self_in_the_generics_of_a_scope_which_has_none_keeps_the_types_that_use_them_from_being_leaked()
{
    let with_where = |generics: &str, where_clause: &str| -> Generics {
        let mut generics: Generics = parse_str(generics).unwrap();
        generics.where_clause = Some(parse_str(where_clause).unwrap());
        generics
    };
    // The generics, a type that uses them, and whether a trait is fine with them (not with the
    // default, which cannot depend on its `Self`).
    let cases: Vec<(Generics, Type, bool)> = vec![
        (
            parse_quote!(<T: ::p::Tr<Self>>),
            parse_quote!(Wrap<T>),
            true,
        ),
        (
            parse_quote!(<T: ::p::Tr<Self::Item>>),
            parse_quote!(Wrap<T>),
            true,
        ),
        (
            parse_quote!(<T: ::p::Tr<Item = Self>>),
            parse_quote!(Wrap<T>),
            true,
        ),
        (parse_quote!(<T = Rel<Self>>), parse_quote!(Wrap<T>), false),
        (
            with_where("<U>", "where U: ::p::Tr<Self>"),
            parse_quote!(Wrap<U>),
            true,
        ),
        (
            with_where("<'a, T: 'a>", "where Self: 'a"),
            parse_quote!(Wrap<&'a T>),
            true,
        ),
    ];
    for (generics, user, declared_ok) in &cases {
        let text = s(generics);
        // On the Leaker, with nothing visited: nothing is reported, the default neither (rustc
        // reports its `Self`).
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_generics(generics, |_| ());
        });
        assert_eq!(paths_of(result.errors()), Vec::<&str>::new(), "{}", text);
        // The type that uses the generics is no entry, with no error: a bound that names `Self`
        // keeps it from being leaked. A default is no bound: the type that uses the parameter is an
        // entry, and the default is written as written. A predicate on `Self` is in no context of a
        // type that does not name `Self` (F143): the type is an entry too.
        let has_default = s(generics).contains("= Rel < Self >");
        let on_self = s(&generics.where_clause).contains("Self : 'a");
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_generics(generics, |view| {
                view.visit_type(user);
                view.visit_type(&parse_quote!(Rel));
            });
        });
        let left = if has_default {
            vec![e("Wrap < T >", "< T >"), e("Rel", "")]
        } else if on_self {
            vec![e("Wrap < & 'a T >", "< 'a , T : 'a >"), e("Rel", "")]
        } else {
            vec![e("Rel", "")]
        };
        assert_eq!(paths_of(result.errors()), Vec::<&str>::new(), "{}", text);
        assert_eq!(entries(&result.recovered()), left, "{}", text);
        // In a scope nested in one which has no `Self` either, with the type visited: the one
        // around goes on, with its entry.
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_generics(&Generics::default(), |view| {
                view.enter_generics(generics, |view| view.visit_type(user));
                view.visit_type(&parse_quote!(Rel));
            });
        });
        assert_eq!(paths_of(result.errors()), Vec::<&str>::new(), "{}", text);
        assert_eq!(entries(&result.recovered()), left, "{}", text);
        // The scopes which declare `Self` have a meaning for it, so they are fine. A default that
        // names it is an error in a trait (its entry needs the trait), and no error in a struct or
        // an impl (rustc refuses it there, E0735).
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_type(&common::ident("S"), generics, |_| ());
        });
        assert!(result.errors().is_empty(), "{}", text);
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_trait(&common::ident("Tr"), generics, |_| ());
        });
        assert_eq!(result.errors().is_empty(), *declared_ok, "{}", text);
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_impl(generics, &parse_quote!(::p::W), None, |_| ());
        });
        assert!(result.errors().is_empty(), "{}", text);
        // The generics nested in one of them keep it.
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_trait(&common::ident("Tr"), &Generics::default(), |view| {
                view.enter_generics(generics, |_| ());
            });
        });
        assert_eq!(result.errors().is_empty(), *declared_ok, "{}", text);
        let result = common::run(Leaker::new(), |leaker| {
            leaker.enter_type(&common::ident("S"), &Generics::default(), |view| {
                view.enter_generics(generics, |_| ());
            });
        });
        assert!(result.errors().is_empty(), "{}", text);
    }
}

// ── `Self` of a nested item ──────────────────────────────────────────────────────────────────

#[test]
fn a_nested_item_has_a_self_of_its_own() {
    let items: Vec<Item> = vec![
        parse_quote!(
            trait Tr {
                fn f(&self) -> Rel<Self>;
            }
        ),
        parse_quote!(
            struct X(Rel<Self>);
        ),
        parse_quote!(
            enum E {
                A(Rel<Self>),
            }
        ),
        parse_quote!(
            union U {
                a: Rel<Self>,
            }
        ),
        parse_quote!(
            impl ::p::W {
                fn f(&self) -> Rel<Self> {
                    loop {}
                }
            }
        ),
    ];
    for item in &items {
        let text = s(item);
        // In a scope of a type: nested in generics, directly, and inside several of them.
        let mut leaker = Leaker::new();
        leaker.enter_type(&common::ident("S"), &Generics::default(), |view| {
            view.enter_generics(&Generics::default(), |view| view.visit_item(item));
            view.visit_item(item);
            view.enter_generics(&Generics::default(), |view| {
                view.enter_generics(&Generics::default(), |view| view.visit_item(item));
            });
        });
        let result = leaker.into_referrer();
        assert!(
            result.errors().is_empty(),
            "{}: {}",
            text,
            messages(result.errors())
        );
        let referrer = result.clean();
        assert!(
            (0..referrer.iter().count()).any(|ix| common::entry(&referrer, ix).self_ty.is_some()),
            "{}",
            text
        );
        // The `Self` of the entries is the item's, not that of the scope around (`S`).
        assert!(
            (0..referrer.iter().count()).all(|ix| common::self_of(&referrer, ix) != "Self = S"),
            "{}",
            text
        );
        // In the other scopes.
        for scope in 0..3 {
            let result = common::run(Leaker::new(), |leaker| match scope {
                0 => {
                    leaker.enter_type(&common::ident("S"), &Generics::default(), |view| {
                        view.visit_item(item)
                    });
                }
                1 => {
                    leaker.enter_impl(&Generics::default(), &parse_quote!(::p::W), None, |view| {
                        view.visit_item(item)
                    });
                }
                _ => {
                    leaker.enter_trait(&common::ident("S"), &Generics::default(), |view| {
                        view.visit_item(item)
                    });
                }
            });
            assert!(result.errors().is_empty(), "{}: {:?}", text, result);
        }
    }
    // The `Self` of the scope itself is the scope's again after the nested items.
    let mut leaker = Leaker::new();
    leaker.enter_type(&common::ident("S"), &Generics::default(), |view| {
        view.visit_item(&items[0]);
        view.visit_type(&parse_quote!(Rel2<Self>));
    });
    let referrer = leaker.into_referrer().clean();
    let rel2 = common::types(&referrer)
        .position(|ty| s(ty) == "Rel2 < Self >")
        .unwrap();
    assert_eq!(common::self_of(&referrer, rel2), "Self = S");
    // A function does not declare `Self`, so it is the one of the scope around.
    let mut leaker = Leaker::new();
    leaker.enter_impl(&Generics::default(), &parse_quote!(::p::W), None, |view| {
        view.visit_item(&parse_quote!(
            fn f() -> Rel<Self> {
                loop {}
            }
        ));
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(entries(&referrer), [e("Rel < Self >", "")]);
    assert_eq!(common::self_of(&referrer, 0), "Self = :: p :: W");
}

// ── a function as the analyzed item, and `Visit::visit_signature()` ──────────────────────────

#[test]
fn visit_signature_is_visit_item_of_a_nested_function() {
    // The signature is analyzed like the one of a function which is nested in the scope: the
    // generics are local, and the bounds and the types are those of the signature.
    let item: ItemFn = parse_quote!(
        fn f<'a, T: ::p::Bound<Rel>>(x: &'a Rel2<T>, y: Rel3) -> Rel4<'a, T> {
            loop {}
        }
    );
    let by_signature = {
        let mut leaker = Leaker::with_rule(Rules::new().bare_types());
        leaker.enter_generics(&Generics::default(), |view| view.visit_signature(&item.sig));
        leaker.into_referrer().clean()
    };
    let by_item = {
        let mut leaker = Leaker::with_rule(Rules::new().bare_types());
        leaker.enter_generics(&Generics::default(), |view| {
            view.visit_item(&Item::Fn(item.clone()))
        });
        leaker.into_referrer().clean()
    };
    assert_eq!(by_signature, by_item);
    assert_eq!(by_signature.iter().count(), 4);
    // A relative bound is an error, like the bounds of a method.
    let bad: Signature = parse_quote!(fn f<T: Relative>(x: T));
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_generics(&Generics::default(), |view| view.visit_signature(&bad));
    let result = leaker.into_referrer();
    let err = result.errors();
    assert_eq!(
        messages(err),
        "`Relative` is a trait path, and a Repeater carries types only"
    );
    // The receiver is `Self`, which the scope has to declare.
    let method: Signature = parse_quote!(fn f(&self) -> Rel);
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_generics(&Generics::default(), |view| view.visit_signature(&method));
    let result = leaker.into_referrer();
    assert!(result.errors().is_empty());
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_trait(&common::ident("Tr"), &Generics::default(), |view| {
        view.visit_signature(&method)
    });
    assert_eq!(leaker.into_referrer().clean().iter().count(), 1);
}

#[test]
fn the_signature_of_a_foreign_function_declares_nothing() {
    // It is not a method: the lifetime of its signature is not declared, so it is not checked for
    // E0195 (as `Visit::visit_signature()` does for a method).
    let item: Item = parse_quote!(
        extern "C" {
            fn f<'b>(x: ::p::W<'b, dyn RelTr>) -> &'b ();
        }
    );
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        [e("& 'b ()", ""), e(":: p :: W < 'b , dyn RelTr >", "")]
    );
}

// ── the root of a trait bound ────────────────────────────────────────────────────────────────

#[test]
fn visit_path_at_the_root_analyzes_the_arguments_and_does_not_check_the_path() {
    // `Visit::visit_path()` outside a type: the path is not leaked, the types in its arguments are.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&parse_quote!(<T>), |view| {
        view.visit_path(&parse_quote!(::p::Tr<Rel<T>>));
        view.visit_path(&parse_quote!(::core::marker::Copy));
        view.visit_path(&parse_quote!(::p::Tr<Rel2>));
    });
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        [e("Rel < T >", "< T >"), e("Rel2", "")]
    );
    // It does not check it: a relative path, or `Self` where it has no meaning, is no error.
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_path(&parse_quote!(Tr<Rel>));
        view.visit_path(&parse_quote!(m::Tr<Rel2>));
        view.visit_path(&parse_quote!(self::Tr));
        view.visit_path(&parse_quote!(Self::X));
    });
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        [e("Rel", ""), e("Rel2", "")]
    );
    let mut leaker = Leaker::new();
    leaker.enter_trait(&common::ident("Tr"), &Generics::default(), |view| {
        view.visit_path(&parse_quote!(Self::X))
    });
    assert!(leaker.into_referrer().clean().is_empty());
}

#[test]
fn visit_type_param_bound_checks_the_root_of_a_trait_bound() {
    // A portable path is fine, and its arguments are analyzed.
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_generics(&parse_quote!(<T>), |view| {
        view.visit_type_param_bound(&parse_quote!(::p::Tr<Rel<T>>));
        view.visit_type_param_bound(&parse_quote!(::core::marker::Copy));
        view.visit_type_param_bound(&parse_quote!(::p::Tr<Rel2>));
    });
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        [e("Rel < T >", "< T >"), e("Rel2", "")]
    );
    // A relative path is not, whatever it is.
    for path in [
        parse_quote!(Tr),
        parse_quote!(Tr<Rel>),
        parse_quote!(m::Tr),
        parse_quote!(self::Tr),
        parse_quote!(super::Tr),
    ] {
        let path: Path = path;
        let mut leaker = Leaker::with_rule(Rules::new().bare_types());
        leaker.enter_generics(&Generics::default(), |view| {
            view.visit_type_param_bound(&parse_quote!(#path))
        });
        let result = leaker.into_referrer();
        let err = result.errors();
        // The error is about the path of the trait, at the root.
        assert_eq!(
            messages(err),
            format!(
                "`{}` is a trait path, and a Repeater carries types only",
                s(&path).replace(' ', "")
            ),
            "{}",
            s(&path)
        );
        // The bound has no entry: the scope keeps the context of its generics only.
        if path.segments.last().unwrap().arguments.is_none() {
            assert!(result.recovered().is_empty(), "{}", s(&path));
        }
    }
    // `Self` at the root is no error where it has no meaning (rustc reports it), and in the scope of
    // an item it is a path of the type context (a trait is not an associated type).
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type_param_bound(&parse_quote!(Self::X))
    });
    let result = leaker.into_referrer();
    assert!(result.errors().is_empty());
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_trait(&common::ident("Tr"), &Generics::default(), |view| {
        view.visit_type_param_bound(&parse_quote!(Self::X))
    });
    let result = leaker.into_referrer();
    let err = result.errors();
    assert!(
        messages(err).starts_with("`Self::X` is a trait path, and a Repeater carries types only")
    );
}

#[test]
fn an_impl_checks_the_path_of_its_trait_on_entering_the_scope() {
    // The path of the trait of an impl is checked like a bound
    // (`impl_trait_path_is_checked_like_a_bound` in tests/leaker/leaker.rs). The check comes
    // first, before what is visited of the impl, and the arguments of the trait are analyzed once
    // (`Rel` is one entry).
    let item: ItemImpl = parse_quote!(
        impl<T: Rel3> m::Tr<Rel> for W<T> {
            type A = Rel4<'_>;
        }
    );
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.intern_impl(&item);
    let result = leaker.into_referrer();
    let err = result.errors();
    assert_eq!(
        messages(err),
        "`m::Tr<Rel>` is a trait path, and a Repeater carries types only\n`Rel3` is a trait path, and a Repeater carries types only\n\
         `Rel4<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"
    );
    // `enter_impl()` checks the trait it is given (F58 in tests/findings/findings.rs). Without a
    // trait (an inherent impl), the caller visits the bound to check the path.
    let item: ItemImpl = parse_quote!(impl Tr<Rel> for W {});
    let (_, trait_path, _) = item.trait_.as_ref().unwrap();
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_impl(&item.generics, &item.self_ty, None, |view| {
        view.visit_type_param_bound(&parse_quote!(#trait_path))
    });
    let result = leaker.into_referrer();
    let err = result.errors();
    assert_eq!(
        messages(err),
        "`Tr<Rel>` is a trait path, and a Repeater carries types only"
    );
    // The same path visited as `Visit::visit_path()` is not checked.
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    leaker.enter_impl(&item.generics, &item.self_ty, None, |view| {
        view.visit_path(trait_path)
    });
    assert_eq!(entries(&leaker.into_referrer().clean()), [e("Rel", "")]);
}

/// `Visit::visit_item_impl()` of the view of `enter_impl()`, entered for the impl, gives the result
/// of `intern_impl()`: the trait that the scope checked is not checked again.
#[test]
fn the_impl_that_enter_impl_is_for_gives_the_result_of_intern_impl() {
    use syn::visit::Visit;
    let items: Vec<ItemImpl> = vec![
        parse_quote!(
            impl<T, const N: usize> RelTr<N, Rel<T>> for ::p::S<T> {
                fn f(&self) -> Rel2<T> {
                    loop {}
                }
            }
        ),
        parse_quote!(
            impl<T> RelTr<Rel<T>> for ::p::S<T> {}
        ),
        parse_quote!(
            impl<T, const N: usize> ::p::Tr<N> for ::p::S<T> where T: RelB {}
        ),
    ];
    for item in &items {
        let mut leaker = common::std_leaker();
        leaker.intern_impl(item);
        let interned = leaker.into_referrer();
        let mut leaker = common::std_leaker();
        let trait_path = item.trait_.as_ref().map(|(_, path, _)| path);
        leaker.enter_impl(&item.generics, &item.self_ty, trait_path, |view| {
            view.visit_item_impl(item)
        });
        let visited = leaker.into_referrer();
        assert_eq!(s(&visited), s(&interned), "{}", s(item));
    }
}

// ── the layers of the item scopes ────────────────────────────────────────────────────────────
//
// `enter_type()`, `enter_impl()` and `enter_trait()` are the scope of the item around
// `enter_generics()` of its generics: what they return, record and roll back is what
// `enter_generics()` does, plus what the item declares (`Self`). The
// expected values below were taken from the scopes before they were composed that way, so they pin
// what has not changed: the entries, the panics and what `Self` means. The ids moved when the
// generics of a scope as declared became a context of their own (numbered when the scope is left:
// a nested one before the contexts of the entries, the outermost one after them). A scope that
// finds errors keeps its corrected Referrer, and its errors are recorded once, in place, in the list
// of the outermost call (`Leaker::into_referrer()`).

/// The errors of a call, as a string: `ok` if there are none.
fn outcome(errors: &[ErrorItem]) -> String {
    if errors.is_empty() {
        "ok".to_string()
    } else {
        messages(errors).replace('\n', " / ")
    }
}

/// `name: outcome (entries)` of what `run` does on a new Leaker.
fn line(name: String, run: &dyn Fn(&mut Leaker)) -> String {
    let mut leaker = Leaker::new();
    run(&mut leaker);
    let result = leaker.into_referrer();
    let outcome = outcome(result.errors());
    let count = result.recovered().iter().count();
    format!("{}: {} ({})", name, outcome, count)
}

/// Everything the Referrer says of the contexts of the entries and of the entries, with the ids
/// the calls returned. A context that no entry has (a scope's with no entry in it) is not seen, but
/// for its id, which the ids of the others skip.
fn dump(result: &Referrer, ids: &[(&str, ContextId)]) -> String {
    let referrer = &result.clone().recovered();
    let mut lines = Vec::new();
    for (name, id) in ids {
        lines.push(format!("id {} = {}", name, id.index()));
    }
    let entry_ids = common::serialized_ids(referrer).entries;
    for context in common::context_ids(referrer) {
        let ix = match entry_ids.iter().position(|entry| *entry == context) {
            Some(ix) => ix,
            None => continue,
        };
        let found = common::entry(referrer, ix);
        let self_ty = common::self_text(found);
        lines.push(format!(
            "context {}: {} ; {}",
            context.index(),
            s(&found.generics),
            self_ty
        ));
    }
    for (ix, ty) in common::types(referrer).enumerate() {
        lines.push(format!(
            "entry {}: {} in {}",
            ix,
            s(ty),
            common::entry_id(referrer, ix)
        ));
    }
    lines.join("\n")
}

/// Asserts that `actual` is `expected` (see the module).
fn pin(name: &str, actual: &str, expected: &str) {
    assert_eq!(actual, expected.trim(), "{}", name);
}

// ── what a scope returns and records ─────────────────────────────────────────────────────────

/// What a scope of an item returns and records when it is the outermost one.
fn root_item(kind: &str) -> String {
    let generics: Generics = parse_quote!(<'a, T: ::p::Tr<Self>, U = Rel0>);
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    let body = |view: &mut View<Rules>| {
        view.visit_type(&parse_quote!(Rel<Self, T>));
        view.visit_type(&parse_quote!(Rel2<&'a U>));
        view.visit_type(&parse_quote!(Rel3));
        view.visit_type_param_bound(&parse_quote!(::p::Tr<Rel4>));
        view.visit_where_clause(&parse_quote!(where T: ::p::Tr2<Rel5>));
        7
    };
    let (id, value) = enter!(leaker, kind, &generics, body);
    assert_eq!(value, 7);
    let result = leaker.into_referrer();
    let referrer = result.clone().clean();
    // The top-level context has no entry, so its declaration is read from the last group.
    let text = referrer.to_token_stream().to_string();
    let declared = &text[text.rfind("declared").unwrap()..];
    format!("{}\ntop {}", dump(&result, &[("top", id)]), declared)
}

#[test]
fn the_outermost_scope_of_an_item_returns_the_generics_context() {
    // A struct, an enum and a union declare the same `Self`, and the same contexts.
    for (kind, self_ty, declared) in [
        (
            "struct",
            "Self = S < 'a , T , U >",
            "Self = S < 'a , T , U >",
        ),
        ("enum", "Self = S < 'a , T , U >", "Self = S < 'a , T , U >"),
        (
            "union",
            "Self = S < 'a , T , U >",
            "Self = S < 'a , T , U >",
        ),
        (
            "impl",
            "Self = :: p :: W < 'a , T , U >",
            "Self = :: p :: W < 'a , T , U >",
        ),
        ("trait", "Self: S < 'a , T , U >", "Self : S < 'a , T , U >"),
    ] {
        let expected = ROOT_ITEM
            .replace("{self}", self_ty)
            .replace("{declared}", declared);
        pin(&format!("root_item {}", kind), &root_item(kind), &expected);
    }
}

/// The scopes of the items, with `{self}` and `{declared}` for what the item declares as `Self`, in
/// its context and in its declaration.
const ROOT_ITEM: &str = r#"
id top = 3
context 0: < 'a , T : :: p :: Tr < Self > , U > ; {self}
context 1: < 'a , U : 'a > ; -
context 2:  ; -
entry 0: Rel < Self , T > in 0
entry 1: Rel2 < & 'a U > in 1
entry 2: Rel0 in 2
entry 3: Rel3 in 2
entry 4: Rel4 in 2
entry 5: Rel5 in 2
top declared < 'a , T : :: p :: Tr < Self > , U = Rel0 > ; {declared} ; ()
"#;

/// The ids of several scopes in one: the generics of a scope as declared are a context of its own,
/// numbered when the scope is left; the contexts of the entries (with `Self` if the entry names
/// it) are numbered after them, when the outermost call is recorded, and the outermost scope takes
/// the last id.
fn nested_ids() -> String {
    let mut leaker = Leaker::new();
    let s_ident = common::ident("S");
    let mut ids = Vec::new();
    let (top, ()) = leaker.enter_generics(&parse_quote!(<X>), |view| {
        let generics: Generics = parse_quote!(<U>);
        let (a, ()) = view.enter_type(&s_ident, &generics, |view| {
            view.visit_type(&parse_quote!(Rel<Self, U>))
        });
        // The same generics, but another `Self`, which an entry names: another context. (`d`
        // below has no entry that names `Self`, so its context has none either.)
        let (b, ()) = view.enter_type(&common::ident("E"), &generics, |view| {
            view.visit_type(&parse_quote!(Rel<Self, U>))
        });
        let (c, ()) = view.enter_type(&common::ident("Un"), &parse_quote!(<'a>), |view| {
            view.visit_type(&parse_quote!(Rel2<&'a ()>))
        });
        let (m, inner) = view.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Rel3));
            view.enter_type(&common::ident("S2"), &parse_quote!(<V>), |view| {
                view.visit_type(&parse_quote!(Rel4<Self, V>))
            })
            .0
        });
        let (m2, ()) = view.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Rel3))
        });
        // After them, a scope is numbered as before.
        let (d, ()) = view.enter_type(&s_ident, &generics, |_| ());
        let (e, ()) = view.enter_impl(&generics, &parse_quote!(::p::Wrap<U>), None, |view| {
            view.visit_type(&parse_quote!(Rel6<Self, U>))
        });
        let (f, ()) = view.enter_trait(&common::ident("Tr"), &generics, |view| {
            view.visit_type(&parse_quote!(Rel7<U>));
            // A trait inside a scope inside a trait.
            view.enter_generics(&Generics::default(), |view| {
                view.enter_trait(&common::ident("Tr2"), &parse_quote!(<W>), |view| {
                    view.visit_type(&parse_quote!(Rel8<Self, W>))
                });
            });
        });
        // A scope without generics of its own: the ones around stay in scope.
        let (m3, ()) = view.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Rel5<X>))
        });
        ids.extend([
            ("a", a),
            ("b", b),
            ("c", c),
            ("m", m),
            ("inner", inner),
            ("m2", m2),
            ("d", d),
            ("e", e),
            ("f", f),
            ("m3", m3),
        ]);
    });
    ids.push(("top", top));
    let result = leaker.into_referrer();
    result.clone().clean();
    dump(&result, &ids)
}

const NESTED_IDS: &str = r#"
id a = 0
id b = 1
id c = 2
id m = 4
id inner = 3
id m2 = 4
id d = 5
id e = 6
id f = 9
id m3 = 4
id top = 19
context 10: < U > ; Self = S < U >
context 11: < U > ; Self = E < U >
context 12: < 'a > ; -
context 13:  ; -
context 14: < V > ; Self = S2 < V >
context 15: < U > ; Self = :: p :: Wrap < U >
context 16: < U > ; -
context 17: < W > ; Self: Tr2 < W >
context 18: < X > ; -
entry 0: Rel < Self , U > in 10
entry 1: Rel < Self , U > in 11
entry 2: Rel2 < & 'a () > in 12
entry 3: Rel3 in 13
entry 4: Rel4 < Self , V > in 14
entry 5: Rel6 < Self , U > in 15
entry 6: Rel7 < U > in 16
entry 7: Rel8 < Self , W > in 17
entry 8: Rel5 < X > in 18
"#;

#[test]
fn nested_scopes_of_items_and_generics_take_the_same_ids() {
    pin("nested_ids", &nested_ids(), NESTED_IDS);
}

// ── a scope which fails keeps its corrected Referrer ─────────────────────────────────────────

/// The generics of a scope whose default is not internable (an error found when the scope is left).
fn bad_generics() -> Generics {
    parse_quote!(<A, B = Bad<'_, A>>)
}

/// Accepts the errors of the scope which fails in `failing()`.
fn accept_failing(result: Referrer) -> Referrer {
    result
        .accept_syntax(&quote!(Bad1<'_>))
        .accept_syntax(&quote!(Bad<'_, A>))
}

/// Enters a scope with a scope around which succeeds, one which does not if `fail` (`kind` is the
/// scope), and one which succeeds. Returns the Referrer, and the ids `outer`, `first` and `last`.
fn failing(kind: &str, fail: bool) -> (Referrer, [(&'static str, ContextId); 3]) {
    let mut leaker = Leaker::new();
    let (outer, (first, last)) = leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Rel));
        let (first, ()) = view.enter_type(&common::ident("F"), &parse_quote!(<A>), |view| {
            view.visit_type(&parse_quote!(RelA<Self, A>));
        });
        if fail {
            // A scope, which takes an id, a scope which succeeds, a type which does not, and
            // the generics, whose default does not either.
            let body = |view: &mut View| {
                view.visit_type(&parse_quote!(RelU<Self, A>));
                view.enter_generics(&Generics::default(), |view| {
                    view.visit_type(&parse_quote!(RelM))
                });
                view.enter_type(&common::ident("Lost"), &parse_quote!(<W>), |_| ());
                view.visit_type(&parse_quote!(Bad1<'_>));
            };
            enter!(view, kind, &bad_generics(), body);
        }
        let (last, ()) = view.enter_type(&common::ident("L"), &parse_quote!(<C>), |view| {
            view.visit_type(&parse_quote!(RelC<Self, C>));
            view.enter_generics(&Generics::default(), |view| {
                view.visit_type(&parse_quote!(RelK))
            });
        });
        (first, last)
    });
    (
        leaker.into_referrer(),
        [("outer", outer), ("first", first), ("last", last)],
    )
}

#[test]
fn a_failing_scope_of_an_item_or_generics_keeps_its_corrected_referrer() {
    let (result, ids) = failing("struct", false);
    assert!(result.errors().is_empty());
    let ok = dump(&result, &ids);
    pin("failing ok", &ok, FAILING_OK);
    let mut kept = String::new();
    for kind in KINDS {
        let (result, ids) = failing(kind, true);
        let left = dump(&result, &ids);
        if kind == "struct" {
            kept = left.clone();
        }
        // The scope keeps what it recorded, and the ids it took (the contexts of the types and of
        // the generics). It is more than there is without the scope. Accepting the
        // causes of its errors afterwards drops them and changes nothing else.
        let accepted = accept_failing(result.clone());
        assert!(accepted.errors().is_empty(), "{}", kind);
        assert_eq!(dump(&accepted, &ids), left, "{}", kind);
        assert_ne!(left, ok, "{}", kind);
        // The errors are returned once: the type, and the default of the generics.
        assert_eq!(messages(result.errors()), BAD_ERRORS, "{}", kind);
    }
    pin("failing kept", &kept, FAILING_KEPT);
}

const FAILING_KEPT: &str = r#"
id outer = 1
id first = 0
id last = 4
context 5:  ; -
context 6: < A > ; Self = F < A >
context 7: < A , B > ; Self = S < A , B >
context 8: < C > ; Self = L < C >
entry 0: Rel in 5
entry 1: RelK in 5
entry 2: RelM in 5
entry 3: RelA < Self , A > in 6
entry 4: RelU < Self , A > in 7
entry 5: RelC < Self , C > in 8
"#;

const FAILING_OK: &str = r#"
id outer = 1
id first = 0
id last = 2
context 3:  ; -
context 4: < A > ; Self = F < A >
context 5: < C > ; Self = L < C >
entry 0: Rel in 3
entry 1: RelK in 3
entry 2: RelA < Self , A > in 4
entry 3: RelC < Self , C > in 5
"#;
/// The errors of one failing scope: the type, and the default of the generics.
const BAD_ERRORS: &str = "`Bad1<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name\n`Bad<'_, A>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name";

/// A failing outermost scope keeps its corrected Referrer: the ids and the Referrer are the same
/// whatever is accepted afterwards. The errors of the calls are in one list, in the order of the
/// calls.
#[test]
fn a_failing_outermost_scope_of_each_kind_keeps_its_corrected_referrer() {
    let mut leaker = Leaker::new();
    let mut ids = Vec::new();
    for kind in KINDS {
        let body = |view: &mut View| {
            view.visit_type(&parse_quote!(RelKept<Self, A>));
            view.enter_generics(&Generics::default(), |view| {
                view.visit_type(&parse_quote!(RelM))
            });
            view.visit_type(&parse_quote!(Bad1<'_>));
        };
        ids.push(enter!(leaker, kind, &bad_generics(), body).0.index());
    }
    // The scope which is entered after them takes the id after theirs.
    let (later, ()) = leaker.enter_generics(&parse_quote!(<L>), |_| ());
    let result = leaker.into_referrer();
    let tokens = result.clone().recovered().to_token_stream().to_string();
    // Accepting the causes drops the errors only.
    let accepted = accept_failing(result.clone());
    assert!(accepted.errors().is_empty());
    assert_eq!(accepted.clean().to_token_stream().to_string(), tokens);
    // The ids are those of the corrected Referrers, whatever is accepted afterwards. The first
    // three declare the same generics and `Self`: one top-level context, numbered after the
    // scope inside and the contexts of the entries of the first.
    assert_eq!(ids, [3, 3, 3, 5, 7, 8]);
    assert_eq!(later.index(), 9);
    assert_eq!(
        messages(result.errors()),
        [BAD_ERRORS; 6].join("\n"),
        "outermost errors"
    );
}

// ── a panic in a scope ───────────────────────────────────────────────────────────────────────

/// A scope of kind `kind` which panics (if `panic`) in a scope of the kind `outer`, which catches
/// it.
fn panicking(outer: &str, kind: &str, panic: bool, mention_self: bool) -> String {
    let mut leaker = Leaker::new();
    let body = |view: &mut View| {
        view.visit_type(&parse_quote!(Rel<T>));
        if panic {
            common::panic_message(|| {
                let body = |view: &mut View| {
                    view.visit_type(&parse_quote!(RelU<Self, U>));
                    view.enter_generics(&Generics::default(), |_| ());
                    view.visit_type(&parse_quote!(Bad<'_>));
                    panic!("a closure panics");
                };
                let _ = enter!(view, kind, &parse_quote!(<U>), body);
            });
        }
        // `U` is not a generic any more, `Self` is the one of the outer scope again.
        view.visit_type(&parse_quote!(Wrap<U, Lost>));
        if mention_self {
            view.visit_type(&parse_quote!(Wrap2<Self>));
        }
        view.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(RelK))
        })
        .0
    };
    let (top, kept) = enter!(leaker, outer, &parse_quote!(<T>), body);
    let result = leaker.into_referrer();
    let errors = result.errors().to_vec();
    let dumped = dump(&result, &[("top", top), ("kept", kept)]);
    if errors.is_empty() {
        dumped
    } else {
        // The scope keeps the corrected Referrer. Its context is the one of the scope around, which
        // is not the same for every kind: the entries are.
        let entries: Vec<&str> = dumped
            .lines()
            .filter(|line| line.starts_with("entry "))
            .collect();
        format!("{}\n--\n{}", messages(&errors), entries.join("\n"))
    }
}

#[test]
fn a_panic_caught_in_a_scope_restores_the_scope_around() {
    for mention_self in [false, true] {
        // Whatever the scope around declares (`Self`), it is as if the scope which panicked had
        // not been entered.
        let mut first = None;
        for outer in KINDS {
            let expected = panicking(outer, "struct", false, mention_self);
            for kind in KINDS {
                assert_eq!(
                    panicking(outer, kind, true, mention_self),
                    expected,
                    "{} {} {}",
                    outer,
                    kind,
                    mention_self
                );
            }
            if mention_self {
                // The context of `Wrap2<Self>` says what `Self` is in the scope around; the
                // generics alone declare none, and the scope which panicked gave it no meaning:
                // no entry, and no error (rustc reports the `Self`).
                let pinned = match outer {
                    "generics" => PANICKING.to_string(),
                    "impl" => PANICKING_SELF.replace("{self}", "Self = :: p :: W < T >"),
                    "trait" => PANICKING_SELF.replace("{self}", "Self: S < T >"),
                    _ => PANICKING_SELF.replace("{self}", "Self = S < T >"),
                };
                pin(
                    &format!("panicking {}, mention_self", outer),
                    &expected,
                    &pinned,
                );
            } else {
                assert_eq!(
                    *first.get_or_insert(expected.clone()),
                    expected,
                    "{}",
                    outer
                );
            }
        }
        if !mention_self {
            pin("panicking", &first.unwrap(), PANICKING);
        }
    }
}

const PANICKING: &str = r#"
id top = 3
id kept = 0
context 1: < T > ; -
context 2:  ; -
entry 0: Rel < T > in 1
entry 1: RelK in 2
entry 2: Wrap < U , Lost > in 2
"#;
const PANICKING_SELF: &str = r#"
id top = 4
id kept = 0
context 1: < T > ; -
context 2:  ; -
context 3: < T > ; {self}
entry 0: Rel < T > in 1
entry 1: RelK in 2
entry 2: Wrap < U , Lost > in 2
entry 3: Wrap2 < Self > in 3
"#;

// ── the generics are declared once ───────────────────────────────────────────────────────────

#[test]
fn a_scope_of_an_item_adds_no_scope_of_its_own() {
    // A function which is the analyzed item is visited in the scope of its generics (`as_item()`),
    // whose generics are those of the Leaker if it is the outermost one: an item is the scope of
    // its generics. The same function nested in a scope has local generics (`nested()`). It is a
    // method of a trait there: the copy of a function item may have `'b` early-bound, and only that
    // of a method is an error for a lifetime that no argument constrains (E0195, F22), which shows
    // that `'b` is local. A method or a signature visited alone is one of a trait, whatever the
    // generics around declare. (A nested function and an inherent impl: F22; `enter_impl()` with or
    // without the trait: F58.)
    let sig: Signature = parse_quote!(fn f<'b>(x: ::p::W<'b, dyn RelTr>) -> &'b ());
    let as_item = |v: &mut View<'_, '_>, sig: &Signature| visit_function(v, sig);
    let nested = |v: &mut View<'_, '_>, sig: &Signature| {
        v.visit_item(&parse_quote!(
            trait Nested {
                #sig;
            }
        ));
    };
    let b: Generics = parse_quote!(<'b>);
    let none = Generics::default();
    let mut lines = Vec::new();
    let mut check = |name: String, run: &dyn Fn(&mut Leaker)| lines.push(line(name, run));
    for kind in ["struct", "impl", "trait", "generics"] {
        check(format!("{} of the generics", kind), &|l| {
            enter!(l, kind, &b, |v| as_item(v, &sig));
        });
        check(format!("{} of others", kind), &|l| {
            enter!(l, kind, &none, |v| nested(v, &sig));
        });
        check(format!("generics, {} of the generics", kind), &|l| {
            l.enter_generics(&b, |v| {
                enter!(v, kind, &b, |v| nested(v, &sig));
            });
        });
    }
    check("generics, function of the generics".to_string(), &|l| {
        l.enter_generics(&none, |v| {
            v.enter_generics(&b, |v| as_item(v, &sig));
        });
    });
    let method: TraitItemFn = parse_quote!(#sig;);
    check("trait, method".to_string(), &|l| {
        l.enter_trait(&common::ident("Tr"), &none, |v| {
            v.visit_trait_item_fn(&method)
        });
    });
    check("trait, signature".to_string(), &|l| {
        l.enter_trait(&common::ident("Tr"), &none, |v| v.visit_signature(&sig));
    });
    check("generics <'a>, signature".to_string(), &|l| {
        l.enter_generics(&parse_quote!(<'a>), |v| v.visit_signature(&sig));
    });
    check("generics of the generics, signature".to_string(), &|l| {
        l.enter_generics(&b, |v| v.visit_signature(&sig));
    });
    pin("signatures", &lines.join("\n"), SIGNATURES);
}

const SIGNATURES: &str = r#"
struct of the generics: ok (1)
struct of others: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics, struct of the generics: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
impl of the generics: ok (1)
impl of others: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics, impl of the generics: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
trait of the generics: ok (1)
trait of others: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics, trait of the generics: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics of the generics: ok (1)
generics of others: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics, generics of the generics: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics, function of the generics: ok (1)
trait, method: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
trait, signature: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics <'a>, signature: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
generics of the generics, signature: `RelTr` leaves the lifetime `'b` of the method unconstrained in the copy (E0195) (0)
"#;

// ── `Self` ───────────────────────────────────────────────────────────────────────────────────

#[test]
fn self_in_the_generics_of_a_scope() {
    let mut lines = Vec::new();
    let mut check = |name: String, run: &dyn Fn(&mut Leaker)| lines.push(line(name, run));
    let none = Generics::default();
    let mut bound: Generics = parse_quote!(<'a, T: ::p::Tr<Self>>);
    bound.where_clause = Some(parse_quote!(where Self: 'a));
    let default: Generics = parse_quote!(<T = Rel<Self>>);
    // It is not where nothing declares it.
    check("generics bound".to_string(), &|l| {
        l.enter_generics(&bound, |_| ());
    });
    check("generics default".to_string(), &|l| {
        l.enter_generics(&default, |_| ());
    });
    for kind in ["struct", "impl", "trait"] {
        // `Self` is declared by the item: it may be in its generics.
        check(format!("{} bound", kind), &|l| {
            enter!(l, kind, &bound, |_| ());
        });
        check(format!("{} default", kind), &|l| {
            enter!(l, kind, &default, |_| ());
        });
        // In a scope nested in one which declares it, it is what it is there.
        check(format!("{}, generics", kind), &|l| {
            enter!(l, kind, &none, |v| {
                v.enter_generics(&bound, |v| v.visit_type(&parse_quote!(Rel<Self>)));
            });
        });
        check(format!("{}, generics default", kind), &|l| {
            enter!(l, kind, &none, |v| {
                v.enter_generics(&default, |_| ());
            });
        });
        // The `Self` of the scope around is restored, and an item sets its own.
        check(format!("{} in {}", kind, kind), &|l| {
            enter!(l, kind, &none, |v| {
                enter!(v, kind, &none, |v| {
                    v.visit_type(&parse_quote!(Rel<Self>))
                });
                enter!(v, kind, &none, |v| {
                    v.visit_type(&parse_quote!(Rel2<Self>))
                });
            });
        });
        check(format!("{}, then", kind), &|l| {
            enter!(l, kind, &none, |v| {
                enter!(v, kind, &none, |_| ());
                v.visit_type(&parse_quote!(Rel<Self>))
            });
        });
        check(format!("{}, item", kind), &|l| {
            enter!(l, kind, &none, |v| {
                v.visit_item(&parse_quote!(
                    struct S {
                        a: Rel<Self>,
                    }
                ));
            });
        });
    }
    pin("self", &lines.join("\n"), SELF);
}

const SELF: &str = r#"
generics bound: ok (0)
generics default: ok (0)
struct bound: ok (0)
struct default: ok (0)
struct, generics: ok (1)
struct, generics default: ok (0)
struct in struct: ok (2)
struct, then: ok (1)
struct, item: ok (1)
impl bound: ok (0)
impl default: ok (0)
impl, generics: ok (1)
impl, generics default: ok (0)
impl in impl: ok (2)
impl, then: ok (1)
impl, item: ok (1)
trait bound: ok (0)
trait default: `Rel<Self>` is in the default of a parameter, and names `Self` (0)
trait, generics: ok (1)
trait, generics default: `Rel<Self>` is in the default of a parameter, and names `Self` (0)
trait in trait: ok (2)
trait, then: ok (1)
trait, item: ok (1)
"#;

// ── the View forwards what the analysis overrides ────────────────────────────────────────────

/// The `Visit` methods of the type `ty` in `source`: written out, or named in the `forward!`
/// list.
fn visit_methods(source: &str, ty: &str) -> std::collections::BTreeSet<String> {
    use proc_macro2::{TokenStream, TokenTree};
    use std::collections::BTreeSet;

    fn idents(tokens: TokenStream, out: &mut BTreeSet<String>) {
        for token in tokens {
            match token {
                TokenTree::Ident(ident) if ident.to_string().starts_with("visit_") => {
                    out.insert(ident.to_string());
                }
                TokenTree::Group(group) => idents(group.stream(), out),
                _ => (),
            }
        }
    }
    let file = parse_file(source).unwrap();
    let mut out = BTreeSet::new();
    for item in file.items {
        let item = match item {
            Item::Impl(item) => item,
            _ => continue,
        };
        let is_visit = matches!(&item.trait_, Some((_, path, _))
            if path.segments.last().map_or(false, |seg| seg.ident == "Visit"));
        let is_ty = matches!(&*item.self_ty, Type::Path(path)
            if path.path.segments.last().map_or(false, |seg| seg.ident == ty));
        if !is_visit || !is_ty {
            continue;
        }
        for item in item.items {
            match item {
                ImplItem::Fn(method) => {
                    out.insert(method.sig.ident.to_string());
                }
                ImplItem::Macro(mac) => idents(mac.mac.tokens, &mut out),
                _ => (),
            }
        }
    }
    out
}

/// The view must forward exactly the methods the analysis overrides: a missing one would bypass
/// the analysis silently, and an extra one is a stale entry.
#[test]
fn the_view_forwards_exactly_the_methods_the_analysis_overrides() {
    let overridden = visit_methods(include_str!("../../src/analyze.rs"), "AnalyzeVisitor");
    let forwarded = visit_methods(include_str!("../../src/view.rs"), "View");
    assert!(!overridden.is_empty(), "the analysis was not found");
    assert!(
        !forwarded.is_empty(),
        "the forwarded methods were not found"
    );
    let missing: Vec<_> = overridden.difference(&forwarded).collect();
    let stale: Vec<_> = forwarded.difference(&overridden).collect();
    assert!(
        missing.is_empty(),
        "overridden by the analysis but not forwarded by the view: {:?}",
        missing
    );
    assert!(
        stale.is_empty(),
        "forwarded by the view but not overridden by the analysis: {:?}",
        stale
    );
}
