//! The bounds of a generic of an outer scope that mention `Self`, used where `Self` is something
//! else: in an item nested in the scope (Rust refuses such nesting, E0401), or in the default of
//! a parameter of a nested scope. The impl of the Repeater cannot write them, so the type is no
//! entry: it is copied as written, with no error. The Referrer finds no context there either.

use crate::common;
use crate::common::Clean;

use common::{messages, s, to_syn_error, Recovered};

use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::quote;
use type_leak::{Leaker, Referrer, View};

/// The entries as `type | generics | Self`.
fn entries(referrer: &Referrer) -> Vec<String> {
    (0..referrer.iter().count())
        .map(|ix| {
            let generics = &common::entry(referrer, ix).generics;
            let where_clause = &generics.where_clause;
            format!(
                "{} | {} | {}",
                s(&common::types(referrer).nth(ix).unwrap()),
                s(&quote!(#generics #where_clause)),
                common::self_of(referrer, ix)
            )
        })
        .collect()
}

fn e(ty: &str, generics: &str, self_ty: &str) -> String {
    format!("{} | {} | {}", ty, generics, self_ty)
}

/// The generics of `struct S<T: ::p::Tr<Self>>`, which mention `Self`.
fn bound() -> Generics {
    parse_quote!(<T: ::p::Tr<Self>>)
}

/// The same bound as a where predicate.
fn predicate() -> Generics {
    let mut generics: Generics = parse_quote!(<T>);
    generics.where_clause = Some(parse_quote!(where T: ::p::Tr<Self>));
    generics
}

// ── the Leaker ───────────────────────────────────────────────────────────────────────────────

#[test]
fn a_bound_on_the_self_of_another_scope_makes_no_entry() {
    // `Rel<T>` uses `T`, whose bound names the `Self` of the scope that declares it, where `Self`
    // is something else: no entry, no error. `Rel2` uses no such generic: an entry.
    let mut self_predicate: Generics = parse_quote!(<T>);
    self_predicate.where_clause = Some(parse_quote!(where Self: ::p::Tr<T>, Self: Sized));
    let associated: Generics = parse_quote!(<T: ::p::Tr<Self::X>>);
    let qualified: Generics = parse_quote!(<T: ::p::Tr<<Self as ::p::Q>::X>>);
    for (name, generics) in [
        ("bound", bound()),
        ("predicate", predicate()),
        ("predicate on Self", self_predicate),
        ("Self::X", associated),
        ("<Self as Q>::X", qualified),
    ] {
        // In an impl nested in the scope, and in a default of a parameter of one.
        fn visit(v: &mut View<'_, '_>) {
            v.enter_impl(&Generics::default(), &parse_quote!(W), None, |v| {
                v.visit_type(&parse_quote!(Rel<T>));
                v.visit_type(&parse_quote!(Rel2));
            });
            v.enter_impl(&parse_quote!(<U = Rel3<T>>), &parse_quote!(W), None, |_| ());
        }
        for kind in ["struct", "impl", "trait"] {
            let mut leaker = Leaker::new();
            match kind {
                "struct" => {
                    leaker.enter_type(&common::ident("S"), &generics, visit);
                }
                "impl" => {
                    leaker.enter_impl(&generics, &parse_quote!(S<T>), None, visit);
                }
                _ => {
                    leaker.enter_trait(&common::ident("Tr"), &generics, visit);
                }
            }
            let result = leaker.into_referrer();
            assert_eq!(messages(result.errors()), "", "{} {}", kind, name);
            assert_eq!(
                entries(&result.clean()),
                [e("Rel2", "", "-")],
                "{} {}",
                kind,
                name
            );
        }
    }
}

#[test]
fn a_scope_which_no_entry_depends_on_does_not_record_self() {
    // No type uses `T`: nothing depends on the `Self` of the struct.
    let mut leaker = Leaker::new();
    let (outer, _) = leaker.enter_type(&common::ident("S"), &bound(), |v| {
        v.enter_impl(&Generics::default(), &parse_quote!(W), None, |v| {
            v.visit_type(&parse_quote!(Rel))
        })
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(entries(&referrer), [e("Rel", "", "-")]);
    assert_ne!(common::entry_id(&referrer, 0), outer);
}

#[test]
fn the_same_type_in_the_scope_itself_keeps_self() {
    // Where `Self` is the one that declares the bound, `Self` is part of the context. In the impl
    // nested in the scope the type is no entry.
    let mut leaker = Leaker::new();
    let (outer, ()) = leaker.enter_type(&common::ident("S"), &bound(), |v| {
        v.visit_type(&parse_quote!(Rel<T>));
        v.enter_impl(&Generics::default(), &parse_quote!(W), None, |v| {
            v.visit_type(&parse_quote!(Rel<T>))
        });
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [e(
            "Rel < T >",
            "< T : :: p :: Tr < Self > >",
            "Self = S < T >"
        )]
    );
    // The scope's own context has the bound as declared and `Self`, and is not the entry's.
    assert_ne!(common::entry_id(&referrer, 0), outer);
    assert!(quote!(#referrer)
        .to_string()
        .ends_with("declared < T : :: p :: Tr < Self > > ; Self = S < T > ; ()"));
}

#[test]
fn the_self_of_a_trait_has_no_name() {
    // The implementor of the trait cannot be written where `Self` is something else: in the items
    // of the scope, and for a where predicate. Rust refuses the nesting (a nested item cannot use
    // a generic of the item around, E0401), so the type is written as written with no error, and
    // it is no entry.
    for (generics, item) in [
        (bound(), parse_quote!(impl ::p::W { fn f(x: Rel<T>) {} })),
        (
            bound(),
            parse_quote!(
                struct V {
                    a: Rel<T>,
                }
            ),
        ),
        (
            predicate(),
            parse_quote!(
                trait Q {
                    fn f(x: Rel<T>);
                }
            ),
        ),
    ] {
        let item: Item = item;
        let mut leaker = Leaker::new();
        leaker.enter_trait(&common::ident("Tr"), &generics, |v| v.visit_item(&item));
        let result = leaker.into_referrer();
        assert_eq!(messages(result.errors()), "", "{}", s(&item));
        let referrer = result.recovered();
        assert!(
            common::types(&referrer).all(|ty| s(&ty) != "Rel < T >"),
            "{}",
            s(&item)
        );
    }
}

#[test]
fn an_unnameable_self_is_no_error_beside_another_conflict() {
    // The bound of `T` cannot be written in the impl: `Rel<T>` is a conflict that rustc reports
    // (E0401), so it has no error. `Other<'_>` beside it has one.
    let mut leaker = Leaker::new();
    let mut checked = None;
    leaker.enter_trait(&common::ident("Tr"), &bound(), |v| {
        v.enter_impl(&Generics::default(), &parse_quote!(W), None, |v| {
            // `View::check()` gives the conflict: `Self` keeps the type from being leaked.
            checked = Some(v.check(&parse_quote!(Rel<T>)));
            v.visit_type(&parse_quote!(Rel<T>));
            v.visit_type(&parse_quote!(Other<'_>));
        })
    });
    let checked = checked.unwrap();
    assert_eq!(
        checked.must.iter().map(s).collect::<Vec<_>>(),
        ["Rel < T >"]
    );
    assert_eq!(
        checked.impossible.iter().map(s).collect::<Vec<_>>(),
        ["Self"]
    );
    assert!(checked.is_own && !checked.optional);
    assert!(checked.headline.is_none());
    let result = leaker.into_referrer();
    assert_eq!(messages(result.errors()), "use absolute path: 'Other<'_>'");
    let message = to_syn_error(result.errors()).to_string();
    assert!(!message.contains("Rel<T>"), "{}", message);
    // The scope around goes on, with nothing recorded.
    assert_eq!(result.recovered().iter().count(), 0);
}

// ── what is unchanged: the same `Self` ───────────────────────────────────────────────────────

#[test]
fn the_same_self_changes_nothing() {
    // A method of the trait, a scope that declares no `Self`, and an impl for the same type: each
    // keeps the `Self` of the scope.
    let mut leaker = Leaker::new();
    leaker.enter_trait(&common::ident("Tr"), &bound(), |v| {
        v.visit_type(&parse_quote!(Rel<T>));
        v.enter_generics(&parse_quote!(<U>), |v| {
            v.visit_type(&parse_quote!(Rel2<T, U>))
        });
        v.visit_item(&parse_quote!(
            fn f(x: Rel3<T>) {}
        ));
    });
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        [
            e("Rel < T >", "< T : :: p :: Tr < Self > >", "Self: Tr < T >"),
            e(
                "Rel3 < T >",
                "< T : :: p :: Tr < Self > >",
                "Self: Tr < T >"
            ),
            e(
                "Rel2 < T , U >",
                "< T : :: p :: Tr < Self > , U >",
                "Self: Tr < T >"
            ),
        ]
    );
    let mut leaker = Leaker::new();
    leaker.enter_type(&common::ident("S"), &bound(), |v| {
        v.enter_impl(&Generics::default(), &parse_quote!(S<T>), None, |v| {
            v.visit_type(&parse_quote!(Rel<T>))
        });
        v.visit_item(&parse_quote!(
            impl S<T> {
                fn f(x: Rel2<T>) {}
            }
        ));
    });
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        [
            e("Rel < T >", "< T : :: p :: Tr < Self > >", "Self = S < T >"),
            e(
                "Rel2 < T >",
                "< T : :: p :: Tr < Self > >",
                "Self = S < T >"
            ),
            // The self type of the nested impl is a type of the scope, written for its `Self`.
            e("S < T >", "< T : :: p :: Tr < Self > >", "Self = S < T >"),
        ]
    );
}

// ── nested items ─────────────────────────────────────────────────────────────────────────────

#[test]
fn the_items_nested_in_a_struct_scope_cannot_use_its_bound() {
    // Each item has a `Self` of its own, so the types that use `T` are no entries. The function
    // has none: its type keeps the `Self` of the scope.
    let mut leaker = Leaker::new();
    let (outer, ()) = leaker.enter_type(&common::ident("S"), &bound(), |v| {
        v.visit_item(&parse_quote!(
            impl ::p::W {
                fn f(x: Rel<T>) {}
            }
        ));
        v.visit_item(&parse_quote!(
            struct V {
                a: Rel2<T>,
            }
        ));
        v.visit_item(&parse_quote!(
            trait Q {
                fn g(x: Rel3<T>);
            }
        ));
        v.visit_item(&parse_quote!(
            fn h(x: Rel4<T>) {}
        ));
        v.visit_item(&parse_quote!(
            enum E {
                A(Rel5<T>),
            }
        ));
    });
    let result = leaker.into_referrer();
    assert_eq!(messages(result.errors()), "");
    let referrer = result.clean();
    assert_eq!(
        entries(&referrer),
        [
            e(
                "Rel4 < T >",
                "< T : :: p :: Tr < Self > >",
                "Self = S < T >"
            ),
            e(":: p :: W", "", "-"),
        ]
    );
    // The scope's own context records `Self` too, and is not the entry's.
    assert_ne!(common::entry_id(&referrer, 0), outer);
    assert!(quote!(#referrer)
        .to_string()
        .ends_with("declared < T : :: p :: Tr < Self > > ; Self = S < T > ; ()"));
}

// ── the defaults of a nested scope ───────────────────────────────────────────────────────────

#[test]
fn a_default_in_a_nested_scope_has_no_self() {
    // A default cannot depend on `Self` (the Repeater impl does not know it), so the bound of `T`
    // names the `Self` of another scope there, whatever the nested scope declares: no entry. A
    // type of the scope itself keeps `Self`.
    let mut leaker = Leaker::new();
    leaker.enter_type(&common::ident("S"), &bound(), |v| {
        v.enter_impl(
            &parse_quote!(<U = Rel<T>>),
            &parse_quote!(S<T>),
            None,
            |_| (),
        );
        v.enter_generics(&parse_quote!(<U = Rel2<T>>), |_| ());
        v.visit_type(&parse_quote!(Rel3<T>));
    });
    let result = leaker.into_referrer();
    assert_eq!(messages(result.errors()), "");
    assert_eq!(
        entries(&result.clean()),
        [e(
            "Rel3 < T >",
            "< T : :: p :: Tr < Self > >",
            "Self = S < T >"
        )]
    );
}

#[test]
fn a_default_with_an_outer_bound_on_the_self_of_a_trait_is_no_entry() {
    // The implementor of the trait cannot be written in a default, nor where `Self` is `W`: the
    // default is written as written, with no error (Rust refuses such nesting, E0401).
    let mut leaker = Leaker::new();
    leaker.enter_trait(&common::ident("Tr"), &bound(), |v| {
        v.enter_impl(&parse_quote!(<U = Rel<T>>), &parse_quote!(W), None, |_| ())
    });
    let result = leaker.into_referrer();
    assert_eq!(messages(result.errors()), "");
    assert_eq!(result.recovered().iter().count(), 0);
    // A scope that declares no `Self` keeps the one of the trait, but a default has none.
    let mut leaker = Leaker::new();
    leaker.enter_trait(&common::ident("Tr"), &bound(), |v| {
        v.enter_generics(&parse_quote!(<U = Rel<T>>), |_| ())
    });
    let result = leaker.into_referrer();
    assert_eq!(messages(result.errors()), "");
    assert_eq!(result.recovered().iter().count(), 0);
}

// ── the Referrer ─────────────────────────────────────────────────────────────────────────────

#[test]
fn the_referrer_writes_the_type_of_a_nested_scope_as_written() {
    // `Rel<T>` of the scope itself is an entry (with `Self`); in the impl nested in it, and in the
    // impl for the same type there, it is written as written.
    let mut leaker = Leaker::new();
    let (outer, ()) = leaker.enter_type(&common::ident("S"), &bound(), |v| {
        v.enter_impl(&Generics::default(), &parse_quote!(W), None, |v| {
            v.visit_type(&parse_quote!(Rel<T>))
        });
        v.visit_type(&parse_quote!(Rel<T>));
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(referrer.iter().count(), 1);
    let copy: ItemImpl = parse_quote!(
        impl<T: ::p::Tr<Self>> Foo for S<T> {
            fn m(x: Rel<T>) {
                impl W {
                    fn f(y: Rel<T>) {}
                }
                impl S<T> {
                    fn g(z: Rel<T>) {}
                }
            }
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<T: ::p::Tr<Self>> Foo for S<T> {
            fn m(x: P<0>) {
                impl W {
                    fn f(y: Rel<T>) {}
                }
                impl S<T> {
                    fn g(z: Rel<T>) {}
                }
            }
        }
    );
    // The same after the Referrer was written and read back.
    let parsed: Referrer = syn::parse2(quote!(#referrer)).unwrap();
    assert_eq!(parsed, referrer);
    for referrer in [referrer, parsed] {
        let mut rewritten = copy.clone();
        common::visitor(&referrer, outer, common::placeholder_unsuffixed)
            .visit_item_impl_mut(&mut rewritten);
        assert_eq!(s(&rewritten), s(&expected));
    }
}

#[test]
fn the_referrer_takes_the_self_of_each_nested_item() {
    // A struct, an enum, a union, a trait and an impl each have a `Self` of their own, which the
    // Referrer takes from the item it visits: the types that use `T` are written as written. The
    // type of another crate (`::p::W`) is an entry.
    let items: Vec<Item> = vec![
        parse_quote!(
            struct V {
                a: Rel<T>,
            }
        ),
        parse_quote!(
            enum E {
                A(Rel2<T>),
            }
        ),
        parse_quote!(
            union U {
                a: Rel3<T>,
            }
        ),
        parse_quote!(
            trait Q {
                fn g(x: Rel4<T>);
            }
        ),
        parse_quote!(
            impl ::p::W {
                fn f(x: Rel5<T>) {}
            }
        ),
    ];
    let mut leaker = Leaker::new();
    let (outer, ()) = leaker.enter_type(&common::ident("S"), &bound(), |v| {
        for item in &items {
            v.visit_item(item);
        }
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(entries(&referrer), [e(":: p :: W", "", "-")]);
    let mut copy: ItemImpl = parse_quote!(
        impl<T: ::p::Tr<Self>> Foo for S<T> {
            fn m() {
                #(#items)*
            }
        }
    );
    common::visitor(&referrer, outer, common::placeholder_unsuffixed)
        .visit_item_impl_mut(&mut copy);
    let expected: ItemImpl = parse_quote!(
        impl<T: ::p::Tr<Self>> Foo for S<T> {
            fn m() {
                struct V {
                    a: Rel<T>,
                }
                enum E {
                    A(Rel2<T>),
                }
                union U {
                    a: Rel3<T>,
                }
                trait Q {
                    fn g(x: Rel4<T>);
                }
                impl P<0> {
                    fn f(x: Rel5<T>) {}
                }
            }
        }
    );
    assert_eq!(s(&copy), s(&expected));
}

#[test]
fn the_referrer_finds_the_default_of_a_nested_scope_as_written() {
    // The default is analyzed without `Self`: the bound of `T` names the `Self` of another scope,
    // so the copy writes it as written where the nested scope has another `Self` (`W`) and where
    // it has the same (`S<T>`, or none of its own as the generics of a method). A type of the
    // scope itself is an entry, with its `Self`.
    let mut leaker = Leaker::new();
    let (outer, ()) = leaker.enter_type(&common::ident("S"), &bound(), |v| {
        v.enter_impl(&parse_quote!(<U = Rel<T>>), &parse_quote!(W), None, |_| ());
        v.enter_impl(
            &parse_quote!(<U = Rel2<T>>),
            &parse_quote!(S<T>),
            None,
            |_| (),
        );
        v.enter_generics(&parse_quote!(<U = Rel3<T>>), |_| ());
        v.visit_type(&parse_quote!(Rel4<T>));
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(referrer.iter().count(), 1);
    let copy: ItemImpl = parse_quote!(
        impl<T: ::p::Tr<Self>> Foo for S<T> {
            fn m<U = Rel3<T>>(x: Rel4<T>) {
                impl<U = Rel<T>> W {}
                impl<U = Rel2<T>> S<T> {}
            }
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<T: ::p::Tr<Self>> Foo for S<T> {
            fn m<U = Rel3<T>>(x: P<0>) {
                impl<U = Rel<T>> W {}
                impl<U = Rel2<T>> S<T> {}
            }
        }
    );
    let mut rewritten = copy.clone();
    common::visitor(&referrer, outer, common::placeholder_unsuffixed)
        .visit_item_impl_mut(&mut rewritten);
    assert_eq!(s(&rewritten), s(&expected));
}

#[test]
fn the_referrer_finds_a_default_that_uses_a_bound_of_its_own_scope() {
    // The default is analyzed without `Self` in the scope that declares it too: `T: ::p::Bar<Self>`
    // of the nested trait is written as it is, with no `Self` to rewrite it for.
    let mut leaker = Leaker::new();
    let (outer, ()) = leaker.enter_generics(&parse_quote!(<X>), |v| {
        v.enter_trait(
            &common::ident("Tr2"),
            &parse_quote!(<T: ::p::Bar<Self>, U = Rel<T>>),
            |_| (),
        );
    });
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [e("Rel < T >", "< T : :: p :: Bar < Self > >", "-")]
    );
    let mut copy: ItemFn = parse_quote!(
        fn f<X>() {
            trait Tr2<T: ::p::Bar<Self>, U = Rel<T>> {}
        }
    );
    common::visitor(&referrer, outer, common::placeholder_unsuffixed).visit_item_fn_mut(&mut copy);
    let expected: ItemFn = parse_quote!(
        fn f<X>() {
            trait Tr2<T: ::p::Bar<Self>, U = P<0>> {}
        }
    );
    assert_eq!(s(&copy), s(&expected));
}
