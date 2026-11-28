//! Tests for building a `Leaker` and interning items.
//!
//! The methods that analyze a whole item (`intern_struct()`, `intern_enum()`, `intern_union()`,
//! `intern_impl()` and `intern_trait()`) come first: the item is analyzed with its own generics as
//! those of the Leaker, which is what the top-level context has, as declared. Then come the
//! configuration and the rules, the scopes (`enter_*()`), what `into_referrer()` gives, and the
//! regressions (the requirements of the leaked types, the causes found in trait objects, impls,
//! macros and qualified paths, and the assumptions about primitive types).

use crate::common;
use crate::common::Clean;
use crate::common::Finished;

use common::{check_in, e, entries_with_generics, id, messages, s, starts_with, to_syn_error};
use std::collections::BTreeSet;
use syn::*;
use template_quote::quote;
use type_leak::{Allow, Assumption, Leaker, Referrer, Rules, SelfRequirement};

/// The entries as `type | generics | self`, in the order of the Referrer.
fn entries(referrer: &Referrer) -> Vec<String> {
    (0..referrer.iter().count())
        .map(|ix| {
            let ty = common::types(referrer).nth(ix).unwrap();
            let context = common::entry(referrer, ix);
            let generics = &context.generics;
            format!(
                "{} | {} | {}",
                s(ty),
                s(generics),
                common::self_text(context)
            )
        })
        .collect()
}

fn ids(referrer: &Referrer) -> Vec<usize> {
    (0..referrer.iter().count())
        .map(|ix| common::entry_id(referrer, ix).index())
        .collect()
}

/// Whether the item is analyzed without an error.
fn is_accepted(item: Item) -> bool {
    let mut leaker = Leaker::new();
    common::intern_item(&mut leaker, &item);
    leaker.into_referrer().finish().is_ok()
}

/// A bound and a supertrait must use an absolute path, in a struct, a trait and a union.
#[test]
fn a_relative_bound_a_supertrait_and_a_const_argument_need_an_absolute_path() {
    let cases: [(Item, bool); 7] = [
        (
            parse_quote! { struct MyStruct<T: path::to::MyTrait>(); },
            false,
        ),
        (
            parse_quote! { struct MyStruct<T: ::path::to::MyTrait>(); },
            true,
        ),
        (parse_quote! { trait MyTrait: MyTrait2 {} }, false),
        (
            parse_quote! { trait MyTrait: ::path::to::MyTrait2 {} },
            true,
        ),
        (
            parse_quote! { trait MyTrait: ::path::to::MyTrait2<{<Self as ::path::to::MyTrait3>::N}> {} },
            true,
        ),
        (
            parse_quote! { trait MyTrait: ::path::to::MyTrait2<{<Self as MyTrait3>::N}> {} },
            false,
        ),
        (parse_quote! { union MyUnion<T: Copy> { a: T } }, false),
    ];
    for (item, accepted) in cases {
        assert_eq!(is_accepted(item.clone()), accepted, "{}", s(&item));
    }
}

/// `Leaker::default()` is `Leaker::new()`: it allows nothing and does not read values, so it gives
/// the same entries and errors as one with the rule `()`.
#[test]
fn leaker_default_is_leaker_new() {
    let item: ItemTrait = parse_quote!(
        trait Tr<T> {
            const N: usize = rel();
            fn f(&self, a: Rel<T>, b: Option<u8>) -> Vec<Rel2>;
        }
    );
    let analyze = |mut leaker: Leaker| {
        assert!(!leaker.check_values && !leaker.check_bodies);
        leaker.intern_trait(&item);
        leaker.into_referrer()
    };
    let (default, new) = (analyze(Leaker::default()), analyze(Leaker::new()));
    assert!(default.errors().is_empty());
    let (default, new) = (default.clean(), new.clean());
    assert_eq!(default, new);
    let mut entries = entries(&default);
    entries.sort();
    assert_eq!(
        entries,
        [
            "Option < u8 > |  | -",
            "Rel < T > | < T > | -",
            "Vec < Rel2 > |  | -",
            "usize |  | -"
        ]
    );
    // The same with the rule `()` named: the type of the default is the one of `Leaker::new()`.
    let mut named: Leaker<()> = Leaker::with_rule(());
    named.intern_trait(&item);
    assert_eq!(named.into_referrer().clean(), new);
}

#[test]
fn intern_struct() {
    let item: ItemStruct = parse_quote!(
        pub struct MyStruct<'a, T1, T2: ::path::to::MyType1<MyType4>> {
            field1: MyType1,
            field2: (MyType2, MyType3<MyType1>, MyType4, MyType5),
            field3: &'a (T1, T2),
            field4: MyType6<'a, T1, T2>,
        }
    );
    let mut leaker = Leaker::with_rule(Rules::new().bare_types());
    let top_level = leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    // `MyType6` uses all the generics, but its context is not the top-level one.
    assert_eq!(
        entries(&referrer),
        [
            "(MyType2 , MyType3 < MyType1 > , MyType4 , MyType5) |  | -",
            "MyType1 |  | -",
            "MyType4 |  | -",
            "MyType6 < 'a , T1 , T2 > | < 'a , T1 , T2 : :: path :: to :: MyType1 < MyType4 > > | -",
        ]
    );
    assert_eq!(ids(&referrer), [0, 0, 0, 1]);
    assert_eq!(top_level.index(), 2);
    assert_eq!(common::context_ids(&referrer).len(), 3);
    assert!(!referrer.has_self());
}

#[test]
fn intern_enum() {
    let item: ItemEnum = parse_quote!(
        pub enum MyEnum<T, U: ::core::marker::Copy> {
            A(Rel, T),
            B { x: Wrap<U>, y: Self2 },
            C(Rel2<Self>),
        }
    );
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_enum(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [
            "Rel |  | -",
            "Self2 |  | -",
            "Wrap < U > | < U : :: core :: marker :: Copy > | -",
            "Rel2 < Self > | < T , U : :: core :: marker :: Copy > | Self pub = MyEnum < T , U >",
        ]
    );
    assert_eq!(ids(&referrer), [0, 0, 1, 2]);
    // The top-level context has the generics of the enum as declared and, as `Rel2<Self>` names
    // `Self`, what `Self` is: it is a context of its own, after that of the entry.
    assert_eq!(top_level.index(), 3);
    assert_ne!(top_level, common::entry_id(&referrer, 3));
    assert!(referrer.has_self());
}

#[test]
fn intern_union() {
    let item: ItemUnion = parse_quote!(
        pub union MyUnion<T: ::core::marker::Copy> {
            a: T,
            b: MyType,
            c: Wrap<T>,
        }
    );
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_union(&item);
    let referrer = leaker.into_referrer().clean();
    // `Wrap<T>` uses the generics of the union, but its context is not the top-level one.
    assert_eq!(
        entries(&referrer),
        [
            "MyType |  | -",
            "Wrap < T > | < T : :: core :: marker :: Copy > | -"
        ]
    );
    assert_eq!(ids(&referrer), [0, 1]);
    assert_eq!(top_level.index(), 2);
    // A union with a lifetime, a reference, a tuple and the type of an external crate.
    let item: ItemUnion = parse_quote! {
        pub union MyUnion<'a, T: ::core::marker::Copy> {
            a: ::core::mem::ManuallyDrop<MyType1>,
            b: &'a T,
            c: (MyType2, u8),
        }
    };
    let mut leaker = Leaker::new();
    leaker.intern_union(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        common::types(&referrer)
            .map(|i| quote!(#i).to_string())
            .collect::<BTreeSet<_>>(),
        // `MyType1` is a bare identifier as an argument, which may be a const, so the path is
        // leaked as a whole.
        [
            ":: core :: mem :: ManuallyDrop < MyType1 >",
            "(MyType2 , u8)"
        ]
        .iter()
        .map(|s| s.to_string())
        .collect::<BTreeSet<_>>()
    );
}

#[test]
fn intern_trait() {
    let item: ItemTrait = parse_quote!(
        pub trait MyTrait<T, U = Rel<T>> {
            type Out: ::core::fmt::Debug;
            fn f(&self, t: T) -> Rel2<Self>;
            fn g<V: ::core::marker::Copy>(&self, v: V) -> Wrap<V, U>;
        }
    );
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [
            "Rel2 < Self > | < T , U > | Self: MyTrait < T , U >",
            "Wrap < V , U > | < U , V : :: core :: marker :: Copy > | -",
            "Rel < T > | < T > | -",
        ]
    );
    assert_eq!(ids(&referrer), [0, 1, 2]);
    // The top-level context has the generics of the trait as declared and, as `Rel2<Self>` names
    // `Self`, what `Self` is: it is a context of its own, after that of the entry.
    assert_eq!(top_level.index(), 3);
    assert_ne!(top_level, common::entry_id(&referrer, 0));
}

#[test]
fn intern_impl() {
    let item: ItemImpl = parse_quote!(
        impl<T> ::path::MyTrait<Rel<T>> for MyType<T> {
            type Out = Rel2<T>;
            fn f(&self, x: Rel3) -> Self::Out {
                todo!()
            }
        }
    );
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    // The self type, the trait with its arguments and the signatures are analyzed, and the bodies
    // are not.
    assert_eq!(
        entries(&referrer),
        [
            "MyType < T > | < T > | -",
            "Rel < T > | < T > | -",
            "Rel2 < T > | < T > | -",
            "Rel3 |  | -",
        ]
    );
    assert_eq!(ids(&referrer), [0, 0, 0, 1]);
    // The generics of the impl as declared are the top-level context, which the entries that use
    // them exactly do not have: it is a context of its own, after theirs.
    assert_eq!(top_level.index(), 2);
    assert_ne!(top_level, common::entry_id(&referrer, 0));

    // `Self` is the self type, which is leaked as a whole with it.
    let item: ItemImpl = parse_quote!(
        impl<T> ::path::MyTrait for ::path::W<T> {
            fn f(&self) -> Rel<Self> {
                todo!()
            }
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        [
            "Rel < Self > | < T > | Self = :: path :: W < T >",
            // An optional entry: the type of an external crate.
            ":: path :: W < T > | < T > | -",
        ]
    );
}

#[test]
fn with_rule_and_the_items_accumulate() {
    // A Leaker with a configuration analyzes the items like one without it, and the contexts of
    // the items are numbered in the order they appear.
    let config = Rules::new().primitive().prelude();
    let mut leaker = Leaker::with_rule(config);
    let first: ItemStruct = parse_quote!(
        struct A<T> {
            x: Vec<(Rel, u8)>,
            y: T,
        }
    );
    let second: ItemTrait = parse_quote!(
        trait Tr<T> {
            fn f(&self) -> Option<Wrap<T>>;
        }
    );
    let third: ItemEnum = parse_quote!(
        enum E {
            A(Rel),
            B(Rel2),
        }
    );
    let a = leaker.intern_struct(&first);
    let b = leaker.intern_trait(&second);
    let c = leaker.intern_enum(&third);
    // The next generics take the next id.
    let d = leaker.intern_struct(&parse_quote!(
        struct D<V> {
            x: Wrap<V>,
        }
    ));
    assert_eq!(d, id(5));
    let referrer = leaker.into_referrer().clean();
    // `Rel` is leaked once, in the context of no generics.
    assert_eq!(
        entries(&referrer),
        [
            "Rel |  | -",
            "Rel2 |  | -",
            "Wrap < T > | < T > | -",
            "Wrap < V > | < V > | -"
        ]
    );
    assert_eq!(a, id(1));
    // The same generics as declared are the same context, whichever item they are the generics of.
    assert_eq!(b, a);
    assert_eq!(c, id(3));
    // `Wrap<T>` is the entry of the generics `<T>` of both, and `Rel` of the no generics of `E`,
    // each in a context of its own: neither is the top-level context of an item.
    assert_eq!(common::entry_id(&referrer, 2), id(2));
    assert_eq!(s(&common::entry(&referrer, 2).generics), "< T >");
    assert_eq!(common::entry_id(&referrer, 0), id(0));
    assert!(common::entry(&referrer, 0).generics.params.is_empty());
    // `with_rule()` is what `new()` is with the allowed paths.
    let config = Rules::new().or_if(starts_with(parse_quote!(Vec)));
    let mut leaker = Leaker::with_rule(config);
    leaker.intern_struct(&first);
    // `Vec` is allowed, and `u8` is not (it is a relative path, as it is not a configured one).
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        ["(Rel , u8) |  | -"]
    );
}

/// `Rules::prelude()` allows the function `drop` in an array length, `Rules::primitive()` does
/// not, and the lists of `Rules` add up with `crate_paths()`. The names of each list are checked
/// one by one in the module `names` of `tests/allow/allow_rules.rs`.
#[test]
fn test_config_allows_drop_in_an_array_length_and_the_lists_add_up() {
    let only_primitives = || Rules::new().primitive();
    let only_prelude = || Rules::new().prelude();
    let item: ItemStruct = parse_quote!(
        struct S([::core::primitive::u8; drop]);
    );
    fn entry_count<A: Allow>(config: A, item: &ItemStruct) -> usize {
        let mut leaker = Leaker::with_rule(config);
        leaker.intern_struct(item);
        leaker.into_referrer().clean().iter().count()
    }
    assert_eq!(entry_count(Rules::new(), &item), 1);
    assert_eq!(entry_count(only_primitives(), &item), 1);
    assert_eq!(entry_count(only_prelude(), &item), 0);
    // `Rules::crate_paths()` allows the paths that start with `crate`, and the lists add up.
    let item: ItemStruct = parse_quote!(
        struct S(crate::A, u8, Vec<crate::B>);
    );
    let all = Rules::new().primitive().prelude().crate_paths();
    let mut leaker = Leaker::with_rule(all);
    leaker.intern_struct(&item);
    assert!(leaker.into_referrer().clean().is_empty());
    let mut leaker = Leaker::with_rule(only_prelude());
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        common::type_texts(&referrer),
        ["crate :: A", "crate :: B", "u8"]
    );
}

// ── the scopes leak what their closure visits ────────────────────────────────

/// `enter_type()` leaks only what the closure visits.
#[test]
fn enter_type_leaks_only_the_visited_types() {
    let item: ItemStruct = parse_quote! { struct S<T> { a: Wrap<T>, b: Skipped } };
    let mut leaker = Leaker::new();
    leaker.enter_type(&item.ident, &item.generics, |view| {
        view.visit_type(&item.fields.iter().next().unwrap().ty); // only the first field
    });
    assert_eq!(leaker.into_referrer().clean().iter().count(), 1); // `Wrap<T>`
}

/// `enter_impl()` leaks only what the closure visits.
#[test]
fn enter_impl_leaks_only_the_visited_trait_arguments() {
    let item: ItemImpl = parse_quote! { impl<T> ::path::MyTrait<Rel<T>> for MyType<T, Rel2> {} };
    let (_, trait_path, _) = item.trait_.as_ref().unwrap();
    let mut leaker = Leaker::new();
    leaker.enter_impl(&item.generics, &item.self_ty, Some(trait_path), |view| {
        for segment in &trait_path.segments {
            view.visit_path_arguments(&segment.arguments);
        }
    });
    assert_eq!(leaker.into_referrer().clean().iter().count(), 1); // `Rel<T>`, not `Rel2`
}

/// `enter_trait()` leaks only what the closure visits.
#[test]
fn enter_trait_leaks_only_the_visited_signature() {
    use syn::visit::Visit;
    let item: ItemTrait = parse_quote! {
        trait Tr<T> { fn f(&self, t: T) -> Wrap<T>; fn g(&self); }
    };
    let TraitItem::Fn(method) = &item.items[0] else {
        unreachable!()
    };
    let mut leaker = Leaker::new();
    leaker.enter_trait(&item.ident, &item.generics, |view| {
        view.visit_signature(&method.sig)
    });
    assert_eq!(leaker.into_referrer().clean().iter().count(), 1); // `Wrap<T>`
}

// ── regressions ──────────────────────────────────────────────────────────────

/// The entries of `item`, with the primitive types and the prelude allowed, or its first error.
fn leak<I: Clone + Into<Item>>(item: &I) -> Result<BTreeSet<String>> {
    let config = common::std_config();
    let mut leaker = Leaker::with_rule(config);
    common::intern_item(&mut leaker, &item.clone().into());
    let referrer = leaker
        .into_referrer()
        .finished()
        .map_err(|e| Error::new(e[0].span(), messages(&e)))?;
    Ok(common::types(&referrer)
        .map(|t| quote!(#t).to_string())
        .collect())
}

/// The entries of the functions `sig` in a scope with `generics`, or the messages of its errors.
fn leak_fns(
    generics: &Generics,
    sig: proc_macro2::TokenStream,
) -> std::result::Result<BTreeSet<String>, String> {
    let mut leaker = Leaker::new();
    common::intern_fns(&mut leaker, generics, sig);
    let referrer = leaker
        .into_referrer()
        .finished()
        .map_err(|e| messages(&e))?;
    Ok(common::types(&referrer).map(s).collect())
}

fn strings(tys: &[&str]) -> BTreeSet<String> {
    tys.iter()
        .map(|s| {
            let ty: Type = parse_str(s).unwrap();
            quote!(#ty).to_string()
        })
        .collect()
}

#[test]
fn test_hrtb_lifetimes_are_not_leaked() {
    // Lifetimes of `for<..>` binders are in scope inside them, not leaked.
    let item: ItemStruct = parse_quote! {
        struct S<T, F: for<'a> ::core::ops::Fn(&'a u8)>
        where
            for<'a> &'a T: ::core::iter::IntoIterator,
        {
            t: T,
            f: F,
            g: for<'a> fn(&'a u8),
        }
    };
    assert_eq!(leak(&item).unwrap(), BTreeSet::<String>::new());

    // Relative types inside them are leaked without the lifetimes.
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f<F: for<'a> ::core::ops::Fn(&'a MyType)>(&self, f: F);
        }
    };
    assert_eq!(leak(&item).unwrap(), strings(&["MyType"]));
}

fn config() -> Rules {
    Rules::new().bare_types()
}

/// The Referrer of `item`, or the text of its errors.
fn leak_trait_with<A: Allow>(config: A, item: &ItemTrait) -> std::result::Result<Referrer, String> {
    let mut leaker = Leaker::with_rule(config);
    leaker.intern_trait(item);
    leaker
        .into_referrer()
        .finished()
        .map_err(|e| to_syn_error(&e).to_string())
}

fn leak_trait(item: ItemTrait) -> Referrer {
    leak_trait_with(config(), &item).unwrap()
}

/// The compile-time checks that the analysis of `item` asks for (`Referrer::assertions()`); it has
/// no error.
fn assertions_of<A: Allow>(config: A, item: &ItemTrait) -> String {
    let mut leaker = Leaker::with_rule(config);
    leaker.intern_trait(item);
    let referrer = leaker.into_referrer().clean();
    referrer.assertions().to_string()
}

#[test]
fn self_predicates_are_requirements() {
    // `where Self: Sized` of a method.
    let referrer = leak_trait(parse_quote! {
        trait Tr {
            fn f(&self) -> Wrap<Self> where Self: ::core::marker::Sized;
        }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e(
            "Wrap < Self >",
            "where Self : :: core :: marker :: Sized"
        )]
    );
    assert!(matches!(
        common::entry(&referrer, 0).self_ty.as_ref(),
        Some(SelfRequirement::Bound(_))
    ));

    // The root predicates and those bounding `Self` with a lifetime too: `Self: 'a` is not a
    // predicate of the generics (it is in `context_self_outlives()`, encoded and never declared).
    let referrer = leak_trait(parse_quote! {
        trait Tr<T> where Self: ::core::marker::Send, T: ::core::marker::Sync {
            fn f<'a>(&'a self) -> Wrap<'a, Self> where Self: 'a;
        }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e(
            "Wrap < 'a , Self >",
            "< 'a , T : :: core :: marker :: Sync > where Self : :: core :: marker :: Send"
        )]
    );
    let lifetime: Lifetime = parse_quote!('a);
    assert_eq!(
        common::entry(&referrer, 0).self_outlives.as_slice(),
        [lifetime]
    );

    // A type which does not mention `Self` does not get them.
    let referrer = leak_trait(parse_quote! {
        trait Tr {
            fn f(&self) -> Wrap where Self: ::core::marker::Sized;
        }
    });
    assert_eq!(entries_with_generics(&referrer), [e("Wrap", "")]);
}

#[test]
fn dyn_lifetime_bounds_are_visited() {
    // A generic lifetime is used by the type.
    let referrer = leak_trait(parse_quote! {
        trait Tr {
            fn f<'a>(&self) -> ::std::boxed::Box<dyn RelTr + 'a>;
        }
    });
    // The `Box` is an entry as a whole, with the lifetime among its generics.
    assert_eq!(
        entries_with_generics(&referrer),
        [e(":: std :: boxed :: Box < dyn RelTr + 'a >", "< 'a >")]
    );
    // If the Leaker allows the `Box`, only the trait object is leaked.
    let referrer = leak_trait_with(
        config().or_if(starts_with(parse_quote!(::std::boxed::Box))),
        &parse_quote! {
            trait Tr {
                fn f<'a>(&self) -> ::std::boxed::Box<dyn RelTr + 'a>;
            }
        },
    )
    .unwrap();
    assert_eq!(
        entries_with_generics(&referrer),
        [e("dyn RelTr + 'a", "< 'a >")]
    );
    let mut leaker = Leaker::new();
    let generics = Generics::default();
    // `'_` is impossible.
    let ty: Type = parse_quote!(::p::Wrap<dyn ::p::Tr + '_>);
    let result = check_in(&mut leaker, &ty, &generics);
    assert_eq!(result.impossible.iter().map(s).collect::<Vec<_>>(), ["'_"]);
    // A lifetime which is not a generic is a cause.
    let ty: Type = parse_quote!(::p::Wrap<dyn ::p::Tr + 'b>);
    let result = check_in(&mut leaker, &ty, &generics);
    assert_eq!(result.must.iter().map(s).collect::<Vec<_>>(), ["'b"]);
    assert!(result.impossible.is_empty());
    // A generic one is not.
    let generics: Generics = parse_quote!(<'b>);
    let result = check_in(&mut leaker, &ty, &generics);
    assert!(result.must.is_empty());
}

#[test]
fn reference_to_dyn_defaults_to_its_lifetime() {
    // With an elided lifetime, the trait object cannot be leaked alone.
    let err = leak_trait_with(
        config(),
        &parse_quote! { trait Tr { fn f(&self) -> &dyn RelTr; } },
    )
    .err()
    .unwrap();
    assert!(err.contains("`RelTr` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"), "{}", err);
    assert!(
        err.contains(
            "= note: the lifetime of the trait object defaults to that of the enclosing \
             reference or path\n"
        ),
        "{}",
        err
    );
    for ty in ["&mut dyn RelTr", "&(dyn RelTr)", "&'_ dyn RelTr"] {
        let ty: Type = syn::parse_str(ty).unwrap();
        let item: ItemTrait = parse_quote! { trait Tr { fn f(&self) -> #ty; } };
        assert!(leak_trait_with(config(), &item).is_err(), "{}", s(&ty));
    }
    // Its components can be leaked.
    let referrer = leak_trait(parse_quote! {
        trait Tr { fn f(&self) -> &dyn ::p::Tr<Rel>; }
    });
    assert_eq!(entries_with_generics(&referrer), [e("Rel", "")]);
    // A named lifetime is inherited by the trait object (or its trait has a bound of its own, which
    // rustc knows and the Leaker does not), so the reference is interned whole.
    let referrer = leak_trait(parse_quote! {
        trait Tr<'a> { fn f(&self) -> &'a dyn RelTr; }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e("& 'a dyn RelTr", "< 'a >")]
    );
    // So is the reference of a lifetime of the method, which the receiver keeps constrained in the
    // copy.
    let referrer = leak_trait(parse_quote! {
        trait Tr { fn f<'a>(&'a self) -> &'a dyn RelTr; }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e("& 'a dyn RelTr", "< 'a >")]
    );
    // Unless the return type mentions it and nothing else keeps it as written: the copy would have
    // it only in a projection, which rustc rejects (E0195).
    let err = leak_trait_with(
        config(),
        &parse_quote! { trait Tr { fn f<'a>(&self, x: &'a dyn RelTr) -> &'a dyn RelTr; } },
    )
    .err()
    .unwrap();
    assert!(
        err.contains(
            "`RelTr` leaves the lifetime `'a` of the method unconstrained in the copy (E0195)"
        ),
        "{}",
        err
    );
    let referrer = leak_trait(parse_quote! {
        trait Tr { fn f<'a>(&'a self) -> &'a (dyn RelTr + 'a); }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e("dyn RelTr + 'a", "< 'a >")]
    );
    // No argument mentions the lifetime (it is in the return type only: early-bound in the
    // original and in the copy alike, which has it only in a projection, so rustc accepts the
    // implementation): the reference or the path is leaked.
    let referrer = leak_trait(parse_quote! {
        trait Tr { fn f<'a>(&self) -> &'a dyn RelTr; }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e("& 'a dyn RelTr", "< 'a >")]
    );
    let referrer = leak_trait(parse_quote! {
        trait Tr { fn f<'a>(&self) -> ::core::cell::Ref<'a, dyn RelTr>; }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e(":: core :: cell :: Ref < 'a , dyn RelTr >", "< 'a >")]
    );
    // An argument which mentions it without keeping it as written does not exempt it.
    let err = leak_trait_with(
        config(),
        &parse_quote! { trait Tr { fn f<'a>(&self, x: ::std::vec::Vec<&'a u8>) -> &'a dyn RelTr; } },
    )
    .err()
    .unwrap();
    assert!(err.contains("E0195"), "{}", err);
    // An absolute trait object of `::core` (which is not leaked as a whole) keeps it as written,
    // whatever is inside it, which is leaked alone: the other reference is leaked.
    let referrer = leak_trait(parse_quote! {
        trait Tr {
            fn f<'a>(&self, x: &'a dyn RelTr, y: &'a dyn ::core::fmt::Debug) -> &'a ();
            fn g<'a>(&self, x: &'a dyn RelTr, y: &'a dyn ::core::iter::Iterator<Item = Rel>) -> &'a ();
        }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e("& 'a dyn RelTr", "< 'a >"), e("Rel", "")]
    );
    // One which may be a cause itself does not (conservative): a relative trait, a bare
    // identifier which may be a const, and an external crate which is not allowed: the Referrer
    // may replace the reference to it, which then keeps nothing as written.
    for y in [
        "&'a dyn RelTr2",
        "&'a dyn ::core::convert::AsRef<N>",
        "&'a dyn ::p::Tr",
        "&'a dyn ::p::Tr<Item = Rel>",
    ] {
        let y: Type = syn::parse_str(y).unwrap();
        let err = leak_trait_with(
            config(),
            &parse_quote! { trait Tr { fn f<'a>(&self, x: &'a dyn RelTr, y: #y) -> &'a u8; } },
        )
        .err()
        .unwrap();
        assert!(err.contains("E0195"), "{}: {}", s(&y), err);
    }
    // Unless it is allowed, as `::core` is.
    let allowed = config().or_if(starts_with(parse_quote!(::p)));
    let referrer = leak_trait_with(
        allowed,
        &parse_quote! { trait Tr { fn f<'a>(&self, x: &'a dyn RelTr, y: &'a dyn ::p::Tr) -> &'a (); } },
    )
    .unwrap();
    assert_eq!(
        entries_with_generics(&referrer),
        [e("& 'a dyn RelTr", "< 'a >")]
    );
    // The default of a `Box` is `'static`, so the trait object is interned alone, if the `Box` is
    // allowed. If it is not, the `Box` is interned as a whole.
    let item: ItemTrait = parse_quote! {
        trait Tr { fn f(&self) -> ::std::boxed::Box<dyn RelTr>; }
    };
    let allowed = config().or_if(starts_with(parse_quote!(::std::boxed::Box)));
    let referrer = leak_trait_with(allowed, &item).unwrap();
    assert_eq!(entries_with_generics(&referrer), [e("dyn RelTr", "")]);
    let referrer = leak_trait(item);
    assert_eq!(
        entries_with_generics(&referrer),
        [e(":: std :: boxed :: Box < dyn RelTr >", "")]
    );
    // `check()` agrees.
    let result = check_in(
        &mut Leaker::with_rule(Rules::new().bare_types()),
        &parse_quote!(&dyn RelTr),
        &Generics::default(),
    );
    assert_eq!(
        result.impossible.iter().map(s).collect::<Vec<_>>(),
        ["& dyn RelTr", "dyn RelTr"]
    );
}

#[test]
fn impl_trait_path_is_checked_like_a_bound() {
    let leak = |items: &[ItemImpl]| {
        let mut leaker = Leaker::with_rule(config());
        for item in items {
            leaker.intern_impl(item);
        }
        leaker
            .into_referrer()
            .finished()
            .map_err(|e| to_syn_error(&e).to_string())
    };
    let err = leak(&[parse_quote! { impl Tr for () {} }]).err().unwrap();
    assert!(
        err.contains("`Tr` is a trait path, and a Repeater carries types only"),
        "{}",
        err
    );
    let err = leak(&[parse_quote! { impl Clone for () {} }])
        .err()
        .unwrap();
    assert!(
        err.contains("use `::core::clone::Clone` instead of `Clone`"),
        "{}",
        err
    );
    // An absolute path is fine, and its arguments are analyzed.
    let referrer = leak(&[
        parse_quote! { impl ::p::Tr<Rel> for () {} },
        parse_quote! { impl ::p::Tr<Rel2> for () {} },
    ])
    .unwrap();
    assert_eq!(
        entries_with_generics(&referrer),
        [e("Rel", ""), e("Rel2", "")]
    );
}

#[test]
fn type_macros() {
    // `Self` in the tokens is leaked with the type.
    let item: ItemTrait = parse_quote! {
        trait Tr { fn f(&self) -> ::p::Wrap<::p::m!(Self)>; }
    };
    assert!(leak_trait_with(config(), &item).is_ok());
    let item: ItemStruct = parse_quote! {
        struct S { f: ::p::Wrap<::p::m!(Self)> }
    };
    let mut leaker = Leaker::with_rule(config());
    leaker.intern_struct(&item);
    assert!(leaker.into_referrer().finish().is_ok());
}

#[test]
fn primitives_are_assumed_when_the_type_is_copied() {
    let config = || config().primitive();
    let assertions = assertions_of(config(), &parse_quote! { trait Tr { fn f(&self) -> &u8; } });
    assert!(assertions.contains("__type_leak_assert_u8_is_primitive"));
    let assertions = assertions_of(
        config(),
        &parse_quote! { trait Tr { fn f(&self) -> impl ::p::Into<u16>; } },
    );
    assert!(assertions.contains("__type_leak_assert_u16_is_primitive"));
    // The analysis recovers from an error, so what it found is recorded: `u8` is copied.
    let mut leaker = Leaker::with_rule(config());
    let item: ItemTrait = parse_quote! { trait Tr: Clone { fn f(&self) -> u8; } };
    leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    assert!(referrer
        .assertions()
        .to_string()
        .contains("__type_leak_assert_u8_is_primitive"));
    assert!(referrer.finish().is_err());
    // But not on a panic.
    let mut leaker = Leaker::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = leaker.enter_generics(&Generics::default(), |view| {
            view.visit_type(&parse_quote!(Vec<u8>));
            panic!("a closure panics");
        });
    }));
    assert!(result.is_err());
    assert!(leaker.into_referrer().assertions().is_empty());
}

#[test]
fn qualified_self_through_generics() {
    let referrer = leak_trait(parse_quote! {
        trait Tr<T> { fn f(&self) -> Wrap<<T>::X>; }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e("Wrap < < T > :: X >", "< T >")]
    );
    // `check()` in the trait agrees, where `Self` is the implementor.
    let generics: Generics = parse_quote!(<T>);
    let mut leaker = Leaker::new();
    let (_, results) = leaker.enter_trait(&parse_quote!(Tr), &generics, |view| {
        let mut check = |ty: Type| view.check(&ty);
        [
            check(parse_quote!(<T>::X)),
            check(parse_quote!(<Self>::X)),
            check(parse_quote!(<Rel>::X)),
            check(parse_quote!(<U>::X)),
        ]
    });
    // A check records no error.
    assert!(leaker.into_referrer().errors().is_empty());
    let [through_param, through_self, relative, undeclared] = results;
    assert!(through_param.must.is_empty() && through_param.impossible.is_empty());
    assert!(through_self.must.is_empty() && through_self.impossible.is_empty());
    // Otherwise it is impossible.
    assert_eq!(
        relative.impossible.iter().map(s).collect::<Vec<_>>(),
        ["Rel"]
    );
    assert_eq!(
        undeclared.impossible.iter().map(s).collect::<Vec<_>>(),
        ["U"]
    );
}

#[test]
fn parameters_are_ordered_by_kind() {
    let referrer = leak_trait(parse_quote! {
        trait Tr<'b, 'a, const N: usize, U, T> { fn f(&self) -> Wrap<'b, 'a, N, U, T>; }
    });
    assert_eq!(
        entries_with_generics(&referrer),
        [e(
            "Wrap < 'b , 'a , N , U , T >",
            "< 'a , 'b , T , U , const N : usize >"
        )]
    );
}

#[test]
fn the_note_of_an_impl_trait_in_an_argument() {
    let err = leak_trait_with(
        config(),
        &parse_quote! { trait Tr { fn f(&self) -> Wrap<impl Into<u8>>; } },
    )
    .err()
    .unwrap();
    assert!(
        err.contains("`Wrap<impl Into<u8>>` cannot be leaked because of `impl Trait`, which means something only where it is written"),
        "{}",
        err
    );
    assert!(
        err.contains("it cannot be leaked as a whole because of `impl Into<u8>`"),
        "{}",
        err
    );
}

#[test]
fn test_into_referrer_order_is_deterministic() {
    // The leaked types (and so their indices) are the same in every run, whatever the order.
    let item: ItemStruct = parse_quote! {
        struct S { e: E, c: C, a: A, d: D, b: B, a2: A, t: (T2, A, T3) }
    };
    let finish = || -> Vec<String> {
        {
            let mut leaker = Leaker::new();
            leaker.intern_struct(&item);
            leaker.into_referrer().clean()
        }
        .iter()
        .map(|(_, t, _)| quote!(#t).to_string())
        .collect()
    };
    let first = finish();
    // The entries are sorted by context, and then by tokens, whatever the order they appear in
    // (the run-to-run comparison below cannot tell a sorted list from one in the order of a hash
    // map that happens to repeat). The tuple is kept whole (one entry instead of `T2` and `T3`),
    // next to `A`, which it contains: they are one component of the graph, and the entries of a
    // component are not in the order of the others without the sort. Audit mutant
    // `sort_kept_off`.
    assert_eq!(first, ["(T2 , A , T3)", "A", "B", "C", "D", "E"]);
    for _ in 0..8 {
        assert_eq!(finish(), first);
    }
    // Two contexts: `Y<T>` has the generics `<T>` (the context 1), and comes after the types with
    // none (the context 0), although its tokens are between theirs. The types of an external crate
    // come after the others, sorted the same way by the contexts of the result: `::ext::W<T>` was
    // the first of them, but its context is the second one of the Referrer, as `Y<T>` made it.
    // Audit mutant `sort_optional_off`.
    let item: ItemStruct = parse_quote! {
        struct S<T> {
            z: Z,
            y: Y<T>,
            a: A,
            w: ::ext::W<T>,
            v: ::ext::V,
            o: ::ext::O,
            n: ::ext::N,
            x: X<T>,
        }
    };
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    let listed: Vec<(String, usize)> = (0..referrer.iter().count())
        .map(|ix| {
            (
                quote!(#{common::types(&referrer).nth(ix).unwrap()}).to_string(),
                common::entry_id(&referrer, ix).index(),
            )
        })
        .collect();
    assert_eq!(
        listed,
        [
            ("A".to_string(), 0),
            ("Z".to_string(), 0),
            ("X < T >".to_string(), 1),
            ("Y < T >".to_string(), 1),
            (":: ext :: N".to_string(), 0),
            (":: ext :: O".to_string(), 0),
            (":: ext :: V".to_string(), 0),
            (":: ext :: W < T >".to_string(), 1),
        ]
    );
}

#[test]
fn test_uninternable_types_are_decomposed() {
    // An elided lifetime or `impl Trait` prevents interning the type as a whole, but its
    // components are leaked.
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f(&self, x: &MyType1) -> &MyType2;
            fn g(&self) -> impl Iterator<Item = MyType3>;
            fn h(&self, x: Box<dyn Fn(&MyType4)>);
        }
    };
    assert_eq!(
        leak(&item).unwrap(),
        strings(&["MyType1", "MyType2", "MyType3", "MyType4"])
    );

    // A relative path with an elided lifetime cannot be decomposed.
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f(&self, x: MyType<'_>);
        }
    };
    assert_eq!(
        leak(&item).unwrap_err().to_string(),
        "`MyType<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"
    );
}

#[test]
fn test_all_dyn_bounds_are_checked() {
    // Both orders of the bounds are leaked as a whole (inside the `Box`, which is rebuilt).
    let item: ItemStruct = parse_quote! {
        struct S {
            a: Box<dyn MyTrait + Send>,
            b: Box<dyn Send + MyTrait>,
        }
    };
    assert_eq!(
        leak(&item).unwrap(),
        strings(&["dyn MyTrait + Send", "dyn Send + MyTrait"])
    );
}

#[test]
fn test_type_macros_are_leaked_whole() {
    let item: ItemStruct = parse_quote! {
        struct S {
            a: my_ty!(),
            b: ::k::ty!(MyType),
        }
    };
    assert_eq!(
        leak(&item).unwrap(),
        strings(&["my_ty!()", "::k::ty!(MyType)"])
    );
}

#[test]
fn test_assertions_for_assumed_primitives() {
    // Primitive names in const parameter types, and in types where they are allowed, are
    // checked once each; absolute paths and leaked (not allowed) primitives are not.
    let item: ItemTrait = parse_quote! {
        trait Tr<const N: u8> {
            fn f<const M: u8>(&self, x: u16) -> ::core::primitive::u32;
        }
    };
    let config = type_leak::Rules::new().primitive();
    let mut leaker = Leaker::with_rule(config);
    leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    let assertions = referrer.assertions().to_string();
    assert!(referrer.errors().is_empty());
    assert!(assertions.contains("__type_leak_assert_u8_is_primitive"));
    assert!(assertions.contains("__type_leak_assert_u16_is_primitive"));
    assert!(!assertions.contains("__type_leak_assert_u32_is_primitive"));
    assert_eq!(
        assertions
            .matches("__type_leak_assert_u8_is_primitive")
            .count(),
        1
    );

    // Without `Rules::primitive()`, `u16` in a type is leaked, so it is not assumed.
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    let assertions = referrer.assertions().to_string();
    assert!(referrer.errors().is_empty());
    assert!(assertions.contains("__type_leak_assert_u8_is_primitive"));
    assert!(!assertions.contains("__type_leak_assert_u16_is_primitive"));

    // No primitives, no items.
    let item: ItemStruct = parse_quote!(
        struct S<T> {
            t: T,
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer();
    assert!(referrer.assertions().is_empty());
    assert!(referrer.errors().is_empty());
}

#[test]
fn test_receivers() {
    // The type of a receiver (`&self` is `self: &Self`) is analyzed as any other type, where
    // `Self` alone is never leaked.
    let leak = |sig| leak_fns(&parse_quote!(<'a>), sig);
    for sig in [
        quote!(
            fn f(&self);
        ),
        quote!(
            fn f(&'a mut self);
        ),
        quote!(
            fn f(mut self);
        ),
        quote!(
            fn f(self: ::std::boxed::Box<Self>);
        ),
        quote!(
            fn f(self: &'a Self);
        ),
        quote!(
            fn f(&self) -> &Self;
        ),
    ] {
        assert_eq!(leak(sig.clone()), Ok(BTreeSet::new()), "{}", sig);
    }

    // A relative type applied to `Self` is leaked as a whole.
    assert_eq!(
        leak(quote!(
            fn f(self: Rel<Self>);
        )),
        Ok(strings(&["Rel<Self>"]))
    );
    // `Rel` may be a const, so the path is leaked as a whole, with `Self` in it, and `Rel` is not
    // leaked as a type (see `tests/leaker/bare_const.rs`).
    assert_eq!(
        leak(quote!(
            fn f(self: ::k::W<Rel, Self>);
        )),
        Ok(strings(&["::k::W<Rel, Self>"]))
    );
    // A receiver has no optional entry: the path of another crate is written as it is, and `Rel`
    // is leaked.
    assert_eq!(
        leak(quote!(
            fn f(self: ::k::W<(Rel,), Self>);
        )),
        Ok(strings(&["Rel"]))
    );
}

#[test]
fn test_grouped_const_param_type_is_asserted() {
    // A primitive type of a const parameter passed through `macro_rules!` (`$t:ty`, wrapped in an
    // invisible group) is copied as it is, so it is asserted not to be shadowed as a bare one is.
    let grouped = Type::Group(TypeGroup {
        group_token: Default::default(),
        elem: Box::new(parse_quote!(u8)),
    });
    for ty in [parse_quote!(u8), grouped] {
        let item: ItemTrait = parse_quote!(trait Tr<const N: #ty> {});
        let mut leaker = Leaker::new();
        leaker.intern_trait(&item);
        let referrer = leaker.into_referrer();
        let assertions = referrer.assertions().to_string();
        assert!(referrer.errors().is_empty());
        assert!(
            assertions.contains("__type_leak_assert_u8_is_primitive"),
            "{}",
            assertions
        );
    }
    // An absolute path to a primitive type needs no assertion.
    let item: ItemTrait = parse_quote!(
        trait Tr<const N: ::core::primitive::u8> {}
    );
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    assert!(referrer.assertions().is_empty());
    assert!(referrer.errors().is_empty());
}

#[test]
fn test_qualified_paths_are_decomposed() {
    // A qualified path with a context-free trait is decomposed like any other path, so only its
    // components which depend on the type context are leaked.
    let item: ItemTrait = parse_quote! {
        trait Tr<T> {
            fn f(&self, a: <T as ::p::Tr<RelA, '_>>::Ty, b: <(RelB, &'_ u8) as ::p::Tr>::Ty);
            fn g(&self, c: <T as ::p::Tr>::Ty<'_, RelC>);
        }
    };
    assert_eq!(leak(&item).unwrap(), strings(&["RelA", "RelB", "RelC"]));
}

#[test]
fn test_impl_trait_binders() {
    // The lifetimes of a `for<..>` binder in an `impl Trait` bound are in scope inside it, so they
    // are not leaked (nor reported as relative).
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f(&self, x: impl for<'b> ::p::F<&'b RelA>);
        }
    };
    assert_eq!(leak(&item).unwrap(), strings(&["RelA"]));
}

#[test]
fn test_a_type_with_self_is_leaked_as_a_whole() {
    let leak = |sig| leak_fns(&Generics::default(), sig);
    let set = |types: &[&str]| types.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();

    // A relative type applied to `Self` is leaked as a whole.
    assert_eq!(
        leak(quote!(
            fn f(&self) -> Rel<Self>;
        ))
        .unwrap(),
        set(&["Rel < Self >"])
    );

    // `Self` does not depend on the context by itself, so `Rel` is enough.
    let sig = quote!(
        fn f(&self) -> (Rel, Self);
    );
    assert_eq!(leak(sig).unwrap(), set(&["Rel"]));
    // The type of an external crate with `Self` in it is one required entry with `Rel` in it (it
    // was the entry `Rel` and an optional one).
    let sig = quote!(
        fn f(&self) -> ::k::W<(Rel,), Self>;
    );
    assert_eq!(leak(sig).unwrap(), set(&[":: k :: W < (Rel ,) , Self >"]));

    // `Rel` as an argument may be a const, so the path is interned as a whole: `Rel` is not leaked
    // as a type (see `tests/leaker/bare_const.rs`).
    let sig = quote!(
        fn f(&self) -> ::k::W<Rel, Self>;
    );
    assert_eq!(leak(sig).unwrap(), set(&[":: k :: W < Rel , Self >"]));

    // The type of an external crate with `Self` in it is an entry, which the Referrer replaces.
    for (ty, entry) in [
        (quote!(::k::W<(), Self>), ":: k :: W < () , Self >"),
        (quote!(::k::W<Self>), ":: k :: W < Self >"),
    ] {
        let sig = quote!(
            fn f(&self) -> #ty;
        );
        assert_eq!(leak(sig).unwrap(), set(&[entry]), "{}", ty);
    }

    // `Self` alone is never leaked.
    for ty in [quote!(Self), quote!(Self::Item), quote!(&Self)] {
        assert_eq!(
            leak(quote!(
                fn f(&self) -> #ty;
            ))
            .unwrap(),
            BTreeSet::new(),
            "{}",
            ty
        );
    }
}

#[test]
fn test_bodies_are_not_analyzed() {
    // The bodies of functions and the values of consts are not analyzed, while the signatures and
    // the types are.
    let item: ItemImpl = parse_quote! {
        impl ::k::Tr for ::k::W {
            const C: RelC = RelCVal::new();
            fn f(&self, a: RelArg) -> RelRet {
                let x: RelBody = RelBody::new();
                fn g() -> RelNested { RelNested::new() }
                x
            }
        }
    };
    let mut leaker = Leaker::new();
    leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    // `::k::W`, the type of an external crate, is an entry, after the others.
    assert_eq!(
        common::type_texts(&referrer),
        ["RelArg", "RelC", "RelRet", ":: k :: W"]
    );

    // Also those of the nested items.
    let items: [Item; 3] = [
        parse_quote! { const C: RelC = RelCVal::new(); },
        parse_quote! { static S: RelS = RelSVal::new(); },
        parse_quote! { fn f() -> RelRet { let x: RelBody = RelBody::new(); x } },
    ];
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        for item in &items {
            view.visit_item(item);
        }
    });
    assert_eq!(
        leaker
            .into_referrer()
            .finished()
            .unwrap()
            .iter()
            .map(|(_, t, _)| quote!(#t).to_string())
            .collect::<BTreeSet<_>>(),
        ["RelC", "RelS", "RelRet"]
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>()
    );
}

/// The items with `len` as the length of an array in a bound, a self type, a binder or a field: a
/// probe of the bounds or of the binder walks it too.
fn items_with_length(len: &Expr) -> Vec<(&'static str, Item)> {
    vec![
        (
            "struct, a bound",
            parse_quote!(
                pub struct S<T>(T)
                where
                    T: From<[u8; #len]> + Into<Rel<T>>;
            ),
        ),
        (
            "impl, a bound",
            parse_quote!(
                impl<T: From<[u8; #len]> + Into<Rel<T>>> S<T> {}
            ),
        ),
        (
            "impl, the self type",
            parse_quote!(
                impl<T: Into<Rel<Self>>> S<[u8; #len], T> {}
            ),
        ),
        (
            "method",
            parse_quote!(
                impl S {
                    fn f<T: From<[u8; #len]> + Into<Rel<T>>>(t: T) {}
                }
            ),
        ),
        (
            "trait method",
            parse_quote!(
                trait Tr {
                    fn f<T>(t: T)
                    where
                        T: From<[u8; #len]> + Into<Rel<T>>;
                }
            ),
        ),
        (
            "binder",
            parse_quote!(
                pub struct S(for<'a> fn(&'a [u8; #len]) -> &'a u8, Rel);
            ),
        ),
        ("field", parse_quote!(pub struct S([u8; #len], Rel);)),
    ]
}

/// A `mod` in an expression of a type (an array length) goes with the type: the analysis is that
/// of the same item without it, the serialized result included (no context is made for the
/// module), whether the item is analyzed by itself or nested in a scope, and nothing panics.
#[test]
fn a_mod_in_an_expression_of_a_type_goes_with_the_type() {
    let with_mod: Expr = parse_quote!({
        mod m {}
        1
    });
    let without: Expr = parse_quote!({ 1 });
    // The serialized result (the Referrer and the errors), with the module's tokens left out.
    let analyze = |item: &Item, nested: bool| -> String {
        let mut leaker = Leaker::new();
        match (nested, item) {
            (true, _) => {
                leaker.enter_generics(&Generics::default(), |view| view.visit_item(item));
            }
            (false, Item::Struct(item)) => {
                leaker.intern_struct(item);
            }
            (false, Item::Trait(item)) => {
                leaker.intern_trait(item);
            }
            (false, Item::Impl(item)) => {
                leaker.intern_impl(item);
            }
            _ => unreachable!("not an item of the table"),
        }
        let result = leaker.into_referrer();
        quote!(#result).to_string().replace("mod m { } ", "")
    };
    for ((name, with), (_, without)) in items_with_length(&with_mod)
        .into_iter()
        .zip(items_with_length(&without))
    {
        for nested in [false, true] {
            assert_eq!(
                analyze(&with, nested),
                analyze(&without, nested),
                "{} (nested: {})",
                name,
                nested
            );
        }
    }
}

/// The items of a `mod` in an expression of a type are nested items: a relative path in them is a
/// cause of the type, which is leaked whole with the module.
#[test]
fn the_items_of_a_mod_in_an_expression_of_a_type_are_nested_items() {
    let ty: Type = parse_quote!(
        [u8; {
            mod m {
                pub struct N(pub Rel);
            }
            1
        }]
    );
    let mut leaker = Leaker::new();
    leaker.intern_struct(&parse_quote!(pub struct S(#ty, Rel2);));
    let referrer = leaker.into_referrer().clean();
    let types: Vec<String> = common::type_texts(&referrer);
    assert_eq!(types, ["Rel2".to_string(), s(&ty)]);
}

/// A `mod` item is not analyzed: `View::visit_item()` of one, or a walk of the View that meets
/// one, gives one `Unreadable` error whose cause is `mod name`, with no paths, and nothing in it
/// is leaked. `assume()` of its assumption accepts it.
#[test]
fn a_mod_item_is_one_unreadable_error() {
    let module: ItemMod = parse_quote!(
        mod m {
            pub struct S(Rel);
        }
    );
    let check = |result: type_leak::Referrer, case: &str| {
        let errors = result.errors();
        assert_eq!(errors.len(), 1, "{}: {}", case, messages(errors));
        let error = &errors[0];
        assert_eq!(error.reason, type_leak::Reason::Unreadable, "{}", case);
        assert_eq!(s(&error.syntax), "mod m", "{}", case);
        let tokens = Assumption::SameTokens(quote!(mod m));
        assert_eq!(error.assumptions, std::slice::from_ref(&tokens), "{}", case);
        assert_eq!(
            messages(errors),
            "cannot analyze the module `m`",
            "{}",
            case
        );
        let accepted = result.assume(move |a: &Assumption| *a == tokens);
        let referrer = accepted
            .finished()
            .unwrap_or_else(|errors| panic!("{}: allow() left {}", case, messages(&errors)));
        assert!(referrer.is_empty(), "{}", case);
    };
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_item(&Item::Mod(module.clone()))
    });
    check(leaker.into_referrer(), "View::visit_item()");
    let file: File = parse_quote!(#module);
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        syn::visit::visit_file(view, &file)
    });
    check(leaker.into_referrer(), "a walk of the View");
}
