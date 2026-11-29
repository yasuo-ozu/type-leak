//! Tests for the helpers for macro authors: the description of the Repeater impl of an entry
//! (`Referrer::repeater_impls()`) and the path that writes an entry through the Repeater module
//! (`DigitProjection::type_of()`).
//!
//! The pieces of the impl and the arguments of an entry are compared with the entry, its context
//! and `DigitProjection::type_of()`, over all the entries of a set of items (the last tests of the
//! section on the pieces of the impls).

use crate::common;
use crate::common::Clean;

use common::{messages, repeater, s, t, with_where};

use syn::*;
use template_quote::quote;
use type_leak::repeater::Projection;
use type_leak::*;

/// The Repeater impl of the `ix`-th entry for the Leaker 7 and the Repeater module
/// `crate::__repeater`.
fn impl_of(result: &Referrer, ix: usize) -> common::Impl {
    common::impls(result, &common::projection(repeater(), 7)).remove(ix)
}

/// Analyzes a whole item the way a downstream macro does. A `mod` stands for the items it holds,
/// nested in a scope of no generics: each has its own `Self`.
fn analyze(item: &Item) -> (Referrer, ContextId) {
    let (result, context) = analyze_referrer(item);
    (result.clean(), context)
}

/// The same, with the Referrer that writes the impls.
fn analyze_referrer(item: &Item) -> (Referrer, ContextId) {
    let mut leaker = Leaker::with_rule(common::std_config());
    let context = common::intern_item(&mut leaker, item);
    let result = leaker.into_referrer();
    assert!(
        result.errors().is_empty(),
        "{}: {}",
        s(item),
        messages(result.errors())
    );
    (result, context)
}

/// Items with lifetimes and their bounds, consts, `?Sized`, defaults, the three meanings of `Self`
/// (none, the implementor of a trait, a type), `Self: 'a`, `Self::A` under a reference, items
/// nested in a scope and an optional entry.
fn samples() -> Vec<Item> {
    vec![
        parse_quote! {
            trait Tr<'a, T: 'a, const N: usize> {
                fn f(&self, x: &'a Wrap<T, N>) -> Rel;
                fn g<U: ?Sized>(&self, u: &U) -> Rel2<U>;
            }
        },
        parse_quote! {
            trait Tr<'a> { fn f(&self, x: &'a Rel<Self>); }
        },
        parse_quote! {
            trait Tr {
                type A;
                fn f(&self) -> Wrap<Self::A>;
                fn g<'a>(&self, x: &'a Rel<Self::A>);
            }
        },
        parse_quote! {
            trait Tr<T, U = Rel<T>> { fn f(&self, t: T) -> Rel<T>; }
        },
        parse_quote! {
            trait Tr<const B: bool> { fn f(&self) -> Wrap<B>; }
        },
        parse_quote! {
            trait Tr<T: ::p::Bound<Self>>: ::core::fmt::Debug {
                fn f<U: ::core::cmp::PartialEq<Self>>(&self) -> Wrap2<U>;
                fn g(&self) -> Rel4<m!(Self, [u8; 1])>;
                fn h(&self, t: Rel5<T>);
            }
        },
        parse_quote! {
            struct S<'a, T: 'a + Clone> { f: &'a Rel<Self>, g: Wrap<T>, h: ::foo::X }
        },
        parse_quote! {
            enum E<T> { A(Wrap<Self>), B(Rel<T>) }
        },
        parse_quote! {
            union U<T: Copy> { a: ::core::mem::ManuallyDrop<Wrap<T>> }
        },
        parse_quote! {
            impl<T: Clone> ::p::Tr for W<T> { fn f(&self) -> Wrap<Self> { todo!() } }
        },
        parse_quote! {
            mod m {
                pub struct S<T> { x: Rel<T> }
                pub trait Tr {
                    fn f(&self) -> Rel2;
                    fn g<const B: bool>(&self) -> Wrap<B>;
                }
                pub type A = Rel3;
            }
        },
    ]
}

// ── entries ──────────────────────────────────────────────────────────────────────────────────

/// The impl of an entry with no generics and no `Self` is for `()` and declares nothing: no
/// generics or where clause, and `()` as its arguments.
fn assert_declares_nothing(r: &common::Impl) {
    assert_eq!(declared(&r.generics), "");
    assert_eq!(s(&r.self_ty), "()");
    assert_eq!(s(&common::impl_args(r)), "()");
}

/// The sumtype shape: `Leaker::new()` (no allowed path) and `intern_trait(..)` on a trait
/// whose only entries are the absolute types of external crates. `iter()` counts them, and the impl
/// of the Repeater for each is for `()` and declares nothing (no generics, no `Self`), with the
/// entry as the type.
#[test]
fn a_trait_with_only_external_types_has_entries_that_declare_nothing() {
    let item: ItemTrait = parse_quote! {
        pub trait Reader {
            fn read(&mut self, buf: &mut [::core::primitive::u8])
                -> ::std::io::Result<::core::primitive::usize>;
            fn cause(&self) -> ::core::option::Option<&(dyn ::std::error::Error + 'static)>;
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result;
        }
    };
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let referrer = result.clone().clean();
    assert_eq!(
        common::type_texts(&referrer),
        [
            ":: std :: io :: Result < :: core :: primitive :: usize >",
            "dyn :: std :: error :: Error + 'static"
        ]
    );
    for (ix, ty) in common::types(&referrer).enumerate() {
        assert!(common::entry(&referrer, ix).self_ty.is_none());
        assert!(common::entry(&referrer, ix).generics.params.is_empty());
        // The impl, which is what the macro emits (`type Type = #ty`).
        let r = impl_of(&result, ix);
        assert_declares_nothing(&r);
        assert_eq!(s(&r.ty), s(ty));
    }
}

// ── repeater_impls ───────────────────────────────────────────────────────────────────────────

#[test]
fn repeater_impl_for_an_entry_that_does_not_name_self() {
    let (result, _) = analyze_referrer(&parse_quote! {
        trait Tr<'a, T: 'a + Clone, U> where U: Into<T> {
            fn f(&self, x: &'a Wrap<T, U>) -> Rel;
        }
    });
    let referrer = result.clone().clean();
    let wrap = common::types(&referrer)
        .position(|ty| s(ty) == "& 'a Wrap < T , U >")
        .unwrap();
    // `()` implements it: no parameter is declared, and `T: 'a` is encoded, not declared.
    let r = impl_of(&result, wrap);
    assert_eq!(
        with_where(&r.generics),
        with_where(&parse_quote!(<'a, T: Clone, U: Into<T>>))
    );
    assert_eq!(s(&r.self_ty), "()");
    assert_eq!(
        s(&common::impl_args(&r)),
        t(parse_quote!((&'a (), T, U, &'a T, &'a U)))
    );
    assert_eq!(s(&r.ty), "& 'a Wrap < T , U >");
    // An entry of a context with no generics: nothing is declared.
    let rel = common::types(&referrer)
        .position(|ty| s(ty) == "Rel")
        .unwrap();
    let r = impl_of(&result, rel);
    assert_declares_nothing(&r);
    assert_eq!(s(&r.ty), "Rel");
}

#[test]
fn repeater_impl_for_the_implementor_of_a_trait() {
    let (result, _) = analyze_referrer(&parse_quote! {
        trait Tr<'a, T> {
            type A;
            fn f(&self, x: &'a Rel<Self::A>) -> Wrap<T, Self>;
        }
    });
    let referrer = result.clone().clean();
    let wrap = common::types(&referrer)
        .position(|ty| s(ty) == "Wrap < T , Self >")
        .unwrap();
    // The parameter has the bound of the trait with its arguments, and replaces `Self`.
    let r = impl_of(&result, wrap);
    assert_eq!(
        with_where(&r.generics),
        with_where(&parse_quote!(<'a, T, __S: ?::core::marker::Sized + Tr<'a, T>>))
    );
    assert_eq!(s(&r.self_ty), "__S");
    assert_eq!(s(&r.ty), "Wrap < T , __S >");
    // `&'a Rel<Self::A>` is under a reference: the predicate of `Self::A` is in its where clause,
    // and as the first predicate it is parenthesized, or rustc takes `where <__S>` for generics.
    let rel = common::types(&referrer)
        .position(|ty| s(ty) == "& 'a Rel < Self :: A >")
        .unwrap();
    let r = impl_of(&result, rel);
    let clause = r.generics.where_clause.as_ref().unwrap();
    assert_eq!(
        s(&clause.predicates.first().unwrap()),
        "(< __S > :: A) : 'a"
    );
    assert_eq!(s(&r.ty), "& 'a Rel < < __S > :: A >");
}

#[test]
fn repeater_impl_for_a_type_is_for_the_type() {
    let (result, _) = analyze_referrer(&parse_quote! {
        struct S<'a, T: 'a> { f: &'a Rel<Self>, g: Wrap<T> }
    });
    let referrer = result.clone().clean();
    let rel = common::types(&referrer)
        .position(|ty| s(ty) == "& 'a Rel < Self >")
        .unwrap();
    // The impl is for the struct, with `Self` as written and as the argument of `Self: 'a`.
    let r = impl_of(&result, rel);
    assert_eq!(s(&r.self_ty), "S < 'a , T >");
    assert_eq!(with_where(&r.generics), with_where(&parse_quote!(<'a, T>)));
    assert_eq!(
        s(&common::impl_args(&r)),
        t(parse_quote!((&'a (), T, &'a T, &'a Self)))
    );
    assert_eq!(s(&r.ty), "& 'a Rel < Self >");
    // What does not name `Self` is for `()`.
    let wrap = common::types(&referrer)
        .position(|ty| s(ty) == "Wrap < T >")
        .unwrap();
    let r = impl_of(&result, wrap);
    assert_eq!(s(&r.self_ty), "()");
}

/// A type that uses a const without a slot is no entry, so it has no impl: the impls
/// are those of the other entries, and the analysis reports each such const once, after the errors
/// of the types written as written.
#[test]
fn repeater_impls_has_no_impl_for_a_type_that_uses_a_const_without_a_slot() {
    let impls = |generics: &str| {
        let item: Item = parse_str(&format!(
            "trait Tr{} {{ fn f(&self) -> Wrap<N>; fn g(&self) -> Wrap2<M>; fn h(&self) -> Wrap3<K, M>; }}",
            generics
        ))
        .unwrap();
        let mut leaker = Leaker::with_rule(common::std_config());
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        let errors: Vec<(Reason, String)> = (result.errors().iter())
            .map(|error| (error.reason, s(&error.syntax)))
            .collect();
        let impls = common::impls(&result, &common::projection(repeater(), 7));
        let types: Vec<String> = impls.iter().map(|r| s(&r.ty)).collect();
        (types, errors)
    };
    // `M` and `K` have no slot: only `Wrap<N>` is an entry.
    let (types, errors) =
        impls("<const N: usize, const M: ::my_crate::AliasM, const K: ::my_crate::AliasK>");
    assert_eq!(types, ["Wrap < N >"]);
    let expected = [
        (Reason::ConstWithoutSlot, "Wrap2 < M >"),
        (Reason::ConstWithoutSlot, "Wrap3 < K , M >"),
        (Reason::ConstWithoutSlot, ":: my_crate :: AliasM"),
        (Reason::ConstWithoutSlot, ":: my_crate :: AliasK"),
    ];
    let expected: Vec<(Reason, String)> = (expected.iter())
        .map(|(reason, cause)| (*reason, cause.to_string()))
        .collect();
    assert_eq!(errors, expected);
    // Every const has a slot: three impls, no error.
    let (types, errors) = impls("<const N: usize, const M: usize, const K: bool>");
    assert_eq!(types, ["Wrap < N >", "Wrap2 < M >", "Wrap3 < K , M >"]);
    assert!(errors.is_empty(), "{:?}", errors);
}

/// Asserts that `generics` are declared in the order that every rustc accepts: the lifetimes, then
/// the types, then the consts (before 1.59 a type after a const is an error).
fn assert_declared_in_order(generics: &Generics, what: &str) {
    let rank = |param: &GenericParam| match param {
        GenericParam::Lifetime(_) => 0,
        GenericParam::Type(_) => 1,
        GenericParam::Const(_) => 2,
    };
    let ranks: Vec<_> = generics.params.iter().map(rank).collect();
    assert!(
        ranks.windows(2).all(|w| w[0] <= w[1]),
        "{}: {}",
        what,
        s(generics)
    );
}

/// Each impl is in the trait `Repeater{KEY % M}` of the module, with `(id << 64) | entry` as the
/// last argument of its path, and it has the two attributes and the one `type Type`. The
/// generics are declared in the order of every rustc (F53 in `tests/findings/findings.rs`: the
/// parameter for the implementor came after the const parameters). The test computes `KEY` and
/// the trait itself.
#[test]
fn a_repeater_impl_has_the_trait_of_its_key_and_the_documented_attributes() {
    let attributes: Vec<Attribute> = vec![
        parse_quote!(#[doc(hidden)]),
        parse_quote!(#[allow(deprecated, unknown_lints, non_local_definitions)]),
    ];
    let (mut compared, mut with_consts) = (0, 0);
    let mut classes = std::collections::BTreeSet::new();
    for item in samples().into_iter().chain(host_samples()) {
        let (result, _) = analyze_referrer(&item);
        for id in [5u64, 6, 77] {
            for r in common::impls(&result, &common::projection(repeater(), id)) {
                let what = format!("{}: {} ({})", s(&item), r.entry, id);
                let imp = &r.item;
                // The attributes, in this order.
                let written: Vec<String> = imp.attrs.iter().map(s).collect();
                let documented: Vec<String> = attributes.iter().map(s).collect();
                assert_eq!(written, documented, "{}", what);
                // The generics.
                assert_declared_in_order(&imp.generics, &what);
                with_consts += imp
                    .generics
                    .params
                    .iter()
                    .any(|param| matches!(param, GenericParam::Const(_)))
                    as usize;
                // The `KEY`: the last argument, a `u128` literal.
                let key = (u128::from(id) << 64) | r.entry.index() as u128;
                let (bang, path, _) = imp.trait_.as_ref().expect("an impl of a trait");
                assert!(bang.is_none(), "{}", what);
                let arguments = match &path.segments.last().expect("a segment").arguments {
                    PathArguments::AngleBracketed(arguments) => &arguments.args,
                    other => panic!("{}: not the arguments of a trait: {}", what, s(other)),
                };
                assert_eq!(arguments.len(), 2, "{}", what);
                assert!(
                    matches!(
                        arguments.first(),
                        Some(GenericArgument::Type(Type::Tuple(_)))
                    ),
                    "{}",
                    what
                );
                match arguments.last() {
                    Some(GenericArgument::Const(Expr::Lit(ExprLit {
                        lit: Lit::Int(literal),
                        ..
                    }))) => {
                        assert_eq!(literal.suffix(), "u128", "{}", what);
                        assert_eq!(literal.base10_parse::<u128>().unwrap(), key, "{}", what);
                    }
                    other => panic!("{}: the KEY is not a literal: {:?}", what, other.map(s)),
                }
                // The trait: `MODULE::Repeater{KEY % M}`.
                let class = key % common::TRAITS as u128;
                classes.insert(class);
                let mut trait_path = path.clone();
                trait_path.segments.last_mut().unwrap().arguments = PathArguments::None;
                let mut expected = repeater();
                expected
                    .segments
                    .push(parse_str(&format!("Repeater{}", class)).unwrap());
                assert_eq!(s(&trait_path), s(&expected), "{}", what);
                // The one item.
                match imp.items.as_slice() {
                    [ImplItem::Type(ty)] => assert_eq!(ty.ident, "Type", "{}", what),
                    items => panic!("{}: {} items, not `type Type`", what, items.len()),
                }
                compared += 1;
            }
        }
    }
    assert!(compared > 50, "{}", compared);
    assert!(with_consts > 5, "{}", with_consts);
    assert!(classes.len() > 5, "{:?}", classes);
}

// ── The arguments of the Repeater ────────────────────────────────────────────────────────────

// ── The pieces of the impls, against the entry and its projection ────────────────────────────

/// The lifetime bounds written on the parameters of `generics`: on a lifetime or on a type.
fn lifetime_bounds(generics: &Generics) -> usize {
    generics
        .params
        .iter()
        .map(|param| match param {
            GenericParam::Lifetime(param) => param.bounds.len(),
            GenericParam::Type(param) => param
                .bounds
                .iter()
                .filter(|bound| matches!(bound, TypeParamBound::Lifetime(_)))
                .count(),
            GenericParam::Const(_) => 0,
        })
        .sum()
}

/// The elements of a tuple type.
fn elements(ty: &Type) -> usize {
    match ty {
        Type::Tuple(tuple) => tuple.elems.len(),
        other => panic!("not a tuple: {}", s(other)),
    }
}

/// The generics with their where clause, as the impl declares them.
fn declared(generics: &Generics) -> String {
    with_where(generics).trim().to_string()
}

/// The first argument of the Repeater that `DigitProjection::type_of()` writes for an entry, with
/// `self_ty` for `Self` (the entry's own generics, by their names).
fn projected(context: &Context, entry: EntryId, self_ty: &Type) -> Type {
    let projection = common::projection(repeater(), 7)
        .type_of(self_ty, context, entry)
        .unwrap();
    common::projection_args(&projection)
}

/// An impl of an entry that needs `Self: 'a`, implied by the reference or written, declares the
/// generics of the context and the parameter for the implementor, but not the bound: the argument
/// of the Repeater encodes it as `&'a __S`. A predicate of the same where clause stays, with the
/// parameter for `Self`. The context is checked by `a_written_bound_is_the_same_as_an_implied_one`
/// in `tests/output/outlives_bounds.rs`.
#[test]
fn the_impl_of_an_entry_that_needs_self_outlives_encodes_the_bound_and_never_declares_it() {
    let items: Vec<ItemTrait> = vec![
        parse_quote! {
            trait Tr {
                fn f<'a, T>(&self, x: &'a Rel<(Self, T)>) where Self: ::core::marker::Sized;
            }
        },
        parse_quote! {
            trait Tr {
                fn f<'a, T: 'a>(&self, x: Rel<'a, (Self, T)>)
                where Self: ::core::marker::Sized + 'a;
            }
        },
    ];
    for item in items {
        let (result, _) = analyze_referrer(&Item::Trait(item.clone()));
        let referrer = result.clone().clean();
        let what = s(&item);
        let context = common::entry(&referrer, 0);
        // The context has the bound of `T` and the `Sized`, and `Self: 'a` apart.
        assert_eq!(
            declared(&context.generics),
            "< 'a , T : 'a > where Self : :: core :: marker :: Sized",
            "{}",
            what
        );
        assert_eq!(
            context.self_outlives.iter().map(s).collect::<Vec<_>>(),
            ["'a"],
            "{}",
            what
        );
        // The impl: neither `T: 'a` nor `Self: 'a` is declared, and `Self` is the parameter.
        let r = impl_of(&result, 0);
        assert_eq!(
            declared(&r.generics),
            "< 'a , T , __S : ? :: core :: marker :: Sized + Tr > where __S : :: core :: marker :: Sized",
            "{}",
            what
        );
        assert_eq!(
            s(&common::impl_args(&r)),
            t(parse_quote!((&'a (), T, &'a T, &'a __S))),
            "{}",
            what
        );
    }
}

/// The impl declares the generics of the entry's context without the bounds that its argument of the
/// Repeater encodes: a bound by a lifetime parameter, on a type or on a lifetime. A bound by
/// `'static` or by a lifetime that is no parameter, a trait bound, a const, and a predicate that is
/// not on a parameter stay. What is dropped is exactly what the argument adds after the parameters,
/// and nothing is left to encode in what is declared.
#[test]
fn the_impl_declares_the_generics_but_the_bounds_that_the_argument_encodes() {
    let rows: Vec<(ItemTrait, &str)> = vec![
        (
            parse_quote! {
                trait Tr<
                    'a, 'b: 'a, T: 'a + ::core::clone::Clone, U: 'static, V: 'c, W: ?Sized + 'b,
                    const N: usize
                > {
                    fn f(&self) -> All<'a, 'b, T, U, V, W, N>;
                }
            },
            "< 'a , 'b , T : :: core :: clone :: Clone , U : 'static , V : 'c , W : ? Sized , const N : usize >",
        ),
        // Only the lifetime parameters of the generics count.
        (
            parse_quote!(trait Tr<'b: 'b> { fn f(&self) -> All<'b>; }),
            "< 'b >",
        ),
        (
            parse_quote!(trait Tr<T: 'a> { fn f(&self) -> All<T>; }),
            "< T : 'a >",
        ),
        (
            parse_quote!(trait Tr<'a, 'b: 'a + 'c, T: 'a> { fn f(&self) -> All<'a, 'b, T>; }),
            "< 'a , 'b : 'c , T >",
        ),
        (
            parse_quote! {
                trait Tr<'a, T: ::core::clone::Clone + 'a, U: 'a + 'static> {
                    fn f(&self) -> All<'a, T, U>;
                }
            },
            "< 'a , T : :: core :: clone :: Clone , U : 'static >",
        ),
        (
            parse_quote!(trait Tr<'a, T> { fn f(&self) -> All<'a, T>; }),
            "< 'a , T >",
        ),
        (
            parse_quote!(trait Tr { fn f(&self) -> All; }),
            "",
        ),
        // A where predicate on a parameter is moved to it, so it is encoded as a bound is; one
        // on another type is not, and is declared.
        (
            parse_quote! {
                trait Tr<'a, T> where T: 'a, ::std::vec::Vec<T>: ::core::clone::Clone {
                    fn f(&self) -> All<'a, T>;
                }
            },
            "< 'a , T > where :: std :: vec :: Vec < T > : :: core :: clone :: Clone",
        ),
        (
            parse_quote! {
                trait Tr<'a, T> where ::std::vec::Vec<T>: 'a { fn f(&self) -> All<'a, T>; }
            },
            "< 'a , T > where :: std :: vec :: Vec < T > : 'a",
        ),
    ];
    for (item, expected) in rows {
        let what = s(&item);
        let (result, _) = analyze_referrer(&Item::Trait(item));
        let referrer = result.clone().clean();
        let (entry, _, context) = referrer.iter().next().unwrap();
        let r = impl_of(&result, 0);
        assert_eq!(declared(&r.generics), expected, "{}", what);
        // The argument has an element for each parameter, then one for each bound dropped.
        let extra = elements(&common::impl_args(&r)) - context.generics.params.len();
        let dropped = lifetime_bounds(&context.generics) - lifetime_bounds(&r.generics);
        assert_eq!(extra, dropped, "{}", what);
        // Nothing is left to encode in what is declared: a context that has it as its generics
        // encodes the parameters only.
        let mut context = context.clone();
        context.generics = r.generics.clone();
        let args = projected(&context, entry, &parse_quote!(Self));
        assert_eq!(elements(&args), r.generics.params.len(), "{}", what);
    }
}

/// The top-level context that the Leaker returns, and the Referrer, reach the Referrer's side as
/// tokens. The arguments of the trait written at a site are completed for the generics as written
/// (the order and the defaults are the trait's), and then go by name to the generics of each context,
/// which are in the canonical form (sorted by kind and name, no defaults): matching them by
/// position would be wrong.
#[test]
fn the_top_level_context_reaches_the_referrer_side_through_tokens() {
    let tr: ItemTrait = parse_quote! {
        trait Tr<'a, const N: usize, T: 'a, U = ::core::primitive::u8> {
            fn f(&self, x: Rel<'a, T>) -> Wrap<N>;
            fn g(&self) -> All<'a, N, T, U>;
        }
    };
    let mut leaker = Leaker::new();
    let top_level = leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    // (The Referrer and the context id read back together: `encode.rs`.)
    let parsed: Referrer = parse2(quote!(#referrer)).unwrap();

    // The arguments of the trait, as written at a site: the default for `U` is omitted.
    let args: AngleBracketedGenericArguments = parse_quote!(<'q, 3, u16>);
    let completed = common::completed_args(&parsed, top_level, &tr.generics, &args.args).unwrap();
    let rows: [(&str, &str, &[&str]); 3] = [
        ("Rel < 'a , T >", "< 'a , T : 'a >", &["'q", "u16"]),
        ("Wrap < N >", "< const N : usize >", &["3"]),
        (
            "All < 'a , N , T , U >",
            "< 'a , T : 'a , U , const N : usize >",
            &["'q", "u16", ":: core :: primitive :: u8", "3"],
        ),
    ];
    assert_eq!(parsed.iter().count(), rows.len());
    for (entry, generics, expected) in rows {
        let (_, _, context) = parsed.iter().find(|(_, ty, _)| s(*ty) == entry).unwrap();
        assert_eq!(s(&context.generics), generics, "{}", entry);
        let site = common::answers(&tr.generics.params, &completed);
        let args = common::generic_args(&context.generics, site).unwrap();
        assert_eq!(
            args.iter().map(s).collect::<Vec<_>>(),
            expected,
            "{}",
            entry
        );
    }
}

/// `Self` replaced by the parameter in the printed tokens of a type: `Self::A` is `<__S>::A`.
fn replace_self(text: &str) -> String {
    text.replace("Self ::", "< __S > ::").replace("Self", "__S")
}

/// The pieces of the impl of every entry of every sample, for a parameter that stands for the
/// implementor: the entry, the trait and its argument (the one that `DigitProjection::type_of()`
/// writes with the same `Self`), the type (`Self` is the parameter where the implementor is one),
/// the type it is for, and the generics it declares: the generics of the context with the parameter
/// for the implementor before the consts, no bound that the argument encodes, and no `Self` left
/// where it is a parameter
#[test]
fn the_pieces_of_every_repeater_impl_agree_with_the_entry_and_its_projection() {
    let self_param: Ident = parse_quote!(__S);
    let mut checked = 0;
    for item in samples() {
        let (result, _) = analyze_referrer(&item);
        let referrer = result.clone().clean();
        let impls = common::impls(&result, &common::projection(repeater(), 7));
        for (n, r) in impls.into_iter().enumerate() {
            let (entry, ty, context) = referrer.iter().nth(n).unwrap();
            let what = format!("{}: {}", s(&item), s(ty));
            assert_eq!(r.entry, entry, "{}", what);

            // `Self` as the impl writes it, and the type it is for: `()` where the path has the
            // host `()`, the type for a `Type`, else the parameter.
            let is_type = matches!(context.self_ty, Some(SelfRequirement::Type(_)));
            let is_unit = !common::needs_self(&referrer, entry);
            let (self_ty, self_in_impl): (String, Type) = match context.self_ty.as_ref() {
                _ if is_unit => ("()".to_string(), parse_quote!(())),
                Some(SelfRequirement::Type(self_ty)) => (s(self_ty), parse_quote!(Self)),
                _ => ("__S".to_string(), parse_quote!(__S)),
            };
            assert_eq!(s(&r.self_ty), self_ty, "{}", what);

            // The path is the trait of the module, with the argument of the projection and no key.
            let args = projected(context, entry, &self_in_impl);
            let tr = common::repeater_trait(&r);
            let path: Path = parse_quote!(#tr<#args>);
            assert_eq!(s(&r.path), s(&path), "{}", what);

            // The leaked type, with the parameter for `Self` where `Self` is the implementor.
            let leaked = s(ty);
            let leaked = match context.self_ty {
                Some(SelfRequirement::Type(_)) | None => leaked,
                _ if is_unit => leaked,
                _ => replace_self(&leaked),
            };
            assert_eq!(s(&r.ty), leaked, "{}", what);

            // The generics: those of the context and the parameter for the implementor.
            let declares_param = r.generics.params.iter().any(
                |param| matches!(param, GenericParam::Type(param) if param.ident == self_param),
            );
            assert_eq!(declares_param, !is_type && !is_unit, "{}", what);
            assert_eq!(
                r.generics.params.len(),
                context.generics.params.len() + declares_param as usize,
                "{}",
                what
            );
            if !is_type && context.self_ty.is_some() {
                assert!(
                    !with_where(&r.generics).contains("Self"),
                    "{}: {}",
                    what,
                    with_where(&r.generics)
                );
            }
            // No bound is left that the argument encodes, and the argument has an element for each
            // bound dropped and for each `Self: 'a` of a lifetime of the generics.
            let lifetimes: Vec<&Lifetime> = r
                .generics
                .params
                .iter()
                .filter_map(|param| match param {
                    GenericParam::Lifetime(param) => Some(&param.lifetime),
                    _ => None,
                })
                .collect();
            let has_lifetime_bound = r.generics.params.iter().any(|param| match param {
                GenericParam::Lifetime(param) => {
                    param.bounds.iter().any(|bound| lifetimes.contains(&bound))
                }
                GenericParam::Type(param) => param.bounds.iter().any(|bound| {
                    matches!(bound, TypeParamBound::Lifetime(lifetime) if lifetimes.contains(&lifetime))
                }),
                GenericParam::Const(_) => false,
            });
            assert!(!has_lifetime_bound, "{}: {}", what, s(&r.generics));
            let self_elements = context
                .self_outlives
                .iter()
                .filter(|lifetime| lifetimes.contains(lifetime))
                .count();
            assert_eq!(
                elements(&common::impl_args(&r)) - context.generics.params.len(),
                lifetime_bounds(&context.generics) - lifetime_bounds(&r.generics) + self_elements,
                "{}",
                what
            );
            checked += 1;
        }
    }
    assert!(checked > 20, "{}", checked);
}

/// The arguments of the Repeater for an entry at a site are the projection's, with the names that
/// the site answers replaced: where it answers none (the scope of the analysis) they are the impl's
/// own arguments, and where it answers the generics of the item, and `Self` is the host, they are
/// the arguments for it. Both are written here, for some entries.
#[test]
fn the_arguments_at_a_site_are_the_projection_with_the_names_of_the_site_replaced() {
    // The scope of the analysis: a lifetime is `&'a ()`, a type is itself or, if it is `?Sized`,
    // `*const T`, a const is `[(); N]` or a slot of the Repeater, `T: 'a` is `&'a T`, and `Self:
    // 'a` is `&'a` and the host.
    let own_host: Type = parse_quote!(__S);
    let scope_rows: Vec<(Item, &str, &str)> = vec![
        (
            parse_quote!(
                trait Tr<'a, T: 'a, const N: usize> {
                    fn f(&self, x: &'a Wrap<T, N>);
                }
            ),
            "& 'a Wrap < T , N >",
            "(&'a (), T, [(); N], &'a T)",
        ),
        (
            parse_quote!(
                struct S<T: ?Sized, const N: u8>(Wrap<T, N>);
            ),
            "Wrap < T , N >",
            "(*const T, *const dyn crate::__repeater::Repeater0<(), 0, false, '\\0', N, Type = ()>)",
        ),
        (
            parse_quote!(
                trait Tr<const B: bool> {
                    fn f(&self) -> Wrap<B>;
                }
            ),
            "Wrap < B >",
            "(*const dyn crate::__repeater::Repeater0<(), 0, B, Type = ()>,)",
        ),
        (
            parse_quote!(
                struct S<'a, T: 'a + Clone> {
                    f: &'a Rel<Self>,
                }
            ),
            "& 'a Rel < Self >",
            "(&'a (), T, &'a T, &'a __S)",
        ),
        // The generics of a method are those of the entry's context, by their own names.
        (
            parse_quote!(
                trait Tr {
                    fn f<'a, T: 'a + ?Sized, const N: usize>(&self, x: &'a Rel<T, [u8; N]>);
                }
            ),
            "Rel < T , [u8 ; N] >",
            "(&'a (), *const T, [(); N], &'a T)",
        ),
    ];
    for (item, entry, expected) in scope_rows {
        let (referrer, _) = analyze(&item);
        let ix = common::types(&referrer)
            .position(|ty| s(ty) == entry)
            .unwrap();
        let got = common::repeater_args_at(
            &repeater(),
            common::entry(&referrer, ix),
            common::identity(),
            Some(&own_host),
        )
        .unwrap();
        let expected: Type = parse_str(expected).unwrap();
        assert_eq!(s(&got), s(&expected), "{}: {}", s(&item), entry);
    }

    // At a site: the generics of the item take the arguments it gives, those of a method are passed
    // by their own names, and `Self: 'a` names the host.
    let host: Type = parse_quote!(Host<u8>);
    let items = samples();
    let rows: Vec<(usize, &str, &str, &str)> = vec![
        (
            0,
            "& 'a Wrap < T , N >",
            "<'static, u8, 3>",
            "(&'static (), u8, [(); { 3 }], &'static u8)",
        ),
        (0, "Rel2 < U >", "<'static, u8, 3>", "(*const U,)"),
        (
            1,
            "& 'a Rel < Self >",
            "<'static>",
            "(&'static (), &'static Host<u8>)",
        ),
        (
            6,
            "& 'a Rel < Self >",
            "<'static, u8>",
            "(&'static (), u8, &'static u8, &'static Host<u8>)",
        ),
        // The bound `T: 'a` of the struct is in the context of `Wrap<T>`, with its lifetime.
        (
            6,
            "Wrap < T >",
            "<'static, u8>",
            "(&'static (), u8, &'static u8)",
        ),
    ];
    for (which, entry, args, expected) in rows {
        let item = &items[which];
        let generics = match item {
            Item::Trait(item) => &item.generics,
            Item::Struct(item) => &item.generics,
            other => panic!("{}", s(other)),
        };
        let (referrer, top_level) = analyze(item);
        let ix = common::types(&referrer)
            .position(|ty| s(ty) == entry)
            .unwrap();
        let args: AngleBracketedGenericArguments = parse_str(args).unwrap();
        let completed = common::completed_args(&referrer, top_level, generics, &args.args).unwrap();
        let got = common::repeater_args_at(
            &repeater(),
            common::entry(&referrer, ix),
            common::answers(&generics.params, &completed),
            Some(&host),
        )
        .unwrap();
        let expected: Type = parse_str(expected).unwrap();
        assert_eq!(s(&got), s(&expected), "{}: {}", s(item), entry);
    }
}

// ── The host of a path, and the impl of an entry that names Self ─────────────────────────────

/// The samples, and the shapes that tell the entries that need `Self` apart: a trait whose generics
/// name `Self` and whose default does not, a struct whose bound names its own `Self`
/// (`SelfRequirement::Any`), an impl and nested items with a trait, a `pub` struct whose own `Self`
/// needs no host (`SelfRequirement::Public`), and one that keeps `SelfRequirement::Type`.
fn host_samples() -> Vec<Item> {
    let mut items = samples();
    items.extend([
        parse_quote! {
            trait Tr<T: AsRef<Self>, U = Rel<T>> { fn f(&self, t: T) -> U; fn g(&self) -> Wrap<Self>; }
        },
        parse_quote! {
            struct S<T: AsRef<Self>> { a: Wrap<T>, b: Rel, c: ::p::W<Self> }
        },
        parse_quote! {
            impl<T: Clone> ::p::Tr<Rel2<T>> for W<T> { fn f(&self) -> Rel3 { todo!() } }
        },
        parse_quote! {
            mod m {
                pub trait Tr<T: AsRef<Self>, U = Rel<T>> { fn f(&self) -> Wrap<Self::A>; }
                pub struct S<'a, T: 'a> { x: &'a Rel<T> }
            }
        },
        // `Self` is the type of a `pub` item: the path has the host `()`.
        parse_quote! {
            pub struct P<'a, T: 'a + Clone, const N: usize> {
                a: &'a Wrap<Self, N>,
                b: Rel<Self>,
                t: &'a T,
            }
        },
        // The inferred bounds of the type are not known (a path with a lifetime argument in a
        // field), so `Self` stays the type, and the path has a host.
        parse_quote! {
            pub struct Q<'a, T> { it: ::core::slice::Iter<'a, T>, w: Wrap<Self, 7> }
        },
    ]);
    items
}

fn names_self(generics: &Generics) -> bool {
    fn has_self(tokens: proc_macro2::TokenStream) -> bool {
        tokens.into_iter().any(|tree| match tree {
            proc_macro2::TokenTree::Ident(ident) => ident == "Self",
            proc_macro2::TokenTree::Group(group) => has_self(group.stream()),
            _ => false,
        })
    }
    let where_clause = &generics.where_clause;
    has_self(quote!(#generics #where_clause))
}

/// `DigitProjection::type_of()` and `repeater_impls()` agree for every entry: the host of the path
/// is `Self` exactly if the entry needs it, that is, its context has a self type (not a `pub`
/// item's own) or its generics name `Self` (`common::needs_self()` reads it from the path), and the
/// impl of an entry whose path has the host `()` is for `()` and declares no parameter, whatever
/// the Leaker's id, in a trait that depends on the key only. The impl of an entry whose path has a
/// host is for the self type, or a parameter that the bound of the context holds for: never for
/// `()`.
#[test]
fn the_host_of_a_path_is_self_exactly_for_an_entry_that_needs_it() {
    let (mut hosted, mut other, mut generic_self, mut public, mut typed) = (0, 0, 0, 0, 0);
    let mut traits = std::collections::BTreeSet::new();
    for item in host_samples() {
        let (result, _) = analyze_referrer(&item);
        let referrer = result.clone().clean();
        for id in [0, 1, 7, 12345, u64::MAX] {
            let impls = common::impls(&result, &common::projection(repeater(), id));
            for (ix, r) in impls.iter().enumerate() {
                let what = format!("{}: {} ({})", s(&item), ix, id);
                let entry = common::entry_id_at(&referrer, ix);
                assert_eq!(r.entry, entry, "{}", what);
                // The `Self` of a `pub` item needs no host: its impl writes the item's type.
                let public_self = matches!(
                    common::entry(&referrer, ix).self_ty,
                    Some(SelfRequirement::Public(_))
                );
                let own_self = common::entry(&referrer, ix).self_ty.is_some() && !public_self;
                let generics_self = names_self(&common::entry(&referrer, ix).generics);
                let needs_self = common::needs_self(&referrer, entry);
                assert_eq!(
                    needs_self,
                    own_self || (generics_self && !public_self),
                    "{}",
                    what
                );
                // The path is in a trait of the module, which no other part of the impl depends on.
                traits.insert(s(&common::repeater_trait(r)));
                if needs_self {
                    hosted += 1;
                    generic_self += (!own_self) as usize;
                    // The old form: for the type, or for the parameter `__S` that the generics
                    // declare.
                    match &common::entry(&referrer, ix).self_ty {
                        Some(SelfRequirement::Type(ty)) => {
                            typed += 1;
                            assert_eq!(s(&r.self_ty), s(ty), "{}", what)
                        }
                        _ => {
                            assert_eq!(s(&r.self_ty), "__S", "{}", what);
                            assert!(s(&r.generics).contains("__S"), "{}", what);
                        }
                    }
                } else {
                    other += 1;
                    // The host is `()` (the entries of a `pub` item's own `Self` too): the impl is
                    // for `()`, and declares no parameter for `Self`.
                    assert_eq!(s(&r.self_ty), "()", "{}", what);
                    assert!(!s(&r.generics).contains("__S"), "{}", what);
                    public += public_self as usize;
                    // The same impl for every id, but for its trait and key.
                    let first =
                        common::impls(&result, &common::projection(repeater(), 1)).remove(ix);
                    assert_eq!(r.generics, first.generics, "{}", what);
                    assert_eq!(r.ty, first.ty, "{}", what);
                    assert_eq!(
                        s(&common::impl_args(r)),
                        s(&common::impl_args(&first)),
                        "{}",
                        what
                    );
                }
            }
        }
    }
    assert!(hosted > 50 && other > 50, "{} {}", hosted, other);
    // Both kinds of `pub` item were there: the entries of a `Public` `Self` have the host `()`.
    assert!(public > 5 && typed > 5, "{} {}", public, typed);
    // The entries of a default whose generics name `Self` while it does not: they were looked for.
    assert!(generic_self > 0);
    // The keys of the ids and entries reach several traits.
    assert!(traits.len() > 5, "{:?}", traits);
}

/// `DigitProjection::type_of()` writes the host of the path for every entry: `Self` as given where
/// the entry needs it, `()` for the others. With the self type of the impl given for `Self`, the
/// path is the impl's trait path: the arguments and the `KEY` agree, and the host is the self type
/// of the impl (`Self` for the impl of a type) or `()`.
#[test]
fn projection_of_writes_the_host_of_the_impl_of_every_entry() {
    let host: Type = parse_quote!(Host);
    // The entries that need the host, and those that do not.
    let mut counts = [0; 2];
    for item in host_samples() {
        let (result, _) = analyze_referrer(&item);
        let referrer = result.clone().clean();
        for id in [0, 7, 12345] {
            let projection = common::projection(repeater(), id);
            let impls = common::impls(&result, &projection);
            for (entry, _, context) in referrer.iter() {
                let what = format!("{}: {} ({})", s(&item), entry, id);
                let written = projection
                    .type_of(&host, context, entry)
                    .unwrap_or_else(|e| panic!("{}: {}", what, e));
                let needs_self = common::needs_self(&referrer, entry);
                let expected: Type = if needs_self {
                    host.clone()
                } else {
                    parse_quote!(())
                };
                assert_eq!(common::projection_self(&written), expected, "{}", what);
                counts[needs_self as usize] += 1;

                // The impl is for that type, or for `Self` as the impl writes it: with that in
                // place of `Self`, the path has the arguments and the `KEY` of the impl.
                let r = impls.iter().find(|r| r.entry == entry).unwrap();
                let self_in_impl: Type = match context.self_ty {
                    Some(SelfRequirement::Type(_)) => parse_quote!(Self),
                    _ => r.self_ty.clone(),
                };
                let in_impl = projection.type_of(&self_in_impl, context, entry).unwrap();
                match common::entry_path_of(&in_impl) {
                    Some(common::EntryPath {
                        key, host, args, ..
                    }) => {
                        assert_eq!(key, common::key(id, entry), "{}", what);
                        assert_eq!(
                            s(&host),
                            if needs_self {
                                s(&self_in_impl)
                            } else {
                                "()".to_string()
                            },
                            "{}",
                            what
                        );
                        // The arguments of the impl, a const in the same slot.
                        let in_call: Vec<String> = args.iter().map(s).collect();
                        let in_path: Vec<String> = match common::impl_args(r) {
                            Type::Tuple(tuple) => tuple.elems.iter().map(s).collect(),
                            other => panic!("{}: not a tuple: {}", what, s(&other)),
                        };
                        assert_eq!(in_call, in_path, "{}", what);
                    }
                    other => panic!("{}: not a path: {}", what, other.is_some()),
                }
            }
        }
    }
    assert!(counts.iter().all(|count| *count > 30), "{:?}", counts);
}

/// `DigitProjection::type_of()` writes `Self` as the host for an entry that needs it, whatever the
/// reason: the type of the entry names it, or only the generics of its context do. The others get
/// `()`, so the path does not mention the host that they do not need: also those of a context that
/// `Self: 'a` alone would have tied (F143).
#[test]
fn projection_of_writes_the_host_only_for_an_entry_that_needs_self() {
    let items: [(ItemTrait, &[(&str, bool)]); 3] = [
        // The type names it.
        (
            parse_quote!(
                trait Tr<T> {
                    fn f(&self) -> Wrap<T>;
                    fn g(&self) -> Wrap2<Self>;
                }
            ),
            &[("Wrap < T >", false), ("Wrap2 < Self >", true)],
        ),
        // Only the generics of the context do.
        (
            parse_quote!(
                trait Tr<T: AsRef<Self>, U = Rel<T>> {
                    fn f(&self, t: T) -> Rel<T>;
                }
            ),
            // The default of `U` and the return type of `f`.
            &[("Rel < T >", true), ("Rel < T >", true)],
        ),
        // `Self: 'a` alone does not.
        (
            parse_quote!(
                trait Tr<'a>
                where
                    Self: 'a,
                {
                    fn f(&self) -> Rel<'a>;
                    fn g(&self) -> Wrap<'a, u8>;
                }
            ),
            &[("Rel < 'a >", false), ("Wrap < 'a , u8 >", false)],
        ),
    ];
    let host: Type = parse_quote!(Host);
    let projection = common::projection(repeater(), 7);
    let mut hosted = 0;
    for (item, expected) in items {
        let what = s(&item);
        let (result, _) = analyze_referrer(&Item::Trait(item));
        let referrer = result.clone().clean();
        assert_eq!(referrer.iter().count(), expected.len(), "{}", what);
        for ((entry, ty, context), (text, needs_self)) in referrer.iter().zip(expected) {
            assert_eq!(&s(ty), text, "{}", what);
            let written = projection.type_of(&host, context, entry).unwrap();
            let expected: Type = if *needs_self {
                hosted += 1;
                host.clone()
            } else {
                parse_quote!(())
            };
            assert_eq!(
                common::projection_self(&written),
                expected,
                "{}: {}",
                what,
                text
            );
            // The host is `Self` of the trait in an impl of the copy, and any type works for the
            // entries that need none: it is not written for them.
            let other: Type = parse_quote!(Other<u8>);
            let again = projection.type_of(&other, context, entry).unwrap();
            assert_eq!(
                s(&common::projection_self(&again)) == s(&other),
                *needs_self,
                "{}: {}",
                what,
                text
            );
        }
    }
    assert_eq!(hosted, 3);
}

// ── An entry whose generics name Self ────────────────────────────────────────────────────────

/// The entry of `trait Tr<T: AsRef<Self>, U = Rel<T>>`: the default `Rel<T>` does not name `Self`,
/// but the generics of its context do (like the entry `Wrap<Self>`), so the impl is for a
/// parameter, which is the implementor of the trait in the copy, and the path has `Self` as its host
/// (`the_host_of_a_path_is_self_exactly_for_an_entry_that_needs_it` checks the host for every
/// entry).
#[test]
fn the_entry_of_a_default_whose_generics_name_self_is_for_a_parameter() {
    let (result, _) = analyze_referrer(&parse_quote! {
        trait Tr<T: AsRef<Self>, U = Rel<T>> { fn f(&self, t: T) -> U; fn g(&self) -> Wrap<Self>; }
    });
    let referrer = result.clone().clean();
    let rel = common::types(&referrer)
        .position(|ty| s(ty) == "Rel < T >")
        .unwrap();
    // The parameter is the implementor, and `Self` of the generics is the parameter.
    let r = impl_of(&result, rel);
    assert_eq!(s(&r.self_ty), "__S");
    assert_eq!(
        with_where(&r.generics),
        with_where(&parse_quote!(<T: AsRef<Self>, __S: ?::core::marker::Sized>))
    );
}

/// An entry whose impl replaces `Self` by the parameter for the implementor has its const
/// parameters encoded as any other. (The default of a const parameter, which names `Self` here, is
/// not in the context, so the replacement changes no const parameter.)
#[test]
fn the_const_parameters_of_an_impl_that_replaces_self_are_encoded_as_any_other() {
    let (result, _) = analyze_referrer(&parse_quote! {
        trait Tr<const N: usize = { Self::LEN }> {
            const LEN: usize;
            fn f(&self) -> Wrap<N, Self>;
        }
    });
    let impls = common::impls(&result, &common::projection(repeater(), 7));
    assert_eq!(impls.len(), 1);
    assert_eq!(
        s(&common::impl_args(&impls[0])),
        t(parse_quote!(([(); N],)))
    );
}
