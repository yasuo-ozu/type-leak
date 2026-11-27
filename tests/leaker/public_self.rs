//! The `Self` of a `pub` struct, enum or union that an `intern_*` method analyzes
//! (`SelfRequirement::Public`, request 20): the impls of its entries write the type for `Self` and are
//! for any type, so the copy writes them with the host `()`. `Self: 'a` and the outlives bounds that
//! rustc infers for the type go into the arguments. Every other item keeps `SelfRequirement::Type`.

use crate::common;

use common::{compact, s};

use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::quote;
use type_leak::{
    ContextId, Leaker, LeakerResult, Projection, Referrer, RepeaterImpl, Rules, SelfRequirement,
};

/// Analyzes the struct, enum or union `item` with `intern_*`, with the primitive and prelude names
/// allowed.
fn leak(item: &Item) -> (Leaker<Rules>, ContextId) {
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
    let top_level = match item {
        Item::Struct(i) => leaker.intern_struct(i),
        Item::Enum(i) => leaker.intern_enum(i),
        Item::Union(i) => leaker.intern_union(i),
        _ => unreachable!("a struct, an enum or a union"),
    };
    (leaker, top_level)
}

/// The Referrer of `result`, with its errors (of other parts) ignored.
fn referrer(result: LeakerResult) -> Referrer {
    result.ignore_if(|_| true).finish().unwrap()
}

/// The requirement of the entry `Rel<Self>` of `item`, as text (`common::self_text()`).
fn self_of_rel(item: &Item) -> String {
    let referrer = referrer(leak(item).0.result());
    let ix = common::entry_index(&referrer, "Rel < Self >");
    common::self_of(&referrer, ix)
}

/// The `where` clause of `Self pub = .. ;` in the serialized form of the Referrer of `item`: the
/// outlives bounds that rustc infers for the type (`Context::implied`), or `None` if `Self` is not
/// `pub`.
fn implied_of(item: &Item) -> Option<String> {
    let referrer = referrer(leak(item).0.result());
    let text = s(&quote!(#referrer));
    let at = text.find("Self pub =")?;
    let declaration = &text[at..at + text[at..].find(';').unwrap()];
    Some(match declaration.find(" where ") {
        Some(clause) => declaration[clause + " where ".len()..].trim().to_string(),
        None => String::new(),
    })
}

/// The impls of `item`, with the Repeater module at `crate::__repeater` and the id 7.
fn impls_of(item: &Item) -> Vec<RepeaterImpl> {
    let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    leak(item).0.result().repeater_impls(&projection)
}

/// The impl `r` with `TRAIT` for its trait and `KEY` for its key, as text.
fn impl_text(r: &RepeaterImpl) -> String {
    let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    let key = projection.key(r.entry);
    let item = ItemImpl::from(r.clone());
    compact(&item)
        .replace(&compact(&common::repeater_trait(r)), "TRAIT")
        .replace(&format!("{}u128", key), "KEY")
}

/// The calls of the projection macro in a node, each as `HOST;ARGS` (no digits, no key; the host
/// without the parentheses that make it one token tree).
struct Calls(Vec<String>);

impl<'ast> syn::visit::Visit<'ast> for Calls {
    fn visit_type(&mut self, ty: &'ast Type) {
        match common::call_of(ty) {
            Some(common::Call::Entry { host, args, .. }) => {
                let args: String = args
                    .iter()
                    .map(|arg| format!("{},", compact(arg)))
                    .collect();
                self.0.push(format!("{};{}", compact(&host), args));
            }
            _ => syn::visit::visit_type(self, ty),
        }
    }
}

/// The calls in `item`, as `Calls` writes them.
fn calls_in(item: &Item) -> Vec<String> {
    let mut calls = Calls(Vec::new());
    syn::visit::Visit::visit_item(&mut calls, item);
    calls.0
}

/// The calls that the copy `copy` of `item` has after a visit (with `with_self(host)` if `host`),
/// each as `HOST;ARGS` (no digits, no key).
fn calls_in_copy(item: &Item, copy: &mut Item, host: Option<Type>) -> Vec<String> {
    let (leaker, top_level) = leak(item);
    let referrer = referrer(leaker.result());
    let projection = Projection::new(parse_quote!(::a::__repeater), 7);
    let visitor = referrer.visitor(top_level, &projection);
    let mut visitor = match host {
        Some(host) => visitor.with_self(host).unwrap(),
        None => visitor,
    };
    visitor.visit_item_mut(copy);
    calls_in(copy)
}

/// Exactly a `pub` struct, enum or union that an `intern_*` method analyzes has `Public`: not one
/// that is visible otherwise, not an impl, `enter_type()` or a nested item.
#[test]
fn only_a_pub_item_of_intern_has_a_public_self() {
    let cases: &[(&str, &str)] = &[
        ("pub struct S<T>(Rel<Self>, T);", "Self pub = S < T >"),
        ("struct S<T>(Rel<Self>, T);", "Self = S < T >"),
        ("pub(crate) struct S<T>(Rel<Self>, T);", "Self = S < T >"),
        ("pub(super) struct S<T>(Rel<Self>, T);", "Self = S < T >"),
        (
            "pub(in crate::m) struct S<T>(Rel<Self>, T);",
            "Self = S < T >",
        ),
        ("pub enum E<T> { A(Rel<Self>), B(T) }", "Self pub = E < T >"),
        ("enum E<T> { A(Rel<Self>), B(T) }", "Self = E < T >"),
        (
            "pub union U<T: Copy> { a: Rel<Self>, b: T }",
            "Self pub = U < T >",
        ),
        ("union U<T: Copy> { a: Rel<Self>, b: T }", "Self = U < T >"),
    ];
    for (item, expected) in cases {
        let item: Item = parse_str(item).unwrap();
        assert_eq!(self_of_rel(&item), *expected, "{}", s(&item));
    }

    // `enter_type()`, an impl and a nested item see no `pub`.
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
    let ty: Type = parse_quote!(Rel<Self>);
    let generics: Generics = parse_quote!(<T>);
    leaker.enter_type(&parse_quote!(S), &generics, |view| view.visit_type(&ty));
    leaker.intern_impl(&parse_quote!(
        impl<U> W<U> {
            pub fn f(&self) -> Rel<Self> {
                todo!()
            }
        }
    ));
    let nested: Item = parse_quote!(
        pub struct N(Rel<Self>);
    );
    leaker.enter_generics(&Generics::default(), |view| view.visit_item(&nested));
    let referrer = referrer(leaker.result());
    assert_eq!(
        common::selfs(&referrer),
        // `W<U>`, the relative self type of the impl, is an entry too.
        ["Self = S < T >", "-", "Self = W < U >", "Self = N"]
    );
}

/// A `pub` item whose fields may make rustc infer outlives bounds that the Leaker cannot see keeps
/// `Type`: a path with a lifetime argument that is a parameter, an associated type, a type macro.
/// Without a lifetime parameter, or with one and no other lifetime or type parameter, nothing can
/// be inferred.
#[test]
fn a_pub_item_whose_inferred_outlives_are_hidden_keeps_its_type() {
    let cases: &[(&str, bool)] = &[
        (
            "pub struct S<'a, T>(::core::slice::Iter<'a, T>, Rel<Self>);",
            false,
        ),
        ("pub struct S<'a, T>(Vec<Foo<'a, T>>, Rel<Self>);", false),
        ("pub struct S<'a, T>(Box<dyn Tr<'a, T>>, Rel<Self>);", false),
        (
            "pub struct S<'a, T>(&'a T, Box<S<'a, T>>, Rel<Self>);",
            false,
        ),
        ("pub struct S<'a, T: Tr>(&'a T::A, Rel<Self>);", false),
        ("pub struct S<'a, T: Tr>(T::A, &'a u8, Rel<Self>);", false),
        (
            "pub struct S<'a, T>(<T as Tr>::A, &'a u8, Rel<Self>);",
            false,
        ),
        ("pub struct S<'a, T>(m!(), &'a T, Rel<Self>);", false),
        ("pub struct S<'a, 'b>(Foo<'a, 'b>, Rel<Self>);", false),
        // Nothing to infer.
        ("pub struct S<'a>(Foo<'a>, Rel<Self>);", true),
        (
            "pub struct S<T>(Foo<'static, T>, m!(), T::A, Rel<Self>);",
            true,
        ),
        (
            "pub struct S<'a, const N: usize>(Foo<'a, N>, Rel<Self>);",
            true,
        ),
        // A lifetime of a binder, `'static`, and paths with no lifetime argument.
        (
            "pub struct S<'a, T>(for<'x> fn(Foo<'x, T>), Foo<'static, T>, &'a u8, Rel<Self>);",
            true,
        ),
        (
            "pub struct S<'a, T>(Vec<&'a T>, Box<dyn Tr<T> + 'a>, Rel<Self>);",
            true,
        ),
    ];
    for (item, public) in cases {
        let item: Item = parse_str(item).unwrap();
        let expected = if *public { "Self pub = " } else { "Self = " };
        assert!(
            self_of_rel(&item).starts_with(expected),
            "{}: {}",
            s(&item),
            self_of_rel(&item)
        );
    }
}

/// The outlives bounds that rustc infers for a `pub` item from its fields are what the references
/// make outlive their lifetimes: each case was compiled with `fn chk<'a, T>(_: S<'a, T>) {
/// need::<'a, T>() }` (`need<'a, X: 'a>`), which compiles exactly if `S` implies `T: 'a`, on stable
/// and 1.56 (`.scratch/digt17/req20probe/o*.txt`). Bounds that the item writes are not repeated.
#[test]
fn the_outlives_bounds_that_rustc_infers_for_a_pub_item() {
    let cases: &[(&str, &str)] = &[
        ("&'a T", "T : 'a"),
        ("&'a dyn Tr<T>", "T : 'a"),
        ("fn(&'a T)", "T : 'a"),
        ("for<'x> fn(&'x T, &'a ())", ""),
        ("&'a fn(T)", "T : 'a"),
        ("Box<dyn Tr<T> + 'a>", ""),
        ("&'a (dyn Tr<T> + 'static)", "T : 'a"),
        ("*const &'a T", "T : 'a"),
        ("[&'a T; 2]", "T : 'a"),
        ("Rel2<&'a T>", "T : 'a"),
        ("&'a Rel2<T>", "T : 'a"),
        ("Option<&'a Self>", "T : 'a"),
        ("&'a dyn for<'x> Fn(&'x T)", "T : 'a"),
        ("*const (dyn Tr<T> + 'a)", ""),
        ("fn() -> &'a T", "T : 'a"),
        ("(&'a (), T)", ""),
    ];
    for (field, expected) in cases {
        let item: Item =
            parse_str(&format!("pub struct S<'a, T>({}, Rel<Self>, T);", field)).unwrap();
        assert_eq!(implied_of(&item).as_deref(), Some(*expected), "{}", field);
    }
    let cases: &[(&str, &str)] = &[
        // Written: nothing to add.
        ("pub struct S<'a, T: 'a>(&'a T, Rel<Self>);", ""),
        ("pub struct S<'a, T>(&'a T, Rel<Self>) where T: 'a;", ""),
        // Two lifetimes, and `Self` as each of its parameters.
        (
            "pub struct S<'a, 'b, T>(&'a &'b T, Rel<Self>);",
            "'b : 'a , T : 'a , T : 'b",
        ),
        (
            "pub struct S<'a, 'b, T>(&'b Rel<Self>, &'a T);",
            "'a : 'b , T : 'a , T : 'b",
        ),
        // An enum and a union.
        ("pub enum S<'a, T> { A(&'a T), B(Rel<Self>) }", "T : 'a"),
        (
            "pub union S<'a, T: Copy> { a: &'a T, b: Rel<Self> }",
            "T : 'a",
        ),
        // No lifetime parameter: nothing.
        ("pub struct S<T>(&'static T, Rel<Self>);", ""),
    ];
    for (item, expected) in cases {
        let item: Item = parse_str(item).unwrap();
        assert_eq!(
            implied_of(&item).as_deref(),
            Some(*expected),
            "{}",
            s(&item)
        );
    }
}

/// The impl of an entry of a `pub` item's own `Self` writes the item's type for `Self` (in the
/// type and in the bounds), is for `()` with no parameter, and carries `Self: 'a` as the arguments
/// of the type and the inferred outlives bounds. The impl for the `Self` of an item that is not
/// `pub` is for its type, which an impl for `()` could not name (E0446).
#[test]
fn the_impl_of_a_pub_item_writes_its_type_for_self() {
    let cases: &[(&str, &str)] = &[
        (
            "pub struct S<T, U>(Rel<Self>, T, U);",
            "impl<T,U>TRAIT<(T,U),KEY>for(){typeType=Rel<S<T,U>>;}",
        ),
        (
            "struct S<T, U>(Rel<Self>, T, U);",
            "impl<T,U>TRAIT<(T,U),KEY>forS<T,U>{typeType=Rel<Self>;}",
        ),
        // `Self: 'a` is `&'a` of the arguments of the type; `T: 'a` is inferred from the field.
        (
            "pub struct S<'a, T: Clone, const N: usize> { a: &'a Wrap<Self>, t: [T; N] }",
            "impl<'a,T:Clone,constN:usize>TRAIT<(&'a(),T,[();N],&'a(&'a(),T),&'aT),KEY>for(){typeType=&'aWrap<S<'a,T,N>>;}",
        ),
        // A `?Sized` parameter is `*const T` in both.
        (
            "pub struct S<'a, T: ?Sized> { a: &'a T, b: &'a Wrap<Self> }",
            "impl<'a,T:?Sized>TRAIT<(&'a(),*constT,&'a(&'a(),*constT),&'aT),KEY>for(){typeType=&'aWrap<S<'a,T>>;}",
        ),
        // A bound that names `Self` names the type.
        (
            "pub struct S<T: AsRef<Self>>(Rel<Self>, T);",
            "impl<T:AsRef<S<T>>>TRAIT<(T,),KEY>for(){typeType=Rel<S<T>>;}",
        ),
        // The impl has no parameter that the name of the item could clash with.
        (
            "pub struct __S<T>(Rel<Self>, T);",
            "impl<T>TRAIT<(T,),KEY>for(){typeType=Rel<__S<T>>;}",
        ),
        // A `pub` item whose inferred bounds are not known keeps the impl for its type.
        (
            "pub struct S<'a, T>(::core::slice::Iter<'a, T>, Rel<Self>);",
            "impl<'a,T>TRAIT<(&'a(),T),KEY>forS<'a,T>{typeType=Rel<Self>;}",
        ),
    ];
    for (item, expected) in cases {
        let item: Item = parse_str(item).unwrap();
        let impls: Vec<String> = impls_of(&item)
            .iter()
            .filter(|r| s(&r.ty).contains("Wrap") || s(&r.ty).contains("Rel"))
            .map(impl_text)
            .collect();
        assert_eq!(impls, [*expected], "{}", s(&item));
    }
}

/// The copy writes the entries of a `pub` item's own `Self` with the host `()`, with or without
/// `with_self()`; a bound of the copy that names `Self` gets the host of `with_self()`. The entries
/// of an item that is not `pub` need the host.
#[test]
fn the_copy_of_a_pub_item_needs_no_host() {
    let item: Item = parse_quote! {
        pub struct S<'a, T: AsRef<Self>> { a: Rel<Self>, b: &'a Wrap<Self>, t: &'a T }
    };
    // Without a host: `Self` stays the copy's own where it is not in an entry.
    let mut copy = item.clone();
    let calls = calls_in_copy(&item, &mut copy, None);
    assert_eq!(
        calls,
        ["();&'a(),T,&'aT,", "();&'a(),T,&'a(&'a(),T),&'aT,"],
        "{}",
        s(&copy)
    );
    assert!(compact(&copy).contains("T:AsRef<Self>"), "{}", s(&copy));
    // With a host: the entries are the same, and the bound gets the host.
    let mut copy = item.clone();
    let host: Type = parse_quote!(::a::S<'a, T>);
    let calls = calls_in_copy(&item, &mut copy, Some(host));
    assert_eq!(
        calls,
        ["();&'a(),T,&'aT,", "();&'a(),T,&'a(&'a(),T),&'aT,"],
        "{}",
        s(&copy)
    );
    assert!(
        compact(&copy).contains("T:AsRef<::a::S<'a,T>>"),
        "{}",
        s(&copy)
    );

    // Not `pub`: the host is `Self`, or that of `with_self()`, and `Self: 'a` is `&'a HOST`.
    let item: Item = parse_quote! {
        struct S<'a, T> { a: Rel<Self>, b: &'a Wrap<Self>, t: &'a T }
    };
    let mut copy = item.clone();
    let calls = calls_in_copy(&item, &mut copy, None);
    assert_eq!(calls, ["Self;&'a(),T,", "Self;&'a(),T,&'aSelf,"]);
    let mut copy = item.clone();
    let calls = calls_in_copy(&item, &mut copy, Some(parse_quote!(::a::S<'a, T>)));
    assert_eq!(
        calls,
        [
            "::a::S<'a,T>;&'a(),T,",
            "::a::S<'a,T>;&'a(),T,&'a::a::S<'a,T>,"
        ]
    );
}

/// `Projection::of()` writes the host `()` for an entry of a `pub` item's own `Self` whatever
/// `self_ty` is, and the elements that its impl has. An entry of it still names `Self`
/// (`has_self()`).
#[test]
fn the_call_of_a_pub_item_matches_its_impl() {
    let item: Item = parse_quote! {
        pub enum E<'a, 'b, T: ?Sized, const B: bool> { A(&'a &'b T), B(&'b Wrap<Self>) }
    };
    let (leaker, _) = leak(&item);
    let result = leaker.result();
    let impls = result.repeater_impls(&Projection::new(parse_quote!(crate::__repeater), 7));
    let referrer = referrer(result);
    assert!(referrer.has_self());
    let projection = Projection::new(parse_quote!(crate::__repeater), 7);
    for (entry, _, context) in referrer.iter() {
        let call = projection
            .of(&parse_quote!(::a::Other), context, entry)
            .unwrap();
        assert_eq!(compact(&common::projection_self(&call)), "()");
        // The arguments of the call are those of the impl, the slot of `B` written alike.
        let module: Path = parse_quote!(crate::__repeater);
        let args = common::expand_const_args(&common::projection_args(&call), &module);
        let r = impls.iter().find(|r| r.entry == entry).unwrap();
        assert_eq!(
            compact(&args),
            compact(&common::impl_args(r)),
            "{}",
            s(&r.ty)
        );
    }
    // `Self: 'b` and the inferred `'b: 'a`, `'a: 'b` (both: `&'b Wrap<Self>` makes `'a` outlive
    // `'b`), `T: 'a`, `T: 'b`.
    let (_, _, context) = referrer.iter().last().unwrap();
    let entry = referrer.iter().last().unwrap().0;
    let call = projection.of(&parse_quote!(Self), context, entry).unwrap();
    assert_eq!(
        compact(&common::projection_args(&call)),
        compact(&quote!((
            &'a (),
            &'b (),
            *const T,
            crate::__repeater_proj!(@const bool B),
            &'b (&'a (), &'b (), *const T),
            &'b &'a (),
            &'a &'b (),
            &'a T,
            &'b T
        )))
    );
}

/// The serialized form writes `Self pub = Type where .. ;`, and reads it back with the inferred
/// outlives bounds, which the equality of Referrers compares.
#[test]
fn the_format_keeps_a_public_self_and_its_inferred_bounds() {
    // With `Self: 'a` beside the bounds.
    let item: Item = parse_quote!(
        pub struct S<'a, T>(&'a T, &'a Wrap<Self>);
    );
    let outlived = referrer(leak(&item).0.result());
    let text = s(&quote!(#outlived));
    assert!(
        text.contains("Self pub = S < 'a , T > where T : 'a ; Self : 'a ;"),
        "{}",
        text
    );
    let parsed: Referrer = parse2(quote!(#outlived)).unwrap();
    assert_eq!(parsed, outlived);

    let item: Item = parse_quote!(
        pub struct S<'a, T>(&'a T, Rel<Self>);
    );
    let referrer = referrer(leak(&item).0.result());
    let text = s(&quote!(#referrer));
    assert!(
        text.contains("Self pub = S < 'a , T > where T : 'a ;"),
        "{}",
        text
    );
    let parsed: Referrer = parse2(quote!(#referrer)).unwrap();
    assert_eq!(parsed, referrer);
    let (entry, _, context) = parsed.iter().next().unwrap();
    assert_eq!(
        context.self_ty,
        Some(SelfRequirement::Public(parse_quote!(S<'a, T>)))
    );
    let projection = Projection::new(parse_quote!(::a::__repeater), 7);
    let call = projection.of(&parse_quote!(Self), context, entry).unwrap();
    assert_eq!(compact(&common::projection_args(&call)), "(&'a(),T,&'aT)");
    // Without its `where` clause it is another Referrer: the copy would write other arguments.
    let without: Referrer = syn::parse_str(&text.replace(" where T : 'a", "")).unwrap();
    assert_ne!(without, referrer);
}

/// A copy of a `pub` item placed in a module or a block is a nested item for the visitor, whose
/// `Self` is the copy's own: the entries of the item's `Public` `Self` are found there and written
/// with `()`, with no `with_nested_self()`. Those of an item that is not `pub` need its answer, and
/// stay as written without it.
#[test]
fn a_copy_of_a_pub_item_in_a_module_writes_its_entries() {
    for (item, written) in [
        ("pub struct S<'a, T>(&'a T, Rel<Self>);", true),
        ("struct S<'a, T>(&'a T, Rel<Self>);", false),
    ] {
        let item: Item = parse_str(item).unwrap();
        let (leaker, top_level) = leak(&item);
        let referrer = referrer(leaker.result());
        let projection = Projection::new(parse_quote!(::a::__repeater), 7);
        for wrapped in [quote!(mod w { #item }), quote!(fn w() { #item })] {
            let mut copy: Item = parse2(wrapped).unwrap();
            referrer
                .visitor(top_level, &projection)
                .visit_item_mut(&mut copy);
            let calls = calls_in(&copy);
            let copy = compact(&copy);
            assert_eq!(copy.contains("Rel<Self>"), !written, "{}", copy);
            if written {
                // The entry has the host `()`.
                assert_eq!(calls.len(), 1, "{}", copy);
                assert!(calls[0].starts_with("();"), "{}", copy);
            }
        }
    }
}

/// `Self` hides the lifetimes of its type from the elision of a function pointer or `Fn(..)`: in
/// `fn(Iter<u8>, Self) -> &u8` of `S<'a>`, the output takes the lifetime that `Iter<u8>` hides. An
/// impl that wrote `S<'a>` for `Self` would add `'a` to the inputs (E0106), and the hidden lifetime
/// cannot be named, so such an item keeps `Type` (the shapes of the property runs accept-7,
/// seed-22, values-1, relstd-3 and values-12 of the verification of `req20`). Without a lifetime
/// in the type, with `Self` only in the output or in a signature of its own, or with the one
/// lifetime that the inputs keep, the elision is the same: `Public`.
#[test]
fn a_pub_item_whose_type_breaks_an_elision_keeps_its_type() {
    let cases: &[(&str, bool)] = &[
        (
            "pub enum E6_1<'a, 'b, const V: char> { V0 { f0: fn(::core::slice::Iter<u8>, \
             (::std::string::String, ::core::result::Result<usize, Self>)) -> &&'a i64, \
             f1: Rel<Self>, f2: &'b u8 } }",
            false,
        ),
        (
            "pub struct S<'a, T>(fn(::core::str::Chars, \
             ::std::collections::BTreeMap<u8, [Self; 1]>) -> &T, &'a T, Rel<Self>);",
            false,
        ),
        (
            "pub struct S<'a>(fn(::core::slice::Iter<u8>, ::std::sync::Arc<Self>) -> &usize, \
             &'a u8, Rel<Self>);",
            false,
        ),
        (
            "pub union U<'a> { f: extern \"C\" fn(::core::str::Chars, \
             Vec<::std::collections::BTreeMap<Self, u8>>) -> &char, r: &'a Rel<Self> }",
            false,
        ),
        // `Fn(..)` sugar, in a field and in a bound; an elided input with `Self` beside it.
        (
            "pub struct S<'a>(Box<dyn Fn(::core::slice::Iter<u8>, Self) -> &u8>, &'a u8, Rel<Self>);",
            false,
        ),
        (
            "pub struct S<'a, T>(T, &'a u8, Rel<Self>) \
             where T: Fn(::core::slice::Iter<u8>, Self) -> &u8;",
            false,
        ),
        ("pub struct S<'a>(fn(&u8, Self) -> &u8, &'a u8, Rel<Self>);", false),
        // A parameter named like the item.
        ("pub struct T<T>(Rel<Self>, T);", false),
        // The same elision is kept.
        (
            "pub struct S<T>(fn(::core::slice::Iter<u8>, Self) -> &u8, T, Rel<Self>);",
            true,
        ),
        ("pub struct S<'a>(fn(&u8) -> &Self, &'a u8, Rel<Self>);", true),
        (
            "pub struct S<'a>(fn(::core::slice::Iter<u8>, fn(Self) -> u8) -> &u8, &'a u8, \
             Rel<Self>);",
            true,
        ),
        ("pub struct S<'a>(fn(&'a u8, Self) -> &u8, Rel<Self>);", true),
        ("pub struct S<'a>(fn(::core::slice::Iter<u8>, Self) -> u8, &'a u8, Rel<Self>);", true),
    ];
    for (item, public) in cases {
        let item: Item = parse_str(item).unwrap();
        // The top-level context of the item has its `Self`, whatever its entries are.
        let referrer = referrer(leak(&item).0.result());
        let text = s(&quote!(#referrer));
        assert_eq!(
            text.contains("Self pub ="),
            *public,
            "{}: {}",
            s(&item),
            text
        );
        assert!(text.contains("Self "), "{}", text);
    }
}
