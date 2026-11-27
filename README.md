# type-leak crate [![Latest Version]][crates.io] [![Documentation]][docs.rs] [![GitHub Actions]][actions]

[Latest Version]: https://img.shields.io/crates/v/type-leak.svg
[crates.io]: https://crates.io/crates/type-leak
[Documentation]: https://img.shields.io/docsrs/type-leak
[docs.rs]: https://docs.rs/type-leak/latest/type_leak/
[GitHub Actions]: https://github.com/yasuo-ozu/type-leak/actions/workflows/rust.yml/badge.svg
[actions]: https://github.com/yasuo-ozu/type-leak/actions/workflows/rust.yml

<p align="center"><img src="https://raw.githubusercontent.com/yasuo-ozu/type-leak/main/logo.png" alt="type-leak" width="240"></p>

A path in Rust means something only where it is written. Say a proc macro copies
`fn get(&self) -> MyType` from crate A into crate B. In crate B, the copy looks up `MyType` again.
It finds nothing, or another type.

`type-leak` solves this for proc-macro authors. In crate A, it finds the types that depend on where
they are written. Your macro writes an impl of a shared trait, a Repeater, for each of them. In
crate B, `type-leak` rewrites the copy to reach each type through that trait: a call of a macro of
crate A that expands to `<Self as ::a::__repeater::Repeater9<..>>::Type`.

# How it works

```text
 Crate A (defines the item)                   Crate B (copies the item)
 trait Tr { fn f(&self) -> MyType; }

 1. Analyze the item:                         3. Rewrite the copy:
    Leaker --> Referrer ------ as tokens --->    fn f(&self) -> MyType
                                                 becomes
 2. Write the Repeater impls:                    fn f(&self) -> ::a::__repeater_proj!(..)
    impl __repeater::Repeater9<..> for .. {                         |
        type Type = MyType;  <--------------------------------------+
    }
                                              4. Report the errors that the copy writes:
                                                 Referrer::finish()
```

- **Crate A** defines the item, and **crate B** copies it, each with a proc macro. The **copy** is
  what crate B's macro writes.
- An **entry** is a type of the item that depends on where it is written (`MyType`, `MyWrap<T>`,
  `Wrap<Self>`). `type-leak` *leaks* it: crate B reaches it through the Repeater. By default every
  relative path is an entry, even `u8`, and so is a type of another crate (`::serde::Value`). Give
  the Leaker [`Rules`] to have the copy write such paths as they are, if they mean the same in
  crate B.
- The **Leaker** analyzes the item in crate A, and gives the **Referrer**: the list of the entries,
  and the errors. Crate A's macro writes one Repeater impl for each entry, and passes the Referrer
  to crate B as tokens. There, the Referrer rewrites the copy, and reports the errors that the
  copy writes.
- An **error** is a part of the item that cannot be leaked (`MyType<'_>`). The copy writes that part
  as written, and the error lists what that **assumes**: for example, that `MyType` means the same
  type in crate B.
- The **Repeater module** is the one thing that both crates see. Define it once in crate A
  ([`repeater_definition()`] writes it). It cannot be in the proc-macro crate: its impls are for
  `()` or for any type, and only a local trait allows that.

  ```rust,ignore
  pub mod __repeater {
      pub trait Repeater0<T: ?Sized, const KEY: u128, /* const slots */> {
          type Type: ?Sized;
      }
      // .. Repeater16
      #[macro_export]
      macro_rules! __repeater_proj { /* one arm for each pattern of digits */ }
  }
  ```

  `T` encodes the generics that the entry uses. `KEY` holds the Leaker's id and the [`EntryId`] of
  the entry, so each entry has its own impl. A hash of both chooses the trait of the impl. Crate B
  writes its digits into a call of the macro (`__repeater_proj!(D0 D1 D2 D3 HOST KEY (ARGS))`),
  and the macro finds the trait, so crate B needs no more than the module's path.

  The module can be anywhere in crate A that crate B can reach by its path (each module on the way
  must be `pub`): `crate::__repeater`, or `crate::detail::__repeater` for `__repeater` in
  `pub mod detail`. The macro is always at the root of crate A, as `#[macro_export]` puts it there.

  If a macro writes the module, and crate A also writes copies into itself, crate A needs
  `#![allow(macro_expanded_macro_exports_accessed_by_absolute_paths)]` at its root. An `#[allow]`
  on an item does not work.
- A [`Projection`] says how to reach the Repeater module: its path and the Leaker's id. Both crates
  need the same id. Give [`repeater_definition()`] and the Projection the same path, as each crate
  names it: `crate::__repeater` in crate A, `::a::__repeater` in crate B.

# Quick start

```rust
use quote::ToTokens;
use syn::visit_mut::VisitMut;
use syn::{parse2, parse_quote, ItemImpl, ItemTrait};
use type_leak::{Leaker, Projection, Referrer, Rules};

let item: ItemTrait = parse_quote! {
    pub trait MyTrait<T> {
        fn f(&self, t: T) -> MyWrap<T>;
        fn g(&self) -> MyType;
        fn h(&self) -> u8 { helper::h() }
    }
};

// Crate A: analyze the trait, with its default bodies. Keep its `ContextId`: crate B needs it.
let mut leaker = Leaker::new();
leaker.check_bodies = true;
let top_level = leaker.intern_trait(&item);
let referrer = leaker.into_referrer();
// `helper::h` cannot be leaked: it is an error. A macro that accepts no error stops here, if
// `errors()` is not empty. This one passes it on, as crate B cuts the body.
assert_eq!(referrer.errors().len(), 1);
// You know that `u8` is the same type in crate B: the entry `u8` goes, and gets no impl. Give the
// rule to `Leaker::with_rule()` if you can: it finds more.
let referrer = referrer.assume(Rules::new().primitive());

// Write one Repeater impl for each entry that is left. The Repeater module is `crate::__repeater`,
// and `42` is the id of this Leaker (each Leaker of crate A needs its own).
let projection = Projection::new(parse_quote!(crate::__repeater), 42);
let impls: Vec<ItemImpl> = referrer
    .repeater_impls(&projection)
    .into_iter()
    .map(|r| parse_quote!(#r))
    .collect();
// The entries are `MyWrap<T>` (0) and `MyType` (1). The `KEY` tells them apart. The impls are for
// `()`, as the entries do not need `Self`.
let (wrap, my_type) = (projection.key(parse_quote!(0)), projection.key(parse_quote!(1)));
assert_eq!(impls.len(), 2);
assert_eq!(impls[1], parse_quote! {
    impl crate::__repeater::Repeater4<(), #my_type> for () {
        type Type = MyType;
    }
});
// Emit this next to the impls: it fails if `u8` is shadowed in crate A.
assert!(referrer.assertions().to_string().contains("u8"));

// Crate A writes the Referrer, with its errors, as tokens into the input of crate B's macro.
let tokens = referrer.to_token_stream();

// Crate B: read the Referrer, and copy the methods into `impl<U> MyTrait<U> for Foo`. It reaches
// crate `a`'s module. The copy has the signatures and its own bodies: the default body is cut.
let referrer: Referrer = parse2(tokens).unwrap();
let projection = Projection::new(parse_quote!(::a::__repeater), 42);
let mut imp: ItemImpl = parse_quote! {
    impl<U> MyTrait<U> for Foo {
        fn f(&self, t: T) -> MyWrap<T> { todo!() }
        fn g(&self) -> MyType { todo!() }
        fn h(&self) -> u8 { todo!() }
    }
};
// Replace each entry with a call of the macro of the module.
referrer.visitor(top_level, &projection).visit_item_impl_mut(&mut imp);
// Write the arguments of the impl into its items: the trait's `T` is `U` here.
let mut substitute = referrer
    .complete_args(top_level, &[parse_quote!(U)], &projection)
    .unwrap();
substitute.visit_item_impl_mut(&mut imp);

assert_eq!(
    imp,
    parse_quote! {
        impl<U> MyTrait<U> for Foo {
            fn f(&self, t: U) -> ::a::__repeater_proj!(1 0 5 2 () #wrap (U,)) { todo!() }
            fn g(&self) -> ::a::__repeater_proj!(1 3 0 2 () #my_type ()) { todo!() }
            fn h(&self) -> u8 { todo!() }
        }
    }
);
// Last: the errors that the copy writes. It does not write `helper::h`, so there are none. A macro
// writes `referrer.finish()?`: the `Err` becomes one `syn::Error`.
referrer.finish().unwrap();
```

The visitor replaces only the entries. [`Referrer::complete_args()`] pairs the parameters of the
trait with the arguments of the impl, and uses the defaults for missing arguments. The
[`Substitute`] that it returns writes the arguments into the items (`T` becomes `U`, also in the
calls). Skip this step if the copy declares the generics of the trait itself, with the same names
and bounds (`impl<T> MyTrait<T> for Foo`).

# Errors and assumptions

Some parts cannot be leaked. `MyType<'_>` is one: its path depends on where it is written, and its
elided lifetime cannot be leaked. The Leaker records an error for it and goes on, and the copy
writes that part as written. Each error has a help that says what to write instead.

An error lists its [`Assumption`]s: what the copy relies on when it writes the part as written.
`Resolves(MyType)` says that the path `MyType` names the same type in crate B. A rule ([`Allow`],
built with [`Rules`]) *vouches* for assumptions: you promise that they hold in the copy.

- [`Leaker::with_rule()`] gives the rule to the analysis. A path that it vouches for is written as
  written, and is no entry (`u8` with `Rules::new().primitive()`). A name alone in generic
  arguments (`LEN` in `W<'_, LEN>`) may be a const: where the type that holds it cannot be leaked,
  the Leaker leaks the name alone only if the rule vouches that it is a type
  (`Rules::new().bare_types()`).
- [`assume()`] applies a rule to a [`Referrer`] that is ready: in crate A before the impls, or in
  crate B before or after the visit. It drops each error whose assumptions are all vouched for,
  and removes each entry that the rule vouches for whole, if it needs no `Self`. The copy writes
  both as written, so they need no impl. The other entries keep their indices and keys. A rule
  here is coarser than the same rule given to the Leaker: give rules to the Leaker when you can.

What to do with the errors that remain:

- Crate A can refuse. [`errors()`] lists them in the order found, whether the copy writes them or
  not. A macro that cannot know what crate B copies passes them on.
- Crate B ends with [`finish()`]. It is `Err` with the errors that the copy writes: those whose
  assumptions the visitor left as written. An error in what the copy leaves out (a default body
  that crate B cuts) is not reported. Report them with `finish()?` (one `syn::Error` for all of
  them), or with [`ErrorItem::emit()`] for each. If no visitor ran, it reports every error.
- Call `finish()` after the visit. If a visited copy writes an error and `finish()` is never
  called, dropping the Referrer panics: the copy relies on a path that nobody vouched for. A macro
  that gives up on purpose writes `let _ = referrer.finish();`.

See [errors and recovery] and the [limitations] in the docs of the `Leaker`.

# In real macros

Crate A's macro cannot see the input of crate B's macro. So it usually exports a `macro_rules!`
for crate B to call. That macro adds the Referrer, the `ContextId`, the Leaker's id and the path
of the Repeater module (`$crate::__repeater`) to the input (as tokens: `ToTokens` and `Parse`),
and calls crate B's proc macro. Both macros must use the same version of `type-leak`.
[`examples/two-macros`] is a complete, tested setup.

The macro of crate A:

1. analyzes the item with an `intern_*` method, and calls `into_referrer()`;
2. refuses the errors ([`errors()`]), or passes them on, and may call [`assume()`];
3. writes the Repeater impls ([`repeater_impls()`]), and emits [`assertions()`] after its
   `assume()`: a compile-time check that the primitive names that the copy writes as written
   (`u8`) are not shadowed in crate A;
4. passes the Referrer, as tokens, to crate B.

The macro of crate B:

1. parses the Referrer, and may call [`assume()`];
2. cuts what it does not copy (a default body), and visits the rest;
3. ends with [`finish()`]`?`.

An entry that names `Self` (`Wrap<Self>`) needs the type that `Self` is in crate A. For a `pub` struct, enum or union,
crate A's impl names that type itself, so the copy needs nothing more ([`SelfRequirement::Public`]). For other items (a
struct that is not `pub`, an impl), crate B's macro must give the type with its path (`::a::MyType`) to
[`Visitor::with_self()`], where the copy's `Self` is another type. Crate A's macro can add the path to the input of
crate B's macro.

# Learn more

- [`Leaker`]: the `intern_*` methods analyze a whole item ([`intern_trait()`]), and the `enter_*`
  methods parts of one ([`enter_impl()`]). [`Leaker::with_rule()`] takes the [`Rules`].
- [`Referrer`]: [`repeater_impls()`] in crate A; its [`Visitor`] rewrites the copy.
  [`complete_args()`], [`Substitute`] and [`substitute_args()`] write the arguments of an impl.
  [`assume()`] and [`finish()`] for the errors.
- [`Allow`], [`Rules`] and [`Assumption`]: what a rule vouches for.
- [`Projection`] and [`repeater_definition()`]: the Repeater module.
- [`ErrorItem`] and [`ReferrerError`]: the errors.
- [`examples/two-macros`]: a complete, tested pair of proc macros.

[`Leaker`]: https://docs.rs/type-leak/latest/type_leak/struct.Leaker.html
[`intern_trait()`]: https://docs.rs/type-leak/latest/type_leak/struct.Leaker.html#method.intern_trait
[`enter_impl()`]: https://docs.rs/type-leak/latest/type_leak/struct.Leaker.html#method.enter_impl
[`Leaker::with_rule()`]: https://docs.rs/type-leak/latest/type_leak/struct.Leaker.html#method.with_rule
[errors and recovery]: https://docs.rs/type-leak/latest/type_leak/struct.Leaker.html#errors-and-recovery
[limitations]: https://docs.rs/type-leak/latest/type_leak/struct.Leaker.html#limitations
[`Rules`]: https://docs.rs/type-leak/latest/type_leak/struct.Rules.html
[`Allow`]: https://docs.rs/type-leak/latest/type_leak/trait.Allow.html
[`Assumption`]: https://docs.rs/type-leak/latest/type_leak/enum.Assumption.html
[`repeater_impls()`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html#method.repeater_impls
[`errors()`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html#method.errors
[`finish()`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html#method.finish
[`assume()`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html#method.assume
[`assertions()`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html#method.assertions
[`ReferrerError`]: https://docs.rs/type-leak/latest/type_leak/struct.ReferrerError.html
[`ErrorItem`]: https://docs.rs/type-leak/latest/type_leak/struct.ErrorItem.html
[`ErrorItem::emit()`]: https://docs.rs/type-leak/latest/type_leak/struct.ErrorItem.html#method.emit
[`Referrer`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html
[`complete_args()`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html#method.complete_args
[`Referrer::complete_args()`]: https://docs.rs/type-leak/latest/type_leak/struct.Referrer.html#method.complete_args
[`Visitor`]: https://docs.rs/type-leak/latest/type_leak/struct.Visitor.html
[`Visitor::with_self()`]: https://docs.rs/type-leak/latest/type_leak/struct.Visitor.html#method.with_self
[`SelfRequirement::Public`]: https://docs.rs/type-leak/latest/type_leak/enum.SelfRequirement.html#variant.Public
[`Substitute`]: https://docs.rs/type-leak/latest/type_leak/struct.Substitute.html
[`substitute_args()`]: https://docs.rs/type-leak/latest/type_leak/fn.substitute_args.html
[`EntryId`]: https://docs.rs/type-leak/latest/type_leak/struct.EntryId.html
[`Projection`]: https://docs.rs/type-leak/latest/type_leak/struct.Projection.html
[`repeater_definition()`]: https://docs.rs/type-leak/latest/type_leak/fn.repeater_definition.html
[`examples/two-macros`]: https://github.com/yasuo-ozu/type-leak/tree/main/examples/two-macros
