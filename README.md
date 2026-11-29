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
crate B, `type-leak` rewrites the copy to reach each type through that trait:
`<Self as ::a::__repeater::Repeater9<..>>::Type`.

# How it works

```text
 Crate A (defines the item)                   Crate B (copies the item)
 trait Tr { fn f(&self) -> MyType; }

 1. Analyze the item:                         3. Rewrite the copy:
    Leaker --> Referrer ------ as tokens --->    fn f(&self) -> MyType
                                                 becomes
 2. Write the Repeater impls:                    fn f(&self) -> <() as
    impl __repeater::Repeater9<..> for () {          ::a::__repeater::Repeater9<..>>::Type
        type Type = MyType;  <-------------------------------------------------+
    }
                                              4. Report the errors that the copy writes:
                                                 Referrer::finish()
```

- **Crate A** defines the item, **crate B** copies it, each with a proc macro.
- An **entry** is a type of the item that depends on where it is written (`MyType`, `MyWrap<T>`,
  `Wrap<Self>`). `type-leak` *leaks* it: crate B reaches it through the Repeater. By default every
  relative path is an entry, even `u8`, and so is a type of another crate (`::serde::Value`). Give
  the Leaker [`Rules`] to write such paths as they are.
- The **Leaker** analyzes the item in crate A and gives the **Referrer**: the entries and the
  errors. Crate A's macro writes one Repeater impl for each entry and passes the Referrer to crate
  B as tokens. There, it rewrites the copy and reports the errors that the copy writes.
- An **error** is a part of the item that cannot be leaked (`MyType<'_>`). The copy writes that part
  as written, and the error lists what that **assumes**: say, that `MyType` means the same type in
  crate B.
- The **Repeater module** is the one thing that both crates see. Crate A writes it once, with
  [`Repeater::define()`] of a [`DigitRepeater`]: its impls are for `()` or for any type, so the
  traits must be local.

  ```rust,ignore
  pub mod __repeater {
      pub trait Repeater0<T: ?Sized, const KEY: u128, /* const slots */> {
          type Type: ?Sized;
      }
      // .. Repeater16, for M = 17 traits
  }
  ```

  `T` encodes the generics that the entry uses. `KEY` holds the Leaker's id and the [`EntryId`];
  the entry's impl is in the trait `Repeater{KEY % M}`. The module can be anywhere in crate A that
  crate B can reach.
- The [`Projection`] of a Leaker ([`Repeater::projection()`], a [`DigitProjection`]) writes the
  impls of crate A, and what a copy writes for an entry. It holds the module's path, `M` and the
  Leaker's id. Both crates need the same id and `M`, and each gives the path as it names the
  module: `crate::__repeater` in A, `::a::__repeater` in B.

# Quick start

```rust
use quote::ToTokens;
use syn::visit_mut::VisitMut;
use syn::{parse2, parse_quote, ItemImpl, ItemTrait};
use type_leak::repeater::{DigitRepeater, Repeater};
use type_leak::{Leaker, Referrer, Rules};

let item: ItemTrait = parse_quote! {
    pub trait MyTrait<T> {
        fn f(&self, t: T) -> MyWrap<T>;
        fn g(&self) -> MyType;
        fn h(&self) -> u8 { helper::h() }
    }
};

// Crate A: analyze the trait and its default bodies. Keep the `ContextId`: crate B needs it.
let mut leaker = Leaker::new();
leaker.check_bodies = true;
let top_level = leaker.intern_trait(&item);
let referrer = leaker.into_referrer();
// `helper::h` cannot be leaked: it is an error. A macro that refuses errors stops here. This one
// passes it on, as crate B cuts the body.
assert_eq!(referrer.errors().len(), 1);
// `u8` is the same type in crate B: the entry goes, and gets no impl. (`Leaker::with_rule()`
// takes the same rule, and finds more.)
let referrer = referrer.assume(Rules::new().primitive());

// The Repeater module: 17 traits at `crate::__repeater`. Crate A writes `repeater.define()` once.
let repeater = DigitRepeater::new(parse_quote!(crate::__repeater), 17);
// One impl for each entry that is left. `42` is the id of this Leaker: each one needs its own.
let projection = repeater.projection(42);
let impls: Vec<ItemImpl> = referrer.repeater_impls(&projection);
// The entries are `MyWrap<T>` (0) and `MyType` (1). Their impls are for `()`: no `Self`.
let (wrap, my_type) = (projection.key(parse_quote!(0)), projection.key(parse_quote!(1)));
assert_eq!(impls.len(), 2);
assert_eq!(impls[1], parse_quote! {
    #[doc(hidden)]
    #[allow(deprecated, unknown_lints, non_local_definitions)]
    impl crate::__repeater::Repeater9<(), #my_type> for () {
        type Type = MyType;
    }
});
// Emit this with the impls: it fails if `u8` is shadowed in crate A.
assert!(referrer.assertions().to_string().contains("u8"));

// Crate A passes the Referrer, with its errors, as tokens to crate B's macro.
let tokens = referrer.to_token_stream();

// Crate B: read the Referrer, and copy the methods into `impl<U> MyTrait<U> for Foo`. The copy
// has its own bodies: the default one is cut.
let referrer: Referrer = parse2(tokens).unwrap();
let projection = DigitRepeater::new(parse_quote!(::a::__repeater), 17).projection(42);
let mut imp: ItemImpl = parse_quote! {
    impl<U> MyTrait<U> for Foo {
        fn f(&self, t: T) -> MyWrap<T> { todo!() }
        fn g(&self) -> MyType { todo!() }
        fn h(&self) -> u8 { todo!() }
    }
};
// Replace each entry with the path to the `Type` of its impl.
referrer.visitor(top_level, &projection).visit_item_impl_mut(&mut imp);
// Write the impl's arguments into its items: the trait's `T` is `U` here.
let mut substitute = referrer
    .complete_args(top_level, &[parse_quote!(U)], &projection)
    .unwrap();
substitute.visit_item_impl_mut(&mut imp);

assert_eq!(
    imp,
    parse_quote! {
        impl<U> MyTrait<U> for Foo {
            fn f(&self, t: U) -> <() as ::a::__repeater::Repeater8<(U,), #wrap>>::Type { todo!() }
            fn g(&self) -> <() as ::a::__repeater::Repeater9<(), #my_type>>::Type { todo!() }
            fn h(&self) -> u8 { todo!() }
        }
    }
);
// Last, the errors that the copy writes: none, as it does not write `helper::h`. A macro writes
// `referrer.finish()?`: the `Err` becomes one `syn::Error`.
referrer.finish().unwrap();
```

The visitor replaces only the entries. [`Referrer::complete_args()`] pairs the parameters of the
trait with the arguments of the impl, and uses the defaults for missing arguments. The
[`Substitute`] that it returns writes them into the items (`T` becomes `U`, also in the paths
through the Repeater). Skip this if the copy declares the trait's generics with the same names and
bounds (`impl<T> MyTrait<T> for Foo`).

# Errors and assumptions

Some parts cannot be leaked: `MyType<'_>` has an elided lifetime. The Leaker records an error and
goes on, and the copy writes that part as written. The error has a help that says what to write
instead.

An error lists its [`Assumption`]s: what the copy relies on when it writes the part as written.
`Resolves(MyType)` says that `MyType` names the same type in crate B. A rule ([`Allow`], built with
[`Rules`]) *vouches* for assumptions: you promise that they hold.

- [`Leaker::with_rule()`] gives the rule to the analysis. A path that it vouches for is written as
  written, and is no entry (`u8` with `Rules::new().primitive()`). A name alone in generic
  arguments (`LEN` in `W<'_, LEN>`) may be a const: where its holder cannot be leaked, the Leaker
  leaks the name alone only if the rule vouches that it is a type (`Rules::new().bare_types()`).
- [`assume()`] applies a rule to a ready [`Referrer`], in crate A before the impls, or in crate B
  before or after the visit. It drops each error whose assumptions are all vouched, and removes each
  entry that the rule vouches for whole, if it needs no `Self`. The other entries keep their
  indices and keys. It is coarser than the same rule given to the Leaker.

The errors that remain:

- Crate A can refuse them: [`errors()`] lists them in the order found, whether the copy writes them
  or not. A macro that cannot know what crate B copies passes them on.
- Crate B ends with [`finish()`]: `Err` with the errors that the copy writes. An error in what the
  copy leaves out (a cut default body) is not reported. `finish()?` makes one `syn::Error`;
  [`ErrorItem::emit()`] reports one by one. With no visitor, every error is reported.
- Call `finish()` after the visit. If a visited copy writes an error and `finish()` is never
  called, dropping the Referrer panics. To give up on purpose, write `let _ = referrer.finish();`.

See [errors and recovery] and the [limitations] in the docs of the `Leaker`.

# In real macros

Crate A's macro cannot see the input of crate B's macro. So it usually exports a `macro_rules!` for
crate B to call. That macro adds the Referrer, the `ContextId` and the projection, and calls crate
B's proc macro. `ToTokens` and `Parse` carry the Referrer and the `ContextId`. The projection is
`PATH ID M`, as a [`DigitProjection`] writes it. A proc macro cannot write `$crate`, and
`crate::..` would name crate B there, so crate A's proc macro writes `$crate::__repeater ID M` by
hand, and crate B reads it with `Parse`. Both macros must use the same version of `type-leak`.
[`examples/two-macros`] is a complete, tested setup.

The macro of crate A:

1. analyzes the item with an `intern_*` method, and calls `into_referrer()`;
2. refuses the errors ([`errors()`]) or passes them on, and may call [`assume()`];
3. writes the Repeater impls ([`repeater_impls()`]) and [`assertions()`] (they fail if a primitive
   name that the copy writes as written, `u8`, is shadowed in crate A);
4. passes the Referrer, as tokens, to crate B.

The macro of crate B parses the Referrer, may call [`assume()`], cuts what it does not copy (a
default body), visits the rest, and ends with [`finish()`]`?`.

An entry that names the `Self` of a struct, enum, union or impl (`Wrap<Self>`) needs the type that
`Self` is in crate A. For a `pub` struct, enum or union, crate A's impl names that type itself, and
the copy needs nothing ([`SelfRequirement::Public`]). For other items (a private struct, an impl),
crate B's macro must give that type with its path (`::a::MyType`) to [`Visitor::with_self()`].
Crate A's macro can add the path to the input. A trait's `Self` is the copy's own `Self`: nothing to
give.

# Learn more

- [`Leaker`] analyzes ([`intern_trait()`], [`enter_impl()`]); [`Rules`] and [`Assumption`] say what
  a rule vouches for.
- [`Referrer`]: [`repeater_impls()`] in crate A; its [`Visitor`] rewrites the copy;
  [`complete_args()`], [`Substitute`] and [`substitute_args()`] write the impl's arguments.
- The module `type_leak::repeater`: [`DigitRepeater`] ([`Repeater`]) and [`DigitProjection`]
  ([`Projection`]), the Repeater module.
- [`ErrorItem`] and [`ReferrerError`]: the errors.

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
[`Projection`]: https://docs.rs/type-leak/latest/type_leak/repeater/trait.Projection.html
[`Repeater`]: https://docs.rs/type-leak/latest/type_leak/repeater/trait.Repeater.html
[`Repeater::define()`]: https://docs.rs/type-leak/latest/type_leak/repeater/trait.Repeater.html#tymethod.define
[`Repeater::projection()`]: https://docs.rs/type-leak/latest/type_leak/repeater/trait.Repeater.html#tymethod.projection
[`DigitRepeater`]: https://docs.rs/type-leak/latest/type_leak/repeater/struct.DigitRepeater.html
[`DigitProjection`]: https://docs.rs/type-leak/latest/type_leak/repeater/struct.DigitProjection.html
[`examples/two-macros`]: https://github.com/yasuo-ozu/type-leak/tree/main/examples/two-macros
