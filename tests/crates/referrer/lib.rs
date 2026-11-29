//! The Referrer's crate: implements the Leaker's traits for wrappers, without importing any of
//! the types relative to `type_leak_test_leaker::m`. This crate compiles only if `type-leak`
//! rewrites every such type.

// The copies keep the bounds of the Leaker's items where they are written (inline and in a where
// clause).
#![allow(clippy::multiple_bound_locations)]

use type_leak_test_leaker::m::Inner;

/// Concrete arguments, including a negative `i32`.
pub struct Concrete(pub Inner);
type_leak_test_leaker::m::Consts!(impl Consts<u8, 3, true, 'x', -3> for Concrete => 0);

/// Generic arguments, including a bare const parameter and a const expression.
pub struct Generic<const B: bool, const N: usize>(pub Inner);
type_leak_test_leaker::m::Consts!(
    impl<const B: bool, const N: usize> Consts<u16, N, B, 'y', { 1 + 2 }> for Generic<B, N> => 0
);

// All defaulted arguments omitted: `Defaults<u8, 2, true>`.
type_leak_test_leaker::m::Defaults!(impl Defaults<u8> for Concrete => 0);

// Only some defaulted arguments given: `Defaults<u16, N, true>`.
type_leak_test_leaker::m::Defaults!(
    impl<const B: bool, const N: usize> Defaults<u16, N> for Generic<B, N> => 0
);

/// A braced argument for a const parameter whose braced use is in a default (F73): the completed
/// default is `[u8; { M }]`.
pub struct G9246<const M: usize>(pub Inner);
type_leak_test_leaker::m::Braced9246!(impl<const M: usize> Braced9246<{ M }> for G9246<M> => 0);

// A block in a signature declares the name of a type parameter of the trait: it stays (F131).
type_leak_test_leaker::m::Shadowed9303!(impl Shadowed9303<u8> for Concrete => 0);

// Where clauses, typed receivers, argument patterns, HRTB, elided lifetimes and RPITIT.
type_leak_test_leaker::m::Edge!(impl Edge<u8> for Concrete => 0);

// A trait without generic arguments.
type_leak_test_leaker::m::Plain!(impl Plain for Concrete => 0);

/// The omitted default `RelDefault<u8>` is relative to the Leaker's module.
pub struct Omitted(pub Inner);
type_leak_test_leaker::m::Defaulted!(impl Defaulted<u8> for Omitted => 0);

/// The default is given explicitly.
pub struct Explicit(pub Inner);
type_leak_test_leaker::m::Defaulted!(impl Defaulted<u8, u32> for Explicit => 0);

/// A generic argument is used by the default.
pub struct Generic2<T>(pub Inner, pub core::marker::PhantomData<T>);
type_leak_test_leaker::m::Defaulted!(impl<T> Defaulted<T> for Generic2<T> => 0);

// A trait using `$crate` paths (a supertrait, types, an array length and a bound): they resolve to
// the Leaker's crate from here.
impl type_leak_test_leaker::m_portable::PortTr for Concrete {}
type_leak_test_leaker::m::DollarCrate!(impl DollarCrate for Concrete => 0);

// `Self` in the leaked types: the implementations of methods which return `Self` are given
// verbatim (the forwarded value would be the field's type), and so are the associated types.
type_leak_test_leaker::s::SelfSized!(impl SelfSized for Concrete => 0 {
    fn me(&self) -> type_leak_test_leaker::s::Wrap<Self>
    where
        Self: ::core::marker::Sized,
    {
        type_leak_test_leaker::s::Wrap(Concrete(Inner))
    }
});
type_leak_test_leaker::s::Assoc!(impl Assoc for Concrete => 0 {
    type Item = u8;
    type G<'a, V: 'a> = &'a V;
});
// The trait's generic is named like the parameter of the Repeater's impl for the implementor (F76).
type_leak_test_leaker::s::Clash9248!(impl<T> Clash9248<T> for Concrete => 0 {
    type Item = u8;
});
// The Repeater module of the trait is `__S`, which the copy names by that name from here (F117).
use type_leak_test_leaker::__S;
type_leak_test_leaker::s::Shadow9278!(impl Shadow9278 for Concrete => 0 {
    type Item = u32;
});
// 9282: the Repeater module of the Leaker's crate is `crate::detail::__repeater`, made by a macro,
// with one trait: an entry with `Self` (the implementor), one without, a lifetime, and a const of
// type `i32` that the use site gives a negative literal. The literal comes from a `$s:literal` of
// a `macro_rules!`, which a proc macro reads as one token (`-5`).
macro_rules! mixed9282 {
    ($name:ident, $s:literal) => {
        pub struct $name(pub Inner);
        type_leak_test_leaker::s::Mixed9282!(
            impl<'x> Mixed9282<'x, u8, $s> for $name => 0 {
                fn me(&self) -> type_leak_test_leaker::s::Wrap<Self>
                where
                    Self: ::core::marker::Sized,
                {
                    type_leak_test_leaker::s::Wrap($name(Inner))
                }
            }
        );
    };
}
mixed9282!(Concrete9282, -5);
// The same trait with the const given as a braced expression, and a generic one.
pub struct Generic9282<const S: i32>(pub Inner);
type_leak_test_leaker::s::Mixed9282!(
    impl<'x, const S: i32> Mixed9282<'x, u16, { S }> for Generic9282<S> => 0 {
        fn me(&self) -> type_leak_test_leaker::s::Wrap<Self>
        where
            Self: ::core::marker::Sized,
        {
            type_leak_test_leaker::s::Wrap(Generic9282(Inner))
        }
    }
);
// An entry with `Self` copied for a self type that has a lifetime (`with_self()`): the host `Holder<'h>`
// adds the lifetime `'h` to the inputs of a function pointer and of `Fn(..)` whose output lifetime is
// elided, which the copy names with a binder (`Self` is written as the host in the struct and in the
// path of the entry in the function). `Wrap` is the type of the Leaker's module, which this crate
// cannot name: the path through the Repeater replaces it.
type_leak_test_leaker::s::Hosted9282!(copy [::type_leak_test_leaker::m::Holder<'h>] {
    pub fn pick<'h>(
        w: Wrap<Self>,
        f: fn(&Wrap<Self>) -> &u8,
    ) -> u8 {
        let _ = (w, f);
        0
    }
    #[allow(clippy::type_complexity)]
    pub struct Held9282<'h> {
        pub p: fn(&Self) -> &u8,
        pub f: ::std::boxed::Box<dyn Fn(&Self, u8) -> &u8>,
    }
});
// The text of the same copy.
type_leak_test_leaker::s::Hosted9282!(show HELD_9282 [::type_leak_test_leaker::m::Holder<'h>] {
    pub fn pick<'h>(
        w: Wrap<Self>,
        f: fn(&Wrap<Self>) -> &u8,
    ) -> u8 {
        let _ = (w, f);
        0
    }
    #[allow(clippy::type_complexity)]
    pub struct Held9282<'h> {
        pub p: fn(&Self) -> &u8,
        pub f: ::std::boxed::Box<dyn Fn(&Self, u8) -> &u8>,
    }
});
type_leak_test_leaker::s::Out!(impl<'x, T> Out<'x, T> for Concrete => 0);
type_leak_test_leaker::s::DynRoot!(impl<'x> DynRoot<'x> for Concrete => 0);
type_leak_test_leaker::s::Q!(impl<I: ::core::iter::Iterator> Q<I> for Concrete => 0);
// `T::Item` of a parameter of the trait, with a concrete type for `T` (F90): the macro writes the
// trait of the bound, as `<IntoIter<u8>>::Item` is E0223.
type_leak_test_leaker::s::Proj9252!(impl Proj9252<::std::vec::IntoIter<u8>> for Concrete => 0);
// The same with the bound in the where clause, and a default that names a leaked type, left out.
type_leak_test_leaker::s::Where9253!(impl Where9253<::std::vec::IntoIter<u8>> for Concrete => 0);

// The first where predicate of a method is on `T::Item`, which the use site writes `<I>::Item`
// (F91): rustc reads `where <I>::Item: ..` as generics of the `where`.
type_leak_test_leaker::s::Proj9254!(impl<I: ::core::iter::Iterator> Proj9254<I> for Concrete => 0);

// The default `&'static T` is completed for a trait object with several bounds (F92): it needs
// parentheses behind the reference.
type_leak_test_leaker::s::Ptr9255!(impl Ptr9255<dyn type_leak_test_leaker::s::RelTr + Send> for Concrete => 0);

// A trait object inheriting the lifetime of its path, a bare identifier argument which is a const
// and types in expressions, which are leaked as a whole. The implementors of the last are generic, where a
// projection (as in `[u8; size_of::<<Self as Repeater<..>>::Type>()]`) is not permitted in an
// anonymous constant.
type_leak_test_leaker::s::PathDyn!(impl<'x> PathDyn<'x> for Concrete => 0);
type_leak_test_leaker::s::ConstArg!(impl ConstArg for Concrete => 0);
type_leak_test_leaker::s::ExprTypes!(impl ExprTypes for Concrete => 0);

/// A generic implementor.
pub struct GenericExpr<const B: bool>(pub Inner);
type_leak_test_leaker::s::ExprTypes!(impl<const B: bool> ExprTypes for GenericExpr<B> => 0);

/// The types of external crates are optional entries, which the Referrer replaces with the
/// Repeater's projections, with the relative types in them replaced too.
pub struct WithExternal(pub Inner);
type_leak_test_leaker::m::External!(impl<T> External<T> for WithExternal => 0 {
    fn receiver(self: ::std::boxed::Box<Self>) -> usize {
        type_leak_test_leaker::m::External::<T>::receiver(::std::boxed::Box::new(self.0))
    }
});

// What the macro writes for the same items after a Leaker that allows the crate and one that does
// not, as text: the first names the crate, the second replaces the whole type of it. This crate has
// no dependency on that crate (`type_leak_test_ext`), so it cannot compile either text: the
// second is compiled below (`NoDependency`, `kinds::Holds`, `scoped`'s 7005), which only builds
// because the copy does not name the crate.
type_leak_test_leaker::x::ExtDepAllowed!(show ALLOWED_COPY [Wrapper] {
    pub fn f(x: ::type_leak_test_ext::Ext<(RelX,)>, y: ::type_leak_test_ext::Ext<u8>) {}
});
type_leak_test_leaker::x::ExtDep!(show REPLACED_COPY [Wrapper] {
    pub fn f(x: ::type_leak_test_ext::Ext<(RelX,)>, y: ::type_leak_test_ext::Ext<u8>) {}
});

/// The Leaker's traits `ExtDep` name a type of a crate that this crate does not depend on
/// (`type_leak_test_ext`). The Leaker does not allow the crate, so the type is an entry and the
/// macro replaces it with the Repeater's projection: the impl compiles without the dependency
/// (a Leaker that allows the crate, `ExtDepAllowed`, has the copy name it: `ALLOWED_COPY`).
pub struct NoDependency(pub type_leak_test_leaker::x::Inner);
type_leak_test_leaker::x::ExtDep!(impl ExtDep for NoDependency => 0);

/// Fragments of impls analyzed with the scope API (`Leaker::enter_impl()`): the Referrer's copy of
/// each is checked against the original with a witness, and by finding the impl of the Leaker's
/// crate for the rewritten types.
pub mod scoped {
    // `coinduction`'s shape: no entry names `Self`.
    type_leak_test_leaker::__scope_apply_7001!(path = ::type_leak_test_leaker::scoped);
    // `newer-type`'s shape: `Self` is the self type.
    type_leak_test_leaker::__scope_apply_7002!(path = ::type_leak_test_leaker::scoped);
    type_leak_test_leaker::__scope_apply_7003!(path = ::type_leak_test_leaker::scoped);
    // A where clause of the impl, which the Repeater's impl has too.
    type_leak_test_leaker::__scope_apply_7006!(path = ::type_leak_test_leaker::scoped);
    // The type of a crate that this crate does not depend on is an entry next to another one: the
    // copy does not name the crate (the Leaker's macro wrote the impl of both).
    type_leak_test_leaker::__scope_apply_7005!(path = ::type_leak_test_leaker::scoped);
}

/// Items of every kind, copied by the Referrer: each copy has a witness for each type position, so
/// this crate compiles only if every rewritten type is the original one.
pub mod kinds {
    pub use type_leak_test_leaker::kinds::Pair;
    use type_leak_test_leaker::kinds::{Rel, Wrap};
    #[allow(unused_imports)]
    use Rel as _;
    #[allow(unused_imports)]
    use Wrap as _;

    type_leak_test_leaker::__tl_prop_9001!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9002!(path = ::type_leak_test_leaker::kinds);
    // The fields have a type of a crate that this crate does not depend on: its copy has the
    // original types.
    type_leak_test_leaker::__tl_prop_9004!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9005!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9011!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9012!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9021!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9022!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9031!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9032!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9033!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9034!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9051!(path = ::type_leak_test_leaker::kinds);
    // A trait implemented for an unsized type: `dyn Host9053`.
    type_leak_test_leaker::__tl_prop_9053!(path = ::type_leak_test_leaker::kinds, dyn_host);
    // A bare identifier that is a const: the path that holds it is an entry as a whole.
    type_leak_test_leaker::__tl_prop_9081!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9083!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9084!(path = ::type_leak_test_leaker::kinds);
    // Items nested in a module that name their own `Self`.
    type_leak_test_leaker::__tl_prop_9061!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9062!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9063!(path = ::type_leak_test_leaker::kinds);
    // Items nested in a module whose generics have a bound that names their own `Self`: the copy
    // has the bound for its own type.
    type_leak_test_leaker::__tl_prop_9111!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9112!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9113!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9114!(path = ::type_leak_test_leaker::kinds);
    // This one names `Self` in a field too, and expands to nothing.
    type_leak_test_leaker::__tl_prop_9115!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9116!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9117!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9118!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9119!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9120!(path = ::type_leak_test_leaker::kinds);
    // The entry is the last field of a struct, or a field of an enum: the impl is `?Sized` unless
    // a bound needs `Self: Sized`.
    type_leak_test_leaker::__tl_prop_9125!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9126!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9127!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9128!(path = ::type_leak_test_leaker::kinds);
    // An absolute type that names their own `Self` is copied as written, by a strict Referrer too.
    type_leak_test_leaker::__tl_prop_9121!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9122!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9124!(path = ::type_leak_test_leaker::kinds);
    // The defaults of a struct and an enum nested in a module, whose generic has a bound that names
    // their `Self`: the entry has no `Self`, and the copy writes the default through the Repeater.
    type_leak_test_leaker::__tl_prop_9151!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9152!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9153!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9154!(path = ::type_leak_test_leaker::kinds);
    // A type that names the `Self` of such an item too: the entry is for any type, and the copy
    // passes its own (what the type needs of `Self` is a limitation of the Leaker, with no error).
    type_leak_test_leaker::__tl_prop_9161!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9162!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9163!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9164!(path = ::type_leak_test_leaker::kinds);
    // A bound that names a leaked type that names the `Self` of the nested struct is rejected, as
    // `intern_struct()` rejects it (F51): it expands to nothing.
    type_leak_test_leaker::__tl_prop_9206!(path = ::type_leak_test_leaker::kinds);
    // A bound of a generic that names it, next to one that fixes an associated type: left out of
    // the Repeater's impls of the entries. The one invoked as `strict` replaces the alias too.
    type_leak_test_leaker::__tl_prop_9171!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9172!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9173!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9174!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9175!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9176!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9177!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9178!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9179!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9180!(path = ::type_leak_test_leaker::kinds);
    // The self type of an impl and `Self` of a struct keep the bounds of their item.
    type_leak_test_leaker::__tl_prop_9182!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9183!(path = ::type_leak_test_leaker::kinds);
    // The bound of another generic is not left out: the Leaker rejects it (it expands to nothing).
    type_leak_test_leaker::__tl_prop_9181!(path = ::type_leak_test_leaker::kinds);
    // A bound that names its generic through an alias stays in the context of an entry that names
    // `Self`, and where a method equates the `Item`: the Leaker rejects the entries in a predicate
    // (it expands to nothing, as the copy fails to build).
    type_leak_test_leaker::__tl_prop_9223!(path = ::type_leak_test_leaker::kinds);
    // The copy is used at an instantiation that leaves the defaults out and passes a const
    // parameter by its own name (F65, F66): the use site completes the arguments and writes the
    // braced const parameters once.
    type_leak_test_leaker::__tl_prop_9224!(path = ::type_leak_test_leaker::kinds, inst(2));
    type_leak_test_leaker::__tl_prop_9225!(path = ::type_leak_test_leaker::kinds, inst(2));
    type_leak_test_leaker::__tl_prop_9226!(path = ::type_leak_test_leaker::kinds, inst(2));
    type_leak_test_leaker::__tl_prop_9227!(path = ::type_leak_test_leaker::kinds, inst(2));
    // The default is an entry for the host, and a bound of the trait fixes `Output` through `Self`
    // (the macro's `defaults_check()`).
    type_leak_test_leaker::__tl_prop_9290!(path = ::type_leak_test_leaker::kinds, inst(2));
    // The same for an unsized host: `dyn Host9290I`.
    pub mod unsized_host_9290 {
        type_leak_test_leaker::__tl_prop_9290!(
            path = ::type_leak_test_leaker::kinds,
            inst(2),
            dyn_host
        );
    }
    // `Self: 'x` is no reason to keep the bound that is left out (F47).
    type_leak_test_leaker::__tl_prop_9200!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9201!(path = ::type_leak_test_leaker::kinds);
    // The defaults of a nested trait whose generic has a bound that names its `Self`: the copy is
    // declared here, with the defaults written through the host.
    type_leak_test_leaker::__tl_prop_9131!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9132!(path = ::type_leak_test_leaker::kinds);
    // The entries that do not name `Self` have impls for `()`, the others are for the host.
    type_leak_test_leaker::__tl_prop_9209!(path = ::type_leak_test_leaker::kinds);
    // The entries that do not need `Self` have impls for `()`, the others are for the host. The
    // default of `MarkerDefaultCopy` is written through the host: an impl that takes it needs
    // `Owner9210: AsRef<Host9210>` (and would need `AsRef<Marker9210>` if it were another type).
    type_leak_test_leaker::__tl_prop_9210!(path = ::type_leak_test_leaker::kinds);
    pub struct Owner9210;
    impl AsRef<Host9210> for Owner9210 {
        fn as_ref(&self) -> &Host9210 {
            unimplemented!()
        }
    }
    impl MarkerDefaultCopy<Owner9210> for Host9210 {
        fn get(&self, _t: Owner9210, _u: ::type_leak_test_leaker::kinds::Defd<Owner9210>) {}
        fn plain(&self) -> ::type_leak_test_leaker::kinds::Rel {
            ::type_leak_test_leaker::kinds::Rel(0)
        }
    }
    // The types in the values of an item, with `check_values`: the copy compiles only if every
    // type in a value that this crate cannot name is replaced.
    type_leak_test_leaker::__tl_prop_9141!(path = ::type_leak_test_leaker::kinds);
    // The names of the prelude of every edition in the values and the bounds (issue 3).
    type_leak_test_leaker::__tl_prop_9208!(path = ::type_leak_test_leaker::kinds);
    // The names that a block declares (`use a::b::{self}`, a `const fn`) hide the entries that
    // name them (F83).
    type_leak_test_leaker::__tl_prop_9249!(path = ::type_leak_test_leaker::kinds);
    // The value in the default of a type parameter is part of the type: the array that holds the
    // relative constant is the entry (F85, F101).
    type_leak_test_leaker::__tl_prop_9250!(path = ::type_leak_test_leaker::kinds);
    // The same in the length of an array in a field, without `check_values` (F101).
    type_leak_test_leaker::__tl_prop_9264!(path = ::type_leak_test_leaker::kinds);
    // The names that a block in an array length declares are local (F110).
    type_leak_test_leaker::__tl_prop_9271!(path = ::type_leak_test_leaker::kinds);
    // A name in a pattern that is no binding is read: the array is the entry (F129).
    type_leak_test_leaker::__tl_prop_9302!(path = ::type_leak_test_leaker::kinds);
    // An array that is optional through its length and keeps a method lifetime is written as it
    // is, and the lifetime stays in an input (F111).
    type_leak_test_leaker::__tl_prop_9272!(path = ::type_leak_test_leaker::kinds);
    // A raw identifier is its name without `r#`: a struct that a body declares as `r#Raw9273`
    // hides the entry `Raw9273` (F112).
    type_leak_test_leaker::__tl_prop_9273!(path = ::type_leak_test_leaker::kinds);
    // The root of a `use` in a block in an array length is read: the arrays are the entries
    // (F113).
    type_leak_test_leaker::__tl_prop_9274!(path = ::type_leak_test_leaker::kinds);
    // In a value, the root of a `use` is no name that the same `use` brings: the item is rejected
    // and expands to nothing, as its import could not be resolved here (F114).
    type_leak_test_leaker::__tl_prop_9275!(path = ::type_leak_test_leaker::kinds);
    // A relative macro in a const argument of a bound is an error: the item is rejected and expands
    // to nothing, as the macro could not be found here (F115).
    type_leak_test_leaker::__tl_prop_9276!(path = ::type_leak_test_leaker::kinds);
    // A built-in attribute in a block in an array length is not read: `Rel` is the entry (F116).
    type_leak_test_leaker::__tl_prop_9277!(path = ::type_leak_test_leaker::kinds);
    // The bounds that a method writes for a generic of its trait are in the contexts of its entries
    // (F119).
    type_leak_test_leaker::__tl_prop_9279!(path = ::type_leak_test_leaker::kinds);
    // A relative derive in a block in a value is an error: the item is rejected and expands to
    // nothing, as the derive could not be found here (F120).
    type_leak_test_leaker::__tl_prop_9280!(path = ::type_leak_test_leaker::kinds);
    // A where predicate that names `Self`, in an item with generics, is an error: the item is
    // rejected and expands to nothing, as the copy could not prove the predicate here (F121).
    type_leak_test_leaker::__tl_prop_9281!(path = ::type_leak_test_leaker::kinds);
    // A const whose type is an alias has no slot: the type that uses it is written as written,
    // with the entry in it replaced (`Reason::ConstWithoutSlot`).
    type_leak_test_leaker::__tl_prop_9284!(path = ::type_leak_test_leaker::kinds);
    // The `Self` of an item in the default of a type parameter is the item's own (F102).
    type_leak_test_leaker::__tl_prop_9265!(path = ::type_leak_test_leaker::kinds);
    // The host for `Self` in a bound whose output takes the lifetime that a path hides: the copy
    // names it (F128). Before, the Leaker's macro rejected the item, and there was no copy to name.
    type_leak_test_leaker::__tl_prop_9295!(path = ::type_leak_test_leaker::kinds);
    #[allow(dead_code)]
    type Copy9295<'a, T> = HiddenElision9295<'a, T>;
    // The host for `Self` in an input beside the one that keeps `'a`: the copy names the output
    // with it (F132).
    type_leak_test_leaker::__tl_prop_9296!(path = ::type_leak_test_leaker::kinds);
    // An output whose elided lifetime a path hides (F133), and a bound in a `for<..>` predicate
    // (F134).
    type_leak_test_leaker::__tl_prop_9297!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9298!(path = ::type_leak_test_leaker::kinds);
    // F128's bound with a function in an array length: the copy names the lifetime (F160).
    type_leak_test_leaker::__tl_prop_9334!(path = ::type_leak_test_leaker::kinds);
    // Outputs whose paths hide no lifetime: one that the prelude rule vouches for, and an entry
    // (F133's remedy).
    type_leak_test_leaker::__tl_prop_9299!(path = ::type_leak_test_leaker::kinds);
    #[allow(dead_code)]
    type Copy9297<'a, T> = HiddenOutput9297<'a, T>;
    // A projection or an entry beside the path that hides the lifetime, and a projection in the
    // output: the copy names the lifetime (Fix 1).
    type_leak_test_leaker::__tl_prop_9300!(path = ::type_leak_test_leaker::kinds);
    #[allow(dead_code)]
    type Copy9300<'a, T, U, V, W> = Projections9300<'a, T, U, V, W>;
    // A path in a projection, and one beside a std type of one lifetime parameter, hide none: the
    // copy names the lifetime of the other path.
    type_leak_test_leaker::__tl_prop_9301!(path = ::type_leak_test_leaker::kinds);
    #[allow(dead_code)]
    type Copy9301<'a, T, U> = OnePath9301<'a, T, U>;
    // A path in the output that hides its lifetime, beside an entry that adds one: the holder is
    // leaked whole (F137).
    type_leak_test_leaker::__tl_prop_9304!(path = ::type_leak_test_leaker::kinds);
    #[allow(dead_code)]
    type Copy9304<'a, T> = HiddenOutput9304<'a, T>;
    // The argument of a generic associated type replaces its parameter in its where clause (F89).
    type_leak_test_leaker::__tl_prop_9251!(path = ::type_leak_test_leaker::kinds);
    // The trait arguments in the path of a generic associated type are paired with the parameters
    // as declared (F107).
    type_leak_test_leaker::__tl_prop_9270!(path = ::type_leak_test_leaker::kinds);
    // The bindings of a discriminant and of the default of a const parameter are local (F56). The
    // relative macro and struct literal are rejected: they expand to nothing, as they could not be
    // resolved here.
    type_leak_test_leaker::__tl_prop_9215!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9216!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9217!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9218!(path = ::type_leak_test_leaker::kinds);
    // The scopes that share names: every entry has the generics of its own scope.
    type_leak_test_leaker::__tl_prop_9071!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9072!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9073!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9074!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9075!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9077!(path = ::type_leak_test_leaker::kinds);
    // Paths that end with the name of a generic.
    type_leak_test_leaker::__tl_prop_9091!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9092!(path = ::type_leak_test_leaker::kinds);
    // The cyclic bound is rejected: it expands to nothing.
    type_leak_test_leaker::__tl_prop_9076!(path = ::type_leak_test_leaker::kinds);
    // An optional entry that holds a method lifetime is copied as written, by a strict Referrer too
    // (F18): the path of this crate resolves here.
    type_leak_test_leaker::__tl_prop_9194!(path = ::type_leak_test_leaker::kinds);
    // The types of `::std` around a trait object bounded by a method lifetime are written as they
    // are, and the lifetime stays in an input (F67).
    type_leak_test_leaker::__tl_prop_9228!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9229!(path = ::type_leak_test_leaker::kinds);
    // The optional self type of an impl is written as it is, though a strict Referrer replaces
    // the optional entries: a bound that names `Self` is next to one that names an optional type
    // (F68).
    type_leak_test_leaker::__tl_prop_9230!(path = ::type_leak_test_leaker::kinds);
    // The copy is used at an instantiation that gives the type parameter a type with a lifetime,
    // where it is in the inputs of a function pointer or `Fn(..)` whose output has an elided
    // lifetime: the use site names that lifetime (F69). The last leaves the default out.
    type_leak_test_leaker::__tl_prop_9231!(
        path = ::type_leak_test_leaker::kinds,
        inst(1),
        lifetime_args
    );
    type_leak_test_leaker::__tl_prop_9232!(
        path = ::type_leak_test_leaker::kinds,
        inst(1),
        lifetime_args
    );
    type_leak_test_leaker::__tl_prop_9233!(
        path = ::type_leak_test_leaker::kinds,
        inst(2),
        lifetime_args
    );
    // The same where an entry is in the inputs, which the strict Referrer replaces: the path through
    // the Repeater names the lifetime (F70).
    type_leak_test_leaker::__tl_prop_9234!(
        path = ::type_leak_test_leaker::kinds,
        inst(1),
        lifetime_args
    );
    type_leak_test_leaker::__tl_prop_9235!(
        path = ::type_leak_test_leaker::kinds,
        inst(1),
        lifetime_args
    );
    // A type of a crate that the rule does not allow, in a where predicate that the context of an
    // entry carries, is no entry: the copy writes it as it is (F71). The last is the control, whose
    // type names no generic and stays an entry.
    type_leak_test_leaker::__tl_prop_9237!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9238!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9239!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9240!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9241!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9242!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9243!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9244!(path = ::type_leak_test_leaker::kinds);
    // Const generics of type `u64` and `u128`: the slot `U64` and the `KEY` of the Repeater.
    type_leak_test_leaker::__tl_prop_9236!(path = ::type_leak_test_leaker::kinds);
}

/// Items that the Leaker rejects and accepts with `Referrer::assume()` of the causes of their
/// errors: the part that conflicts is copied as written, so this module names what the copies name
/// (`Held`, `ElidedTr`, `SharedTr`, `Wrap`) and invokes them with `accept`. Everything else is
/// replaced as usual.
pub mod accepted {
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::{ElidedTr, Held, Leaf, NeedsClone, SharedTr, Two, Wrap};

    type_leak_test_leaker::__tl_prop_9184!(path = ::type_leak_test_leaker::kinds, accept);
    type_leak_test_leaker::__tl_prop_9185!(path = ::type_leak_test_leaker::kinds, accept);
    // No error: `Self` without a meaning is rustc's (the copy is not an accepted one).
    type_leak_test_leaker::__tl_prop_9186!(path = ::type_leak_test_leaker::kinds);
    type_leak_test_leaker::__tl_prop_9187!(path = ::type_leak_test_leaker::kinds, accept);
    type_leak_test_leaker::__tl_prop_9188!(path = ::type_leak_test_leaker::kinds, accept);
    type_leak_test_leaker::__tl_prop_9189!(path = ::type_leak_test_leaker::kinds, accept);
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::{ConstHolder, LEN95};
    type_leak_test_leaker::__tl_prop_9256!(path = ::type_leak_test_leaker::kinds, accept);
    // Items whose macro carries the errors (`prop_leak_result`) and whose invocation says what it
    // allows: all the errors are dropped, or the crate would not compile. The copies keep `Clone`,
    // `core::fmt::Debug`, `PlainTr` and `Held<'_>` as written (the crate names the last two).
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::PlainTr;
    // An optional entry in the predicate of a trait, next to an unrelated error that copies a part
    // with `Self::A0` as written (F52). A strict Referrer, which the crate does not depend on `ext`
    // for: the types are of the Leaker's crate, which it depends on.
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::GenTr;

    type_leak_test_leaker::__tl_prop_9207!(path = ::type_leak_test_leaker::kinds, accept);

    type_leak_test_leaker::__tl_prop_9190!(
        path = ::type_leak_test_leaker::kinds,
        accept,
        allow(trait Clone)
    );
    type_leak_test_leaker::__tl_prop_9191!(
        path = ::type_leak_test_leaker::kinds,
        accept,
        allow(std_crates)
    );
    type_leak_test_leaker::__tl_prop_9192!(
        path = ::type_leak_test_leaker::kinds,
        accept,
        allow(trait PlainTr, type Held)
    );

    // Parts that name `Self`, found by the visitor (F44, F45).
    type_leak_test_leaker::__tl_prop_9196!(path = ::type_leak_test_leaker::kinds, accept);
    type_leak_test_leaker::__tl_prop_9197!(path = ::type_leak_test_leaker::kinds, accept);
    // No error: the entry for any type names the struct's own `Self` (a limitation, no error).
    type_leak_test_leaker::__tl_prop_9198!(path = ::type_leak_test_leaker::kinds);
    // Flat recovery: the types in what is written as it is are entries.
    type_leak_test_leaker::__tl_prop_9220!(path = ::type_leak_test_leaker::kinds, accept);
    // The types in a type written as it is that hold a lifetime of a method are written as they are.
    type_leak_test_leaker::__tl_prop_9221!(path = ::type_leak_test_leaker::kinds, accept);
    type_leak_test_leaker::__tl_prop_9222!(path = ::type_leak_test_leaker::kinds, accept);
    // A type leaked whole for its bare identifier, which alone keeps a lifetime of the method, is
    // written whole (F122).
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::{Local9285, Ref9285, LEN9285};
    type_leak_test_leaker::__tl_prop_9285!(path = ::type_leak_test_leaker::kinds, accept);
    // The self type of an impl that a bound cuts from the entries is written whole for the const
    // in it (F123).
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::{ConstTwo9286, LEN9286};
    type_leak_test_leaker::__tl_prop_9286!(path = ::type_leak_test_leaker::kinds, accept);
    // The type that holds a bare identifier is written whole, with every type in it (F124).
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::{Other9287, Rel9287};
    type_leak_test_leaker::__tl_prop_9287!(path = ::type_leak_test_leaker::kinds, accept);

    // A bare name in the turbofish of a value is written as written (F126).
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::LEN9294;
    type_leak_test_leaker::__tl_prop_9294!(path = ::type_leak_test_leaker::kinds, accept);

    // A required type in the self type of an impl, whose bound names a leaked type, is written as it
    // is when a bound or where predicate names `Self` (F127).
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::{Rel9289, Sub9288, Target9288, Target9289};
    type_leak_test_leaker::__tl_prop_9288!(path = ::type_leak_test_leaker::kinds, accept);
    type_leak_test_leaker::__tl_prop_9289!(path = ::type_leak_test_leaker::kinds, accept);

    // The self type is written as it is at the self type only: the same type elsewhere is an entry
    // (F127).
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::{Sub9291, Sub9292, Target9291};
    type_leak_test_leaker::__tl_prop_9291!(path = ::type_leak_test_leaker::kinds, accept);
    type_leak_test_leaker::__tl_prop_9292!(path = ::type_leak_test_leaker::kinds, accept);
    // The whole self type of F123 (`ConstTwo9286` and `LEN9286` are imported above), and the same
    // type in a method.
    type_leak_test_leaker::__tl_prop_9293!(path = ::type_leak_test_leaker::kinds, accept);

    // The paths of the errors of `Two<Leaf, Held<'_>>` and of the error inside it are allowed: the
    // copy writes `Two` and `Held<'_>` as written, and replaces `Leaf`. `AbsoluteField` writes its
    // field with an absolute path: it is copied as written (no entry, no impl), with the `Self` of
    // the copy, which needs the `Clone` that its type has no bound for.
    type_leak_test_leaker::__tl_prop_9260!(
        path = ::type_leak_test_leaker::kinds,
        accept,
        allow(type Two, type Held)
    );
    type_leak_test_leaker::__tl_prop_9261!(path = ::type_leak_test_leaker::kinds);
    impl<T: ::core::convert::AsRef<AbsoluteField<T>>> ::core::clone::Clone for AbsoluteField<T> {
        fn clone(&self) -> Self {
            unimplemented!()
        }
    }

    // The traits of two items analyzed together: `f` keeps the type as written, `Held` and `Wrap`
    // are named here (F48).
    type_leak_test_leaker::__shared_apply_9202!(path = ::type_leak_test_leaker::kinds, copy(0));
    type_leak_test_leaker::__shared_apply_9203!(path = ::type_leak_test_leaker::kinds, copy(0));
    type_leak_test_leaker::__shared_apply_9204!(path = ::type_leak_test_leaker::kinds, copy(0));
    // The traits with the culprits keep `Held` as written, where an input keeps no `'b` (F72).
    type_leak_test_leaker::__shared_apply_9245!(
        path = ::type_leak_test_leaker::kinds,
        copy(0),
        copy(2)
    );
}

/// The structs of the two items analyzed together: this module names neither `Held` nor `Wrap`
/// (E0412 if a copy kept them), the entry is written through the Repeater (F48). So is `Held` in
/// the methods that keep their lifetime in another input (F72).
pub mod unnamed {
    type_leak_test_leaker::__shared_apply_9202!(path = ::type_leak_test_leaker::kinds, copy(1));
    type_leak_test_leaker::__shared_apply_9203!(path = ::type_leak_test_leaker::kinds, copy(1));
    type_leak_test_leaker::__shared_apply_9204!(path = ::type_leak_test_leaker::kinds, copy(1));
    type_leak_test_leaker::__shared_apply_9245!(path = ::type_leak_test_leaker::kinds, copy(1));
}

/// The copies that `stages = true` makes after `Rules::std_crates()` given to `assume()` (F50): the
/// Leaker's `ValuePathArguments` has `core::mem::size_of::<*const Rel>()` in a default method. This
/// module names `Rel`, so the copy that keeps the path as written (the error stays, and its cause is
/// allowed) builds here.
pub mod stage_copies {
    #[allow(unused_imports)]
    use type_leak_test_leaker::kinds::Rel;

    type_leak_test_leaker::__tl_st_std_res_9205!(path = ::type_leak_test_leaker::kinds, accept);
}

/// A crate of no name of the Leaker's (`clean`): the macro makes the copy only if the rule left no
/// error. If the rule dropped the path with `Rel` in its arguments, the copy would write `Rel`
/// here, where nothing names it (E0412).
pub mod clean {
    type_leak_test_leaker::__tl_st_std_res_9205!(clean path = ::type_leak_test_leaker::kinds, accept);
}

/// 9283 (request 20): the copies of `pub` items of the Leaker's crate whose entries name their own
/// `Self` need no host, also those of items in a private module there, which this crate cannot
/// name. The copy of `Iter9283`, whose impls are for its type, gives the type as the host. `Rel`
/// and `Wrap` are not in scope here: the paths through the Repeater replace them.
pub mod p9283 {
    type_leak_test_leaker::__tl_type_Pub9283!(copy [] {
        pub struct Pub9283<'a, T: Clone, const N: usize> {
            pub me: Rel<Self>,
            pub by_ref: &'a Wrap<Self>,
            pub t: &'a [T; N],
        }
    });
    type_leak_test_leaker::__tl_type_PubEnum9283!(copy [] {
        pub enum PubEnum9283<'a, T: ?Sized, const B: bool> {
            A(&'a T),
            B(&'a Wrap<Self>),
            C(Rel<Self>),
        }
    });
    type_leak_test_leaker::__tl_type_Iter9283!(copy [::type_leak_test_leaker::p9283::Iter9283<'a, T>] {
        pub struct Iter9283<'a, T> {
            pub it: ::core::slice::Iter<'a, T>,
            pub me: Rel<Self>,
        }
    });
    // The texts of the copies.
    type_leak_test_leaker::__tl_type_Pub9283!(show PUB_9283 [] {
        pub struct Pub9283<'a, T: Clone, const N: usize> {
            pub me: Rel<Self>,
            pub by_ref: &'a Wrap<Self>,
            pub t: &'a [T; N],
        }
    });
    type_leak_test_leaker::__tl_type_Iter9283!(show ITER_9283 [::type_leak_test_leaker::p9283::Iter9283<'a, T>] {
        pub struct Iter9283<'a, T> {
            pub it: ::core::slice::Iter<'a, T>,
            pub me: Rel<Self>,
        }
    });
}

/// 9305: a generic copy with an entry derives `Debug` and `PartialEq`. `Local9305` is not in scope
/// here: the path through the Repeater replaces it.
pub mod p9305 {
    type_leak_test_leaker::__tl_type_Derive9305!(copy [] {
        #[derive(Debug, PartialEq)]
        pub struct Derive9305<T> {
            pub a: Local9305<T>,
            pub t: T,
        }
    });
}

/// 9306 (#22 W1, F157): copies for the host `dyn Shape9306`, which has no lifetime bound. The host
/// is written as given: `&'x Self` is `&'x dyn Shape9306`, which takes `'x` (`same()`), and the path
/// of the entry `Rel<Self>` has the host, which means `+ 'static` there as in the impl, so it is the
/// `Rel` of the Leaker's crate (`rel()`). The second entry has `Self: 'a`: its host is `(dyn
/// Shape9306 + 'static)`, which `&'a host` in its path needs (`wrapped()`). `Rel` and `Wrap` are not
/// in scope here.
pub mod p9306 {
    use core::marker::PhantomData;

    pub struct Local9306<'a>(pub PhantomData<&'a ()>);

    type_leak_test_leaker::p9306::Plain9306!(copy [dyn ::type_leak_test_leaker::p9306::Shape9306] {
        impl Local9306<'static> {
            pub fn same<'x>(
                x: PhantomData<*mut &'x Self>,
            ) -> PhantomData<*mut &'x (dyn ::type_leak_test_leaker::p9306::Shape9306 + 'x)> {
                x
            }
            pub fn rel(
                r: Rel<Self>,
            ) -> ::type_leak_test_leaker::p9306::Rel<
                dyn ::type_leak_test_leaker::p9306::Shape9306 + 'static,
            > {
                r
            }
        }
    });
    type_leak_test_leaker::p9306::Hosted9306!(copy [dyn ::type_leak_test_leaker::p9306::Shape9306] {
        impl<'a> Local9306<'a> {
            pub fn wrapped(
                w: Wrap<'a, Self>,
            ) -> ::type_leak_test_leaker::p9306::Wrap<
                'a,
                dyn ::type_leak_test_leaker::p9306::Shape9306 + 'static,
            > {
                w
            }
        }
    });
    type_leak_test_leaker::p9306::Plain9306!(show PLAIN_9306 [dyn ::type_leak_test_leaker::p9306::Shape9306] {
        impl Local9306<'static> {
            pub fn same<'x>(x: PhantomData<*mut &'x Self>) -> PhantomData<*mut &'x Self> {
                x
            }
            pub fn rel(r: Rel<Self>) -> Rel<Self> {
                r
            }
        }
    });
    type_leak_test_leaker::p9306::Hosted9306!(show HOSTED_9306 [dyn ::type_leak_test_leaker::p9306::Shape9306] {
        impl<'a> Local9306<'a> {
            pub fn wrapped(w: Wrap<'a, Self>) -> Wrap<'a, Self> {
                w
            }
        }
    });
}

/// 9307 (F139): the copies write the types of the where predicates as written, so this module names
/// them. The other entries (`Cl9307` in `Clones9307` and `Uses9307`, `Held9307`) are replaced.
pub mod p9307 {
    use type_leak_test_leaker::p9307::{Cl9307, Named9307, Pair9307, SelfNamed9307};

    type_leak_test_leaker::__tl_type_Clones9307!(copy [] {
        pub struct Clones9307<T>
        where
            Pair9307<T, T>: Clone,
        {
            pub cl: Cl9307<T>,
            pub p: Pair9307<T, T>,
        }
    });
    type_leak_test_leaker::__tl_type_Compares9307!(copy [] {
        pub struct Compares9307<T>
        where
            Pair9307<T, T>: PartialEq<Cl9307<T>>,
        {
            pub cl: Cl9307<T>,
            pub p: Pair9307<T, T>,
            pub h: Held9307<T>,
        }
    });
    type_leak_test_leaker::__tl_type_Uses9307!(copy [] {
        pub struct Uses9307<T>
        where
            SelfNamed9307<T>: Named9307,
        {
            pub w: SelfNamed9307<T>,
            pub cl: Cl9307<T>,
        }
    });
}

/// 9308 (F140): the copies for a host with a lifetime name the elided output as a lifetime of the
/// method (`'__tl_e0`, or `'__tl_h0` for the lifetime that `Iter` hides).
pub mod p9308 {
    use core::marker::PhantomData;

    pub struct Local9308<'a, T>(pub PhantomData<(&'a (), T)>);

    type_leak_test_leaker::__tl_type_Held9308!(copy [::type_leak_test_leaker::p9308::Held9308<'a, T>] {
        impl<'a, T> Local9308<'a, T> {
            pub fn first(x: Self, y: &u8) -> &u8 {
                let _ = x;
                y
            }
            pub fn next(x: Self, mut y: ::core::slice::Iter<u8>) -> &u8 {
                let _ = x;
                y.next().unwrap()
            }
        }
    });
    type_leak_test_leaker::p9308::Pick9308!(copy [Local9308<'a, T>] {
        impl<'a, T> Local9308<'a, T> {
            pub fn pick(x: Self, y: &u8) -> &u8 {
                let _ = x;
                y
            }
        }
    });
    type_leak_test_leaker::__tl_type_Held9308!(show HELD_9308 [::type_leak_test_leaker::p9308::Held9308<'a, T>] {
        impl<'a, T> Local9308<'a, T> {
            pub fn first(x: Self, y: &u8) -> &u8 {
                y
            }
            pub fn next(x: Self, y: ::core::slice::Iter<u8>) -> &u8 {
                loop {}
            }
        }
    });
}

/// 9309 (F141): the copy writes the entry `Rel9309<Self>` through the Repeater (`Rel9309` is not in
/// scope here) and names the elided output as a lifetime of the method.
pub mod p9309 {
    use core::marker::PhantomData;

    pub struct Local9309<'a, T>(pub PhantomData<(&'a (), T)>);

    type_leak_test_leaker::__tl_type_Held9309!(copy [::type_leak_test_leaker::p9309::Held9309<'a, T>] {
        impl<'a, T> Local9309<'a, T> {
            pub fn pick(x: Rel9309<Self>, y: &u8) -> &u8 {
                let _ = x;
                y
            }
            pub fn same(
                x: Rel9309<Self>,
            ) -> ::type_leak_test_leaker::p9309::Rel9309<::type_leak_test_leaker::p9309::Held9309<'a, T>>
            {
                x
            }
        }
    });
}

/// 9310 (F142): the impl for `Arg9310<'b>`, whose methods `complete_args()` writes, names the elided
/// output as a lifetime of the method (`'__tl_s0`).
pub mod p9310 {
    use type_leak_test_leaker::p9310::Take9310;

    pub struct Arg9310<'a>(pub &'a u8);

    pub struct Inner9310;

    impl<'b> Take9310<Arg9310<'b>> for Inner9310 {
        fn take<'y>(self, x: Arg9310<'b>, y: &'y u8) -> &'y u8 {
            let _ = x;
            y
        }
    }

    pub struct Outer9310(pub Inner9310);

    type_leak_test_leaker::p9310::Take9310!(impl<'b> Take9310<Arg9310<'b>> for Outer9310 => 0);
}

/// 9311 (F143): the copies of the impls, with the host for `Held9311` and none for `Pair9311`, and of
/// `Ask9311`'s method for `Local9311`, which does not implement it. The leaked types are not in
/// scope here: the paths through the Repeater replace them (the bodies name `Wrap9311`).
pub mod p9311 {
    use type_leak_test_leaker::p9311::Wrap9311 as MakeWrap;

    pub struct Local9311<T>(pub T);

    type_leak_test_leaker::__tl_type_Held9311!(copy [::type_leak_test_leaker::p9311::Held9311<T>] {
        impl<'a, T: 'a> Local9311<T>
        where
            Self: 'a,
        {
            pub fn me(&'a self) -> Rel9311<&'a Self> {
                unimplemented!()
            }
            pub fn wrap(&'a self) -> Wrap9311<'a, T> {
                MakeWrap(&self.0)
            }
        }
    });

    pub struct LocalPair9311<T>(pub T, pub T);

    type_leak_test_leaker::__tl_type_Pair9311!(copy [] {
        impl<'a, T> LocalPair9311<T>
        where
            Self: 'a,
        {
            pub fn first(&'a self) -> Wrap9311<'a, T> {
                MakeWrap(&self.0)
            }
        }
    });

    type_leak_test_leaker::p9311::Ask9311!(copy [] {
        impl<'a, T: 'a> Local9311<T>
        where
            Self: 'a,
        {
            pub fn ask(&self) -> Rel9311<&'a T> {
                unimplemented!()
            }
        }
    });
}

/// 9312 (L1): the copy of the impl on a type of this crate, with the entry `Wrap9312<&'a T>`
/// through the Repeater (`Wrap9312` is not in scope here).
pub mod p9312 {
    pub struct LocalR9312<'a, T>(pub &'a T);

    type_leak_test_leaker::__tl_type_MyTypeR9312!(copy [] {
        impl<'a, T> LocalR9312<'a, T> {
            pub fn len(&self) -> usize {
                1
            }
            pub fn is_empty(&self) -> bool {
                false
            }
            pub fn wrap(&self) -> Wrap9312<&'a T> {
                ::type_leak_test_leaker::p9312::Wrap9312(self.0)
            }
        }
    });
}

/// 9313 (F144, L2): the copy on `Local9313<T>`, with the host `&'a MyType9313<T>` and `T: 'a`, which
/// the host needs (`Rel9313` is not in scope here).
pub mod p9313 {
    pub struct Local9313<T>(pub T);

    type_leak_test_leaker::__tl_type_MyType9313!(copy [&'a ::type_leak_test_leaker::p9313::MyType9313<T>] {
        impl<'a, T: 'a> ::type_leak_test_leaker::p9313::TrL9313<'a> for Local9313<T> {
            type O = Rel9313<Self>;
        }
    });
}

/// 9324 (F155): the struct and its impl copied together in a module (`Rel9324` and `Wrap9324` are
/// not in scope here).
pub mod p9324 {
    type_leak_test_leaker::__shared_apply_9324!(
        path = ::type_leak_test_leaker::p9324,
        nested(c, 0, 1)
    );
}

/// 9325: the impl for `Arg9325<'b>`, whose method declares `'__tl_s0` itself: the elided output is
/// named `'__tl_s1`.
pub mod p9325 {
    use type_leak_test_leaker::p9325::Take9325;

    pub struct Arg9325<'a>(pub &'a u8);

    pub struct Inner9325;

    impl<'b> Take9325<Arg9325<'b>> for Inner9325 {
        fn take<'__tl_s0, 'y>(self, x: Arg9325<'b>, y: &'y u8) -> &'y u8 {
            let _ = x;
            y
        }
    }

    pub struct Outer9325(pub Inner9325);

    type_leak_test_leaker::p9325::Take9325!(impl<'b> Take9325<Arg9325<'b>> for Outer9325 => 0);
}

/// 9314 (F145): the copy on a trait object of this crate, with `Self: 'a` (`Wrap9314` is not in
/// scope here).
pub mod p9314 {
    pub trait LocalFoo9314<T> {}

    type_leak_test_leaker::__tl_type_Foo9314!(copy [] {
        impl<'a, T> ::type_leak_test_leaker::p9314::TrL9314<'a> for dyn LocalFoo9314<T> + Send
        where
            Self: 'a,
        {
            type O = Wrap9314<'a, T>;
        }
    });
}

/// 9315 (F146): the copy on `Local9315<T>`, with the host `MyType9315<&'a T::Item, T>` and
/// `T::Item: 'a`, which the host needs (`Rel9315` is not in scope here).
pub mod p9315 {
    pub struct Local9315<T>(pub T);

    type_leak_test_leaker::__tl_type_MyType9315!(copy [
        ::type_leak_test_leaker::p9315::MyType9315<&'a T::Item, T>
    ] {
        impl<'a, T: Iterator> ::type_leak_test_leaker::p9315::TrL9315<'a> for Local9315<T>
        where
            T::Item: 'a,
        {
            type O = Rel9315<Self>;
        }
    });
}

/// 9316 (F147): the copies of the impls on `Local9316<T>`, with the host `Held9316<T>` for `me`
/// (`Rel9316` and `RelS9316` are not in scope here).
pub mod p9316 {
    pub struct Local9316<T>(pub T);

    type_leak_test_leaker::__tl_type_Held9316!(copy [::type_leak_test_leaker::p9316::Held9316<T>] {
        impl<T> Local9316<T> {
            pub fn pin(x: Rel9316<&'static T>) -> Rel9316<&'static T> {
                x
            }
            pub fn me(&self) -> Rel9316<&'static Self> {
                ::type_leak_test_leaker::p9316::Rel9316(::core::marker::PhantomData)
            }
        }
    });

    type_leak_test_leaker::__tl_type_Pinned9316!(copy [] {
        impl<T> Local9316<T>
        where
            Self: 'static,
        {
            pub fn get(x: RelS9316<T>) -> RelS9316<T> {
                x
            }
        }
    });
}

/// 9317 (F148): the copy of the impl for `Local9317`, which writes `Rel9317<'x>` as written.
// The output elides the lifetime that the input names, on purpose.
#[allow(unknown_lints, mismatched_lifetime_syntaxes)]
pub mod p9317 {
    use type_leak_test_leaker::p9317::Rel9317;

    pub struct Local9317;

    type_leak_test_leaker::__tl_type_S9317!(copy [] {
        impl ::type_leak_test_leaker::p9317::Tr9317 for Local9317 {
            fn m<'x>(y: Rel9317<'x>) -> &u8 {
                y.0
            }
        }
    });
}

/// 9318 (F149): the copy of the impl on `Local9318<T>` (`Wrap9318` and `Rel9318` are not in scope
/// here).
#[allow(unknown_lints, mismatched_lifetime_syntaxes)]
pub mod p9318 {
    pub struct Local9318<T>(pub T);

    type_leak_test_leaker::__tl_type_Held9318!(copy [] {
        impl<T> Local9318<T> {
            pub fn get<'x>(y: Wrap9318<'x>) -> &u8 {
                y.0
            }
            pub fn pin(x: Rel9318<&'static T>) -> &u8 {
                let _ = x;
                &7
            }
        }
    });
}

/// 9319 (F150): the copy of the impl on `LocalW9319<'b, T>` (`Rel9319` is not in scope here).
pub mod p9319 {
    pub struct LocalW9319<'b, T>(pub &'b T);

    type_leak_test_leaker::__tl_type_W9319!(copy [] {
        impl<'b, T: 'b> LocalW9319<'b, T> {
            pub fn m<'a>(x: impl Sized + 'a, y: &u8, z: Rel9319<T>) -> &u8 {
                let _ = (x, z);
                y
            }
        }
    });
}

/// 9320 (F151): the copy of the impl for `Local9320` (`Rel9320` is not in scope here).
pub mod p9320 {
    pub struct Local9320;

    type_leak_test_leaker::__tl_type_S9320!(copy [] {
        impl ::type_leak_test_leaker::p9320::Tr9320 for Local9320 {
            fn m<'x>(a: impl ::type_leak_test_leaker::p9320::Q9320<'x>, y: Rel9320<'x>) -> &'x u8 {
                let _ = a;
                y.0
            }
        }
    });
}

/// 9321 (F153): the copy of the impl on `Local9321<T>`, which writes the predicate as written (and
/// the same type in the bound of the `impl Trait`: the part of the predicate covers it).
pub mod p9321 {
    use type_leak_test_leaker::p9321::Rel9321;

    pub struct Local9321<T>(pub T);

    type_leak_test_leaker::__tl_type_S9321!(copy [] {
        impl<T: Iterator> Local9321<T>
        where
            Rel9321<<T as Iterator>::Item>: Clone,
        {
            pub fn f(
                x: impl ::type_leak_test_leaker::p9321::Tr9321<
                    Rel9321<<T as Iterator>::Item>,
                >,
            ) -> usize {
                let _ = x;
                1
            }
        }
    });
}

/// 9322 (F156): the copy of `S9322` (`Rel9322` is not in scope here).
pub mod p9322 {
    type_leak_test_leaker::__tl_type_S9322!(copy [] {
        pub struct LocalS9322 {
            pub a: [u8; <Rel9322>::N],
        }
    });
}

/// 9326 (F157): the copy for the host `dyn Inner9326<'a>`, written as given: `<dyn Inner9326<'a> as
/// ..>` is the impl's `dyn Inner9326<'a> + 'a` (`Rel` is not in scope here).
pub mod p9326 {
    use core::marker::PhantomData;

    pub struct Local9326<'a>(pub PhantomData<&'a ()>);

    type_leak_test_leaker::p9326::Plain9326!(copy [dyn ::type_leak_test_leaker::p9326::Inner9326<'a>] {
        impl<'a> Local9326<'a> {
            pub fn rel(
                r: Rel<Self>,
            ) -> ::type_leak_test_leaker::p9326::Rel<dyn ::type_leak_test_leaker::p9326::Inner9326<'a>> {
                r
            }
        }
    });
}

/// 9327 (F158): the copies implement the traits for `Local9327` (`Rel9327` is not in scope here).
#[allow(unknown_lints, mismatched_lifetime_syntaxes)]
pub mod p9327 {
    pub struct Local9327;

    type_leak_test_leaker::p9327::Tr9327!(copy [Local9327] {
        impl<'a> ::type_leak_test_leaker::p9327::Tr9327<'a> for Local9327 {
            fn m(x: Rel9327<&'static Self>) -> &u8 {
                let _ = x;
                &1
            }
        }
    });

    type_leak_test_leaker::p9327::Gen9327!(copy [] {
        impl<'a, T: 'a> ::type_leak_test_leaker::p9327::Gen9327<'a, T> for Local9327 {
            fn m(x: Rel9327<&'static T>) -> &u8 {
                let _ = x;
                &2
            }
            fn x<'x, U: 'x>(x: Rel9327<&'static U>) -> &u8 {
                let _ = x;
                &3
            }
        }
    });
}

/// 9328 (F159): the copies write the defaults through the impls for `()` (`Rel9328` is not in scope
/// here); `rel9328()` reads the default of `Def9328`.
pub mod p9328 {
    type_leak_test_leaker::__tl_type_Def9328!(copy [] {
        pub struct Def9328<'a, U: 'a, V: ?Sized = Rel9328<U>>
        where
            U: Fn(&Self) -> &u8,
        {
            pub a: U,
            pub b: &'a V,
        }
    });
    type_leak_test_leaker::__tl_type_Pick9328!(copy [] {
        pub enum Pick9328<T: PartialEq<Self>, U = Rel9328<T>> {
            A(T),
            B(U),
        }
    });

    pub struct Local9328(pub u8);

    impl PartialEq<Pick9328<Local9328>> for Local9328 {
        fn eq(&self, other: &Pick9328<Local9328>) -> bool {
            matches!(other, Pick9328::A(Local9328(x)) if *x == self.0)
        }
    }

    pub fn rel9328<'a, U>(d: &Def9328<'a, U>) -> &'a ::type_leak_test_leaker::p9328::Rel9328<U>
    where
        U: for<'e> Fn(&'e Def9328<'a, U>) -> &'e u8,
    {
        d.b
    }
}

/// 9330 (F160): the copy of `S9330`, whose array is one entry (`Rel9330` is not in scope here).
pub mod p9330 {
    type_leak_test_leaker::__tl_type_S9330!(copy [] {
        pub struct LocalS9330<T: Clone> {
            pub a: Rel9330<T>,
            pub b: [u8; {
                #[allow(dead_code)]
                struct L<T>(Rel9330<T>);
                3
            }],
        }
    });
}

/// 9331 (F160): the copy of `S9331` (`Rel9331` is not in scope here).
pub mod p9331 {
    type_leak_test_leaker::__tl_type_S9331!(copy [] {
        pub struct LocalS9331<T> {
            pub a: Rel9331<
                Self,
                [u8; {
                    #[allow(dead_code)]
                    struct L(Option<Box<Self>>);
                    3
                }],
            >,
            pub t: T,
        }
    });
}

/// 9332 (F160): the copy of the impl on `Local9332<T>`, with the host `S9332<T>`, which `L` does not
/// take (`Rel9332` is not in scope here).
pub mod p9332 {
    pub struct Local9332<T>(pub T);

    type_leak_test_leaker::__tl_type_S9332!(copy [::type_leak_test_leaker::p9332::S9332<T>] {
        impl<T> Local9332<T> {
            pub fn f(
                &self,
                a: Rel9332<T>,
                x: [u8; {
                    #[allow(dead_code)]
                    struct L(Option<Box<Self>>);
                    3
                }],
            ) -> usize {
                let _ = (a, x);
                1
            }
        }
    });
}

/// 9333 (F160): the copy of `S9333`, whose block keeps its own `Rel9333` (the module's is not in
/// scope here).
pub mod p9333 {
    type_leak_test_leaker::__tl_type_S9333!(copy [] {
        pub struct LocalS9333 {
            pub a: Option<Rel9333>,
            pub b: [u8; {
                #[allow(dead_code)]
                struct Rel9333;
                type A = Option<Rel9333>;
                let _x: A = None::<Rel9333>;
                3
            }],
        }
    });
}

/// 9335 (F160): the impl of `Block9335<u8>` for `Concrete9335`, whose `D` is the default.
pub mod p9335 {
    pub struct Concrete9335(pub type_leak_test_leaker::p9335::Inner9335);

    type_leak_test_leaker::p9335::Block9335!(impl Block9335<u8> for Concrete9335 => 0);
}

/// 9336 (F161): the copies write the defaults through the impls for `()` (`Wrap9336` is not in
/// scope here).
pub mod p9336 {
    type_leak_test_leaker::__tl_type_Def9336!(copy [] {
        pub struct Def9336<T: Iterator<Item = Self>, U = Wrap9336<T>>(pub T, pub U);
    });
    type_leak_test_leaker::__tl_type_Pick9336!(copy [] {
        pub enum Pick9336<T, U = Wrap9336<T>>
        where
            T: Clone + Iterator<Item = Self>,
        {
            A(T),
            B(U),
        }
    });

    pub struct Each9336(pub u8);

    impl Iterator for Each9336 {
        type Item = Def9336<Each9336>;
        fn next(&mut self) -> Option<Self::Item> {
            None
        }
    }

    #[derive(Clone)]
    pub struct Picks9336;

    impl Iterator for Picks9336 {
        type Item = Pick9336<Picks9336>;
        fn next(&mut self) -> Option<Self::Item> {
            None
        }
    }
}

/// 9337 (F162): the traits copied nested in modules (`Rel9337` is not in scope here), and impls of
/// them that take the defaults.
pub mod p9337 {
    use type_leak_test_leaker::p9337::Rel9337;

    type_leak_test_leaker::__shared_apply_9337!(
        path = ::type_leak_test_leaker::p9337,
        nested(c0, 0),
        nested(c1, 1)
    );

    pub struct Local9337;

    impl AsRef<Local9337> for u8 {
        fn as_ref(&self) -> &Local9337 {
            &Local9337
        }
    }

    impl c0::Ptr9337<u8> for Local9337 {
        fn f(&self, u: for<'x> fn(&'x Rel9337<u8>) -> u8) -> u8 {
            u(&Rel9337(3))
        }
    }

    impl c1::Dyn9337<u8> for Local9337 {
        fn g(&self, u: &dyn for<'x> Fn(&'x Rel9337<u8>) -> u8) -> u8 {
            u(&Rel9337(4))
        }
    }
}

/// 9338 (F163): the copy writes the default through the impl (`Wrap9338` is not in scope here).
pub mod p9338 {
    type_leak_test_leaker::__tl_type_Def9338!(copy [] {
        pub struct Def9338<T, U = Wrap9338<T>>(pub T, pub U)
        where
            T: ::type_leak_test_leaker::p9338::Len9338<
                {
                    #[allow(dead_code)]
                    struct L<U>(U);
                    3
                },
            >;
    });
}

/// 9339 (F164): the copy writes the arrays through the impls (`Rel9339` is not in scope here).
pub mod p9339 {
    type_leak_test_leaker::__tl_type_S9339!(copy [] {
        pub struct S9339<T, const N: usize> {
            pub a: [u8; {
                #[allow(dead_code)]
                struct T;
                Rel9339::<T>::N
            }],
            pub b: [u8; {
                #[allow(non_snake_case)]
                let mut N = 1;
                N += Rel9339::<u8>::N;
                N
            }],
            pub t: T,
        }
    });
}

/// 9340 (F165): the items copied together in a module (`Rel9340` is not in scope here).
pub mod p9340 {
    type_leak_test_leaker::__shared_apply_9340!(
        path = ::type_leak_test_leaker::p9340,
        nested(c, 0, 1)
    );
}
