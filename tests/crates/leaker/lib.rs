//! The Leaker's crate: traits whose signatures use types relative to `mod m`, which the
//! Referrer's crate (`type-leak-test-referrer`) cannot name.

// The Repeater's implementations copy the types as they are written, including the parentheses
// of `(dyn RelTr)` in `s::PathDyn`, and the braces of a const parameter (`[u8; { N }]`).
#![allow(unused_parens, unused_braces)]

#[doc(hidden)]
pub use type_leak_test_macro as __macro;

// So that the crate can name itself with an absolute path (`::type_leak_test_leaker::kinds::Mark`).
extern crate self as type_leak_test_leaker;

// The Repeater, with const slots to encode const generics of any primitive type.
type_leak_test_macro::define_repeater!(pub crate::Repeater);

// A second Repeater module, named like the parameter that the Repeater's impls declare for the
// implementor (`s::Shadow9278`, fixture 9278). The module is at the root of the crate, so that `s`
// names it by its bare name.
type_leak_test_macro::define_repeater!(pub crate::__S);

/// The Repeater module of fixture 9282, `crate::detail::__repeater`: not at the root, made by a
/// macro that gives its path with `$crate` (the module is written inside this `mod`), and with one
/// trait, which has every impl.
pub mod detail {
    macro_rules! define_nested_repeater {
        () => {
            type_leak_test_macro::define_repeater!(pub $crate::detail::__repeater, 1);
        };
    }
    define_nested_repeater!();
}

/// A type of the root of the crate named like a generic (`crate::U`, `kinds::PathsLikeGeneric`).
pub struct U(pub u8);

/// Types in a module that the Referrer's crate does not have, so `super::base::B2<..>` left as
/// written there would not compile.
pub mod base {
    pub struct B1<A: ?Sized>(pub core::marker::PhantomData<A>);
    pub struct B2<A, B>(pub A, pub B);
}

/// Defines a leaked trait using `$crate` paths, which are real tokens since this is a
/// `macro_rules!`: they resolve to this crate, also from the Referrer's crate.
// rustfmt does not settle on the indentation of the attribute below (`fmt --check` differs from
// what `fmt` writes).
#[rustfmt::skip]
macro_rules! define_dollar_crate_trait {
    () => {
        #[leak(
                                                            helper = crate::__macro,
                                                            repeater = crate::Repeater,
                                                            module = crate::m,
                                                        )]
        pub trait DollarCrate: $crate::m_portable::PortTr {
            /// A `$crate` type in the return type.
            fn d_ret(&self) -> $crate::m_portable::Portable;
            /// A `$crate` type constructor applied to a primitive.
            fn d_arg(&self, a: $crate::m_portable::Wrap<u8>) -> u8;
            /// A `$crate` value in an array length.
            fn d_arr(&self) -> [u8; $crate::m_portable::LEN];
            /// A `$crate` bound, with a relative type, which is leaked.
            fn d_rel<T: $crate::m_portable::PortTr>(&self, t: T) -> RelType;
        }
    };
}

pub mod m {
    use type_leak_test_macro::leak;

    define_dollar_crate_trait!();

    impl crate::m_portable::PortTr for Inner {}

    impl DollarCrate for Inner {
        fn d_ret(&self) -> crate::m_portable::Portable {
            crate::m_portable::Portable
        }
        fn d_arg(&self, a: crate::m_portable::Wrap<u8>) -> u8 {
            a.0 + 1
        }
        fn d_arr(&self) -> [u8; crate::m_portable::LEN] {
            [7; crate::m_portable::LEN]
        }
        fn d_rel<T: crate::m_portable::PortTr>(&self, _t: T) -> RelType {
            RelType(11)
        }
    }

    pub struct RelType(pub u32);

    pub struct Flag<const B: bool>;
    impl<const B: bool> Flag<B> {
        pub fn get(&self) -> bool {
            B
        }
    }

    pub struct Letter<const C: char>;
    impl<const C: char> Letter<C> {
        pub fn get(&self) -> char {
            C
        }
    }

    pub struct Holder<'a>(pub &'a u32);

    /// Const generics of `usize`, `bool`, `char` and `i32`, and method-local generics.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Consts<T, const N: usize, const B: bool, const C: char, const X: i32> {
        /// A relative type.
        fn relative(&self) -> RelType;
        /// The Leaker's own const parameter used in an expression.
        fn array(&self) -> [RelType; N];
        /// Const parameters of non-`usize` types.
        fn flags(&self) -> (Flag<B>, Letter<C>);
        /// A type parameter and a const parameter used directly.
        fn value(&self, t: T) -> (T, i32);
        /// A relative type constructor applied to a local const generic.
        fn local_flag<const M: bool>(&self) -> Flag<M>;
        /// A type mentioning a local const generic, decomposed into `RelType`.
        fn local_array<const M: usize>(&self) -> [RelType; M];
        /// A relative type constructor applied to a local lifetime.
        fn holder<'b>(&self, h: Holder<'b>) -> u32;
    }

    /// Defaulted const parameters, which the Referrer may omit.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Defaults<T, const N: usize = 2, const B: bool = true> {
        fn default_array(&self) -> [RelType; N];
        fn default_flag(&self) -> Flag<B>;
    }

    /// The default of a type parameter, which is relative to this module.
    #[derive(Debug, PartialEq)]
    pub struct RelDefault<T>(pub T);

    /// A defaulted type parameter whose default is a relative type, which the Referrer may omit.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Defaulted<T, U = RelDefault<T>> {
        fn get(&self, t: T) -> U;
    }

    /// 9246 (F73): the default of a type parameter names a const parameter in braces. A use site
    /// that gives the argument in braces too (`Braced9246<{ M }>`) has the default completed
    /// as `[u8; { M }]`: it was `[u8; { { M } }]`, which rustc rejects for a generic `M`.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Braced9246<const N: usize, U = [u8; { N }]> {
        fn get(&self) -> U;
    }

    /// 9303 (F131): the block of a length declares `K`, the name of a type parameter of the trait.
    /// The impl of `Shadowed9303<u8>` wrote `u8` for it (`{ const K: usize = 3; { u8 } }`, E0423).
    /// Now the name stays: a type parameter is no value.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Shadowed9303<K> {
        fn get(
            &self,
            a: [u8; {
                const K: usize = 3;
                K
            }],
        ) -> usize;
    }

    pub struct Pair<V>(pub V, pub V);

    /// Where clauses, typed receivers, argument patterns, HRTB, elided lifetimes and RPITIT.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Edge<T>
    where
        T: ::core::clone::Clone,
    {
        /// Outer and local where predicates.
        fn e_where<V>(&self, v: V) -> Pair<V>
        where
            V: ::core::marker::Copy;
        /// A leaked type in a where clause.
        fn e_where_rel<U>(&self, u: U) -> u32
        where
            U: ::core::convert::Into<RelType>;
        fn e_box(self: Box<Self>) -> RelType;
        fn e_ref(self: &Self) -> RelType;
        /// Argument patterns.
        fn e_pat(&self, _: RelType, mut x: u32) -> u32 {
            x += 1;
            x
        }
        /// A higher-ranked lifetime.
        fn e_hrtb<F: for<'a> ::core::ops::Fn(&'a RelType) -> u32>(&self, f: F) -> u32;
        /// An elided lifetime.
        fn e_elided(&self, x: &RelType) -> u32;
        /// A return type `impl Trait`.
        fn e_impl(&self) -> impl ::core::iter::Iterator<Item = RelType>;
    }

    /// A trait without generic parameters.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Plain {
        fn p(&self) -> RelType;
    }

    /// Types of external crates (`::std`), which the Leaker does not allow: they are optional
    /// entries, whose Repeater's implementations are written like the others. The Referrer
    /// leaves them as written, or replaces them (`strict`), with the relative types in them
    /// replaced either way.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait External<T> {
        /// An external type with a relative one in it: `RelType` is required, and the `Vec` is
        /// optional.
        fn wrapped(&self) -> ::std::vec::Vec<(RelType,)>;
        /// The generics of the trait in it.
        fn generic(&self, t: ::std::vec::Vec<T>) -> usize;
        /// A lifetime of the method, behind a reference (kept as written in either).
        fn borrowed<'a>(&self, x: &'a ::std::string::String) -> &'a str;
        /// One optional type around a required one, around another optional one.
        fn nested(&self) -> ::std::boxed::Box<(::std::vec::Vec<u8>, RelType)>;
        /// The type of a receiver is never replaced.
        fn receiver(self: ::std::boxed::Box<Self>) -> usize;
        /// A trait object of an external crate.
        fn dynamic(&self, f: ::std::boxed::Box<dyn ::core::ops::Fn(RelType) -> u32>) -> u32;
    }

    /// Implements the traits above for any arguments; the Referrer's wrappers forward to it.
    pub struct Inner;

    impl<T> External<T> for Inner {
        fn wrapped(&self) -> ::std::vec::Vec<(RelType,)> {
            vec![(RelType(1),), (RelType(2),)]
        }
        fn generic(&self, t: ::std::vec::Vec<T>) -> usize {
            t.len()
        }
        fn borrowed<'a>(&self, x: &'a ::std::string::String) -> &'a str {
            &x[1..]
        }
        fn nested(&self) -> ::std::boxed::Box<(::std::vec::Vec<u8>, RelType)> {
            ::std::boxed::Box::new((vec![3, 4], RelType(5)))
        }
        fn receiver(self: ::std::boxed::Box<Self>) -> usize {
            6
        }
        fn dynamic(&self, f: ::std::boxed::Box<dyn ::core::ops::Fn(RelType) -> u32>) -> u32 {
            f(RelType(7))
        }
    }

    impl<T: ::core::clone::Clone> Edge<T> for Inner {
        fn e_where<V>(&self, v: V) -> Pair<V>
        where
            V: ::core::marker::Copy,
        {
            Pair(v, v)
        }
        fn e_where_rel<U>(&self, u: U) -> u32
        where
            U: ::core::convert::Into<RelType>,
        {
            u.into().0
        }
        fn e_box(self: Box<Self>) -> RelType {
            RelType(1)
        }
        fn e_ref(self: &Self) -> RelType {
            RelType(2)
        }
        fn e_hrtb<F: for<'a> ::core::ops::Fn(&'a RelType) -> u32>(&self, f: F) -> u32 {
            f(&RelType(3))
        }
        fn e_elided(&self, x: &RelType) -> u32 {
            x.0
        }
        fn e_impl(&self) -> impl ::core::iter::Iterator<Item = RelType> {
            ::core::iter::once(RelType(4))
        }
    }

    impl Plain for Inner {
        fn p(&self) -> RelType {
            RelType(5)
        }
    }

    impl From<u32> for RelType {
        fn from(n: u32) -> Self {
            RelType(n)
        }
    }

    impl<T> Defaulted<T, RelDefault<T>> for Inner {
        fn get(&self, t: T) -> RelDefault<T> {
            RelDefault(t)
        }
    }

    impl Defaulted<u8, u32> for Inner {
        fn get(&self, t: u8) -> u32 {
            t as u32 + 100
        }
    }

    impl<K> Shadowed9303<K> for Inner {
        fn get(
            &self,
            a: [u8; {
                const K: usize = 3;
                K
            }],
        ) -> usize {
            a.len()
        }
    }

    impl<const N: usize> Braced9246<N> for Inner {
        fn get(&self) -> [u8; { N }] {
            [N as u8; N]
        }
    }

    impl<T, const N: usize, const B: bool> Defaults<T, N, B> for Inner {
        fn default_array(&self) -> [RelType; N] {
            [(); N].map(|()| RelType(0))
        }
        fn default_flag(&self) -> Flag<B> {
            Flag
        }
    }

    impl<T, const N: usize, const B: bool, const C: char, const X: i32> Consts<T, N, B, C, X>
        for Inner
    {
        fn relative(&self) -> RelType {
            RelType(42)
        }
        fn array(&self) -> [RelType; N] {
            let mut i = 0;
            [(); N].map(|()| {
                i += 1;
                RelType(i)
            })
        }
        fn flags(&self) -> (Flag<B>, Letter<C>) {
            (Flag, Letter)
        }
        fn value(&self, t: T) -> (T, i32) {
            (t, X)
        }
        fn local_flag<const M: bool>(&self) -> Flag<M> {
            Flag
        }
        fn local_array<const M: usize>(&self) -> [RelType; M] {
            [(); M].map(|()| RelType(M as u32))
        }
        fn holder<'b>(&self, h: Holder<'b>) -> u32 {
            *h.0
        }
    }
}

/// Types which mention `Self`, an associated type of it, or the generics of the trait (a lifetime
/// and a type with a projection), in a module of their own.
pub mod s {
    use type_leak_test_macro::leak;

    // The Repeater of `Shadow9278` is named through it.
    use crate::__S;

    pub use crate::m::Inner;

    #[derive(Debug, PartialEq)]
    pub struct Wrap<U>(pub U);

    pub trait RelTr {
        fn rel(&self) -> u32;
    }

    pub struct RelImpl;

    impl RelTr for RelImpl {
        fn rel(&self) -> u32 {
            31
        }
    }

    /// `Self` in a leaked type, with a bound `Self: Sized` in a where clause.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait SelfSized {
        fn me(&self) -> Wrap<Self>
        where
            Self: ::core::marker::Sized;
        fn plain(&self) -> Wrap<u8>;
    }

    impl SelfSized for Inner {
        fn me(&self) -> Wrap<Self> {
            Wrap(Inner)
        }
        fn plain(&self) -> Wrap<u8> {
            Wrap(1)
        }
    }

    /// An associated type of `Self` in leaked types, also in a bound and as a GAT.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Assoc {
        type Item;
        type G<'a, V: 'a>: ::core::marker::Sized
        where
            Self: 'a;
        fn item(&self) -> Wrap<Self::Item>;
        fn u<U: ::core::convert::Into<Self::Item>>(&self, u: U) -> Wrap<U>;
        fn gat<'a, V: 'a>(&'a self, v: &'a V) -> Wrap<Self::G<'a, V>>
        where
            Self: 'a;
    }

    impl Assoc for Inner {
        type Item = u8;
        type G<'a, V: 'a> = &'a V;
        fn item(&self) -> Wrap<Self::Item> {
            Wrap(8)
        }
        fn u<U: ::core::convert::Into<Self::Item>>(&self, u: U) -> Wrap<U> {
            Wrap(u)
        }
        fn gat<'a, V: 'a>(&'a self, v: &'a V) -> Wrap<Self::G<'a, V>>
        where
            Self: 'a,
        {
            Wrap(v)
        }
    }

    /// 9248 (F76): the generic of the trait is named `__S`, as the parameter that the Repeater's
    /// impl of the entry `Wrap<(Self::Item, __S)>` declares for the implementor. The impl was
    /// `impl<__S, __S: ?Sized + Clash9248<__S>> ..`, E0403; the second is now `__S0`.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Clash9248<__S> {
        type Item;
        fn f(&self, s: __S) -> Wrap<(Self::Item, __S)>;
    }

    impl<__S> Clash9248<__S> for Inner {
        type Item = u8;
        fn f(&self, s: __S) -> Wrap<(u8, __S)> {
            Wrap((9, s))
        }
    }

    /// 9278 (F117): the Repeater module is `__S` (at the root of the crate, brought in here and by
    /// the Referrer's crate), and the impls of its entries declare the parameter
    /// for the implementor: `impl<__S: ?Sized> __S::Repeater3<..> for __S` hid the module (E0405);
    /// the parameter is now `__S0`. `Wrap<(Self::Item, u8)>` needs `Self`, `Wrap<u16>` does not.
    #[leak(
        helper = crate::__macro,
        repeater = __S,
        module = crate::s,
    )]
    pub trait Shadow9278 {
        type Item;
        fn f(&self) -> Wrap<(Self::Item, u8)>;
        fn g(&self) -> Wrap<u16>;
    }

    impl Shadow9278 for Inner {
        type Item = u32;
        fn f(&self) -> Wrap<(u32, u8)> {
            Wrap((1, 2))
        }
        fn g(&self) -> Wrap<u16> {
            Wrap(3)
        }
    }

    /// A type with a const parameter of type `i32` (fixture 9282).
    pub struct Signed9282<const S: i32>;

    /// A type with a lifetime (fixture 9282).
    pub struct Borrowed9282<'a>(pub &'a u8);

    /// 9282: the Repeater module is `crate::detail::__repeater`, made by a macro (`define_repeater!`
    /// expands to it, with `$crate::detail::__repeater` from a `macro_rules!`), with one trait.
    /// `Wrap<Self>` needs `Self` (the host is the implementor), `Wrap<u16>` does not (the host is
    /// `()`), `Signed9282<S>` has a const of type `i32`, which the use site gives a negative
    /// literal, and `Borrowed9282<'a>` and `Wrap<(T, &'a u8)>` have the lifetime and the type of the
    /// trait.
    #[leak(
        helper = crate::__macro,
        repeater = crate::detail::__repeater,
        module = crate::s,
        traits = 1,
    )]
    pub trait Mixed9282<'a, T, const S: i32> {
        fn me(&self) -> Wrap<Self>
        where
            Self: Sized;
        fn plain(&self) -> Wrap<u16>;
        fn signed(&self) -> Signed9282<S>;
        fn borrowed(&self, b: Borrowed9282<'a>, t: T) -> Wrap<(T, &'a u8)>;
    }

    impl<'a, T, const S: i32> Mixed9282<'a, T, S> for Inner {
        fn me(&self) -> Wrap<Self> {
            Wrap(Inner)
        }
        fn plain(&self) -> Wrap<u16> {
            Wrap(4)
        }
        fn signed(&self) -> Signed9282<S> {
            Signed9282
        }
        fn borrowed(&self, b: Borrowed9282<'a>, t: T) -> Wrap<(T, &'a u8)> {
            Wrap((t, b.0))
        }
    }

    /// 9282: a trait whose entry needs `Self`, copied for a self type that has a lifetime
    /// (`Holder<'h>`, through `Visitor::with_self()`): the host adds `'h` to the inputs of a
    /// function with an elided output lifetime, which the copy must name.
    #[leak(
        helper = crate::__macro,
        repeater = crate::detail::__repeater,
        module = crate::s,
        traits = 1,
    )]
    pub trait Hosted9282 {
        fn me(&self) -> Wrap<Self>
        where
            Self: Sized;
    }

    impl Hosted9282 for Inner {
        fn me(&self) -> Wrap<Self> {
            Wrap(Inner)
        }
    }

    // The self type that the Referrer's crate copies for: the impl of the entry is for any type that
    // implements the trait.
    impl<'h> Hosted9282 for crate::m::Holder<'h> {
        fn me(&self) -> Wrap<Self> {
            Wrap(crate::m::Holder(self.0))
        }
    }

    /// A lifetime parameter of the trait in a leaked type.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Out<'a, T> {
        fn f(&self, x: &'a T) -> Wrap<&'a T>;
    }

    impl<'a, T> Out<'a, T> for Inner {
        fn f(&self, x: &'a T) -> Wrap<&'a T> {
            Wrap(x)
        }
    }

    /// A trait object of a relative trait with the lifetime of the trait, boxed and borrowed.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait DynRoot<'a> {
        fn boxed(&self) -> ::std::boxed::Box<dyn RelTr + 'a>;
        fn borrowed(&self, x: &'a dyn RelTr) -> u32;
        fn lent(&self) -> Wrap<&'a dyn RelTr>;
    }

    impl<'a> DynRoot<'a> for Inner {
        fn boxed(&self) -> ::std::boxed::Box<dyn RelTr + 'a> {
            ::std::boxed::Box::new(RelImpl)
        }
        fn borrowed(&self, x: &'a dyn RelTr) -> u32 {
            x.rel() + 1
        }
        fn lent(&self) -> Wrap<&'a dyn RelTr> {
            Wrap(&RelImpl)
        }
    }

    /// A projection of a type parameter of the trait, `<T>::Item`.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Q<T: ::core::iter::Iterator> {
        fn f(&self, x: <T>::Item) -> Wrap<<T>::Item>;
    }

    impl<T: ::core::iter::Iterator> Q<T> for Inner {
        fn f(&self, x: <T>::Item) -> Wrap<<T>::Item> {
            Wrap(x)
        }
    }

    /// 9252 (F90): the associated type of a parameter of the trait (`T::Item`), for an impl that
    /// gives a concrete type for `T`. `<IntoIter<u8>>::Item` is E0223 in the Referrer's crate: the
    /// `Substitute` writes `<IntoIter<u8> as Iterator>::Item` with the one bound of `T`.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Proj9252<T: ::core::iter::Iterator> {
        fn f(&self, x: Wrap<T::Item>) -> ::core::option::Option<T::Item>;
    }

    impl<T: ::core::iter::Iterator> Proj9252<T> for Inner {
        fn f(&self, x: Wrap<T::Item>) -> ::core::option::Option<T::Item> {
            Some(x.0)
        }
    }

    /// 9253: the bound of `T` is in the where clause, and the default `D = Wrap<T>` names a leaked
    /// type, for an impl that gives a concrete type for `T` and leaves `D` out. The Referrer's
    /// crate completes the arguments from the declaration of the trait that the Referrer carries
    /// (`Referrer::complete_args()`): `D` is the projection through the Repeater, and `T::Item`
    /// is written through the bound of the where clause, which the library did not know before.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Where9253<T, D = Wrap<T>>
    where
        T: ::core::iter::Iterator,
    {
        fn f(&self, x: Wrap<T::Item>) -> ::core::option::Option<T::Item>;
        fn d(&self, t: T) -> D;
    }

    impl<T: ::core::iter::Iterator> Where9253<T> for Inner {
        fn f(&self, x: Wrap<T::Item>) -> ::core::option::Option<T::Item> {
            Some(x.0)
        }
        fn d(&self, t: T) -> Wrap<T> {
            Wrap(t)
        }
    }

    /// 9254 (F91): the first where predicate of a method is on the associated type of a parameter
    /// of the trait (`T::Item`), for an impl that names the parameter of its own (`impl<I> ..
    /// Proj9254<I>`). The `Substitute` wrote `where <I>::Item: Clone`, which rustc reads as
    /// generics of the `where` ("generic parameters on `where` clauses are reserved for future
    /// use"); it writes `where (<I>::Item): Clone` now.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Proj9254<T: ::core::iter::Iterator> {
        fn f(&self, x: Wrap<u8>, item: &T::Item) -> ::core::option::Option<T::Item>
        where
            T::Item: ::core::clone::Clone;
    }

    impl<T: ::core::iter::Iterator> Proj9254<T> for Inner {
        fn f(&self, x: Wrap<u8>, item: &T::Item) -> ::core::option::Option<T::Item>
        where
            T::Item: ::core::clone::Clone,
        {
            let _ = x;
            Some(item.clone())
        }
    }

    /// 9255 (F92): the default of `U` is a pointer to a parameter (`&'static T`), for an impl that
    /// gives `dyn RelTr + Send` for `T` and leaves `U` out. The Referrer's crate completes it
    /// (`Referrer::complete_args()`) and writes it into the signature: `&'static dyn RelTr + Send`
    /// is "ambiguous `+` in a type"; it is `&'static (dyn RelTr + Send)` now.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait Ptr9255<T: ?Sized + 'static, U = &'static T> {
        fn f(&self, x: Wrap<u8>, u: U) -> u32;
    }

    impl<T: ?Sized + 'static> Ptr9255<T> for Inner {
        fn f(&self, x: Wrap<u8>, u: &'static T) -> u32 {
            let _ = (x, u);
            9
        }
    }

    /// A trait object whose lifetime bound defaults to the lifetime of the path it is an argument
    /// of (`Ref<'a, T: 'a>`), so it must not be leaked alone (it would be `dyn RelTr + 'static`):
    /// the path is leaked as a whole if the trait object has to be (it names a relative trait),
    /// and what is inside it is leaked otherwise (the copy keeps the trait object where it is).
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::s,
    )]
    pub trait PathDyn<'a> {
        fn path(&self, x: ::core::cell::Ref<'a, dyn RelTr>) -> u32;
        fn paren(&self, x: ::core::cell::Ref<'a, (dyn RelTr)>) -> u32;
        /// With the bound written, only the trait object is leaked.
        fn bound(&self, x: ::core::cell::Ref<'a, dyn RelTr + 'a>) -> u32;
        /// Not the argument of the path, so it defaults to `'static`.
        fn boxed(&self, x: ::core::cell::Ref<'a, ::std::boxed::Box<dyn RelTr>>) -> u32;
        /// Nothing of the trait object itself is relative: only `RelImpl` is leaked.
        fn inside(&self, x: ::core::cell::Ref<'a, dyn ::core::ops::Deref<Target = RelImpl>>)
            -> u32;
    }

    impl<'a> PathDyn<'a> for Inner {
        fn path(&self, x: ::core::cell::Ref<'a, dyn RelTr>) -> u32 {
            x.rel() + 1
        }
        fn paren(&self, x: ::core::cell::Ref<'a, (dyn RelTr)>) -> u32 {
            x.rel() + 2
        }
        fn bound(&self, x: ::core::cell::Ref<'a, dyn RelTr + 'a>) -> u32 {
            x.rel() + 3
        }
        fn boxed(&self, x: ::core::cell::Ref<'a, ::std::boxed::Box<dyn RelTr>>) -> u32 {
            x.rel() + 4
        }
        fn inside(
            &self,
            x: ::core::cell::Ref<'a, dyn ::core::ops::Deref<Target = RelImpl>>,
        ) -> u32 {
            ::core::ops::Deref::deref(&*x).rel() + 5
        }
    }

    // The leaked types of `PathDyn`, checked when this crate is compiled.
    type_leak_test_macro::check_leak! {
        {
            ::core::cell::Ref<'a, dyn RelTr>,
            ::core::cell::Ref<'a, (dyn RelTr)>,
            dyn RelTr + 'a,
            RelImpl,
            ::std::boxed::Box<dyn RelTr>
        }
        { }
        trait PathDynLeaks<'a> {
            fn path(&self, x: ::core::cell::Ref<'a, dyn RelTr>) -> u32;
            fn paren(&self, x: ::core::cell::Ref<'a, (dyn RelTr)>) -> u32;
            fn bound(&self, x: ::core::cell::Ref<'a, dyn RelTr + 'a>) -> u32;
            fn boxed(&self, x: ::core::cell::Ref<'a, ::std::boxed::Box<dyn RelTr>>) -> u32;
            fn inside(&self, x: ::core::cell::Ref<'a, dyn ::core::ops::Deref<Target = RelImpl>>)
                -> u32;
        }
    }

    pub const SIZE: usize = 4;
    /// A const which is not named in `SCREAMING_SNAKE_CASE`: there is no naming convention to tell
    /// it from a type.
    #[allow(non_upper_case_globals)]
    pub const Len: usize = 5;

    pub struct Big(pub [u8; 3]);

    /// A bare identifier as an argument, which is a const here (which syn parses as a type), and
    /// types in expressions, which cannot be leaked alone: the types around them are leaked as a
    /// whole.
    macro_rules! define_const_traits {
        () => {
            #[leak(
                                                                helper = crate::__macro,
                                                                repeater = crate::Repeater,
                                                                module = crate::s,
                                                            )]
            pub trait ConstArg {
                fn bare(&self) -> $crate::m_portable::CW<SIZE>;
                /// Named like a type.
                fn bare_mixed_case(&self) -> $crate::m_portable::CW<Len>;
            }

            #[leak(
                                                                helper = crate::__macro,
                                                                repeater = crate::Repeater,
                                                                module = crate::s,
                                                            )]
            pub trait ExprTypes {
                /// A type in an array length.
                fn expr_array(&self) -> Option<[u8; ::core::mem::size_of::<Big>()]>;
                /// A type in a const argument.
                fn expr_arg(&self) -> $crate::m_portable::CW<{ ::core::mem::size_of::<Big>() }>;
            }
        };
    }

    define_const_traits!();

    impl ConstArg for Inner {
        fn bare(&self) -> crate::m_portable::CW<SIZE> {
            crate::m_portable::CW
        }
        fn bare_mixed_case(&self) -> crate::m_portable::CW<Len> {
            crate::m_portable::CW
        }
    }

    impl ExprTypes for Inner {
        fn expr_array(&self) -> Option<[u8; ::core::mem::size_of::<Big>()]> {
            Some([1, 2, 3])
        }
        fn expr_arg(&self) -> crate::m_portable::CW<{ ::core::mem::size_of::<Big>() }> {
            crate::m_portable::CW
        }
    }
}

/// Items reached through `$crate`, which are portable (resolved from the Referrer's crate).
pub mod m_portable {
    pub struct Portable;
    pub struct Wrap<T>(pub T);
    pub trait PortTr {}
    impl PortTr for Portable {}
    pub const LEN: usize = 2;
    pub type Idx = usize;

    pub struct CW<const N: usize>;
    impl<const N: usize> CW<N> {
        pub fn n(&self) -> usize {
            N
        }
    }
}

/// Exact results of the Leaker for paths starting with `$crate`. They are checked when this
/// crate is compiled: `check_leak!` expands to a `compile_error!` on a mismatch. The `$crate`
/// tokens are real, since they come from a `macro_rules!` expansion.
///
/// (`$crate::m::..` below stands for any item reached through the Leaker's crate; the items
/// are not resolved by the checks.)
macro_rules! check_dollar_crate {
    () => {
        use type_leak_test_macro::check_leak;

        // Types, generic arguments (still analyzed), bounds, supertraits and values.
        check_leak! {
            { }
            { }
            trait T1 { fn f(&self) -> $crate::m::Portable; }
        }
        // A generic argument which is relative is leaked (and the wrapper is rebuilt around it), as it
        // is for `::core::option::Option<(Rel,)>`. (A bare `Rel` as the argument may be a const, so
        // the wrapper is leaked as a whole instead.)
        check_leak! {
            { Rel }
            { }
            trait T2 { fn g(&self) -> $crate::m::Wrap<(Rel,)>; }
        }
        check_leak! {
            { $crate::m::Wrap<Rel> }
            { }
            trait T2b { fn g(&self) -> $crate::m::Wrap<Rel>; }
        }
        check_leak! {
            { }
            { }
            trait T3<T: $crate::m::PortTr>: $crate::m::PortTr {
                fn h<U: $crate::m::PortTr>(&self, u: U) -> T;
            }
        }
        check_leak! {
            { }
            { }
            trait T4 { fn a(&self) -> [u8; $crate::m::LEN]; }
        }
        check_leak! {
            { }
            { }
            trait T5<const N: $crate::m::Idx> { fn a(&self) -> [u8; N]; }
        }
        check_leak! {
            { }
            { }
            struct S1<const N: $crate::m::Idx>([u8; N], $crate::m::Portable);
        }

        // `$crate` paths are portable, unlike the other absolute paths.
        check_leak! {
            { }
            { }
            trait N1 { fn f(&self) -> $crate::m::Portable; }
        }
        check_leak! {
            { Rel }
            { }
            trait N2 { fn g(&self) -> $crate::m::Wrap<(Rel,)>; }
        }
        check_leak! {
            { }
            { }
            trait N3<T: $crate::m::PortTr>: $crate::m::PortTr {}
        }
        check_leak! {
            { }
            { }
            trait N4<const N: $crate::m::Idx> { fn a(&self) -> [u8; $crate::m::LEN]; }
        }
        // An absolute path of an external crate is an entry, unless it is allowed.
        check_leak! {
            { }
            { allow = ::foo }
            trait E1 { fn f(&self) -> ::foo::X; }
        }
        check_leak! {
            { ::foo::X }
            { }
            trait E2 { fn f(&self) -> ::foo::X; }
        }
        // A trait bound is copied as it is, which is not an error.
        check_leak! {
            { }
            { }
            trait E3<T: ::foo::Tr> {}
        }

        check_leak! {
            { Rel }
            { }
            trait C1 { fn g(&self) -> ::core::option::Option<(Rel,)>; }
        }
        check_leak! {
            { ::core::option::Option<Rel> }
            { }
            trait C2 { fn g(&self) -> ::core::option::Option<Rel>; }
        }
        // A relative path next to it is still an error.
        check_leak! {
            { error: "`RelTrait` is a trait path, and a Repeater carries types only" }
            { }
            trait R1<T: RelTrait> { fn f(&self) -> $crate::m::Portable; }
        }
    };
}

mod dollar_crate_checks {
    check_dollar_crate!();
}

/// The crate which the types below name and the Referrer's crate does not depend on.
#[doc(hidden)]
pub use type_leak_test_ext as __ext;

/// Types of a crate which the Referrer's crate has no dependency on (`::type_leak_test_ext::Ext<..>`):
/// the Leaker makes entries of them, which the copy replaces with the Repeater's projections, so
/// that it does not name the crate; with a Leaker that allows the crate (`ExtDepAllowed`) they are no
/// entries, and the copy is no use in a crate without the dependency (`NoDependency` in
/// `tests/crates/referrer`).
pub mod x {
    use type_leak_test_macro::leak;

    pub use crate::m::Inner;

    pub struct RelX(pub u32);

    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::x,
    )]
    pub trait ExtDep {
        /// An external type with a relative one in it: one entry, which the copy replaces whole.
        fn wrapped(&self) -> ::type_leak_test_ext::Ext<(RelX,)>;
        /// An external type without any relative one: an entry too.
        fn plain(&self, x: ::type_leak_test_ext::Ext<u8>) -> u8;
    }

    /// The same for a Leaker that allows the crate: its types are no entries, so the copy names
    /// the crate (and the relative type in it is replaced).
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::x,
        allow = ::type_leak_test_ext,
    )]
    pub trait ExtDepAllowed {
        fn wrapped(&self) -> ::type_leak_test_ext::Ext<(RelX,)>;
        fn plain(&self, x: ::type_leak_test_ext::Ext<u8>) -> u8;
    }

    impl ExtDepAllowed for Inner {
        fn wrapped(&self) -> ::type_leak_test_ext::Ext<(RelX,)> {
            ::type_leak_test_ext::Ext((RelX(21),))
        }
        fn plain(&self, x: ::type_leak_test_ext::Ext<u8>) -> u8 {
            x.0 + 1
        }
    }

    impl ExtDep for Inner {
        fn wrapped(&self) -> ::type_leak_test_ext::Ext<(RelX,)> {
            ::type_leak_test_ext::Ext((RelX(21),))
        }
        fn plain(&self, x: ::type_leak_test_ext::Ext<u8>) -> u8 {
            x.0 + 1
        }
    }
}

/// Fragments of impls, analyzed with the scope API: `scope_leak!` is the shape of `coinduction`
/// (`Leaker::enter_impl(..)` with `visit_path_arguments()`, no `Self` in the entries) and, with `Self`
/// in an argument, of `newer-type` (the impl of an entry that names it is for the self type).
pub mod scoped {
    use core::marker::PhantomData;
    use type_leak_test_macro::{scope_errors, scope_leak};

    pub struct Rel<T>(pub T);
    pub struct Rel2;
    pub struct Rel3;
    pub struct Wrap<T: ?Sized>(pub PhantomData<T>);
    pub struct Holder<T, U>(pub T, pub U);

    pub trait Tr<A, B> {}

    // The impls of the Leaker's crate, which the rewritten types of the Referrer's crate must find.
    impl<'a, T: ::core::clone::Clone> Tr<Rel<T>, &'a Rel2> for Holder<T, Rel3> {}
    impl<T: ::core::clone::Clone> Tr<Wrap<Holder<T, u8>>, Rel<T>> for Holder<T, u8> {}
    impl Tr<Rel2, Rel3> for Holder<Rel2, Rel3> {}

    // `coinduction`: the trait and the self type are resolved by name, so only their arguments are
    // leaked. Three required entries: `Rel3` (no generics, so its impl for `()` is
    // plain), `Rel<T>` and `&'a Rel2`.
    scope_leak! {
        id = 7001, marker = M7001,
        impl<'a, T: ::core::clone::Clone> crate::scoped::Tr<Rel<T>, &'a Rel2>
            for crate::scoped::Holder<T, Rel3> {}
    }

    // `newer-type`: `Self` is the self type, and `Wrap<Self>` is an entry of it (the Repeater's impl
    // is for the self type), next to `Rel<T>`, whose impl is for `()`: the copy writes the
    // self type as the host of the first and `()` for the other.
    scope_leak! {
        id = 7002, marker = M7002,
        impl<T: ::core::clone::Clone> crate::scoped::Tr<Wrap<Self>, Rel<T>>
            for crate::scoped::Holder<T, u8> {}
    }

    // Only entries which need no generics: the plain case.
    scope_leak! {
        id = 7003, marker = M7003,
        impl crate::scoped::Tr<Rel2, Rel3> for crate::scoped::Holder<Rel2, Rel3> {}
    }

    // An absolute path of another crate is an entry: the macro emits its impl (the report says
    // `entries=1 impls=1`), and the copy replaces it, so that the Referrer's crate needs no
    // dependency on the crate of the type.
    scope_leak! {
        id = 7004, marker = M7004,
        impl crate::scoped::Tr<::type_leak_test_ext::Ext<u8>, u8> for crate::scoped::Holder<u8, u8> {}
    }

    // The same next to a type that depends on the context: two entries and two impls.
    impl Tr<::type_leak_test_ext::Ext<u8>, Rel<u8>> for Holder<u8, u8> {}
    scope_leak! {
        id = 7005, marker = M7005,
        impl crate::scoped::Tr<::type_leak_test_ext::Ext<u8>, Rel<u8>> for crate::scoped::Holder<u8, u8> {}
    }

    // With a Leaker that allows the absolute paths (`external = true`), the type of the other crate
    // is no entry: only `Rel<u8>` gets an impl, and the copy writes the other as it is.
    scope_leak! {
        id = 7007, marker = M7007, external = true,
        impl crate::scoped::Tr<::type_leak_test_ext::Ext<u8>, Rel<u8>> for crate::scoped::Holder<u8, u8> {}
    }

    // A where predicate on a type that is not a parameter belongs to the generics it names: it is in
    // the context of `Cl<T>`, and the Repeater's impl has it in its where clause (`Cl<T>` is
    // well-formed only with it).
    pub struct Cl<T>(pub T)
    where
        ::std::vec::Vec<T>: ::core::clone::Clone;
    impl<T> Tr<Cl<T>, u8> for Holder<T, u8> where ::std::vec::Vec<T>: ::core::clone::Clone {}
    scope_leak! {
        id = 7006, marker = M7006,
        impl<T> crate::scoped::Tr<Cl<T>, u8> for crate::scoped::Holder<T, u8>
        where ::std::vec::Vec<T>: ::core::clone::Clone {}
    }

    // The errors of the analysis (`Vec<ErrorItem>`), reported through a macro:
    // several offending paths (a lifetime that is elided in a path), each with its span and notes.
    scope_errors! {
        name = SCOPE_ERRORS_MULTI,
        impl<T> crate::scoped::Tr<One<'_>, Two<'_, T>> for crate::scoped::Holder<Three<'_>, u8> {}
    }
    // `Self` has no meaning in generics: rustc reports it, so the type around a mention is no
    // error, unless something else keeps it from being leaked (`'_`).
    scope_errors! {
        name = SCOPE_ERRORS_SELF_WITHOUT_MEANING, scope = generics,
        impl crate::scoped::Tr<Wrap<'_, Self>, Rel<Self::Item>> for crate::scoped::Holder<u8, u8> {}
    }
}

/// Items of every kind, analyzed by the matching `intern_*` (`#[prop_leak]`, see
/// `tests/crates/macro/prop.rs`): the Referrer's crate invokes `__tl_prop_<id>!` for each and gets
/// a copy, whose every type position it compares with a witness of this crate, and
/// `__tl_report_<id>!` says what the Leaker found (tests/crates/referrer/tests/cross_crate.rs).
pub mod kinds {
    use core::marker::PhantomData;
    use type_leak_test_macro::{prop_leak, prop_leak_accept, prop_leak_result};

    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Rel(pub u8);

    pub struct Wrap<T: ?Sized>(pub PhantomData<T>);
    impl<T: ?Sized> Clone for Wrap<T> {
        fn clone(&self) -> Self {
            *self
        }
    }
    impl<T: ?Sized> Copy for Wrap<T> {}
    impl<T: ?Sized> Default for Wrap<T> {
        fn default() -> Self {
            Wrap(PhantomData)
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Pair<A, B>(pub A, pub B);

    pub struct Lt<'a, T>(pub &'a T);

    /// A pair whose first type is behind a pointer, so that `Link<Self, T>` is no recursive type.
    #[derive(Debug)]
    pub struct Link<A: ?Sized, B>(pub PhantomData<*const A>, pub B);

    /// A const, and a path that takes one as an argument: `CW<A, LEN>` holds a bare identifier
    /// that is a const (which `syn` parses as a type), so the path is leaked as a whole.
    pub const LEN: usize = 3;

    pub struct CW<A: ?Sized, const N: usize>(pub PhantomData<A>);

    pub trait Sink<A: ?Sized> {}

    /// A type alias that hides a projection (F26), a struct of the same shape, a trait whose
    /// supertrait fixes an `Item` (F25), and one with an associated type of its own.
    pub type WIt<T> = <T as Iterator>::Item;
    pub struct WFoo<T>(pub PhantomData<T>);
    pub trait WIter: Iterator<Item = u8> {}
    pub trait Cont {
        type Out;
    }

    pub trait Mark<A> {
        type Out;
        fn mark(&self, a: A) -> Self::Out;
    }

    // Structs.

    /// `Self` (the type) is an entry of it, as are `Rel`, `Wrap<T>`, `Pair<Rel, T>` and `&'a Rel`.
    #[prop_leak(id = 9001, prelude = true)]
    pub struct Node<'a, T: 'a> {
        pub rel: Rel,
        pub wrapped: Wrap<T>,
        pub pair: Pair<Rel, T>,
        pub borrowed: &'a Rel,
        pub next: Option<Box<Wrap<Self>>>,
    }

    /// A struct that does not name `Self`.
    #[prop_leak(id = 9002)]
    pub struct Plain<T> {
        pub rel: Rel,
        pub wrapped: Wrap<T>,
        pub pair: Pair<T, Rel>,
    }

    /// An optional entry (a type of another crate), which a strict Referrer replaces. The crate
    /// is not a dependency of the Referrer's crate.
    #[prop_leak(id = 9004)]
    pub struct Holds {
        pub wrapped: ::type_leak_test_ext::Ext<(Rel,)>,
        pub plain: ::type_leak_test_ext::Ext<u8>,
        pub rel: Rel,
    }

    /// The where clause of a type that is not a parameter (`Vec<T>: Clone`) is in the context of the
    /// entry `Cl<T>`, and in the where clause of the Repeater's impl.
    pub struct Cl<T>(pub T)
    where
        ::std::vec::Vec<T>: ::core::clone::Clone;

    /// F71: `Vec<T>` of `::std` is a type of another crate in the predicate that the context of
    /// `Cl<T>` carries, and the predicate does not hold without itself (`T` is not `Clone`). It is no
    /// entry: the copy writes it as it is, and the Repeater's impl of `Cl<T>` holds. Replaced, the copy
    /// was E0277 (`required for `u32` to implement `Repeater<(T,), ..>``).
    #[prop_leak(id = 9005)]
    pub struct Needs<T>
    where
        ::std::vec::Vec<T>: ::core::clone::Clone,
    {
        pub cl: Cl<T>,
    }

    // Enums.

    #[prop_leak(id = 9011)]
    pub enum Choice<T> {
        Rel(Rel),
        Wrapped(Wrap<T>),
        Pair { pair: Pair<Rel, T>, flag: bool },
        Me(Wrap<Self>),
        Nothing,
    }

    #[prop_leak(id = 9012)]
    pub enum Borrow<'a, T: 'a> {
        Lt(Lt<'a, T>),
        Rel(Rel),
    }

    // Unions.

    #[prop_leak(id = 9021)]
    pub union Bits<T: ::core::marker::Copy> {
        pub rel: Rel,
        pub wrapped: Wrap<T>,
        pub pair: Pair<Rel, Rel>,
    }

    #[prop_leak(id = 9022)]
    pub union BitsSelf {
        pub rel: Rel,
        pub me: Wrap<Self>,
    }

    // Impls.

    pub struct Holder<T>(pub T);

    /// An inherent impl: `Self` is `Holder<T>`.
    #[prop_leak(id = 9031)]
    impl<T> Holder<T> {
        pub fn rel(&self) -> Rel {
            Rel(1)
        }
        pub fn wrapped(&self) -> Wrap<T> {
            Wrap(PhantomData)
        }
        pub fn me(&self) -> Wrap<Self> {
            Wrap(PhantomData)
        }
        pub fn pair(&self, p: Pair<Rel, T>) -> Pair<T, Rel> {
            Pair(p.1, p.0)
        }
    }

    /// An impl of a trait: the trait is `::type_leak_test_leaker::kinds::Mark`, an absolute path (its arguments must
    /// be too, as a bound is copied as written), and the associated type and the method are leaked.
    #[prop_leak(id = 9032)]
    impl<T> ::type_leak_test_leaker::kinds::Mark<u8> for Holder<T> {
        type Out = Pair<Rel, Wrap<T>>;
        fn mark(&self, a: u8) -> Pair<Rel, Wrap<T>> {
            Pair(Rel(a), Wrap(PhantomData))
        }
    }

    /// A relative argument of the trait is leaked too (the trait itself is resolved by name).
    #[prop_leak(id = 9034)]
    impl<T> ::type_leak_test_leaker::kinds::Mark<Rel> for Holder<Wrap<T>> {
        type Out = Rel;
        fn mark(&self, a: Rel) -> Rel {
            a
        }
    }

    /// An inherent impl that does not name `Self`.
    #[prop_leak(id = 9033)]
    impl<T> Holder<Wrap<T>> {
        pub fn inner(&self) -> Rel {
            Rel(3)
        }
    }

    // Traits.

    /// A trait that does not name `Self` (`sumtype`'s way).
    #[prop_leak(id = 9051)]
    pub trait NoSelf {
        fn wrapped(&self) -> Wrap<Rel>;
        fn pair<T>(&self, x: Pair<T, Rel>) -> Rel;
    }

    /// A trait which is implemented for an unsized type in the Referrer's crate (`dyn_host`): the
    /// Repeater's impls of the entries that name `Self` must declare `__S: ?Sized`.
    #[prop_leak(id = 9053)]
    pub trait Unsized {
        fn me(&self) -> Wrap<Self>;
        fn borrowed<'a>(&'a self, x: &'a Self) -> Wrap<&'a Self>;
        fn rel(&self) -> Rel;
        fn pair(&self, x: Pair<Rel, Wrap<Self>>) -> Rel;
    }

    // A bare identifier that is a const (`LEN`).

    /// `Self` is allowed: the path that holds the const is an entry as a whole (`CW<[Self], LEN>`),
    /// so the const is never read as a type, whatever the path holds beside it.
    #[prop_leak(id = 9081)]
    pub struct ConstSelf {
        pub me: ::type_leak_test_leaker::kinds::CW<[Self], LEN>,
        pub rel: ::type_leak_test_leaker::kinds::CW<Rel, LEN>,
    }

    /// A trait: `Self` is the implementor, and `CW<Self, LEN>` is an entry for its implementors.
    #[prop_leak(id = 9083)]
    pub trait ConstTrait {
        fn me(&self) -> ::type_leak_test_leaker::kinds::CW<Self, LEN>;
        fn rel(&self, x: ::type_leak_test_leaker::kinds::CW<Rel, LEN>) -> Rel;
    }

    /// A bare identifier that is a type, where the path that holds it cannot be leaked (an elided
    /// lifetime, `impl Trait`, a trait object under an elided reference, a trait bound): it is
    /// leaked alone as a type, which works for a type.
    #[prop_leak(id = 9084)]
    pub trait SoftIdent {
        fn by_dyn(&self, x: &dyn ::type_leak_test_leaker::kinds::Sink<Rel>);
        fn by_impl(&self, x: impl ::type_leak_test_leaker::kinds::Sink<Rel>);
        fn by_elided(&self, x: &u8) -> ::type_leak_test_leaker::kinds::Lt<'_, Rel>;
        fn by_bound<T: ::type_leak_test_leaker::kinds::Sink<Rel>>(&self, x: T);
    }

    // Nested items (`scope = "nested"`: `View::visit_item()` in `enter_generics()` with no
    // generics). The item has a `Self` of its own, and the types that name it
    // are relative (`Wrap<Self>`), so the Repeater's impl of such an entry is for the item itself,
    // here. The copy cannot name that type as `Self`: the visitor writes `Self`, and the test macro
    // gives the Leaker's type for it to `Visitor::with_nested_self()` (`nested_self()` in `prop.rs`).

    /// A struct that names its own `Self` in relative types, next to ones that do not.
    #[prop_leak(id = 9061, scope = "nested")]
    pub struct Links<T> {
        pub rel: Rel,
        pub wrapped: Wrap<T>,
        pub me: Wrap<Self>,
        pub pair: Pair<Rel, Wrap<Self>>,
        pub next: Option<Box<Wrap<Self>>>,
    }

    /// An enum, with `Self` in the generics of a variant that a bound names too.
    #[prop_leak(id = 9062, scope = "nested")]
    pub enum Step<T> {
        Rel(Rel),
        Wrapped(Wrap<T>),
        Me(Wrap<Self>),
        Pair { pair: Pair<Wrap<Self>, T> },
        Nothing,
    }

    /// A trait: `Self` is the implementor, and the Referrer's crate implements the trait for a host.
    #[prop_leak(id = 9063, scope = "nested")]
    pub trait Walk<T> {
        fn me(&self) -> Wrap<Self>;
        fn rel(&self, x: Pair<Rel, T>) -> Wrap<T>;
        fn pair(&self, x: Pair<Rel, Wrap<Self>>) -> Rel;
    }

    // Items nested in a module whose generics have a bound that names their own `Self` (`T:
    // AsRef<Self>`), and whose fields use the generic (`Wrap<T>`, which does not name `Self`). The
    // copy declares a type of its own, which has the bound for itself, so the Repeater's impl of
    // the entry is for any type that the bound holds for, and the visitor writes the copy's own
    // type, `Self` (`SelfRequirement::Any`).

    /// The bound is on the parameter.
    #[prop_leak(id = 9111, scope = "nested", prelude = true)]
    pub struct Owned<T: AsRef<Self>> {
        pub rel: Rel,
        pub wrapped: Wrap<T>,
        pub pair: Pair<Rel, T>,
    }

    /// The bound is a where predicate, and names `Self` among other types.
    #[prop_leak(id = 9112, scope = "nested")]
    pub struct Tagged<T>(pub Wrap<T>, pub u8)
    where
        T: ::core::convert::AsRef<(Self, u8)>;

    /// The report of the property test: an enum with a lifetime, a const parameter with a default,
    /// and a bound that names `Self` twice and a relative type (`Lt<'a, Rel>`).
    #[prop_leak(id = 9113, scope = "nested")]
    pub enum Reported<'a, T: ::core::marker::Send + 'a, const V: usize = 3>
    where
        T: ::core::convert::AsRef<::std::collections::BTreeMap<(Self, Self), self::Lt<'a, Rel>>>,
    {
        V0(&'a super::base::B2<T, ::core::result::Result<u32, u16>>),
        V1,
    }

    /// A union.
    #[prop_leak(id = 9114, scope = "nested")]
    pub union Overlaid<T: ::core::marker::Copy + ::core::convert::AsRef<Self>> {
        pub wrapped: Wrap<T>,
        pub rel: Rel,
    }

    /// A type that names `Self` and has a generic with a bound that names it: it is for the
    /// Leaker's type, which the bound does not hold for in the copy. The Leaker rejects it (the
    /// macro expands to nothing); `Wrap<T>`, which does not name `Self`, is the supported case.
    #[prop_leak(id = 9115, scope = "nested", prelude = true)]
    pub struct Both<T: AsRef<Self>> {
        pub me: Wrap<Self>,
        pub wrapped: Wrap<T>,
    }

    /// The entry is in a bound of another generic (`U: Into<Wrap<T>>`), where the copy's `Self` is
    /// the type being declared.
    #[prop_leak(id = 9116, scope = "nested", prelude = true)]
    pub struct Chain<T: AsRef<Self>, U: Into<Wrap<T>>>(pub T, pub U);

    /// The entry is in a where predicate.
    #[prop_leak(id = 9117, scope = "nested", prelude = true)]
    pub struct InPredicate<T: AsRef<Self>>(pub T)
    where
        Wrap<T>: Sized;

    /// The entry has a lifetime, which the bound `T: 'a` keeps.
    #[prop_leak(id = 9118, scope = "nested", prelude = true)]
    pub struct Outlives<'a, T: AsRef<Self> + 'a>(pub &'a Wrap<T>, pub T);

    /// `Self: 'a` is written, so the arguments of the Repeater encode `&'a Self`: the copy's own.
    #[prop_leak(id = 9119, scope = "nested", prelude = true)]
    pub struct SelfOutlived<'a, T: AsRef<Self>>(pub &'a Wrap<T>, pub T)
    where
        Self: 'a;

    /// A predicate on `Self` alone is in the context of the entry too.
    #[prop_leak(id = 9120, scope = "nested", prelude = true)]
    pub struct SelfSized<T: AsRef<Self>>(pub Wrap<T>, pub T)
    where
        Self: Sized;

    // The entry for any type is the last field of a struct, or a field of an enum. The Repeater's
    // impl is `?Sized` where the bounds do not need `Self: Sized`: with `Sized`, rustc before 1.70
    // cannot prove that the copy is `Sized` (E0275, `Last<T>: Sized` needs the impl, which needs
    // the type to be `Sized`), which shows on those toolchains only.

    /// The bound is `AsRef<Self>`: the impl is `?Sized`, the entry is the last field.
    #[prop_leak(id = 9125, scope = "nested")]
    pub struct Last<T: ::core::convert::AsRef<Self>> {
        pub rel: Rel,
        pub wrapped: Wrap<T>,
    }

    /// An enum: its variants are checked as fields (on rustc 1.56 too).
    #[prop_leak(id = 9126, scope = "nested")]
    pub enum Alternative<T: ::core::convert::AsRef<Self>> {
        Plain(u8),
        Wrapped(Wrap<T>),
    }

    /// `Self` is behind a `Box`, and the argument of `Borrow`: still `?Sized`.
    #[prop_leak(id = 9127, scope = "nested")]
    pub struct Pointed<
        T: ::core::convert::AsRef<::std::boxed::Box<Self>> + ::core::borrow::Borrow<Self>,
    >(pub u8, pub Wrap<T>);

    /// `Self` in a tuple: the impl keeps `Sized` (the tuple needs it), the entry is not the last
    /// field.
    #[prop_leak(id = 9128, scope = "nested")]
    pub struct Tupled<T: ::core::convert::AsRef<(Self, u8)>> {
        pub wrapped: Wrap<T>,
        pub tag: u8,
    }

    // Items nested in a module that name their own `Self` in an absolute type of a crate that both
    // crates have (`::type_leak_test_leaker`, `::std`). Such a type is no entry: it is copied as
    // written, and `Self` in it is the copy's own type, also for a Referrer that replaces the
    // entries. The relative types beside it are entries.

    /// A bound that names `Self`, an absolute type that names it too, and a relative type that uses
    /// the generic (`Wrap<T>`, for any type that the bound holds for).
    #[prop_leak(id = 9121, scope = "nested", prelude = true)]
    pub struct Pathed<T: AsRef<Self>> {
        pub path: ::type_leak_test_leaker::kinds::Pair<::core::marker::PhantomData<Self>, T>,
        pub wrapped: Wrap<T>,
        pub rel: Rel,
    }

    /// A recursive type: `Self` in a box.
    #[prop_leak(id = 9122, scope = "nested", prelude = true)]
    pub struct List {
        pub next: Option<::std::boxed::Box<Self>>,
        pub rel: Rel,
    }

    /// An enum with `Self` in a box in a vector, and in a pair next to a relative type.
    #[prop_leak(id = 9124, scope = "nested", prelude = true)]
    pub enum Tree<T> {
        Leaf(Rel),
        Branch(Vec<::std::boxed::Box<Self>>),
        Tagged(::type_leak_test_leaker::kinds::Pair<::core::marker::PhantomData<Self>, Wrap<T>>),
    }

    // Traits nested in a module whose generic has a bound that names their own `Self` (`T:
    // AsRef<Self>`), and whose parameter defaults use it (`U = Defd<T>`). The default does not name
    // `Self`, so it is analyzed alone, as that of a trait that a scope enters: its entry is for any
    // type that the bound holds for, and the Visitor writes it with the ordinary closure, which
    // picks the host (it would keep the default as written, `Defd<T>`, which the Referrer's crate
    // cannot resolve, if it were not an entry). A parameter default exists only in a declaration,
    // so the Referrer's crate declares the copy (`redeclare`), and checks that its defaults are
    // the types of the original.

    /// Types that the Referrer's crate does not import: a default that it keeps as written does not
    /// resolve there (E0412).
    pub struct Defd<T: ?Sized>(pub PhantomData<T>);
    pub struct Defd2<A, B>(pub A, pub B);

    /// The impls of the entries that do not name `Self` (`Rel`, `Defd2<Rel, u8>`, `Defd<V>`) are
    /// for `()`, and those that do (`Wrap<Self>`) are for the implementor. The default `Defd<T>`
    /// is one of the first.
    #[prop_leak(id = 9209, scope = "nested", prelude = true, redeclare = true)]
    pub trait BlanketMix<T, U = Defd<T>> {
        fn plain(&self) -> Rel;
        fn plain_pair(&self) -> Defd2<Rel, u8>;
        fn own(&self) -> Wrap<Self>;
        fn generic<V>(&self, v: V) -> Defd<V>;
    }

    /// A type of this crate that a test uses as a host (`marker = ..` of the attribute chose the
    /// self type of the impls once, and is no longer read).
    pub struct Marker9210;

    /// The impls of the entries that name no `Self`, nor do their generics, are for `()`: the
    /// host of their paths is `()`. One entry needs `Self` here, though no type of the trait names
    /// it: the trait is the item itself (not nested in a module), so its default `Defd<T>` does not
    /// name `Self` while the bound of `T` does (`Context::self_ty` is `None`), and that entry is
    /// for the implementor of the trait, which is the host in the copy. A host other than the
    /// trait's would bound `T: AsRef<Marker9210>`, which the types that the Referrer's crate uses
    /// for `T` do not satisfy (`impl MarkerDefaultCopy<Owner9210> for Host9210`, E0277).
    #[prop_leak(
        id = 9210,
        prelude = true,
        redeclare = true,
        marker = "::type_leak_test_leaker::kinds::Marker9210"
    )]
    pub trait MarkerDefault<T: AsRef<Self>, U = Defd<T>> {
        fn get(&self, t: T, u: U);
        fn plain(&self) -> Rel;
    }

    /// One default, written for the host: `T: AsRef<Host>` holds for the types that it is used with.
    #[prop_leak(id = 9131, scope = "nested", prelude = true, redeclare = true)]
    pub trait SelfDefault<T: AsRef<Self>, U = Defd<T>> {
        fn get(&self, t: T, u: U);
    }

    /// Two defaults (the second has an entry of its own, `Defd2<Rel, T>`), for a Referrer that
    /// replaces the optional entries. (A method of the copy cannot name an entry: the declaration
    /// has `T: AsRef<Self>`, and the path through the host needs `T: AsRef<Host>`.)
    #[prop_leak(id = 9132, scope = "nested", prelude = true, redeclare = true)]
    pub trait SelfDefaults<T: AsRef<Self>, U = Defd<T>, V = Defd2<Rel, T>> {
        fn get(&self, t: T, u: U, v: V);
    }

    // Items nested in a module whose generics have a bound that names their own `Self` (`T:
    // AsRef<Self>`), and whose parameter defaults use the generic (`U = Defd<T>`, a type that the
    // Referrer's crate does not import). The copy cannot write `Self` in a default (E0735), so the
    // entry in a default is analyzed without `Self` and without the bounds that name it: the
    // Repeater's impl is for `()`, with the other bounds (`T: Clone`), and the copy writes an
    // ordinary default through it. rustc checks a default that uses a generic where it is used, so
    // the default is the type of the original there.

    /// The bound names `Self` next to one that does not (`Clone`, which stays in the impl).
    #[prop_leak(id = 9151, scope = "nested", prelude = true)]
    pub struct SelfBoundDefault<T: Clone + AsRef<Self>, U = Defd<T>>(pub T, pub U);

    /// An enum, the bound in a where predicate.
    #[prop_leak(id = 9152, scope = "nested", prelude = true)]
    pub enum SelfBoundDefaultEnum<T, U = Defd<T>>
    where
        T: Clone + AsRef<Self>,
    {
        Plain(T),
        Defaulted(U),
    }

    /// The default and a field have the same type: the default is an entry without `Self`, and the
    /// field one for any type (the copy passes its own).
    #[prop_leak(id = 9153, scope = "nested", prelude = true)]
    pub struct DefaultAndField<T: AsRef<Self>, U = Defd<T>>(pub T, pub U, pub Defd<T>);

    /// Two defaults, the second names the first.
    #[prop_leak(id = 9154, scope = "nested", prelude = true)]
    pub struct TwoDefaults<T: AsRef<Self>, U = Defd<T>, V = Defd2<Rel, U>>(pub T, pub U, pub V);

    // Items nested in a module whose generics have a bound that names their own `Self`, and a type
    // that names it too: an entry for any type that the bound holds for, with `Self` as the
    // implementor in the type too, and the copy passes its own: the field is `Link<MyStruct<T>,
    // T>`, as in the original. The Repeater's impl keeps `Sized` (the leaked type may need it). An
    // entry whose bound is not on `Self` is for the Leaker's type. What the leaked type needs of
    // `Self` is a limitation of the Leaker, with no error.

    /// The bound is on the parameter. The entry is not the last field: rustc before 1.70 cannot
    /// prove that the copy is `Sized` otherwise (E0275).
    #[prop_leak(id = 9161, scope = "nested", prelude = true)]
    pub struct Linked<T: AsRef<Self>> {
        pub link: Link<Self, T>,
        pub rel: Rel,
    }

    /// An enum, with `where Self: Sized` for rustc 1.56, and an entry that does not use the generic.
    #[prop_leak(id = 9162, scope = "nested", prelude = true)]
    pub enum Variant<T: AsRef<Self>>
    where
        Self: Sized,
    {
        Plain(Rel),
        Me(Link<Self, Rel>),
        Held(T),
    }

    /// The bound is a where predicate that names `Self` among other types.
    #[prop_leak(id = 9163, scope = "nested", prelude = true)]
    pub struct Tuple<T>(pub Vec<Link<Self, u8>>, pub T, pub Rel)
    where
        T: AsRef<(Self, u8)>;

    /// No bound names `Self`: there is no risk, and the entry is for the Leaker's type.
    #[prop_leak(id = 9164, scope = "nested", prelude = true)]
    pub struct Unbound<T: Clone> {
        pub link: Link<Self, T>,
        pub rel: Rel,
    }

    // A bound of a generic that names the generic, next to a bound of it that fixes an associated
    // type (F26, F25, F2): the Repeater's impl of an entry that uses the generic leaves it out,
    // and the copy, which has it in its environment as written, proves the impl (rustc cannot
    // normalize `WIt<T>` to `u8` in the environment while it proves the bound of the impl, E0277).

    /// The `Item` is fixed by a bound, and a bound of the generic names it through an alias that
    /// the Leaker cannot tell from a struct.
    #[prop_leak(id = 9171, prelude = true)]
    pub trait AliasItem<T: Iterator<Item = u8>>
    where
        T: Fn(::type_leak_test_leaker::kinds::WIt<T>),
    {
        fn m(&self)
        where
            Wrap<T>: Default;
    }

    /// The same for a strict Referrer, which replaces the alias too: its entry has no cycle.
    #[prop_leak(id = 9172, prelude = true)]
    pub trait AliasItemStrict<T: Iterator<Item = u8>>
    where
        T: Fn(::type_leak_test_leaker::kinds::WIt<T>),
    {
        fn m(&self)
        where
            Wrap<T>: Default;
    }

    /// The projection written (the Leaker rejected it before).
    #[prop_leak(id = 9173, prelude = true)]
    pub trait WrittenItem<T: Iterator<Item = u8>>
    where
        T: Fn(<T as Iterator>::Item),
    {
        fn m(&self)
        where
            Wrap<T>: Default;
    }

    /// A struct instead of the alias: it compiled before, and the Leaker cannot tell.
    #[prop_leak(id = 9174, prelude = true)]
    pub trait StructItem<T: Iterator<Item = u8>>
    where
        T: Fn(::type_leak_test_leaker::kinds::WFoo<T>),
    {
        fn m(&self)
        where
            Wrap<T>: Default;
    }

    /// The `Item` is fixed by a supertrait of a bound (F25), in the where clause of the trait and
    /// in the generics of a method (`Sized` there: with another trait the predicate is F139's).
    #[prop_leak(id = 9175, prelude = true)]
    pub trait SuperItem<T: ::type_leak_test_leaker::kinds::WIter>
    where
        T: Fn(T::Item),
    {
        fn m(&self)
        where
            Wrap<T>: Default;
        fn n<U: ::type_leak_test_leaker::kinds::WIter + Fn(U::Item)>(&self)
        where
            Wrap<(Rel, U)>: Sized;
    }

    /// A trait with an associated type of its own, which the Leaker cannot tell from `WIter`.
    #[prop_leak(id = 9176, prelude = true)]
    pub trait OwnAssoc<T: ::type_leak_test_leaker::kinds::Cont>
    where
        T: Fn(T::Out),
    {
        fn m(&self)
        where
            Wrap<T>: Default;
    }

    /// A struct with the predicates, and a field (`Sized`: with another trait the predicate is
    /// F139's).
    #[prop_leak(id = 9177, prelude = true)]
    pub struct AliasStruct<T: Iterator<Item = u8>>(pub PhantomData<Wrap<T>>)
    where
        T: Fn(::type_leak_test_leaker::kinds::WIt<T>),
        Wrap<T>: Sized;

    /// The bound that names the leaked type is the one that is left out (F2): the entry would be
    /// in a cycle with itself otherwise.
    #[prop_leak(id = 9178, prelude = true)]
    pub struct IntoEntry<T: Iterator<Item = u8> + Into<Wrap<T>>>(pub T);

    /// The impl of F19: `Self` in a bound is the self type, which has the entry `Wrap<I>` (and
    /// `Pair` is allowed, so the self type is no entry as a whole).
    #[prop_leak(
        id = 9179,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::Pair"
    )]
    impl<I: Iterator<Item = u8> + Fn(I::Item), V: AsRef<Self>>
        ::type_leak_test_leaker::kinds::Pair<Wrap<I>, V>
    {
        pub fn m(&self, _a: Wrap<I>) {}
    }

    /// A type that the Leaker knows is declared with the bounds that it keeps whole: the self type
    /// of an impl written out (the entry `Bounded<T>` is well-formed only with `T: Fn(WIt<T>)`), and
    /// `Self` of a struct (the entry `Wrap<Self>`), though the entries that do not name them
    /// (`Wrap<T>`) leave the bound out.
    pub struct Bounded<T: Iterator<Item = u8>>(pub T)
    where
        T: Fn(::type_leak_test_leaker::kinds::WIt<T>);

    #[prop_leak(id = 9182, prelude = true)]
    impl<T: Iterator<Item = u8>> Bounded<T>
    where
        T: Fn(::type_leak_test_leaker::kinds::WIt<T>),
    {
        pub fn m(&self, _x: Wrap<T>, _y: Bounded<T>) {}
    }

    #[prop_leak(id = 9183, prelude = true)]
    pub struct SelfBounded<T: Iterator<Item = u8>>(pub T, pub Wrap<Self>, pub Wrap<T>)
    where
        T: Fn(::type_leak_test_leaker::kinds::WIt<T>);

    /// Control: nothing fixes the `Item`, so the bound stays in the impl of the entry.
    #[prop_leak(id = 9180, prelude = true)]
    pub trait RigidItem<T: Iterator>
    where
        T: Fn(T::Item),
    {
        fn m(&self)
        where
            Wrap<T>: Default;
    }

    /// Control: a bound of another generic that names a fixed `Item` is not left out (the rule is
    /// about the generic that the bound names itself), and the Leaker rejects it.
    #[prop_leak(id = 9181, prelude = true)]
    pub trait OtherGeneric<T: Iterator<Item = u8>, U: Fn(T::Item)> {
        fn m(&self)
        where
            Wrap<U>: Default;
    }

    // `Self: 'x` brought `Self` into the context of an entry that does not name it (F47; since F143
    // it does not): the bound of the method's generic that F26 leaves out stays out, as the entry
    // does not need it. The predicates are of `Sized`: with another trait they are F139's.

    /// `Y: 'x` pulled `Self: 'x` into the context of `Wrap<Y>`.
    #[prop_leak(id = 9200, prelude = true)]
    pub trait SelfOutlives {
        fn m<'x, Y: 'x + Iterator<Item = u8>>(&self)
        where
            Self: 'x,
            Y: Fn(::type_leak_test_leaker::kinds::WIt<Y>) -> u8,
            Wrap<Y>: Sized;
    }

    /// The same for an impl of a trait: `Self` is its self type.
    pub trait SelfOutlivesTr<'a> {
        fn m<'x, Y: 'x + Iterator<Item = u8>>(&'x self) -> u8
        where
            Self: 'x,
            Y: Fn(::type_leak_test_leaker::kinds::WIt<Y>) -> u8,
            ::type_leak_test_leaker::kinds::Wrap<Y>: Sized;
    }

    pub struct SelfOutlivesHost;

    #[prop_leak(id = 9201, prelude = true)]
    impl<'a> ::type_leak_test_leaker::kinds::SelfOutlivesTr<'a>
        for ::type_leak_test_leaker::kinds::SelfOutlivesHost
    {
        fn m<'x, Y: 'x + Iterator<Item = u8>>(&'x self) -> u8
        where
            Self: 'x,
            Y: Fn(::type_leak_test_leaker::kinds::WIt<Y>) -> u8,
            Wrap<Y>: Sized,
        {
            loop {}
        }
    }

    // The scopes of an item that share names, from the findings of a downstream crate
    // (`announce`, tests/findings/downstream_findings.rs): the Repeater's impl of every entry has
    // the generics, bounds and where clause of the scope the entry is written in, and no others.

    /// A type that is well-formed only for `T: Clone`.
    pub struct Cloned<T: Clone>(pub T);

    /// A type with a const parameter.
    pub struct Arr<const N: usize>;

    /// A type whose name a method generic can have too.
    pub struct Local(pub u8);

    pub mod inner {
        /// A type whose name a generic can have too, written with a path.
        pub struct U(pub u8);
    }

    /// Two methods declare the generic `X` with different bounds (the entries `Cloned<X>` and
    /// `Wrap<X>`); a method generic is named like the relative type `Local` (its `Local` is no
    /// entry, the one in the return type of the other method is); a path ends with the name of a
    /// generic of a method (`inner::U` next to `<U>`); and two methods declare `N` as a type and as
    /// a const.
    #[prop_leak(id = 9071, prelude = true)]
    pub trait SameNames {
        fn with_bound<X: Clone>(&self, x: Cloned<X>) -> Cloned<X>;
        fn without_bound<X>(&self, x: Wrap<X>) -> Wrap<X>;
        fn generic_local<Local>(&self, x: Local) -> Local;
        fn type_local(&self) -> Local;
        fn segment<U>(&self, x: Wrap<U>) -> inner::U;
        fn type_n<N>(&self, x: Wrap<N>) -> Wrap<N>;
        fn const_n<const N: usize>(&self, x: Arr<N>) -> Arr<N>;
    }

    /// A bound that names a parameter the entry `Wrap<T>` does not use (`V`).
    #[prop_leak(id = 9072, prelude = true)]
    pub struct ForeignBound<T: Into<V>, V>(pub Wrap<T>, pub V);

    /// The same in a trait: the bound of a method generic names the trait's `T`.
    #[prop_leak(id = 9073, prelude = true)]
    pub trait ForeignBoundTrait<T> {
        fn convert<U: Into<T>>(&self, x: Wrap<U>) -> Wrap<U>;
    }

    /// `T: 'a`, a bound that names a lifetime the entry does not use.
    #[prop_leak(id = 9074, prelude = true)]
    pub struct OutlivesBound<'a, T: 'a>(pub Wrap<T>, pub &'a u8);

    /// A where clause on the parameter that the entry `Cloned<T>` needs.
    #[prop_leak(id = 9075, prelude = true)]
    pub struct WhereBound<T>(pub Cloned<T>)
    where
        T: Clone;

    /// A cyclic bound: the Leaker rejects it.
    #[prop_leak(id = 9076, prelude = true)]
    pub struct CyclicBound<T: From<Wrap<T>>>(pub T);

    /// A `for<'b>` binder whose lifetime only the entry `Lt<'b, u8>` names: the impl declares it.
    #[prop_leak(id = 9077, prelude = true)]
    pub struct Binder<F>(pub F)
    where
        F: for<'b> Fn(Lt<'b, u8>);

    // Names that a generic shares with a path or with an item the module declares (the findings of
    // the property test, tests/leaker/shadowed_names.rs).

    /// A type named like a generic: `self::U` is this one, and `crate::U` the one at the root of
    /// the crate (`crate::U`).
    pub struct U(pub u8);

    /// The paths `self::U` and `crate::U` end with the name of the generic `U`: they are relative
    /// types, which the Referrer's crate cannot name, not the generic.
    #[prop_leak(id = 9091, prelude = true)]
    pub struct PathsLikeGeneric<U> {
        pub generic: U,
        pub here: self::U,
        pub root: crate::U,
        pub wrapped: Wrap<self::U>,
        pub both: Pair<crate::U, U>,
    }

    /// The same in the methods of a trait: the generic is the method's or the trait's.
    #[prop_leak(id = 9092, prelude = true)]
    pub trait PathsLikeGenericTrait<T> {
        fn here<U>(&self, x: U, y: self::U) -> crate::U;
        fn wrapped<U>(&self, x: Wrap<U>) -> Wrap<self::U>;
        fn trait_generic(&self, x: T, y: self::U) -> Pair<crate::U, T>;
    }

    // The types in the values of an item (`check_values`, `values = true`): the
    // default of an associated const, a default method, the const, static and function of a
    // module. The Leaker leaks the type in a cast, a `let`, a closure, a turbofish and a qualified
    // path, and the copy replaces it. The Referrer's crate names none of these types, so it
    // compiles only if every one is replaced; the tests compare what the two crates compute.

    /// Types that neither the Referrer's crate nor its `kinds` imports.
    pub mod vals {
        /// Seven bytes: the size of it is the value of the const of the copy, whichever crate it is in.
        #[derive(Debug, Clone, Copy, PartialEq, Default)]
        pub struct Local(pub [u8; 7]);

        impl Local {
            pub const BYTES: usize = 7;

            pub fn count(&self) -> usize {
                self.0.len()
            }
        }

        /// A type alias to cast to.
        pub type Count = usize;

        /// A generic type: the entries that use a generic of a method, or of the trait.
        #[derive(Debug, Clone, Copy, PartialEq, Default)]
        pub struct Holder<T>(pub T);
    }

    /// The values of a trait: a const that sizes a relative type, a const that sizes a relative
    /// type in an array, and default methods that name a relative type in a `let`, a turbofish, a
    /// qualified path, a closure, a cast, with and without the generics of the trait and of the
    /// method. The Referrer's crate declares the copy (`ValueTypesCopy`).
    #[prop_leak(
        id = 9141,
        scope = "nested",
        prelude = true,
        redeclare = true,
        values = true
    )]
    pub trait ValueTypes<T: Default> {
        const N: usize = ::core::mem::size_of::<vals::Local>();
        const M: usize = ::core::mem::size_of::<[vals::Local; 3]>();

        fn size(&self) -> usize {
            let x: vals::Local = ::core::default::Default::default();
            let v = Vec::<vals::Local>::new();
            let y = <vals::Local as ::core::default::Default>::default();
            x.count() + v.len() + y.count() + <vals::Local>::BYTES
        }

        fn closure(&self) -> usize {
            let c = |a: vals::Local, b: vals::Count| -> usize { a.count() + b };
            c(::core::default::Default::default(), 1u8 as vals::Count)
        }

        fn generic<U: Default>(&self, _u: U) -> usize {
            let h: vals::Holder<U> = ::core::default::Default::default();
            let k: vals::Holder<(T, U)> = ::core::default::Default::default();
            ::core::mem::size_of_val(&h)
                + ::core::mem::size_of_val(&k) * 100
                + ::core::mem::size_of::<vals::Holder<T>>() * 10_000
        }
    }

    // Conflicts that the Leaker rejects, accepted with `Referrer::assume()` of their causes
    // (`prop_leak_accept`): the part that conflicts is copied as written, whole, and the rest is
    // leaked as usual. The Referrer's crate invokes them with `accept`, in a module that names the
    // types and the trait that the copies keep as written (`accepted`).

    /// A type of the module that has a lifetime.
    pub struct Held<'b>(pub &'b u8);

    /// The lifetime `'b` of the method is in the output, and the only input that names it is
    /// `Held<'b>`, a path that is not a trait object. Leaked, the copy would have `'b` in no input
    /// that constrains it (E0195 in the impl of the host), so the Leaker rejects it
    /// (`UnconstrainedLifetime`, the cause is the type). Accepted, `Held<'b>` is copied as
    /// written.
    #[prop_leak_accept(id = 9184, prelude = true)]
    pub trait HeldInput {
        fn f<'b>(&self, x: Held<'b>) -> &'b u8;
    }

    /// Two traits of the module, a type that takes a trait object with an elided lifetime in its
    /// generics, and one that takes it without.
    pub trait ElidedTr {}
    pub trait PlainTr {}
    pub struct Elided<'e, T: ?Sized + 'e>(pub PhantomData<&'e T>);
    pub struct Bare<T: ?Sized>(pub PhantomData<T>);

    /// `f` takes `Elided<'_, dyn ElidedTr>`: the trait object inherits the lifetime of its path,
    /// which is elided and cannot be named in the impl of the Repeater, so the type cannot be
    /// leaked, and `ElidedTr` is relative (`NotAType`, the cause is the trait). Accepted, `f` is
    /// copied as written. `g` takes `Bare<dyn PlainTr>`, where `dyn PlainTr` is leaked as usual, and
    /// its entry is still replaced in the copy. (The traits differ: the Visitor finds a leaked type
    /// by its tokens, and would replace a `dyn ElidedTr` in `f` by the entry of `g`, with another
    /// lifetime.)
    #[prop_leak_accept(
        id = 9185,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::Bare"
    )]
    pub trait ElidedAndPlain {
        fn f(&self, x: ::type_leak_test_leaker::kinds::Elided<'_, dyn ElidedTr>);
        fn g(&self, x: ::type_leak_test_leaker::kinds::Bare<dyn PlainTr>);
    }

    /// A struct analyzed in `enter_generics`, where `Self` has no meaning: a type that names it is
    /// copied as written, with an error for its path. `rel` is leaked as usual.
    #[prop_leak_accept(id = 9186, prelude = true, scope = "generics")]
    pub struct NoSelfMeaning {
        pub rel: Rel,
        pub me: Wrap<Self>,
    }

    /// The same trait object in `f` and `g`, which differ by the path that holds it. In `f` the
    /// path has an elided lifetime, so the trait object takes it, and the type cannot be leaked:
    /// it is copied as written, whole (`NotAType`, the cause is the trait). In `g` the path has
    /// none, and `dyn SharedTr` is leaked as usual. The Visitor finds a leaked type by its tokens and
    /// its context, and the `dyn SharedTr` of `f` has both: it must leave the part as written, or
    /// `f` would take the entry of `g`, a trait object with another lifetime (E0308 in the impl of
    /// the host).
    pub trait SharedTr {}
    #[prop_leak_accept(
        id = 9187,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::Bare"
    )]
    pub trait ElidedAndBare {
        fn f(&self, x: ::type_leak_test_leaker::kinds::Elided<'_, dyn SharedTr>);
        fn g(&self, x: ::type_leak_test_leaker::kinds::Bare<dyn SharedTr>);
    }

    /// Like `ElidedAndBare`, with a second type argument in `f` that is relative too. Only the trait
    /// object is reported and accepted (`NotAType`, the cause is the trait): `dyn SharedTr` in
    /// `f` is copied as written, and `Rel` beside it is an entry like any other, so the Referrer's
    /// crate, which does not name `Rel`, replaces it (E0412 if it were copied as written).
    pub struct ElidedPair<'e, T: ?Sized + 'e, U>(pub PhantomData<(&'e T, U)>);
    #[prop_leak_accept(
        id = 9189,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::Bare"
    )]
    pub trait ElidedWithSibling {
        fn f(&self, x: ::type_leak_test_leaker::kinds::ElidedPair<'_, dyn SharedTr, Rel>);
        fn g(&self, x: ::type_leak_test_leaker::kinds::Bare<dyn SharedTr>);
    }

    /// A const of the module, and a type of the module with a const parameter.
    pub const LEN95: usize = 3;
    pub struct ConstHolder<const N: usize, T>(pub PhantomData<T>);

    /// `x` holds the bare identifier `LEN95`, a const, in a relative path whose other argument
    /// cannot be leaked (a closure in an array length), so the type has errors of its own. Accepted,
    /// `ConstHolder<LEN95, ..>` is copied as written, whole: `LEN95` leaked alone would be written
    /// as a type (E0573 in the Repeater's impl). `y` is leaked as usual (F95).
    #[prop_leak_accept(id = 9256, prelude = true, bare_types = false)]
    pub trait BareConstHolder {
        fn f(
            &self,
            x: ConstHolder<
                LEN95,
                [u8; {
                    let _f = || 0;
                    3
                }],
            >,
            y: Rel,
        );
    }

    /// `a1` is an entry (`Wrap<Y>`, with the bound `Y: Fn(Rel)` in its context). In `ai`, `impl
    /// Into<Wrap<Y>>` is a generic of the method whose bound names it, and the copy would write the
    /// entry as a path through the Repeater there, in a predicate of the method, where rustc cannot
    /// prove the bound `Y: Fn(Rel)` of its generics: the Leaker rejects it (`BoundCycle`, the
    /// cause is the type). Accepted, the `impl Into<Wrap<Y>>` is copied as written, and the `Rel`
    /// of the where predicate is replaced; `Wrap` is vouched, so `a1` is copied as written too. The
    /// tokens and the context of the `Wrap<Y>` in `ai` are those of `a1`'s, so with the error kept
    /// the Visitor tells them by where they are (`tests/allow/allow_rules.rs`), or it would write
    /// the path in the bound of `ai` (E0277).
    #[prop_leak_accept(id = 9188, prelude = true)]
    pub trait EntryAndBound {
        fn m<Y: Clone>(&self, a1: Wrap<Y>, ai: impl Into<Wrap<Y>>)
        where
            Y: Fn(Rel) -> u8;
    }

    // Items analyzed together, whose conflicts are accepted: a part that a signature made is copied
    // as written in a signature like it only (F48). The Referrer's crate copies each item alone,
    // `accepted` where it names `Held` and `Wrap`, `unnamed` where it names nothing.

    // E0195: `Held<'b>` is the only input of `f` that names `'b`, which its output names too. `g`
    // has no output, and `HeldHolder` is another item, where `Held<'b>` is an entry.
    type_leak_test_macro::shared_leak! {
        id = 9202;
        items [
            pub trait HeldInTwoMethods {
                fn f<'b>(&self, x: Held<'b>) -> &'b u8;
                fn g<'b>(&self, x: Held<'b>);
            }
            pub struct HeldHolder<'b> {
                pub held: Held<'b>,
            }
        ];
    }

    // E0106: the entry `Wrap<T>` adds `'a` to the one lifetime of the inputs of `f`, which a path
    // hides, whose output is elided (`T: 'a` is in its context). `g` and `k` have a receiver, `h` has
    // no output. (With `x: &u8` the copy names the lifetime, F141.)
    type_leak_test_macro::shared_leak! {
        id = 9203;
        items [
            #[allow(unknown_lints, mismatched_lifetime_syntaxes)]
            pub trait ElidedInOneMethod<'a, T: 'a> {
                fn f(x: ::core::slice::Iter<u8>, y: Wrap<T>) -> &u8;
                fn g(&self, y: Wrap<T>);
                fn h(y: Wrap<T>);
                fn k(&self, y: Wrap<T>) -> &u8;
            }
            pub struct ElidedHolder<'a, T: 'a>(pub PhantomData<&'a T>, pub Wrap<T>);
        ];
    }

    // The lifetime `'a` that `x` keeps is in the projection of the entry `Wrap<T>` in `y` too, and
    // rustc counts the lifetimes of each input apart (F49): the copy of `f` names `'a` in the output
    // (F141). `g` has the type in the input that keeps `'a`, `h` names `'a` in the output, and `k`
    // has a receiver.
    type_leak_test_macro::shared_leak! {
        id = 9204;
        items [
            #[allow(unknown_lints, mismatched_lifetime_syntaxes)]
            pub trait KeptInOtherInput<'a, T: 'a> {
                fn f(x: &'a u8, y: Wrap<T>) -> &u8;
                fn g(x: (&'a u8, Wrap<T>)) -> &u8;
                fn h(x: &'a u8, y: Wrap<T>) -> &'a u8;
                fn k(&self, x: &'a u8, y: Wrap<T>) -> &u8;
            }
            pub struct KeptHolder<'a, T: 'a>(pub PhantomData<&'a T>, pub Wrap<T>);
        ];
    }

    // E0195 and F72: a type that is copied as written for a signature that leaves a method lifetime
    // unconstrained is an entry in a signature where an input keeps the lifetime as written. `f`
    // has `Held<'b>` as the only input that names `'b`, which its output names too. In the second
    // item `g` keeps `'b` in `y: &'b u8` and `h` in `y: Option<&'b u8>` (`Option` is allowed), so
    // `Held<'b>` is an entry there; the Referrer copies the item in a module that names no `Held`.
    // The third item has two culprits in one signature (`k` has one `Held<'b>` in each input), and
    // a second method with one: all stay as written.
    type_leak_test_macro::shared_leak! {
        id = 9245;
        items [
            pub trait HeldCulprit {
                fn f<'b>(&self, x: Held<'b>) -> &'b u8;
            }
            pub trait HeldKept {
                fn g<'b>(&self, x: Held<'b>, y: &'b u8) -> &'b u8;
                fn h<'b>(&self, x: Held<'b>, y: Option<&'b u8>) -> &'b u8;
            }
            pub trait HeldCulpritTwice {
                fn k<'b>(&self, x: Held<'b>, y: Held<'b>) -> &'b u8;
                fn m<'d>(&self, x: Held<'d>) -> &'d u8;
            }
        ];
    }

    // Errors that the Leaker does not decide on (`prop_leak_result`): its macro carries them with the
    // Referrer, and the Referrer's macro allows some (`allow(..)`), reports the others, and copies
    // the item either way. The Leaker does not allow the prelude, so a relative `Clone` or
    // `core::fmt::Debug` in a bound is an error (`NotAType`, the cause is the trait). The first
    // three are copied in the Referrer's crate (`accepted`), `Denied` in
    // `tests/crates/diagnostic_result`.

    /// `Clone` as the bound of the trait's generic, as a supertrait and in the bound of a method:
    /// three errors with one cause, dropped by `allow(trait Clone)`. The copy keeps the three as
    /// written.
    #[prop_leak_result(id = 9190)]
    pub trait PreludeBounds<T: Clone>: Clone {
        fn rel(&self, t: T) -> Rel;
        fn dup<U: Clone>(&self, u: U) -> Pair<Wrap<T>, Wrap<U>>;
    }

    /// A path headed by `core` or `std` with no leading `::`, in a bound of the trait's generic and in
    /// a where predicate: two errors, dropped by `allow(std_crates)`.
    #[prop_leak_result(id = 9191)]
    pub trait StdBounds<T: core::fmt::Debug> {
        fn rel(&self, t: T) -> Rel;
        fn show<U>(&self, u: Wrap<U>) -> Rel
        where
            U: std::fmt::Display;
    }

    /// A trait of the module in a bound, twice, and a type of the module with an elided lifetime:
    /// two errors (`PlainTr`, `Held<'_>`), allowed by writing their paths, `allow(trait PlainTr, type
    /// Held)`.
    #[prop_leak_result(id = 9192)]
    pub trait ExplicitCauses<T: PlainTr> {
        fn held(&self, x: Held<'_>) -> Rel;
        fn plain<U: PlainTr>(&self, u: U) -> Wrap<T>;
    }

    /// Three errors, of which the Referrer's macro allows one (`allow(trait Clone)`) and reports
    /// two: `core::fmt::Debug` and `Held<'_>`. The copy is made either way.
    #[prop_leak_result(id = 9193)]
    pub trait Denied<T: Clone> {
        fn held(&self, x: Held<'_>) -> Rel;
        fn show<U: core::fmt::Debug>(&self, u: Wrap<U>) -> Wrap<T>;
    }

    // Parts that the Referrer must find to leave them as written (tests/findings/findings.rs F18,
    // F44, F45). Their trait objects take their lifetime from the path around them (`ObjOf`), and
    // the entry `dyn SharedTr` of `Bare<dyn SharedTr>` is `+ 'static`: a copy that replaced the one
    // in a part would not be the original type (E0308 in the Referrer's crate). The paths of
    // `ObjOf` and `Bare` are absolute, as the names of this crate: the copies of the parts resolve
    // in the Referrer's crate.

    /// A path whose third parameter has a lifetime bound: a trait object there is `+ 'a`.
    pub struct ObjOf<'a, T: ?Sized, O: ?Sized + 'a>(pub PhantomData<(&'a (), *const T, *const O)>);
    pub trait ObjMarker {}
    impl<'a, S: ?Sized> ObjMarker for ObjOf<'a, S, dyn SharedTr + 'a> {}

    /// `Held<'b>` is the only input of `f` that holds the lifetime of the method, and it is the
    /// type of a crate (this one, by its own name): an optional entry, which a strict Referrer
    /// replaces. The copy would have `'b` in no input that constrains it, early-bound where the
    /// trait has it late-bound (E0195 in the impl of the host). The Leaker copies it as written for
    /// every Referrer (F18), and the Referrer's crate resolves the path. `g` has it in a box, and in
    /// the output; `Rel` is an entry beside it.
    #[prop_leak(id = 9194, prelude = true)]
    pub trait OptionalHoldsLifetime {
        fn f<'b>(&self, x: ::type_leak_test_leaker::kinds::Held<'b>, r: Rel) -> &'b u8;
        fn g<'c>(
            &self,
            x: Box<::type_leak_test_leaker::kinds::Held<'c>>,
        ) -> ::type_leak_test_leaker::kinds::Held<'c>;
    }

    /// Flat recovery: a type whose own path conflicts is written as it is, and the types in it are
    /// leaked as usual (`Leaf` in `Two<T, Leaf>`, beside the entry `Leaf` of `g`). `Two` is
    /// relative, so the Referrer's crate names it. Nothing in it is a trait object that takes its
    /// lifetime from the path, so the part is not whole.
    pub struct Two<A: ?Sized, B: ?Sized>(pub PhantomData<(*const A, *const B)>);
    pub struct Leaf;

    /// The self type of the impl has a bound that names `Self`: it was a `BoundCycle`. Since the
    /// self-type step it is no entry and no error, and `Leaf` of the method is the entry.
    #[prop_leak_accept(id = 9220, prelude = true)]
    impl<T: ::core::convert::AsRef<Option<Self>>> Two<T, (Leaf,)> {
        pub fn g(&self, _y: Leaf) {}
    }

    /// The only inputs that name the lifetime of a method are `Two` and `Held<'b>` in it
    /// (`UnconstrainedLifetime`): leaked, `'b` would be in no input that constrains it, early-bound
    /// where the trait has it late-bound (E0195 in the impl of the host). Both are written as
    /// they are, so `'b` stays in the copy, and `Leaf` is an entry. In `g` every one of three
    /// types is in the way of the lifetime, in `h` two ways, each through a `Held<'d>`. (`Leaf` is
    /// in a tuple: a bare `Leaf` may be a const, and the type that holds it is written whole, F122.)
    #[prop_leak_accept(id = 9221, prelude = true)]
    pub trait NestedMethodLifetime {
        fn f<'b>(&self, x: Two<(Leaf,), *mut Held<'b>>) -> &'b u8;
        fn g<'c>(&self, x: Two<Two<(Leaf,), Held<'c>>, (Leaf,)>) -> &'c u8;
        fn h<'d>(&self, x: Two<Held<'d>, *mut Held<'d>>) -> &'d u8;
    }

    /// The same where an optional entry is on the way to the lifetime: `Wrap<Held<'b>>` of this
    /// crate by its own name is replaced by a strict Referrer unless it is the only one that keeps
    /// `'b` constrained, and then it is written as it is, with `Held<'b>` in it.
    #[prop_leak_accept(id = 9222, prelude = true)]
    pub trait NestedOptionalLifetime {
        fn f<'b>(&self, x: Two<(Leaf,), ::type_leak_test_leaker::kinds::Wrap<Held<'b>>>) -> &'b u8;
    }

    /// The where predicate of the trait names `Self` (`BoundCycle`): the type in it is
    /// copied as written, and the impl of the host must satisfy the predicate with the
    /// original types (F44).
    #[prop_leak_accept(
        id = 9196,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::Bare"
    )]
    pub trait PredicateObject<'a>
    where
        ::type_leak_test_leaker::kinds::ObjOf<'a, Self, dyn SharedTr>:
            ::type_leak_test_leaker::kinds::ObjMarker,
    {
        fn g(&self, y: ::type_leak_test_leaker::kinds::Bare<dyn SharedTr>);
    }

    /// The same for the self type of an impl, whose bound names `Self`: it was a `BoundCycle`
    /// copied as written (F44). Since the self-type step it is no entry and no error.
    #[prop_leak_accept(
        id = 9197,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::Bare"
    )]
    impl<'a, T: ::core::convert::AsRef<Option<Self>>>
        ::type_leak_test_leaker::kinds::ObjOf<'a, T, dyn SharedTr>
    {
        pub fn g(&self, _y: ::type_leak_test_leaker::kinds::Bare<dyn SharedTr>) {}
    }

    /// A struct nested in a module (`scope = "nested"`) with a generic whose bound names its `Self`,
    /// and a field that names it too: an entry for any type, which the copy writes with its own
    /// type. `bare` is an entry beside it.
    #[prop_leak_accept(
        id = 9198,
        prelude = true,
        scope = "nested",
        allow = "::type_leak_test_leaker::kinds::Bare"
    )]
    pub struct NestedSelfObject<'a, T: ::core::convert::AsRef<Self>> {
        pub obj: ::type_leak_test_leaker::kinds::ObjOf<'a, (Self, T), dyn SharedTr>,
        pub bare: ::type_leak_test_leaker::kinds::Bare<dyn SharedTr>,
    }

    // F50 to F52 (`tests/findings/findings.rs`): what a rule after the analysis, a nested item and
    // an unrelated error used to get wrong. Each fails to build on the code before its fix.

    /// F50: the path of the value is relative (`core::mem::size_of`, no leading `::`), and `Rel` is
    /// in its arguments. The path is written as it is and `Rel` is an entry, so
    /// `Rules::std_crates()` after the analysis drops the only error, and the copy builds in a
    /// crate that does not name `Rel` (`stages = true`: the macro makes the copy after each rule,
    /// in a crate of the Referrer that invokes it `clean`, and gets it only if the rule left no
    /// error).
    #[prop_leak_accept(
        id = 9205,
        scope = "nested",
        prelude = true,
        redeclare = true,
        values = true,
        stages = true
    )]
    pub trait ValuePathArguments {
        fn size(&self) -> usize {
            core::mem::size_of::<*const Rel>()
        }
    }

    /// F51: `Wrap<Self>` in the bound of `T` is a leaked type, beside the entry `Link<Self, T>`
    /// that uses `T` and so carries the bound. The copy writes the bound as a path through the
    /// Repeater, and rustc cannot prove the bound of the impl of the entry in the environment that
    /// has the rewritten form (E0277, for the entry in the last field: rustc proves the type is
    /// `Sized` there). `intern_struct()` rejects it (`BoundCycle`); the nested item has to as
    /// well.
    #[prop_leak(id = 9206, scope = "nested", prelude = true)]
    pub struct LeakedInBound<T: AsRef<Wrap<Self>>> {
        pub rel: Rel,
        pub link: Link<Self, T>,
    }

    /// A relative trait that takes a type: an unrelated error in a method of `OptionalNextToError`.
    pub trait GenTr<A: ?Sized> {}

    /// F52: the type of this crate by its own name (`Wrap<(T, Wrap<u8>)>`, `Wrap<u8>`) is an
    /// optional entry, which a strict Referrer replaces. The where predicate of the trait names
    /// both in an `Fn`, and `Y: GenTr<Self::A0>` is copied as written (`GenTr` is relative): its
    /// `Self::A0` is resolved by the impl of the host, whose predicate must be the one of the
    /// trait. So the optional entries in the predicate stay as written, as they do beside
    /// `Y: Into<Self::A0>` (E0277 "expected an `Fn(&Wrap<..>)` closure, found `T`" otherwise).
    #[prop_leak_accept(id = 9207, prelude = true)]
    pub trait OptionalNextToError<T>
    where
        T: ::core::ops::Fn(
            &::type_leak_test_leaker::kinds::Wrap<(T, ::type_leak_test_leaker::kinds::Wrap<u8>)>,
        ) -> u8,
    {
        type A0;
        fn m<Y>(&self)
        where
            Y: GenTr<Self::A0>;
    }

    // Issue 3 of `tests/findings/downstream_findings.rs`: the names `Rules::prelude()` took for the
    // prelude.

    /// Issue 3: `None`, `Some`, `Ok` and `Err` in values, and
    /// `DoubleEndedIterator + ExactSizeIterator` in a bound, are names of the prelude of every
    /// edition. `Rules::prelude()` refused them (`None` was an error), so the Leaker
    /// rejected the item, which the Referrer's crate then lacks (`PreludeNamesCopy`). The copy
    /// writes them as they are; the entries are the relative types.
    #[prop_leak(
        id = 9208,
        scope = "nested",
        prelude = true,
        redeclare = true,
        values = true,
        bodies = true
    )]
    pub trait PreludeNames {
        const NOTHING: Option<vals::Local> = None;

        fn pick(&self, n: u8) -> Option<vals::Local> {
            match n {
                0 => None,
                _ => Some(Default::default()),
            }
        }

        fn check(&self, n: u8) -> Result<vals::Local, u8> {
            if n > 0 {
                Ok(Default::default())
            } else {
                Err(n)
            }
        }

        fn count<I: DoubleEndedIterator + ExactSizeIterator>(&self, it: I) -> usize {
            it.len() + it.rev().count()
        }
    }

    // F83 (`tests/findings/findings.rs`): what a block declares hides the entries that name it, in
    // the copy. It fails to build on the code before the fix.

    /// A struct of this crate that has the name of the enum that a block of `BlockNames` imports.
    pub struct Block9249(pub u8);

    /// The enum that the body of `BlockNames::imported` imports as `Block9249`, with `self`.
    pub mod block9249 {
        pub enum Block9249 {
            X,
        }
    }

    /// The length of the array of a parameter of `BlockNames::declared`; its body declares `len9249`
    /// too.
    pub const fn len9249() -> usize {
        2
    }

    /// F83: a block hides the entries that name what it declares. `use a::b::{self}` declares `b`
    /// and a `const fn` declares its name, so the types in the body are the local ones and the copy
    /// keeps them. The Referrer did not see either, and replaced them by the entries of the
    /// parameters (E0308). The original and the copy compute the same.
    #[prop_leak(
        id = 9249,
        scope = "nested",
        prelude = true,
        redeclare = true,
        values = true
    )]
    pub trait BlockNames {
        fn imported(&self, _x: Block9249) -> bool {
            use ::type_leak_test_leaker::kinds::block9249::Block9249::{self};
            let y: Block9249 = Block9249::X;
            match y {
                Block9249::X => true,
            }
        }

        fn declared(&self, _a: [u8; len9249()]) -> usize {
            const fn len9249() -> usize {
                3
            }
            let a: [u8; len9249()] = [0; 3];
            a.len()
        }
    }

    // F85 (`tests/findings/findings.rs`): `check_values` reads the values in the default of a type parameter.
    // It fails to build on the code before the fix.

    /// A constant of this crate, which the Referrer's crate does not have.
    pub const REL9250: usize = 2;

    /// F85: the default of `T` has a block whose constant takes its value from `REL9250`, a relative
    /// path. The Leaker did not read the values of a default, so it accepted the item, and the copy in
    /// the Referrer's crate could not resolve `REL9250` (E0425). The array is an entry now (F101):
    /// the block is part of the type, with `check_values` or not.
    #[allow(dead_code)]
    #[prop_leak(id = 9250, values = true)]
    pub struct ValueInDefault<
        T = [u8; {
                const _: usize = REL9250;
                3
            }],
    >(pub T);

    // F101 (`tests/findings/findings.rs`): an item in a block in an array length is part of the
    // type. It fails to build on the code before the fix.

    /// A constant of this crate, which the Referrer's crate does not have.
    pub const REL9264: usize = 2;

    /// F101: the length of the array is a block whose constant takes its value from `REL9264`, a
    /// relative path. Without `check_values` the Leaker did not read the value, so only `Rel` was an
    /// entry, and the copy in the Referrer's crate could not resolve `REL9264` (E0425). The array is
    /// the entry now.
    #[prop_leak(id = 9264)]
    pub struct ValueInLength(
        pub  [Rel; {
            const _: usize = REL9264;
            3
        }],
    );

    // F110 (`tests/findings/findings.rs`): a name that a block in an array length declares is
    // local. It fails to build on the code before the fix.

    /// F110: the blocks of the lengths declare a closure with the parameter `a`, and a function
    /// with the local `c`. The Leaker took `a` and `c` for relative paths, which the closure kept
    /// from being leaked whole (`a` was an error), so the Referrer's crate lacked
    /// `ClosureLocals`. `Rel` is the entry, and the copy writes the lengths as they are.
    #[prop_leak(id = 9271)]
    pub struct ClosureLocals(
        pub  [Rel; {
            let _c = |a: u8| a;
            3
        }],
        pub  [Rel; {
            fn _f() -> usize {
                let c = || 1;
                c()
            }
            3
        }],
    );

    // F129 (`tests/findings/findings.rs`): a name in a pattern that is no binding is read. It fails
    // to build on the code before the fix.

    /// A constant of this crate, which the Referrer's crate does not have.
    pub const FOO9302: usize = 5;

    /// 9302: the length of the array matches `FOO9302`. The Leaker did not read it, so `Rel` alone
    /// was the entry, and the copy took `FOO9302` for a binding (E0408 in the or-pattern). The array
    /// is the entry now.
    #[prop_leak(id = 9302)]
    pub struct PatternConst9302(
        pub  [Rel; match 0 {
            FOO9302 | 7 => 1,
            _ => 2,
        }],
    );

    // F111 (`tests/findings/findings.rs`): an array that is an optional entry only through its
    // length keeps a method lifetime. It fails to build on the code before the fix.

    /// The length of the arrays below, named by an absolute path that the rule does not allow.
    pub const LEN9272: usize = 2;

    /// F111: the array is the only input of `f` that holds `'x`, and of `g` one of two with the
    /// optional `Held<'y>`. Its length made it an optional entry, which the copy replaced: `'x` was
    /// in projections only, early-bound where the trait has it late-bound (E0195 in the impl of the
    /// host). The arrays are written as they are now; `Held<'x>` and `Held<'y>` are entries.
    #[prop_leak(id = 9272, prelude = true)]
    pub trait ArrayHoldsLifetime {
        fn f<'x>(&self, a: [&'x String; ::type_leak_test_leaker::kinds::LEN9272]) -> Held<'x>;
        fn g<'y>(
            &self,
            a: [&'y String; ::type_leak_test_leaker::kinds::LEN9272],
            b: ::type_leak_test_leaker::kinds::Held<'y>,
        ) -> Held<'y>;
    }

    // F112 (`tests/findings/findings.rs`): a raw identifier is its name without `r#`. It fails to
    // build on the code before the fix.

    /// A struct of this crate that has the name of the struct that the body of `RawNames::local`
    /// declares as `r#Raw9273`.
    pub struct Raw9273(pub u8);

    /// F112: the body of `local` declares `r#Raw9273`, which hides the entry `Raw9273` of the
    /// parameter. The Referrer took `r#Raw9273` for another name, and replaced the type of `y` by
    /// the entry (E0308). `same` names the parameter `r#T` as `T` too, one entry where there were
    /// two, and `r#Option<r#u8>` is allowed by the prelude, as `Option<u8>` is.
    #[prop_leak(
        id = 9273,
        scope = "nested",
        prelude = true,
        redeclare = true,
        values = true
    )]
    pub trait RawNames<r#T> {
        fn local(&self, _x: Raw9273) -> u8 {
            struct r#Raw9273(u8);
            let y: Raw9273 = r#Raw9273(3);
            y.0
        }

        fn same(&self, a: Wrap<r#T>, b: Wrap<T>) -> r#Option<r#u8> {
            let _ = (a, b);
            None
        }
    }

    // F113 (`tests/findings/findings.rs`): the root of a `use` in a block in an array length is
    // read. It fails to build on the code before the fix.

    /// The module that the blocks of `UseInLength` import from, which the Referrer's crate does not
    /// have.
    pub mod rel9274 {
        pub const N: usize = 3;

        pub struct Rel<T>(pub T);

        /// A trait whose method a function of a block calls, so that the import is used.
        pub trait Three {
            fn three(&self) -> usize {
                3
            }
        }

        impl Three for u8 {}
    }

    /// F113: the blocks of the lengths import from `rel9274`, a relative path. The Leaker did not
    /// read the path of a `use`. The first array was the entry only because `N` looked relative; in
    /// the second nothing else names `rel9274`, so `rel9274::Rel<T>` alone was the entry, and the
    /// copy in the Referrer's crate could not resolve the import (E0432). Both arrays are the
    /// entries now.
    #[prop_leak(id = 9274)]
    pub struct UseInLength<T>(
        pub  [rel9274::Rel<T>; {
            use rel9274::N;
            N
        }],
        pub  [rel9274::Rel<T>; {
            use rel9274::Three;
            fn _f() -> usize {
                0u8.three()
            }
            3
        }],
    );

    // F114 (`tests/findings/findings.rs`): in a value, the root of a `use` is no name that the same
    // `use` brings. It fails to build on the code before the fix.

    /// The module that the value of `UseSelfInValue::N` imports, which the Referrer's crate does not
    /// have.
    pub mod rel9275 {
        pub const N: usize = 3;
    }

    /// F114: the default of `N` imports `rel9275` with `use rel9275::{self}`. The Leaker took the
    /// root for the name that the `use` brings, a local, and accepted the item; the copy in the
    /// Referrer's crate could not resolve the import (E0432). It is rejected now: the Referrer's
    /// macro expands to nothing.
    #[prop_leak(id = 9275, scope = "nested", redeclare = true, values = true)]
    pub trait UseSelfInValue {
        const N: usize = {
            use rel9275::{self};
            rel9275::N
        };
    }

    // F115 (`tests/findings/findings.rs`): a relative macro in a const argument of a bound is an
    // error. It fails to build on the code before the fix.

    /// A trait with a const parameter, named by an absolute path that both crates resolve.
    pub trait Tr9276<const N: usize> {}

    /// A macro of this crate, which the Referrer's crate does not have.
    macro_rules! rel9276 {
        () => {
            3
        };
    }

    /// F115: the const argument of the bound of `T` calls `rel9276!` by a relative path. The Leaker
    /// did not report it, and the copy in the Referrer's crate could not find the macro. It is
    /// rejected now: the Referrer's macro expands to nothing.
    #[prop_leak(id = 9276)]
    pub struct MacroInConstArgument<T: ::type_leak_test_leaker::kinds::Tr9276<{ rel9276!() }>>(
        pub T,
    );

    // F116 (`tests/findings/findings.rs`): the path of a built-in attribute in a block in a type is
    // not read. It fails on the code before the fix.

    /// F116: the block of the length has a closure, which keeps the array from being leaked whole,
    /// and items with built-in attributes and derives. The Leaker read `allow` as a relative path
    /// (`allow` was an error) and rejected the item, so the Referrer's crate lacked its
    /// copy. `Rel` is the entry, and the copy writes the length as it is. `Clone` and `Copy` are
    /// allowed by `prelude`, and `Debug` is written by the path of its trait (F120: a derive of the
    /// prelude is read like any name, and `Debug` is no name that `prelude` allows).
    #[prop_leak(id = 9277, prelude = true)]
    pub struct BuiltinAttributeInLength(
        pub  [Rel; {
            let _c = || 1;
            #[allow(dead_code)]
            #[derive(Clone, Copy, ::core::fmt::Debug)]
            struct Z;
            #[inline]
            const fn three() -> usize {
                3
            }
            three()
        }],
    );

    // F119 (`tests/findings/findings.rs`): the context of an entry has the bounds that a method
    // writes for a generic of its trait. It fails to build on the code before the fix.

    /// A type of this crate that needs a bound of its generic.
    pub struct Cl9279<T: Clone>(pub T);

    /// F119: `Cl9279<T>` is an argument of methods whose where clauses bound `T` (the trait does
    /// not). The contexts of the entries left those bounds out: the Repeater's impl of `Cl9279<T>`
    /// had no `T: Clone`, and this crate did not build (E0277). Each method gives an entry, with
    /// its own bounds.
    #[prop_leak(id = 9279, prelude = true)]
    pub trait MethodPredicate9279<T> {
        fn m(&self, a: Cl9279<T>)
        where
            T: Clone;

        fn n(&self, a: Cl9279<T>)
        where
            T: Clone + Default;
    }

    // F120 (`tests/findings/findings.rs`): the attributes in a value are read. It fails to build on
    // the code before the fix.

    /// The derive of the standard library `Debug`, under a name that the Referrer's crate does not
    /// have.
    use ::core::fmt::Debug as Dbg9280;

    /// F120: the default of `N` derives a trait by `Dbg9280`, a relative name. The Leaker did not read
    /// the attributes of a value, and accepted the item; the copy in the Referrer's crate could not
    /// find the derive. It is rejected now: the Referrer's macro expands to nothing.
    #[prop_leak(id = 9280, scope = "nested", redeclare = true, values = true)]
    pub trait DeriveInValue {
        const N: usize = {
            #[allow(dead_code)]
            #[derive(Dbg9280)]
            struct Z;
            3
        };
    }

    // F121 (`tests/findings/findings.rs`): a type in a where predicate that names `Self`, in an item
    // with generics, is an error. It fails to build on the code before the fix.

    /// A type of this crate that is `Copy` only if its argument is `Send`.
    pub struct Guard9281<X: ?Sized>(pub PhantomData<X>);
    impl<X: ?Sized + Send> Clone for Guard9281<X> {
        fn clone(&self) -> Self {
            *self
        }
    }
    impl<X: ?Sized + Send> Copy for Guard9281<X> {}

    /// F121: the predicate holds only if `T` is `Send`, so it constrains `T`. `Guard9281<Self>` was
    /// an entry: the impl of the Repeater carries the predicate, and the copy had it only as the
    /// path through the Repeater, which rustc cannot use to prove it (E0277: `T` cannot be sent
    /// between threads safely). It is rejected now: the Referrer's macro expands to nothing.
    #[prop_leak(id = 9281, prelude = true)]
    pub struct SelfPredicate<T: Clone>(pub T)
    where
        Guard9281<Self>: Copy;

    // `Reason::ConstWithoutSlot` (`tests/errors/flat_errors.rs`): a const parameter whose type
    // is an alias has no slot, so a type that uses it is no entry. It fails to build on the code
    // before the change.

    /// An alias of a primitive type, as the type of a const parameter (fixture 9284).
    pub type Size9284 = usize;
    /// A type of this crate with a const parameter (fixture 9284).
    pub struct Rel9284<const N: usize, T>(pub PhantomData<T>);
    /// Types of this crate that the Referrer's crate does not name (fixture 9284).
    pub struct Local9284;
    pub struct Other9284;

    /// 9284: `N` has the type `Size9284`, an alias, so the Repeater cannot know its slot. The rule
    /// allows the alias and `Rel9284`, and `Local9284` is a bare identifier, so
    /// `Rel9284<N, Local9284>` was leaked whole, with `N` in its context: `repeater_impls()` failed
    /// for the whole item (`DigitProjectionError::UnsupportedConstType`). Now it is no entry: the copy writes
    /// `Rel9284<N, ..>` as written, with the path for `Local9284` in it, and `Other9284` is an
    /// entry as before.
    #[prop_leak(
        id = 9284,
        allow = "::type_leak_test_leaker::kinds::Size9284, ::type_leak_test_leaker::kinds::Rel9284"
    )]
    pub trait AliasConst9284<const N: ::type_leak_test_leaker::kinds::Size9284> {
        fn f(&self) -> ::type_leak_test_leaker::kinds::Rel9284<N, Local9284>;
        fn g(&self) -> Other9284;
    }

    // F122 (`tests/findings/findings.rs`): a type leaked whole for a bare identifier in it, which
    // alone keeps a lifetime of the method, is written whole. It fails to build on the code before
    // the fix.

    /// A const and a type of this crate (fixture 9285).
    pub const LEN9285: usize = 2;
    pub struct Local9285;
    /// Types of this crate with a lifetime, and a const or a type parameter, and one without a
    /// lifetime (fixture 9285).
    pub struct ConstRef9285<'a, const N: usize>(pub &'a u8);
    pub struct Ref9285<'a, T>(pub &'a u8, pub PhantomData<T>);
    pub struct Outer9285<T>(pub PhantomData<T>);

    /// 9285: the rule allows the absolute paths, so only `LEN9285`, `Local9285`, `Rel` and the
    /// relative `Ref9285` of `k` depend on the context. In `f`, `g`, `h` and `i` the holder of the
    /// bare identifier is leaked whole for it, as it may be a const, and is the only input that
    /// keeps `'x`, so it cannot be: its bare identifier was leaked alone (`type Type = LEN9285;` in
    /// the Repeater's impl, E0573), with an `UnconstrainedLifetime` error that named it. Now each
    /// holder is written whole (`UnknownKind`), and `Rel` in `h` is an entry. In `j` the reference
    /// keeps `'x`, and the holder is the entry. In `k` the relative holder is its own error, written
    /// whole with `Local9285`.
    #[prop_leak_accept(
        id = 9285,
        prelude = true,
        bare_types = false,
        allow = "::type_leak_test_leaker::kinds::ConstRef9285, \
                 ::type_leak_test_leaker::kinds::Ref9285, ::type_leak_test_leaker::kinds::Outer9285"
    )]
    pub trait BareMethodLifetime9285 {
        fn f<'x>(&self, a: ::type_leak_test_leaker::kinds::ConstRef9285<'x, LEN9285>) -> &'x u8;
        fn g<'x>(&self, a: ::type_leak_test_leaker::kinds::Ref9285<'x, Local9285>) -> &'x u8;
        fn h<'x>(&self, a: (::type_leak_test_leaker::kinds::Ref9285<'x, Local9285>, Rel))
            -> &'x u8;
        fn i<'x>(
            &self,
            a: ::type_leak_test_leaker::kinds::Outer9285<
                ::type_leak_test_leaker::kinds::Ref9285<'x, Local9285>,
            >,
        ) -> &'x u8;
        fn j<'x>(&self, a: &'x ::type_leak_test_leaker::kinds::Outer9285<Local9285>) -> &'x u8;
        fn k<'x>(&self, a: Ref9285<'x, Local9285>) -> &'x u8;
    }

    // F123 (`tests/findings/findings.rs`): the self type of an impl that a bound cuts from the
    // entries holds a bare identifier. It fails to build on the code before the fix.

    /// A const and a type with a const parameter (fixture 9286).
    pub const LEN9286: usize = 2;
    pub struct ConstTwo9286<T, const N: usize>(pub PhantomData<T>);

    /// 9286: the bound of `T` names `Self`, and the self type holds `LEN9286`, which is a const. It
    /// was written as it is with `LEN9286` leaked alone: the Repeater's impl was `type Type =
    /// LEN9286;`, E0573 in this crate. Since the self-type step the self type is no entry and no
    /// error, and `Leaf` of the method is the entry.
    #[prop_leak_accept(
        id = 9286,
        prelude = true,
        bare_types = false,
        allow = "::type_leak_test_leaker::kinds::ConstTwo9286"
    )]
    impl<T: ::core::convert::AsRef<Option<Self>>>
        ::type_leak_test_leaker::kinds::ConstTwo9286<T, LEN9286>
    {
        pub fn g(&self, _y: Leaf) {}
    }

    // F124 (`tests/findings/findings.rs`): the error of a type copied whole for a bare identifier
    // lists every relative path in it. A copy that `accept` makes is the same before the fix (every
    // cause is allowed), so the test reads the paths of the errors that the macro carries.

    /// Types of this crate (fixture 9287).
    pub struct Rel9287;
    pub struct Other9287<T>(pub PhantomData<T>);
    pub struct Wrap9287<A, B, C>(pub PhantomData<(A, B, C)>);

    /// 9287: `Rel9287` may be a const, and the trait object takes `'b`, which the holder alone keeps,
    /// so the holder is written whole, with `Other9287<u8>` in it, and `Rel9287` and `Other9287` are
    /// its paths. The error listed `Rel9287` only: allowing it made `finish()` `Ok` and the copy had
    /// an `Other9287` that nothing promised.
    #[prop_leak_accept(
        id = 9287,
        prelude = true,
        bare_types = false,
        allow = "::type_leak_test_leaker::kinds"
    )]
    pub trait BareHolder9287 {
        fn f<'b>(
            &self,
            x: ::type_leak_test_leaker::kinds::Wrap9287<
                &'b dyn ::type_leak_test_leaker::kinds::BareHolder9287,
                Rel9287,
                Other9287<u8>,
            >,
        ) -> &'b ();
    }

    // F126 (`tests/findings/findings.rs`): a bare name in the turbofish of a value that the Leaker
    // reads may be a const. It fails to build on the code before the fix.

    /// A const, and a const fn that takes one (fixture 9294).
    pub const LEN9294: usize = 2;
    pub const fn len9294<const N: usize>() -> usize {
        N
    }

    /// 9294: `LEN9294` in the turbofish of the default of `C` was leaked alone: the Repeater's impl
    /// was `type Type = LEN9294;`, E0573 in this crate. Now the copy writes it as written, and its
    /// error assumes that it resolves.
    #[prop_leak_accept(
        id = 9294,
        prelude = true,
        values = true,
        bare_types = false,
        allow = "::type_leak_test_leaker::kinds"
    )]
    pub trait TurbofishConst9294 {
        const C: usize = ::type_leak_test_leaker::kinds::len9294::<LEN9294>();
        fn f(&self) -> usize;
    }

    // F127 (`tests/findings/findings.rs`): a required type in the self type of an impl whose bound
    // names a leaked type, and a bound or where predicate that names `Self`. It fails to build on
    // the code before the fix. Since the self-type step the self type is no entry and no error.

    /// Types of this crate (fixtures 9288 and 9289).
    pub struct Sub9288<T>(pub T);
    pub struct Target9288;
    pub struct Pair9289<A, B>(pub A, pub B);
    pub struct Rel9289<T>(pub T);
    pub struct Target9289;

    /// 9288: the bound of `T` names `Target9288`, which is leaked, and the bound of the method names
    /// `Self`. The copy wrote `Sub9288<T>` through the Repeater, so `Self` was a path whose impl
    /// needs `T: Into<Target9288>`, where the copy has `T: Into<path>`: E0277 in the Referrer's crate,
    /// and an error that no rule could allow. `Target9288` is the entry.
    #[prop_leak_accept(id = 9288, prelude = true)]
    impl<T: Into<Target9288>> Sub9288<T> {
        pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y) {}
    }

    /// 9289: the same with the predicate in the where clause of the impl, which names `Self` for
    /// `T`, a generic that `Rel9289<U>` does not use: `Rel9289<U>` in the self type has the bound of
    /// `U`, which names `Target9289`.
    #[prop_leak_accept(
        id = 9289,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::Pair9289"
    )]
    impl<T, U: Into<Target9289>> ::type_leak_test_leaker::kinds::Pair9289<Rel9289<U>, T> where
        T: ::core::convert::AsRef<Self>
    {
    }

    // F127's hole (`tests/findings/findings.rs`): the self type that the cut wrote as it is, and the
    // same type and context elsewhere in the impl, an entry. They fail to build on the code before
    // the fix (9293 also builds before, with the type written as it is in the method too). Since the
    // self-type step the self type is no entry and no error.

    /// Types of this crate (fixtures 9291 and 9292).
    pub struct Sub9291<T>(pub T);
    pub struct Target9291;
    pub struct Sub9292<T>(pub T);

    /// 9291: as 9288, with `Sub9291<T>` also in an argument of the method. That one is an entry, with
    /// the context of the self type, and the Referrer replaced the self type with it too, so `Self`
    /// was a path through the Repeater again: E0277, as before 9288's fix.
    #[prop_leak_accept(id = 9291, prelude = true)]
    impl<T: Into<Target9291>> Sub9291<T> {
        pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y, _x: Sub9291<T>) {}
    }

    /// 9292: the bound of the impl names `Self`, which cut the self type, and the method has the same
    /// type in an argument. The Referrer replaced the self type with the entry (E0391 and E0277: the
    /// header of the impl names a path whose impl is for `Self`).
    #[prop_leak_accept(id = 9292, prelude = true)]
    impl<T: ::core::convert::AsRef<Self>> Sub9292<T> {
        pub fn f(&self, _x: Sub9292<T>) {}
    }

    /// 9293: 9286's self type, which holds the const `LEN9286`, and the same type in an argument of
    /// the method: an entry (the holder of the const, whole), which was written as it is with the
    /// self type.
    #[prop_leak_accept(id = 9293, prelude = true, bare_types = false)]
    impl<T: ::core::convert::AsRef<Option<Self>>>
        ::type_leak_test_leaker::kinds::ConstTwo9286<T, LEN9286>
    {
        pub fn h(&self, _y: ::type_leak_test_leaker::kinds::ConstTwo9286<T, LEN9286>) {}
    }

    // F128 (`tests/errors/written_errors.rs`): the host that the copy writes for `Self` in a bound
    // whose output takes the lifetime that a path hides. It fails to build on the code before the
    // fix.

    /// 9295: the output of the bound takes the lifetime that `Iter<u8>` hides, and the host of the
    /// copy for `Self` has `'a`: the copy was `Fn(Iter<u8>, S<'a, T>) -> &u8`, E0106 in the
    /// Referrer's crate, and `finish()` reported the error of `Self`. Now the visitor names the
    /// lifetime (`for<'h> Fn(Iter<'h, u8>, S<'a, T>) -> &'h u8`), and `finish()` reports nothing.
    #[prop_leak(id = 9295, prelude = true)]
    pub struct HiddenElision9295<'a, T>(pub T, pub &'a u8)
    where
        T: Fn(::core::slice::Iter<u8>, Self) -> &u8;

    // F132 (`tests/findings/findings.rs`): rustc counts the lifetimes of each input apart. It fails
    // to build on the code before the fix.

    /// 9296: the host that the copy writes for `Self` names `'a`, which the other input keeps: two
    /// inputs have a lifetime (E0106 in the Referrer's crate), and the impl of `Wrap<Self>` in this
    /// crate wrote `KeptElsewhere9296<'a, T>` for `Self` there (E0106 here). Now the copy names the
    /// output `&'a u8`, and the impl keeps `Self`.
    #[prop_leak(id = 9296, prelude = true)]
    pub struct KeptElsewhere9296<'a, T>(pub T, pub &'a u8, pub Wrap<Self>)
    where
        T: Fn(Self, &'a u8) -> &u8;

    // F133 and F134 (`tests/findings/findings.rs`): an output whose elided lifetime a path hides,
    // and a bound in a `for<..>` predicate. They fail to build on the code before the fix.

    /// 9297: the output `Ref<u8>` takes the lifetime that `Iter<u8>` hides. The entry `Wrap<Self>`
    /// was for `()` with `Self` written as `HiddenOutput9297<'a, T>`, whose `'a` broke that
    /// elision in the impl of this crate (E0106). Now the entry keeps `Self`, and the copy names
    /// the lifetime in both paths.
    #[prop_leak(id = 9297, prelude = true)]
    pub struct HiddenOutput9297<'a, T>(pub T, pub &'a u8, pub Wrap<Self>)
    where
        T: Fn(::core::slice::Iter<u8>, Self) -> ::core::cell::Ref<u8>;

    // F160 (`tests/findings/findings.rs`): F128's bound, with a function in an array length. It
    // fails to build on the code before the fix.

    /// 9334: the `&u8` of `g` counted as inputs of the bound, so the copy did not name the lifetime
    /// that `Iter<u8>` hides for the host: E0106 in the Referrer's crate.
    #[prop_leak(id = 9334, prelude = true)]
    pub struct InArrayLength9334<'a, T>(pub T, pub &'a u8)
    where
        T: Fn(
            ::core::slice::Iter<u8>,
            Self,
            [u8; {
                #[allow(dead_code)]
                fn g(a: &u8) -> &u8 {
                    a
                }
                3
            }],
        ) -> &u8;

    /// 9298: the copy named the elided lifetime of the bound with `for<'e>` on the bound, in a
    /// predicate that has `for<'x>`: E0316 in the Referrer's crate. Now the predicate declares it.
    #[prop_leak(id = 9298, prelude = true)]
    pub struct ForPredicate9298<'a, T>(pub T, pub &'a u8)
    where
        for<'x> T: Fn(&Self) -> &u8 + ::core::convert::AsRef<&'x u8>;

    /// 9299: outputs whose paths hide no lifetime (F133's remedy): `Option<u8>`, which the prelude
    /// rule vouches for (`Assumption::NoLifetimes`), and the entry `Wrap<u8>`, whose type crate A's
    /// impl writes alone. The entry `Wrap<Self>` makes the copy write its host for `Self`, and the
    /// copy names the lifetime that `Iter<u8>` hides in the second one. Both were errors that the
    /// copy wrote before the remedy.
    #[prop_leak(id = 9299, prelude = true)]
    pub struct NoLifetimes9299<'a, T, U>(pub T, pub U, pub &'a u8, pub Wrap<Self>)
    where
        T: Fn(::core::slice::Iter<u8>, Self) -> Option<u8>,
        U: Fn(::core::slice::Iter<u8>, Self) -> (&u8, Wrap<u8>);

    // Fix 1 (`tests/findings/findings.rs`, `fix1_`): a projection and a type that the copy leaks
    // hide no lifetime. It fails to build on the code before the change.

    /// 9300: the output of each bound takes the lifetime that `Iter<u8>` hides, beside a projection
    /// (`U::Item`) or a type that the copy leaks (`Wrap<u8>`), or in a projection of the output. The
    /// copy gave up on the first two (`finish()` reported the error of `Self`) and wrote the third
    /// unnamed (E0106 in the Referrer's crate). Now it names each.
    #[prop_leak(id = 9300, prelude = true)]
    pub struct Projections9300<'a, T, U: Iterator, V, W>(pub T, pub U, pub V, pub W, pub &'a u8)
    where
        T: Fn(U::Item, ::core::slice::Iter<u8>, Self) -> &u8,
        V: Fn(Wrap<u8>, ::core::slice::Iter<u8>, Self) -> &u8,
        W: Fn(&u8, Self) -> <::core::slice::Iter<u8> as ::core::iter::IntoIterator>::IntoIter;

    /// 9301: one path hides the lifetime of each bound: `Lines` beside a projection, whose paths
    /// hide none where the item builds, and `Iter<u8>` beside `Duration`, as `Iter<u8>` surely has
    /// a lifetime. The copy gave up on both (`finish()` reported the error of `Self`); now it names
    /// them.
    #[prop_leak(id = 9301, prelude = true)]
    pub struct OnePath9301<'a, T, U>(pub T, pub U, pub &'a u8)
    where
        T: Fn(
            <::core::time::Duration as ::core::ops::Add>::Output,
            ::core::str::Lines,
            Self,
        ) -> &u8,
        U: Fn(::core::slice::Iter<u8>, ::core::time::Duration, Self) -> &u8;

    // F137 (`tests/findings/findings.rs`): an output whose elided lifetime a path hides, beside a
    // leaked type that adds a lifetime to the inputs. It fails to build on the code before the fix.

    /// 9304: each output takes the lifetime of the inputs through `Ref<u8>`. The copy of `Wrap<T>`
    /// named `'a` (`'x`) in its projection, so the inputs had two lifetimes (E0106; E0581 for the
    /// binder). Now the function pointers and the trait object are leaked whole.
    #[prop_leak(id = 9304, prelude = true)]
    pub struct HiddenOutput9304<'a, T: 'a>(
        pub &'a T,
        pub fn(&u8, Wrap<T>) -> ::core::cell::Ref<u8>,
        pub Box<dyn Fn(&u8, Wrap<T>) -> ::core::cell::Ref<u8>>,
        pub for<'x> fn(Wrap<&'x u8>) -> ::core::cell::Ref<u8>,
    );

    // F102 (`tests/findings/findings.rs`): the `Self` of an item in the default of a type parameter
    // is its own. It fails to build on the code before the fix.

    /// F102: the block in the default of `T` declares a struct that names its own `Self` beside a
    /// relative type. The Leaker took that `Self` for the one of `SelfInDefault` and rejected the
    /// default (`SelfInDefault`); the array is the entry, with no `Self`.
    #[prop_leak(id = 9265, prelude = true)]
    pub struct SelfInDefault<
        T = [u8; {
                #[allow(dead_code)]
                struct Z(Rel, Option<Box<Self>>);
                3
            }],
    >(pub T);

    // F89 (`tests/findings/findings.rs`): the arguments of a generic associated type replace its
    // parameters in the outlives relations of its where clause. It fails to build on the code
    // before the fix.

    /// F89: `G` is declared with the parameter `U` and the relations `U: 'b` and `U::Target: 'b`.
    /// `f` gives `G` the argument `&'x u8`, which is no path. The relation `U::Target: 'x` was
    /// written as it was for the impl of the Repeater of the entry `Wrap<&'x Self::G<'x, &'x u8>>`,
    /// whose generics (`<'x>`) have no `U` (E0223: `U` is the struct of this module). The
    /// relation of the argument holds without a bound: `<&'x u8 as Deref>::Target` is `u8`.
    #[prop_leak(id = 9251, prelude = true)]
    pub trait GatArgument {
        type G<'b, U: ::core::ops::Deref>
        where
            U: 'b,
            U::Target: 'b;

        fn f<'x, U: ::core::ops::Deref>(&self, u: U, a: Wrap<&'x Self::G<'x, &'x u8>>);
    }

    // F107 (`tests/findings/findings.rs`): the arguments of the trait in a generic associated type's path are
    // paired with the parameters as declared. It fails to build on the code before the fix.

    /// F107: `G` needs `B: 'b`, and `B` is declared before `A`, whereas the context of the entry
    /// writes `<'x, A, B: 'x>`. The copy paired the arguments `<B, A>` of the path with `A, B`, did
    /// not find the entry, and left `Wrap<..>` as written: the Referrer's crate did not build.
    #[prop_leak(id = 9270, prelude = true)]
    pub trait GatDeclaredOrder<B, A> {
        type G<'b>
        where
            B: 'b;

        fn f<'x>(&self, a: Wrap<<Self as GatDeclaredOrder<B, A>>::G<'x>>)
        where
            B: 'x;
    }

    // F56 (`tests/findings/findings.rs`): an enum discriminant and the default of a const parameter
    // are read like a value, with or without `check_values`. Each fails to build on the code before
    // the fix.

    /// F56: the discriminants bind names (`x`, `y`, `a`, `b`, `z`, `K`): they are local, not
    /// relative paths. The Leaker rejected them (`x` was an error), so the Referrer's crate
    /// lacked `DiscriminantBindings`. The copy writes them as they are, in a crate that has none of
    /// the Leaker's names.
    #[prop_leak(id = 9215, scope = "nested")]
    pub enum DiscriminantBindings {
        Let = {
            let x = 3;
            x
        },
        Arm = match 5 {
            y => y + 1,
        },
        Pair = {
            let (a, b) = (1, 2);
            a * 10 + b
        },
        Typed = {
            let z: u8 = 7;
            z as isize
        },
        Item = {
            const K: isize = 40;
            K + 2
        },
    }

    /// F56: the default of the const parameter binds a name (`n`). It was rejected as well.
    #[prop_leak(id = 9216, scope = "nested")]
    pub struct DefaultBinding<
        const N: usize = {
            let n = 2;
            n * 2
        },
    >(pub [u8; N]);

    /// A macro of this crate, which the Referrer's crate does not have.
    macro_rules! rel_two {
        () => {
            2
        };
    }

    /// F56: a discriminant that calls a macro of this crate (`rel_two!`) by a relative path. The
    /// Leaker did not report it, and the copy in the Referrer's crate could not resolve the macro.
    /// It is rejected now: the Referrer's macro expands to nothing.
    #[prop_leak(id = 9217, scope = "nested")]
    pub enum RelativeMacroDiscriminant {
        Two = rel_two!(),
    }

    /// A struct of this crate, which the Referrer's crate does not have.
    pub struct RelPoint {
        pub a: usize,
    }

    /// F56: the default of a const parameter that writes a struct of this crate as a literal
    /// (`RelPoint { a: 1 }`). Not reported before, and the copy could not resolve `RelPoint`.
    #[prop_leak(id = 9218, scope = "nested")]
    pub struct LiteralDefault<const N: usize = { RelPoint { a: 1 }.a }>(pub [u8; N]);

    // F64 (`tests/findings/findings.rs`): a bound that stays in the context of an entry and names
    // its generic through a type alias, next to an equation of the generic. It fails to build on
    // the code before the fix.

    /// F64: the bounds of the generics name them through the alias `WIt`, which the Leaker cannot
    /// tell from a struct. `Wrap<Self>` in the predicate of `m` keeps `U: Fn(WIt<U>)` whole: rustc
    /// does not prove it in the environment of the copy (E0277 "expected an `Fn(u8)` closure, found
    /// `U`"). The Leaker rejects it, so the Referrer's macro expands to nothing. `Wrap<V>` in the
    /// predicate of `n` is accepted since F119: the equation of `V` there is in its context, so
    /// `V: Fn(WIt<V>)` is left out (F26). The rule of the Leaker allows the alias, as it does where
    /// the crate has rules of its own for its paths.
    #[prop_leak(
        id = 9223,
        prelude = true,
        allow = "::type_leak_test_leaker::kinds::WIt"
    )]
    pub trait AliasBound<T, U: Iterator<Item = u8>, V: Iterator>
    where
        U: Fn(::type_leak_test_leaker::kinds::WIt<U>) -> u8,
        V: Fn(::type_leak_test_leaker::kinds::WIt<V>) -> u8,
    {
        fn m(&self, a: u8)
        where
            Wrap<Self>: Default;

        fn n(&self, a: u8)
        where
            V: Iterator<Item = u8>,
            Wrap<V>: Default;
    }

    // F65 and F66 (`tests/findings/findings.rs`): the Referrer's crate uses the copy at an
    // instantiation that leaves the defaults out (`inst(..)`). Each fails to build on the code
    // before the fix.

    /// F65: the default `Defd<T>` of a trait nested in a module, whose bound `T: AsRef<Self>` names
    /// `Self`. The completion of the arguments found no entry for it and left it as written, a type that
    /// the Referrer's crate does not import (E0412). The trait is not declared again there: the
    /// use site completes the arguments.
    #[prop_leak(id = 9224, scope = "nested", prelude = true)]
    pub trait NestedSelfBoundDefault<T: AsRef<Self>, U = Defd<T>> {
        fn get(&self, t: T, u: U);
    }

    /// F66: a braced const parameter as the length of an array, in a type that is no entry. The use
    /// site writes the argument of `N` instead of it: `[u8; { { N } }]` is rejected by rustc.
    /// `N` is named by a bound, so the use site passes it by its own name.
    #[prop_leak(id = 9225, prelude = true)]
    pub struct BracedLength<const N: usize, T: Into<[u8; N]>>(pub T, pub [u8; { N }], pub Rel);

    /// F66: the same in the arguments of a path (`IntoIter<u8, { N }>`).
    #[prop_leak(id = 9226, prelude = true)]
    pub struct BracedArgument<const N: usize, T: Into<[u8; N]>>(
        pub T,
        pub ::core::array::IntoIter<u8, { N }>,
        pub Rel,
    );

    /// F66: the default of a type parameter that names a braced const parameter, which
    /// the use site substitutes (`complete_args()` of the Referrer).
    #[prop_leak(id = 9227, prelude = true)]
    pub struct BracedDefault<const N: usize, T: Into<[u8; N]>, U = [u8; { N }]>(
        pub T,
        pub U,
        pub Rel,
    );

    // F67 (`tests/findings/findings.rs`): a trait object bounded by a method lifetime under a type of a crate
    // that the Leaker does not allow. They fail to build on the code before the fix.

    /// F67: `Box<dyn Fn(Rel) + 'x>` is the only input of `f` that holds the lifetime, in the
    /// arguments of a `Vec`; both are of `::std`, which the rule does not allow. The Leaker leaked
    /// the box, so the copy had `'x` in a projection only, early-bound where the trait has it
    /// late-bound (E0195 in the impl of the host). Both are written as they are now, and the only
    /// entry is `Rel`.
    #[prop_leak(id = 9228, prelude = true)]
    pub trait ObjectInVec {
        fn f<'x>(
            &self,
            a: ::std::vec::Vec<::std::boxed::Box<dyn ::core::ops::Fn(Rel) + 'x>>,
        ) -> &'x u8;
    }

    /// F67: the same under an `Option`, under two boxes, and in a tuple.
    #[prop_leak(id = 9229, prelude = true)]
    pub trait ObjectUnderTypes {
        fn f<'a>(
            &self,
            x: ::std::vec::Vec<
                ::std::option::Option<::std::boxed::Box<dyn ::core::ops::Fn(Rel) + 'a>>,
            >,
        ) -> &'a u8;
        fn g<'b>(
            &self,
            x: ::std::vec::Vec<::std::boxed::Box<::std::boxed::Box<dyn ::core::ops::Fn(Rel) + 'b>>>,
        ) -> &'b u8;
        fn h<'c>(
            &self,
            x: ::std::vec::Vec<(::std::boxed::Box<dyn ::core::ops::Fn(Rel) + 'c>, u8)>,
        ) -> &'c u8;
    }

    // F68 (`tests/findings/findings.rs`): the self type of an impl is a type of this crate by an absolute path
    // that the rule does not allow, an optional entry; a bound of a generic names an optional type,
    // another names `Self`, and a predicate is on an entry that uses the generic. A Referrer that
    // replaced the self type had E0277 in the copy. It fails to build on the code before the fix.

    /// The self type of the impl below, and the type that a bound names.
    pub struct OptSelf<const N: usize>;
    pub struct OptBound;

    /// F68: `Wrap<X>: Sized` is a predicate on an entry whose context has `X: Fn(&Self)`, and
    /// `Self` is the optional type `OptSelf<0>`, which the bound `X: AsRef<(&'static OptBound,
    /// bool)>` hid from the check. The strict copy was E0277 ("expected an `Fn(&OptSelf<0>)`
    /// closure, found `X`"). `OptSelf<0>` is no entry now, and the copy writes it as it is. (The
    /// predicate is of `Sized`: with another trait it is F139's.)
    #[prop_leak(id = 9230, prelude = true)]
    impl ::type_leak_test_leaker::kinds::OptSelf<0> {
        pub fn m<X>(&self, _a0: X)
        where
            X: ::core::convert::AsRef<(&'static ::type_leak_test_leaker::kinds::OptBound, bool)>,
            X: ::core::ops::Fn(&Self) -> u8,
            Wrap<X>: ::core::marker::Sized,
        {
        }
    }

    // F69 (`tests/findings/findings.rs`): the copy is used at an instantiation that gives the type
    // parameter a type with a lifetime (`inst(..)` with `lifetime_args`: `&'static str`, `(&'static
    // str, u8)`, ..), where the parameter is in the inputs of a function pointer or `Fn(..)` whose
    // output has an elided lifetime. The use site must name that lifetime. Each fails to build on
    // the code before the fix.

    /// F69: a function pointer over a type of `::core` (no entry), so the use site writes the
    /// argument of `T` into it, and one with a binder whose input names the lifetime. `Rel` is the
    /// only entry.
    #[prop_leak(id = 9231, prelude = true)]
    pub struct ElidedPointer<T>(
        pub fn(&::core::cell::Cell<[T; 1]>) -> &u8,
        pub for<'e> fn(&'e T) -> &u8,
        pub fn(&T, u8) -> &u8,
        pub Rel,
    );

    /// F69: the same in a trait object and a function pointer, in the arguments of a method (the host
    /// implements the trait for the instantiation).
    #[prop_leak(id = 9232, prelude = true)]
    pub trait ElidedMethods<T> {
        fn call(&self, f: &dyn ::core::ops::Fn(&T) -> &u8, g: fn(&T) -> &u8) -> Rel;
    }

    /// F69: the default of a parameter that is such a function pointer, which
    /// the use site completes when it leaves it out (`complete_args()`).
    #[prop_leak(id = 9233, prelude = true)]
    pub struct ElidedDefault<T, U = fn(&T) -> &u8>(pub T, pub U, pub Rel);

    // F70 (`tests/findings/findings.rs`): the same where an entry is in the inputs, and the Referrer replaces
    // it (`strict`): the path through the Repeater names the lifetime that the use site gives `T`.
    // Each fails to build on the code before the fix.

    /// F70: `Vec<T>` of `::std` is an optional entry that a strict Referrer replaces, in a function
    /// pointer. The Leaker leaks it alone.
    #[prop_leak(id = 9234, prelude = true)]
    pub struct ElidedEntry<T>(pub fn(&::std::vec::Vec<T>) -> &u8, pub Rel);

    /// F70: the same in the sugar of `Fn(..)` of a trait object, which no reference or box holds
    /// (it would be the entry).
    #[prop_leak(id = 9235, prelude = true)]
    pub struct ElidedEntryObject<T>(
        pub ::core::marker::PhantomData<dyn ::core::ops::Fn(&::std::vec::Vec<T>) -> &u8>,
        pub Rel,
    );

    // F71 (`tests/findings/findings.rs`): a type of a crate that the rule does not allow, in a where predicate
    // that the context of an entry carries: it is no entry, and the copy writes it as it is (the
    // predicate does not hold without itself: `Vec<T>: Clone` needs `T: Clone`). Each fails to
    // build on the code before the fix, except the controls.

    /// The entry of the fixtures below whose predicate has the type of `::std` in the bound, not
    /// as the bounded type.
    pub struct ClInto<T>(pub T)
    where
        u8: ::core::convert::Into<::std::vec::Vec<T>>;

    /// The entry of 9238: the predicate names two types of `::std`, one in the other.
    pub struct ClBox<T>(pub T)
    where
        ::std::vec::Vec<::std::boxed::Box<T>>: ::core::clone::Clone;

    /// F71: the type of `::std` is in the bound of the predicate, and the bounded type is no
    /// generic (`u8`).
    #[prop_leak(id = 9237)]
    pub struct InBound<T>
    where
        u8: ::core::convert::Into<::std::vec::Vec<T>>,
    {
        pub cl: ClInto<T>,
    }

    /// F71: nested types of `::std` (`Vec<Box<T>>`): none is an entry.
    #[prop_leak(id = 9238)]
    pub struct NestedBounded<T>
    where
        ::std::vec::Vec<::std::boxed::Box<T>>: ::core::clone::Clone,
    {
        pub cl: ClBox<T>,
    }

    /// F71: the type of `::std` is in a field too, and an entry in another field has the predicate in
    /// its context.
    #[prop_leak(id = 9239)]
    pub struct BoundedAndHeld<T>
    where
        ::std::vec::Vec<T>: ::core::clone::Clone,
    {
        pub held: ::std::vec::Vec<T>,
        pub cl: Cl<T>,
    }

    /// F71: no entry but the type in the predicate (`Vec<T>`), whose own context carries it: there
    /// is none now.
    #[prop_leak(id = 9240)]
    pub struct OnlyBounded<T>
    where
        ::std::vec::Vec<T>: ::core::clone::Clone,
    {
        pub marker: ::core::marker::PhantomData<T>,
    }

    /// F71: the predicate is a predicate of a method, on a generic of the method.
    #[prop_leak(id = 9241)]
    pub trait BoundedMethod {
        fn m<U>(&self, a: Cl<U>) -> Cl<U>
        where
            ::std::vec::Vec<U>: ::core::clone::Clone;
    }

    /// F71: the predicate is a predicate of the trait.
    #[prop_leak(id = 9242)]
    pub trait BoundedTrait<T>
    where
        ::std::vec::Vec<T>: ::core::clone::Clone,
    {
        fn m(&self, a: Cl<T>) -> Cl<T>;
    }

    /// F71: the predicate is a predicate of the impl.
    #[prop_leak(id = 9243)]
    impl<T> Holder<T>
    where
        ::std::vec::Vec<T>: ::core::clone::Clone,
    {
        pub fn bounded(&self, a: Cl<T>) -> Cl<T> {
            a
        }
    }

    /// The entry of 9244: its predicate has a type of `::std` that names no generic, and a bound that
    /// names one (`U`).
    pub struct ClConcrete<U>(pub U)
    where
        ::std::vec::Vec<u8>: ::core::convert::Into<U>;

    /// Control, the shape that compiled before: `Vec<u8>` names no generic, so its context is empty
    /// and carries no predicate, and it is an entry that the copy replaces, as `Wrap<Rel>` is. The
    /// predicate is in the context of `ClConcrete<U>`: the copy's environment has it normalized,
    /// as `Vec<u8>` has no bounds to prove.
    #[prop_leak(id = 9244)]
    pub struct ConcreteBounded<U>
    where
        ::std::vec::Vec<u8>: ::core::convert::Into<U>,
    {
        pub cl: ClConcrete<U>,
    }

    /// A type with const parameters of the two types that the Repeater's const slots put where no
    /// other goes.
    pub struct Keyed<const N: u64, const M: u128>;

    /// A type of this crate that `marker = ..` of 9236 names (no longer read).
    pub struct Marker9236;

    /// 9236: const generics of type `u64` and `u128` in the arguments of the Repeater.
    /// The Repeater's slots put a `u128` into the `KEY` argument (with the id and the index,
    /// `Projection::key()`) and a `u64` into the slot `U64`, so the entries use one, the other and
    /// both.
    #[prop_leak(
        id = 9236,
        prelude = true,
        marker = "::type_leak_test_leaker::kinds::Marker9236"
    )]
    pub struct KeySlots<const N: u64, const M: u128> {
        pub both: Keyed<N, M>,
        pub only_u64: Wrap<Keyed<N, 0>>,
        pub only_u128: Wrap<Keyed<0, M>>,
        pub rel: Rel,
    }

    /// 9260: the head `Two` of `Two<Leaf, Held<'_>>` is written as it is (the elided lifetime),
    /// `Held<'_>` in it has an error of its own, and `Leaf` in it is an entry beside the entry `Leaf`
    /// of `y`. The Referrer's macro says `allow(type Two, type Held)`: that drops both errors, and the
    /// copy writes `Two` and `Held<'_>` as written and replaces the `Leaf` in it.
    #[prop_leak_result(id = 9260, prelude = true)]
    pub trait AssumedFlat {
        fn f(&self, x: Two<Leaf, Held<'_>>, y: Leaf) -> Rel;
    }

    /// A type that needs `Clone` of its first parameter, as the declaration of a leaked type that
    /// receives a nested `Self` may (a limitation of the Leaker).
    pub struct NeedsClone<A: ::core::clone::Clone, B>(pub PhantomData<(A, B)>);

    /// 9261: the field names the `Self` of this nested struct and uses a generic whose bound names
    /// it. With a relative path it would be an entry for any type, whose impl would be
    /// `impl<__S, T: AsRef<__S>> Repeater<..> for () { type Type = NeedsClone<__S, T>; }`: E0277 in
    /// this crate (`__S: Clone` is not known), the limitation of the Leaker. The way out is an
    /// absolute path: the type is copied as written, with the `Self` of the copy, and has no impl;
    /// `rel` is an entry beside it.
    #[prop_leak_accept(id = 9261, prelude = true, scope = "nested")]
    pub struct AbsoluteField<T: ::core::convert::AsRef<Self>> {
        pub needs: ::type_leak_test_leaker::kinds::NeedsClone<Self, T>,
        pub rel: Rel,
    }

    /// The field needs `AbsoluteField<T>: Clone`.
    impl<T: ::core::convert::AsRef<AbsoluteField<T>>> ::core::clone::Clone for AbsoluteField<T> {
        fn clone(&self) -> Self {
            unimplemented!()
        }
    }

    /// 9290 (the test macro's `defaults_check()`): the default `Defd<T>` is an entry for the
    /// implementor, since the bound of `T` names `Self` and fixes `Output` through it (`&'h Self`).
    /// The Referrer's use site leaves the default out (`inst(2)`), and the macro checks that the
    /// arguments it completes are the defaults that rustc takes. The completed default names the
    /// host (`<Host as Repeater<..>>::Type`), which needs the bound for the host to normalize, and
    /// the check for any implementor needs the bound for `__X`: in one function they fix `Output`
    /// twice (`&__X` and `&Host`, E0284), so the macro checks them in two. The second copy is for
    /// an unsized host (`dyn Host`).
    #[prop_leak(id = 9290, prelude = true)]
    pub trait SelfFixedDefault<T: for<'h> ::core::ops::Fn(&'h u8) -> &'h Self, U = Defd<T>> {
        fn get(&self, t: T, u: U);
    }
}

/// Fixture 9283 (request 20): the entries of a `pub` item's own `Self` have impls that write the
/// type for `Self` and are for `()` (`SelfRequirement::Public`), so the Referrer's crate copies
/// them with no host, also those of the items of `hidden`, which it cannot name. `Self: 'a` and the
/// outlives bounds that rustc infers for the type (`T: 'a` for `&'a [T; N]`) are in the arguments.
/// `Iter9283` is `pub`, but its field `Iter<'a, T>` may make rustc infer bounds that the Leaker
/// cannot see: its impls are for the type, and the copy gives the type as the host. The impls of the
/// private `Priv9283` are for its type too (an impl for `()` that names it would be E0446), and
/// this crate copies it with the host.
pub mod p9283 {
    use type_leak_test_macro::leak_type;

    pub struct Rel<T: ?Sized>(pub ::core::marker::PhantomData<T>);
    pub struct Wrap<T: ?Sized>(pub ::core::marker::PhantomData<T>);

    mod hidden {
        use super::{Rel, Wrap};
        use type_leak_test_macro::leak_type;

        #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9283)]
        pub struct Pub9283<'a, T: Clone, const N: usize> {
            pub me: Rel<Self>,
            pub by_ref: &'a Wrap<Self>,
            pub t: &'a [T; N],
        }

        /// A `?Sized` parameter, in `Self: 'a` too, and a const of a slot.
        #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9283)]
        pub enum PubEnum9283<'a, T: ?Sized, const B: bool> {
            A(&'a T),
            B(&'a Wrap<Self>),
            C(Rel<Self>),
        }
    }

    /// The types of the fields of the items of `hidden`, which the Referrer's crate cannot name.
    pub type PubMe9283<'a, T, const N: usize> = Rel<hidden::Pub9283<'a, T, N>>;
    pub type PubByRef9283<'a, T, const N: usize> = &'a Wrap<hidden::Pub9283<'a, T, N>>;
    pub type PubEnumB9283<'a, T, const B: bool> = &'a Wrap<hidden::PubEnum9283<'a, T, B>>;
    pub type PubEnumC9283<'a, T, const B: bool> = Rel<hidden::PubEnum9283<'a, T, B>>;

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9283)]
    pub struct Iter9283<'a, T> {
        pub it: ::core::slice::Iter<'a, T>,
        pub me: Rel<Self>,
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9283)]
    #[allow(dead_code)]
    struct Priv9283<T> {
        me: Rel<Self>,
        t: T,
    }

    /// The copy of `Priv9283`, where `Rel` is not in scope, with the host.
    #[allow(dead_code)]
    mod copies {
        __tl_type_Priv9283!(copy [super::Priv9283<T>] {
            struct Priv9283<T> {
                me: Rel<Self>,
                t: T,
            }
        });

        /// The field has the type of the original's.
        fn same<T>(copy: Priv9283<T>) -> super::Rel<super::Priv9283<T>> {
            copy.me
        }
    }
}

/// Fixture 9305: a generic copy with an entry takes a built-in derive. rustc refuses `derive` on an
/// item with a type parameter and a type macro, which an entry was.
pub mod p9305 {
    use type_leak_test_macro::leak_type;

    #[derive(Debug, PartialEq)]
    pub struct Local9305<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9305)]
    pub struct Derive9305<T> {
        pub a: Local9305<T>,
        pub t: T,
    }
}

/// Fixture 9306 (#22 W1, F157): traits whose entries need `Self`, copied for a trait object host
/// with no lifetime bound (`dyn Shape9306`). The host is written as given, but the `&'a Self` that
/// `Self: 'a` adds to the arguments of an entry has `+ 'static`, what it means in the impl.
pub mod p9306 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak;

    pub trait Shape9306 {}

    pub struct Rel<T: ?Sized>(pub PhantomData<*const T>);

    pub struct Wrap<'a, T: ?Sized + 'a>(pub PhantomData<&'a T>);

    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::p9306,
    )]
    pub trait Plain9306 {
        fn rel(&self) -> Rel<Self>;
    }

    impl Plain9306 for dyn Shape9306 {
        fn rel(&self) -> Rel<Self> {
            Rel(PhantomData)
        }
    }

    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::p9306,
    )]
    pub trait Hosted9306<'a>
    where
        Self: 'a,
    {
        fn me(&self) -> Wrap<'a, Self>;
    }

    impl<'a> Hosted9306<'a> for dyn Shape9306 {
        fn me(&self) -> Wrap<'a, Self> {
            Wrap(PhantomData)
        }
    }
}

/// Fixture 9307 (F139): where predicates that hold leaked types. `Pair9307<T, T>: Clone` needs
/// `T: Clone` (derived), `Pair9307<T, T>: PartialEq<Cl9307<T>>` links two entries and needs
/// `T: PartialEq`, and `SelfNamed9307` is declared with a predicate on itself. Each such type is
/// copied as written, with an error that the macro vouches for (`accept = true`): this crate builds,
/// and the copies build where the paths resolve. The first two fail to build on the code before the
/// fix (E0277 in the copy).
pub mod p9307 {
    use type_leak_test_macro::leak_type;

    #[derive(Clone)]
    pub struct Pair9307<A, B>(pub A, pub B);

    pub struct Cl9307<T>(pub T);

    impl<T: PartialEq> PartialEq<Cl9307<T>> for Pair9307<T, T> {
        fn eq(&self, other: &Cl9307<T>) -> bool {
            self.0 == other.0 && self.1 == other.0
        }
    }

    pub struct Held9307<T>(pub T);

    pub trait Named9307 {}

    pub struct SelfNamed9307<T>(pub T)
    where
        Self: Named9307;

    impl<T: Clone> Named9307 for SelfNamed9307<T> {}

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9307, accept = true)]
    pub struct Clones9307<T>
    where
        Pair9307<T, T>: Clone,
    {
        pub cl: Cl9307<T>,
        pub p: Pair9307<T, T>,
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9307, accept = true)]
    pub struct Compares9307<T>
    where
        Pair9307<T, T>: PartialEq<Cl9307<T>>,
    {
        pub cl: Cl9307<T>,
        pub p: Pair9307<T, T>,
        pub h: Held9307<T>,
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9307, accept = true)]
    pub struct Uses9307<T>
    where
        SelfNamed9307<T>: Named9307,
    {
        pub w: SelfNamed9307<T>,
        pub cl: Cl9307<T>,
    }
}

/// Fixture 9308 (F140, #22 W2): methods whose inputs name `Self` and whose output is elided, copied
/// for a host that has a lifetime. Elision does not count the lifetimes of `Self`, but those of the
/// host: the copy names the output's lifetime as one of the method. It fails to build on the code
/// before the fix (E0106 in the copy).
pub mod p9308 {
    use core::marker::PhantomData;
    use type_leak_test_macro::{leak, leak_type};

    pub struct Held9308<'a, T>(pub PhantomData<(&'a (), T)>);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9308)]
    impl<'a, T> Held9308<'a, T> {
        pub fn first(x: Self, y: &u8) -> &u8 {
            let _ = x;
            y
        }
        #[allow(unknown_lints, mismatched_lifetime_syntaxes)]
        pub fn next(x: Self, mut y: ::core::slice::Iter<u8>) -> &u8 {
            let _ = x;
            y.next().unwrap()
        }
    }

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9308)]
    pub trait Pick9308 {
        fn pick(x: Self, y: &u8) -> &u8;
    }
}

/// Fixture 9309 (F141, #22 R3): an entry that adds a lifetime to the inputs of a method whose
/// output is elided. The Leaker reported it (`ElidedLifetime`), so this crate failed to build on
/// the code before the fix; the copy names the output's lifetime as one of the method.
pub mod p9309 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak_type;

    pub struct Rel9309<T>(pub PhantomData<T>);

    pub struct Held9309<'a, T>(pub PhantomData<(&'a (), T)>);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9309)]
    impl<'a, T> Held9309<'a, T> {
        pub fn pick(x: Rel9309<Self>, y: &u8) -> &u8 {
            let _ = x;
            y
        }
    }
}

/// Fixture 9310 (F142): a trait whose method takes a value of its parameter and elides its output,
/// implemented in the Referrer's crate for an argument with a lifetime through `complete_args()`.
/// It fails to build on the code before the fix (E0106 in the impl).
pub mod p9310 {
    use type_leak_test_macro::leak;

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9310)]
    pub trait Take9310<T> {
        fn take(self, x: T, y: &u8) -> &u8;
    }
}

/// Fixture 9311 (F143, #22 R1): a `Self: 'a` beside `T: 'a` in an impl. It gave `'a` and so the
/// self type's context `Self`, a `BoundCycle`: this crate failed to build on the code before the
/// fix. Now only the entries that name `Self` need the host: the copies of `Pair9311`'s method with
/// no host and of `Ask9311`'s method for a type that does not implement it build (E0277 before).
/// `Wrap9311<'a, T>` in `Pair9311` takes `T: 'a` from `Self: 'a` (E0309 in the impl of the
/// Repeater without it).
pub mod p9311 {
    use core::marker::PhantomData;
    use type_leak_test_macro::{leak, leak_type};

    pub struct Rel9311<T: ?Sized>(pub PhantomData<*const T>);

    pub struct Wrap9311<'a, T>(pub &'a T);

    pub struct Held9311<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9311)]
    impl<'a, T: 'a> Held9311<T>
    where
        Self: 'a,
    {
        pub fn me(&'a self) -> Rel9311<&'a Self> {
            Rel9311(PhantomData)
        }
        pub fn wrap(&'a self) -> Wrap9311<'a, T> {
            Wrap9311(&self.0)
        }
    }

    pub struct Pair9311<T>(pub T, pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9311)]
    impl<'a, T> Pair9311<T>
    where
        Self: 'a,
    {
        pub fn first(&'a self) -> Wrap9311<'a, T> {
            Wrap9311(&self.0)
        }
    }

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9311)]
    pub trait Ask9311<'a, T: 'a>
    where
        Self: 'a,
    {
        fn ask(&self) -> Rel9311<&'a T>;
    }
}

/// Fixture 9312 (ISSUES #22 L1, F5): an impl of a struct whose fields infer `T: 'a`. The self type
/// was an entry, whose Repeater impl had no `T: 'a`: this crate failed to build (E0309) on the code
/// before the self-type step. Now the self type is no entry; `Wrap9312<T>` is.
pub mod p9312 {
    use type_leak_test_macro::leak_type;

    pub struct MyTypeR9312<'a, T>(pub &'a T);

    pub struct Wrap9312<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9312)]
    impl<'a, T> MyTypeR9312<'a, T> {
        pub fn len(&self) -> usize {
            1
        }
        pub fn is_empty(&self) -> bool {
            false
        }
        pub fn wrap(&self) -> Wrap9312<&'a T> {
            Wrap9312(self.0)
        }
    }
}

/// Fixture 9313 (F144, ISSUES #22 L2): `&'a MyType9313<T>` implies `T: 'a`, which the context of
/// `Rel9313<Self>` now has. The copy on another type writes `T: 'a`: it did not find the entry
/// before, and wrote `Rel9313<Self>` as written (E0412 in the Referrer's crate).
pub mod p9313 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak_type;

    pub struct Rel9313<T: ?Sized>(pub PhantomData<*const T>);

    pub struct MyType9313<T>(pub T);

    pub trait TrL9313<'a> {
        type O: ?Sized;
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9313)]
    impl<'a, T> ::type_leak_test_leaker::p9313::TrL9313<'a> for &'a MyType9313<T> {
        type O = Rel9313<Self>;
    }
}

/// Fixture 9324 (F155): a `pub` struct and an impl of it, analyzed by one Leaker. The copy of the
/// impl nested in a module kept `Rel9324<Self>` as written, which the Referrer's crate cannot name.
pub mod p9324 {
    use core::marker::PhantomData;

    pub struct Rel9324<T: ?Sized>(pub PhantomData<*const T>);

    pub struct Wrap9324<T: ?Sized>(pub PhantomData<*const T>);

    type_leak_test_macro::shared_leak! {
        id = 9324;
        items [
            pub struct Pub9324(pub Wrap9324<Self>);
            impl Pub9324 {
                pub fn get(&self) -> Rel9324<Self> {
                    unimplemented!()
                }
            }
        ];
    }
}

/// Fixture 9325: the method of fixture 9310 declares `'__tl_s0` itself. The impl that the Referrer's
/// crate writes through `complete_args()` declared it twice (E0403).
pub mod p9325 {
    use type_leak_test_macro::leak;

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9325)]
    pub trait Take9325<T> {
        fn take<'__tl_s0>(self, x: T, y: &u8) -> &u8;
    }
}

/// Fixture 9314 (F145): an impl for a trait object of two bounds, with `Self: 'a`. The macro
/// panicked on the code before the fix, so this crate failed to build. `T: 'a` comes from `Self:
/// 'a` (E0309 in the impl of the Repeater without it).
pub mod p9314 {
    use type_leak_test_macro::leak_type;

    pub struct Wrap9314<'a, T>(pub &'a T);

    pub trait Foo9314<T> {}

    pub trait TrL9314<'a> {
        type O;
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9314)]
    impl<'a, T> ::type_leak_test_leaker::p9314::TrL9314<'a> for dyn Foo9314<T> + Send
    where
        Self: 'a,
    {
        type O = Wrap9314<'a, T>;
    }
}

/// Fixture 9315 (F146): `MyType9315<&'a T::Item, T>` implies `T::Item: 'a`, which the context of
/// `Rel9315<Self>` now has. The copy on another type writes it: it did not find the entry before,
/// and wrote `Rel9315<Self>` as written (E0412 in the Referrer's crate).
pub mod p9315 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak_type;

    pub struct Rel9315<T: ?Sized>(pub PhantomData<*const T>);

    pub struct MyType9315<A, B>(pub A, pub B);

    pub trait TrL9315<'a> {
        type O: ?Sized;
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9315)]
    impl<'a, T: Iterator> ::type_leak_test_leaker::p9315::TrL9315<'a> for MyType9315<&'a T::Item, T> {
        type O = Rel9315<Self>;
    }
}

/// Fixture 9316 (F147): `'static` in the entries of methods, of a trait, and in `where Self:
/// 'static`. The Repeater's impls had no `T: 'static` (or `Self: 'static`), so this crate failed to
/// build (E0310) on the code before the fix.
pub mod p9316 {
    use core::marker::PhantomData;
    use type_leak_test_macro::{leak, leak_type};

    pub struct Rel9316<T: ?Sized>(pub PhantomData<*const T>);

    pub struct RelS9316<T: 'static>(pub PhantomData<T>);

    pub struct Held9316<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9316)]
    impl<T> Held9316<T> {
        pub fn pin(x: Rel9316<&'static T>) -> Rel9316<&'static T> {
            x
        }
        pub fn me(&self) -> Rel9316<&'static Self> {
            Rel9316(PhantomData)
        }
    }

    pub struct Pinned9316<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9316)]
    impl<T> Pinned9316<T>
    where
        Self: 'static,
    {
        pub fn get(x: RelS9316<T>) -> RelS9316<T> {
            x
        }
    }

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9316)]
    pub trait Tr9316<T> {
        fn take(&self, x: Rel9316<&'static T>);
        fn me(&self) -> Rel9316<&'static Self>;
    }
}

/// Fixture 9317 (F148): a trait method whose elided output takes the lifetime that only
/// `Rel9317<'x>` keeps. The copy had `'x` only in a projection (E0195 in the Referrer's crate) on
/// the code before the fix; now `Rel9317<'x>` is an error, vouched for, and written as written.
// The output elides the lifetime that the input names, on purpose.
#[allow(unknown_lints, mismatched_lifetime_syntaxes)]
pub mod p9317 {
    use type_leak_test_macro::leak_type;

    pub struct Rel9317<'x>(pub &'x u8);

    pub trait Tr9317 {
        fn m<'x>(y: Rel9317<'x>) -> &u8;
    }

    pub struct S9317;

    #[leak_type(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::p9317,
        accept = true
    )]
    impl ::type_leak_test_leaker::p9317::Tr9317 for S9317 {
        fn m<'x>(y: Rel9317<'x>) -> &u8 {
            y.0
        }
    }
}

/// Fixture 9318 (F149): elided outputs whose lifetime the copy has only in a projection (`get`:
/// rustc before about 1.65 leaves it unconstrained, E0581) or not at all (`pin`, `'static`: E0106
/// in the Referrer's crate on the code before the fix).
// The output elides the lifetime that the input names, on purpose.
#[allow(unknown_lints, mismatched_lifetime_syntaxes)]
pub mod p9318 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak_type;

    pub struct Rel9318<T: ?Sized>(pub PhantomData<*const T>);

    pub struct Wrap9318<'x>(pub &'x u8);

    pub struct Held9318<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9318)]
    impl<T> Held9318<T> {
        pub fn get<'x>(y: Wrap9318<'x>) -> &u8 {
            y.0
        }
        pub fn pin(x: Rel9318<&'static T>) -> &u8 {
            let _ = x;
            &7
        }
    }
}

/// Fixture 9319 (F150): an `impl Trait` argument with a lifetime beside an elided output. The copy
/// of `Rel9319<T>` adds `'b` to the inputs, and kept `-> &u8` (E0106 in the Referrer's crate) on
/// the code before the fix.
pub mod p9319 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak_type;

    pub struct Rel9319<T>(pub PhantomData<T>);

    pub struct W9319<'b, T>(pub &'b T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9319)]
    impl<'b, T: 'b> W9319<'b, T> {
        pub fn m<'a>(x: impl Sized + 'a, y: &u8, z: Rel9319<T>) -> &u8 {
            let _ = (x, z);
            y
        }
    }
}

/// Fixture 9320 (F151): a method lifetime in the bound of an `impl Trait` argument, beside a leaked
/// type that names it. The Leaker reported `UnconstrainedLifetime`, so this crate failed to build
/// on the code before the fix.
pub mod p9320 {
    use type_leak_test_macro::leak_type;

    pub struct Rel9320<'x>(pub &'x u8);

    pub trait Q9320<'x> {}

    impl<'x> Q9320<'x> for u8 {}

    pub trait Tr9320 {
        fn m<'x>(a: impl Q9320<'x>, y: Rel9320<'x>) -> &'x u8;
    }

    pub struct S9320;

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9320)]
    impl ::type_leak_test_leaker::p9320::Tr9320 for S9320 {
        fn m<'x>(a: impl ::type_leak_test_leaker::p9320::Q9320<'x>, y: Rel9320<'x>) -> &'x u8 {
            let _ = a;
            y.0
        }
    }
}

/// Fixture 9321 (F153): the type of a where predicate (copied as written, vouched for) in the bound
/// of an `impl Trait` too, where it is an entry now, whose Repeater impl builds (a qualified path
/// keeps the rule's vouching from removing it). It had a second error on the code before the fix.
pub mod p9321 {
    use type_leak_test_macro::leak_type;

    #[derive(Clone)]
    pub struct Rel9321<T>(pub T);

    pub trait Tr9321<X> {}

    impl<X> Tr9321<X> for u8 {}

    pub struct S9321<T>(pub T);

    #[leak_type(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::p9321,
        accept = true
    )]
    impl<T: Iterator> S9321<T>
    where
        Rel9321<<T as Iterator>::Item>: Clone,
    {
        pub fn f(
            x: impl ::type_leak_test_leaker::p9321::Tr9321<Rel9321<<T as Iterator>::Item>>,
        ) -> usize {
            let _ = x;
            1
        }
    }
}

/// Fixture 9322 (F156): `<Rel9322>::N` in an array length, an inherent const that the Repeater's
/// impl writes as written. It was an `UnknownTrait` error ("an associated type with no trait"), so
/// this crate failed to build on the code before the fix.
pub mod p9322 {
    use type_leak_test_macro::leak_type;

    pub struct Rel9322;

    impl Rel9322 {
        pub const N: usize = 2;
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9322)]
    pub struct S9322 {
        pub a: [u8; <Rel9322>::N],
    }
}

/// Fixture 9326 (F157): a trait object host of a trait with a lifetime bound of its own
/// (`Inner9326<'a>: 'a`), for an entry that needs no `Self: 'a`. The host was written with `+
/// 'static`, which is not the impl's `dyn Inner9326<'a>` (`+ 'a`): the Referrer's crate failed to
/// build.
pub mod p9326 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak;

    pub trait Inner9326<'a>: 'a {}

    pub struct Rel<T: ?Sized>(pub PhantomData<*const T>);

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9326)]
    pub trait Plain9326<'a> {
        fn rel(&self) -> Rel<Self>;
    }

    impl<'a> Plain9326<'a> for dyn Inner9326<'a> {
        fn rel(&self) -> Rel<Self> {
            Rel(PhantomData)
        }
    }
}

/// Fixture 9327 (F158): elided outputs that take `'static` from an entry, in traits whose copies
/// show another lifetime in the inputs: the trait's `'a` (with `Self` or with `T: 'a`), or the
/// method's `'x`. The copy kept `-> &u8`, which took it (E0308 in the Referrer's crate) on the code
/// before the fix.
// The output elides the lifetime that the input names, on purpose.
#[allow(unknown_lints, mismatched_lifetime_syntaxes)]
pub mod p9327 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak;

    pub struct Rel9327<T: ?Sized>(pub PhantomData<*const T>);

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9327)]
    pub trait Tr9327<'a> {
        fn m(x: Rel9327<&'static Self>) -> &u8;
    }

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9327)]
    pub trait Gen9327<'a, T: 'a> {
        fn m(x: Rel9327<&'static T>) -> &u8;
        fn x<'x, U: 'x>(x: Rel9327<&'static U>) -> &u8;
    }
}

/// Fixture 9328 (F159): defaults whose entry has a generic with a bound that names `Self`. The
/// entry kept the bound, so its impl was for any type with it and the copy wrote the host `Self` in
/// the default: the Referrer's crate failed to build on the code before the fix (E0735).
pub mod p9328 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak_type;

    pub struct Rel9328<T: ?Sized>(pub PhantomData<*const T>);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9328)]
    pub struct Def9328<'a, U: 'a, V: ?Sized = Rel9328<U>>
    where
        U: Fn(&Self) -> &u8,
    {
        pub a: U,
        pub b: &'a V,
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9328)]
    pub enum Pick9328<T: PartialEq<Self>, U = Rel9328<T>> {
        A(T),
        B(U),
    }
}

/// Fixture 9330 (F160): an item in a block of a type, with a generic named like one of the type.
/// The copy wrote `struct L<T>(..)` with the entry of `a`, whose impl needs `T: Clone`: the
/// Referrer's crate failed to build (E0277).
pub mod p9330 {
    use type_leak_test_macro::leak_type;

    pub struct Rel9330<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9330)]
    pub struct S9330<T: Clone> {
        pub a: Rel9330<T>,
        pub b: [u8; {
            #[allow(dead_code)]
            struct L<T>(Rel9330<T>);
            3
        }],
    }
}

/// Fixture 9331 (F160): the own `Self` of an item in a block of a leaked type. The Repeater's impl
/// wrote `S9331<T>` for it, a generic in a constant: this crate failed to build.
pub mod p9331 {
    use core::marker::PhantomData;
    use type_leak_test_macro::leak_type;

    pub struct Rel9331<A: ?Sized, B>(pub PhantomData<*const A>, pub PhantomData<B>);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9331)]
    pub struct S9331<T> {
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
}

/// Fixture 9332 (F160): the own `Self` of an item in a block of a type, in a copy with a host. The
/// copy wrote the host for it, a generic in a constant: the Referrer's crate failed to build.
pub mod p9332 {
    use type_leak_test_macro::leak_type;

    pub struct Rel9332<T>(pub T);

    pub struct S9332<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9332)]
    impl<T> S9332<T> {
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
}

/// Fixture 9333 (F160): an item of a block of a type, named like a leaked path. The copy replaced
/// `Option<Rel9333>` in the block, where `Rel9333` is the block's own: the Referrer's crate failed
/// to build (E0308).
pub mod p9333 {
    use type_leak_test_macro::leak_type;

    pub struct Rel9333;

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9333)]
    pub struct S9333 {
        pub a: Option<Rel9333>,
        pub b: [u8; {
            #[allow(dead_code)]
            struct Rel9333;
            type A = Option<Rel9333>;
            let _x: A = None::<Rel9333>;
            3
        }],
    }
}

/// Fixture 9335 (F160): an item in a block of the default of a parameter, with a generic named
/// like the parameter. `complete_args()` wrote the argument into it (`struct L<T>(u8)`, E0392): the
/// Referrer's crate failed to build.
pub mod p9335 {
    use type_leak_test_macro::leak;

    pub struct Rel9335<T>(pub T);

    pub struct Inner9335;

    #[leak(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9335)]
    pub trait Block9335<
        T,
        D = [u8; {
                #[allow(dead_code)]
                struct L<T>(T);
                3
            }],
    >
    {
        fn rel(&self, x: Rel9335<T>) -> D;
    }

    impl<T> Block9335<T> for Inner9335 {
        fn rel(&self, x: Rel9335<T>) -> [u8; 3] {
            let _ = x;
            [7; 3]
        }
    }
}

/// Fixture 9336 (F161): defaults whose entry needs a bound that names `Self` in a binding. The
/// entry lost the whole bound, so its impl failed: this crate failed to build (E0277).
pub mod p9336 {
    use type_leak_test_macro::leak_type;

    pub struct Wrap9336<T: Iterator>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9336)]
    pub struct Def9336<T: Iterator<Item = Self>, U = Wrap9336<T>>(pub T, pub U);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9336)]
    pub enum Pick9336<T, U = Wrap9336<T>>
    where
        T: Clone + Iterator<Item = Self>,
    {
        A(T),
        B(U),
    }
}

/// Fixture 9337 (F162): traits whose default has a binder and uses a parameter with a bound that
/// names `Self`, copied nested in a module. The copy looked the default up with the trait's `Self`
/// and kept `Rel9337<T>` as written, which the Referrer's crate cannot name (E0412).
pub mod p9337 {
    pub struct Rel9337<T>(pub T);

    type_leak_test_macro::shared_leak! {
        id = 9337;
        items [
            pub trait Ptr9337<T: AsRef<Self>, U = for<'x> fn(&'x Rel9337<T>) -> u8> {
                fn f(&self, u: U) -> u8;
            }
            pub trait Dyn9337<T: AsRef<Self>, U: ?Sized = dyn for<'x> Fn(&'x Rel9337<T>) -> u8> {
                fn g(&self, u: &U) -> u8;
            }
        ];
    }
}

/// Fixture 9338 (F163): a default, and a predicate whose block declares an item with a generic
/// named like the defaulted parameter. The Leaker left the predicate out of the default's entry and
/// the Visitor did not, so the copy wrote `Wrap9338<T>` as written: the Referrer's crate failed to
/// build (E0425).
pub mod p9338 {
    use type_leak_test_macro::leak_type;

    pub trait Len9338<const N: usize> {}

    impl<T, const N: usize> Len9338<N> for T {}

    pub struct Wrap9338<T>(pub T);

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9338)]
    pub struct Def9338<T, U = Wrap9338<T>>(pub T, pub U)
    where
        T: ::type_leak_test_leaker::p9338::Len9338<
            {
                #[allow(dead_code)]
                struct L<U>(U);
                3
            },
        >;
}

/// Fixture 9339 (F164): arrays whose length declares a local named like a generic of the item. The
/// Visitor's context took the local for the generic and missed the entry, so the copy wrote the
/// array as written: the Referrer's crate failed to build (E0433).
pub mod p9339 {
    use type_leak_test_macro::leak_type;

    pub struct Rel9339<T>(pub T);

    impl<T> Rel9339<T> {
        pub const N: usize = 2;
    }

    #[leak_type(helper = crate::__macro, repeater = crate::Repeater, module = crate::p9339)]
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
}

/// Fixture 9340 (F165): an item beside the copy, named like a generic of a method of an item in a
/// block of an entry. The entry was hidden, so the copy wrote `crate::p9340::Rel9340` as written:
/// the Referrer's crate failed to build (E0433).
pub mod p9340 {
    pub struct Rel9340<T>(pub T);

    impl<T> Rel9340<T> {
        pub const N: usize = 2;
    }

    type_leak_test_macro::shared_leak! {
        id = 9340;
        items [
            pub struct U9340;
            pub struct S9340 {
                pub a: [u8; {
                    #[allow(dead_code)]
                    struct L;
                    impl L {
                        #[allow(dead_code)]
                        fn m<U9340>(_: U9340) {}
                    }
                    crate::p9340::Rel9340::<u8>::N
                }],
            }
        ];
    }
}
