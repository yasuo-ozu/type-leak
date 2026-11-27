//! The Leaker's crate of `located_b`: a trait with entries that name `Self`, and the Repeater
//! module. See `tests/diagnostic.rs` (`located`).

#[doc(hidden)]
pub use type_leak_test_macro as __macro;

type_leak_test_macro::define_repeater!(pub crate::Repeater);

pub mod m {
    use type_leak_test_macro::leak;

    pub struct Rel<T: ?Sized>(pub ::core::marker::PhantomData<T>);

    /// The impl of each entry is for the implementors of the trait, so a copy where `Self` is no
    /// implementor is rejected by rustc, at the type that the entry replaces.
    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Tr {
        fn f(&self)
        where
            Rel<Self>: Sized;
        fn g(&self, x: Rel<Self>) -> u8;
        fn h(&self) -> Rel<Self>;
    }
}
