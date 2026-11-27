//! A Leaker's crate whose Repeater impl of an entry is rejected by rustc: the entry names a type
//! that is less visible than the Repeater (E0446, "crate-private type in public interface"). The
//! impl comes from the macro of this crate, and rustc reports the error at the type that the impl
//! leaks, here the argument of the method. See `tests/diagnostic.rs` (`located`, `ui`): the
//! positions are looked up in this file, so keep `Hidden` in the method as it is.

#[doc(hidden)]
pub use type_leak_test_macro as __macro;

type_leak_test_macro::define_repeater!(pub crate::Repeater);

pub mod m {
    use type_leak_test_macro::leak;

    pub(crate) struct Hidden;

    #[leak(
        helper = crate::__macro,
        repeater = crate::Repeater,
        module = crate::m,
    )]
    pub trait Tr {
        fn f(&self, x: Hidden) -> u8;
    }
}
