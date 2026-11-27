//! A crate on edition 2015 (`edition = "2015"` in Cargo.toml): its macro emits the checks of
//! `Referrer::assertions()` for the primitive names of an item, `u8` and `str`. rustc reads a path
//! by the edition of its span, so the check must write `::core::primitive::` with the span of the
//! macro, not that of the name: in this crate `::core` would be a path from the crate root. See
//! `tests/diagnostic.rs` (`edition2015`): the feature `shadowed` adds an item whose `u8` is shadowed,
//! and the build must fail there with E0308, at the user's `u8` (keep it the only `u8` in the module
//! `shadowed`).

extern crate type_leak_test_macro;

#[type_leak_test_macro::leak_type(
    helper = crate::unused,
    repeater = crate::unused,
    module = crate::unused
)]
pub struct Plain {
    pub a: u8,
    pub b: &'static str,
}

#[cfg(feature = "shadowed")]
pub mod shadowed {
    #[allow(non_camel_case_types)]
    pub struct u8;

    #[type_leak_test_macro::leak_type(
        helper = crate::unused,
        repeater = crate::unused,
        module = crate::unused
    )]
    pub struct Shadowed {
        pub a: u8,
        pub b: &'static str,
    }
}
