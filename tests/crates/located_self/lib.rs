//! A crate whose macro analyzes the generics of a free function with `Leaker::enter_generics()`,
//! where `Self` has no meaning, and the function names `Self`. The Leaker reports nothing for a
//! `Self` that has no relative path around it: rustc reports it (E0411), at the `Self` that the user
//! wrote, in the function that the macro passes on. See `tests/diagnostic.rs` (`located`): the
//! positions are looked up in this file, so keep the three `Self` of the function as they are.

#[type_leak_test_macro::leak_fn_generics]
pub fn f<T: ::core::convert::AsRef<Self>>(a: T, b: &Self) -> Self::Item {
    loop {}
}
