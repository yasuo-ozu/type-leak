//! The test macro crate, as an ordinary library crate.
//!
//! The subcrates of `tests/ui` (`#[subcrate(::type_leak_ui_shim)]`) use the macros of
//! `tests/crates/macro`, a proc-macro crate. This crate exists because `subcrate` 0.2.3 links only
//! an ordinary library crate as a `::name` dependency of a subcrate, not a proc-macro crate (it says
//! "only ordinary library crates can be used this way"). A library that depends on the proc-macro
//! crate and re-exports it works, and the subcrates reach the macros as `type_leak_ui_shim::macros`.
//! Remove it when `subcrate` takes a proc-macro crate there.

pub use type_leak_test_macro as macros;
