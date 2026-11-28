//! UI tests of the errors that rustc reports in what `type-leak` writes: the copies that a Referrer
//! makes and the impls of the Repeater that a Leaker makes.
//!
//! Each test is a `#[subcrate]` module with `should_error` and `should_spanned`: the build script
//! (`build.rs`, `subcrate::build::compile()`) builds the module as a crate of its own and checks what
//! rustc says. Every expectation must hold, or the build of this package fails and prints the
//! diagnostics of rustc. So a plain `cargo build` or `cargo test` at the root of the repository runs
//! the tests (they are not `#[test]` functions), and they hold on the stable channel and on nightly.
//! To see what rustc says for one case, change one of its expectations to a text that is not there:
//! the failure lists the real diagnostics.
//!
//! The macros of the tests are those of `tests/crates/macro`, through `type_leak_ui_shim` (an
//! ordinary library: `subcrate` links only such a crate as a `::name` dependency, not a proc-macro
//! crate).
//!
//! The Visitor of a Referrer writes each entry as a call of a macro of the Leaker's crate, and gives
//! the call the location of the type it replaces. rustc reports an error at such a call at the
//! span of the call, so on rustc 1.94 and newer an error is at the type in the copy (an argument, a
//! return type, a field). Older rustc replaces the span of an expansion of a macro of another crate
//! with the outermost invocation. So the cases that assert such a span are gated with
//! `#[rustversion::..]` above `#[subcrate]`, and `copies_at_the_calls` asserts only the errors, on
//! every rustc. For an older rustc the gate removes the module, and the build helper, which builds
//! every module, skips one that fails there (even if an expectation is wrong: the gate hides it on
//! that rustc). Where the gate keeps the module, a failure is an error of the compile of this
//! package ("carries a `#[rustversion]` gate and did not build"), and the build fails as for the
//! other cases. The impl of an entry (`type Type = ..;`) is written by a macro of the crate of the
//! type, so its span is at the type on every rustc.
//!
//! What stays in `tests/diagnostic.rs` (`located`): a `Self` without meaning that rustc reports at
//! the user's token. That test asserts that the Leaker reports nothing and rustc reports exactly
//! three errors, and the UI tests assert only that an error exists.

use subcrate::subcrate;

// The subcrates use this crate, not this one (a `::name` of `#[subcrate(..)]` is a dependency of the
// package): nothing in the code of this crate names it, and `cargo` on nightly warns of an unused
// dependency.
use type_leak_ui_shim as _;

/// The Leaker's crate of the copies below: a trait whose entries name `Self`, and the Repeater
/// module. The impl of each entry is for the implementors of the trait, so a copy where `Self` is no
/// implementor is rejected by rustc, at the type that the entry replaces.
#[subcrate(::type_leak_ui_shim)]
pub mod leaker {
    pub use type_leak_ui_shim::macros as __macro;

    type_leak_ui_shim::macros::define_repeater!(pub crate::Repeater);

    pub mod m {
        use type_leak_ui_shim::macros::leak;

        pub struct Rel<T: ?Sized>(pub ::core::marker::PhantomData<T>);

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
}

/// The predicate of a method of a trait (issue 19): a copy of a trait cannot have it, as `Self` of
/// the copy is no implementor of `Tr`. rustc reports it at the method, in the code of the copy,
/// whatever its version (it is not at the call). The stable channel reports it also at the bound,
/// `Sized`, and nightly does not (rustc reports one error for a span), so that is not asserted.
#[subcrate(
    leaker,
    should_error = "the trait bound `Self: Tr` is not satisfied",
    should_spanned = "fn f(&self) where Rel<Self>: Sized;"
)]
pub mod copy_with_predicate {
    leaker::m::Tr!(copy [Self] {
        pub trait Tr2 {
            fn f(&self)
            where
                Rel<Self>: Sized;
        }
    });
}

/// The four copies below with a type that an entry replaces, in one crate: the errors that every
/// rustc makes, whatever the span. `Self` of a copy of a trait is no implementor of `Tr` (the
/// argument and the return type), and a host that does not implement it (an argument and a field)
/// is not either.
#[subcrate(
    leaker,
    should_error = "E0277",
    should_error = "the trait bound `Self: Tr` is not satisfied",
    should_error = "the trait bound `Foo: Tr` is not satisfied"
)]
pub mod copies_at_the_calls {
    leaker::m::Tr!(copy [Self] {
        pub trait Tr3 {
            fn g(&self, x: Rel<Self>) -> u8;
        }
    });
    leaker::m::Tr!(copy [Self] {
        pub trait Tr4 {
            fn h(&self) -> Rel<Self>;
        }
    });
    pub struct Foo;
    leaker::m::Tr!(copy [Foo] {
        pub fn k(x: Rel<Self>) -> u8 {
            let _ = x;
            0
        }
    });
    leaker::m::Tr!(copy [Foo] {
        pub struct Holds(pub Rel<Self>);
    });
}

/// An argument of a method of a trait: the span of rustc's error is the type that the entry replaces
/// (not the invocation of the macro), on rustc 1.94 and newer (the release; a nightly of 1.94 may be
/// before the change).
#[rustversion::all(since(1.94), any(stable, beta, since(1.95)))]
#[subcrate(
    leaker,
    should_error = "the trait bound `Self: Tr` is not satisfied",
    should_spanned = "Rel<Self>"
)]
pub mod copy_argument {
    leaker::m::Tr!(copy [Self] {
        pub trait Tr3 {
            fn g(&self, x: Rel<Self>) -> u8;
        }
    });
}

/// A return type of a method of a trait: the span is the type that the entry replaces (see
/// `copy_argument`).
#[rustversion::all(since(1.94), any(stable, beta, since(1.95)))]
#[subcrate(
    leaker,
    should_error = "the trait bound `Self: Tr` is not satisfied",
    should_spanned = "Rel<Self>"
)]
pub mod copy_return {
    leaker::m::Tr!(copy [Self] {
        pub trait Tr4 {
            fn h(&self) -> Rel<Self>;
        }
    });
}

/// An argument of a function with a host (`Foo`) that does not implement the trait: the span is the
/// type that the entry replaces (see `copy_argument`).
#[rustversion::all(since(1.94), any(stable, beta, since(1.95)))]
#[subcrate(
    leaker,
    should_error = "the trait bound `Foo: Tr` is not satisfied",
    should_spanned = "Rel<Self>"
)]
pub mod copy_host_argument {
    pub struct Foo;
    leaker::m::Tr!(copy [Foo] {
        pub fn k(x: Rel<Self>) -> u8 {
            let _ = x;
            0
        }
    });
}

/// A field of a struct with a host (`Foo`) that does not implement the trait: the span is the type
/// that the entry replaces (see `copy_argument`).
#[rustversion::all(since(1.94), any(stable, beta, since(1.95)))]
#[subcrate(
    leaker,
    should_error = "the trait bound `Foo: Tr` is not satisfied",
    should_spanned = "Rel<Self>"
)]
pub mod copy_host_field {
    pub struct Foo;
    leaker::m::Tr!(copy [Foo] {
        pub struct Holds(pub Rel<Self>);
    });
}

/// The impl of an entry that names a type less visible than the Repeater: the macro of the crate
/// writes `impl .. { type Type = Hidden; }`, and `Hidden` is `pub(crate)` in a `pub` trait. rustc
/// reports E0446 at the associated type, and the span is the type in the method that the entry
/// comes from (`Hidden`, after `x: `), not the attribute of the macro, on every rustc.
#[subcrate(
    ::type_leak_ui_shim,
    should_error = "E0446",
    should_error = "crate-private type `Hidden` in public interface",
    should_spanned = "Hidden"
)]
pub mod impl_of_a_hidden_type {
    pub use type_leak_ui_shim::macros as __macro;

    type_leak_ui_shim::macros::define_repeater!(pub crate::Repeater);

    pub mod m {
        use type_leak_ui_shim::macros::leak;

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
}

/// A path that `repeater_definition()` refuses is an error of the macro, at the path.
#[subcrate(
    ::type_leak_ui_shim,
    should_error = "starts with `crate` or `$crate`",
    should_spanned = "a :: Repeater"
)]
pub mod path_of_no_crate_module {
    type_leak_ui_shim::macros::define_repeater!(pub a::Repeater);
}

/// The path that the module gets names no module: the check in the Repeater module is E0433, at the
/// first name that is missing.
#[subcrate(
    ::type_leak_ui_shim,
    should_error = "E0433",
    should_spanned = "nowhere"
)]
pub mod path_to_nothing {
    type_leak_ui_shim::macros::define_repeater!(pub crate::nowhere::Repeater);
}

/// The same with a path that a `macro_rules!` gives with `$crate`.
#[subcrate(
    ::type_leak_ui_shim,
    should_error = "E0433",
    should_spanned = "nowhere"
)]
pub mod dollar_crate_path_to_nothing {
    macro_rules! define {
        () => {
            type_leak_ui_shim::macros::define_repeater!(pub $crate::nowhere::Repeater);
        };
    }
    define!();
}

/// The path names another Repeater module (here one that is written by hand, as a second
/// `define_repeater!` would repeat the name of the macro): E0308, at the last name of the path.
#[subcrate(
    ::type_leak_ui_shim,
    should_error = "E0308",
    should_spanned = "Repeater"
)]
pub mod path_to_another_module {
    pub mod other {
        #[allow(non_snake_case)]
        pub mod Repeater {
            pub trait Repeater0<T: ?Sized, const KEY: u128> {
                type Type: ?Sized;
            }
        }
    }
    type_leak_ui_shim::macros::define_repeater!(pub crate::other::Repeater);
}

/// A crate that denies `unused_qualifications` builds the Repeater module: the check in the module
/// names its traits by paths that the module itself does not need.
#[subcrate(::type_leak_ui_shim)]
pub mod deny_unused_qualifications {
    #![deny(unused_qualifications)]
    type_leak_ui_shim::macros::define_repeater!(pub crate::Repeater);
}

/// The UI checks are made when the package is built; this test shows only that the Leaker's crate of
/// the copies is a real crate, usable from here, and gives `cargo test` something to build and run.
#[cfg(test)]
mod tests {
    #[test]
    fn the_leakers_crate_is_a_real_crate() {
        let _ = crate::leaker::m::Rel::<u8>(::core::marker::PhantomData);
    }
}
