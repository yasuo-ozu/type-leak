//! Crate A of the two-macro example: it defines a trait whose signatures name types that mean
//! something only here (a relative path, a generic wrapper, `Self`), and exports it with
//! `#[export_trait]`, so that `app` can implement it without naming any of those types.

/// The macros, for the `macro_rules!` that `#[export_trait]` writes (`$crate::__macros::..`):
/// the crates that implement the trait need no dependency on the crate of the macros.
#[doc(hidden)]
pub use repo_macros as __macros;
pub use repo_macros::{define_repeater, export_trait, forward};

// The one module that both crates see: the 17 traits `__repeater::Repeater0` .. `Repeater16`
// and the macro `__repeater_proj!`. `#[export_trait]` implements the traits, in this crate, for the types the
// signatures of an exported trait name; the copy in another crate names them through a call of the
// macro. Here it is at the root of this crate, and it is local to it (impls for any type).
// Write it once for all the traits that this crate exports.
//
// `T` of a trait encodes the generics the type uses, and `KEY` is `Projection::key(ENTRY)`: its
// high half is the Leaker's id (here one for each trait), and its low half the entry of that trait.
define_repeater!(__repeater);

/// A type in a sibling module: a relative path (`model::Record`) in the trait below.
pub mod model {
    #[derive(Debug, PartialEq)]
    pub struct Record(pub u32);
}

/// A function that a default body of the trait below calls: a relative path (`helper::len`).
pub mod helper {
    pub fn len<T>(page: &super::Page<T>) -> usize {
        page.0.len()
    }
}

/// A generic wrapper: `Page<K>` uses the generic `K` of the trait.
#[derive(Debug, PartialEq)]
pub struct Page<T>(pub Vec<T>);

/// A trait with the three kinds of types that cannot be copied as they are, and a default body.
#[export_trait]
pub trait Repo<K> {
    type Error;

    /// A generic wrapper of a generic of the trait.
    fn get(&self, key: K) -> Page<K>;
    /// A type of a sibling module.
    fn schema(&self) -> model::Record;
    /// A type that names `Self`.
    fn failures(&mut self) -> Page<Self::Error>;
    /// A generic wrapper of a generic of the method.
    fn many<U>(&self, items: Vec<U>) -> Page<U>;
    /// A default body, which names `helper::len`: an error that `#[export_trait]` reads
    /// (`check_bodies`) and passes on; `#[forward]` cuts the bodies, so it is not reported. `usize`
    /// is no entry: the macro vouches for the primitive types.
    fn count(&self, key: K) -> usize {
        helper::len(&self.get(key))
    }
}

/// A type with a lifetime, for `Bad`.
#[cfg(feature = "bad")]
pub struct Record<'a>(pub &'a str);

/// A trait whose signature cannot be copied: `Record<'_>` has an elided lifetime, and `Clone` is a
/// relative path in a bound. `cargo check -p app --features bad` reports `Record<'_>`, which the
/// impl of `app` writes; it does not write the supertrait.
#[cfg(feature = "bad")]
#[export_trait]
pub trait Bad: Clone {
    fn get(&self, record: Record<'_>);
}

/// A trait with a lifetime parameter, which the copy must write outside the types too (`&'a self`
/// and `-> &'a K` name `'a`), and a default that names a type of this crate.
#[export_trait]
pub trait Store<'a, K: 'a, D = Page<K>> {
    fn get(&self, key: &'a K) -> D;
    fn keep(&'a self) -> &'a K;
}
