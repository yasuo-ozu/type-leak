//! Crate A of the two-macro example: a trait whose signatures name types that mean something only
//! here (a relative path, a generic wrapper, `Self`), exported with `#[export_trait]` so that `app`
//! can implement it without naming them.

/// For the `macro_rules!` that `#[export_trait]` writes: crates that implement the trait need no
/// dependency on the macros' crate.
#[doc(hidden)]
pub use repo_macros as __macros;
pub use repo_macros::{define_repeater, export_trait, forward};

// The Repeater module, the one thing both crates see: `__repeater::Repeater0` .. `Repeater16` and
// the macro `__repeater_proj!`. `#[export_trait]` implements the traits here for the types that an
// exported trait names; a copy in another crate reaches them through the macro. One module serves
// all the traits of this crate. The high half of a `KEY` is the Leaker's id (one for each trait).
define_repeater!(__repeater);

/// A type in a sibling module: a relative path (`model::Record`).
pub mod model {
    #[derive(Debug, PartialEq)]
    pub struct Record(pub u32);
}

/// Called by a default body: a relative path (`helper::len`).
pub mod helper {
    pub fn len<T>(page: &super::Page<T>) -> usize {
        page.0.len()
    }
}

/// A generic wrapper: `Page<K>` uses the generic `K` of the trait.
#[derive(Debug, PartialEq)]
pub struct Page<T>(pub Vec<T>);

/// A trait with three kinds of types that cannot be copied as written, and a default body.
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
    /// The default body names `helper::len`: `#[export_trait]` reads it (`check_bodies`) and passes
    /// the error on; `#[forward]` cuts the body, so it is not reported. `usize` is no entry.
    fn count(&self, key: K) -> usize {
        helper::len(&self.get(key))
    }
}

/// A type with a lifetime, for `Bad`.
#[cfg(feature = "bad")]
pub struct Record<'a>(pub &'a str);

/// A trait whose signature cannot be copied: `Record<'_>` has an elided lifetime. `cargo check -p
/// app --features bad` reports it. (The relative `Clone` is not reported: the impl does not write
/// the supertrait.)
#[cfg(feature = "bad")]
#[export_trait]
pub trait Bad: Clone {
    fn get(&self, record: Record<'_>);
}

/// A lifetime parameter that the copy writes outside the types too (`&'a self`), and a default that
/// names a type of this crate.
#[export_trait]
pub trait Store<'a, K: 'a, D = Page<K>> {
    fn get(&self, key: &'a K) -> D;
    fn keep(&'a self) -> &'a K;
}
