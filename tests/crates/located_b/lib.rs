//! The Referrer's side of `located_a`: copies that rustc rejects, because `Self` of the copy (a
//! new trait) or the host does not implement the trait whose impls the entries are in. The test
//! `located` of tests/diagnostic.rs builds it and checks where rustc reports each error: the
//! positions are looked up in this file, so keep the text of the copies as they are, and the
//! phrase that the test searches for (a type of the trait named in the argument, the return value,
//! the field and the predicate) out of comments.
//!
//! The errors are all E0277.

// The predicate of a method of a trait (issue 19): a copy of a trait cannot have it.
type_leak_test_located_a::m::Tr!(copy [Self] {
    pub trait Tr2 {
        fn f(&self)
        where
            Rel<Self>: Sized;
    }
});

// An argument and a return type of a method of a trait.
type_leak_test_located_a::m::Tr!(copy [Self] {
    pub trait Tr3 {
        fn g(&self, x: Rel<Self>) -> u8;
        fn h(&self) -> Rel<Self>;
    }
});

// A host that does not implement the trait: in an argument and in a field.
pub struct Foo;
type_leak_test_located_a::m::Tr!(copy [Foo] {
    pub fn k(x: Rel<Self>) -> u8 {
        let _ = x;
        0
    }
    pub struct Holds(pub Rel<Self>);
});
