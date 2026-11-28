//! The cut and the scan of a copy (`tests/common/scan.rs`, shared with the errors tests), and their
//! tests.

use crate::{is_entry_path, written_by_host};

#[path = "../../common/scan.rs"]
mod scan;

pub(crate) use scan::{cut_item, oracle, unlisted_paths};

#[cfg(test)]
mod tests {
    use super::*;
    use syn::visit_mut::VisitMut;
    use syn::*;
    use template_quote::ToTokens;
    use type_leak::*;

    fn cut(item: Item) -> String {
        cut_item(&item).to_token_stream().to_string()
    }

    fn text(item: Item) -> String {
        item.to_token_stream().to_string()
    }

    #[test]
    fn the_defaults_of_the_parameters_are_cut() {
        let cut_item: Item = parse_quote!(
            struct S<T, U = Rel<T>, const N: usize = { LEN }>(T, U);
        );
        let expected: Item = parse_quote!(
            struct S<T, U, const N: usize>(T, U);
        );
        assert_eq!(cut(cut_item), text(expected));
    }

    #[test]
    fn an_item_that_names_itself_keeps_its_defaults() {
        let item: Item = parse_quote!(
            struct S<T = u8>(Box<S>, T);
        );
        assert_eq!(cut(item.clone()), text(item));
    }

    #[test]
    fn the_default_bodies_and_values_of_a_trait_are_cut() {
        let item: Item = parse_quote!(
            trait Tr<T = Rel> {
                const C: usize = LEN;
                fn f(&self) -> u8 {
                    rel::f()
                }
                fn g(&self);
            }
        );
        let expected: Item = parse_quote!(
            trait Tr<T> {
                const C: usize;
                fn f(&self) -> u8;
                fn g(&self);
            }
        );
        assert_eq!(cut(item), text(expected));
    }

    #[test]
    fn the_bodies_and_values_of_an_impl_are_cut() {
        let item: Item = parse_quote!(
            impl ::p::Tr for ::p::S {
                const C: usize = LEN;
                type A = u8;
                fn f(&self) -> u8 {
                    rel::f()
                }
            }
        );
        let expected: Item = parse_quote!(
            impl ::p::Tr for ::p::S {
                const C: usize = ::core::todo!();
                type A = u8;
                fn f(&self) -> u8 {
                    ::core::todo!()
                }
            }
        );
        assert_eq!(cut(item), text(expected));
    }

    /// The errors of a trait with a relative path in a default body and an elided lifetime in a
    /// signature, and the trait.
    fn analyzed() -> (Vec<ErrorItem>, ItemTrait) {
        let item: ItemTrait = parse_quote!(
            trait Tr {
                fn f(&self) {
                    rel::f();
                }
                fn g(&self) -> Kept<'_>;
            }
        );
        let mut leaker = Leaker::new();
        leaker.check_bodies = true;
        leaker.intern_trait(&item);
        (leaker.into_referrer().errors().to_vec(), item)
    }

    #[test]
    fn the_oracle_finds_what_the_copy_writes_and_finish_did_not_report() {
        let (errors, item) = analyzed();
        let syntax: Vec<String> = errors.iter().map(|e| e.syntax.to_string()).collect();
        assert_eq!(syntax, ["rel :: f", "Kept < '_ >"]);
        let whole = Item::Trait(item);
        // The whole copy writes both, and the visitor recorded none of them.
        let found = oracle(&errors, &[], &whole);
        assert_eq!((found.written, found.misses.len()), (2, 2));
        // It recorded both, or one extra: no miss.
        assert!(oracle(&errors, &errors, &whole).misses.is_empty());
        // The cut copy writes the signature only.
        let cut = cut_item(&whole);
        let found = oracle(&errors, &[], &cut);
        assert_eq!(found.written, 1);
        assert!(found.misses[0].contains("Kept"), "{:?}", found.misses);
        // An error reported though the copy does not write it is no miss.
        assert!(oracle(&errors, &errors[..1], &cut).misses.len() == 1);
        assert!(oracle(&errors, &errors[1..], &cut).misses.is_empty());
    }

    #[test]
    fn the_counter_of_f125_finds_a_relative_path_that_nothing_lists_or_vouches_for() {
        let item: Item = parse_quote!(
            struct S<T: ?Sized, U = Rel<T>, const N: usize = 3>(U, ::p::W<T>, Other<u8>, [u8; N])
            where
                T::Item: Kept;
        );
        let none = |_: &Assumption| false;
        // Neither listed nor vouched for: every relative path that is no generic.
        assert_eq!(
            unlisted_paths(&item, &[], &none, false),
            ["Rel", "Kept", "Other", "u8"]
        );
        // The rule vouches for the primitives.
        let primitive = |a: &Assumption| Rules::new().primitive().allow(a);
        assert_eq!(
            unlisted_paths(&item, &[], &primitive, false),
            ["Rel", "Kept", "Other"]
        );
        // An error lists `Rel` (a relative trait in a bound).
        let mut leaker = Leaker::new();
        leaker.intern_struct(&parse_quote!(
            struct S<T: Rel>(T);
        ));
        let errors = leaker.into_referrer().errors().to_vec();
        assert_eq!(errors.len(), 1);
        assert_eq!(
            unlisted_paths(&item, &errors, &primitive, false),
            ["Kept", "Other"]
        );
        // Only the arguments of the trait of an impl entered with `enter_impl` are read, and the
        // self type of an impl never.
        let imp: Item = parse_quote!(
            impl Tr<Rel> for Own {
                fn f(&self, x: Elsewhere) {}
            }
        );
        assert_eq!(unlisted_paths(&imp, &[], &none, true), ["Rel"]);
        assert_eq!(
            unlisted_paths(&imp, &[], &none, false),
            ["Tr", "Rel", "Elsewhere"]
        );
    }

    /// F125: `trait Tr<T, U = Rel<T>> where T: ::p::Conv<U>` has the entry `Rel<T>` for its default,
    /// and the visitor leaves the default as written (at 1d65975). The counter finds the path of a
    /// copy that does, and none of one that does not.
    #[test]
    fn the_counter_of_f125_reads_the_copy_that_the_visitor_wrote() {
        let item: ItemTrait = parse_quote!(
            trait Tr<T, U = Rel<T>>
            where
                T: ::p::Conv<U>,
            {
                fn f(&self, x: Rel<u8>);
            }
        );
        let mut leaker = Leaker::with_rule(Rules::new().primitive());
        let context = leaker.intern_trait(&item);
        let referrer = leaker.into_referrer();
        assert!(referrer.errors().is_empty());
        let projection = crate::projection(parse_quote!(::p::Repeater), 7);
        let mut copy = item.clone();
        referrer
            .visitor(context, &projection)
            .visit_item_trait_mut(&mut copy);
        let rule = |a: &Assumption| Rules::new().primitive().allow(a);
        let copy = Item::Trait(copy);
        let written = copy.to_token_stream().to_string();
        let left_as_written = unlisted_paths(&copy, &[], &rule, false);
        // The signature's `Rel<u8>` is an entry, whatever the default is.
        assert!(!written.contains("x : Rel"), "{}", written);
        assert_eq!(
            left_as_written.contains(&"Rel".to_string()),
            written.contains("Rel < T >"),
            "{}",
            written
        );
    }
}
