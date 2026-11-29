//! The spans of `DigitProjectionError`, and of the `syn::Error` made of it.
//!
//! The code is parsed from a string, so that it has a place (see `tests/diagnostic.rs`), and the
//! span of the error is compared with the place of the part of the string that is at fault. The text
//! of the errors is in `tests/referrer/encode.rs` of `type-leak`. (`DigitProjectionError::NeedsSelf`
//! was removed with `ImplSelf` in format 17, and so was its case.)

mod support;

use support::assert_span_at;
use syn::*;
use type_leak::repeater::{
    DigitProjection, DigitProjectionError, DigitRepeater, Projection, Repeater,
};
use type_leak::*;

fn projection() -> DigitProjection {
    DigitRepeater::new(parse_quote!(crate::__repeater), 17).projection(7)
}

/// The error of completing the arguments in `args` for the parameters in `generics`.
fn args_error(generics: &str, args: &str) -> DigitProjectionError {
    let generics: Generics = parse_str(generics).unwrap();
    let args: AngleBracketedGenericArguments = parse_str(args).unwrap();
    // The scope of the generics, where every path is written as it is: the defaults are what they say.
    let mut leaker = Leaker::with_rule(|_: &Assumption| true);
    let (context, ()) = leaker.enter_generics(&generics, |_| ());
    let referrer = leaker.into_referrer();
    assert!(referrer.errors().is_empty());
    referrer
        .complete_args(context, &args.args, &projection())
        .unwrap_err()
}

/// The error of writing the path through the Repeater for an entry that needs `Self: 'a`, for the
/// type in `source` as `Self`, a trait object without a lifetime bound.
fn unbounded_self_error(source: &str) -> DigitProjectionError {
    let item: ItemTrait = parse_quote!(
        trait Tr<'a> {
            fn f(&self, x: &'a Wrap<Self>);
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    assert!(referrer.errors().is_empty());
    let self_ty: Type = parse_str(source).unwrap();
    let (ix, _, context) = referrer.iter().next().unwrap();
    projection().type_of(&self_ty, context, ix).unwrap_err()
}

/// The error of encoding the const parameter `N` of `generics` for the entry `Wrap<{ N }>`.
fn params_error(generics: &str) -> DigitProjectionError {
    let mut leaker = Leaker::new();
    leaker.enter_generics(&parse_quote!(<const N: u8>), |view| {
        view.visit_type(&parse_quote!(Wrap<{ N }>))
    });
    let referrer = leaker.into_referrer();
    assert!(referrer.errors().is_empty());
    let (entry, _, context) = referrer.iter().next().unwrap();
    // The analysis gives no entry a const without a slot: the context is changed for one.
    let mut context = context.clone();
    context.generics = parse_str(generics).unwrap();
    projection()
        .type_of(&parse_quote!(Self), &context, entry)
        .unwrap_err()
}

/// Every variant, with the source it is parsed from and the part of it that is at fault.
fn errors() -> Vec<(DigitProjectionError, &'static str, &'static str, usize)> {
    vec![
        (
            params_error("<const N: MyIdx>"),
            "<const N: MyIdx>",
            "MyIdx",
            0,
        ),
        (args_error("<T>", "<u8, u16>"), "<u8, u16>", "u16", 0),
        (args_error("<'a, T>", "<u8>"), "<'a, T>", "'a", 0),
        (unbounded_self_error("dyn Tr"), "dyn Tr", "dyn Tr", 0),
        (
            args_error("<T, U = T::Item>", "<::std::vec::IntoIter<u8>>"),
            "<T, U = T::Item>",
            "T::Item",
            0,
        ),
    ]
}

#[test]
fn the_span_of_every_variant_is_the_part_that_is_at_fault() {
    let all = errors();
    assert!(matches!(
        all[0].0,
        DigitProjectionError::UnsupportedConstType(_)
    ));
    assert!(matches!(
        all[1].0,
        DigitProjectionError::UnexpectedArgument(_)
    ));
    assert!(matches!(all[2].0, DigitProjectionError::MissingArgument(_)));
    assert!(matches!(
        all[3].0,
        DigitProjectionError::UnboundedTraitObject(_)
    ));
    assert!(matches!(
        all[4].0,
        DigitProjectionError::AmbiguousAssociatedType(_)
    ));
    for (err, source, needle, nth) in all {
        assert_span_at(err.span(), source, needle, nth);
    }
}

#[test]
fn an_encode_error_is_a_syn_error_at_its_span() {
    for (err, source, needle, nth) in errors() {
        let text = err.to_string();
        let converted: syn::Error = err.into();
        assert_eq!(converted.to_string(), text);
        assert_span_at(converted.span(), source, needle, nth);
    }
}
