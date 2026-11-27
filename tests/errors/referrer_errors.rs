//! The `Referrer` with its errors: as tokens, the entries, then, if errors remain,
//! `@ [ {error} {error} .. ]`; `assume()`, `finish()` and `ReferrerError`.
//!
//! A Leaker's macro emits the Referrer and the Referrer's macro reads it and decides what to
//! assume. (A "result" below is a Referrer with its errors, as `Leaker::into_referrer()` gives it.)
//!
//! - Without errors: the tokens are those of the entries alone.
//! - With errors: the errors, the entries and the tokens that are written again are the same.
//! - `assume()` drops the same errors before and after the trip.
//! - The tokens after the Referrer are not consumed (a brace group among them is no error: only an
//!   `@` and a bracket group are read), a wrong format tag fails as the Referrer's `Parse` does,
//!   and a malformed `@ [ .. ]` fails with a message of its own.
//! - `finish()` is `Ok`, or a `ReferrerError` with the errors that remain: it reads as a slice, is
//!   a `std::error::Error`, writes a `compile_error!` for each error as tokens (not the serialized
//!   Referrer), and becomes one `syn::Error` for `?`.
//! - The errors of every kind: assuming them changes no entry and no part, and the Referrer reads
//!   back the same (the tests that `ignore()` had and that were not about it).
//!
//! The spans of the errors that are read back are checked by `tests/crates/spans`
//! (`a_serialized_leaker_result_keeps_its_spans`).

use crate::common;
use crate::common::Clean;
use crate::common::Finished;

use common::{allow_every_cause, s, starts_with, AcceptSyntax, Recovered};
use proc_macro2::{Delimiter, Literal, TokenStream, TokenTree};
use std::cell::{Cell, RefCell};
use syn::parse::Parser;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::*;

/// A trait and a struct that go wrong in several ways: a trait in a bound, a path of the standard
/// library in a bound, a type with an elided lifetime, a path of the prelude with one, a trait
/// object, and a trait in an argument. There are entries, a required one and an optional one.
fn with_errors() -> Referrer {
    let tr: ItemTrait = parse_quote!(
        trait Tr<T>: Clone + core::fmt::Debug {
            fn f(&self, a: MyType<'_>, b: Vec<Rel<'_>>, c: Box<dyn RelA + RelB<'_>>) -> Wrap<T>;
            fn g(&self, x: ::foo::X) -> Rel;
        }
    );
    let st: ItemStruct = parse_quote!(
        struct S<T> {
            a: Wrap<T>,
            b: ::p::W<'_, dyn RelTr>,
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_trait(&tr);
    leaker.intern_struct(&st);
    leaker.into_referrer()
}

/// An item with entries and no error.
fn without_errors() -> Referrer {
    let item: ItemTrait = parse_quote!(
        trait Tr<T> {
            fn f(&self, t: T) -> Wrap<T>;
            fn g(&self) -> Rel;
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_trait(&item);
    leaker.into_referrer()
}

/// Parses a result.
fn read(tokens: TokenStream) -> Result<Referrer> {
    parse2(tokens)
}

/// The fields of an error as text: the kind and the tokens of the cause, the reason, the message,
/// and the notes and the help with the tokens they are about.
fn describe(item: &ErrorItem) -> String {
    let notes: Vec<String> = item
        .notes
        .iter()
        .map(|(at, note)| format!("({}) {}", at, note))
        .collect();
    let help = item
        .help
        .as_ref()
        .map(|(at, help)| format!("({}) {}", at, help));
    let paths: Vec<String> = item.assumptions.iter().map(s).collect();
    format!(
        "{} | {:?} | {} | {:?} | {:?} | value {} default {} assumptions {:?}",
        item.syntax.clone(),
        item.reason,
        item.message,
        notes,
        help,
        item.place.in_value,
        item.place.in_default,
        paths
    )
}

fn describe_all(result: &Referrer) -> Vec<String> {
    result.errors().iter().map(describe).collect()
}

/// A result without errors is the tokens of its Referrer and nothing more, and it is read back:
/// `finish()` is Ok and returns a Referrer equal to the original.
#[test]
fn a_result_without_errors_is_written_and_read_back() {
    let result = without_errors();
    assert!(result.errors().is_empty());
    let referrer = result.clone().clean();
    assert_eq!(referrer.iter().count(), 2);
    let tokens = result.to_token_stream();
    assert_eq!(s(&tokens), s(&referrer));
    let read = read(tokens.clone()).unwrap();
    assert!(read.errors().is_empty());
    assert_eq!(s(&read), s(&tokens));
    assert_eq!(read.clean(), referrer);
}

/// A result with several errors is the tokens of its Referrer, then `@` and one bracket group with
/// the tokens of each error in order. It is read back with the same errors, item by item, and a
/// Referrer equal to the original; writing it twice, or writing the one that was read, gives the
/// same tokens.
#[test]
fn a_result_with_errors_is_written_and_read_back() {
    let result = with_errors();
    assert!(result.errors().len() >= 5, "{:?}", describe_all(&result));
    let referrer = result.clone().recovered();

    // The form: the Referrer, then `@`, then one bracket group with one brace group for each error,
    // in the order of `errors()`.
    let tokens = result.to_token_stream();
    let mut list = TokenStream::new();
    for error in result.errors() {
        let group = error.to_token_stream();
        assert_eq!(group.clone().into_iter().count(), 1);
        list.extend(group);
    }
    let mut expected = referrer.to_token_stream();
    expected.extend(quote!(@ [#list]));
    assert_eq!(s(&tokens), s(&expected));
    // And nothing else: the tokens of the Referrer, an `@`, and the bracket group of the errors.
    let trees: Vec<TokenTree> = tokens.clone().into_iter().collect();
    let n = referrer.to_token_stream().into_iter().count();
    assert_eq!(trees.len(), n + 2);
    assert!(matches!(&trees[n], TokenTree::Punct(p) if p.as_char() == '@'));
    match &trees[n + 1] {
        TokenTree::Group(group) => {
            assert_eq!(group.delimiter(), Delimiter::Bracket);
            let groups: Vec<TokenTree> = group.stream().into_iter().collect();
            assert_eq!(groups.len(), result.errors().len());
            assert!(groups.iter().all(
                |tree| matches!(tree, TokenTree::Group(g) if g.delimiter() == Delimiter::Brace)
            ));
        }
        other => panic!("{}", other),
    }
    // It is deterministic.
    assert_eq!(s(&tokens), s(&result.to_token_stream()));
    assert_eq!(s(&tokens), s(&result.clone()));

    let read = read(tokens.clone()).unwrap();
    assert_eq!(describe_all(&read), describe_all(&result));
    for (read, error) in read.errors().iter().zip(result.errors()) {
        assert_eq!(read, error);
        assert_eq!(read.assumptions, error.assumptions);
    }
    assert_eq!(read.clone().recovered(), referrer);
    assert_eq!(s(&read), s(&tokens));
    // `finish()` returns the errors, in order, when some remain.
    let errors = read.finish().unwrap_err();
    assert_eq!(
        errors.iter().map(describe).collect::<Vec<_>>(),
        describe_all(&result)
    );
}

/// Allowing the assumptions of an error and `Rules::std_crates()` drop the same errors after the trip
/// as before it, each step and all of them, and so does writing the rest again. Accepting every
/// error leaves a Referrer that `finish()` returns, equal to the original.
#[test]
fn allowing_after_the_round_trip_drops_the_same_errors() {
    let result = with_errors();
    let referrer = result.clone().recovered();
    let read_back = read(result.to_token_stream()).unwrap();
    let syntax: Vec<TokenStream> = result.errors().iter().map(|e| e.syntax.clone()).collect();

    for syntax in &syntax {
        let (mut before, mut after) = (result.clone(), read_back.clone());
        before = before.accept_syntax(syntax);
        after = after.accept_syntax(syntax);
        assert!(before.errors().len() < result.errors().len());
        assert_eq!(describe_all(&after), describe_all(&before));
    }
    let (mut before, mut after) = (result.clone(), read_back.clone());
    before = before.assume(Rules::new().std_crates());
    after = after.assume(Rules::new().std_crates());
    // `core::fmt::Debug` is the only path that starts with the name of a crate of the library.
    let remaining: Vec<String> = before.errors().iter().map(|e| s(&e.syntax)).collect();
    assert_eq!(remaining.len(), result.errors().len() - 1);
    assert!(!remaining.contains(&"core :: fmt :: Debug".to_string()));
    assert_eq!(describe_all(&after), describe_all(&before));

    // What remains is written and read again, with the same Referrer.
    let rest = read(after.to_token_stream()).unwrap();
    assert_eq!(describe_all(&rest), describe_all(&before));
    assert_eq!(rest.recovered(), referrer);

    let (all, _) = allow_every_cause(read_back);
    assert!(all.errors().is_empty());
    assert_eq!(all.clean(), referrer);
}

/// The path, value and default rules (`Rules::or_if()` and the others) give the same
/// errors on the other side of the trip. A path rule leaves the paths it does not allow in the
/// error, which is serialized with them, so rules given in two macros add up as they do in one.
#[test]
fn the_path_value_and_default_rules_give_the_same_errors_after_the_round_trip() {
    let item: ItemTrait = parse_quote!(
        trait Tr<U = Rel<'_>>: core::fmt::Debug {
            const N: usize = inner::N;
            fn f(&self, a: Box<dyn Rel2<'_> + Send>, b: my::W<'_, Rel3>) {
                let _ = inner::f();
            }
        }
    );
    let config = Rules::new().primitive();
    let mut leaker = Leaker::with_rule(config);
    leaker.check_values = true;
    leaker.check_bodies = true;
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    assert!(result
        .errors()
        .iter()
        .any(|e| e.place.in_value && e.place.in_default));
    assert!(result.errors().iter().any(|e| e.assumptions.len() > 1));
    let read_back = read(result.to_token_stream()).unwrap();
    assert_eq!(describe_all(&read_back), describe_all(&result));

    type Rule = fn(Referrer) -> Referrer;
    let rules: [(&str, Rule); 7] = [
        ("path", |r| r.assume(starts_with(parse_quote!(my)))),
        ("prelude", |r| r.assume(Rules::new().prelude())),
        ("std crates", |r| r.assume(Rules::new().std_crates())),
        ("crate", |r| r.assume(Rules::new().crate_paths())),
        ("primitive", |r| r.assume(Rules::new().primitive())),
        ("values", |r| r.assume(Rules::new().values())),
        ("default", |r| r.assume(Rules::new().defaults())),
    ];
    let mut dropped_something = 0;
    for (name, rule) in rules {
        let (before, after) = (rule(result.clone()), rule(read_back.clone()));
        assert_eq!(describe_all(&after), describe_all(&before), "{}", name);
        if before.errors().len() < result.errors().len()
            || describe_all(&before) != describe_all(&result)
        {
            dropped_something += 1;
        }
        // The rest is written and read again, and a second rule on the other side of that trip
        // gives what both rules give on one side.
        for (second_name, second) in rules {
            let together = second(before.clone());
            let trip = second(read(before.to_token_stream()).unwrap());
            assert_eq!(
                describe_all(&trip),
                describe_all(&together),
                "{} then {}",
                name,
                second_name
            );
        }
    }
    assert!(dropped_something >= 3);
}

/// `finish()` is the only way to the Referrer, and `allow()` drops errors and changes no entry:
/// with every error allowed, `finish()` gives the Referrer that the result wrote before, whatever
/// errors the analysis found.
#[test]
fn allowing_every_error_gives_the_referrer_of_the_analysis() {
    let result = with_errors();
    assert!(!result.errors().is_empty());
    // The tokens of the result start with the tokens of the Referrer.
    let written = result.to_token_stream().to_string();
    let (all, _) = allow_every_cause(result.clone());
    assert!(all.errors().is_empty());
    let referrer = all.clone().clean();
    let own = referrer.to_token_stream().to_string();
    assert!(
        written.starts_with(&own) && written[own.len()..].trim_start().starts_with('@'),
        "{}\n{}",
        written,
        own
    );
    assert_eq!(referrer, result.clone().recovered());
    // The same holds when only some of the errors are allowed first.
    for error in result.errors() {
        let rest = result
            .clone()
            .assume(common::accepting(result.errors(), &error.syntax));
        let (rest, _) = allow_every_cause(rest);
        assert_eq!(rest.clean(), referrer);
    }
}

/// `allow()` takes and returns the result, so it chains; a rule is applied at once, so it may count
/// (through a `Cell`).
#[test]
fn the_rules_chain_and_a_rule_may_count() {
    let result = with_errors();
    let asked = Cell::new(0);
    let seen = RefCell::new(Vec::new());
    let chained = result
        .clone()
        .assume(|_: &Assumption, _: Place| {
            asked.set(asked.get() + 1);
            false
        })
        .assume(|assumption: &Assumption, _: Place| {
            if let Some(path) = assumption.path() {
                seen.borrow_mut().push(s(path));
            }
            false
        })
        .assume(Rules::new().std_crates());
    // The rule is asked about the assumptions of each error: the counting rule saw at least one
    // question for each error.
    assert!(asked.get() >= result.errors().len());
    assert!(seen.borrow().iter().any(|path| path == "Rel"), "{:?}", seen);
    // Chained: the same errors as one call after the other (no rule changes an entry:
    // `allow_changes_no_entry_in_the_referrer_of_finish` of `tests/leaker/external_crates.rs`).
    let one_by_one = result
        .clone()
        .assume(Rules::new().std_crates())
        .assume(Rules::new().external_crates());
    assert_eq!(describe_all(&chained), describe_all(&one_by_one));
}

/// The tokens after the result are left for the caller, whatever they are. A result with errors
/// and one without, and a Referrer (which parses as a result without errors), are each followed by
/// tokens: an ident, a brace group (`#result { item }`, which is no error: only an `@` and a
/// bracket group are read), a group that has the shape of an error (it was read as one without the
/// `@`), an `@` with anything but a bracket group after it, and an empty list.
#[test]
fn the_tokens_after_the_result_are_left_to_the_caller() {
    /// A result, then the rest.
    fn then_rest(input: parse::ParseStream) -> Result<(Referrer, String)> {
        let result: Referrer = input.parse()?;
        let rest: TokenStream = input.parse()?;
        Ok((result, rest.to_string()))
    }
    // The errors and the Referrer that are read back.
    struct Expected(Vec<String>, Referrer);
    let of_result = |result: Referrer| {
        let tokens = result.to_token_stream();
        (tokens, Expected(describe_all(&result), result.recovered()))
    };
    let of_referrer = |result: Referrer| {
        let referrer = result.recovered();
        (referrer.to_token_stream(), Expected(Vec::new(), referrer))
    };
    let error_group = with_errors().errors()[0].to_token_stream();
    // The label, the result as tokens with what it reads back as, what follows it, and what is left
    // of that (all of it, unless the result takes some).
    type Row = (
        &'static str,
        (TokenStream, Expected),
        TokenStream,
        Option<&'static str>,
    );
    let rows: Vec<Row> = vec![
        (
            "an ident and a `;` after the errors",
            of_result(with_errors()),
            quote!(; after),
            None,
        ),
        (
            "an ident and a `;` after a result without errors",
            of_result(without_errors()),
            quote!(; after),
            None,
        ),
        (
            "a brace group after the errors",
            of_result(with_errors()),
            quote!({
                struct Copy;
            }),
            None,
        ),
        (
            "a brace group after a result without errors",
            of_result(without_errors()),
            quote!({
                struct Copy;
            }),
            None,
        ),
        (
            "a group that has the shape of an error",
            of_result(without_errors()),
            error_group.clone(),
            None,
        ),
        (
            "a brace group after the Referrer of a result with errors",
            of_referrer(with_errors()),
            quote!({ item }),
            None,
        ),
        (
            "a brace group after a Referrer",
            of_referrer(without_errors()),
            quote!({ item }),
            None,
        ),
        ("an `@` alone", of_referrer(with_errors()), quote!(@), None),
        (
            "an `@` and an ident before a bracket group",
            of_referrer(with_errors()),
            quote!(@ x [ y ]),
            None,
        ),
        (
            "an `@` and a brace group",
            of_referrer(with_errors()),
            quote!(@ { }),
            None,
        ),
        (
            "an `@` and a paren group",
            of_referrer(with_errors()),
            quote!(@ ( )),
            None,
        ),
        (
            "a bracket group without an `@`",
            of_referrer(with_errors()),
            quote!([]),
            None,
        ),
        (
            "an empty list of errors",
            of_result(without_errors()),
            quote!(@ [ ] after),
            Some("after"),
        ),
    ];
    for (label, (mut tokens, Expected(errors, referrer)), after, rest) in rows {
        tokens.extend(after.clone());
        let (read, left) = then_rest.parse2(tokens).unwrap();
        assert_eq!(describe_all(&read), errors, "{}", label);
        assert_eq!(read.recovered(), referrer, "{}", label);
        // What follows is left as it is, unless the result takes some of it.
        let rest = rest.map_or_else(|| after.to_string(), str::to_string);
        assert_eq!(left, rest, "{}", label);
    }
    // Two results one after the other: the first stops where the second starts.
    let (first, second) = (without_errors(), with_errors());
    let mut tokens = first.to_token_stream();
    tokens.extend(second.to_token_stream());
    let (a, b) = (|input: parse::ParseStream| -> Result<(Referrer, Referrer)> {
        Ok((input.parse()?, input.parse()?))
    })
    .parse2(tokens)
    .unwrap();
    assert!(a.errors().is_empty());
    assert_eq!(describe_all(&b), describe_all(&second));
}

/// The tag is read by the Referrer: a different format, and no tag at all, fail with its message.
#[test]
fn a_wrong_format_tag_fails_as_the_referrer_does() {
    let tokens = with_errors().to_token_stream();
    let mut trees = tokens.into_iter();
    let tag = trees.next().unwrap();
    assert!(matches!(tag, TokenTree::Literal(_)));
    let rest: TokenStream = trees.collect();
    let other = TokenTree::Literal(Literal::string("type-leak-format-15"));
    let unrecognized = TokenTree::Literal(Literal::string("something else"));
    let tagged =
        |tag: TokenTree| -> TokenStream { std::iter::once(tag).chain(rest.clone()).collect() };

    for (tokens, expected) in [
        (tagged(other), "format 15"),
        (tagged(unrecognized), "an unrecognized tag"),
        (rest.clone(), "no format tag"),
    ] {
        let from_result = read(tokens.clone()).unwrap_err().to_string();
        let from_referrer = parse2::<Referrer>(tokens).unwrap_err().to_string();
        assert_eq!(from_result, from_referrer);
        assert!(from_result.contains(expected), "{}", from_result);
        assert!(
            from_result.contains("incompatible type-leak"),
            "{}",
            from_result
        );
    }
}

/// A Referrer parses as a result without errors, and is written again as it was (the tokens after
/// it are left to the caller: see `the_tokens_after_the_result_are_left_to_the_caller`), also the
/// Referrer of a result with errors (a result without errors is
/// `a_result_without_errors_is_written_and_read_back`).
#[test]
fn a_referrer_parses_as_a_result_without_errors() {
    let referrer = with_errors().recovered();
    let tokens = referrer.to_token_stream();
    let read = read(tokens.clone()).unwrap();
    assert!(read.errors().is_empty());
    assert_eq!(s(&read), s(&tokens));
    assert_eq!(read.clean(), referrer);
}

/// An `@ [ .. ]` that holds a token which is not a brace group fails with a message that says what
/// is expected; a brace group that is no error fails with the message of `ErrorItem`'s `Parse`.
#[test]
fn a_malformed_error_list_is_refused() {
    let result = with_errors();
    let referrer = result.clone().recovered().to_token_stream();
    let first = result.errors()[0].to_token_stream();
    let with = |list: TokenStream| -> TokenStream {
        let mut tokens = referrer.clone();
        tokens.extend(quote!(@ [#list]));
        tokens
    };

    for list in [
        quote!(nothing),
        quote!(#first , #first),
        quote!(#first ( #first )),
        quote!(#first [ #first ]),
        quote!(#first x),
    ] {
        let message = read(with(list.clone())).unwrap_err().to_string();
        assert_eq!(
            message, "expected an error `{ .. }` in `@ [ .. ]`",
            "{}",
            list
        );
    }

    let expected = parse2::<ErrorItem>(quote!({ nothing }))
        .unwrap_err()
        .to_string();
    for list in [quote!({ nothing }), quote!(#first { nothing })] {
        let message = read(with(list.clone())).unwrap_err().to_string();
        assert_eq!(message, expected, "{}", list);
        assert!(!message.contains("incompatible type-leak"), "{}", message);
    }

    // The list of the result itself is no such list.
    assert_eq!(
        describe_all(&read(result.to_token_stream()).unwrap()),
        describe_all(&result)
    );
}

/// `finish()` is `Ok` without errors, and `Err` with the errors of `errors()`, in the same order,
/// which are never none.
#[test]
fn finish_gives_the_errors_of_the_result_in_order() {
    assert!(without_errors().finish().is_ok());

    let result = with_errors();
    let expected = result.errors().to_vec();
    assert!(expected.len() > 1);
    let errors: ReferrerError = result.finish().unwrap_err();
    assert_eq!(&*errors, &expected[..]);
    assert_eq!(errors, errors.clone());

    // One error is enough, and the others are not made up.
    let mut leaker = Leaker::new();
    leaker.intern_struct(&parse_quote!(
        struct S(MyType<'_>);
    ));
    let one = leaker.into_referrer().finish().unwrap_err();
    assert_eq!(one.len(), 1);
}

/// `into_vec()`, `Deref` to a slice, and both `IntoIterator`s give the errors in order.
#[test]
fn the_errors_read_as_a_vec_a_slice_and_an_iterator() {
    let expected = with_errors().errors().to_vec();
    let errors = with_errors().finish().unwrap_err();

    // `Deref`: `len()`, `[..]`, `iter()` and `&errors` as a slice.
    fn first_of(slice: &[ErrorItem]) -> &ErrorItem {
        &slice[0]
    }
    assert_eq!(errors.len(), expected.len());
    assert!(!errors.is_empty());
    assert_eq!(errors[0], expected[0]);
    assert_eq!(errors[expected.len() - 1], expected[expected.len() - 1]);
    assert_eq!(first_of(&errors), &expected[0]);
    assert_eq!(
        errors.iter().collect::<Vec<_>>(),
        expected.iter().collect::<Vec<_>>()
    );
    assert_eq!(errors.first(), expected.first());

    // `IntoIterator` for a reference.
    let mut seen = Vec::new();
    for error in &errors {
        seen.push(error.clone());
    }
    assert_eq!(seen, expected);

    // `IntoIterator` by value, and `into_vec()`.
    assert_eq!(
        errors.clone().into_iter().collect::<Vec<ErrorItem>>(),
        expected
    );
    assert_eq!(errors.into_vec(), expected);
}

/// `Display` is the messages of the errors, one on each line.
#[test]
fn a_result_error_displays_the_messages_one_per_line() {
    let errors = with_errors().finish().unwrap_err();
    let messages: Vec<&str> = errors.iter().map(|error| error.message.as_str()).collect();
    assert!(messages.len() > 1);
    assert!(messages.iter().all(|message| !message.contains('\n')));
    assert_eq!(errors.to_string(), messages.join("\n"));
    assert_eq!(errors.to_string().lines().count(), messages.len());

    let mut leaker = Leaker::new();
    leaker.intern_struct(&parse_quote!(
        struct S(MyType<'_>);
    ));
    let one = leaker.into_referrer().finish().unwrap_err();
    assert_eq!(one.to_string(), "use absolute path: 'MyType<'_>'");
}

/// It is a `std::error::Error`: a `Box<dyn Error>`, and `?` into one, hold it.
#[test]
fn a_result_error_is_a_std_error() {
    let errors = with_errors().finish().unwrap_err();
    let boxed: Box<dyn std::error::Error> = Box::new(errors.clone());
    assert_eq!(boxed.to_string(), errors.to_string());
    assert_eq!(boxed.downcast_ref::<ReferrerError>(), Some(&errors));
    assert!(boxed.source().is_none());

    fn analyze() -> std::result::Result<Referrer, Box<dyn std::error::Error>> {
        Ok(with_errors().finished()?)
    }
    let boxed = analyze().unwrap_err();
    assert_eq!(boxed.to_string(), errors.to_string());
    assert_eq!(
        boxed.downcast_ref::<ReferrerError>().map(|e| e.len()),
        Some(errors.len())
    );
}

/// `ToTokens` writes each error's `to_compile_error()`, in order: not the serialized result, which
/// `Referrer` writes.
#[test]
fn a_result_error_writes_the_compile_errors_as_tokens() {
    let result = with_errors();
    let errors = result.clone().finish().unwrap_err();
    let mut expected = TokenStream::new();
    for error in result.errors() {
        expected.extend(error.to_compile_error());
    }
    assert_eq!(s(&errors), s(&expected));
    assert_eq!(
        errors
            .to_token_stream()
            .to_string()
            .matches("compile_error")
            .count(),
        errors.len()
    );
    // The tokens of the result are the serialized form, which holds an `@` and no `compile_error`.
    assert_ne!(s(&errors), s(&result));
    assert!(!s(&result).contains("compile_error"));
}

/// `syn::Error::from` makes one error with an item for each error, in order, written as the
/// conversion of the error does, so `?` works in a function that returns `syn::Result`.
#[test]
fn a_result_error_becomes_one_syn_error_with_an_item_for_each() {
    let result = with_errors();
    let errors = result.clone().finish().unwrap_err();
    let expected: Vec<String> = result
        .errors()
        .iter()
        .map(|error| Error::from(error.clone()).to_string())
        .collect();

    let combined = Error::from(errors);
    let items: Vec<String> = combined
        .clone()
        .into_iter()
        .map(|e| e.to_string())
        .collect();
    assert_eq!(items.len(), result.errors().len());
    assert_eq!(items, expected);
    assert_eq!(combined.into_iter().count(), result.errors().len());
    // `?` in a function that returns `syn::Result` is issue nine
    // (`tests/findings/downstream_findings.rs`); `map_err(Error::from)` is the same.
    let error = with_errors().finished().map_err(Error::from).unwrap_err();
    assert_eq!(error.into_iter().count(), result.errors().len());
}

// ── the errors of every kind: the copy, the entries and the tokens ──────────────────────────────

/// Takes the trailing comma off the fields and the where predicates, which rustfmt adds to an item
/// in a macro: the copies are compared without it.
struct NoTrailing;

impl syn::visit_mut::VisitMut for NoTrailing {
    fn visit_fields_named_mut(&mut self, fields: &mut FieldsNamed) {
        fields.named.pop_punct();
        syn::visit_mut::visit_fields_named_mut(self, fields);
    }
    fn visit_fields_unnamed_mut(&mut self, fields: &mut FieldsUnnamed) {
        fields.unnamed.pop_punct();
        syn::visit_mut::visit_fields_unnamed_mut(self, fields);
    }
    fn visit_where_clause_mut(&mut self, clause: &mut WhereClause) {
        clause.predicates.pop_punct();
        syn::visit_mut::visit_where_clause_mut(self, clause);
    }
}

/// `item` without the trailing commas that rustfmt may have added.
fn plain(mut item: Item) -> Item {
    syn::visit_mut::VisitMut::visit_item_mut(&mut NoTrailing, &mut item);
    item
}

/// The copy of `item` with `E<ix>` for an entry.
fn copy_of(referrer: &Referrer, top: ContextId, item: &Item) -> Item {
    let mut copy = item.clone();
    let mut visitor = common::visitor(referrer, top, |_, ix, _| {
        parse_str(&format!("E{}", ix.index())).unwrap()
    });
    syn::visit_mut::VisitMut::visit_item_mut(&mut visitor, &mut copy);
    plain(copy)
}

/// The Referrer of `item` and the context of its scope.
fn analyze(item: &Item) -> (Referrer, ContextId) {
    let mut leaker = Leaker::new();
    let top = common::intern_item(&mut leaker, item);
    (leaker.into_referrer(), top)
}

/// The reason and the syntax of each error.
fn errors_of(referrer: &Referrer) -> Vec<(Reason, String)> {
    referrer
        .errors()
        .iter()
        .map(|error| (error.reason, s(&error.syntax)))
        .collect()
}

/// The syntax of the errors.
fn causes(referrer: &Referrer) -> Vec<String> {
    referrer.errors().iter().map(|e| s(&e.syntax)).collect()
}

/// The `EntryId` and the type of each entry.
fn live(referrer: &Referrer) -> Vec<(usize, Type)> {
    referrer
        .iter()
        .map(|(ix, ty, _)| (ix.index(), ty.clone()))
        .collect()
}

/// The Repeater impls, for the Leaker 1, as text.
fn impl_texts(referrer: &Referrer) -> Vec<String> {
    let repeater: Path = parse_quote!(Repeater);
    referrer
        .repeater_impls(&Projection::new(repeater, 1))
        .iter()
        .map(|r| r.to_token_stream().to_string())
        .collect()
}

/// The Referrer as the tokens of another macro read it back.
fn trip(referrer: &Referrer) -> Referrer {
    parse2(referrer.to_token_stream()).unwrap()
}

/// The text of the type `tokens`, as the syntax of an error prints it.
fn ty(tokens: TokenStream) -> String {
    s(&parse2::<Type>(tokens).unwrap())
}

/// `(reason, a type)`.
fn rt(reason: Reason, ty: Type) -> (Reason, String) {
    (reason, s(&ty))
}

/// `(reason, a trait)`.
fn rtr(reason: Reason, path: Path) -> (Reason, String) {
    (reason, s(&path))
}

/// An item, the errors of its analysis, its entries, and its copy once every error is assumed.
struct Row {
    name: &'static str,
    item: Item,
    errors: Vec<(Reason, String)>,
    live: Vec<(usize, Type)>,
    /// The copy, with `E<ix>` for an entry: assuming the errors changes no entry and no part.
    copy: Item,
}

fn rows() -> Vec<Row> {
    use Reason::*;
    vec![
        // A flat conflict: `MyType` is written as it is, `Inner<'_>` has an error of its own, and
        // `Rel` is an entry that the other field uses too.
        Row {
            name: "a flat conflict",
            item: parse_quote!(
                struct S<'a>(MyType<'_, Inner<'_>, Rel>, Rel, &'a u8);
            ),
            errors: vec![
                rt(ElidedLifetime, parse_quote!(MyType<'_, Inner<'_>, Rel>)),
                rt(ElidedLifetime, parse_quote!(Inner<'_>)),
            ],
            live: vec![(0, parse_quote!(Rel)), (1, parse_quote!(&'a u8))],
            copy: parse_quote!(
                struct S<'a>(MyType<'_, Inner<'_>, E0>, E0, E1);
            ),
        },
        // The part has an anchor: the trait object is written as it is inside `::p::W` only.
        Row {
            name: "a part with an anchor",
            item: parse_quote!(
                struct S(::p::W<'_, dyn RelTr<Rel2>, Rel>, ::p::B<dyn RelTr<Rel2>>);
            ),
            errors: vec![rtr(ElidedLifetime, parse_quote!(RelTr<Rel2>))],
            live: vec![
                (0, parse_quote!(::p::B<dyn RelTr<Rel2>>)),
                (1, parse_quote!(Rel)),
                (2, parse_quote!(Rel2)),
            ],
            copy: parse_quote!(
                struct S(::p::W<'_, dyn RelTr<E2>, E1>, E0);
            ),
        },
        // A part that is whole (a trait bound): nothing in it is an entry.
        Row {
            name: "a trait bound",
            item: parse_quote!(
                trait Tr<T: RelTr<Rel>> {
                    fn f(&self) -> Rel;
                }
            ),
            errors: vec![rtr(NotAType, parse_quote!(RelTr<Rel>))],
            live: vec![(0, parse_quote!(Rel))],
            copy: parse_quote!(
                trait Tr<T: RelTr<Rel>> {
                    fn f(&self) -> E0;
                }
            ),
        },
        Row {
            name: "a name that may be a const",
            item: parse_quote!(
                struct S {
                    a: ::p::W<Self::A, LEN>,
                    b: Rel,
                }
            ),
            errors: vec![rt(UnknownKind, parse_quote!(LEN))],
            live: vec![(0, parse_quote!(Rel))],
            copy: parse_quote!(
                struct S {
                    a: ::p::W<Self::A, LEN>,
                    b: E0,
                }
            ),
        },
        // A part that a signature made: it is left as written where the copy would leave the
        // lifetime of the method unconstrained, `f`, and `g` has the entry. (`Rel<u8>`: a bare
        // identifier there would make the part whole, F122.)
        Row {
            name: "a part made by a signature",
            item: parse_quote!(
                trait Tr {
                    fn f<'b>(&self, x: Wrap<'b, Rel<u8>>) -> &'b u8;
                    fn g<'b>(&self, x: Wrap<'b, Rel<u8>>);
                }
            ),
            errors: vec![rt(UnconstrainedLifetime, parse_quote!(Wrap<'b, Rel<u8>>))],
            live: vec![
                (0, parse_quote!(Wrap<'b, Rel<u8>>)),
                (1, parse_quote!(Rel<u8>)),
                (2, parse_quote!(u8)),
            ],
            copy: parse_quote!(
                trait Tr {
                    fn f<'b>(&self, x: Wrap<'b, E1>) -> &'b E2;
                    fn g<'b>(&self, x: E0);
                }
            ),
        },
        Row {
            name: "a projection of Self",
            item: parse_quote!(
                impl ::p::Tr for u8 {
                    type A = u8;
                    fn f(&self, x: Wrap<Self::A, Rel<u8>>, y: Rel<u8>) {}
                }
            ),
            errors: vec![rt(UnknownTrait, parse_quote!(Wrap<Self::A, Rel<u8>>))],
            live: vec![(0, parse_quote!(Rel<u8>)), (1, parse_quote!(u8))],
            copy: parse_quote!(
                impl ::p::Tr for E1 {
                    type A = E1;
                    fn f(&self, x: Wrap<Self::A, E0>, y: E0) {}
                }
            ),
        },
        Row {
            name: "Self in a default",
            item: parse_quote!(
                trait Tr<T, U = Rel<Self, Other<u8>>> {
                    fn f(&self, x: Rel2, y: Other<u8>);
                }
            ),
            errors: vec![rt(DefaultNeedsItself, parse_quote!(Rel<Self, Other<u8>>))],
            live: vec![(0, parse_quote!(Other<u8>)), (1, parse_quote!(Rel2))],
            copy: parse_quote!(
                trait Tr<T, U = Rel<Self, E0>> {
                    fn f(&self, x: E1, y: E0);
                }
            ),
        },
        Row {
            name: "Self in a predicate of a trait",
            item: parse_quote!(
                trait Tr: ::p::Sup<::p::m!(Self)> {
                    fn f(&self, x: Rel2);
                }
            ),
            errors: vec![rt(BoundCycle, parse_quote!(::p::m!(Self)))],
            live: vec![(0, parse_quote!(Rel2))],
            copy: parse_quote!(
                trait Tr: ::p::Sup<::p::m!(Self)> {
                    fn f(&self, x: E0);
                }
            ),
        },
        Row {
            name: "an unprovable bound",
            item: parse_quote!(
                trait Tr<T: ::p::BT1<String>> {
                    type A0;
                    fn m<X>(&self, r: Rel)
                    where
                        X: ::core::convert::Into<Self::A0>;
                }
            ),
            errors: vec![rt(BoundCycle, parse_quote!(Self::A0))],
            live: vec![(0, parse_quote!(Rel)), (1, parse_quote!(String))],
            copy: parse_quote!(
                trait Tr<T: ::p::BT1<E1>> {
                    type A0;
                    fn m<X>(&self, r: E0)
                    where
                        X: ::core::convert::Into<Self::A0>;
                }
            ),
        },
        // The self type of an impl, which a bound that names `Self` cuts: one error (the `Self` of
        // the bound has none, F127). `Other` may be a const, so the self type is whole from the
        // start, with it (F123).
        Row {
            name: "the self type of an impl",
            item: parse_quote!(
                impl<T> S<T, Other>
                where
                    T: ::core::convert::AsRef<::core::option::Option<Self>>,
                {
                    fn g(&self, y: Other) {}
                }
            ),
            errors: vec![rt(BoundCycle, parse_quote!(S<T, Other>))],
            live: vec![(0, parse_quote!(Other))],
            copy: parse_quote!(
                impl<T> S<T, Other>
                where
                    T: ::core::convert::AsRef<::core::option::Option<Self>>,
                {
                    fn g(&self, y: E0) {}
                }
            ),
        },
        // Parts inside parts: each head is written as it is, with an error of its own, and the
        // `Deep<'_>` of the other field has an error of its own too.
        Row {
            name: "parts inside parts",
            item: parse_quote!(
                struct S(Outer<'_, Middle<'_, Deep<'_>>>, Deep<'_>);
            ),
            errors: vec![
                rt(
                    ElidedLifetime,
                    parse_quote!(Outer<'_, Middle<'_, Deep<'_>>>),
                ),
                rt(ElidedLifetime, parse_quote!(Middle<'_, Deep<'_>>)),
                rt(ElidedLifetime, parse_quote!(Deep<'_>)),
                rt(ElidedLifetime, parse_quote!(Deep<'_>)),
            ],
            live: vec![],
            copy: parse_quote!(
                struct S(Outer<'_, Middle<'_, Deep<'_>>>, Deep<'_>);
            ),
        },
        // `N` has no slot, so `Rel` is written as it is with `Local` leaked inside it. The error of
        // `N` has no part and no entry.
        Row {
            name: "a const without a slot",
            item: parse_quote!(
                trait Tr<const N: ::p::Size> {
                    fn f(&self) -> Rel<N, Local>;
                    fn g(&self) -> Other;
                }
            ),
            errors: vec![
                rt(ConstWithoutSlot, parse_quote!(Rel<N, Local>)),
                rt(ConstWithoutSlot, parse_quote!(::p::Size)),
            ],
            live: vec![(0, parse_quote!(Local)), (1, parse_quote!(Other))],
            copy: parse_quote!(
                trait Tr<const N: ::p::Size> {
                    fn f(&self) -> Rel<N, E0>;
                    fn g(&self) -> E1;
                }
            ),
        },
    ]
}

/// Assuming the errors of a row at their places changes no entry and no part: the copy writes each
/// part as written, and what is inside a part that is not whole is analyzed (`Rel` in `MyType<'_,
/// Inner<'_>, Rel>`). A rule that vouches for every assumption at every place also removes the
/// entries that need no `Self` and have only plain types: the copy writes them as written.
#[test]
fn assuming_the_errors_leaves_the_entries_and_the_parts_of_the_table() {
    for row in rows() {
        let (referrer, top) = analyze(&row.item);
        assert_eq!(errors_of(&referrer), row.errors, "{}", row.name);
        assert_eq!(live(&referrer), row.live, "{}", row.name);
        // The assumptions of the errors at their places, and every assumption at every place.
        let recovered = referrer.clone().recovered();
        let all = referrer.assume(|_: &Assumption, _: Place| true);
        assert!(all.errors().is_empty(), "{}", row.name);
        assert_eq!(live(&recovered), row.live, "{}", row.name);
        assert_eq!(
            copy_of(&recovered, top, &row.item),
            plain(row.copy.clone()),
            "{}",
            row.name
        );
        // What stays of the entries is the same, and the copy writes the others as written.
        let left = live(&all);
        assert!(
            left.iter().all(|entry| row.live.contains(entry)),
            "{}",
            row.name
        );
        let mut expected = row.copy.clone();
        for (ix, ty) in &row.live {
            if !left.iter().any(|(known, _)| known == ix) {
                syn::visit_mut::VisitMut::visit_item_mut(
                    &mut AsWritten(format!("E{}", ix), ty.clone()),
                    &mut expected,
                );
            }
        }
        assert_eq!(
            copy_of(&all, top, &row.item),
            plain(expected),
            "{}",
            row.name
        );
    }
}

/// Replaces the type `E<ix>` (the name) by the type it stands for.
struct AsWritten(String, Type);

impl syn::visit_mut::VisitMut for AsWritten {
    fn visit_type_mut(&mut self, ty: &mut Type) {
        match ty {
            Type::Path(TypePath { qself: None, path }) if path.is_ident(&self.0) => {
                *ty = self.1.clone()
            }
            _ => syn::visit_mut::visit_type_mut(self, ty),
        }
    }
}

/// The head of a type with an elided lifetime is written as written once its error is assumed,
/// and the entry inside it is replaced.
#[test]
fn assuming_an_error_replaces_the_entries_inside_its_part() {
    let item: Item = parse_quote!(
        struct S<'a>(MyType<'_, Rel>, Rel, &'a u8);
    );
    let (referrer, top) = analyze(&item);
    assert_eq!(causes(&referrer), [ty(quote!(MyType<'_, Rel>))]);
    assert_eq!(
        copy_of(&referrer.recovered(), top, &item),
        parse_quote!(
            struct S<'a>(MyType<'_, E0>, E0, E1);
        )
    );
}

/// `Rel<Self>` and `Other<Self>` are conflicts that rustc reports in crate A (E0411): no error.
/// `MyType<'_, ..>` around the first is one.
#[test]
fn a_conflict_with_a_self_without_meaning_inside_a_part_is_no_error() {
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(MyType<'_, Rel<Self>>));
        view.visit_type(&parse_quote!(Other<Self>));
    });
    let referrer = leaker.into_referrer();
    assert_eq!(
        errors_of(&referrer),
        [rt(
            Reason::ElidedLifetime,
            parse_quote!(MyType<'_, Rel<Self>>)
        )]
    );
    assert!(live(&referrer.recovered()).is_empty());
}

/// The Referrer of each row reads back with the same errors, entries, impls and copy.
#[test]
fn each_row_reads_back_the_same() {
    for row in rows() {
        let (referrer, top) = analyze(&row.item);
        let back = trip(&referrer);
        assert_eq!(back, referrer, "{}", row.name);
        assert_eq!(
            back.to_token_stream().to_string(),
            referrer.to_token_stream().to_string(),
            "{}",
            row.name
        );
        assert_eq!(back.errors(), referrer.errors(), "{}", row.name);
        assert_eq!(live(&back), live(&referrer), "{}", row.name);
        assert_eq!(impl_texts(&back), impl_texts(&referrer), "{}", row.name);
        assert_eq!(
            copy_of(&back.recovered(), top, &row.item),
            copy_of(&referrer.recovered(), top, &row.item),
            "{}",
            row.name
        );
    }
}

/// Each error reads back as itself, and errors about different syntax differ.
#[test]
fn an_error_reads_back_as_itself() {
    for row in rows() {
        let (referrer, _) = analyze(&row.item);
        for error in referrer.errors() {
            let read: ErrorItem = parse2(error.to_token_stream()).unwrap();
            assert_eq!(&read, error, "{}", row.name);
        }
    }
    let (referrer, _) = analyze(&parse_quote!(
        struct S(Rel<'_>, Rel<'_, u8>);
    ));
    assert_ne!(referrer.errors()[0], referrer.errors()[1]);
}

/// Assuming the path of the inner error drops it alone: the outer error stays, and reads back the
/// same.
#[test]
fn assuming_the_inner_error_keeps_the_outer_one() {
    let item: Item = parse_quote!(
        struct S(Outer<'_, Inner<'_>, Rel>, Rel);
    );
    let (referrer, _) = analyze(&item);
    assert_eq!(referrer.errors().len(), 2);
    let assumed =
        referrer.assume(|a: &Assumption, _: Place| *a == Assumption::Resolves(parse_quote!(Inner)));
    assert_eq!(causes(&assumed), [ty(quote!(Outer<'_, Inner<'_>, Rel>))]);
    let again = trip(&assumed);
    assert_eq!(
        again.to_token_stream().to_string(),
        assumed.to_token_stream().to_string()
    );
}

/// The parser refuses what format 16 wrote for `ignore()`: an entry it removed (`- Type`), the links
/// of an error (`id N`, `part N`, `inner [..]`, `entry N`), and a part whose head alone conflicts.
#[test]
fn the_parser_refuses_the_words_of_ignore() {
    let tag = format!("\"type-leak-format-{}\"", Referrer::FORMAT_VERSION);
    let message = |text: String| -> String {
        parse_str::<Referrer>(&text)
            .err()
            .unwrap_or_else(|| panic!("read: {}", text))
            .to_string()
    };
    assert!(parse_str::<Referrer>(&format!("{} (A, -B, C)", tag)).is_err());
    // An error written as the Leaker writes it reads; with a link, it does not.
    let (referrer, _) = analyze(&parse_quote!(
        struct S(MyType<'_, Inner<'_>>);
    ));
    let text = referrer.to_token_stream().to_string();
    assert_eq!(referrer.errors().len(), 2);
    assert!(
        text.ends_with("assumptions [resolves (Inner)] }]"),
        "{}",
        text
    );
    assert_eq!(trip(&referrer), referrer);
    for (link, word) in [
        ("id 1", "id"),
        ("part 0", "part"),
        ("inner [1]", "inner"),
        ("entry 0", "entry"),
    ] {
        let linked = text.replacen(
            "assumptions [resolves (Inner)] }",
            &format!("assumptions [resolves (Inner)] {} }}", link),
            1,
        );
        assert_eq!(
            message(linked),
            format!("unknown field `{}`", word),
            "{}",
            link
        );
    }
    // A part needs `whole`, a mark, `self_type` or an anchor.
    assert_eq!(
        message(format!("{} [type (MyType<'_>) 0] (Rel)", tag)),
        "a part needs `whole`, `sig (..)`, `self_type` or `in (..)`"
    );
    assert!(
        parse_str::<Referrer>(&format!("{} [type (MyType<'_>) 0 self_type] (Rel)", tag)).is_ok()
    );
}
