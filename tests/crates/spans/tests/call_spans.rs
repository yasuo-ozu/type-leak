//! The location of the call that a copy writes for an entry, and of the `type Type = ..;` of the
//! Repeater impl of an entry.
//!
//! The Visitor replaces a leaked type with a call of the projection macro and gives the call the
//! location of the type (`Span::located_at()`), so that an error of rustc at the call points at the
//! type. The impl of an entry has the location of the leaked type in its `type Type = ..;` too, so
//! that an error at it (E0446, a bound) points at the type. Here the code is parsed from a string,
//! so that every token has a line and a column, and outside a proc macro `located_at()` returns
//! the location it is given. The tests compare the location of each token of the call, or of the
//! item, with the part of the string that it replaces. The names the tokens resolve to are not
//! seen here: `tests/diagnostic.rs` of `type-leak` builds a copy that rustc rejects, and checks
//! where rustc reports it.

mod support;

use proc_macro2::{LineColumn, Span, TokenStream, TokenTree};
use support::location_of;
use syn::spanned::Spanned;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::ToTokens;
use type_leak::*;

fn projection() -> RepeaterModule {
    RepeaterModule::new(parse_quote!(::a::__repeater), 7)
}

/// What a span covers.
fn covered(span: Span) -> (LineColumn, LineColumn) {
    (span.start(), span.end())
}

/// The argument of the method `f` of the trait that `source` is, after `Visitor` wrote the entries
/// of the trait for `source` (a second parse of the same string, which has its own locations).
fn written_input(source: &str, copy: &str) -> Type {
    let item: ItemTrait = parse_str(source).unwrap();
    let mut leaker = Leaker::new();
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    assert!(referrer.errors().is_empty());
    let mut copied: Item = parse_str(copy).unwrap();
    let projection = projection();
    referrer
        .visitor(context, &projection)
        .visit_item_mut(&mut copied);
    let Item::Trait(copied) = copied else {
        panic!("a trait")
    };
    let TraitItem::Fn(method) = &copied.items[0] else {
        panic!("a method")
    };
    let FnArg::Typed(input) = &method.sig.inputs[1] else {
        panic!("an argument")
    };
    (*input.ty).clone()
}

/// Checks the tokens of `call`, a call of the projection macro that replaced the part of `source`
/// at `needle`: the path and the `!` are at the first token of it, and the closing delimiter at the
/// last. If `all_inside`, every token inside, in every group, covers all of it.
fn assert_call_located(call: &Type, source: &str, needle: &str, all_inside: bool) {
    let (start, end) = location_of(source, needle, 0);
    let name = needle.split(|c: char| !c.is_alphanumeric()).next().unwrap();
    let first = location_of(source, name, 0);
    // The last token is a name (`Plain`) or one character (`>`).
    let tail = needle
        .chars()
        .rev()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .count()
        .max(1);
    let last = (
        LineColumn {
            line: end.line,
            column: end.column - tail,
        },
        end,
    );
    let Type::Macro(TypeMacro { mac }) = call else {
        panic!("a call: {}", call.to_token_stream())
    };
    let trees: Vec<TokenTree> = call.to_token_stream().into_iter().collect();
    // `::a::__repeater_proj ! ( .. )`: seven tokens before the group.
    assert_eq!(trees.len(), 8, "{}", call.to_token_stream());
    for tree in &trees[..7] {
        assert_eq!(
            covered(tree.span()),
            first,
            "`{}` of {}",
            tree,
            call.to_token_stream()
        );
    }
    let TokenTree::Group(group) = &trees[7] else {
        panic!("the arguments of the call")
    };
    assert_eq!(covered(group.span()), last, "the closing delimiter");
    assert_eq!(
        covered(mac.delimiter.span().join()),
        last,
        "the delimiter of the macro"
    );
    // The first token of the type is at its start (a guard of `first`).
    assert_eq!(first.0, start);
    if all_inside {
        inside(group.stream(), (start, end));
    }
}

/// Every token of `tokens` covers `whole`, and so does each token of a group in it.
fn inside(tokens: TokenStream, whole: (LineColumn, LineColumn)) {
    for tree in tokens {
        assert_eq!(covered(tree.span()), whole, "`{}`", tree);
        if let TokenTree::Group(group) = tree {
            inside(group.stream(), whole);
        }
    }
}

/// The entry names `Self`, so its host is written; the trait has a lifetime and a const, which make
/// the arguments (`(&'a (), ::a::__repeater_proj!(@const bool B),)`), so the call has a call of the
/// macro inside it.
#[test]
fn a_call_has_the_location_of_the_type_it_replaces() {
    let source = "trait Tr<'a, const B: bool> { fn f(&self, x: Wrap<Self, B>) -> u8; }";
    let copy = "trait Tr<'a, const B: bool> {\n    fn f(&self, x: Wrap<Self, B>) -> u8;\n}";
    let written = written_input(source, copy);
    let text: String = written
        .to_token_stream()
        .to_string()
        .split_whitespace()
        .collect();
    // The call of the entry, with a call for the const inside it.
    assert!(text.contains("__repeater_proj!(@constboolB)"), "{}", text);
    // The four digits, then the host `Self`.
    let at = text.find("__repeater_proj!(").unwrap() + "__repeater_proj!(".len();
    assert!(text[at + 4..].starts_with("Self"), "{}", text);
    assert_call_located(&written, copy, "Wrap<Self, B>", true);
}

/// A type of one token: the macro path, the `!` and the delimiter are all at it.
#[test]
fn a_type_of_one_token_is_the_location_of_the_whole_call() {
    let source = "trait Tr { fn f(&self, x: Plain) -> u8; }";
    let copy = "trait Tr {\n    fn f(&self, x: Plain) -> u8;\n}";
    let written = written_input(source, copy);
    let text: String = written
        .to_token_stream()
        .to_string()
        .split_whitespace()
        .collect();
    assert!(text.contains("__repeater_proj!"), "{}", text);
    assert_call_located(&written, copy, "Plain", true);
}

/// The default of a parameter that a use site omits is written for the site, and is the call of
/// the type of the default in the declaration of the trait. The `Substitute` writes the argument
/// of the site into it, and the call keeps the location of its path and delimiter (the tokens
/// inside are written again, the argument of the site among them).
#[test]
fn the_call_of_a_default_is_at_the_default() {
    let source = "trait Tr<T, U = Wrap<T>> { fn f(&self, x: U) -> T; }";
    let item: ItemTrait = parse_str(source).unwrap();
    let mut leaker = Leaker::new();
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    assert!(referrer.errors().is_empty());
    let args: AngleBracketedGenericArguments = parse_quote!(<u16>);
    let mut substitute = referrer
        .complete_args(context, &args.args, &projection())
        .unwrap();
    let mut ty: Type = parse_quote!(U);
    substitute.visit_type_mut(&mut ty);
    // The argument `u16` is in the arguments of the call, and the call is where `Wrap<T>` is in
    // the declaration.
    let text: String = ty
        .to_token_stream()
        .to_string()
        .split_whitespace()
        .collect();
    assert!(text.contains("__repeater_proj!"), "{}", text);
    assert!(text.contains("u16,"), "{}", text);
    assert_call_located(&ty, source, "Wrap<T>", false);
}

/// The tokens of `type Type = ..;` in the impl of an entry (`type`, `Type`, `=` and `;`) are at the
/// leaked type, and the tokens of the type keep their own locations.
#[test]
fn the_type_item_of_an_impl_is_at_the_leaked_type() {
    let source = "struct S { a: Wrap<u8>, b: Wrap<u8> }";
    let item: ItemStruct = parse_str(source).unwrap();
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let result = leaker.into_referrer();
    let impls = result.repeater_impls(&projection());
    assert_eq!(impls.len(), 1);
    // The first `Wrap<u8>`: the entry is the type of the first field that the Leaker met.
    let (start, end) = location_of(source, "Wrap<u8>", 0);
    let whole = (start, end);
    let imp = ItemImpl::from(impls.into_iter().next().unwrap());
    let ImplItem::Type(item) = &imp.items[0] else {
        panic!("an associated type: {}", imp.to_token_stream())
    };
    assert_eq!(covered(item.type_token.span), whole, "`type`");
    assert_eq!(covered(item.ident.span()), whole, "`Type`");
    assert_eq!(covered(item.eq_token.spans[0]), whole, "`=`");
    assert_eq!(covered(item.semi_token.spans[0]), whole, "`;`");
    // The type is the one of the item: `Wrap`, `<`, `u8` and `>` are where they were written.
    assert_eq!(covered(item.ty.span()), whole, "the type");
    let first = location_of(source, "Wrap", 0);
    let first_token = item.ty.to_token_stream().into_iter().next().unwrap();
    assert_eq!(
        covered(first_token.span()),
        first,
        "the first token of the type"
    );
}
