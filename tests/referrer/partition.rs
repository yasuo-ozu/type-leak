//! The digit partition of the Repeater module: the arms of the macro that `repeater_definition()`
//! writes, against the traits of the impls that `repeater_impls()` writes and the calls that
//! `Projection::of()` writes. Only the public API: the arms are simulated on their tokens.

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::ToTokens;
use std::collections::HashMap;
use syn::*;
use type_leak::*;

/// An arm of the projection macro.
enum Arm {
    /// `([D0 .. $($d:tt)*]; ..) => { <$h as $crate::__repeater::Repeater{class}<..>>::Type };`
    Digits { prefix: Vec<u8>, class: usize },
    /// `(@const PRIM $v:tt) => { BODY };`
    Const { prim: String, body: TokenStream },
}

/// The arms of the macro of the module `__repeater`, in order.
fn arms() -> Vec<Arm> {
    let module = repeater_definition(&parse_quote!(crate::__repeater));
    let items = module.content.expect("the module has items").1;
    let mac = items
        .iter()
        .find_map(|item| match item {
            Item::Macro(mac) if mac.ident.as_ref().map_or(false, |i| i == "__repeater_proj") => {
                Some(mac)
            }
            _ => None,
        })
        .expect("the macro `__repeater_proj`");
    let trees: Vec<TokenTree> = mac.mac.tokens.clone().into_iter().collect();
    // `(matcher) => { body };`: five trees, `=>` being two.
    assert_eq!(trees.len() % 5, 0, "each arm is `(..) => {{ .. }};`");
    trees
        .chunks(5)
        .map(|arm| {
            let (matcher, body) = match (&arm[0], &arm[3]) {
                (TokenTree::Group(m), TokenTree::Group(b)) => (m.stream(), b.stream()),
                _ => panic!("an arm is a matcher, `=>`, a body and `;`"),
            };
            let mut matcher = matcher.into_iter();
            match matcher.next() {
                Some(TokenTree::Group(digits)) if digits.delimiter() == Delimiter::Bracket => {
                    let prefix = digits
                        .stream()
                        .into_iter()
                        .take_while(|tree| matches!(tree, TokenTree::Literal(_)))
                        .map(|tree| tree.to_string().parse().unwrap())
                        .collect();
                    let traits: Vec<usize> = body
                        .into_iter()
                        .flat_map(|tree| match tree {
                            TokenTree::Ident(ident) => ident
                                .to_string()
                                .strip_prefix("Repeater")
                                .and_then(|n| n.parse().ok()),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(traits.len(), 1, "a digit arm names one trait");
                    Arm::Digits {
                        prefix,
                        class: traits[0],
                    }
                }
                Some(TokenTree::Punct(at)) if at.as_char() == '@' => {
                    let words: Vec<String> = matcher.map(|tree| tree.to_string()).collect();
                    assert_eq!(words[0], "const");
                    Arm::Const {
                        prim: words[1].clone(),
                        body,
                    }
                }
                _ => panic!("an arm starts with digits or `@`"),
            }
        })
        .collect()
}

/// The class that the first matching arm gives to `digits`, as rustc tries the arms.
fn first_match(arms: &[Arm], digits: &[u8]) -> usize {
    arms.iter()
        .find_map(|arm| match arm {
            Arm::Digits { prefix, class } if digits.starts_with(prefix) => Some(*class),
            _ => None,
        })
        .expect("an arm matches every string of digits")
}

/// The digits of a call `::a::__repeater_proj!([D0 D1 D2 D3]; ..)`.
fn call_digits(ty: &Type) -> Vec<u8> {
    let mac = match ty {
        Type::Macro(TypeMacro { mac }) => mac,
        _ => panic!("a call: {}", ty.to_token_stream()),
    };
    match mac.tokens.clone().into_iter().next() {
        Some(TokenTree::Group(group)) => group
            .stream()
            .into_iter()
            .map(|tree| tree.to_string().parse().unwrap())
            .collect(),
        _ => panic!("the call starts with its digits"),
    }
}

/// The number of the trait `..::Repeater{N}<..>` that `path` names.
fn trait_class(path: &Path) -> usize {
    let last = path.segments.last().unwrap().ident.to_string();
    last.strip_prefix("Repeater").unwrap().parse().unwrap()
}

/// Text without whitespace, so that tokens compare whatever their spacing.
fn compact(tokens: impl ToTokens) -> String {
    tokens.to_token_stream().to_string().replace(' ', "")
}

#[test]
fn the_arms_split_the_digits_into_17_classes_of_76_or_77() {
    let arms = arms();
    let digit_arms: Vec<&Vec<u8>> = arms
        .iter()
        .filter_map(|arm| match arm {
            Arm::Digits { prefix, .. } => Some(prefix),
            _ => None,
        })
        .collect();
    assert_eq!(digit_arms.len(), 106);
    assert_eq!(digit_arms.iter().filter(|p| p.len() == 2).count(), 34);
    assert_eq!(digit_arms.iter().filter(|p| p.len() == 4).count(), 72);
    // The digit arms come first: a const call fails each of them at its first token.
    assert!(arms[..106]
        .iter()
        .all(|arm| matches!(arm, Arm::Digits { .. })));
    let mut sizes = [0usize; 17];
    for n in 0..1296 {
        let digits: Vec<u8> = (0..4)
            .rev()
            .map(|j| (n / 6usize.pow(j) % 6) as u8)
            .collect();
        sizes[first_match(&arms, &digits)] += 1;
    }
    assert_eq!(sizes[..4], [77; 4]);
    assert_eq!(sizes[4..], [76; 13]);
    // Each string matches one arm only: the arms are a partition, so their order does not matter.
    for n in 0..1296 {
        let digits: Vec<u8> = (0..4)
            .rev()
            .map(|j| (n / 6usize.pow(j) % 6) as u8)
            .collect();
        let matching = digit_arms.iter().filter(|p| digits.starts_with(p)).count();
        assert_eq!(matching, 1, "{:?}", digits);
    }
}

#[test]
fn the_call_of_each_string_of_digits_reaches_the_trait_of_the_impl() {
    let arms = arms();
    let mut leaker = Leaker::new();
    leaker.intern_struct(&parse_quote!(
        struct S<T>(Rel<T>);
    ));
    let result = leaker.result();
    let referrer = result.clone().finish().unwrap();
    let (entry, _, context) = referrer.iter().next().unwrap();
    // The id changes the hash: ids 0, 1, .. until every string of digits is seen.
    let mut seen: HashMap<Vec<u8>, usize> = HashMap::new();
    for id in 0u64..200_000 {
        let impl_side = Projection::new(parse_quote!(crate::__repeater), id);
        let call_side = Projection::new(parse_quote!(::a::__repeater), id);
        let digits = call_digits(&call_side.of(&parse_quote!(Self), context, entry).unwrap());
        let imp = result.repeater_impls(&impl_side).unwrap().remove(0);
        let class = trait_class(&imp.path);
        assert_eq!(
            first_match(&arms, &digits),
            class,
            "id {}, {:?}",
            id,
            digits
        );
        if let Some(known) = seen.insert(digits.clone(), class) {
            assert_eq!(known, class, "{:?}", digits);
        }
        if seen.len() == 1296 {
            return;
        }
    }
    panic!(
        "only {} of the 1296 strings of digits were seen",
        seen.len()
    );
}

#[test]
fn the_const_arms_write_the_slot_types_of_the_impls() {
    let arms = arms();
    let prims = [
        "bool", "char", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "i128", "isize",
        "u128",
    ];
    let names: Vec<Ident> = (0..prims.len())
        .map(|n| Ident::new(&format!("C{}", n), proc_macro2::Span::call_site()))
        .collect();
    let params = prims.iter().zip(&names).map(|(prim, name)| {
        let prim = Ident::new(prim, proc_macro2::Span::call_site());
        quote::quote!(const #name: #prim)
    });
    let item: ItemStruct = parse_quote!(struct S<#(#params),*>(Rel<#(#names),*>););
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    let result = leaker.result();
    let imp = result
        .repeater_impls(&Projection::new(parse_quote!(crate::__repeater), 1))
        .unwrap()
        .remove(0);
    let elems = match &imp.path.segments.last().unwrap().arguments {
        PathArguments::AngleBracketed(args) => match &args.args[0] {
            GenericArgument::Type(Type::Tuple(tuple)) => tuple.elems.clone(),
            _ => panic!("the first argument is a tuple"),
        },
        _ => panic!("the trait has arguments"),
    };
    assert_eq!(elems.len(), prims.len());
    for (name, prim) in names.iter().zip(prims.iter()) {
        let body = arms
            .iter()
            .find_map(|arm| match arm {
                Arm::Const { prim: p, body } if p == prim => Some(compact(body)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("an arm for `{}`", prim));
        let expanded = body
            .replace("$crate", "crate")
            .replace("$v", &name.to_string());
        // The element of the tuple that holds the const: `..<(), 0, .., C3, Type = ()>`.
        let elem = elems
            .iter()
            .map(compact)
            .find(|elem| elem.contains(&format!(",{},", name)))
            .unwrap_or_else(|| panic!("an element for `{}`", name));
        assert_eq!(expanded, elem, "{}", prim);
    }
    // The call writes each const as `@const PRIM NAME`, which these arms match.
    let referrer = result.finish().unwrap();
    let (entry, _, context) = referrer.iter().next().unwrap();
    let call = Projection::new(parse_quote!(::a::__repeater), 1)
        .of(&parse_quote!(Self), context, entry)
        .unwrap();
    for (name, prim) in names.iter().zip(prims.iter()) {
        let expected = format!("::a::__repeater_proj!(@const {} {}),", prim, name);
        assert!(
            compact(&call).contains(&compact(expected.parse::<TokenStream>().unwrap())),
            "{}: {}",
            prim,
            call.to_token_stream()
        );
    }
}
