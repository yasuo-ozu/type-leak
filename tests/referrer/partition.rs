//! The digit partition of the Repeater module: the arms of the macro that `repeater_definition()`
//! writes, against the traits of the impls that `repeater_impls()` writes and the calls that
//! `Projection::of()` writes. Only the public API: the arms are simulated on their tokens.

use proc_macro2::{TokenStream, TokenTree};
use quote::ToTokens;
use std::collections::HashMap;
use syn::*;
use type_leak::*;

use crate::common::Clean;

/// One token of the matcher of an arm.
#[derive(Debug, PartialEq)]
enum Pat {
    /// A token that the call must have as it is: a digit, `@`, `const` or a primitive's name.
    Token(String),
    /// `$name:tt`: any one token tree.
    Tree,
}

/// An arm of the projection macro.
enum Arm {
    /// `(D0 .. $x:tt .. $h:tt $k:tt $a:tt) => { <$h as $crate::__repeater::Repeater{class}<$a, $k>>::Type };`
    Digits { matcher: Vec<Pat>, class: usize },
    /// `(@const PRIM $v:tt) => { BODY };`
    Const {
        prim: String,
        matcher: Vec<Pat>,
        body: TokenStream,
    },
}

impl Arm {
    fn matcher(&self) -> &[Pat] {
        match self {
            Arm::Digits { matcher, .. } | Arm::Const { matcher, .. } => matcher,
        }
    }

    /// The digits that the arm fixes, in order.
    fn prefix(&self) -> Vec<u8> {
        match self {
            Arm::Digits { matcher, .. } => matcher
                .iter()
                .take_while(|pat| matches!(pat, Pat::Token(_)))
                .map(|pat| match pat {
                    Pat::Token(digit) => digit.parse().unwrap(),
                    Pat::Tree => unreachable!(),
                })
                .collect(),
            Arm::Const { .. } => panic!("a const arm has no digits"),
        }
    }

    /// Whether the arm matches `call`, the tokens of a call, as macro_rules does: the same number
    /// of token trees, each token of the matcher equal to the call's, `$name:tt` anything.
    fn matches(&self, call: &TokenStream) -> bool {
        let trees: Vec<String> = call
            .clone()
            .into_iter()
            .map(|tree| tree.to_string())
            .collect();
        let matcher = self.matcher();
        trees.len() == matcher.len()
            && trees.iter().zip(matcher).all(|(tree, pat)| match pat {
                Pat::Token(token) => tree == token,
                Pat::Tree => true,
            })
    }
}

/// The matcher of an arm: its tokens, with each `$name:tt` as one `Pat::Tree`.
fn read_matcher(matcher: TokenStream) -> Vec<Pat> {
    let mut trees = matcher.into_iter();
    let mut pats = Vec::new();
    while let Some(tree) = trees.next() {
        match tree {
            TokenTree::Punct(dollar) if dollar.as_char() == '$' => {
                let rest: Vec<String> = trees.by_ref().take(3).map(|t| t.to_string()).collect();
                assert_eq!(rest[1..], [":", "tt"], "only `$name:tt` is a variable");
                pats.push(Pat::Tree);
            }
            tree => pats.push(Pat::Token(tree.to_string())),
        }
    }
    pats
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
            let matcher = read_matcher(matcher);
            match matcher.first() {
                Some(Pat::Token(first)) if first == "@" => {
                    let prim = match &matcher[2] {
                        Pat::Token(prim) => prim.clone(),
                        Pat::Tree => panic!("the arm names the primitive"),
                    };
                    assert_eq!(matcher[1], Pat::Token("const".to_owned()));
                    assert_eq!(matcher.len(), 4, "`@const PRIM $v:tt`");
                    Arm::Const {
                        prim,
                        matcher,
                        body,
                    }
                }
                Some(Pat::Token(first)) if first.parse::<u8>().is_ok() => {
                    let traits: Vec<usize> = body
                        .clone()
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
                    let class = traits[0];
                    let want = format!("<$has$crate::__repeater::Repeater{}<$a,$k>>::Type", class);
                    assert_eq!(compact(&body), want);
                    let arm = Arm::Digits { matcher, class };
                    // The digits, the tail up to four tokens, then HOST, KEY and ARGS.
                    let fixed = arm.prefix().len();
                    assert!(fixed == 2 || fixed == 4, "{} fixed digits", fixed);
                    assert_eq!(arm.matcher().len(), 4 + 3);
                    assert!(arm.matcher()[fixed..].iter().all(|pat| *pat == Pat::Tree));
                    arm
                }
                _ => panic!("an arm starts with a digit or `@`"),
            }
        })
        .collect()
}

/// The tokens of the call of the digits `digits` (`D0 D1 D2 D3 HOST KEY (ARGS)`).
fn digits_call(digits: &[u8]) -> TokenStream {
    let digits = digits
        .iter()
        .map(|digit| proc_macro2::Literal::u8_unsuffixed(*digit));
    quote::quote!(#(#digits)* Self 7u128 (T,))
}

/// The class that the first matching arm gives to the call, as rustc tries the arms, or the index
/// of the arm for a const arm.
fn first_match(arms: &[Arm], call: &TokenStream) -> Option<(usize, Option<usize>)> {
    arms.iter().position(|arm| arm.matches(call)).map(|at| {
        let class = match &arms[at] {
            Arm::Digits { class, .. } => Some(*class),
            Arm::Const { .. } => None,
        };
        (at, class)
    })
}

/// The class that the first matching arm gives to `digits`.
fn class_of(arms: &[Arm], digits: &[u8]) -> usize {
    match first_match(arms, &digits_call(digits)) {
        Some((_, Some(class))) => class,
        other => panic!("{:?}: no digit arm matches ({:?})", digits, other),
    }
}

/// The tokens inside the delimiters of a call `::a::__repeater_proj!(..)`.
fn call_tokens(ty: &Type) -> TokenStream {
    match ty {
        Type::Macro(TypeMacro { mac }) => mac.tokens.clone(),
        _ => panic!("a call: {}", ty.to_token_stream()),
    }
}

/// The digits of a call `::a::__repeater_proj!(D0 D1 D2 D3 ..)`.
fn call_digits(ty: &Type) -> Vec<u8> {
    call_tokens(ty)
        .into_iter()
        .take(4)
        .map(|tree| tree.to_string().parse().unwrap())
        .collect()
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

/// The base-6 digit strings, from `0 0 0 0` to `5 5 5 5`.
fn all_digits() -> impl Iterator<Item = Vec<u8>> {
    (0..1296usize).map(|n| {
        (0..4)
            .rev()
            .map(|j| (n / 6usize.pow(j) % 6) as u8)
            .collect()
    })
}

#[test]
fn the_arms_split_the_digits_into_17_classes_of_76_or_77() {
    let arms = arms();
    let digit_arms: Vec<Vec<u8>> = arms
        .iter()
        .filter(|arm| matches!(arm, Arm::Digits { .. }))
        .map(Arm::prefix)
        .collect();
    assert_eq!(digit_arms.len(), 106);
    assert_eq!(digit_arms.iter().filter(|p| p.len() == 2).count(), 34);
    assert_eq!(digit_arms.iter().filter(|p| p.len() == 4).count(), 72);
    // The digit arms come first, then the 13 const arms (one for each primitive with a slot).
    assert!(arms[..106]
        .iter()
        .all(|arm| matches!(arm, Arm::Digits { .. })));
    assert!(arms[106..]
        .iter()
        .all(|arm| matches!(arm, Arm::Const { .. })));
    assert_eq!(arms.len(), 106 + 13);
    let mut sizes = [0usize; 17];
    for digits in all_digits() {
        sizes[class_of(&arms, &digits)] += 1;
    }
    assert_eq!(sizes[..4], [77; 4]);
    assert_eq!(sizes[4..], [76; 13]);
    // Each string matches one digit arm only: the arms are a partition, so their order does not
    // matter.
    for digits in all_digits() {
        let call = digits_call(&digits);
        let matching = arms[..106].iter().filter(|arm| arm.matches(&call)).count();
        assert_eq!(matching, 1, "{:?}", digits);
    }
}

#[test]
fn a_digit_call_never_matches_a_const_arm_and_a_const_call_never_a_digit_arm() {
    let arms = arms();
    for digits in all_digits() {
        let call = digits_call(&digits);
        assert!(
            arms[106..].iter().all(|arm| !arm.matches(&call)),
            "{:?}",
            digits
        );
    }
    for arm in &arms[106..] {
        let name = match arm {
            Arm::Const { prim, .. } => prim,
            _ => unreachable!(),
        };
        let prim = Ident::new(name, proc_macro2::Span::call_site());
        let call = quote::quote!(@const #prim 5);
        let matching: Vec<usize> = (0..arms.len())
            .filter(|&at| arms[at].matches(&call))
            .collect();
        assert_eq!(matching.len(), 1, "{}", prim);
        assert!(matches!(&arms[matching[0]], Arm::Const { prim: p, .. } if p == name));
    }
    // A call with a tail that is too short or too long matches no arm.
    for call in [
        quote::quote!(0 0 0 0 Self 7u128),
        quote::quote!(0 0 0 0 Self 7u128 (T,) ()),
        quote::quote!(0 0 0 0 Self 7u128 T,),
    ] {
        assert!(arms.iter().all(|arm| !arm.matches(&call)), "{}", call);
    }
}

#[test]
fn the_call_of_each_string_of_digits_reaches_the_trait_of_the_impl() {
    let arms = arms();
    let mut leaker = Leaker::new();
    leaker.intern_struct(&parse_quote!(
        struct S<T>(Rel<T>);
    ));
    let result = leaker.into_referrer();
    let referrer = result.clone().clean();
    let (entry, _, context) = referrer.iter().next().unwrap();
    // The id changes the hash: ids 0, 1, .. until every string of digits is seen.
    let mut seen: HashMap<Vec<u8>, usize> = HashMap::new();
    for id in 0u64..200_000 {
        let impl_side = Projection::new(parse_quote!(crate::__repeater), id);
        let call_side = Projection::new(parse_quote!(::a::__repeater), id);
        let call = call_side.of(&parse_quote!(Self), context, entry).unwrap();
        let digits = call_digits(&call);
        let imp = result.repeater_impls(&impl_side).remove(0);
        let class = trait_class(&imp.path);
        // The call that crate B wrote reaches the trait of the impl of crate A.
        assert_eq!(
            first_match(&arms, &call_tokens(&call)).map(|(_, class)| class),
            Some(Some(class)),
            "id {}, {:?}",
            id,
            digits
        );
        assert_eq!(class_of(&arms, &digits), class, "id {}, {:?}", id, digits);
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
    let result = leaker.into_referrer();
    let imp = result
        .repeater_impls(&Projection::new(parse_quote!(crate::__repeater), 1))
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
                Arm::Const { prim: p, body, .. } if p == prim => Some(compact(body)),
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
    let referrer = result.clean();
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
