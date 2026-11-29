//! The traits of the Repeater module of `DigitRepeater`: the module has `M` of them, and the impl
//! of an entry and the path that a copy writes for it are in `Repeater{KEY % M}`.

use crate::common;
use crate::common::Clean;

use common::s;
use syn::*;
use type_leak::repeater::{DigitRepeater, Projection, Repeater};
use type_leak::*;

/// The trait (`Repeater{N}`) that `ty`, a path through the Repeater, is through.
fn written_trait(ty: &Type) -> String {
    format!(
        "Repeater{}",
        common::entry_path_of(ty).expect("a path").class
    )
}

/// For any `M`, `M = 1` too, the module has the traits `Repeater0` .. `Repeater{M-1}`, and the impl
/// of each entry and the path of a copy are in `Repeater{KEY % M}`. The entries need `Self` or not.
#[test]
fn the_trait_of_an_entry_is_its_key_modulo_m() {
    let mut leaker = Leaker::new();
    leaker.intern_trait(&parse_quote! {
        trait Tr<T, const B: bool> {
            fn f(&self) -> Wrap<T, B>;
            fn g(&self) -> Rel<Self>;
            fn h(&self) -> (Rel2, Rel3);
            fn i(&self) -> Rel4<T>;
        }
    });
    let result = leaker.into_referrer();
    let referrer = result.clone().clean();
    assert_eq!(referrer.iter().count(), 4);
    let mut used = std::collections::BTreeSet::new();
    for m in [1, 2, 3, 16, 17, 64] {
        let module = common::module_of(
            DigitRepeater::new(parse_quote!(crate::__repeater), m)
                .define()
                .unwrap(),
        );
        let traits: Vec<String> = module
            .content
            .unwrap()
            .1
            .iter()
            .filter_map(|item| match item {
                Item::Trait(tr) => Some(tr.ident.to_string()),
                _ => None,
            })
            .collect();
        let expected: Vec<String> = (0..m).map(|n| format!("Repeater{}", n)).collect();
        assert_eq!(traits, expected, "M = {}", m);
        for id in [0, 7, 12345, u64::MAX] {
            let impl_side = DigitRepeater::new(parse_quote!(crate::__repeater), m).projection(id);
            let copy_side = DigitRepeater::new(parse_quote!(::a::__repeater), m).projection(id);
            let impls = common::impls(&result, &impl_side);
            for (entry, _, context) in referrer.iter() {
                let what = format!("M = {}, id = {}, entry {}", m, id, entry);
                let key = impl_side.key(entry);
                let class = format!("Repeater{}", key % m as u128);
                let r = impls.iter().find(|r| r.entry == entry).unwrap();
                let in_impl = common::repeater_trait(r);
                assert_eq!(s(&in_impl.segments.last().unwrap()), class, "{}", what);
                let written = copy_side
                    .type_of(&parse_quote!(Self), context, entry)
                    .unwrap();
                assert_eq!(written_trait(&written), class, "{}", what);
                used.insert((m, class));
            }
        }
    }
    // With one trait, every entry is in `Repeater0`; with more, several traits are used.
    assert_eq!(used.iter().filter(|(m, _)| *m == 1).count(), 1);
    assert!(used.iter().filter(|(m, _)| *m == 17).count() > 5);
}

/// The module is named after the last name of its path, whatever its depth, and its check names
/// the path.
#[test]
fn the_module_is_named_after_the_last_name_of_its_path() {
    for path in ["crate::__repeater", "crate::detail::m", "crate::a::b::c::m"] {
        let path: Path = parse_str(path).unwrap();
        let module = common::module_of(DigitRepeater::new(path.clone(), 3).define().unwrap());
        assert_eq!(
            module.ident,
            path.segments.last().unwrap().ident,
            "{}",
            s(&path)
        );
        assert_eq!(module.vis, parse_quote!(pub), "{}", s(&path));
        let items = module.content.unwrap().1;
        assert_eq!(items.len(), 3 + 1, "{}", s(&path));
        let check = s(items.last().unwrap()).replace(' ', "");
        assert!(
            check.contains(&format!("{}::Repeater0", s(&path).replace(' ', ""))),
            "{}: {}",
            s(&path),
            check
        );
    }
}
