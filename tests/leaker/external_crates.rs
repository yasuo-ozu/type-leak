//! Tests for the types with the absolute path of an external crate (`::foo::X`), which are entries of
//! the Referrer unless the Leaker's rule allows them: `Rules::or_if()`, `Rules::std_crates()` and
//! `Rules::external_crates()`.

use crate::common;
use crate::common::Clean;

use common::{check_in, starts_with};
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::quote;
use type_leak::*;

fn leaker() -> Leaker<impl Allow> {
    let config = Rules::new().primitive();
    Leaker::with_rule(config)
}

/// A Leaker which allows the external crates `allowed` (`::name`).
fn leaker_allowing(allowed: &[&str]) -> Leaker<impl Allow> {
    let allowed: Vec<Path> = allowed
        .iter()
        .map(|name| {
            let ident: Ident = parse_str(name).unwrap();
            parse_quote!(::#ident)
        })
        .collect();
    let config = Rules::new()
        .primitive()
        .or_if(move |assumption: &Assumption| {
            allowed.iter().any(|a| starts_with(a.clone())(assumption))
        });
    Leaker::with_rule(config)
}

/// Returns the leaked types.
fn entries(referrer: &Referrer) -> Vec<String> {
    common::types(referrer).map(common::compact).collect()
}

fn entries_of(item: ItemTrait) -> Vec<String> {
    let mut leaker = leaker();
    leaker.intern_trait(&item);
    entries(&leaker.into_referrer().clean())
}

#[test]
fn absolute_types_are_entries_by_default() {
    // The Referrer's crate may not mean the same crate by the name `foo`.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::foo::X;
        }
    );
    assert_eq!(entries_of(item), vec!["::foo::X"]);
    // The types in a tuple (which one entry covers), behind a pointer, in a path of `::core`.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(
                &self,
                a: (::a::A, &'static ::b::B),
                b: ::core::option::Option<::c::C>,
                c: *const ::d::D,
            );
        }
    );
    assert_eq!(
        entries_of(item),
        vec!["(::a::A,&'static::b::B)", "::c::C", "::d::D",]
    );
}

#[test]
fn absolute_paths_which_are_not_types_are_copied() {
    // A trait bound, a value and the type of a const parameter cannot be leaked, so they are
    // copied as they are, with nothing leaked. The types in the other positions are entries, also a
    // path in the length of an array (`[u8; ::foo::N]`).
    let item: ItemTrait = parse_quote! {
        trait T<const N: ::foo::Idx, U: ::foo::Tr = ::foo::D> : ::foo::Sup where u8: ::foo::Tr {
            fn f(&self, a: [u8; ::foo::N]) -> ::foo::X;
            fn g<V: ::foo::Tr<::foo::Y>>(&self, v: V) where V: ::foo::Tr2;
        }
    };
    assert_eq!(
        entries_of(item),
        vec!["::foo::D", "::foo::X", "::foo::Y", "[u8;::foo::N]",]
    );
}

#[test]
fn core_is_never_a_node() {
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::core::option::Option<(Rel,)>;
            fn g(&self, a: ::core::primitive::u8, b: ::core::cell::Cell<::core::primitive::u8>);
        }
    );
    let entries = entries_of(item);
    assert_eq!(entries, vec!["Rel"]);
    // `check()` agrees.
    let mut leaker = leaker();
    let ty: Type = parse_quote!(::core::option::Option<(Rel,)>);
    let result = check_in(&mut leaker, &ty, &Generics::default());
    assert_eq!(
        result
            .must
            .iter()
            .map(|cause| common::compact(&cause))
            .collect::<Vec<_>>(),
        vec!["Rel"]
    );
    // Also with `core` as a crate with another name than the one a path may start with.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::corelike::X;
        }
    );
    assert_eq!(entries_of(item), vec!["::corelike::X"]);
}

#[test]
fn allowed_absolute_path_is_never_a_node() {
    // `::foo` allows the paths which start with it, by their segments (not `::foobar`), and not
    // the relative paths (`foo::X`, which are leaked as they depend on the type context).
    let mut leaker = leaker_allowing(&["foo"]);
    let item: ItemTrait = parse_quote! {
        trait T {
            fn f(&self, a: ::foo::X, b: ::foo::inner::W<(Rel,)>, c: ::foobar::Y, d: foo::Z);
        }
    };
    leaker.intern_trait(&item);
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        vec!["Rel", "foo::Z", "::foobar::Y",]
    );
    // An allowed relative path allows the relative paths only: an absolute one is a node.
    let config = Rules::new().or_if(starts_with(parse_quote!(my)));
    let mut leaker = Leaker::with_rule(config);
    let item: ItemTrait = parse_quote! {
        trait T {
            fn f(&self, a: my::X, b: ::my::Y);
        }
    };
    leaker.intern_trait(&item);
    assert_eq!(entries(&leaker.into_referrer().clean()), vec!["::my::Y"]);
    // The more specific path may be allowed alone.
    let config = Rules::new().or_if(starts_with(parse_quote!(::foo::inner)));
    let mut leaker = Leaker::with_rule(config);
    let item: ItemTrait = parse_quote! {
        trait T {
            fn f(&self, a: ::foo::inner::X, b: ::foo::Y);
        }
    };
    leaker.intern_trait(&item);
    assert_eq!(entries(&leaker.into_referrer().clean()), vec!["::foo::Y"]);
    // `check()` of the same.
    let ty: Type = parse_quote!(::foo::W<(Rel,)>);
    let config = Rules::new().or_if(starts_with(parse_quote!(::foo)));
    let result = check_in(&mut Leaker::with_rule(config), &ty, &Generics::default());
    assert_eq!(
        result
            .must
            .iter()
            .map(|cause| common::compact(&cause))
            .collect::<Vec<_>>(),
        vec!["Rel"]
    );
}

#[test]
fn absolute_paths_in_the_bounds_of_a_generic_are_no_error() {
    // The bound of a local generic is copied with the type using it.
    let item: ItemTrait = parse_quote! {
        trait T {
            fn f<U: ::core::convert::Into<::bar::B>>(&self) -> ::foo::W<U>;
        }
    };
    assert_eq!(entries_of(item), vec!["::bar::B", "::foo::W<U>"]);

    // A bound with a path to an external crate is not an error, it is copied as it is.
    let item: ItemTrait = parse_quote! {
        trait T {
            fn f<U: ::bar::B>(&self) -> ::foo::W<U>;
        }
    };
    assert_eq!(entries_of(item), vec!["::foo::W<U>"]);
}

#[test]
fn one_cut_covers_the_absolute_types_in_an_absolute_type() {
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::z::C<::a::D, ::z::A>;
        }
    );
    assert_eq!(entries_of(item), vec!["::z::C<::a::D,::z::A>"]);
}

#[test]
fn a_type_macro_is_one_entry() {
    // A type macro is a cause itself, so it is an entry as a whole.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> m!(::foo::X, ::core::Y);
        }
    );
    assert_eq!(entries_of(item), vec!["m!(::foo::X,::core::Y)"]);
}

#[test]
fn an_absolute_type_with_a_relative_type_in_it() {
    // One cut chooses the entries: `::foo::W<(Rel,)>` has `Rel` in it, so it is the only entry.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::foo::W<(Rel,)>;
        }
    );
    assert_eq!(entries_of(item), vec!["::foo::W<(Rel,)>"]);
    // A bare identifier in it may be a const, which cannot be leaked alone, so the type is leaked
    // as a whole (as it is without the crate).
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::foo::W<Rel>;
        }
    );
    assert_eq!(entries_of(item), vec!["::foo::W<Rel>"]);
    // A required entry with an absolute path in it is the only one.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> Rel<::foo::X>;
        }
    );
    assert_eq!(entries_of(item), vec!["Rel<::foo::X>"]);
    // An absolute type which is covered by a required entry is not an entry, and a type that holds
    // both is one entry: the tuple is cheaper than its parts.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> (Rel, ::foo::X);
            fn g(&self) -> (Rel, ::foo::X);
        }
    );
    assert_eq!(entries_of(item), vec!["(Rel,::foo::X)"]);
    // Beside each other, they are two entries, the one that depends on the context first.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self, a: Rel, b: ::foo::X);
        }
    );
    assert_eq!(entries_of(item), vec!["Rel", "::foo::X"]);
}

#[test]
fn a_type_which_cannot_be_leaked_is_not_an_error() {
    // An elided lifetime and `impl Trait` cannot be leaked, which is not an error for a type
    // which is only a type of another crate: it is copied as it is.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::foo::W<'_>;
            fn g(&self) -> impl ::foo::Tr;
            fn h(&self, x: &::foo::X) -> ::foo::V<'_, ::foo::Y>;
        }
    );
    assert_eq!(entries_of(item), vec!["::foo::X", "::foo::Y",]);
    // The relative one is, as before.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> Rel<'_>;
        }
    );
    let mut leaker = leaker();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    let err = result.errors();
    assert_eq!(err.len(), 1);
    assert_eq!(err[0].message, "`Rel<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name");
}

/// Entries of the same item with all the crates allowed (a Leaker with no external crates), and
/// those of the default Leaker: one cut chooses the entries, so the types of the crates only merge
/// the entries of the Leaker that allows them (an entry with a type of a crate in it takes the
/// place of the entries in it), and add the types of the crates.
fn the_default_leaker_merges_the_entries_of_the_one_that_allows_the_crates(
    item: ItemTrait,
    allowed: &[&str],
) {
    // Whether an entry names one of the crates by an absolute path.
    let names_crate = |entry: &str| {
        allowed
            .iter()
            .any(|name| entry.contains(&format!("::{}", name)))
    };
    let mut leaker = leaker();
    leaker.intern_trait(&item);
    let default = leaker.into_referrer().clean();
    let mut leaker = leaker_allowing(allowed);
    leaker.intern_trait(&item);
    let reference = leaker.into_referrer().clean();
    let text =
        |referrer: &Referrer, ix: usize| common::compact(common::types(referrer).nth(ix).unwrap());
    let default_entries: Vec<String> = (0..default.iter().count())
        .map(|ix| text(&default, ix))
        .collect();
    // Every entry of the Leaker that allows the crates is an entry of the default one, or is in
    // one (an entry that holds it is cheaper, and the tuple, the path or the reference around it).
    for ix in 0..reference.iter().count() {
        let wanted = text(&reference, ix);
        assert!(
            default_entries.iter().any(|entry| entry.contains(&wanted)),
            "`{}` of {}: {:?}",
            wanted,
            quote!(#item),
            default_entries
        );
    }
    // An entry of the default Leaker that the other has not names a crate.
    for entry in &default_entries {
        let found = common::types(&reference).any(|ty| common::compact(ty) == *entry);
        assert!(
            found || names_crate(entry),
            "`{}` of {}",
            entry,
            quote!(#item)
        );
    }
}

#[test]
fn the_types_of_crates_only_merge_the_entries_of_the_leaker_that_allows_the_crates() {
    let items: Vec<ItemTrait> = vec![
        // A cut which covers several types at once is the same with or without the crate.
        parse_quote!(
            trait T {
                fn f(&self) -> ::foo::W<Rel, Rel2>;
                fn g(&self) -> ::foo::W<Rel, Rel2>;
            }
        ),
        parse_quote!(
            trait T {
                fn f(&self) -> (Rel, Rel2, ::foo::X);
                fn g(&self) -> (Rel, Rel2, ::foo::X);
            }
        ),
        parse_quote!(
            trait T {
                fn f(&self) -> Vec<(::foo::X, Rel)>;
                fn g(&self) -> ::foo::V<(Rel, ::foo::X)>;
            }
        ),
        parse_quote!(
            trait T<'a, A> {
                fn f(&self, a: &'a ::foo::W<Rel<A>>, b: ::foo::X<&'a Rel>) -> ::foo::Y<A>;
            }
        ),
        parse_quote!(
            trait T {
                fn f<U>(&self, u: U) -> ::foo::W<U>;
                fn g<U>(&self, u: ::foo::V<U, Rel>) -> Rel2<U>;
            }
        ),
        parse_quote!(
            trait T {
                fn f(&self) -> ::foo::W<::foo::W<Rel>>;
                fn g(&self) -> ::bar::V<::foo::W<Rel>>;
            }
        ),
        parse_quote!(
            trait T {
                fn f(&self, a: [u8; ::foo::N], b: Wrap<[u8; ::foo::N]>) -> Rel;
            }
        ),
        parse_quote!(
            trait T {
                fn f(&self, a: ::foo::Tr<Item = Rel>, b: Box<dyn ::foo::Tr<Item = Rel>>) -> Rel;
            }
        ),
    ];
    for item in items {
        the_default_leaker_merges_the_entries_of_the_one_that_allows_the_crates(
            item,
            &["foo", "bar"],
        );
    }
}

/// The result and the top-level context of the trait.
fn referrer_with_foo() -> (Referrer, ContextId) {
    let item: ItemTrait = parse_quote! {
        trait T {
            fn f(&self, a: ::foo::X) -> Rel;
        }
    };
    let mut leaker = leaker();
    let context = leaker.intern_trait(&item);
    (leaker.into_referrer(), context)
}

/// `ty` as the Referrer expands it, with every entry replaced by `P<ix>`.
fn expand(referrer: &Referrer, context: ContextId, ty: Type) -> String {
    let ty = common::expand(referrer, context, ty, common::placeholder);
    quote!(#ty).to_string()
}

/// The id of the entry `ty`.
fn index_of(referrer: &Referrer, ty: &str) -> EntryId {
    let n = common::types(referrer)
        .position(|t| common::compact(t) == ty)
        .unwrap_or_else(|| panic!("no entry `{}`", ty));
    common::entry_id_at(referrer, n)
}

/// `assume()` of a rule that allows the crate of a type of another crate removes that entry: it
/// keeps its index (the others keep theirs), the tokens do not write it, and the copy writes it as
/// it is. A rule for other paths removes nothing, in any order or after the trip as tokens.
#[test]
fn assume_removes_the_entry_of_an_allowed_crate_and_the_others_keep_their_indices() {
    let (result, context) = referrer_with_foo();
    let plain = result.clone().clean();
    let ix_foo = index_of(&plain, "::foo::X");
    let ix_rel = index_of(&plain, "Rel");
    // A rule for other paths removes nothing: the tokens are those of the Referrer.
    let other = result.clone().assume(Rules::new().primitive().prelude());
    assert_eq!(quote!(#other).to_string(), quote!(#result).to_string());
    // The entries are written without a mark of their kind.
    assert!(!quote!(#plain).to_string().contains('?'));
    // A serialized Referrer parses as a Referrer with the same entries.
    let read = |tokens: proc_macro2::TokenStream| -> Referrer {
        let parsed: Referrer = parse2(tokens).unwrap();
        assert!(parsed.errors().is_empty());
        parsed
    };
    let allowed = result.clone().assume(Rules::new().external_crates());
    assert_ne!(allowed, result);
    let results = [
        allowed.clone(),
        result
            .clone()
            .assume(Rules::new().primitive())
            .assume(Rules::new().external_crates()),
        read(quote!(#plain)).assume(Rules::new().external_crates()),
        read(quote!(#allowed)).assume(Rules::new().external_crates()),
        allowed.clone().assume(Rules::new().external_crates()),
    ];
    for result in results {
        let referrer = result.clean();
        assert_eq!(referrer, allowed.clone().clean());
        // `Rel` is the only entry, at the index it had.
        assert_eq!(entries(&referrer), ["Rel"]);
        assert_eq!(
            referrer.iter().map(|(ix, _, _)| ix).collect::<Vec<_>>(),
            [ix_rel]
        );
        assert_eq!(parse2::<Referrer>(quote!(#referrer)).unwrap(), referrer);
        assert!(quote!(#referrer).to_string().contains("removed ["));
        assert!(!quote!(#referrer).to_string().contains("foo"));
        // The copy writes `::foo::X` as it is, and `Rel` as the entry that it was.
        assert_eq!(
            expand(&referrer, context, parse_quote!(::foo::X)),
            quote!(::foo::X).to_string()
        );
        assert_eq!(
            expand(&referrer, context, parse_quote!(Rel)),
            format!("P < {}usize >", ix_rel)
        );
    }
    // Before the rule, the copy replaces both.
    assert_eq!(
        expand(&plain, context, parse_quote!(::foo::X)),
        format!("P < {}usize >", ix_foo)
    );
    // Anything that the serialization keeps is still compared.
    let mut leaker = leaker();
    leaker.intern_trait(&parse_quote!(
        trait T {
            fn f(&self, a: ::foo::Y) -> Rel;
        }
    ));
    assert_ne!(plain, leaker.into_referrer().clean());
}

#[test]
fn a_type_of_a_crate_with_a_relative_type_in_it_is_replaced_as_a_whole() {
    // `::foo::W<(Rel,)>` is one entry: a macro replaces it as a whole.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::foo::W<(Rel,)>;
        }
    );
    let mut analyzer = leaker();
    let context = analyzer.intern_trait(&item);
    let referrer = analyzer.into_referrer().clean();
    assert_eq!(referrer.iter().count(), 1);
    assert_eq!(
        expand(&referrer, context, parse_quote!(::foo::W<(Rel,)>)),
        "P < 0usize >"
    );
    // `Rel` alone is no entry: it is in the other one.
    assert_eq!(
        expand(&referrer, context, parse_quote!(Rel)),
        quote!(Rel).to_string()
    );
    // A type with no type in it that depends on the context is an entry as a whole too. A Leaker
    // that allows the crates finds none, so the copy writes it as it is.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> ::foo::W<::bar::X>;
        }
    );
    let mut analyzer = leaker();
    let context = analyzer.intern_trait(&item);
    let referrer = analyzer.into_referrer().clean();
    assert_eq!(
        expand(&referrer, context, parse_quote!(::foo::W<::bar::X>)),
        "P < 0usize >"
    );
    let mut analyzer = leaker_allowing(&["foo", "bar"]);
    let context = analyzer.intern_trait(&item);
    let referrer = analyzer.into_referrer().clean();
    assert!(referrer.is_empty());
    assert_eq!(
        expand(&referrer, context, parse_quote!(::foo::W<::bar::X>)),
        ":: foo :: W < :: bar :: X >"
    );
}

/// The type of a crate that has a relative type in it is an entry, so the Referrer finds it in the
/// scope of the item, and must know what `Self` is there when its context needs `Self` (`X:
/// Into<Self::A1>`; not `Self: 'y`, which is no part of a context without `Self`): the top-level
/// context of the trait records it, as it does for any entry. The type holds only a type that is leaked alone (`Rel<u8>`), so it is no candidate by its
/// own cause, but a type of another crate is a candidate of either kind.
#[test]
fn a_type_of_a_crate_that_needs_self_is_replaced_by_the_referrer() {
    let item: ItemTrait = parse_quote!(
        trait T {
            type A1;
            fn m<'x, X: 'x>(&self, a: ::foo::W<(X, u8), Rel<u8>>)
            where
                X: ::core::convert::Into<Self::A1>;
            fn n<'y>(&self, b: ::foo::V<&'y u8, Rel2<u8>>)
            where
                Self: 'y;
        }
    );
    let mut analyzer = leaker();
    let context = analyzer.intern_trait(&item);
    let referrer = analyzer.into_referrer().clean();
    assert_eq!(referrer.iter().count(), 2);
    let needs_self: Vec<bool> = (referrer.iter())
        .map(|(_, _, context)| context.self_ty.is_some())
        .collect();
    assert_eq!(needs_self, [true, false]);
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_trait_mut(&mut copy);
    let expected: ItemTrait = parse_quote!(
        trait T {
            type A1;
            fn m<'x, X: 'x>(&self, a: P<0usize>)
            where
                X: ::core::convert::Into<Self::A1>;
            fn n<'y>(&self, b: P<1usize>)
            where
                Self: 'y;
        }
    );
    assert_eq!(common::compact(&copy), common::compact(&expected));
}

/// `Rules::std_crates()` allows the absolute paths of `std` and `alloc` too: the Leaker makes no
/// entry of them. In `Referrer::assume()` it removes the entries whose paths it vouches for.
#[test]
fn std_crates_allows_the_absolute_paths_of_std_and_alloc() {
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self, a: ::std::vec::Vec<u8>, b: ::alloc::string::String, c: ::foo::X) -> Rel;
        }
    );
    // Before `assume()`: `::std`, `::alloc` and `::foo` all make entries.
    let mut analyzer = leaker();
    analyzer.intern_trait(&item);
    let result = analyzer.into_referrer();
    let plain = result.clone().clean();
    assert_eq!(
        entries(&plain),
        [
            "Rel",
            "::alloc::string::String",
            "::foo::X",
            "::std::vec::Vec<u8>",
        ]
    );
    // In `assume()`, the rule removes `String`; `Vec<u8>` holds `u8`, which it does not vouch for.
    let allowed = result.clone().assume(Rules::new().std_crates()).clean();
    assert_eq!(
        entries(&allowed),
        ["Rel", "::foo::X", "::std::vec::Vec<u8>"]
    );
    assert_eq!(
        allowed
            .iter()
            .map(|(ix, _, _)| ix.index())
            .collect::<Vec<_>>(),
        [0, 2, 3]
    );
    // With the primitives too, the entries are those that the Leaker makes.
    let allowed = result.assume(Rules::new().primitive().std_crates()).clean();
    assert_eq!(entries(&allowed), ["Rel", "::foo::X"]);
    // In the Leaker: they are no entries, and the others are.
    let mut analyzer = Leaker::with_rule(Rules::new().primitive().std_crates());
    analyzer.intern_trait(&item);
    assert_eq!(
        entries(&analyzer.into_referrer().clean()),
        ["Rel", "::foo::X"]
    );
}

/// `Rules::external_crates()` allows every absolute path: the Leaker makes no entry of them. In
/// `Referrer::assume()` it removes the entries of the crates.
#[test]
fn external_crates_makes_no_entry_of_a_crate_in_the_leaker() {
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f<U: ::bar::B>(&self, a: ::foo::X, b: ::foo::W<(Rel, U)>, c: [u8; ::n::N]) -> Rel;
        }
    );
    let mut analyzer = Leaker::with_rule(Rules::new().primitive().external_crates());
    analyzer.intern_trait(&item);
    let referrer = analyzer.into_referrer().clean();
    // The types in the paths are entries, and no absolute path is.
    assert!(common::types(&referrer).all(|ty| !common::compact(ty).starts_with("::")));
    assert!(entries(&referrer).iter().any(|e| e == "Rel"));
    // Relative paths are not allowed by it.
    let item: ItemTrait = parse_quote!(
        trait T {
            fn f(&self) -> Rel;
        }
    );
    let mut analyzer = Leaker::with_rule(Rules::new().primitive().external_crates());
    analyzer.intern_trait(&item);
    assert_eq!(analyzer.into_referrer().clean().iter().count(), 1);
}

#[test]
fn referrer_round_trip_keeps_the_indices() {
    // The entries that depend on the context come first (so their indices do not depend on the
    // types of other crates), and the others follow, also with several contexts: they are numbered
    // the same by the Referrer which parses the serialized one.
    let item: ItemTrait = parse_quote! {
        trait T {
            fn a(&self) -> ::z::A;
            fn f<U>(&self, u: ::foo::V<U>) -> Rel<U>;
            fn g(&self) -> Rel2;
            fn h<const B: bool>(&self) -> (::foo::W<B>, Wrap<B>);
        }
    };
    let mut leaker = leaker();
    leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().clean();
    let before = entries(&referrer);
    assert!(common::context_ids(&referrer).len() > 2);
    // The contexts of the entries are not in ascending order: the later entries are in a context
    // that an earlier one has.
    let contexts: Vec<ContextId> = (0..before.len())
        .map(|ix| common::entry_id(&referrer, ix))
        .collect();
    assert!(contexts.windows(2).any(|w| w[0] > w[1]), "{:?}", contexts);
    let parsed: Referrer = parse2(quote!(#referrer)).unwrap();
    assert_eq!(entries(&parsed), before);
    assert_eq!(parsed, referrer);
    for ix in 0..before.len() {
        assert_eq!(
            common::entry_id(&parsed, ix),
            common::entry_id(&referrer, ix)
        );
        assert_eq!(
            &common::entry(&parsed, ix).generics,
            &common::entry(&referrer, ix).generics
        );
    }
}

#[test]
fn raw_identifier_crates_are_serialized_back_and_allowed_by_name() {
    use template_quote::ToTokens;
    let item: ItemTrait = parse_quote! {
        trait T {
            fn f(&self, a: ::r#async::X, b: ::r#fn::Y, c: ::plain::Z);
        }
    };
    let mut leaker = leaker();
    leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        entries(&referrer),
        ["::plain::Z", "::r#async::X", "::r#fn::Y",]
    );
    // It is serialized with the raw identifiers, and parsed back.
    let tokens = referrer.to_token_stream();
    assert!(tokens.to_string().contains("r#async"));
    assert_eq!(parse2::<Referrer>(tokens).unwrap(), referrer);
    // Allowed by the Leaker, the crate is not a node, by its name (without `r#`).
    let mut leaker = leaker_allowing(&["r#async"]);
    leaker.intern_trait(&item);
    assert_eq!(
        entries(&leaker.into_referrer().clean()),
        ["::plain::Z", "::r#fn::Y"]
    );
}

/// The entries of a trait in order: the types that depend on the context, then the others.
fn all_entries(item: &ItemTrait) -> Vec<String> {
    let mut leaker = Leaker::new();
    leaker.intern_trait(item);
    let referrer = leaker.into_referrer().clean();
    common::type_texts(&referrer)
}

/// One cut chooses the entries that depend on the context and the types of external crates, and an
/// entry that has a type that depends on the context in it comes first.
#[test]
fn one_cut_chooses_the_entries_of_both_kinds() {
    // (A type of a crate with a required type in it is one required entry, replaced as a whole, and
    // the type of a crate beside a required one or in a tuple with it:
    // tests/leaker/external_crates.rs.) The type of the crate is an entry also if `Rel` is an entry
    // of its own.
    let item: ItemTrait = parse_quote! {
        trait Tr { fn f(&self) -> ::ext::W<Rel>; fn g(&self) -> Rel; }
    };
    assert_eq!(all_entries(&item), [":: ext :: W < Rel >", "Rel"]);
    // A type of a crate in a type of a crate is not an entry.
    let item: ItemTrait = parse_quote! {
        trait Tr { fn f(&self) -> ::core::option::Option<::ext::W<::ext2::X>>; }
    };
    assert_eq!(all_entries(&item), [":: ext :: W < :: ext2 :: X >"]);
    // Unless it is an entry on its own, too.
    let item: ItemTrait = parse_quote! {
        trait Tr { fn f(&self) -> ::ext::W<::ext2::X>; fn g(&self) -> ::ext2::X; }
    };
    assert_eq!(
        all_entries(&item),
        [":: ext :: W < :: ext2 :: X >", ":: ext2 :: X"]
    );
    // A type that is leaked whole holds the types of the crates in it.
    let item: ItemTrait = parse_quote! {
        trait Tr { fn f(&self) -> Local<::ext::W<::ext2::X>>; }
    };
    assert_eq!(
        all_entries(&item),
        ["Local < :: ext :: W < :: ext2 :: X > >"]
    );
    // The listing has the types that depend on the context first, each part by the order in which
    // the contexts first appear, then the tokens.
    let item: ItemTrait = parse_quote! {
        trait Tr<T> {
            fn f(&self, a: ::ext::W<Rel2<T>>, b: ::ext::X, c: Rel);
            fn g<U>(&self, u: ::ext::V<U>) -> Rel3<U>;
        }
    };
    assert_eq!(
        all_entries(&item),
        [
            ":: ext :: W < Rel2 < T > >",
            "Rel",
            "Rel3 < U >",
            ":: ext :: X",
            ":: ext :: V < U >"
        ]
    );
}

/// The types of external crates are chosen by the same cut as the others: an entry that covers a
/// type that depends on the context comes first.
#[test]
fn the_types_of_external_crates_are_chosen_by_the_same_cut() {
    let entries_trait = |item: &ItemTrait| {
        let mut leaker = Leaker::new();
        leaker.intern_trait(item);
        common::entries_with_generics(&leaker.into_referrer().clean())
    };
    let entries = |item: ItemTrait| -> Vec<String> {
        entries_trait(&item).into_iter().map(|(ty, _)| ty).collect()
    };
    // One entry covers a type which is used twice with everything in it, as a cut of the graph.
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f(&self) -> (::a::A, ::b::B, ::c::C);
            fn g(&self, x: (::a::A, ::b::B, ::c::C), y: ::d::D);
        }
    };
    assert_eq!(
        entries(item),
        ["(:: a :: A , :: b :: B , :: c :: C)", ":: d :: D"]
    );
    // The inner types are preferred on a tie, as for the others.
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f(&self) -> ::core::option::Option<(::a::A,)>;
            fn g(&self) -> ::core::option::Option<(::b::B,)>;
        }
    };
    assert_eq!(entries(item), [":: a :: A", ":: b :: B"]);
    // The type of an external crate that has a type that depends on the context in it (`Rel`, and
    // the tuple, which one cut covers) is an entry as a whole, as is the tuple. The `::b::X` in
    // `::a::W<..>` is covered by it, and is an entry for the root `::b::X` only.
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f(&self) -> ::core::option::Option<(Rel, ::a::A, ::b::B)>;
            fn g(&self) -> ::core::option::Option<(Rel, ::a::A, ::b::B)>;
            fn h(&self) -> ::a::W<(Rel,), ::b::X>;
            fn i(&self) -> ::b::X;
        }
    };
    assert_eq!(
        entries(item),
        [
            "(Rel , :: a :: A , :: b :: B)",
            ":: a :: W < (Rel ,) , :: b :: X >",
            ":: b :: X",
        ]
    );
    // An entry which is cut covers the types of the crates in it: they are not entries.
    let item: ItemTrait = parse_quote! {
        trait Tr {
            fn f(&self) -> Rel<::a::A, ::b::B>;
            fn g(&self) -> Rel<::a::A, ::b::B>;
        }
    };
    assert_eq!(entries(item), ["Rel < :: a :: A , :: b :: B >"]);
    // A reference with a lifetime is leaked as a whole around the type of an external crate, as it
    // is around another one (the copy needs `Type: 'a` of the type which is interned).
    let item: ItemTrait = parse_quote! {
        trait Tr<'a> {
            fn f(&self, x: &'a ::a::A);
            fn g(&self, x: &'a (::a::A, ::b::B));
        }
    };
    assert_eq!(
        entries_trait(&item),
        [
            (
                "& 'a (:: a :: A , :: b :: B)".to_string(),
                "< 'a >".to_string()
            ),
            ("& 'a :: a :: A".to_string(), "< 'a >".to_string()),
        ]
    );
}
