//! Findings of the property test `tests/prop_cross_crate`, each minimized to a test of the API.
//!
//! The doc of a test `fN_..` says the trigger, the cause and the fix (`fixed`) or the limit
//! (`limitation`) of the finding FN. A test asserts what the library produces today.
//!
//! Most fixes are rejections: the Leaker reports an error for an item whose copy rustc cannot
//! compile. Such a test asserts the exact headline and note (`assert_rejected()`,
//! `assert_unstable()`); the controls, which compile, are asserted accepted with their exact
//! entries or copy.
//!
//! A macro replaces every entry through the Repeater. A type of another crate (`::foo::X`) is an
//! entry too, unless the Leaker's rule allows its path (`Rules::external_crates()`,
//! `or_if(starts_with(..))`): then the copy writes it as it is.

use crate::common;
use crate::common::Clean;
use crate::common::Finished;

use common::{
    arguments, entry_index, messages, parts_of, repeater, s, starts_with, t, with_where, Kept,
    Recovered,
};
use syn::punctuated::Punctuated;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::quote;
use type_leak::repeater::{DigitProjectionError, DigitRepeater, Projection};
use type_leak::*;

// ── helpers ──────────────────────────────────────────────────────────────────

/// Analyzes `item` with `leaker`, and returns the Referrer with the top-level context, or the
/// errors that remain.
fn analyze_in<A: Allow>(
    mut leaker: Leaker<A>,
    item: &Item,
) -> std::result::Result<(ContextId, Referrer), ReferrerError> {
    let context = common::intern_item(&mut leaker, item);
    leaker
        .into_referrer()
        .finished()
        .map(|referrer| (context, referrer))
}

/// The errors that remain after the analysis of `leaker`.
fn errors_of<A: Allow>(leaker: Leaker<A>) -> Vec<ErrorItem> {
    leaker.into_referrer().errors().to_vec()
}

/// Asserts that the Leaker rejected `item` with exactly the `messages` (each error's headline, in
/// order; `messages()` joins them with a line break), and returns the errors.
///
/// A bug input must be rejected: a loop that skips the rejected items checks none of them, and pins
/// nothing.
fn assert_rejected<T, E: std::ops::Deref<Target = [ErrorItem]>>(
    item: &impl template_quote::ToTokens,
    result: std::result::Result<T, E>,
    messages: &[&str],
) -> Vec<ErrorItem> {
    let err = match result {
        Ok(_) => panic!("`{}` is accepted, and it does not compile", s(item)),
        Err(err) => err,
    };
    assert_eq!(common::messages(&err), messages.join("\n"), "`{}`", s(item));
    err.to_vec()
}

/// Asserts that the Leaker accepted `item`, and returns the value: the mirror of
/// `assert_rejected()`. The panic has the messages and the notes of the errors.
fn assert_accepted<T, E: std::ops::Deref<Target = [ErrorItem]>>(
    item: &impl template_quote::ToTokens,
    result: std::result::Result<T, E>,
) -> T {
    assert_accepted_as(&format!("`{}`", s(item)), result)
}

/// Like `assert_accepted()`, for a case that `what` names (the item, with its scope or option).
fn assert_accepted_as<T, E: std::ops::Deref<Target = [ErrorItem]>>(
    what: &str,
    result: std::result::Result<T, E>,
) -> T {
    result.unwrap_or_else(|err| {
        panic!(
            "{} is rejected, and it compiles: {}\n{}",
            what,
            messages(&err),
            all_notes(&err).join("\n")
        )
    })
}

/// The notes of all the errors of `err`, in order.
fn all_notes(err: &[ErrorItem]) -> Vec<String> {
    err.iter()
        .flat_map(|item| item.notes.iter().map(|(_, note)| note.clone()))
        .collect()
}

/// The helps of all the errors of `err`, in order.
fn all_helps(err: &[ErrorItem]) -> Vec<String> {
    err.iter()
        .filter_map(|item| item.help.as_ref().map(|(_, help)| help.clone()))
        .collect()
}

/// Tokens as a message writes them: `Wrap < T >` is `Wrap<T>`, `Self :: A` is `Self::A`, and a
/// path after a keyword or a separator keeps its space (`dyn ::p::Tr`, `A, ::p::X`).
fn plain(text: &str) -> String {
    let mut text = text.to_string();
    for before in [
        "as", "dyn", "impl", "for", "in", "mut", "const", "where", ",", ":", "->", "=",
    ] {
        text = text.replace(&format!("{} :: ", before), &format!("{} ::", before));
    }
    [
        (" :: ", "::"),
        (":: ", "::"),
        (" <", "<"),
        ("< ", "<"),
        (" >", ">"),
        ("& ", "&"),
        (" ,", ","),
        (" ;", ";"),
    ]
    .iter()
    .fold(text, |text, (from, to)| text.replace(from, to))
}

/// What the bound that an error of an unstable bound blames names (`Why` of
/// `src/analyze/unstable.rs`).
#[derive(Clone, Copy)]
enum Blames<'a> {
    /// A type that is leaked too.
    Leaked,
    /// `Self::A` (or `<Self as Tr>::A`), as written.
    SelfAssoc(&'a str),
    /// An associated type that rustc normalizes (`T::Item`), as written.
    Projection(&'a str),
    /// A path that may be a type alias of a projection (F64): the generic, and its bound that
    /// names it in the arguments of its path, as written.
    Hidden(&'a str, &'a str),
    /// A type that is leaked too, in a bound of the impl that rustc proves to resolve `Self::A` by
    /// the impl of the trait.
    LeakedInImpl,
}

/// The texts of what the bound names: in the headline (after "a bound of its generics names"),
/// and in the note (after "the bound `..`").
fn blame_texts(blames: Blames) -> (String, String) {
    match blames {
        Blames::Leaked | Blames::LeakedInImpl => (
            "a leaked type".to_string(),
            "names a leaked type, which the copy writes as a path through the Repeater too, and \
             rustc cannot normalize it in a bound or where predicate while it checks the bounds \
             (E0277, E0275)"
                .to_string(),
        ),
        Blames::SelfAssoc(path) => (
            format!("`{}`", plain(path)),
            format!(
                "names `{}`, which rustc normalizes to the associated type of the host in the \
                 impl of the Repeater, but not yet in the environment (E0277, E0271)",
                plain(path)
            ),
        ),
        Blames::Projection(path) => (
            format!("`{}`", plain(path)),
            format!(
                "names `{}`, which rustc normalizes in the impl of the Repeater (an impl, a \
                 predicate of the item that equates it, or a supertrait of a bound of its \
                 generic, defines it), but not yet in the environment (E0277, E0271, E0275)",
                plain(path)
            ),
        ),
        Blames::Hidden(generic, hiding) => (
            format!(
                "`{}` in the arguments of `{}`, which may hide a projection",
                generic,
                plain(hiding)
            ),
            format!(
                "names `{}` in the arguments of the bound `{}`, whose path may be a type alias \
                 of a projection that another bound of `{}` equates (an alias is not told from \
                 a struct): rustc normalizes it in the impl of the Repeater, but not yet in the \
                 environment (E0277)",
                generic,
                plain(hiding),
                generic
            ),
        ),
    }
}

/// Asserts that the Leaker rejected `item` for the type `ty` in a bound or where predicate, because
/// the environment of the copy cannot prove the bound `bound` of its generics. The error has the
/// headline and the one note that say what the bound `blames`. `ty` is `Self` for an impl's self
/// type.
fn assert_unstable<T, E: std::ops::Deref<Target = [ErrorItem]>>(
    item: &impl template_quote::ToTokens,
    result: std::result::Result<T, E>,
    ty: &str,
    bound: &str,
    blames: Blames,
) -> Vec<ErrorItem> {
    // The errors write tokens as a help does.
    let (ty, bound) = (plain(ty), plain(bound));
    let (ty, bound) = (ty.as_str(), bound.as_str());
    let (what, names) = blame_texts(blames);
    let of_self_type = ty == "Self";
    let why = match blames {
        Blames::Leaked if !of_self_type => format!(
            "the bound `{}` of its generics names a type that is leaked too: the copy writes both \
             as paths through the Repeater, and rustc cannot normalize the one in a bound or where \
             predicate while it checks the bounds (E0277, E0275)",
            bound
        ),
        Blames::Leaked => format!(
            "`Self` is the self type of the impl, which the copy writes with its leaked types as \
             paths through the Repeater, and the bound `{}` of their generics names a type that is \
             leaked too, and rustc cannot normalize the one in a bound or where predicate while it \
             checks the bounds (E0277, E0275)",
            bound
        ),
        Blames::LeakedInImpl => format!(
            "the copy for a concrete implementor resolves `{}` by the impl of the trait, which \
             needs the bound `{}` of the impl, where the copy writes the leaked type as a path \
             through the Repeater, and rustc cannot normalize the one in a bound or where \
             predicate while it checks the bounds (E0277, E0275)",
            ty, bound
        ),
        _ if !of_self_type => format!("the bound `{}` of its generics {}", bound, names),
        _ => format!(
            "`Self` is the self type of the impl, which the copy writes with its leaked types as \
             paths through the Repeater, and the bound `{}` of their generics {}",
            bound, names
        ),
    };
    let advice = match blames {
        Blames::Leaked | Blames::LeakedInImpl => {
            "write the leaked type of the bound with an absolute path".to_string()
        }
        Blames::SelfAssoc(path) | Blames::Projection(path) => {
            format!("write the bound without `{}`", plain(path))
        }
        Blames::Hidden(generic, hiding) => format!(
            "write the bound `{}` without a path that names `{}`",
            plain(hiding),
            generic
        ),
    };
    let headline = format!(
        "`{}` is in a bound or where predicate, and a bound of its generics names {}",
        ty, what
    );
    let err = assert_rejected(item, result, &[&headline]);
    // The note says why, and the help what to write.
    assert_eq!(all_notes(&err), [why], "`{}`", s(item));
    let help = format!(
        "{}, or use `{}` outside the bounds and where predicates",
        advice,
        plain(ty)
    );
    assert_eq!(all_helps(&err), [help], "`{}`", s(item));
    err
}

/// The copy of `item` (in the scope `context`) that a macro makes with `replaced()`.
fn copied(referrer: &Referrer, context: ContextId, mut item: Item) -> Item {
    common::visitor(referrer, context, common::placeholder).visit_item_mut(&mut item);
    item
}

/// Rewrites a copy of `item` (in the scope `context`), replacing the `ix`-th entry with `P<ix>`.
fn rewrite(referrer: &Referrer, context: ContextId, item: Item) -> String {
    s(&copied(referrer, context, item))
}

/// The entries of `referrer` as text, without spaces.
fn entries_text(referrer: &Referrer) -> Vec<String> {
    common::types(referrer)
        .map(|ty| s(ty).replace(' ', ""))
        .collect()
}

/// Asserts that the entries of `referrer`, the Referrer of `item`, are `expected` (without spaces).
fn assert_entries(item: &impl template_quote::ToTokens, referrer: &Referrer, expected: &[&str]) {
    assert_eq!(entries_text(referrer), expected, "`{}`", s(item));
}

/// The generics of the context of the entry `ix`, as the tokens print.
fn context_text(referrer: &Referrer, ix: usize) -> String {
    s(&common::entry(referrer, ix).generics)
}

/// Like `context_text()`, with the where clause.
fn context_text_with_where(referrer: &Referrer, ix: usize) -> String {
    generics_text(&common::entry(referrer, ix).generics)
}

/// The first note of `error`.
fn first_note(error: &ErrorItem) -> &str {
    error.notes.first().map(|(_, n)| n.as_str()).unwrap()
}

/// The Repeater impl of the entry `ix`, for the id 7.
fn impl_of(result: &Referrer, ix: usize) -> common::Impl {
    common::impls(result, &common::projection(repeater(), 7)).remove(ix)
}

/// The Repeater's impl of the entry `ix`, for `()` or the implementor `__S`, with the key of `id`
/// and the entry. Its trait is written `crate::Repeater`, as the tables name it.
fn repeater_impl_item(result: &Referrer, ix: usize, id: u64) -> ItemImpl {
    let r = common::impls(result, &common::projection(repeater(), id)).remove(ix);
    common::with_plain_repeater(
        parse_quote!(#r),
        &repeater(),
        &parse_quote!(crate::Repeater),
    )
}

/// The Repeater key of the entry `n` of the Leaker `id`, as the Referrer `result` numbers its entries.
fn key_of(result: &Referrer, id: u64, n: usize) -> u128 {
    common::key(id, common::entry_id_at(&result.clone().clean(), n))
}

/// The copy of `item`, nested in the scope `context` held by a `mod`: each entry is the projection
/// of the Repeater with `id`, with `Self` as the implementor (the nested item's own `Self` for
/// entries for any type; the others stay as written, as the macro gives no closure to
/// `with_nested_self()`).
fn macro_copy(referrer: &Referrer, context: ContextId, item: &Item, id: u64) -> File {
    let mut copy = file_of(vec![parse_quote!(mod w { #item })]);
    let projection = common::projection(parse_quote!(Repeater), id);
    referrer
        .visitor(context, &projection)
        .visit_file_mut(&mut copy);
    match copy.items.remove(0) {
        Item::Mod(ItemMod {
            content: Some((_, items)),
            ..
        }) => file_of(items),
        other => panic!("`{}` is no module", s(&other)),
    }
}

/// The generics of an entry with their where clause, as the Repeater's impl has them.
fn generics_text(generics: &Generics) -> String {
    let where_clause = &generics.where_clause;
    s(&quote!(#generics #where_clause))
}

// ── F1 ───────────────────────────────────────────────────────────────────────

/// F1 (fixed): a `?Sized` type parameter is encoded as a bare tuple element.
///
/// Trigger: `struct S<T: ?Sized, U>(Rel<T, U>)`: the arguments `(T, U)` of the Repeater made the
/// impl fail (E0277).
/// Cause: all tuple elements but the last must be `Sized`.
/// Fix: a `?Sized` parameter is encoded as `*const T`, on both sides.
#[test]
fn f01_unsized_type_param_encoding() {
    // The item, and the encoding of the arguments of its entry. The bound is on the parameter,
    // wherever it was written (a where predicate is moved there).
    let cases: Vec<(ItemStruct, &str)> = vec![
        (
            parse_quote!(
                pub struct S<T: ?Sized, U>(Rel<T, U>);
            ),
            "(* const T , U)",
        ),
        (
            parse_quote!(
                pub struct S<A, B: ?Sized, C>(Rel<A, B, C>);
            ),
            "(A , * const B , C)",
        ),
        (
            parse_quote!(
                pub struct S<T, U: ?Sized>(Rel<T, U>);
            ),
            "(T , * const U)",
        ),
        (
            parse_quote!(
                pub struct S<T, U>(Rel<T, U>)
                where
                    T: ?Sized;
            ),
            "(* const T , U)",
        ),
        (
            parse_quote!(
                pub struct S<'a, T: ?Sized + 'a, U>(&'a Rel<T, U>);
            ),
            "(& 'a () , * const T , U , & 'a T , & 'a U)",
        ),
    ];
    for (item, encoded) in cases {
        let mut leaker = common::std_leaker();
        leaker.intern_struct(&item);
        let result = leaker.into_referrer();
        let referrer = assert_accepted(&item, result.clone().finished());
        assert_eq!(referrer.iter().count(), 1, "`{}`", s(&item));
        let r = impl_of(&result, 0);
        assert_eq!(s(&common::impl_args(&r)), encoded, "`{}`", s(&item));
        // The Referrer passes each parameter by its own name: the same encoding.
        let on_referrer_side =
            common::repeater_args(common::entry(&referrer, 0), common::identity(), None).unwrap();
        assert_eq!(s(&on_referrer_side), encoded, "`{}`", s(&item));
    }
}

// ── F2 ───────────────────────────────────────────────────────────────────────
/// F2 (fixed): a bound and a where predicate that both name an entry, in one item.
///
/// Trigger: `struct S<T: Fn(Rel)>(Wrap<T>) where Wrap<T>: Sized` (also in a trait): the impl for
/// `Wrap<T>` needs `T: Fn(Rel)` as written, the copy has the projection (E0277, E0275, E0284).
/// Cause: rustc does not normalize a projection in a bound while it checks bounds.
/// Fix: rejected (`Leaker` docs, "Bounds that name leaked types").
#[test]
fn f02_bound_names_leaked_type_env_cycle() {
    let items: Vec<Item> = vec![
        parse_quote!(
            pub struct S<T: Fn(Rel)>(Wrap<T>)
            where
                Wrap<T>: Sized;
        ),
        parse_quote!(
            pub trait Tr<T: Fn(Rel)> {
                fn f(&self, a: Wrap<T>)
                where
                    Wrap<T>: Sized;
            }
        ),
        parse_quote!(
            pub trait Tr2 {
                fn f<T: Fn(Rel)>(&self, a: Wrap<T>)
                where
                    Wrap<T>: Sized;
            }
        ),
    ];
    // The rejection is the fix: each is rejected, and the copy of none exists.
    for item in &items {
        assert_unstable(
            item,
            analyze_in(common::std_leaker(), item),
            "Wrap < T >",
            "T : Fn (Rel)",
            Blames::Leaked,
        );
    }
    // The control: `T: Sized` names no entry. It is accepted.
    let control: Item = parse_quote!(
        pub trait Tr3 {
            fn f<T: Fn(Rel)>(&self, a: Wrap<T>)
            where
                T: Sized;
        }
    );
    let (context, referrer) = assert_accepted(&control, analyze_in(common::std_leaker(), &control));
    assert_eq!(
        rewrite(&referrer, context, control),
        "pub trait Tr3 { fn f < T : Fn (P < 0usize >) > (& self , a : P < 1usize >) where T : Sized ; }"
    );
}

// ── F3 ───────────────────────────────────────────────────────────────────────

/// F3 (fixed): a where predicate that names a lifetime drags its type parameter into the context.
///
/// Trigger: `struct S<'a, T> where T: Iterator<Item = Bl<'a>> {..}`: the context of `Bl<'a>` was
/// `<'a, T: ..>`, not `<'a>` as with an inline bound, so the Visitor never found the entry.
/// Fix: a where predicate on a generic is a bound of it, as the inline one is.
#[test]
fn f03_where_predicate_pulls_param_into_context() {
    let items: Vec<Item> = vec![
        // The inline bound.
        parse_quote! {
            pub struct S1<'a, T: Iterator<Item = crate::base::Bl<'a>>> {
                f1: ::core::marker::PhantomData<&'a ()>,
                f2: ::core::marker::PhantomData<*const T>,
            }
        },
        // The same bound as a where predicate.
        parse_quote! {
            pub struct S<'a, T> where T: Iterator<Item = crate::base::Bl<'a>> {
                f1: ::core::marker::PhantomData<&'a ()>,
                f2: ::core::marker::PhantomData<*const T>,
            }
        },
        // With the entry in a field as well.
        parse_quote! {
            pub struct S2<'a, T> where T: Iterator<Item = crate::base::Bl<'a>> {
                f1: crate::base::Bl<'a>,
                f2: ::core::marker::PhantomData<*const T>,
            }
        },
    ];
    for item in items {
        let (context, referrer) = analyze_in(common::std_leaker(), &item).unwrap();
        // The context of `Bl<'a>` is `<'a>`, inline or not.
        assert_eq!(
            common::entries_with_generics(&referrer),
            [common::e("crate :: base :: Bl < 'a >", "< 'a >")],
            "{}",
            s(&item)
        );
        let copy = rewrite(&referrer, context, item.clone());
        assert!(
            !copy.contains("Bl"),
            "the entry `Bl<'a>` is not rewritten: {}",
            copy
        );
    }
}

// ── F5 ───────────────────────────────────────────────────────────────────────

/// F5 (fixed for the self type of an impl; limitation elsewhere): no `T: 'a` is recorded for a path
/// with a lifetime; a written bound is.
///
/// Trigger: `impl<'a, T> E<'a, T>` with `struct E<'a, T> { f: &'a mut T }`: rustc infers `T: 'a`,
/// and the Repeater's impl of the self type `E<'a, T>` had none (E0309, ISSUES #22 L1).
/// Fix: since the self-type step, the self type of an impl is no entry.
/// Limitation: the same path as an entry elsewhere (`x: E<'a, T>`) still gets no `T: 'a`, as the
/// Leaker cannot read a path's definition (`Leaker` docs, "Outlives bounds"). Write the bound: it
/// is recorded.
#[test]
fn f05_inferred_outlives_of_self_type() {
    let encode = |result: &Referrer, ix: usize| common::impl_args(&impl_of(result, ix));

    // The self type is no entry.
    let item: ItemImpl = parse_quote! {
        impl<'a, T> E<'a, T> { pub fn f(&self) -> Rel { loop {} } }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    let found: Vec<String> = common::types(&referrer).map(s).collect();
    assert_eq!(found, ["Rel"]);

    // As an argument: nothing is recorded, so the impl cannot prove `T: 'a`.
    let item: ItemImpl = parse_quote! {
        impl<'a, T> ::p::S<'a, T> { pub fn f(&self, x: E<'a, T>) {} }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    let ix = entry_index(&referrer, "E < 'a , T >");
    assert_eq!(context_text(&referrer, ix), "< 'a , T >");
    assert_eq!(encode(&referrer, ix), parse_quote!((&'a (), T)));

    // With the bound written: recorded, and encoded.
    let item: ItemImpl = parse_quote! {
        impl<'a, T: 'a> ::p::S<'a, T> { pub fn f(&self, x: E<'a, T>) {} }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    let ix = entry_index(&referrer, "E < 'a , T >");
    assert_eq!(context_text(&referrer, ix), "< 'a , T : 'a >");
    assert_eq!(encode(&referrer, ix), parse_quote!((&'a (), T, &'a T)));
    // The impl declares the generics without the encoded bound.
    assert_eq!(s(&impl_of(&referrer, ix).generics), "< 'a , T >");
}

// ── F6 ───────────────────────────────────────────────────────────────────────

/// F6 (fixed): `intern_impl` accepts `Self::A` of the implemented trait in a leaked type.
///
/// Trigger: `impl ::leaker::m::Tr for u8 { type A = u8; fn f(&self, x: Rel<Self::A>) {} }`: the
/// impl `type Type = Rel<Self::A>;` names no trait for `A` (E0220).
/// Fix: an error that asks for `<Self as ::leaker::m::Tr>::A`. A type that holds `Self::A` is
/// copied as written if it has no relative path, else its parts are the entries.
#[test]
fn f06_impl_assoc_type_of_self_in_repeater() {
    let item: ItemImpl = parse_quote! {
        impl ::leaker::m::Tr for u8 {
            type A = u8;
            fn f(&self, x: Rel<Self::A>) {}
        }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_impl(&item);
    let err = errors_of(leaker);
    // The headline says what to write, with the trait of the impl.
    assert_eq!(
        messages(&err),
        "write `<Self as ::leaker::m::Tr>::A` instead of `Self::A` in `Rel<Self::A>`: the copy \
         cannot tell which trait `A` comes from"
    );
    assert_eq!(
        err[0].help_text(),
        Some("replace `Self::A` with `<Self as ::leaker::m::Tr>::A`")
    );

    // A bound of the generics of the entry that names it (the self type `W<T>` is no entry).
    let item: ItemImpl = parse_quote! {
        impl<T: ::p::Tr<Self::A>> ::leaker::m::Tr for W<T> {
            type A = u8;
            fn f(&self, x: Rel<T>) {}
        }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_impl(&item);
    let err = errors_of(leaker);
    let headlines: Vec<&str> = err.iter().map(|item| item.message.as_str()).collect();
    assert_eq!(
        headlines[..1],
        ["write `<Self as ::leaker::m::Tr>::A` instead of `Self::A` in a bound of the generics of \
          `Rel<T>`: the copy cannot tell which trait `A` comes from"]
    );

    // Accepted: not in an entry, or the trait is named, or in a trait.
    let impls: Vec<ItemImpl> = vec![
        parse_quote! {
            impl ::leaker::m::Tr for u8 { type A = u8; fn f(&self, x: Vec<Self::A>) {} }
        },
        parse_quote! {
            impl ::leaker::m::Tr for u8 {
                type A = u8;
                fn f(&self, x: Rel<<Self as ::leaker::m::Tr>::A>) {}
            }
        },
    ];
    for item in impls {
        let mut leaker = common::std_leaker();
        leaker.intern_impl(&item);
        leaker.into_referrer().clean();
    }
    // A type that holds `Self::A` is not leaked whole, however many entries it would cover: the
    // fewest entries are its parts (`Rel` and `Rel2`), not the function pointer.
    let item: ItemImpl = parse_quote! {
        impl ::leaker::m::Tr for u8 {
            type A = u8;
            fn f(&self, x: fn(Rel, Rel2) -> Self::A) {}
        }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_impl(&item);
    let mut entries = common::type_texts(&leaker.into_referrer().clean());
    entries.sort();
    assert_eq!(entries, ["Rel", "Rel2"]);
    let item: ItemTrait = parse_quote! {
        pub trait Tr { type A; fn f(&self, x: Rel<Self::A>); }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&item);
    assert_eq!(
        s(leaker.into_referrer().clean().iter().next().unwrap().1),
        "Rel < Self :: A >"
    );
}

// ── F7 ───────────────────────────────────────────────────────────────────────

/// F7 (fixed): a method lifetime in a leaked path, and in the return type.
///
/// Trigger: `fn f<'x>(&self, a: Wrap<'x>) -> &'x u8` in a trait, `Wrap<'x>` leaked: the copy names
/// `'x` only in a projection, so rustc makes it early-bound (E0195).
/// Fix: an error with the E0195 note (`Leaker` docs, "Method lifetimes"), unless another input
/// keeps `'x` as written, a bound makes it early-bound in both, or it is the trait's.
#[test]
fn f07_method_lifetime_in_leaked_path() {
    let rejected: Vec<ItemTrait> = vec![
        parse_quote!(
            pub trait Tr {
                fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            }
        ),
        parse_quote!(
            pub trait Tr1 {
                fn f<'x>(&self, a: Wrap<'x>) -> Wrap<'x>;
            }
        ),
        // The path holds the lifetime in an argument, however deep.
        parse_quote!(
            pub trait Tr3 {
                fn f<'x>(&self, a: Rel<&'x u8>, b: Vec<Wrap<'x>>) -> &'x u8;
            }
        ),
        // Only the second lifetime is kept.
        parse_quote!(
            pub trait Tr9 {
                fn f<'x, 'y>(&self, a: Wrap<'x>, b: &'y u8) -> (&'x u8, &'y u8);
            }
        ),
    ];
    for item in rejected {
        let mut leaker = common::std_leaker();
        leaker.intern_trait(&item);
        let result = leaker.into_referrer();
        let err = result.errors();
        assert!(!err.is_empty(), "`{}` is accepted", item.ident);
        let note = first_note(&err[0]);
        assert!(
            note.contains("`'x`") && note.contains("(E0195)"),
            "`{}`: {}",
            item.ident,
            note
        );
    }
    let accepted: Vec<ItemTrait> = vec![
        parse_quote!(
            pub trait Tr2 {
                fn f<'x>(&self, a: &'x u8) -> Wrap<'x>;
            }
        ),
        // Another argument keeps it, `&'x self` too.
        parse_quote!(
            pub trait Tr4 {
                fn f<'x>(&self, a: &'x u8, b: Wrap<'x>) -> &'x u8;
                fn g<'x>(&'x self, a: Wrap<'x>) -> &'x u8;
            }
        ),
        // Kept as written in a type that is not leaked, however deep: a path of the allowed
        // names, a function pointer, a tuple, or the type that holds the path.
        parse_quote!(
            pub trait Tr8 {
                fn f<'x>(&self, a: Option<&'x str>, b: Wrap<'x>) -> &'x str;
                fn g<'x>(&self, a: for<'h> fn(&'h u8, &'x u8), b: Wrap<'x>) -> &'x u8;
                fn h<'x>(&self, a: Box<(&'x u8, Wrap<'x>)>) -> &'x u8;
                fn i<'x>(&self, a: &'x Wrap<'x>) -> &'x u8;
            }
        ),
        // A bound makes it early-bound in both.
        parse_quote!(
            pub trait Tr5 {
                fn f<'x, 'y: 'x>(&self, a: Wrap<'x>, b: &'y u8) -> &'x u8;
                fn g<'x>(&self, a: Wrap<'x>) -> &'x u8
                where
                    Self: 'x;
                fn h<'x, T: 'x>(&self, a: Wrap<'x>, t: T) -> &'x u8;
            }
        ),
        // No input mentions it, or the output does not: nothing to compare.
        parse_quote!(
            pub trait Tr6 {
                fn f<'x>(&self) -> Wrap<'x>;
                fn g<'x>(&self, a: Wrap<'x>);
            }
        ),
        // A lifetime of the trait is not a lifetime of the method.
        parse_quote!(
            pub trait Tr7<'a> {
                fn f(&self, a: Wrap<'a>) -> &'a u8;
            }
        ),
    ];
    for item in accepted {
        let mut leaker = common::std_leaker();
        leaker.intern_trait(&item);
        leaker.into_referrer().clean();
    }
}

// ── F8 ───────────────────────────────────────────────────────────────────────

/// F8 (fixed): the bounds of a generic are merged and printed with an ambiguous `+`.
///
/// Trigger: `struct S<T: Clone>(Rel<T>) where T: Fn(()) -> &'static dyn Any` was printed `Fn(()) ->
/// &'static dyn Any + Clone` (E0225).
/// Cause: the return type of `Fn` sugar needs parentheses when another bound follows.
/// Fix: the canonical bounds parenthesize it. The test checks the printed generics (syn parses what
/// rustc rejects).
#[test]
fn f08_merged_bound_ambiguous_plus() {
    // The bounds of three shapes, sorted: `Fn() -> (..)` is parenthesized before another bound.
    let three =
        "< T : :: core :: ops :: Fn (()) -> (& 'static dyn :: core :: any :: Any) + :: core \
                 :: ops :: FnMut () -> (* const dyn :: core :: any :: Any) + :: core :: ops :: \
                 FnOnce () -> (fn () -> & 'static dyn :: core :: any :: Any) + Clone + Send >";
    // The item, the generics of the context of its entry, and those of the Repeater's impl.
    let items: Vec<(ItemStruct, &str, &str)> = vec![
        (
            parse_quote! {
                pub struct S<T: Clone>(pub Rel<T>)
                where
                    T: ::core::ops::Fn(()) -> &'static dyn ::core::any::Any;
            },
            "< T : :: core :: ops :: Fn (()) -> (& 'static dyn :: core :: any :: Any) + Clone >",
            "< T : :: core :: ops :: Fn (()) -> (& 'static dyn :: core :: any :: Any) + Clone >",
        ),
        // Several bounds of this kind, through a pointer and a function pointer.
        (
            parse_quote! {
                pub struct S<T: Clone + Send>(pub Rel<T>)
                where
                    T: ::core::ops::Fn(()) -> &'static dyn ::core::any::Any,
                    T: ::core::ops::FnMut() -> *const dyn ::core::any::Any,
                    T: ::core::ops::FnOnce() -> fn() -> &'static dyn ::core::any::Any;
            },
            three,
            three,
        ),
        // The same, with the return types parenthesized in the source: the same generics.
        (
            parse_quote! {
                pub struct S<T: Clone + Send>(pub Rel<T>)
                where
                    T: ::core::ops::Fn(()) -> (&'static dyn ::core::any::Any),
                    T: ::core::ops::FnMut() -> (*const dyn ::core::any::Any),
                    T: ::core::ops::FnOnce() -> (fn() -> &'static dyn ::core::any::Any);
            },
            three,
            three,
        ),
        // A return type with several bounds needs them even if the bound is the last.
        (
            parse_quote! {
                pub struct S<T: ::core::ops::Fn(()) -> (dyn ::core::any::Any + Send)>(pub Rel<T>);
            },
            "< T : :: core :: ops :: Fn (()) -> (dyn :: core :: any :: Any + Send) >",
            "< T : :: core :: ops :: Fn (()) -> (dyn :: core :: any :: Any + Send) >",
        ),
        // A bound that the context gets from a lifetime that the entry names: the last one.
        (
            parse_quote! {
                pub struct S<'a, T: ::core::ops::Fn(()) -> &'static dyn ::core::any::Any>(pub Rel<&'a T>);
            },
            "< 'a , T : 'a + :: core :: ops :: Fn (()) -> & 'static dyn :: core :: any :: Any >",
            "< 'a , T : :: core :: ops :: Fn (()) -> & 'static dyn :: core :: any :: Any >",
        ),
    ];
    for (item, context, impl_generics_text) in &items {
        let mut leaker = common::std_leaker();
        leaker.intern_struct(item);
        let result = leaker.into_referrer();
        let referrer = result.clone().clean();
        assert_eq!(referrer.iter().count(), 1, "`{}`", s(item));
        assert_eq!(context_text(&referrer, 0), *context, "`{}`", s(item));
        assert_eq!(
            s(&impl_of(&result, 0).generics),
            *impl_generics_text,
            "`{}`",
            s(item)
        );
    }
}

// ── F9 ───────────────────────────────────────────────────────────────────────
/// F9 (fixed): `Self` replaced by a reference to a function pointer is printed without parentheses.
///
/// Trigger: `where Self: 'y` copied for the host `&'static unsafe fn(i32, R0)`: `&'static unsafe
/// fn(i32, R0): 'y` does not parse.
/// Cause: after a function pointer with no output, rustc reads `:` as its return type.
/// Fix: the replacement of `Self` parenthesizes a bounded type that needs it, wherever it is
/// written.
#[test]
fn f09_fn_pointer_self_predicate_print() {
    let item: ItemTrait = parse_quote! {
        pub trait Tr {
            fn m<'y>(&self, a: u8) where Self: 'y;
            fn n(&self, a: u8) where Self: Clone;
            fn r(&self) -> Rel<Self> where Self: Clone;
        }
    };
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().clean();
    // The self type, and the bounded type of the where predicates of the copy.
    let self_tys: Vec<(Type, &str)> = vec![
        (
            parse_quote!(&'static unsafe fn(i32, R0)),
            "(& 'static unsafe fn (i32 , R0))",
        ),
        (parse_quote!(*const fn(i32)), "(* const fn (i32))"),
        (
            parse_quote!(fn(i32) -> &'static fn(u8)),
            "(fn (i32) -> & 'static fn (u8))",
        ),
        (parse_quote!(fn(i32)), "fn (i32)"),
    ];
    for (self_ty, bounded) in self_tys {
        let mut copy = Item::Trait(item.clone());
        common::visitor(&referrer, context, common::placeholder)
            .with_self(self_ty.clone())
            .visit_item_mut(&mut copy);
        assert_eq!(
            s(&copy),
            format!(
                "pub trait Tr {{ fn m < 'y > (& self , a : u8) where {b} : 'y ; fn n (& self , a : \
                 u8) where {b} : Clone ; fn r (& self) -> P < 0usize > where {b} : Clone ; }}",
                b = bounded
            ),
        );
    }

    // The pointee of a reference and of a pointer.
    let item: ItemTrait = parse_quote! {
        pub trait Tr2 {
            fn p(&self, a: &Self, b: *const Self, c: Box<Self>) where &'static Self: Clone;
        }
    };
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().clean();
    let self_ty: Type = parse_quote!(dyn ::core::any::Any + Send + 'static);
    let mut copy = Item::Trait(item.clone());
    common::visitor(&referrer, context, common::placeholder)
        .with_self(self_ty)
        .visit_item_mut(&mut copy);
    assert_eq!(
        s(&copy),
        "pub trait Tr2 { fn p (& self , a : & (dyn :: core :: any :: Any + Send + 'static) , b : \
         * const (dyn :: core :: any :: Any + Send + 'static) , c : Box < dyn :: core :: any :: \
         Any + Send + 'static >) where & 'static (dyn :: core :: any :: Any + Send + 'static) : \
         Clone ; }"
    );
}

// ── F11 ──────────────────────────────────────────────────────────────────────

/// F11 (fixed): a copy of an impl whose self type is an entry.
///
/// Trigger: `impl<T> ::p::Tr for Imp<T> {}` with `Imp` relative: the copy's self type was a
/// projection, which does not constrain `T` (E0207; E0118 or E0116 inherent).
/// Fix: since the self-type step, the self type of an impl is no entry, and the copy writes the
/// header as written. Left as is (ISSUES #22 i-1): a visited header still has a type replaced where
/// an entry elsewhere has its tokens and context.
#[test]
fn f11_copied_impl_param_constrained_only_by_leaked_type() {
    let item: ItemImpl = parse_quote! {
        impl<T> ::p::Tr for Imp<T> {}
    };
    let mut leaker = common::std_leaker();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    assert!(referrer.is_empty());
    assert_eq!(
        rewrite(&referrer, context, Item::Impl(item.clone())),
        s(&item)
    );
    // The same type in a method is an entry, and the visitor replaces it in the header too.
    let item: ItemImpl = parse_quote! {
        impl<T> ::p::Tr for Imp<T> { fn f(&self, x: Imp<T>) {} }
    };
    let mut leaker = common::std_leaker();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        rewrite(&referrer, context, Item::Impl(item)),
        s(&quote! {
            impl<T> ::p::Tr for P<0usize> { fn f(&self, x: P<0usize>) {} }
        })
    );
}

// ── F12 ──────────────────────────────────────────────────────────────────────

/// The lifetimes of the inputs of a signature as rustc's elision counts them: each elided one is
/// its own, a named one counts once. A function pointer or `Fn(..)` inside has its own binder.
#[derive(Default)]
struct Lifetimes {
    elided: usize,
    named: Vec<String>,
}

impl Lifetimes {
    fn count(&self) -> usize {
        self.elided + self.named.len()
    }
}

impl<'ast> Visit<'ast> for Lifetimes {
    fn visit_type_reference(&mut self, i: &'ast TypeReference) {
        if i.lifetime.is_none() {
            self.elided += 1;
        }
        syn::visit::visit_type_reference(self, i)
    }
    fn visit_lifetime(&mut self, i: &'ast Lifetime) {
        if i.ident == "_" {
            self.elided += 1;
        } else if !self.named.contains(&i.to_string()) {
            self.named.push(i.to_string());
        }
    }
    fn visit_type_bare_fn(&mut self, _: &'ast TypeBareFn) {}
    fn visit_parenthesized_generic_arguments(&mut self, _: &'ast ParenthesizedGenericArguments) {}
}

/// The signatures that a copy leaves: the sugar of `Fn(..) -> ..`, function pointers, and those
/// whose elided output lifetime elision cannot resolve.
#[derive(Default)]
struct Signatures {
    /// How many there are.
    count: usize,
    /// Those that elision cannot resolve.
    broken: Vec<String>,
}

impl Signatures {
    fn check<'a>(&mut self, inputs: impl IntoIterator<Item = &'a Type>, output: &ReturnType) {
        self.count += 1;
        let mut in_output = Lifetimes::default();
        in_output.visit_return_type(output);
        let mut lifetimes = Lifetimes::default();
        for input in inputs {
            lifetimes.visit_type(input);
        }
        if in_output.elided > 0 && lifetimes.count() != 1 {
            self.broken.push(format!(
                "{} (the inputs have {} lifetimes)",
                s(output),
                lifetimes.count()
            ));
        }
    }
}

/// The signatures in `item`.
fn signatures_of(item: &Item) -> Signatures {
    let mut signatures = Signatures::default();
    signatures.visit_item(item);
    signatures
}

impl<'ast> Visit<'ast> for Signatures {
    fn visit_parenthesized_generic_arguments(&mut self, i: &'ast ParenthesizedGenericArguments) {
        self.check(&i.inputs, &i.output);
        syn::visit::visit_parenthesized_generic_arguments(self, i)
    }
    fn visit_type_bare_fn(&mut self, i: &'ast TypeBareFn) {
        self.check(i.inputs.iter().map(|arg| &arg.ty), &i.output);
        syn::visit::visit_type_bare_fn(self, i)
    }
}

/// The entries of `item` and its copy, made as a macro does: each entry is replaced by the
/// projection of the Repeater, with the arguments of the entry encoded by the const slots.
fn f12_copy(item: &ItemTrait) -> std::result::Result<(Vec<String>, Item), ReferrerError> {
    f12_copy_with(common::std_leaker(), item)
}

/// Like `f12_copy()`, with the Leaker `leaker`.
fn f12_copy_with<A: Allow>(
    mut leaker: Leaker<A>,
    item: &ItemTrait,
) -> std::result::Result<(Vec<String>, Item), ReferrerError> {
    let context = leaker.intern_trait(item);
    let referrer = leaker.into_referrer().finished()?;
    let mut copy = Item::Trait(item.clone());
    let repeater = common::repeater();
    common::visitor(&referrer, context, |_, ix, entry| {
        let self_ty: Type = parse_quote!(());
        common::projection(repeater.clone(), 0)
            .type_of(&self_ty, entry, ix)
            .unwrap()
    })
    .visit_item_mut(&mut copy);
    Ok((common::type_texts(&referrer), copy))
}

/// F12 (fixed): an elided output lifetime in the `Fn` sugar or a function pointer, next to an entry
/// that has lifetimes.
///
/// Trigger: `Box<dyn Fn(&Rel<T>) -> &u8>` in `trait Tr<'a, T: 'a>`: the replacement of `Rel<T>`
/// names `'a`, so elision sees more input lifetimes (E0106).
/// Fix: the whole holder is the entry, which keeps the elision as written. Where nothing can hold
/// it (a bound), an error with the E0106 note. A method gets a lifetime of its own (F141).
#[test]
fn f12_elided_lifetime_in_fn_sugar_with_generics() {
    // Where the entry has lifetimes, the holder is the entry, whatever it is.
    for (item, holder) in [
        (
            parse_quote! {
                pub trait Tr<'a, T: 'a> { fn f(&self, x: Box<dyn Fn(&Rel<T>) -> &u8>); }
            },
            "dyn Fn (& Rel < T >) -> & u8",
        ),
        (
            parse_quote! {
                pub trait Tr<'a, T: 'a> { fn f(&self, x: fn(&Rel<T>) -> &u8); }
            },
            "fn (& Rel < T >) -> & u8",
        ),
        (
            parse_quote! {
                pub trait Tr<'a, T: 'a> { fn f(&self, x: &'a dyn Fn(&Rel<T>) -> &u8); }
            },
            "& 'a dyn Fn (& Rel < T >) -> & u8",
        ),
    ] {
        let item: ItemTrait = item;
        let (entries, copy) = f12_copy(&item).unwrap();
        assert_eq!(entries, [holder], "{}", s(&item));
        let signatures = signatures_of(&copy);
        assert_eq!(signatures.count, 0, "nothing of it is left: {}", s(&copy));
    }
    // The control: no lifetime in the arguments of the entry, so the sugar is left as written,
    // with the elided lifetime of its input as the only one.
    for item in [
        parse_quote! {
            pub trait Tr1<T> { fn f(&self, x: Box<dyn Fn(&Rel<T>) -> &u8>); }
        },
        parse_quote! {
            pub trait Tr1<T> { fn f(&self, x: fn(&Rel<T>) -> &u8); }
        },
    ] {
        let item: ItemTrait = item;
        let (entries, copy) = f12_copy(&item).unwrap();
        assert_eq!(entries, ["Rel < T >"], "{}", s(&item));
        let signatures = signatures_of(&copy);
        assert_eq!(signatures.count, 1, "{}", s(&copy));
        assert!(signatures.broken.is_empty(), "{:?}", signatures.broken);
    }
    // Where the elision is not at stake, the entry is left alone: the output names its lifetime,
    // has none, or a method takes it from its receiver.
    for item in [
        parse_quote! {
            pub trait Tr<'a, T: 'a> { fn f(&self, x: Box<dyn Fn(&Rel<T>) -> Rel<T>>); }
        },
        parse_quote! {
            pub trait Tr<'a, T: 'a> {
                fn f(&self, x: Box<dyn for<'x> Fn(&'x Rel<T>) -> &'x u8>);
            }
        },
        parse_quote! {
            pub trait Tr<'a, T: 'a> { fn f(&self, x: Box<dyn Fn(&u8) -> &Rel<T>>); }
        },
        parse_quote! {
            pub trait Tr<'a, T: 'a> { fn f(&self, x: &Rel<T>) -> &u8; }
        },
    ] {
        let item: ItemTrait = item;
        let (entries, copy) = f12_copy(&item).unwrap();
        assert_eq!(entries, ["Rel < T >"], "{}", s(&item));
        let signatures = signatures_of(&copy);
        assert!(signatures.broken.is_empty(), "{:?}", signatures.broken);
    }
    // A method with no lifetime of its receiver: the copy names the elided output as a lifetime of
    // the method (F141).
    for item in [
        parse_quote! { pub trait Tr<'a, T: 'a> { fn f(x: &Rel<T>) -> &u8; } },
        parse_quote! { pub trait Tr<'a, T: 'a> { fn f(self: Box<Self>, x: &Rel<T>) -> &u8; } },
    ] {
        let item: ItemTrait = item;
        let (entries, copy) = assert_accepted(&item, f12_copy(&item));
        assert_eq!(entries, ["Rel < T >"], "{}", s(&item));
        let copy = s(&copy);
        assert!(copy.contains("fn f < '__tl_e0 > ("), "{}", copy);
        assert!(copy.contains("x : & '__tl_e0 <"), "{}", copy);
        assert!(copy.contains(") -> & '__tl_e0 u8 ;"), "{}", copy);
    }
    // Where nothing can hold the signature (a bound), the item is rejected, not copied wrongly.
    for item in [
        parse_quote! { pub trait Tr<'a, T: 'a> { fn f<F: Fn(&Rel<T>) -> &u8>(&self, f: F); } },
        parse_quote! { pub trait Tr<'a, T: 'a, F: Fn(&Rel<T>) -> &u8> {} },
        // Also where the holder cannot be leaked: a trait object under an elided reference.
        parse_quote! { pub trait Tr<'a, T: 'a> { fn f(&self, x: &dyn Fn(&Rel<T>) -> &u8); } },
    ] {
        let item: ItemTrait = item;
        let err = f12_copy(&item)
            .err()
            .unwrap_or_else(|| panic!("{} is accepted", s(&item)));
        let note = first_note(&err[0]);
        assert!(note.contains("E0106"), "{}: {}", s(&item), note);
    }
}

// ── F13 ──────────────────────────────────────────────────────────────────────

/// F13 (fixed): a bound of an impl's generics names `Self`, and the self type is an entry.
///
/// Trigger: `impl<T> S<T> where T: AsRef<Option<Self>> { fn f(&self, a: Rel) {} }` (also inline, in
/// a trait impl, or `impl<T: AsRef<Self>> ::p::W<Rel<T>>`): the entry `S<T>` is its own `Self`
/// (E0277, E0391).
/// Fix: first an error; since the self-type step, the self type of an impl is no entry, so the
/// bound makes no cycle. Such an impl is accepted with the entries of the rest of the item, also
/// nested, and the copy writes the header as written.
#[test]
fn f13_impl_bound_names_self_of_leaked_self_type() {
    // Each with the entries of the rest of the item: no type of the self type.
    let items: Vec<(ItemImpl, &[&str])> = vec![
        (
            parse_quote!(
                impl<T> S<T>
                where
                    T: AsRef<Option<Self>>,
                {
                    fn f(&self, a: Rel) {}
                }
            ),
            &["Rel"],
        ),
        (
            parse_quote!(
                impl<T: AsRef<[Self]>, const N: usize> S<T, N> {
                    fn f(&self, a: Rel) {}
                }
            ),
            &["Rel"],
        ),
        (
            parse_quote!(
                impl<T> ::p::Tr for S<T>
                where
                    T: AsRef<Option<Self>>,
                {
                    fn f(&self, a: Rel) {}
                }
            ),
            &["Rel"],
        ),
        (
            parse_quote!(
                impl<T: AsRef<Self>> ::p::W<Rel<T>> {
                    fn f(&self, a: Rel) {}
                }
            ),
            &["Rel"],
        ),
        (
            parse_quote!(
                impl<'a, T: 'a> ::p::Tr<Rel2> for ::p::W<&'a Rel<T>> where T: AsRef<Self> {}
            ),
            &["Rel2"],
        ),
        (
            parse_quote!(
                impl<'a, T: AsRef<Self>> ::p::Tr for ::p::W<&'a (Rel2, T)> {}
            ),
            &[],
        ),
        // An optional type of another crate in the self type.
        (
            parse_quote!(
                impl<T: AsRef<Self>, U> ::p::Tr<Rel<U>> for ::p::W<::ext::S<T>, ::ext::V<U>> {}
            ),
            &["Rel<U>"],
        ),
        // `Self` in a signature, a method's bound, and a predicate on the type itself.
        (
            parse_quote!(
                impl<T: Clone> S<T> {
                    fn f(&self, a: Option<Self>) {}
                }
            ),
            &[],
        ),
        (
            parse_quote!(
                impl<T, U> ::p::W<T, Rel<U>> {
                    fn f<X: AsRef<Self>>(&self, x: X, a: Rel) {}
                }
            ),
            &["Rel"],
        ),
        (
            parse_quote!(
                impl<T, U> ::p::W<T, Rel<U>> where Self: Sized {}
            ),
            &[],
        ),
        // An entry in the trait's arguments and in a method that depends on `Self`.
        (
            parse_quote!(
                impl<T: AsRef<Self>, U> ::p::Tr<Rel2<T>> for ::p::W<T, Rel<U>> {}
            ),
            &["Rel2<T>"],
        ),
        (
            parse_quote!(
                impl<T: AsRef<Self>, U> ::p::W<T, Rel<U>> {
                    fn f(&self, a: Rel2<T>) {}
                }
            ),
            &["Rel2<T>"],
        ),
        // A written `Self: 'a` (F143).
        (
            parse_quote!(
                impl<'a> S<'a> where Self: 'a {}
            ),
            &[],
        ),
    ];
    let mut found = Vec::new();
    for (item, _) in &items {
        let item = Item::Impl(item.clone());
        let (context, referrer) = assert_accepted(&item, analyze_in(common::p_leaker(), &item));
        found.push(entries_text(&referrer));
        let copy = copied(&referrer, context, item.clone());
        if let (Item::Impl(copy), Item::Impl(item)) = (&copy, &item) {
            assert_eq!(s(&copy.self_ty), s(&item.self_ty));
        }
        // Also as a nested item.
        let mut leaker = common::p_leaker();
        leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
        assert!(errors_of(leaker).is_empty(), "{}", s(&item));
    }
    let expected: Vec<Vec<String>> = (items.iter())
        .map(|(_, entries)| entries.iter().map(|e| e.to_string()).collect())
        .collect();
    assert_eq!(found, expected);
}

// ── F14 ──────────────────────────────────────────────────────────────────────

/// How an item of F14 ends: accepted, with its copy, or rejected, for the type and the bound that
/// the error names.
type Outcome<'a> = std::result::Result<&'a str, (&'a str, &'a str)>;

/// F14 (fixed): a method's where predicate names `Self::A`, in an impl whose own bound names a
/// leaked type.
///
/// Trigger: `impl<T> ::p::Tr<T> for u8 where T: Fn(Rel) { type A1 = u8; fn m<X>(&self, a: Rel)
/// where X: Into<Self::A1> {} }`: rustc normalizes `Self::A1` with the impl, which needs `T:
/// Fn(Rel)` as written (E0277).
/// Cause: the contexts of `Rel` and `Self::A1` have no generics, so F2's check missed the impl's
/// bounds.
/// Fix: in an impl, the impl's bounds count for `Self::A` in a predicate.
#[test]
fn f14_impl_predicate_names_self_projection_with_leaked_bound() {
    let items: Vec<(Item, Outcome)> = vec![
        (
            parse_quote!(
                impl<T> ::p::Tr<T> for u8
                where
                    T: Fn(Rel),
                {
                    type A1 = u8;
                    fn m<X>(&self, a: Rel)
                    where
                        X: Into<Self::A1>,
                    {
                    }
                }
            ),
            Err(("Self :: A1", "T : Fn (Rel)")),
        ),
        // The bound written inline, the predicate on a type that is not a generic.
        (
            parse_quote!(
                impl<T: Fn(Rel)> ::p::Tr<T> for u8 {
                    type A1 = u8;
                    fn m(&self, a: Rel)
                    where
                        u8: Into<Self::A1>,
                    {
                    }
                }
            ),
            Err(("Self :: A1", "T : Fn (Rel)")),
        ),
        // The leaked type of the bound is a type of another crate, an entry that the copy replaces,
        // and which the Leaker accepts all the same: the copy is checked.
        (
            parse_quote!(
                impl<T> ::p::Tr<T> for u8
                where
                    T: Fn(::ext::Rel),
                {
                    type A1 = u8;
                    fn m<X>(&self, a: u8)
                    where
                        X: Into<Self::A1>,
                    {
                    }
                }
            ),
            Ok("impl < T > :: p :: Tr < T > for u8 where T : Fn (:: ext :: Rel) , { type A1 = u8 ; fn m \
                 < X > (& self , a : u8) where X : Into < Self :: A1 > , { } }"),
        ),
        // The controls. The bound names no leaked type.
        (
            parse_quote!(
                impl<T: Clone> ::p::Tr<T> for u8 {
                    type A1 = u8;
                    fn m<X>(&self, a: Rel)
                    where
                        X: Into<Self::A1>,
                    {
                    }
                }
            ),
            Ok("impl < T : Clone > :: p :: Tr < T > for u8 { type A1 = u8 ; fn m < X > (& self , a : P < \
                 0usize >) where X : Into < Self :: A1 > , { } }"),
        ),
        // `Self::A1` is a type of the signature, which rustc normalizes once the environment is built.
        (
            parse_quote!(
                impl<T> ::p::Tr<T> for u8
                where
                    T: Fn(Rel),
                {
                    type A1 = u8;
                    fn m<X>(&self, a: Self::A1, b: Rel)
                    where
                        X: Into<Rel>,
                    {
                    }
                }
            ),
            Ok("impl < T > :: p :: Tr < T > for u8 where T : Fn (P < 0usize >) , { type A1 = u8 ; fn m < X \
                 > (& self , a : Self :: A1 , b : P < 0usize >) where X : Into < P < 0usize > > , \
                 { } }"),
        ),
    ];
    for (item, outcome) in &items {
        // Each is rejected, or accepted with its copy.
        let result = f19_copy_with(common::p_leaker(), item);
        match outcome {
            Err((ty, bound)) => {
                assert_unstable(item, result, ty, bound, Blames::LeakedInImpl);
            }
            Ok(copy) => assert_eq!(s(&assert_accepted(item, result).1), *copy),
        }
    }
}

// ── F15 ──────────────────────────────────────────────────────────────────────

/// The copy of a struct, enum or union that a macro makes with `with_self(self_ty)`, `self_ty` as
/// the Leaker's crate names it (`::p::S<'a, T>`). Each entry is replaced by `P<ix>`.
fn f15_copy(item: &Item) -> std::result::Result<(Vec<String>, Item), ReferrerError> {
    let (ident, generics) = match item {
        Item::Struct(i) => (&i.ident, &i.generics),
        Item::Enum(i) => (&i.ident, &i.generics),
        Item::Union(i) => (&i.ident, &i.generics),
        _ => panic!("unsupported item"),
    };
    let mut leaker = common::std_leaker();
    let context = common::intern_item(&mut leaker, item);
    let referrer = leaker.into_referrer().finished()?;
    let args: Vec<GenericArgument> = generics.params.iter().map(common::own_name_arg).collect();
    let self_ty: Type = parse_quote!(::p::#ident<#(#args),*>);
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder)
        .with_self(self_ty)
        .visit_item_mut(&mut copy);
    Ok((common::type_texts(&referrer), copy))
}

/// F15 (fixed): `with_self(ty)` writes `Self` into a signature with an elided output lifetime, and
/// `ty` has lifetimes.
///
/// Trigger: `struct S<'a> { f: fn(&Self) -> &u8, g: &'a u8 }` with `with_self(::p::S<'a>)`: two
/// input lifetimes (E0106); also `Fn(&Self) -> &u8` and `&Self::A`.
/// Fix: where the inputs show one lifetime, the Referrer names it with a fresh `for<'e>` (F23).
/// Where a path hides it (F28) the signature is the entry, or an error in a bound. An entry in the
/// inputs makes the signature the entry (F12).
#[test]
fn f15_self_rewritten_in_elided_signature() {
    // The inputs show their one lifetime: the Referrer names it (F23), so `Self` leaks nothing.
    // The copy has the lifetime in a `for<..>` binder.
    for item in [
        parse_quote!(
            pub struct S<'a> {
                f: fn(&Self) -> &u8,
                g: &'a u8,
            }
        ),
        parse_quote!(
            pub struct S<'a>(Box<dyn Fn(&Self) -> &u8>, &'a u8);
        ),
        parse_quote!(
            pub enum E<'a, T> {
                A(fn(&(T, Self)) -> &u8),
                B(&'a T),
            }
        ),
        parse_quote!(
            pub union U<'a> {
                f: fn(&Self) -> &u8,
                g: &'a u8,
            }
        ),
        // `Self` deep in the inputs, next to a type that is allowed.
        parse_quote!(
            pub struct S<'a>(Box<dyn Fn(&Vec<Self>) -> &u8>, &'a u8);
        ),
        // The reference takes its lifetime from the trait object.
        parse_quote!(
            pub struct S<'a>(&'a dyn Fn(&Self) -> &u8, &'a u8);
        ),
        // `Self::A`, which the visitor writes `<::p::S<'a>>::A`, has no lifetime of its own either.
        parse_quote!(
            pub struct S<'a>(Box<dyn Fn(&Self::A) -> &u8>, &'a u8);
        ),
    ] {
        let item: Item = item;
        let (entries, copy) = assert_accepted(&item, f15_copy(&item));
        assert!(entries.is_empty(), "{}: {:?}", s(&item), entries);
        let signatures = signatures_of(&copy);
        assert_eq!(signatures.count, 1, "{}", s(&copy));
        assert!(
            signatures.broken.is_empty(),
            "{}: {:?}",
            s(&copy),
            signatures.broken
        );
        assert!(s(&copy).contains("for <"), "{}", s(&copy));
    }
    // The holder is the entry where the Referrer cannot name the lifetime: a path hides it (the
    // Leaker takes it as the one that elision gives, F28), so `Self` adds to it.
    for (item, holder) in [
        (
            parse_quote!(
                pub struct S<'a>(fn(::core::slice::Iter<u8>, Self) -> &u8, &'a u8);
            ),
            "fn (:: core :: slice :: Iter < u8 > , Self) -> & u8",
        ),
        (
            parse_quote!(
                pub struct S<'a>(Box<dyn Fn(::core::slice::Iter<u8>, Self) -> &u8>, &'a u8);
            ),
            "dyn Fn (:: core :: slice :: Iter < u8 > , Self) -> & u8",
        ),
    ] {
        let item: Item = item;
        let (entries, copy) = f15_copy(&item).unwrap();
        assert_eq!(entries, [holder], "{}", s(&item));
        let signatures = signatures_of(&copy);
        assert_eq!(signatures.count, 0, "nothing of it is left: {}", s(&copy));
    }
    // An entry that adds lifetimes to the inputs makes the signature the holder, as in F12: here
    // `Self` is its qualified self type. It is an optional entry (an external path), so a Referrer
    // that leaves those as written (the default) gets the lifetime named, as above.
    {
        let item: Item = parse_quote!(
            pub struct S<'a>(Box<dyn Fn(&<Self as ::p::Tr>::A) -> &u8>, &'a u8);
        );
        let (entries, copy) = f15_copy(&item).unwrap();
        assert_eq!(
            entries,
            ["dyn Fn (& < Self as :: p :: Tr > :: A) -> & u8"],
            "{}",
            s(&item)
        );
        let signatures = signatures_of(&copy);
        assert!(
            signatures.broken.is_empty(),
            "{}: {:?}",
            s(&copy),
            signatures.broken
        );
    }
    // Where the elision is not at stake, `Self` is left alone: `Self` has no lifetime, the inputs
    // keep the lifetime that `Self` has, or the output does not rely on elision.
    for item in [
        parse_quote!(
            pub struct S<T> {
                f: fn(&Self) -> &u8,
                g: T,
            }
        ),
        parse_quote!(
            pub struct S<'a> {
                f: for<'e> fn(&'e Self) -> &'e u8,
                g: &'a u8,
            }
        ),
        parse_quote!(
            pub struct S<'a> {
                f: fn(&'a Self) -> &'a u8,
                g: &'a u8,
            }
        ),
        parse_quote!(
            pub struct S<'a> {
                f: fn(&'a Self) -> &u8,
                g: &'a u8,
            }
        ),
        parse_quote!(
            pub struct S<'a> {
                f: fn(&Self) -> Self,
                g: &'a u8,
            }
        ),
        parse_quote!(
            pub struct S<'a> {
                f: fn(&u8) -> &Self,
                g: &'a u8,
            }
        ),
        // Its own signature: the lifetimes of the inner function pointer are not those of the
        // outer one.
        parse_quote!(
            pub struct S<'a> {
                f: fn(&fn(&Self) -> Self) -> &u8,
                g: &'a u8,
            }
        ),
    ] {
        let item: Item = item;
        let (entries, copy) = assert_accepted(&item, f15_copy(&item));
        let signatures = signatures_of(&copy);
        assert!(
            signatures.broken.is_empty(),
            "{}: {:?}",
            s(&copy),
            signatures.broken
        );
        assert!(entries.is_empty(), "{}: {:?}", s(&item), entries);
        // Nothing is named that the original does not name: no binder is added.
        assert_eq!(
            s(&copy).matches("for <").count(),
            s(&item).matches("for <").count(),
            "{}",
            s(&copy)
        );
    }
    // Where nothing can hold the signature and the Referrer cannot name its lifetime (a path hides
    // it, in a bound), the item is rejected, not copied wrongly.
    for item in [
        parse_quote! { pub struct S<'a, F: Fn(::core::slice::Iter<u8>, Self) -> &u8>(&'a F); },
        parse_quote! {
            pub enum E<'a, T> where T: Fn(::core::slice::Iter<u8>, Self) -> &u8 { A(&'a T) }
        },
    ] {
        let item: Item = item;
        let err = f15_copy(&item)
            .err()
            .unwrap_or_else(|| panic!("{} is accepted", s(&item)));
        let note = first_note(&err[0]);
        assert!(note.contains("E0106"), "{}: {}", s(&item), note);
    }
    // The copy of an impl keeps `Self`, and so does that of a trait, whose `Self::A` is written
    // `<Host>::A` (and `<__S>::A` in the Repeater): nothing is leaked.
    for item in [
        parse_quote!(
            impl<'a> ::p::Tr for &'a u8 {
                type A = u8;
                fn f(&self, x: Box<dyn Fn(&Self) -> &u8>);
                fn g(x: &Self) -> &u8;
                fn h(x: fn(&Self::A, Self) -> &u8);
            }
        ),
        parse_quote!(
            pub trait Tr<'a> {
                type A;
                fn f(&self, x: Box<dyn Fn(&Self) -> &u8>, y: fn(&Self::A) -> &u8);
            }
        ),
    ] {
        let item: Item = item;
        let (context, referrer) = analyze_in(common::std_leaker(), &item).unwrap();
        let entries: Vec<String> = common::type_texts(&referrer);
        assert!(entries.is_empty(), "{}: {:?}", s(&item), entries);
        // The same visitor as for the others: `Self` is not replaced in the copy of an impl.
        let mut copy = item.clone();
        let host: Type = parse_quote!(Host);
        let mut visitor = common::visitor(&referrer, context, common::placeholder);
        match &item {
            Item::Trait(_) => visitor.with_self(host).visit_item_mut(&mut copy),
            _ => visitor.visit_item_mut(&mut copy),
        }
        let signatures = signatures_of(&copy);
        assert!(
            signatures.broken.is_empty(),
            "{}: {:?}",
            s(&copy),
            signatures.broken
        );
    }
}

// ── F16 ──────────────────────────────────────────────────────────────────────

/// Whether `generics` say `name: 'lifetime`, where `name` is a type parameter (`T`) or a
/// lifetime parameter (`'a`), as a bound or as a where predicate.
fn generics_say_outlives(generics: &Generics, name: &str, lifetime: &str) -> bool {
    let has = |bounds: &Punctuated<TypeParamBound, Token![+]>| {
        bounds
            .iter()
            .any(|b| matches!(b, TypeParamBound::Lifetime(l) if l.to_string() == lifetime))
    };
    let has_lt =
        |bounds: &Punctuated<Lifetime, Token![+]>| bounds.iter().any(|l| l.to_string() == lifetime);
    generics.params.iter().any(|param| match param {
        GenericParam::Type(t) => t.ident == name && has(&t.bounds),
        GenericParam::Lifetime(l) => l.lifetime.to_string() == name && has_lt(&l.bounds),
        GenericParam::Const(_) => false,
    }) || generics
        .where_clause
        .iter()
        .flat_map(|w| &w.predicates)
        .any(|predicate| match predicate {
            WherePredicate::Type(p) => s(&p.bounded_ty) == name && has(&p.bounds),
            WherePredicate::Lifetime(p) => p.lifetime.to_string() == name && has_lt(&p.bounds),
            _ => false,
        })
}

/// F16 (fixed): the outlives bound that a signature implies for `&'x Self::A` is recorded in the
/// entry's context.
///
/// Trigger: `trait Tr<'a, T> { type A0; fn m<'x>(&'x self, a: Rel<&'x mut Self::A0>) where Self:
/// 'x; }`: the type implies `Self::A0: 'x`, but the entry's impl has no signature (E0309).
/// Fix: `Self::A0: 'x` is recorded as if written. The components (`T: 'x`) are not: the copy would
/// be stricter than the original (E0491). `Self: 'x` only where a where clause writes it (F34).
#[test]
fn f16_implied_outlives_of_self_projection_lost() {
    // `Self: 'x` is recorded where a where clause writes it, and not for the projection alone (F34:
    // it is more than the original has, which the receiver implies at best).
    let items: Vec<OutlivesCase> = vec![
        (
            parse_quote!(
                pub trait Tr<'a, T> {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<&'x mut Self::A0>)
                    where
                        Self: 'x;
                }
            ),
            "Rel <",
            &["Self :: A0 : 'x"],
            &["'x"],
            &[],
            "(& 'a () , & 'x () , T , & 'x Self)",
        ),
        // Only the receiver implies `Self: 'x`: it is not recorded for the reference (F34).
        (
            parse_quote!(
                pub trait Tr<T> {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<&'x Self::A0>);
                }
            ),
            "Rel <",
            &["Self :: A0 : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // No generics.
        (
            parse_quote!(
                pub trait Tr {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<&'x Self::A0>);
                }
            ),
            "Rel <",
            &["Self :: A0 : 'x"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        // Under a function pointer.
        (
            parse_quote!(
                pub trait Tr<'a, T> {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<fn(&u8) -> &&'x Self::A0>)
                    where
                        Self: 'x;
                }
            ),
            "Rel <",
            &["Self :: A0 : 'x"],
            &["'x"],
            &[],
            "(& 'a () , & 'x () , T , & 'x Self)",
        ),
        // Written: recorded, and encoded.
        (
            parse_quote!(
                pub trait Tr<'a, T> {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<&'x mut Self::A0>)
                    where
                        Self: 'x,
                        T: 'x,
                        'a: 'x;
                }
            ),
            "Rel <",
            &["Self :: A0 : 'x"],
            &["'x"],
            &["T", "'a"],
            "(& 'a () , & 'x () , T , & 'x & 'a () , & 'x T , & 'x Self)",
        ),
    ];
    for case in &items {
        check_outlives_case(case);
    }
}

// ── F17 ──────────────────────────────────────────────────────────────────────

/// F17 (fixed): an optional entry in a where predicate that names a lifetime, a predicate of the
/// entry's own context.
///
/// Trigger: `struct S<'a, T: 'a> where T: Fn(&'a ::ext::W<T, ::ext::B0>) -> u8 { f0: u8 }`, `::ext`
/// not allowed: the impl needs the predicate as written, the copy replaced it (E0277).
/// Cause: F2's rule (an optional type in such a bound is written as it is) missed an optional type
/// leaked whole, such as a reference.
/// Fix: such a type is no entry, nor are the optional types in it.
#[test]
fn f17_optional_entry_in_own_context() {
    // The item, and its entries: the optional type that the bound of its own context names is none.
    let items: Vec<(ItemStruct, &[&str])> = vec![
        (
            parse_quote!(
                pub struct S<'a, T: 'a>
                where
                    T: Fn(&'a ::ext::W<T, ::ext::B0>) -> u8,
                {
                    f0: u8,
                }
            ),
            &[],
        ),
        // The bound written inline, a trait object that holds the other optional type.
        (
            parse_quote!(
                pub struct S<'a, T: 'a + Fn(&'a ::ext::W<dyn Fn(T) -> ::ext::B0 + 'a>) -> u8> {
                    f0: &'a T,
                }
            ),
            &[],
        ),
        // The controls. No optional type inside: left as written.
        (
            parse_quote!(
                pub struct S<'a, T: 'a>
                where
                    T: Fn(&'a ::ext::W<T>) -> u8,
                {
                    f0: u8,
                }
            ),
            &[],
        ),
        // No lifetime around: the predicate is not part of the context of `::ext::B0`.
        (
            parse_quote!(
                pub struct S<'a, T: 'a>
                where
                    T: Fn(::ext::W<T, ::ext::B0>) -> u8,
                {
                    f0: &'a T,
                }
            ),
            &["::ext::B0"],
        ),
    ];
    for (item, entries) in &items {
        let mut leaker = common::std_leaker();
        leaker.intern_struct(item);
        let referrer = assert_accepted(item, leaker.into_referrer().finished());
        assert_entries(item, &referrer, entries);
    }
}

// ── F18 ──────────────────────────────────────────────────────────────────────

/// F18 (fixed): a type of another crate that holds a method lifetime is copied as written.
///
/// Trigger: `trait Tr { fn m<'x>(&self, a: ::ext::W<&'x u8>) -> Rel<'x>; }`, `::ext` not allowed:
/// the copy has only projections, so `'x` is early-bound (E0195).
/// Cause: F7's check counted the optional type as an input that keeps `'x`, true only if the copy
/// writes it as it is.
/// Fix: if only such types keep the lifetime, they are no entries (their crate must resolve in the
/// Referrer's crate). Another keeper, a trait lifetime or an inherent impl (F22) leaves them
/// entries.
#[test]
fn f18_the_optional_entries_that_hold_a_method_lifetime_are_copied_as_written() {
    let cases: Vec<(Item, &[&str], &str)> = vec![
        // The type is the only input that holds `'x`: also behind a box, in a tuple, and in the
        // output too (the same type, in the same context).
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: ::ext::W<&'x u8>) -> Rel<'x>;
                }
            ),
            &["Rel<'x>"],
            "trait Tr { fn m < 'x > (& self , a : :: ext :: W < & 'x u8 >) -> P < 0usize > ; }",
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: ::ext::W<'x>) -> &'x u8;
                }
            ),
            &[],
            "trait Tr { fn m < 'x > (& self , a : :: ext :: W < 'x >) -> & 'x u8 ; }",
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: Box<::ext::W<'x>>) -> &'x u8;
                }
            ),
            &[],
            "trait Tr { fn m < 'x > (& self , a : Box < :: ext :: W < 'x > >) -> & 'x u8 ; }",
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: (::ext::W<'x>, u8)) -> &'x u8;
                }
            ),
            &[],
            "trait Tr { fn m < 'x > (& self , a : (:: ext :: W < 'x > , u8)) -> & 'x u8 ; }",
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: ::ext::W<'x>) -> ::ext::W<'x>;
                }
            ),
            &[],
            "trait Tr { fn m < 'x > (& self , a : :: ext :: W < 'x >) -> :: ext :: W < 'x > ; }",
        ),
        // Two optional types hold it: both are kept. A type beside them that holds no lifetime of
        // the method stays optional.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: ::ext::W<'x>, b: ::ext2::V<'x>, c: ::ext::Y<u8>) -> &'x u8;
                }
            ),
            &["::ext::Y<u8>"],
            "trait Tr { fn m < 'x > (& self , a : :: ext :: W < 'x > , b : :: ext2 :: V < 'x > , c : P < 0usize >) -> & 'x u8 ; }",
        ),
        // A type leaked whole holds it too, and does not keep it in the copy.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: ::ext::W<'x>, b: Rel<'x>) -> &'x u8;
                }
            ),
            &["Rel<'x>"],
            "trait Tr { fn m < 'x > (& self , a : :: ext :: W < 'x > , b : P < 0usize >) -> & 'x u8 ; }",
        ),
        // The method of an impl of a trait is compared with the trait's, as a trait's is.
        (
            parse_quote!(
                impl ::p::Tr for ::p::X {
                    fn m<'x>(&self, a: ::ext::W<'x>) -> &'x u8 {
                        loop {}
                    }
                }
            ),
            &[],
            "impl :: p :: Tr for :: p :: X { fn m < 'x > (& self , a : :: ext :: W < 'x >) -> & 'x u8 { loop { } } }",
        ),
        // Controls: another input keeps `'x` as written, the receiver or a reference, so the type
        // is an optional entry as ever.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: ::ext::W<'x>, b: &'x u8) -> &'x u8;
                }
            ),
            &["::ext::W<'x>"],
            "trait Tr { fn m < 'x > (& self , a : P < 0usize > , b : & 'x u8) -> & 'x u8 ; }",
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&'x self, a: ::ext::W<'x>) -> &'x u8;
                }
            ),
            &["::ext::W<'x>"],
            "trait Tr { fn m < 'x > (& 'x self , a : P < 0usize >) -> & 'x u8 ; }",
        ),
        // The output does not name it, or it is a lifetime of the trait: nothing to keep.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: ::ext::W<'x>) -> u8;
                }
            ),
            &["::ext::W<'x>"],
            "trait Tr { fn m < 'x > (& self , a : P < 0usize >) -> u8 ; }",
        ),
        (
            parse_quote!(
                trait Tr<'x> {
                    fn m(&self, a: ::ext::W<'x>) -> &'x u8;
                }
            ),
            &["::ext::W<'x>"],
            "trait Tr < 'x > { fn m (& self , a : P < 0usize >) -> & 'x u8 ; }",
        ),
        // A method of an inherent impl has no signature to be compared with (F22).
        (
            parse_quote!(
                impl ::p::X {
                    fn m<'x>(&self, a: ::ext::W<'x>) -> &'x u8 {
                        loop {}
                    }
                }
            ),
            &["::ext::W<'x>"],
            "impl :: p :: X { fn m < 'x > (& self , a : P < 0usize >) -> & 'x u8 { loop { } } }",
        ),
    ];
    for (item, expected_entries, expected) in &cases {
        let what = s(item);
        let (context, referrer) = assert_accepted(item, analyze_in(common::std_leaker(), item));
        assert_entries(item, &referrer, expected_entries);
        assert_eq!(
            rewrite(&referrer, context, item.clone()),
            *expected,
            "`{}`",
            what
        );
    }
}

// ── F19 and F20 ──────────────────────────────────────────────────────────────

/// The copy of `item` that a macro makes: the entries replaced by `P<ix>`.
fn f19_copy(item: &Item) -> std::result::Result<(Referrer, Item), ReferrerError> {
    f19_copy_with(common::std_leaker(), item)
}

/// Like `f19_copy()`, with the Leaker that `common::p_leaker()` makes (it allows `::p`, so that the self
/// type of an impl has parts that are entries and a part that is not).
fn f19_copy_with<A: Allow>(
    mut leaker: Leaker<A>,
    item: &Item,
) -> std::result::Result<(Referrer, Item), ReferrerError> {
    let context = common::intern_item(&mut leaker, item);
    let referrer = leaker.into_referrer().finished()?;
    let copy = copied(&referrer, context, item.clone());
    Ok((referrer, copy))
}

/// F19 (fixed): in an impl whose self type is leaked, a method bound names `Self` on a generic that
/// a predicate's leaked type uses.
///
/// Trigger: `impl S { fn m<X>(&self) where X: Fn(Self) -> u8, Rel<X>: Default {} }`: the impl of
/// `Rel<X>` has `X: Fn(S) -> u8`, the copy `Fn(Self)` not normalized yet where rustc proves the
/// predicate (E0277).
/// Cause: F2 with `Self` as the leaked type; the check looked at the impl's generics, not the
/// method's.
/// Fix: a bound is unstable if it names a leaked type, `Self` (replaced in the copy), `Self::A`
/// (F20) or a normalized associated type (F21); an entry in a predicate whose context has one is an
/// error. Since the self-type step the self type of an impl is no entry, so `Self` is no leaked type
/// and a bound that names it is stable: with `Sized` these items are accepted, and with another
/// trait the predicate is F139's.
#[test]
fn f19_impl_self_in_bound_of_entry_in_predicate() {
    // Each with the types of the predicate that F139 names.
    let items: Vec<(Item, &[&str])> = vec![
        (
            parse_quote!(
                impl S {
                    fn m<X>(&self)
                    where
                        X: Fn(Self) -> u8,
                        Rel<X>: Default,
                    {
                    }
                }
            ),
            &["Rel<X>"],
        ),
        (
            parse_quote!(
                impl S {
                    fn m<X>(&self, a0: X)
                    where
                        X: for<'h> Fn(&'h Self) -> &'h Result<Self, f64>,
                        Rel<Rel2<X>>: Default,
                    {
                    }
                }
            ),
            &["Rel<Rel2<X>>", "Rel2<X>"],
        ),
        // The bound inline.
        (
            parse_quote!(
                impl S {
                    fn m<X: Fn(&Self) -> u8>(&self)
                    where
                        Rel<X>: Default,
                    {
                    }
                }
            ),
            &["Rel<X>"],
        ),
    ];
    for (item, types) in &items {
        let headlines: Vec<String> = types
            .iter()
            .map(|ty| {
                format!(
                    "`{}` is in a where predicate that holds a leaked type, which the copy cannot \
                     prove",
                    ty
                )
            })
            .collect();
        let headlines: Vec<&str> = headlines.iter().map(String::as_str).collect();
        assert_rejected(item, f19_copy(item), &headlines);
        // With `Sized`: accepted.
        let sized: Item = parse_str(&s(item).replace("Default", "Sized")).unwrap();
        let (referrer, _) = assert_accepted(&sized, f19_copy(&sized));
        assert_eq!(entries_text(&referrer), types[..1], "{}", s(&sized));
    }
    // A bound that names `Self` beside an entry of a predicate, with the self type `::p::W<..>`
    // (the Leaker allows `::p`): accepted, unless the predicate is F139's.
    let accepted: Vec<(Item, &[&str])> = vec![
        (
            parse_quote!(
                impl<T: AsRef<Self>, U> ::p::W<T, U, Rel3<u8>> {
                    fn f(&self, a: Rel3<u8>)
                    where
                        Rel2<T>: Default,
                    {
                    }
                }
            ),
            &["Rel2<T>", "Rel3<u8>"],
        ),
        (
            parse_quote!(
                impl<T: AsRef<Self>, U> ::p::W<T, U, Rel<U>> {
                    fn f<X: Into<Rel2<T>>>(&self, x: X, a: Rel3<u8>) {}
                }
            ),
            &["Rel2<T>", "Rel3<u8>"],
        ),
        (
            parse_quote!(
                impl<T: Fn(Rel2<u8>), V: AsRef<Self>> ::p::W<Rel<T>, T, V> {
                    fn f(&self, a: Rel3<u8>) {}
                }
            ),
            &["Rel2<u8>", "Rel3<u8>"],
        ),
        (
            parse_quote!(
                impl<T, V> ::p::W<Rel<T>, T, V>
                where
                    T: Fn(Rel2<u8>),
                    V: AsRef<Self>,
                {
                }
            ),
            &["Rel2<u8>"],
        ),
    ];
    for (item, entries) in &accepted {
        let (referrer, _) = assert_accepted(item, f19_copy_with(common::p_leaker(), item));
        assert_entries(item, &referrer, entries);
    }
    let item: Item = parse_quote!(
        impl<T: AsRef<Self>, U> ::p::Tr for ::p::W<T, U, Rel3<u8>> where Rel2<T>: Default {}
    );
    assert_rejected(
        &item,
        f19_copy_with(common::p_leaker(), &item),
        &["`Rel2<T>` is in a where predicate that holds a leaked type, which the copy cannot prove"],
    );
}

/// F20 (fixed): the same as F19 in a trait, with `Self::A` in the method's bound.
///
/// Trigger: `trait Tr { type A0; fn m<X>(&self) where X: Fn(&Self::A0) -> u8, Rel<X>: Default; }`:
/// the host's `<Host as Tr>::A0` is not normalized yet where rustc proves the predicate (E0277).
/// Fix: a bound that names `Self::A` is unstable, so the entry in a predicate is an error.
#[test]
fn f20_trait_assoc_in_bound_of_entry_in_predicate() {
    let items: Vec<Item> = vec![
        parse_quote!(
            pub trait Tr {
                type A0;
                fn m<X>(&self)
                where
                    X: Fn(&Self::A0) -> u8,
                    Rel<X>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<'a, T> {
                type A1;
                fn m<X>(&self)
                where
                    T: for<'h> Fn(&'h (X, Self::A1, &'a dyn ::core::any::Any)) -> &'h String,
                    Rel<T, X>: Default;
            }
        ),
    ];
    let controls: Vec<(Item, &[&str])> = vec![
        (
            parse_quote!(
                pub trait Tr {
                    type A0;
                    fn m<X>(&self, a0: Rel<X>)
                    where
                        X: Fn(&Self::A0) -> u8;
                }
            ),
            &["Rel<X>"],
        ),
        // `Sized`: with another trait the predicate is F139's.
        (
            parse_quote!(
                pub trait Tr {
                    type A0;
                    fn m<X>(&self)
                    where
                        X: Fn(&u8) -> u8,
                        Rel<X>: Sized;
                }
            ),
            &["Rel<X>"],
        ),
    ];
    // Each is rejected: no copy of it exists whose predicate names such an entry.
    let blamed = [
        ("Rel < X >", "X : Fn (& Self :: A0) -> u8", Blames::SelfAssoc("Self :: A0")),
        ("Rel < T , X >", "T : for < 'h > Fn (& 'h (X , Self :: A1 , & 'a dyn :: core :: any :: Any)) -> & 'h String", Blames::SelfAssoc("Self :: A1")),
    ];
    assert_eq!(items.len(), blamed.len());
    for (item, (ty, bound, blames)) in items.iter().zip(blamed) {
        assert_unstable(item, f19_copy(item), ty, bound, blames);
    }
    for (item, entries) in &controls {
        let (referrer, _) = assert_accepted(item, f19_copy(item));
        assert_entries(item, &referrer, entries);
    }
}

// ── F21 ──────────────────────────────────────────────────────────────────────

/// F21 (fixed): a bound names the `Item` of an iterator, and an inner predicate equates the `Item`
/// to a leaked type.
///
/// Trigger: `trait Tr<T: Iterator> where T: Fn(<T as Iterator>::Item) { fn m(&self) where T:
/// Iterator<Item = Rel<T>>; }`: rustc proves the impl of `Rel<T>` while normalizing `T::Item`,
/// which the entry defines (E0275).
/// Fix: a bound that names the `Item` (or an `Fn` `Output`, or a projection an impl defines) is
/// unstable if an equation of it is in scope. Since F119 an equation that names the entry is F2's
/// cycle, and F26 drops the bound where it can: the rows have an equation that names no entry.
#[test]
fn f21_iterator_item_in_bound_of_entry_in_item_binding() {
    let items: Vec<Item> = vec![
        parse_quote!(
            impl<T: Iterator> S<T>
            where
                T: Fn(T::Item),
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<Self>: Default,
                {
                }
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                T: Fn(<T as Iterator>::Item),
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<Self>: Default;
            }
        ),
        // The bound of another generic names the `Item`.
        parse_quote!(
            impl<T: Iterator, U: Fn(T::Item)> S<T, U> {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<U>: Default,
                {
                }
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator, U: Fn(T::Item)> {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<U>: Default;
            }
        ),
    ];
    let controls: Vec<(Item, &[&str])> = vec![
        // The `Item` is in a position.
        (
            parse_quote!(
                pub trait Tr<T: Iterator> {
                    fn m(&self, a: T::Item)
                    where
                        T: Iterator<Item = u8>,
                        Rel<T>: Default;
                }
            ),
            &["Rel<T>"],
        ),
        (
            parse_quote!(
                pub trait Tr<T: Iterator> {
                    fn m(&self, a: T::Item)
                    where
                        T: Iterator<Item = u8>,
                        Rel<Self>: Default;
                }
            ),
            &["Rel<Self>"],
        ),
        // The bound names no `Item`.
        (
            parse_quote!(
                pub trait Tr<T: Iterator>
                where
                    T: Fn(u8),
                {
                    fn m(&self)
                    where
                        T: Iterator<Item = u8>,
                        Rel<T>: Default;
                }
            ),
            &["Rel<T>"],
        ),
        (
            parse_quote!(
                pub trait Tr<T: Iterator>
                where
                    T: Fn(u8),
                {
                    fn m(&self)
                    where
                        T: Iterator<Item = u8>,
                        Rel<Self>: Default;
                }
            ),
            &["Rel<Self>"],
        ),
    ];
    // Each is rejected: no copy of it exists whose predicate names such an entry.
    let blamed = [
        (
            "Rel < Self >",
            "T : Fn (T :: Item) + Iterator + Iterator < Item = u8 >",
            Blames::Projection("T :: Item"),
        ),
        (
            "Rel < Self >",
            "T : Fn (< T as Iterator > :: Item) + Iterator + Iterator < Item = u8 >",
            Blames::Projection("< T as Iterator > :: Item"),
        ),
        (
            "Rel < U >",
            "U : Fn (T :: Item)",
            Blames::Projection("T :: Item"),
        ),
        (
            "Rel < U >",
            "U : Fn (T :: Item)",
            Blames::Projection("T :: Item"),
        ),
    ];
    assert_eq!(items.len(), blamed.len());
    for (item, (ty, bound, blames)) in items.iter().zip(blamed) {
        assert_unstable(item, f19_copy(item), ty, bound, blames);
    }
    for (item, entries) in &controls {
        let (referrer, _) = assert_accepted(item, f19_copy(item));
        assert_entries(item, &referrer, entries);
    }
}

// ── F22 ──────────────────────────────────────────────────────────────────────

/// F22 (fixed): F7's E0195 check also rejected a free function and an inherent method.
///
/// Trigger: `pub fn f<'x>(a: crate::Wrap<'x>) -> &'x u8 { .. }` visited by a `View`, and `impl
/// ::p::W { fn f<'x>(&self, a: Wrap<'x>) -> &'x u8 { .. } }`: rejected, though the copies compile.
/// Fix: the check runs only for a method of a trait or trait impl, and for a signature that a
/// `View` visits alone (it may be a trait's).
#[test]
fn f22_method_lifetime_in_free_function_and_inherent_method() {
    // The controls: the copy of a trait, and of an impl of a trait, has the E0195 of F7.
    let rejected: Vec<Item> = vec![
        parse_quote!(
            pub trait Tr {
                fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            }
        ),
        parse_quote!(
            impl ::p::Tr for ::p::W {
                fn f<'x>(&self, a: Wrap<'x>) -> &'x u8 {
                    loop {}
                }
            }
        ),
        parse_quote!(
            impl ::p::Tr for ::p::W {
                fn f<'x>(&self, a: crate::Wrap<'x>) -> &'x u8 {
                    loop {}
                }
            }
        ),
        parse_quote!(
            pub trait Tr {
                fn f<'x>(&self, a: &'x dyn RelTrait) -> &'x u8;
            }
        ),
    ];
    for item in &rejected {
        let mut leaker = common::p_leaker();
        common::intern_item(&mut leaker, item);
        let err = errors_of(leaker);
        assert!(!err.is_empty(), "`{}` is accepted", s(item));
        let note = first_note(&err[0]);
        assert!(
            note.contains("(E0195)"),
            "`{}` is rejected, but not for E0195: {}",
            s(item),
            note
        );
    }
    // No signature to differ from.
    let accepted: Vec<Item> = vec![
        parse_quote!(
            pub fn f<'x>(a: crate::Wrap<'x>) -> &'x u8 {
                loop {}
            }
        ),
        parse_quote!(
            impl ::p::W {
                fn f<'x>(&self, a: Wrap<'x>) -> &'x u8 {
                    loop {}
                }
            }
        ),
        // A free function with two inputs that name the lifetime, and an inherent impl of a type.
        parse_quote!(
            pub fn f<'x>(a: crate::Wrap<'x>, b: crate::Wrap<'x>) -> crate::Wrap<'x> {
                loop {}
            }
        ),
        parse_quote!(
            impl ::p::D {
                pub fn g<'x>(&self, a: crate::Wrap<'x>) -> &'x u8 {
                    loop {}
                }
            }
        ),
        // A trait object that takes the lifetime from the reference.
        parse_quote!(
            pub fn f<'x>(a: &'x dyn crate::RelTrait) -> &'x u8 {
                loop {}
            }
        ),
        parse_quote!(
            impl<T> ::p::W<T> {
                fn f<'x>(&self, a: &'x dyn RelTrait, b: Wrap<'x>) -> Wrap<'x> {
                    loop {}
                }
            }
        ),
    ];
    for item in &accepted {
        let mut leaker = common::p_leaker();
        match item {
            // A function item is nested: a `View` visits it.
            Item::Fn(_) => {
                leaker.enter_generics(&Generics::default(), |view| view.visit_item(item));
            }
            _ => {
                common::intern_item(&mut leaker, item);
            }
        }
        assert_accepted(item, leaker.into_referrer().finished());
    }
    // The walk of a `View` is the same: the methods of an inherent impl are not checked, those of
    // a trait impl are, and a signature visited alone may be a trait's, so it is.
    let method: Signature = parse_quote!(fn f<'x>(&self, a: Wrap<'x>) -> &'x u8);
    let inherent: ItemImpl = parse_quote!(
        impl ::p::W {
            fn f<'x>(&self, a: Wrap<'x>) -> &'x u8 {
                loop {}
            }
        }
    );
    let of_trait: ItemImpl = parse_quote!(
        impl ::p::Tr for ::p::W {
            fn f<'x>(&self, a: Wrap<'x>) -> &'x u8 {
                loop {}
            }
        }
    );
    let nested = |item: &ItemImpl| {
        let mut leaker = common::p_leaker();
        leaker.enter_generics(&Generics::default(), |view| {
            view.visit_item(&Item::Impl(item.clone()))
        });
        errors_of(leaker)
    };
    assert!(nested(&inherent).is_empty());
    assert!(first_note(&nested(&of_trait)[0]).contains("(E0195)"));
    let mut leaker = common::p_leaker();
    leaker.enter_generics(&Generics::default(), |view| view.visit_signature(&method));
    let result = leaker.into_referrer();
    let err = result.errors();
    // `Self` of the receiver has no meaning here: no error, rustc tells it (it has no relative path
    // around it).
    assert_eq!(err.len(), 1);
    assert!(first_note(&err[0]).contains("(E0195)"));
}

// ── F23 ──────────────────────────────────────────────────────────────────────

/// F23 (fixed): `Self` in an elided signature was rejected where the Referrer could write the
/// lifetime.
///
/// Trigger: `struct S<'a, F: Fn(&Self) -> &u8>(&'a F)` (also a where predicate, or a field `f:
/// fn(&Self) -> &u8`): F15 rejected it where nothing can hold the signature.
/// Fix: `Self` counts no lifetime, so the output has the lifetime of the only `&`: where
/// `with_self()` writes a type with lifetimes, the Visitor names it with a fresh binder (`for<'e>
/// Fn(&'e ::p::S<'a, F>) -> &'e u8`) or writes its name in the output.
#[test]
fn f23_self_in_elided_signature_where_referrer_can_rewrite() {
    let items: Vec<Item> = vec![
        // A bound, and a where predicate: nothing can hold the signature.
        parse_quote!(
            pub struct S<'a, F: Fn(&Self) -> &u8>(&'a F);
        ),
        parse_quote!(
            pub enum E<'a, T>
            where
                T: Fn(&Self) -> &u8,
            {
                A(&'a T),
            }
        ),
        // A field: the signature could be the entry (F15), but the Referrer names the lifetime.
        parse_quote!(
            pub struct S<'a> {
                f: fn(&Self) -> &u8,
                g: &'a u8,
            }
        ),
        parse_quote!(
            pub struct S<'a>(Box<dyn Fn(&Self) -> &u8>, &'a u8);
        ),
        parse_quote!(
            pub struct S<'a, T>(Box<dyn Fn(&(T, Self)) -> &u8 + 'a>, &'a T);
        ),
        // The inputs name their lifetime: the output takes it.
        parse_quote!(
            pub struct S<'a, 'b> {
                f: for<'x> fn(&'x Self) -> &u8,
                g: &'a u8,
                h: &'b u8,
            }
        ),
        parse_quote!(
            pub struct S<'a, F: for<'x> Fn(&'x Self) -> &u8>(&'a F);
        ),
        // The lifetime is in a path (`'_`).
        parse_quote!(
            pub struct S<'a>(fn(::core::cell::Ref<'_, Self>) -> &u8, &'a u8);
        ),
        // Each of the nested signatures has its binder.
        parse_quote!(
            pub struct S<'a>(fn(&(Self, fn(&Self) -> &u8)) -> &u8, &'a u8);
        ),
        // Several bounds of one item, and a bound of a where predicate.
        parse_quote!(
            pub struct S<'a, F: Fn(&Vec<Self>) -> &u8, G>(F, G, &'a u8)
            where
                G: Fn(&Self) -> Option<&u8>;
        ),
    ];
    for item in &items {
        let (entries, copy) = assert_accepted(item, f15_copy(item));
        assert!(entries.is_empty(), "{}: {:?}", s(item), entries);
        let signatures = signatures_of(&copy);
        assert!(
            signatures.broken.is_empty(),
            "{}: {:?}",
            s(&copy),
            signatures.broken
        );
        assert!(signatures.count > 0, "{}", s(&copy));
    }
}

// ── F24 ──────────────────────────────────────────────────────────────────────

/// F24 (fixed): a bound that names a leaked type on a generic that the self type's entries do not
/// use made a bare `Self` in a predicate an error.
///
/// Trigger: `impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W2<T, Rel<U>> where Self: Clone {}`:
/// rustc normalizes `Self` with the impl for `Rel<U>`, whose context has no bound: the copy
/// compiles.
/// Cause: the check also looked at `W2<T, Rel<U>>`, whose context has `T: Fn(Rel2<u8>)`.
/// Fix: with a bare `Self` in a predicate, such a type was kept from being an entry when nothing
/// forced it, so its parts were; one that used `T` (`::p::W2<Rel<T>, U>`) was an error (F127).
/// Since the self-type step the self type is no entry: every such impl is accepted, with the
/// entries of the rest of the item.
#[test]
fn f24_self_in_predicate_with_leaked_bound_of_unused_generic() {
    let items: Vec<ItemImpl> = vec![
        parse_quote!(
            impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W2<T, Rel<U>> where Self: Clone {}
        ),
        parse_quote!(
            impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W2<T, Rel<U>> {
                fn m<X: AsRef<Self>>(&self, x: X) {}
            }
        ),
        parse_quote!(
            impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W2<T, Rel<U>>
            where
                Self: Clone,
            {
                fn f(&self, a: u8) {}
                fn m<X: AsRef<Self>>(&self, x: X) {}
            }
        ),
        // The bound as a where predicate.
        parse_quote!(
            impl<T, U> ::p::Tr<U> for ::p::W2<T, Rel<U>>
            where
                T: Fn(Rel2<u8>),
                Self: Clone,
            {
            }
        ),
        // A type between the self type and the entry.
        parse_quote!(
            impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W3<::p::W1<Rel<U>>, T, u8> where Self: Clone {}
        ),
        parse_quote!(
            impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W2<::p::W1<T>, Rel<U>> where Self: Clone {}
        ),
    ];
    // The entries that used `T` (`Rel<T>`), which were errors.
    let with_t: Vec<ItemImpl> = vec![
        parse_quote!(
            impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W2<Rel<T>, U> where Self: Clone {}
        ),
        parse_quote!(
            impl<T: Fn(Rel2<u8>), V: AsRef<Self>> ::p::W3<Rel<T>, T, V> {}
        ),
        parse_quote!(
            impl<T: Fn(Rel2<u8>), U> ::p::Tr<U> for ::p::W3<::p::W1<Rel<T>>, T, u8> where Self: Clone {}
        ),
    ];
    for item in items.iter().chain(&with_t) {
        let (referrer, _) = assert_accepted(
            item,
            f19_copy_with(common::p_leaker(), &Item::Impl(item.clone())),
        );
        assert_eq!(
            common::type_texts(&referrer),
            ["Rel2 < u8 >"],
            "{}",
            s(item)
        );
    }
}

// ── F25 and F26 ──────────────────────────────────────────────────────────────

/// F25 (fixed): a supertrait fixes the `Item` that a bound names, and an entry that uses the
/// generic is in a predicate.
///
/// Trigger: `trait Tr<T: ::p::WIter> where T: Fn(T::Item) { fn m(&self) where Rel<T>: Default; }`,
/// `trait WIter: Iterator<Item = u8> {}`: the impl has `T: Fn(u8)`, the copy's environment not
/// (E0277).
/// Fix (F26): the entry's context leaves out `T: Fn(T::Item)`, as another bound of `T` (a non-std
/// trait) may fix an associated type. Another generic's bound (`U: Fn(T::Item)`) stays, and is
/// rejected.
#[test]
fn f25_supertrait_item_in_bound_of_entry_in_predicate() {
    let accepted: Vec<Item> = vec![
        // The controls: rigid `Item`, and the entry in a position.
        parse_quote!(
            pub trait Tr4<T: Iterator>
            where
                T: Fn(T::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr2<T: ::p::WIter> {
                fn m(&self, x: Rel<T>)
                where
                    T: Fn(T::Item);
            }
        ),
        // More controls: every bound of the generic is a trait of the standard library (compiled
        // with rustc too), and a trait with a supertrait is no bound of the generic that the
        // `Item` names.
        parse_quote!(
            pub trait Tr<T: ::core::iter::Iterator>
            where
                T: Fn(T::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator + Clone>
            where
                T: Fn(<T as Iterator>::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator, U: ::p::WIter>
            where
                U: Fn(T::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // No projection.
        parse_quote!(
            pub trait Tr<T: ::p::WIter + Fn(u8)> {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
    ];
    for item in &accepted {
        assert_accepted(item, f19_copy_with(common::p_leaker(), item));
    }
    // What the Leaker rejected before F26 (the price): the supertrait does not fix the `Item`, or
    // the trait has an associated type of its own. The copy compiles, and so it does with the bound
    // left out of the context of the entry.
    let formerly_priced: Vec<(Item, &str)> = vec![
        (
            parse_quote!(
                pub trait Tr<T: ::p::WIter2>
                where
                    T: Fn(T::Item),
                {
                    fn m(&self)
                    where
                        Rel<T>: Default;
                }
            ),
            "< T : :: p :: WIter2 >",
        ),
        (
            parse_quote!(
                pub trait Tr<T: ::p::Cont>
                where
                    T: Fn(T::Out),
                {
                    fn m(&self)
                    where
                        Rel<T>: Default;
                }
            ),
            "< T : :: p :: Cont >",
        ),
    ];
    for (item, generics) in &formerly_priced {
        let (referrer, copy) = assert_accepted(item, f19_copy_with(common::p_leaker(), item));
        assert_eq!(
            context_text_with_where(&referrer, entry_index(&referrer, "Rel < T >")),
            *generics
        );
        assert!(has_replacement_in_predicate(&copy), "{}", s(&copy));
    }
    // Each is accepted: the entry that a predicate of the copy names has the bound `T: ::p::WIter`
    // only, so no bound of its context names an `Item`. (The parameters are compared: the
    // predicate of a method that names a generic of the method is in the context too.)
    let items: Vec<Item> = vec![
        parse_quote!(
            pub trait Tr<T: ::p::WIter>
            where
                T: Fn(T::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // The projection with a qualified path.
        parse_quote!(
            pub trait Tr<T: ::p::WIter>
            where
                T: Fn(<T as Iterator>::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // The bound as a where predicate.
        parse_quote!(
            pub trait Tr<T>
            where
                T: ::p::WIter,
                T: Fn(T::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // A method's generic: `Sized`, as the predicate of another trait is F139's.
        parse_quote!(
            pub trait Tr {
                fn m<T: ::p::WIter + Fn(T::Item)>(&self)
                where
                    Rel<T>: Sized;
            }
        ),
        parse_quote!(
            impl<T: ::p::WIter> ::p::W2<T, u8>
            where
                T: Fn(T::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default,
                {
                }
            }
        ),
    ];
    for item in &items {
        let (referrer, copy) = assert_accepted(item, f19_copy_with(common::p_leaker(), item));
        assert!(has_replacement_in_predicate(&copy), "{}", s(&copy));
        assert_eq!(
            context_text(&referrer, entry_index(&referrer, "Rel < T >")),
            "< T : :: p :: WIter >",
            "{}",
            s(item)
        );
    }
    // The projection of another generic is not left out: the bound of `U` is not a bound of `T`.
    let other: Item = parse_quote!(
        pub trait Tr<T: ::p::WIter, U: Fn(T::Item)> {
            fn m(&self)
            where
                Rel<U>: Default;
        }
    );
    assert_unstable(
        &other,
        f19_copy_with(common::p_leaker(), &other),
        "Rel < U >",
        "U : Fn (T :: Item)",
        Blames::Projection("T :: Item"),
    );
}

/// F26 (fixed): a type alias hides the projection that a bound names.
///
/// Trigger: `trait Tr<T: Iterator<Item = u8>> where T: Fn(::p::WIt<T>) { fn m(&self) where Rel<T>:
/// Default; }`, `type WIt<T> = <T as Iterator>::Item;`: as F21 and F25 (E0277); the Leaker cannot
/// tell the alias from a struct.
/// Fix: the entry's context leaves out a bound of `T` that names `T` in a path's arguments (`T:
/// Fn(X<T>)`) if another bound of `T` fixes an associated type (an equation, or a non-std trait
/// that does not name `T`). An entry that names `Self` or writes out the self type keeps every
/// bound, and is rejected in a predicate where one may hide a projection (F64).
/// Limitation: a leaked type that needs the dropped bound is E0277 in the Leaker's crate; an alias
/// in another generic's bound is not seen.
#[test]
fn f26_alias_hides_projection_in_bound_of_entry_in_predicate() {
    let alias: Item = parse_quote!(
        pub trait Tr<T: Iterator<Item = u8>>
        where
            T: Fn(::p::WIt<T>),
        {
            fn m(&self)
            where
                Rel<T>: Default;
        }
    );
    let (referrer, copy) = f19_copy_with(common::p_leaker(), &alias).unwrap();
    let ix = entry_index(&referrer, "Rel < T >");
    // The context leaves out `T: Fn(::p::WIt<T>)`: the Repeater's impl has `T: Iterator<Item = u8>`
    // only, and the copy is as written, with the entry in the predicate.
    assert_eq!(
        context_text_with_where(&referrer, ix),
        "< T : Iterator < Item = u8 > >"
    );
    assert_eq!(
        s(&repeater_impl_item(&referrer, ix, 0)),
        "impl < T : Iterator < Item = u8 > > crate :: Repeater < (T ,) , 0u128 > for () { type Type \
         = Rel < T > ; }"
    );
    assert_eq!(
        s(&copy),
        "pub trait Tr < T : Iterator < Item = u8 > > where T : Fn (:: p :: WIt < T >) , { fn m (& \
         self) where P < 0usize > : Default ; }"
    );
    // The same for the projection written (the Leaker rejected it), the equation in a where
    // predicate, a struct (it compiled before), and a method's generic.
    let same: Vec<Item> = vec![
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8>>
            where
                T: Fn(T::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8>>
            where
                T: Fn(<T as Iterator>::Item),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T>
            where
                T: Iterator<Item = u8>,
                T: Fn(::p::WIt<T>),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8>>
            where
                T: Fn(::p::WFoo<T>),
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // A bound of a trait whose arguments name `T`, and a projection as an argument.
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8> + PartialEq<::p::WFoo<T>>> {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8> + Into<<T as Iterator>::Item>> {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // The method's generic: `Sized`, as the predicate of another trait is F139's.
        parse_quote!(
            pub trait Tr {
                fn m<T: Iterator<Item = u8> + Fn(::p::WIt<T>)>(&self)
                where
                    Rel<T>: Sized;
            }
        ),
    ];
    for item in &same {
        let (referrer, copy) = assert_accepted(item, f19_copy_with(common::p_leaker(), item));
        assert!(has_replacement_in_predicate(&copy), "{}", s(&copy));
        assert_eq!(
            context_text(&referrer, entry_index(&referrer, "Rel < T >")),
            "< T : Iterator < Item = u8 > >",
            "{}",
            s(item)
        );
    }
    // The controls: no equation of the associated type, so the bound stays (`T::Item` is rigid,
    // and so is the alias of it, which compiles); a bound that does not name `T`; the bound that
    // is the equation, even if it names `T`; and a bound of a trait that names `T` itself does not
    // fix an associated type for the other bound (it is a bound of the trait that is not one of the
    // standard library, but it names `T`).
    let kept: Vec<(Item, &str)> = vec![
        (
            parse_quote!(
                pub trait Tr<T: Iterator>
                where
                    T: Fn(::p::WIt<T>),
                {
                    fn m(&self)
                    where
                        Rel<T>: Default;
                }
            ),
            "< T : Fn (:: p :: WIt < T >) + Iterator >",
        ),
        (
            parse_quote!(
                pub trait Tr<T: Iterator<Item = u8> + Fn(u8)> {
                    fn m(&self)
                    where
                        Rel<T>: Default;
                }
            ),
            "< T : Fn (u8) + Iterator < Item = u8 > >",
        ),
        (
            parse_quote!(
                pub trait Tr<T: Iterator<Item = Option<T>> + Fn(::p::WIt<T>)> {
                    fn m(&self, a: Rel<T>);
                }
            ),
            "< T : Iterator < Item = Option < T > > >",
        ),
        (
            parse_quote!(
                pub trait Tr<T: ::p::Tr<::p::WFoo<T>> + Fn(::p::WIt<T>)> {
                    fn m(&self)
                    where
                        Rel<T>: Default;
                }
            ),
            "< T : :: p :: Tr < :: p :: WFoo < T > > + Fn (:: p :: WIt < T >) >",
        ),
    ];
    for (item, generics) in &kept {
        let (referrer, _) = assert_accepted(item, f19_copy_with(common::p_leaker(), item));
        assert_eq!(
            context_text(&referrer, entry_index(&referrer, "Rel < T >")),
            *generics,
            "{}",
            s(item)
        );
    }
    // The self type of the item, or the associated type of its trait, is well-formed only with the
    // bounds that the item declares, which the Repeater's impl needs whole: the context of an
    // entry that depends on `Self` as a type or an implementor keeps them (the property test, seed
    // 1: `struct S<T: Iterator<Item = u8> + Fn(T::Item)>` with the entry `Wrap2<S<T>>` was E0277 in
    // the Leaker's crate).
    let self_type: ItemStruct = parse_quote!(
        pub struct S<T: Iterator<Item = u8>>(pub Wrap2<Self>)
        where
            T: Fn(::p::WIt<T>);
    );
    let mut leaker = common::p_leaker();
    leaker.intern_struct(&self_type);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "Wrap2 < Self >")),
        "< T : Fn (:: p :: WIt < T >) + Iterator < Item = u8 > >"
    );
    // The self type of an impl, written out in a method, is declared with the bounds of the item.
    // The top-level context records the self type then, which the Referrer needs to find the entry
    // (the copy below has both entries replaced, and the header too: ISSUES #22 i-1).
    let impl_self: ItemImpl = parse_quote!(
        impl<T: Iterator<Item = u8>> S<T>
        where
            T: Fn(::p::WIt<T>),
        {
            fn m(&self, x: Rel<T>, y: S<T>) {}
        }
    );
    let mut leaker = common::p_leaker();
    let context = leaker.intern_impl(&impl_self);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "S < T >")),
        "< T : Fn (:: p :: WIt < T >) + Iterator < Item = u8 > >"
    );
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "Rel < T >")),
        "< T : Iterator < Item = u8 > >"
    );
    // The copy of the impl, in the scope of the top-level context: both entries are found.
    let mut copy = impl_self.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_impl_mut(&mut copy);
    assert_eq!(
        s(&copy),
        "impl < T : Iterator < Item = u8 > > P < 1usize > where T : Fn (:: p :: WIt < T >) , { fn m (& self , x : P < 0usize > , y : P < 1usize >) { } }"
    );
    let assoc: Item = parse_quote!(
        pub trait Tr<T: Iterator<Item = u8>>
        where
            T: Fn(::p::WIt<T>),
        {
            type A;
            fn m(&self, x: Rel<Self::A>);
        }
    );
    let (referrer, _) = f19_copy_with(common::p_leaker(), &assoc).unwrap();
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "Rel < Self :: A >")),
        "< T : Fn (:: p :: WIt < T >) + Iterator < Item = u8 > >"
    );
    // The equation of a method is a bound of `T` in the context of the entry (F119): it leaves the
    // bound that names the `Item` out.
    let method_equation: Item = parse_quote!(
        pub trait Tr<T: Iterator>
        where
            T: Fn(T::Item),
        {
            fn m(&self)
            where
                T: Iterator<Item = u8>,
                Rel<T>: Default;
        }
    );
    let (referrer, _) = assert_accepted(
        &method_equation,
        f19_copy_with(common::p_leaker(), &method_equation),
    );
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "Rel < T >")),
        "< T : Iterator + Iterator < Item = u8 > >"
    );
    // The bound of another generic that names the fixed `Item` stays, and the Leaker rejects it.
    let other: Item = parse_quote!(
        pub trait Tr<T: Iterator<Item = u8>, U: Fn(T::Item)> {
            fn m(&self)
            where
                Rel<U>: Default;
        }
    );
    assert_unstable(
        &other,
        f19_copy_with(common::p_leaker(), &other),
        "Rel < U >",
        "U : Fn (T :: Item)",
        Blames::Projection("T :: Item"),
    );
    // `Self::A` in a predicate of a method of a trait whose bound names the `Item` is no impl for
    // rustc itself (see above): the Leaker rejects the projection written, and the alias too (F64:
    // it cannot tell it from a struct, with which the impl compiles).
    let written_self_assoc: Item = parse_quote!(
        pub trait Tr<T: Iterator<Item = u8>>
        where
            T: Fn(T::Item),
        {
            type A: Clone;
            fn m(&self)
            where
                Self::A: Clone;
        }
    );
    let err = assert_rejected(
        &written_self_assoc,
        f19_copy_with(common::p_leaker(), &written_self_assoc),
        &["`Self::A` is in a bound or where predicate, and a bound of its generics names `T::Item`"],
    );
    assert!(
        all_notes(&err)[0].starts_with(
            "the copy for a concrete implementor resolves `Self::A` by the impl of the trait, \
             which needs the bound `T : Fn (T::Item) + Iterator<Item = u8>` of its generics"
        ),
        "{:?}",
        all_notes(&err)
    );
    let aliased_self_assoc: Item = parse_quote!(
        pub trait Tr<T: Iterator<Item = u8>>
        where
            T: Fn(::p::WIt<T>),
        {
            type A: Clone;
            fn m(&self)
            where
                Self::A: Clone;
        }
    );
    let err = assert_rejected(
        &aliased_self_assoc,
        f19_copy_with(common::p_leaker(), &aliased_self_assoc),
        &[
            "`Self::A` is in a bound or where predicate, and a bound of its generics names `T` in \
           the arguments of `Fn (::p::WIt<T>)`, which may hide a projection",
        ],
    );
    assert!(
        all_notes(&err)[0].starts_with(
            "the copy for a concrete implementor resolves `Self::A` by the impl of the trait, \
             which needs the bound `T : Fn (::p::WIt<T>) + Iterator<Item = u8>` of its generics"
        ),
        "{:?}",
        all_notes(&err)
    );
    // A bound that names the leaked type of its own entry: with the equation, it is left out of
    // the context of that entry (F2, and nothing is left to be a cycle); without it, it is the
    // cycle that F2 rejects.
    let leaked_with_equation: Item = parse_quote!(
        pub trait Tr<T: Iterator<Item = u8> + Into<Rel<T>>> {
            fn m(&self);
        }
    );
    let (referrer, _) = f19_copy_with(common::p_leaker(), &leaked_with_equation).unwrap();
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "Rel < T >")),
        "< T : Iterator < Item = u8 > >"
    );
    let leaked: Item = parse_quote!(
        pub trait Tr<T: Into<Rel<T>>> {
            fn m(&self);
        }
    );
    assert_unstable(
        &leaked,
        f19_copy_with(common::p_leaker(), &leaked),
        "Rel < T >",
        "T : Into < Rel < T > >",
        Blames::Leaked,
    );
}

/// Whether a bound of a parameter or a where predicate of the copy names a replacement `P<ix>`.
fn has_replacement_in_predicate(item: &Item) -> bool {
    fn names_replacement(node: &impl template_quote::ToTokens) -> bool {
        let text = s(node);
        let tokens: Vec<&str> = text.split(' ').collect();
        tokens.windows(2).any(|pair| pair == ["P", "<"])
    }
    struct Find(bool);
    impl<'ast> Visit<'ast> for Find {
        fn visit_type_param(&mut self, i: &'ast TypeParam) {
            self.0 |= names_replacement(&i.bounds);
            syn::visit::visit_type_param(self, i)
        }
        fn visit_predicate_type(&mut self, i: &'ast PredicateType) {
            self.0 |= names_replacement(i);
            syn::visit::visit_predicate_type(self, i)
        }
    }
    let mut find = Find(false);
    find.visit_item(item);
    find.0
}

// ── F27 ──────────────────────────────────────────────────────────────────────

/// F27 (fixed): the bounds of an argument-position `impl Trait` were not checked as bounds of a
/// generic.
///
/// Trigger: `trait Tr<T: Fn(Rel0)> { fn m(&self, x: impl Into<Wrap<T>>); }` (also `Vec<impl
/// Into<Wrap<T>>>`): the impl for `Wrap<T>` needs `T: Fn(Rel0)` as written (E0277).
/// Cause: `impl Into<Wrap<T>>` is `X: Into<Wrap<T>>`, F2's cycle, but the check took it for a trait
/// object's bound.
/// Fix: an `impl Trait` anywhere in an argument's type has bounds of the item. A return-position
/// one stays accepted.
#[test]
fn f27_argument_impl_trait_bound_names_leaked_type_env_cycle() {
    let accepted: Vec<Item> = vec![
        // The bound of the generic names no leaked type.
        parse_quote!(
            pub trait Tr<T: Fn(u8)> {
                fn m(&self, x: impl Into<Wrap<T>>);
            }
        ),
        // The entry does not use the generic.
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m(&self, x: impl Into<Rel2>);
            }
        ),
        // Return position.
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m(&self) -> impl Into<Wrap<T>>;
            }
        ),
        // The bound of the `impl Trait` names no entry that uses a generic with a bound that names
        // a leaked type.
        parse_quote!(
            pub trait Tr<T: Clone> {
                fn m(&self, x: impl Iterator<Item = Wrap<T>>, y: &impl Into<Rel2<T>>);
            }
        ),
        parse_quote!(
            pub trait Tr {
                fn m<T: Clone>(&self, x: impl Into<Wrap<T>>);
            }
        ),
    ];
    for item in &accepted {
        assert_accepted(item, f19_copy_with(common::p_leaker(), item));
    }
    // Each is rejected: no copy of it exists that has both a bound of a generic and a bound of an
    // `impl Trait` that mention replacements.
    let rejected: Vec<Item> = vec![
        // A generic written instead of the `impl Trait`.
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m<X: Into<Wrap<T>>>(&self, x: X);
            }
        ),
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m(&self, x: impl Into<Wrap<T>>);
            }
        ),
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m(&self, x: impl Iterator<Item: Into<Wrap<T>>>);
            }
        ),
        parse_quote!(
            pub trait Tr {
                fn m<T: Fn(Rel0)>(&self, x: impl Into<Wrap<T>>);
            }
        ),
        // Nested in the type of the argument, and in an equation of the bound.
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m(&self, x: Vec<impl Into<Wrap<T>>>);
            }
        ),
        parse_quote!(
            pub trait Tr {
                fn m<T: Fn(Rel0)>(&self, x: &impl Into<Wrap<T>>);
            }
        ),
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m(&self, x: impl Iterator<Item = Wrap<T>>);
            }
        ),
        parse_quote!(
            pub trait Tr<T: Fn(Rel0)> {
                fn m(&self, x: impl Iterator<Item = impl Into<Wrap<T>>>);
            }
        ),
        // A method of an impl.
        parse_quote!(
            impl<T: Fn(Rel0)> ::p::W2<T, u8> {
                fn m(&self, x: impl Into<Wrap<T>>) {}
            }
        ),
    ];
    for item in &rejected {
        assert_unstable(
            item,
            f19_copy_with(common::p_leaker(), item),
            "Wrap < T >",
            "T : Fn (Rel0)",
            Blames::Leaked,
        );
    }
}

// ── F28 and F29 ──────────────────────────────────────────────────────────────

/// F28 (fixed): a path that hides a lifetime in the inputs of an elided signature, next to an entry
/// that adds lifetimes.
///
/// Trigger: `trait Tr<'a, T: 'a> { fn f(&self, x: fn(::p::WRef<u8>, Rel<T>) -> &u8); }`, `struct
/// WRef<'a, T: ?Sized>(&'a T)`: `WRef<u8>` hides the one input lifetime, the copy of `Rel<T>` names
/// `'a`: two (E0106).
/// Fix: an elided output with no visible input lifetime counts the hidden one. The holder is leaked
/// whole, or, where nothing can hold it, rejected with a note. A lifetime hidden in the output (`->
/// WRef<u8>`) is F137's.
#[test]
fn f28_hidden_lifetime_in_elided_signature_with_generics() {
    // What compiles, and stays accepted.
    let controls: Vec<(ItemTrait, &str)> = vec![
        // The lifetime is written: the holder is the entry.
        (
            parse_quote!(
                pub trait Tr1<'a, T: 'a> {
                    fn f(&self, x: fn(::p::WRef<'_, u8>, Rel<T>) -> &u8);
                }
            ),
            "fn (:: p :: WRef < '_ , u8 > , Rel < T >) -> & u8",
        ),
        // The entry adds no lifetime.
        (
            parse_quote!(
                pub trait Tr5<T> {
                    fn f(&self, x: fn(::p::WRef<u8>, Rel<T>) -> &u8);
                }
            ),
            "Rel < T >",
        ),
        // The output does not rely on elision.
        (
            parse_quote!(
                pub trait Tr3<'a, T: 'a> {
                    fn f(&self, x: fn(::p::WRef<u8>, Rel<T>) -> Rel<T>);
                }
            ),
            "Rel < T >",
        ),
        // The hidden lifetime is in another signature than the entry.
        (
            parse_quote!(
                pub trait Tr7<'a, T: 'a> {
                    fn f(&self, x: fn(::p::WRef<u8>) -> &u8, y: Rel<T>);
                }
            ),
            "Rel < T >",
        ),
    ];
    for (item, holder) in &controls {
        let (entries, _) = assert_accepted(item, f12_copy_with(common::p_leaker(), item));
        assert_eq!(entries, [*holder], "{}", s(item));
    }
    // The holder is leaked whole: its signature keeps the hidden lifetime where it is written.
    let items: Vec<(ItemTrait, &str)> = vec![
        (
            parse_quote!(
                pub trait Tr<'a, T: 'a> {
                    fn f(&self, x: fn(::p::WRef<u8>, Rel<T>) -> &u8);
                }
            ),
            "fn (:: p :: WRef < u8 > , Rel < T >) -> & u8",
        ),
        (
            parse_quote!(
                pub trait Tr<'a, T: 'a> {
                    fn f(&self, x: Box<dyn Fn(::p::WRef<u8>, Rel<T>) -> &u8>);
                }
            ),
            "dyn Fn (:: p :: WRef < u8 > , Rel < T >) -> & u8",
        ),
        (
            parse_quote!(
                pub trait Tr<'a, T: 'a> {
                    fn f(&self, x: fn(::core::slice::Iter<u8>, Rel<T>) -> &u8);
                }
            ),
            "fn (:: core :: slice :: Iter < u8 > , Rel < T >) -> & u8",
        ),
        (
            parse_quote!(
                pub trait Tr<'a, T: 'a> {
                    fn f(&self, x: fn(::p::WRef<Rel<T>>) -> &u8);
                }
            ),
            "fn (:: p :: WRef < Rel < T > >) -> & u8",
        ),
    ];
    for (item, holder) in &items {
        let (entries, copy) = assert_accepted(item, f12_copy_with(common::p_leaker(), item));
        assert_eq!(entries, [*holder], "{}", s(item));
        let signatures = signatures_of(&copy);
        assert_eq!(
            signatures.count,
            0,
            "`{}`: the entries {:?} leave a signature in the copy, whose elided output has the hidden lifetime and the one of `Rel<T>`: {}",
            s(item),
            entries,
            s(&copy)
        );
    }
    // Where nothing can hold the signature (a bound, a function with no receiver that is a
    // reference), the item is rejected, with a note that says the lifetime is hidden.
    let rejected: Vec<ItemTrait> = vec![
        parse_quote!(
            pub trait Tr<'a, T: 'a, F: Fn(::p::WRef<u8>, Rel<T>) -> &u8> {}
        ),
        parse_quote!(
            pub trait Tr<'a, T: 'a> {
                fn f<F: Fn(::p::WRef<u8>, Rel<T>) -> &u8>(&self, f: F);
            }
        ),
        parse_quote!(
            pub trait Tr<'a, T: 'a> {
                fn f(x: ::p::WRef<u8>, y: Rel<T>) -> &u8;
            }
        ),
        parse_quote!(
            pub trait Tr<'a, T: 'a> {
                fn f(self, x: ::core::slice::Iter<u8>, y: Rel<T>) -> &u8;
            }
        ),
    ];
    for item in &rejected {
        let err = assert_rejected(
            item,
            f12_copy_with(common::p_leaker(), item),
            &["`Rel<T>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"],
        );
        // The note says that the lifetime is hidden by a path, and the help how to write it.
        assert_eq!(
            all_notes(&err),
            [
                "the output `&u8` has an elided lifetime, which elision takes from the only \
                 lifetime of the inputs, which a path hides (the syntax does not show it), but a \
                 leaked type in the inputs has `'a` among its generics, and the copy names it in \
                 the arguments of its projection, so the inputs have more than one lifetime \
                 (E0106)",
                "it cannot be leaked as a whole because of `&u8`"
            ],
            "{}",
            s(item)
        );
        let helps = all_helps(&err);
        assert_eq!(helps.len(), 1, "{}", s(item));
        assert!(
            helps[0].starts_with(
                "write the lifetime that the path hides (`Ref<'x, u8>`), and name it in the \
                 output, "
            ) && helps[0].ends_with("or write `Rel<T>` with an absolute path"),
            "{}: {}",
            s(item),
            helps[0]
        );
    }
    // A method with a receiver that is a reference takes the lifetime from it: nothing is hidden.
    let accepted: ItemTrait = parse_quote!(
        pub trait Tr<'a, T: 'a> {
            fn f(&self, x: ::p::WRef<u8>, y: Rel<T>) -> &u8;
        }
    );
    let (entries, _) = f12_copy_with(common::p_leaker(), &accepted).unwrap();
    assert_eq!(entries, ["Rel < T >"]);
}

/// F29 (limitation): an entry that hides a lifetime.
///
/// Trigger: `trait Tr0 { fn f(&self, x: fn(RelRef<u8>) -> &u8); }`, `struct RelRef<'a, T>(&'a T)`
/// in the Leaker's crate: the impl `type Type = RelRef<u8>;` cannot elide the lifetime (E0106 in
/// the Leaker's crate).
/// Limitation: the Leaker does not see `RelRef`'s definition, but the error is loud. Name the
/// lifetime (`RelRef<'a, u8>`); `RelRef<'_, u8>` is rejected.
#[test]
fn f29_entry_hides_lifetime() {
    for item in [
        parse_quote!(
            pub trait Tr0 {
                fn f(&self, x: fn(RelRef<u8>) -> &u8);
            }
        ),
        parse_quote!(
            pub trait Tr1 {
                fn f(&self, x: RelRef<u8>);
            }
        ),
    ] {
        let item: ItemTrait = item;
        let mut leaker = common::std_leaker();
        leaker.intern_trait(&item);
        let referrer = leaker.into_referrer().clean();
        let ix = entry_index(&referrer, "RelRef < u8 >");
        assert!(
            common::entry(&referrer, ix).generics.params.is_empty(),
            "`{}`: the entry has the generics `{}`",
            s(&item),
            context_text(&referrer, ix)
        );
    }
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&parse_quote!(
        pub trait Tr2 {
            fn f(&self, x: fn(RelRef<'_, u8>) -> &u8);
        }
    ));
    let result = leaker.into_referrer();
    let err = result.errors();
    assert!(
        first_note(&err[0]).contains("because of `'_`"),
        "{}",
        first_note(&err[0])
    );
}

// ── F30 ──────────────────────────────────────────────────────────────────────

/// F30 (fixed): the outlives bound that a signature implies for `&'x T::Item` is `T::Item: 'x`, not
/// `T: 'x`.
///
/// Trigger: `trait Tr<'x, T: Iterator> { fn m(&self, x: Rel<&'x T::Item>); }`: the Leaker recorded
/// `T: 'x`, which the impl for a host cannot prove (E0309).
/// Fix: the context has `T::Item: 'x`; `T: 'x` only where `T` is named apart. The components stay
/// where no predicate fits: a `for<..>` lifetime, a projection of a non-generic type, one that a
/// bound equates.
#[test]
fn f30_implied_outlives_of_generic_projection_recorded_as_component() {
    let items: Vec<OutlivesCase> = vec![
        // The control: `T: 'x` written, and recorded.
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator + 'x> {
                    fn m(&self, x: Rel<&'x T::Item>);
                }
            ),
            "Item",
            &["T :: Item : 'x"],
            &[],
            &["T"],
            "(& 'x () , T , & 'x T)",
        ),
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator> {
                    fn m(&self, x: Rel<&'x T::Item>);
                }
            ),
            "Item",
            &["T :: Item : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator> {
                    fn m(&self, x: Rel<&'x <T as Iterator>::Item>);
                }
            ),
            "Item",
            &["< T as Iterator > :: Item : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // Written: the same predicate.
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator>
                where
                    T::Item: 'x,
                {
                    fn m(&self, x: Rel<&'x T::Item>);
                }
            ),
            "Item",
            &["T :: Item : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // The Leaker does not see the bounds of the associated type (`type A: 'static`).
        (
            parse_quote!(
                pub trait Tr<'x, T: ::p::WTrA> {
                    fn m(&self, x: Rel<&'x <T as ::p::WTrA>::A>);
                }
            ),
            "WTrA > :: A",
            &["< T as :: p :: WTrA > :: A : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // A generic of the method.
        (
            parse_quote!(
                pub trait Tr {
                    fn m<'x, I: Iterator>(&self, x: Rel<&'x I::Item>);
                }
            ),
            "Item",
            &["I :: Item : 'x"],
            &[],
            &[],
            "(& 'x () , I)",
        ),
        // The arguments of the trait, with lifetimes of the trait, are not bounded.
        (
            parse_quote!(
                pub trait Tr<'x, 'b, T: ::p::Tr<'b, U>, U> {
                    fn m(&self, x: Rel<&'x <T as ::p::Tr<'b, U>>::A>);
                }
            ),
            "Tr < 'b , U > > :: A",
            &["< T as :: p :: Tr < 'b , U > > :: A : 'x"],
            &[],
            &[],
            "(& 'b () , & 'x () , T , U)",
        ),
        // A generic associated type, and a projection of a projection.
        (
            parse_quote!(
                pub trait Tr<'x, 'b, T: ::p::Gat> {
                    fn m(&self, x: Rel<&'x T::A<'b>>);
                }
            ),
            "A < 'b >",
            &["T :: A < 'b > : 'x"],
            &[],
            &[],
            "(& 'b () , & 'x () , T)",
        ),
        (
            parse_quote!(
                pub trait Tr<'x, T: ::p::Tr2>
                where
                    T::A: ::p::Tr3,
                {
                    fn m(&self, x: Rel<&'x <T::A as ::p::Tr3>::B>);
                }
            ),
            "Tr3 > :: B",
            &[
                "< T :: A as :: p :: Tr3 > :: B : 'x",
                "T :: A : :: p :: Tr3",
            ],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // Around the reference: `&'x Rel<T::Item>` is the entry, with `'x` as its own.
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator> {
                    fn m(&self, x: &'x Rel<T::Item>);
                }
            ),
            "& 'x Rel",
            &["T :: Item : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // `T` is mentioned apart from the projection: `T: 'x` is required, and recorded too.
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator> {
                    fn m(&self, x: Rel<&'x (T, T::Item)>);
                }
            ),
            "Item",
            &["T :: Item : 'x"],
            &[],
            &["T"],
            "(& 'x () , T , & 'x T)",
        ),
        // The bounds equate the associated type: what it equals is mentioned.
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator<Item = (::p::B1<T>, u8)>> {
                    fn m(&self, x: Rel<&'x T::Item>);
                }
            ),
            "Item",
            &[],
            &[],
            &["T"],
            "(& 'x () , T , & 'x T)",
        ),
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator<Item = u8>> {
                    fn m(&self, x: Rel<&'x <T as Iterator>::Item>);
                }
            ),
            "Item",
            &[],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // The bound equates the associated type to another generic: that one outlives.
        (
            parse_quote!(
                pub trait Tr<'x, T: Iterator<Item = U>, U> {
                    fn m(&self, x: Rel<&'x T::Item>);
                }
            ),
            "Item",
            &[],
            &[],
            &["U"],
            "(& 'x () , T , U , & 'x U)",
        ),
        // Not a projection of a generic: `<Vec<T> as IntoIterator>::Item` is `T`.
        (
            parse_quote!(
                pub trait Tr<'x, T> {
                    fn m(&self, x: Rel<&'x <Vec<T> as IntoIterator>::Item>);
                }
            ),
            "IntoIterator",
            &[],
            &[],
            &["T"],
            "(& 'x () , T , & 'x T)",
        ),
        // The lifetime of a binder is not a generic of the context: no predicate can be written.
        (
            parse_quote!(
                pub trait Tr<'x, T: ::p::Tr<'static, ()>> {
                    fn m(&self, x: Rel<&'x for<'z> fn(<T as ::p::Tr<'z, ()>>::A, &'z u8)>);
                }
            ),
            "fn",
            &[],
            &[],
            &["T"],
            "(& 'x () , T , & 'x T)",
        ),
    ];
    for case in &items {
        check_outlives_case(case);
    }
    // An impl, whose `Self` is a type.
    let item: ItemImpl = parse_quote!(
        impl<'x, T: Iterator> ::p::Tr<'x> for W<T> {
            fn m(&self, x: Rel<&'x T::Item>) {}
        }
    );
    let mut leaker = common::std_leaker();
    leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    let ix = entry_index(&referrer, "Rel < & 'x T :: Item >");
    assert_eq!(
        context_text_with_where(&referrer, ix),
        "< 'x , T : Iterator > where T :: Item : 'x"
    );
}

// ── F31 ──────────────────────────────────────────────────────────────────────

/// F31 (limitation): a function pointer or `Fn(..)` inside an input has its own signature only for
/// rustc 1.64 and later.
///
/// Trigger: `trait Tr<'a, T: 'a> { fn f(&self, x: fn(&for<'x> fn(&'x Rel<T>) -> &'x u8) -> &u8);
/// }`: the copy of `Rel<T>` names `'a`; rustc 1.64+ do not count it for the outer signature,
/// earlier ones do and reject (E0106).
/// Limitation: the Leaker follows the current rustc (F12's rule), so the copy fails before 1.64
/// (the MSRV is 1.56). Leaking the outer holder whole would work everywhere, with more entries.
#[test]
fn f31_nested_signature_has_its_own_lifetimes() {
    for item in [
        parse_quote!(
            pub trait Tr<'a, T: 'a> {
                fn f(&self, x: Box<dyn Fn(&Box<dyn for<'x> Fn(&'x Rel<T>) -> &'x u8>) -> &u8>);
            }
        ),
        parse_quote!(
            pub trait Tr<'a, T: 'a> {
                fn f(&self, x: fn(&for<'x> fn(&'x Rel<T>) -> &'x u8) -> &u8);
            }
        ),
    ] {
        let item: ItemTrait = item;
        let (entries, copy) = f12_copy(&item).unwrap();
        // The entry is `Rel<T>`, not the outer signature: the inner signature has its own binder.
        // Both signatures are left in the copy.
        assert_eq!(entries, ["Rel < T >"], "{}", s(&item));
        let signatures = signatures_of(&copy);
        assert_eq!(signatures.count, 2, "{}", s(&copy));
    }
    // Without a binder, the inner signature elides its own lifetimes, and the outer one is the
    // holder: the same rule, not rustc's of any version.
    let unbound: ItemTrait = parse_quote!(
        pub trait Tr<'a, T: 'a> {
            fn f(&self, x: fn(&fn(&Rel<T>) -> &u8) -> &u8);
        }
    );
    let (entries, _) = f12_copy(&unbound).unwrap();
    assert_eq!(entries, ["fn (& fn (& Rel < T >) -> & u8) -> & u8"]);
}

// ── F32 ──────────────────────────────────────────────────────────────────────

/// F32 (fixed): the encoding parenthesized a trait object that needs no parentheses.
///
/// Trigger: a `?Sized` parameter given a trait object with one bound was encoded `(*const (dyn
/// Tr),)`: the `unused_parens` lint fires.
/// Fix: only a trait object with several bounds is parenthesized (`*const (dyn Tr + Send)`), in
/// both crates. The other parentheses the library adds are needed.
#[test]
fn f32_parentheses_only_where_rustc_needs_them() {
    // The encoding of the arguments of a `T: ?Sized`, at a use site of the entry `Rel<T>`.
    let unsized_trait: ItemTrait = parse_quote!(
        pub trait Tr<T: ?Sized> {
            fn f(&self) -> Rel<T>;
        }
    );
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&unsized_trait);
    let unsized_referrer = leaker.into_referrer().clean();
    let encode = |arg: Type| -> Type {
        let args = [GenericArgument::Type(arg)];
        let site = common::answers(&unsized_trait.generics.params, &args);
        common::repeater_args(common::entry(&unsized_referrer, 0), site, None).unwrap()
    };
    // The parentheses that are needed are there, and no other.
    for (arg, expected) in [
        (
            parse_quote!(dyn ::p::A + Send),
            "(* const (dyn :: p :: A + Send) ,)",
        ),
        (
            parse_quote!(dyn ::p::A + 'static),
            "(* const (dyn :: p :: A + 'static) ,)",
        ),
        (parse_quote!(str), "(* const str ,)"),
        // One bound, with the parentheses that rustc does not need, or none.
        (parse_quote!(dyn ::p::A), "(* const dyn :: p :: A ,)"),
        (
            parse_quote!(dyn for<'a> ::p::B<'a>),
            "(* const dyn for < 'a > :: p :: B < 'a > ,)",
        ),
        (
            parse_quote!(dyn Fn(u8) -> &'static dyn ::p::A),
            "(* const dyn Fn (u8) -> & 'static dyn :: p :: A ,)",
        ),
    ] {
        assert_eq!(s(&encode(arg)), expected);
    }
    // The parentheses of an argument are the site's own: they stay (the encoder used to drop them).
    assert_eq!(
        s(&encode(parse_quote!((dyn ::p::A)))),
        "(* const (dyn :: p :: A) ,)"
    );
    let with_lifetime: ItemTrait = parse_quote!(
        pub trait Tr<'a, T: ?Sized + 'a> {
            fn f(&self, x: &'a Rel<T>);
        }
    );
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&with_lifetime);
    let with_lifetime_referrer = leaker.into_referrer().clean();
    let args: Vec<GenericArgument> = vec![
        parse_quote!('x),
        GenericArgument::Type(parse_quote!(dyn ::p::A + 'x)),
    ];
    let site = common::answers(&with_lifetime.generics.params, &args);
    let encoded =
        common::repeater_args(common::entry(&with_lifetime_referrer, 0), site, None).unwrap();
    assert_eq!(
        s(&encoded),
        "(& 'x () , * const (dyn :: p :: A + 'x) , & 'x (dyn :: p :: A + 'x))"
    );
    // The bounds of a context.
    let item: ItemStruct = parse_quote!(
        pub struct S<T: Send>(Rel<T>)
        where
            T: Fn(()) -> &'static dyn ::core::any::Any;
    );
    let mut leaker = common::std_leaker();
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    let generics = impl_of(&referrer, entry_index(&referrer, "Rel < T >")).generics;
    assert_eq!(
        s(&generics),
        "< T : Fn (()) -> (& 'static dyn :: core :: any :: Any) + Send >"
    );
    // `Self` replaced by a trait object, a function pointer.
    let tr: ItemTrait = parse_quote!(
        pub trait Tr {
            fn p(&self, a: &Self, b: *const Self)
            where
                &'static Self: Clone;
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    let self_tys: Vec<(Type, &str)> = vec![
        (
            parse_quote!(dyn ::p::A + Send),
            "pub trait Tr { fn p (& self , a : & (dyn :: p :: A + Send) , b : * const (dyn :: p :: A \
             + Send)) where & 'static (dyn :: p :: A + Send) : Clone ; }",
        ),
        // A trait object is written as given: no entry here needs `Self: 'a` (`with_self()`).
        (
            parse_quote!(dyn ::p::A),
            "pub trait Tr { fn p (& self , a : & dyn :: p :: A , b : * const dyn :: p :: A) where & \
             'static dyn :: p :: A : Clone ; }",
        ),
        (
            parse_quote!(dyn ::p::A + 'static),
            "pub trait Tr { fn p (& self , a : & (dyn :: p :: A + 'static) , b : * const (dyn :: p :: \
             A + 'static)) where & 'static (dyn :: p :: A + 'static) : Clone ; }",
        ),
        (
            parse_quote!(fn(u8)),
            "pub trait Tr { fn p (& self , a : & fn (u8) , b : * const fn (u8)) where (& 'static fn \
             (u8)) : Clone ; }",
        ),
    ];
    for (self_ty, expected) in self_tys {
        let mut copy = Item::Trait(tr.clone());
        common::visitor(&referrer, context, common::placeholder)
            .with_self(self_ty.clone())
            .visit_item_mut(&mut copy);
        assert_eq!(s(&copy), expected, "Self = `{}`", s(&self_ty));
    }
    // The Leaker's encoding of the parameter is the Referrer's of the same argument.
    let leaker_side = common::impl_args(&impl_of(&unsized_referrer, 0));
    assert_eq!(s(&leaker_side), s(&encode(parse_quote!(T))));
    assert_eq!(s(&leaker_side), "(* const T ,)");
}

// ── F33 ──────────────────────────────────────────────────────────────────────

/// F33 (fixed): a where predicate of an entry's context names the `Item` of an iterator, and an
/// inner predicate equates the `Item` to a leaked type.
///
/// Trigger: `trait Tr<T: Iterator> where Vec<T::Item>: Default { fn m(&self) where T: Iterator<Item
/// = Rel<T>>; }`: rustc proves the impl's predicate while it normalizes `T::Item` (E0275).
/// Fix: the whole predicate counts if it names a projection that a bound or predicate in scope
/// defines. Limitation: a predicate that compiles (`T: Iterator<Item = u8>`) is rejected too.
#[test]
fn f33_where_predicate_names_item_that_a_predicate_in_scope_defines() {
    // The finding of the property test. The types in the predicate of the trait are F139's.
    let found: Item = parse_quote!(
        pub trait Tr18_1<T: Clone + ::core::fmt::Debug + Iterator>
        where
            R2<[T::Item; 3], B1<T>>: Default,
        {
            fn m<U>(&self, a: U)
            where
                T: Fn(T::Item) -> u8,
                T: Iterator<Item = (J1<T>, u8)>;
        }
    );
    let f139 = |ty: &str| {
        format!(
            "`{}` is in a where predicate that holds a leaked type, which the copy cannot prove",
            ty
        )
    };
    assert_rejected(
        &found,
        f19_copy_with(common::p_leaker(), &found),
        &[
            &f139("R2<[T::Item; 3], B1<T>>"),
            &f139("B1<T>"),
            "`J1<T>` is in a bound or where predicate, and a bound of its generics names a leaked type",
        ],
    );
    let items: Vec<Item> = vec![
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            impl<T: Iterator> ::p::W2<T, u8>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<T>: Default,
                {
                }
            }
        ),
        // The projection written as a qualified path, a bound of the predicate, a higher-ranked one.
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                Vec<<T as Iterator>::Item>: Default,
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                u8: Into<T::Item>,
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                for<'a> &'a [T::Item]: Default,
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<T>: Default;
            }
        ),
        // The projection is the bounded type of a predicate on a generic.
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                T::Item: Clone,
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<T>: Default;
            }
        ),
        // The equation is another one that an entry does not name (rustc: E0277).
        parse_quote!(
            pub trait Tr<T: Iterator<Item = F>, F>
            where
                Vec<T::Item>: Clone,
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8>>
            where
                T::Item: Into<T>,
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // The equation is in a bound of the method, the predicate is in the trait.
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                Vec<T::Item>: Default,
            {
                fn m<X>(&self, a: X)
                where
                    T: Iterator<Item = (Rel<T>, X)>;
            }
        ),
    ];
    let accepted: Vec<Item> = vec![
        // Both predicates are in the method: the one on another type is no bound of `T`, so the
        // context of `Rel<T>` does not have it (F119).
        parse_quote!(
            pub trait Tr<T: Iterator> {
                fn m(&self)
                where
                    Vec<T::Item>: Default,
                    T: Iterator<Item = u8>,
                    Rel<T>: Default;
            }
        ),
        // Nothing defines the `Item` (`Sized`: with another trait the predicate is F139's).
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                Rel<[T::Item; 3]>: Sized,
            {
                fn m(&self);
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // The entry of the equation has no generics, or uses another generic.
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    T: Iterator<Item = Rel<u8>>;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator, X>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    T: Iterator<Item = Rel<X>>;
            }
        ),
        // The equation is of a generic of the method, that the predicate of the trait does not name.
        parse_quote!(
            pub trait Tr<T: Iterator> {
                fn m<U>(&self)
                where
                    U: Iterator<Item = Rel<T>>,
                    Vec<U::Item>: Default;
            }
        ),
        // The projection of a type that an impl defines is proved by that impl, whatever defines the
        // `Item` of `T`.
        parse_quote!(
            pub trait Tr<T: Iterator>
            where
                Vec<(T, <Vec<T> as IntoIterator>::Item)>: Default,
            {
                fn m(&self)
                where
                    T: Iterator<Item = u8>,
                    Rel<T>: Default;
            }
        ),
    ];
    let price: Vec<Item> = vec![
        // `Item = u8` and `Item = F` compile with this predicate, and the Leaker does not tell.
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8>>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        parse_quote!(
            pub trait Tr<T: Iterator<Item = F>, F>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
        // A supertrait of the bound may define the `Item`.
        parse_quote!(
            pub trait Tr<T: ::p::WIter>
            where
                Vec<T::Item>: Default,
            {
                fn m(&self)
                where
                    Rel<T>: Default;
            }
        ),
    ];
    // Each is rejected: no copy of it exists whose predicate names such an entry. An equation of
    // the method that names the entry is F2's cycle since F119 (the last row).
    let item = Blames::Projection("T :: Item");
    let blamed = [
        ("Rel < T >", "Vec < T :: Item > : Default", item),
        ("Rel < T >", "Vec < T :: Item > : Default", item),
        (
            "Rel < T >",
            "Vec < < T as Iterator > :: Item > : Default",
            Blames::Projection("< T as Iterator > :: Item"),
        ),
        ("Rel < T >", "u8 : Into < T :: Item >", item),
        ("Rel < T >", "for < 'a > & 'a [T :: Item] : Default", item),
        ("Rel < T >", "T :: Item : Clone", item),
        ("Rel < T >", "Vec < T :: Item > : Clone", item),
        ("Rel < T >", "T :: Item : Into < T >", item),
        (
            "Rel < T >",
            "T : Iterator + Iterator < Item = (Rel < T > , X) >",
            Blames::Leaked,
        ),
    ];
    assert_eq!(items.len(), blamed.len());
    for (item, (ty, bound, blames)) in items.iter().zip(blamed) {
        assert_unstable(
            item,
            f19_copy_with(common::p_leaker(), item),
            ty,
            bound,
            blames,
        );
    }
    for item in &accepted {
        assert_accepted(item, f19_copy_with(common::p_leaker(), item));
    }
    // These are rejected (this is the price of F33): all three for the same predicate.
    for item in &price {
        assert_unstable(
            item,
            f19_copy_with(common::p_leaker(), item),
            "Rel < T >",
            "Vec < T :: Item > : Default",
            Blames::Projection("T :: Item"),
        );
    }
}

// ── F34 ──────────────────────────────────────────────────────────────────────

/// A case of F34 and F35: the trait, a text of the entry, the where predicates of its context, the
/// lifetimes that `Self` outlives, the generics that `: 'x` bounds, the encoded arguments.
type OutlivesCase<'a> = (
    ItemTrait,
    &'a str,
    &'a [&'a str],
    &'a [&'a str],
    &'a [&'a str],
    &'a str,
);

/// Checks the case: the context of the entry has the listed where predicates, `Self`-outlives
/// lifetimes, `: 'x` generics (those and no other) and encoded arguments, and the Referrer replaces
/// the entry in a copy of the trait and in a copy with the host as `Self`. Returns the Referrer and
/// the trait's context.
fn check_outlives_case(case: &OutlivesCase) -> (Referrer, ContextId) {
    let (item, needle, expected, self_expected, outlived, encoded) = case;
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(item);
    let referrer = assert_accepted(item, leaker.into_referrer().finished());
    let ix = common::types(&referrer)
        .position(|t| s(t).contains(needle))
        .unwrap_or_else(|| panic!("`{}`: no entry with `{}`", s(item), needle));
    let generics = &common::entry(&referrer, ix).generics;
    let mut predicates: Vec<String> = generics
        .where_clause
        .iter()
        .flat_map(|w| &w.predicates)
        .map(s)
        .collect();
    predicates.sort();
    let mut expected: Vec<String> = expected.iter().map(|p| p.to_string()).collect();
    expected.sort();
    assert_eq!(
        predicates,
        expected,
        "`{}`: the where predicates of the context (generics `{}`)",
        s(item),
        s(generics)
    );
    let self_outlives = common::entry(&referrer, ix).self_outlives.as_slice();
    assert_eq!(
        self_outlives
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>(),
        self_expected.to_vec(),
        "`{}`: `Self: 'x`",
        s(item)
    );
    // The generics that `: 'x` bounds: those listed and no other.
    for param in &generics.params {
        let name = match param {
            GenericParam::Lifetime(l) => l.lifetime.to_string(),
            GenericParam::Type(t) => t.ident.to_string(),
            GenericParam::Const(c) => c.ident.to_string(),
        };
        if name == "'x" {
            continue;
        }
        assert_eq!(
            generics_say_outlives(generics, &name, "'x"),
            outlived.contains(&name.as_str()),
            "`{}`: `{}: 'x` in the context (generics `{}`)",
            s(item),
            name,
            s(generics)
        );
    }
    let arguments =
        common::repeater_args(common::entry(&referrer, ix), common::identity(), None).unwrap();
    assert_eq!(s(&arguments), *encoded, "`{}`", s(item));
    // The Referrer finds the entry in the copy, which has the signature and no predicate, and
    // in the copy where `Self` is the host.
    let copy = rewrite(&referrer, context, Item::Trait(item.clone()));
    assert!(
        !copy.contains("Rel <"),
        "`{}`: not replaced in the copy: {}",
        s(item),
        copy
    );
    let mut with_self = Item::Trait(item.clone());
    common::visitor(&referrer, context, common::placeholder)
        .with_self(parse_quote!(Host))
        .visit_item_mut(&mut with_self);
    assert!(
        !s(&with_self).contains("Rel <"),
        "`{}`: not replaced in the copy with `Self` = `Host`: {}",
        s(item),
        s(&with_self)
    );
    (referrer, context)
}

/// F34 (fixed): the outlives bound that a signature implies for `&'x P`, `P` a projection of `Self`
/// other than the bare `Self::A`, was recorded as `P`'s components.
///
/// Trigger: `trait Tr<'a, T> { type A0; fn m<'x>(&'x self, a: Rel<&'x <Self as Tr<'a, T>>::A0>)
/// where Self: 'x; }` (also a GAT `Self::A<'b>`): the context had `'a: 'x`, `T: 'x`, `Self: 'x`,
/// which the impl for a host cannot prove (E0491).
/// Fix: any projection of `Self` is a unit: the context has `P: 'x`, and `Self: 'x` only where
/// written. Where a bound equates it, what it equals outlives instead (`T: 'x`). A supertrait that
/// equates it is not read: E0309 in the Leaker's crate until the trait writes `T: 'x`.
#[test]
fn f34_implied_outlives_of_self_projection_forms_recorded_as_components() {
    let items: Vec<OutlivesCase> = vec![
        // Qualified, with the arguments of the trait. `Self: 'x` is written.
        (
            parse_quote!(
                pub trait Tr<'a, T> {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<&'x <Self as Tr<'a, T>>::A0>)
                    where
                        Self: 'x;
                }
            ),
            "A0",
            &["< Self as Tr < 'a , T > > :: A0 : 'x"],
            &["'x"],
            &[],
            "(& 'a () , & 'x () , T , & 'x Self)",
        ),
        // A lifetime of the trait, and no `Self: 'x`: the projection brings none.
        (
            parse_quote!(
                pub trait Tr<'x, T> {
                    type A0;
                    fn m(&self, a: Rel<&'x <Self as Tr<'x, T>>::A0>);
                }
            ),
            "A0",
            &["< Self as Tr < 'x , T > > :: A0 : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // No arguments: the same predicate, and no `Self: 'x`.
        (
            parse_quote!(
                pub trait Tr {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<&'x <Self as Tr>::A0>);
                }
            ),
            "A0",
            &["< Self as Tr > :: A0 : 'x"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        // A generic associated type.
        (
            parse_quote!(
                pub trait Tr<'b> {
                    type A<'c>;
                    fn m<'x>(&'x self, a: Rel<&'x Self::A<'b>>)
                    where
                        Self: 'x;
                }
            ),
            "A < 'b >",
            &["Self :: A < 'b > : 'x"],
            &["'x"],
            &[],
            "(& 'b () , & 'x () , & 'x Self)",
        ),
        // The generic argument is part of the path: no `T: 'x`.
        (
            parse_quote!(
                pub trait Tr<'x, T> {
                    type G<U>;
                    fn m(&self, a: Rel<&'x Self::G<T>>);
                }
            ),
            "G < T >",
            &["Self :: G < T > : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // The trait of the path is another one, with lifetimes: the where clause says it is one.
        (
            parse_quote!(
                pub trait Tr<'x, 'b, U>
                where
                    Self: ::p::Tr2<'b, U>,
                {
                    fn m(&self, a: Rel<&'x <Self as ::p::Tr2<'b, U>>::B>);
                }
            ),
            "Tr2 < 'b , U > > :: B",
            &[
                "< Self as :: p :: Tr2 < 'b , U > > :: B : 'x",
                "Self : :: p :: Tr2 < 'b , U >",
            ],
            &[],
            &[],
            "(& 'b () , & 'x () , U)",
        ),
        // A projection of a projection.
        (
            parse_quote!(
                pub trait Tr<'x> {
                    type A0: ::p::Tr3;
                    fn m(&self, a: Rel<&'x <Self::A0 as ::p::Tr3>::B>);
                }
            ),
            "Tr3 > :: B",
            &["< Self :: A0 as :: p :: Tr3 > :: B : 'x"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        // Around the reference: `&'x Rel<..>` is the entry.
        (
            parse_quote!(
                pub trait Tr<'x, T> {
                    type A0;
                    fn m(&self, a: &'x Rel<<Self as Tr<'x, T>>::A0>);
                }
            ),
            "& 'x Rel",
            &["< Self as Tr < 'x , T > > :: A0 : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // `Self` is mentioned apart from the projection: `Self: 'x` is required, and recorded.
        (
            parse_quote!(
                pub trait Tr<'x, T> {
                    type A0;
                    fn m(&self, a: Rel<&'x (Self, <Self as Tr<'x, T>>::A0)>);
                }
            ),
            "A0",
            &["< Self as Tr < 'x , T > > :: A0 : 'x"],
            &["'x"],
            &[],
            "(& 'x () , T , & 'x Self)",
        ),
        // The bounds equate the associated type: what it equals is mentioned, and no predicate.
        (
            parse_quote!(
                pub trait Tr<'x, T>
                where
                    Self: Iterator<Item = (Vec<T>, u8)>,
                {
                    fn m(&self, a: Rel<&'x Self::Item>);
                }
            ),
            "Item",
            &["Self : Iterator < Item = (Vec < T > , u8) >"],
            &[],
            &["T"],
            "(& 'x () , T , & 'x T)",
        ),
        (
            parse_quote!(
                pub trait Tr<'x, T>
                where
                    Self: Iterator<Item = (Vec<T>, u8)>,
                {
                    fn m(&self, a: Rel<&'x <Self as Iterator>::Item>);
                }
            ),
            "Item",
            &["Self : Iterator < Item = (Vec < T > , u8) >"],
            &[],
            &["T"],
            "(& 'x () , T , & 'x T)",
        ),
        (
            parse_quote!(
                pub trait Tr<'x>
                where
                    Self: Iterator<Item = u8>,
                {
                    fn m(&self, a: Rel<&'x Self::Item>);
                }
            ),
            "Item",
            &["Self : Iterator < Item = u8 >"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        // It equals a type that names `Self`.
        (
            parse_quote!(
                pub trait Tr<'x>
                where
                    Self: Iterator<Item = Box<Self>>,
                {
                    fn m(&self, a: Rel<&'x Self::Item>);
                }
            ),
            "Item",
            &["Self : Iterator < Item = Box < Self > >"],
            &["'x"],
            &[],
            "(& 'x () , & 'x Self)",
        ),
        // The lifetime of a binder is not a generic of the context: no predicate can be written.
        (
            parse_quote!(
                pub trait Tr<'x> {
                    fn m(&self, a: Rel<&'x for<'z> fn(<Self as ::p::Tr2<'z>>::A, &'z u8)>);
                }
            ),
            "fn",
            &[],
            &["'x"],
            &[],
            "(& 'x () , & 'x Self)",
        ),
        // A supertrait that equates the associated type is not read (a limitation, see above):
        // the predicate, as for the bare path, and the Leaker's crate is E0309 until `T: 'x` is
        // written.
        (
            parse_quote!(
                pub trait Tr<'x, T>: Iterator<Item = (Vec<T>, u8)> {
                    fn m(&self, a: Rel<&'x Self::Item>);
                }
            ),
            "Item",
            &["Self :: Item : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
        // The control: the bounds written are recorded as before.
        (
            parse_quote!(
                pub trait Tr<'a, T> {
                    type A0;
                    fn m<'x>(&'x self, a: Rel<&'x <Self as Tr<'a, T>>::A0>)
                    where
                        Self: 'x,
                        T: 'x,
                        'a: 'x;
                }
            ),
            "A0",
            &["< Self as Tr < 'a , T > > :: A0 : 'x"],
            &["'x"],
            &["T", "'a"],
            "(& 'a () , & 'x () , T , & 'x & 'a () , & 'x T , & 'x Self)",
        ),
    ];
    for case in &items {
        check_outlives_case(case);
    }
}

// ── F35 ──────────────────────────────────────────────────────────────────────

/// F35 (fixed): a GAT whose where clause says `Self: 'b` makes `Self::G<'x>` well-formed only if
/// `Self: 'x`, which F34 stopped recording.
///
/// Trigger: `trait Tr { type G<'b> where Self: 'b; fn m<'x>(&'x self, a: Rel<&'x Self::G<'x>>) ->
/// u8; }`: the signature implies `Self: 'x`, the impl has only `(<__S>::G<'x>): 'x` (E0309).
/// Fix: the Leaker reads the where clauses and bounds of the trait's GATs; a projection that names
/// one adds their outlives relations, with the parameters substituted (the Referrer computes the
/// same). A GAT it cannot see (a supertrait's) adds nothing: write `where Self: 'x`.
#[test]
fn f35_gat_where_clause_of_self_projection_not_recorded() {
    let items: Vec<OutlivesCase> = vec![
        // The trigger.
        (
            parse_quote!(
                pub trait Tr {
                    type G<'b>
                    where
                        Self: 'b;
                    fn m<'x>(&'x self, a: Rel<&'x Self::G<'x>>) -> u8;
                }
            ),
            "G",
            &["Self :: G < 'x > : 'x"],
            &["'x"],
            &[],
            "(& 'x () , & 'x Self)",
        ),
        // Qualified.
        (
            parse_quote!(
                pub trait Tr {
                    type G<'b>
                    where
                        Self: 'b;
                    fn m<'x>(&'x self, a: Rel<&'x <Self as Tr>::G<'x>>) -> u8;
                }
            ),
            "G",
            &["< Self as Tr > :: G < 'x > : 'x"],
            &["'x"],
            &[],
            "(& 'x () , & 'x Self)",
        ),
        // No reference around the projection: no predicate, and the where clause of `G` counts.
        (
            parse_quote!(
                pub trait Tr {
                    type G<'b>
                    where
                        Self: 'b;
                    fn m<'x>(&'x self, a: Rel<Self::G<'x>>) -> u8;
                }
            ),
            "G",
            &[],
            &["'x"],
            &[],
            "(& 'x () , & 'x Self)",
        ),
        // The bound of the parameter of `G` (an inline bound is the same as a where predicate).
        (
            parse_quote!(
                pub trait Tr {
                    type G<'b, U: 'b>;
                    fn m<'x, V>(&self, a: Rel<&'x Self::G<'x, V>>) -> u8;
                }
            ),
            "G",
            &["Self :: G < 'x , V > : 'x"],
            &[],
            &["V"],
            "(& 'x () , V , & 'x V)",
        ),
        // A parameter of the trait, with the where clause of `G`.
        (
            parse_quote!(
                pub trait Tr<T> {
                    type G<'b>
                    where
                        T: 'b,
                        Self: 'b;
                    fn m<'x>(&'x self, a: Rel<&'x Self::G<'x>>) -> u8;
                }
            ),
            "G",
            &["Self :: G < 'x > : 'x"],
            &["'x"],
            &["T"],
            "(& 'x () , T , & 'x T , & 'x Self)",
        ),
        // A lifetime of the trait.
        (
            parse_quote!(
                pub trait Tr<'a> {
                    type G<'b>
                    where
                        'a: 'b,
                        Self: 'b;
                    fn m<'x>(&'x self, a: Rel<&'x Self::G<'x>>) -> u8;
                }
            ),
            "G",
            &["Self :: G < 'x > : 'x"],
            &["'x"],
            &["'a"],
            "(& 'a () , & 'x () , & 'x & 'a () , & 'x Self)",
        ),
        // The arguments of the trait in a qualified path take the place of its parameters.
        (
            parse_quote!(
                pub trait Tr<T, U> {
                    type G<'b>
                    where
                        T: 'b;
                    fn m<'x>(&self, a: Rel<<Self as Tr<U, T>>::G<'x>>) -> u8;
                }
            ),
            "G",
            &[],
            &[],
            &["U"],
            "(& 'x () , T , U , & 'x U)",
        ),
        // A projection of `Self` in the where clause of `G`.
        (
            parse_quote!(
                pub trait Tr {
                    type A;
                    type G<'b>
                    where
                        Self::A: 'b,
                        Self: 'b;
                    fn m<'x>(&'x self, a: Rel<&'x Self::G<'x>>) -> u8;
                }
            ),
            "G",
            &["Self :: A : 'x", "Self :: G < 'x > : 'x"],
            &["'x"],
            &[],
            "(& 'x () , & 'x Self)",
        ),
        // A where clause that is not an outlives brings nothing (the method writes it).
        (
            parse_quote!(
                pub trait Tr {
                    type G<'b>
                    where
                        Self: Clone;
                    fn m<'x>(&self, a: Rel<Self::G<'x>>) -> u8
                    where
                        Self: Clone;
                }
            ),
            "G",
            &["Self : Clone"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        // A generic associated type with no where clause: nothing more than F34 records.
        (
            parse_quote!(
                pub trait Tr {
                    type G<'b>;
                    fn m<'x>(&'x self, a: Rel<&'x Self::G<'x>>) -> u8;
                }
            ),
            "G",
            &["Self :: G < 'x > : 'x"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        // The lifetime argument is not a lifetime of the context: no bound can be written.
        (
            parse_quote!(
                pub trait Tr {
                    type G<'b>
                    where
                        Self: 'b;
                    fn m<'x>(&'x self, a: Rel<&'x Self::G<'static>>) -> u8
                    where
                        Self: 'static;
                }
            ),
            "G",
            &["Self :: G < 'static > : 'x", "Self : 'static"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        // The generic associated type of a supertrait, and of a generic's trait: not seen, so the
        // bound is the one that the method writes.
        (
            parse_quote!(
                pub trait Tr: ::p::Ext {
                    fn m<'x>(&'x self, a: Rel<&'x Self::G<'x>>) -> u8;
                }
            ),
            "G",
            &["Self :: G < 'x > : 'x"],
            &[],
            &[],
            "(& 'x () ,)",
        ),
        (
            parse_quote!(
                pub trait Tr<T: ::p::Ext> {
                    fn m<'x>(&self, a: Rel<&'x T::G<'x>>) -> u8;
                }
            ),
            "G",
            &["T :: G < 'x > : 'x"],
            &[],
            &[],
            "(& 'x () , T)",
        ),
    ];
    for case in &items {
        let (referrer, context) = check_outlives_case(case);
        let item = &case.0;
        // The Referrer finds the entry in the signatures alone, after the Referrer is written as
        // tokens and parsed back (the top-level context carries what the copy needs).
        let tokens = quote!(#referrer);
        let parsed: Referrer = syn::parse2(tokens.clone()).unwrap_or_else(|e| {
            panic!(
                "`{}`: the Referrer `{}` does not parse: {}",
                s(item),
                tokens,
                e
            )
        });
        assert_eq!(parsed, referrer, "`{}`: parsed back", s(item));
        for trait_item in &item.items {
            if let TraitItem::Fn(method) = trait_item {
                let mut sig = method.sig.clone();
                common::visitor(&parsed, context, common::placeholder)
                    .visit_signature_mut(&mut sig);
                assert!(
                    !s(&sig).contains("Rel <"),
                    "`{}`: not replaced in the signature alone: {}",
                    s(item),
                    s(&sig)
                );
            }
        }
    }
}

/// What the closure of `Visitor::with_nested_self()` was called with: the `Self` of the nested
/// item, one line for each call.
type NestedCalls = std::rc::Rc<std::cell::RefCell<Vec<String>>>;

/// A visitor for the copy in the scope `context`, with `with_nested_self()`: each entry becomes
/// `P<ix>`, those that depend on a nested item's own `Self` written for the type `Nested` that the
/// closure returns. The closure's calls are recorded.
fn nested_visitor(referrer: &Referrer, context: ContextId) -> (impl VisitMut + '_, NestedCalls) {
    let calls = NestedCalls::default();
    let log = calls.clone();
    let visitor = common::visitor(referrer, context, common::placeholder).with_nested_self(
        move |requirement| {
            log.borrow_mut().push(match requirement {
                SelfRequirement::Type(ty) => format!("Self = {}", s(ty)),
                SelfRequirement::Bound(path) => format!("Self: {}", s(path)),
                SelfRequirement::Any => "Self any".to_string(),
                _ => unreachable!(),
            });
            Some(parse_quote!(Nested))
        },
    );
    (visitor, calls)
}

fn file_of(items: Vec<Item>) -> File {
    File {
        shebang: None,
        attrs: Vec::new(),
        items,
    }
}

/// Where the nested item is analyzed, and where its copy is: the item is always visited by
/// `enter_generics(<>, |view| view.visit_item(&item))`.
#[derive(Clone, Copy, Debug)]
enum Nest {
    /// The copy is in the body of a method, where an item nested in a scope is.
    EnterGenerics,
    /// The copy is in a `mod`, which declares the items it holds.
    EnterGenericsInMod,
}

const NESTS: [Nest; 2] = [Nest::EnterGenerics, Nest::EnterGenericsInMod];

/// Analyzes `item` nested as `nest` says, rewrites the copy with `nested_visitor()`, and returns
/// the rewritten item and the entries.
fn nested_copy(nest: Nest, item: &Item) -> (Item, Referrer) {
    let (copy, referrer, _) = nested_run(common::std_leaker(), nest, item, false, true);
    (copy, referrer)
}

/// Like `nested_copy()`, and the calls of the closure of `with_nested_self()` too.
fn nested_copy_logged(nest: Nest, item: &Item) -> (Item, Referrer, Vec<String>) {
    nested_run(common::std_leaker(), nest, item, false, true)
}

/// Like `nested_copy()`, but the visitor has no `with_nested_self()`: the entries for the own type
/// of the nested item are left as written.
fn nested_copy_unhooked(nest: Nest, item: &Item) -> (Item, Referrer) {
    let (copy, referrer, _) = nested_run(common::std_leaker(), nest, item, false, false);
    (copy, referrer)
}

/// The copy of `nested_copy()`, analyzed by `leaker`, with the calls of the closure of
/// `with_nested_self()`; with `hooked` false the visitor has none. With `recover` the errors of
/// the Leaker do not fail the copy: the part that conflicts is copied as written. The Referrer is
/// not the one visited, which is finished.
fn nested_run<A: Allow>(
    mut leaker: Leaker<A>,
    nest: Nest,
    item: &Item,
    recover: bool,
    hooked: bool,
) -> (Item, Referrer, Vec<String>) {
    let context = leaker
        .enter_generics(&Generics::default(), |view| view.visit_item(item))
        .0;
    let result = leaker.into_referrer();
    let referrer = if recover {
        result.kept()
    } else {
        result.clean()
    };
    let visited = referrer.clone();
    let (mut visitor, calls): (Box<dyn VisitMut + '_>, NestedCalls) = if hooked {
        let (visitor, calls) = nested_visitor(&visited, context);
        (Box::new(visitor), calls)
    } else {
        let visitor = common::visitor(&visited, context, common::placeholder);
        (Box::new(visitor), NestedCalls::default())
    };
    let copy = match nest {
        Nest::EnterGenericsInMod => {
            let mut file = file_of(vec![parse_quote!(mod w { #item })]);
            visitor.visit_file_mut(&mut file);
            match file.items.remove(0) {
                Item::Mod(ItemMod {
                    content: Some((_, mut items)),
                    ..
                }) => items.remove(0),
                other => panic!("`{}` is no module", s(&other)),
            }
        }
        Nest::EnterGenerics => {
            let mut host: ItemImpl = parse_quote!(impl Host { fn m() { #item } });
            visitor.visit_item_impl_mut(&mut host);
            match host.items.remove(0) {
                ImplItem::Fn(ImplItemFn { mut block, .. }) => match block.stmts.remove(0) {
                    Stmt::Item(item) => item,
                    other => panic!("`{}` is no item", s(&other)),
                },
                other => panic!("`{}` is no method", s(&other)),
            }
        }
    };
    drop(visitor);
    let _ = visited.finish();
    let calls = calls.take();
    (copy, referrer, calls)
}

/// F36 (fixed): an entry that names the own `Self` of an item nested in a scope was recorded, but
/// the Visitor never found it.
///
/// Trigger: `struct S<T> { b: Rel<T>, c: Vec<Rel2<Self>> }` visited by `View::visit_item()` (also
/// enum, union, trait, impl): the copy kept `Rel2<Self>`, unresolvable in the Referrer's crate.
/// Cause: inside a nested item the Visitor skipped every entry that names `Self`, as meant for the
/// outer `Self`.
/// Fix: the Visitor tracks the `Self` the Leaker gave each nested item;
/// `Visitor::with_nested_self()` writes it: its closure gets the item's `SelfRequirement` once and
/// returns the type.
#[test]
fn f36_nested_item_self_entry_not_rewritten() {
    struct Case {
        item: Item,
        /// The `Self` that the nested item has, in the line recorded for the closure.
        nested: &'static str,
        /// The copy, with `P<ix>`: the indices of the entries `Rel < T >` and `Rel2 < Self >`.
        expected: fn(usize, usize) -> Item,
    }
    let cases = vec![
        Case {
            item: parse_quote!(
                struct S<T> {
                    b: Rel<T>,
                    c: Vec<Rel2<Self>>,
                }
            ),
            nested: "Self = S < T >",
            expected: |p, n| {
                parse_quote!(
                    struct S<T> {
                        b: P<#p>,
                        c: Vec<P<#n>>,
                    }
                )
            },
        },
        Case {
            item: parse_quote!(
                enum E<T> {
                    A(Vec<Rel2<Self>>),
                    B { b: Rel<T> },
                }
            ),
            nested: "Self = E < T >",
            expected: |p, n| {
                parse_quote!(
                    enum E<T> {
                        A(Vec<P<#n>>),
                        B { b: P<#p> },
                    }
                )
            },
        },
        Case {
            item: parse_quote!(
                union U<T> {
                    a: ::core::mem::ManuallyDrop<Vec<Rel2<Self>>>,
                    b: ::core::mem::ManuallyDrop<Rel<T>>,
                }
            ),
            nested: "Self = U < T >",
            expected: |p, n| {
                parse_quote!(
                    union U<T> {
                        a: ::core::mem::ManuallyDrop<Vec<P<#n>>>,
                        b: ::core::mem::ManuallyDrop<P<#p>>,
                    }
                )
            },
        },
        Case {
            item: parse_quote!(
                trait Tr<T> {
                    fn f(&self, x: Rel<T>) -> Vec<Rel2<Self>>;
                }
            ),
            nested: "Self: Tr < T >",
            expected: |p, n| {
                parse_quote!(
                    trait Tr<T> {
                        fn f(&self, x: P<#p>) -> Vec<P<#n>>;
                    }
                )
            },
        },
        Case {
            item: parse_quote!(
                impl<T> ::p::W for ::p::S<T> {
                    fn f(x: Rel<T>) -> Vec<Rel2<Self>> {
                        loop {}
                    }
                }
            ),
            nested: "Self = :: p :: S < T >",
            expected: |p, n| {
                parse_quote!(
                    impl<T> ::p::W for ::p::S<T> {
                        fn f(x: P<#p>) -> Vec<P<#n>> {
                            loop {}
                        }
                    }
                )
            },
        },
    ];
    for case in &cases {
        for nest in NESTS {
            // `::p` is allowed: `::p::S<T>`, the self type of the impl, is no entry.
            let (copy, referrer, calls) =
                nested_run(common::p_leaker(), nest, &case.item, false, true);
            let (p, n) = (
                entry_index(&referrer, "Rel < T >"),
                entry_index(&referrer, "Rel2 < Self >"),
            );
            let what = format!("`{}` in {:?}", s(&case.item), nest);
            assert_eq!(s(&copy), s(&(case.expected)(p, n)), "{}", what);
            // The closure is asked for the item that has the entry that names its own `Self`, once.
            assert_eq!(calls, [case.nested], "{}", what);
        }
    }
}

/// F36: without `with_nested_self()`, entries that name the item's own `Self` (`Type`, `Bound`)
/// stay as written; the others are rewritten.
#[test]
fn f36_without_with_nested_self_the_entry_of_the_own_self_is_left() {
    let item: Item = parse_quote!(
        struct S<T> {
            b: Rel<T>,
            c: Vec<Rel2<Self>>,
        }
    );
    let (copy, referrer) = nested_copy_unhooked(Nest::EnterGenerics, &item);
    let p = entry_index(&referrer, "Rel < T >");
    let expected: Item = parse_quote!(
        struct S<T> {
            b: P<#p>,
            c: Vec<Rel2<Self>>,
        }
    );
    assert_eq!(s(&copy), s(&expected));
    // The same with a trait, whose `Self` is the implementor (`Bound`).
    let tr: Item = parse_quote!(
        trait Tr<T> {
            fn f(&self, x: Rel<T>) -> Vec<Rel2<Self>>;
        }
    );
    let (copy, referrer) = nested_copy_unhooked(Nest::EnterGenerics, &tr);
    let p = entry_index(&referrer, "Rel < T >");
    let expected: Item = parse_quote!(
        trait Tr<T> {
            fn f(&self, x: P<#p>) -> Vec<Rel2<Self>>;
        }
    );
    assert_eq!(s(&copy), s(&expected));
}

/// F36: a closure that returns `None` leaves that item's entries as written. It is asked once for
/// each item that has such an entry.
#[test]
fn f36_a_closure_that_returns_none_leaves_the_entry_and_is_asked_once_for_each_item() {
    let outer: ItemMod = parse_quote!(
        mod a {
            struct S<T> {
                a: Rel<T>,
                b: Rel2<Self>,
                c: Vec<Rel2<Self>>,
            }
            struct Plain<T>(Rel<T>);
        }
    );
    let mut leaker = common::std_leaker();
    let (context, ()) = leaker.enter_generics(&Generics::default(), |view| {
        for item in &outer.content.as_ref().unwrap().1 {
            view.visit_item(item);
        }
    });
    let referrer = leaker.into_referrer().clean();
    let mut file = file_of(vec![Item::Mod(outer.clone())]);
    let asked = std::cell::Cell::new(0);
    common::visitor(&referrer, context, common::placeholder)
        .with_nested_self(|_| {
            asked.set(asked.get() + 1);
            None
        })
        .visit_file_mut(&mut file);
    // `S` has two entries for its own `Self` (both `Rel2<Self>`: one entry), `Plain` has none.
    assert_eq!(asked.get(), 1);
    let p = entry_index(&referrer, "Rel < T >");
    let expected: File = parse_quote!(
        mod a {
            struct S<T> {
                a: P<#p>,
                b: Rel2<Self>,
                c: Vec<Rel2<Self>>,
            }
            struct Plain<T>(P<#p>);
        }
    );
    assert_eq!(s(&file), s(&expected));
}

/// The index of the entry `Rel2 < Self >` whose `Self` is the type `self_ty`.
fn rel2_of(referrer: &Referrer, self_ty: &str) -> usize {
    let found: Vec<usize> = (0..referrer.iter().count())
        .filter(|&ix| {
            s(&common::types(referrer).nth(ix).unwrap()) == "Rel2 < Self >"
                && matches!(common::entry(referrer, ix).self_ty.as_ref(),
                    Some(SelfRequirement::Type(ty)) if s(ty) == self_ty)
        })
        .collect();
    assert_eq!(found.len(), 1, "the entries of `Self` = {}", self_ty);
    found[0]
}

/// F36: the nested item's `Self` hides the outer one: two entries. An item the Leaker did not
/// analyze keeps `Rel2<Self>`.
#[test]
fn f36_the_own_self_hides_the_one_around() {
    let nested: Item = parse_quote!(
        struct V {
            c: Vec<Rel2<Self>>,
        }
    );
    let mut leaker = common::std_leaker();
    let (_, context) = leaker.enter_generics(&Generics::default(), |view| {
        view.enter_impl(&Generics::default(), &parse_quote!(::p::W), None, |view| {
            view.visit_type(&parse_quote!(Rel2<Self>));
            view.visit_item(&nested);
        })
        .0
    });
    let referrer = leaker.into_referrer().clean();
    // `Rel2<Self>` of the impl (`Self` = `::p::W`) and of `V` (`Self` = `V`): two entries.
    let (outer, inner) = (rel2_of(&referrer, ":: p :: W"), rel2_of(&referrer, "V"));
    let mut copy: ItemImpl = parse_quote!(
        impl ::p::W {
            fn f(x: Rel2<Self>) {
                struct V {
                    c: Vec<Rel2<Self>>,
                }
                struct Other {
                    c: Vec<Rel2<Self>>,
                }
            }
        }
    );
    let (mut visitor, calls) = nested_visitor(&referrer, context);
    visitor.visit_item_impl_mut(&mut copy);
    let expected: ItemImpl = parse_quote!(
        impl ::p::W {
            fn f(x: P<#outer>) {
                struct V {
                    c: Vec<P<#inner>>,
                }
                struct Other {
                    c: Vec<Rel2<Self>>,
                }
            }
        }
    );
    assert_eq!(s(&copy), s(&expected));
    assert_eq!(calls.take(), ["Self = V"]);
}

/// F36: an entry whose context names the nested item's `Self` through a bound (`Rel<T>` with `T:
/// ::p::Tr<Self>`), `Self: 'a` or a GAT is written by the closure. In a struct, enum or union the
/// first is for any type, and the copy passes its own `Self` (F37).
#[test]
fn f36_a_bound_or_an_outlives_that_names_the_own_self() {
    // The item, the copy, and how many times the closure is asked: not for the struct whose bound
    // names `Self`, where the entry is for any type.
    let cases: Vec<(Item, &str, usize)> = vec![
        (
            parse_quote!(
                struct S<T: ::p::Tr<Self>> {
                    b: Rel<T>,
                }
            ),
            "struct S<T: ::p::Tr<Self>> { b: P<0usize>, }",
            0,
        ),
        (
            parse_quote!(
                trait Tr<T: ::p::Tr<Self>> {
                    fn f(&self, x: Rel<T>);
                }
            ),
            "trait Tr<T: ::p::Tr<Self>> { fn f(&self, x: P<0usize>); }",
            1,
        ),
        (
            parse_quote!(
                struct S<'a, T: 'a> {
                    b: &'a Rel<T>,
                    c: &'a Vec<Rel2<Self>>,
                }
            ),
            "struct S<'a, T: 'a> { b: &'a P<0usize>, c: &'a Vec<P<1usize>>, }",
            1,
        ),
        (
            parse_quote!(
                trait Tr<'a, T> {
                    type G<'b>
                    where
                        Self: 'b;
                    fn f(&self, x: &'a Rel<T>, y: Self::G<'a>) -> Vec<Rel2<Self::G<'a>>>;
                }
            ),
            "trait Tr<'a, T> { type G<'b> where Self: 'b; fn f(&self, x: &'a P<0usize>, y: Self::G<'a>) -> Vec<P<1usize>>; }",
            1,
        ),
    ];
    for (item, expected, asked) in cases {
        let (copy, _, calls) = nested_copy_logged(Nest::EnterGenerics, &item);
        let expected: Item = syn::parse_str(expected).unwrap();
        assert_eq!(s(&copy), s(&expected));
        assert_eq!(calls.len(), asked, "`{}`", s(&item));
    }
}

/// Analyzes `item` nested in a scope (`enter_generics(<>, |view| view.visit_item(item))`), and
/// returns the Referrer of the Leaker.
fn nested_analysis(item: &Item) -> Referrer {
    let mut leaker = common::std_leaker();
    leaker.enter_generics(&Generics::default(), |view| view.visit_item(item));
    leaker.into_referrer()
}

/// Asserts that `result`, the analysis of `item`, has the entry `ty` for any type
/// (`SelfRequirement::Any`) with an impl for `__S`, and that the serialized Referrer keeps it.
/// Returns the entry's index and the impl.
fn assert_any_entry(item: &Item, result: &Referrer, ty: &str) -> (usize, common::Impl) {
    let what = format!("`{}`", s(item));
    let referrer = assert_accepted_as(&what, result.clone().finished());
    let ix = common::types(&referrer)
        .position(|t| s(t) == ty)
        .unwrap_or_else(|| panic!("{}: no entry {}", what, ty));
    let is_any = |referrer: &Referrer| {
        matches!(
            common::entry(referrer, ix).self_ty.as_ref(),
            Some(SelfRequirement::Any)
        )
    };
    assert!(is_any(&referrer), "{}", what);
    let r = impl_of(result, ix);
    assert_eq!(r.self_ty, parse_quote!(__S), "{}", what);
    // The serialized form keeps it.
    let again: Referrer = parse2(quote!(#referrer)).unwrap();
    assert_eq!(again, referrer, "{}", what);
    assert!(is_any(&again), "{}", what);
    (ix, r)
}

/// The items of F37 that are supported: a struct, enum or union with a generic whose bound names
/// its `Self` (`S<T: AsRef<Self>>`), and a field that uses the generic in a type that does not name
/// `Self`.
fn f37_supported() -> Vec<(Item, &'static str)> {
    vec![
        (
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>> {
                    b: Rel<T>,
                }
            ),
            "Rel < T >",
        ),
        (
            parse_quote!(
                pub struct S<T>(Rel<T>)
                where
                    T: ::core::convert::AsRef<(Self, u8)>;
            ),
            "Rel < T >",
        ),
        (
            parse_quote!(
                pub union U<T: ::core::marker::Copy + ::core::convert::AsRef<Self>> {
                    a: ::core::mem::ManuallyDrop<Rel<T>>,
                }
            ),
            "Rel < T >",
        ),
        // The report of the property test.
        (
            parse_quote!(
                pub enum E0_1<'a, T: ::core::marker::Send + 'a, const V: usize = 3>
                where
                    T: ::core::convert::AsRef<
                        ::std::collections::BTreeMap<(Self, Self), self::Rl<'a>>,
                    >,
                {
                    V0(&'a super::base::B2<T, ::core::result::Result<u32, u16>>),
                    V1,
                }
            ),
            "super :: base :: B2 < T , :: core :: result :: Result < u32 , u16 > >",
        ),
    ]
}

/// The items of F37 whose entry names `Self` too: accepted since F42.
fn f37_rejected() -> Vec<(Item, &'static str)> {
    vec![
        (
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>> {
                    b: Rel2<Self, T>,
                }
            ),
            "Rel2 < Self , T >",
        ),
        (
            parse_quote!(
                pub enum E<T: ::core::convert::AsRef<Self>> {
                    A(Rel<Self>),
                    B(T),
                }
            ),
            "Rel < Self >",
        ),
        (
            parse_quote!(
                pub struct S<T>(Vec<Rel2<Self>>, T)
                where
                    T: ::core::convert::AsRef<(Self, u8)>;
            ),
            "Rel2 < Self >",
        ),
    ]
}

/// F37 (fixed): a nested struct, enum or union whose generic has a bound that names its `Self`, and
/// a field that uses the generic.
///
/// Trigger: `struct S<T: AsRef<Self>> { b: Rel<T> }` (or `where T: AsRef<(Self, u8)>`) visited by
/// `View::visit_item()`: the impl for the Leaker's `S<T>` needs the bound for that type, which the
/// copy lacks (E0277).
/// Fix: the entry is for any type that the bound holds for (`SelfRequirement::Any`): `impl<T:
/// AsRef<__S>, __S: ?Sized> Repeater<(T,), KEY> for __S { type Type = Rel<T>; }`; the copy passes
/// its own `Self`.
#[test]
fn f37_nested_type_with_a_bound_that_names_its_own_self_is_supported() {
    for (item, ty) in &f37_supported() {
        let what = format!("`{}`", s(item));
        // The entry is for any type that the bound holds for. Its impl is for a type parameter
        // with no bound of its own (`Self` is a struct, an enum or a union), and the parameter
        // replaces `Self` in the bound. It is `Sized` where a bound needs it (`(Self, u8)`), else
        // `?Sized`: see `f37_the_impl_is_sized_only_where_the_bounds_need_it`.
        let (_, r) = assert_any_entry(item, &nested_analysis(item), ty);
        let last = r.generics.params.last().unwrap();
        let needs_sized = s(item).contains("(Self");
        let expected: GenericParam = if needs_sized {
            parse_quote!(__S)
        } else {
            parse_quote!(__S: ?::core::marker::Sized)
        };
        assert_eq!(last, &expected, "{}", what);
        let generics = s(&r.generics);
        assert!(!generics.contains("Self"), "{}: {}", what, generics);
        assert!(generics.contains("__S"), "{}: {}", what, generics);
        assert_eq!(s(&r.ty), *ty, "{}", what);
    }
}

/// F37: the impl for any type declares `__S: ?Sized` unless a bound needs `Sized`. With `Sized`,
/// the copy of a struct whose last field is the entry is E0275 on rustc 1.56 to 1.66.
///
/// `?Sized` is used where every `__S` in the bounds is a whole argument of a std trait or type with
/// a `?Sized` parameter (`AsRef<__S>`, `Box<__S>`) or is behind a pointer. Limitation: any other
/// use keeps `Sized`, so before rustc 1.70 the entry in a last field is E0275; the ways out are
/// another field, `where Self: Sized`, or an absolute path.
#[test]
fn f37_the_impl_is_sized_only_where_the_bounds_need_it() {
    // Every `Self` in the bounds is a whole argument of a trait or type with a `?Sized` parameter,
    // or behind a reference or a pointer.
    let unsized_ok: Vec<Item> = vec![
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Self>> {
                a: u8,
                b: Rel<T>,
            }
        ),
        parse_quote!(
            pub struct S<T: AsRef<Self>> {
                a: u8,
                b: Rel<T>,
            }
        ),
        parse_quote!(
            pub struct S<T>(u8, Rel<T>)
            where
                T: ::core::convert::AsMut<Self>;
        ),
        parse_quote!(
            pub struct S<T: ::core::borrow::Borrow<Self> + ::core::borrow::BorrowMut<Self>>(
                u8,
                Rel<T>,
            );
        ),
        parse_quote!(
            pub struct S<T: PartialEq<Self> + ::core::cmp::PartialOrd<Self>>(u8, Rel<T>);
        ),
        parse_quote!(
            pub enum S<T: ::core::convert::AsRef<Box<Self>>> {
                A(u8),
                B(Rel<T>),
            }
        ),
        parse_quote!(
            pub enum S<T: ::core::convert::AsRef<::std::rc::Rc<Self>>> {
                A(u8),
                B(Rel<T>),
            }
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<::std::sync::Arc<Self>>>(u8, Rel<T>);
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<::core::marker::PhantomData<Self>>>(u8, Rel<T>);
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<*const Self> + ::core::convert::AsRef<*mut Self>>(
                u8,
                Rel<T>,
            );
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<&'static Self>>(u8, Rel<T>);
        ),
        // The bound of another generic, and a predicate on `Self` that is not `Sized`.
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Self>, U: ::core::borrow::Borrow<Self>>(
                u8,
                Rel<T>,
                U,
            )
            where
                Self: 'static;
        ),
        parse_quote!(
            pub union S<T: ::core::marker::Copy + ::core::convert::AsRef<Self>> {
                a: ::core::mem::ManuallyDrop<Rel<T>>,
                b: u8,
            }
        ),
    ];
    // Some use of `Self` may need `Sized`: it stays.
    let sized: Vec<Item> = vec![
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<(Self, u8)>> {
                a: u8,
                b: Rel<T>,
            }
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<(u8, Self)>> {
                a: u8,
                b: Rel<T>,
            }
        ),
        parse_quote!(
            pub struct S<T>(u8, Rel<T>)
            where
                T: ::core::convert::AsRef<Vec<Self>>;
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Option<Self>>>(u8, Rel<T>);
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<[Self]>>(u8, Rel<T>);
        ),
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<[Self; 2]>>(u8, Rel<T>);
        ),
        parse_quote!(
            pub struct S<T: ::core::iter::Iterator<Item = Self>>(u8, Rel<T>);
        ),
        parse_quote!(
            pub struct S<T: ::core::ops::Fn(Self)>(u8, Rel<T>);
        ),
        // A trait of the user: its parameter is `Sized`.
        parse_quote!(
            pub struct S<T: ::p::Tr<Self>>(u8, Rel<T>);
        ),
        // A trait of std whose parameter is `Sized`.
        parse_quote!(
            pub struct S<T: ::core::convert::From<Self>>(u8, Rel<T>);
        ),
        // A bound that needs `Sized` next to one that does not.
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Self> + ::core::convert::AsRef<(Self, u8)>>(
                u8,
                Rel<T>,
            );
        ),
        // `Self` is `Sized` by a predicate.
        parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Self>>(u8, Rel<T>)
            where
                Self: ::core::marker::Sized;
        ),
    ];
    let unsized_param: GenericParam = parse_quote!(__S: ?::core::marker::Sized);
    let sized_param: GenericParam = parse_quote!(__S);
    for (items, expected, what) in [
        (&unsized_ok, &unsized_param, "?Sized"),
        (&sized, &sized_param, "Sized"),
    ] {
        for item in items {
            let (_, r) = assert_any_entry(item, &nested_analysis(item), "Rel < T >");
            assert_eq!(
                r.generics.params.last().unwrap(),
                expected,
                "{} expected, `{}`: {}",
                what,
                s(item),
                s(&r.generics)
            );
        }
    }
    // The impl as a whole.
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>> {
            a: u8,
            b: Rel<T>,
        }
    );
    let result = nested_analysis(&item);
    result.clone().clean();
    let imp = repeater_impl_item(&result, 0, 7);
    let key = key_of(&result, 7, 0);
    let expected: ItemImpl = parse_quote! {
        impl<T: ::core::convert::AsRef<__S>, __S: ?::core::marker::Sized>
            crate::Repeater<(T,), #key> for __S
        {
            type Type = Rel<T>;
        }
    };
    assert_eq!(imp, expected);
}

/// F37: the Visitor finds the entry in the nested item's copy, and writes the path with the copy's
/// own `Self` as the implementor.
#[test]
fn f37_the_copy_passes_its_own_type() {
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>, U> {
            b: Rel<T>,
            c: Wrap<U>,
            d: Pair<Rel, U>,
        }
    );
    // In every nest: `Rel<T>` depends on the `Self` of `S`, the others do not, and all are found.
    for nest in NESTS {
        let (copy, referrer, calls) = nested_copy_logged(nest, &item);
        // The entry for any type needs no closure.
        assert!(calls.is_empty(), "{:?}: {:?}", nest, calls);
        let (b, c, d) = (
            entry_index(&referrer, "Rel < T >"),
            entry_index(&referrer, "Wrap < U >"),
            entry_index(&referrer, "Pair < Rel , U >"),
        );
        let expected: Item = parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Self>, U> {
                b: P<#b>,
                c: P<#c>,
                d: P<#d>,
            }
        );
        assert_eq!(s(&copy), s(&expected), "{:?}", nest);
    }
    // The entry is for any type: the visitor writes the path through the Repeater with `Self`.
    let mut leaker = common::std_leaker();
    let (context, ()) = leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
    let referrer = leaker.into_referrer().clean();
    let copy = macro_copy(&referrer, context, &item, 7);
    let text = common::compact(&copy.items[0]);
    // `Rel<T>` needs `Self` through the bound of `T`: the host of its call is `Self`. `Wrap<U>`
    // does not: its host is `()`.
    let field = |name: &str, entry: usize, host: Type, args: proc_macro2::TokenStream| {
        let call = common::entry_path(
            &parse_quote!(Repeater),
            7,
            common::entry_id_at(&referrer, entry),
            &host,
            args,
        );
        format!("{}:{}", name, common::compact(&call))
    };
    let b = field("b", 0, parse_quote!(Self), quote!(T,));
    assert!(text.contains(&b), "{} in {}", b, text);
    let c = entry_index(&referrer, "Wrap < U >");
    let c = field("c", c, parse_quote!(()), quote!(U,));
    assert!(text.contains(&c), "{} in {}", c, text);
}

/// F37: a default that names `Self` (`U = Rel2<Self, T>` with `T: AsRef<Self>`) is no entry:
/// neither the copy nor the original can write `Self` in a default (E0735), so rustc reports it. A
/// default that does not use the generic (`U = Rel`) is accepted, its entries need no `Self`.
#[test]
fn f37_a_default_that_names_self_with_a_bound_that_names_it_is_left_to_rustc() {
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>, U = Rel2<Self, T>>(pub T, pub U);
    );
    let result = nested_analysis(&item);
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    let referrer = result.clean();
    assert!(
        !common::type_texts(&referrer).contains(&"Rel2 < Self , T >".to_string()),
        "{:?}",
        common::type_texts(&referrer)
    );
    // The default does not use the generic: nothing depends on the `Self` of the bound.
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>, U = Rel>(pub T, pub Wrap<U>);
    );
    let referrer = assert_accepted(&item, nested_analysis(&item).finished());
    assert_eq!(referrer.iter().count(), 2);
    assert!((0..2).all(|ix| common::entry(&referrer, ix).self_ty.is_none()),);
}

/// F37: an entry whose type names `Self` too (`Rel2<Self, T>` with `T: AsRef<Self>`) is for any
/// type, and what it needs of `Self` is not known (F42). It is no error; the way out of F38 is an
/// absolute path. As the item itself (`intern_*`) it is accepted.
#[test]
fn f37_a_type_that_names_self_with_a_bound_that_names_it_is_an_entry_for_any_type() {
    for (item, ty) in &f37_rejected() {
        let result = nested_analysis(item);
        assert!(result.errors().is_empty(), "`{}`", s(item));
        let referrer = result.clean();
        let any: Vec<String> = referrer
            .iter()
            .filter(|(_, _, context)| matches!(context.self_ty, Some(SelfRequirement::Any)))
            .map(|(_, ty, _)| s(ty))
            .collect();
        assert!(
            any.iter().any(|entry| entry == ty),
            "`{}`: {:?}",
            s(item),
            any
        );
    }
    // As the item itself, `Self` is written as the Leaker's type, and the Repeater's impl has the
    // bound for it: accepted, with the entry, whose impl is for that type.
    for (item, _) in f37_rejected().iter().chain(&f37_supported()) {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, item);
        let referrer = assert_accepted(item, leaker.into_referrer().finished());
        assert!(referrer.iter().count() > 0, "`{}`", s(item));
        for ix in 0..referrer.iter().count() {
            assert!(
                !matches!(
                    common::entry(&referrer, ix).self_ty.as_ref(),
                    Some(SelfRequirement::Any)
                ),
                "`{}`: the item itself has the Leaker's type for `Self`",
                s(item)
            );
        }
    }
}

// ── F38 ──────────────────────────────────────────────────────────────────────

/// F38 (fixed): an absolute type that names the own `Self` of a nested struct, enum or union was an
/// optional entry, so the copy replaced it with the Leaker's `Self`.
///
/// Trigger: `struct Node { next: ::std::boxed::Box<Self> }` visited by `View::visit_item()`: the
/// copy wrote the Leaker's `Node` for `Self`, so it was not recursive.
/// Fix: such a type is no entry, also where the graph would find it cheaper than its parts: it is
/// copied as written. Its parts that must be leaked still are entries (`Rel<T>` in `::c::Rel2<Self,
/// Rel<T>>`), and so are relative types that name `Self` and a reference with a lifetime.
#[test]
fn f38_an_absolute_type_that_names_the_own_self_is_copied_as_written() {
    // The item, its entries, and the copy (`P<ix>` for an entry), or `None` if it is the item.
    let cases: Vec<(Item, &[&str], Option<&str>)> = vec![
        // The report: a recursive type through a box.
        (
            parse_quote!(
                pub struct Node {
                    next: ::std::boxed::Box<Self>,
                }
            ),
            &[],
            None,
        ),
        // `::c::W<T>` does not name `Self`: an optional entry, as before.
        (
            parse_quote!(
                pub struct Node<T> {
                    a: ::c::W<T>,
                    b: ::c::Rel2<Self, T>,
                    c: Vec<::c::Rel2<Self, T>>,
                }
            ),
            &["::c::W<T>"],
            Some(
                "pub struct Node < T > { a : P < 0usize > , b : :: c :: Rel2 < Self , T > , c : Vec < \
                 :: c :: Rel2 < Self , T > > , }",
            ),
        ),
        // The same with a bound that names `Self`, and without it: no entry.
        (
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>> {
                    b: ::c::Rel2<Self, T>,
                }
            ),
            &[],
            None,
        ),
        (
            parse_quote!(
                pub struct S<T> {
                    b: ::c::Rel2<Self, T>,
                }
            ),
            &[],
            None,
        ),
        // The entries that do not name `Self` are as before: `Rel<T>` is required, and `::c::W<T>`
        // is optional; with the bound, both are for any type that it holds for (`Any`), and the
        // copy passes its own.
        (
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>> {
                    a: ::c::Rel2<Self, T>,
                    b: Rel<T>,
                    c: ::c::W<T>,
                }
            ),
            &["Rel<T>", "::c::W<T>"],
            Some(
                "pub struct S < T : :: core :: convert :: AsRef < Self > > { a : :: c :: Rel2 < Self \
                 , T > , b : P < 0usize > , c : P < 1usize > , }",
            ),
        ),
        (
            parse_quote!(
                pub struct S<T> {
                    a: ::c::Rel2<Self, T>,
                    b: Rel<T>,
                    c: ::c::W<T>,
                }
            ),
            &["Rel<T>", "::c::W<T>"],
            Some(
                "pub struct S < T > { a : :: c :: Rel2 < Self , T > , b : P < 0usize > , c : P < \
                 1usize > , }",
            ),
        ),
        // A part that must be leaked is an entry, in the type that is copied as written.
        (
            parse_quote!(
                pub struct S<T> {
                    b: ::c::Rel2<Self, Rel<T>>,
                }
            ),
            &["Rel<T>"],
            Some("pub struct S < T > { b : :: c :: Rel2 < Self , P < 0usize > > , }"),
        ),
        // The parts are the entries, not the whole type with the `Self` of the Leaker, even where
        // one entry for the whole would save one: in the optional ones and in the required ones.
        (
            parse_quote!(
                pub struct S {
                    f: ::c::Both<::d::X, ::d::Y, Self>,
                }
            ),
            &["::d::X", "::d::Y"],
            Some("pub struct S { f : :: c :: Both < P < 0usize > , P < 1usize > , Self > , }"),
        ),
        (
            parse_quote!(
                pub struct S {
                    f: ::c::Both<Rel<u8>, Rel3<u8>, Self>,
                }
            ),
            &["Rel<u8>", "Rel3<u8>"],
            Some("pub struct S { f : :: c :: Both < P < 0usize > , P < 1usize > , Self > , }"),
        ),
        // A reference with a lifetime is leaked whole with what it holds, so it is the entry, and
        // `Self` in it is the type that the macro writes.
        (
            parse_quote!(
                pub struct S {
                    f: &'static ::c::Both<Rel<u8>, Rel3<u8>, Self>,
                }
            ),
            &["&'static::c::Both<Rel<u8>,Rel3<u8>,Self>"],
            Some("pub struct S { f : P < 0usize > , }"),
        ),
        // An enum and a union.
        (
            parse_quote!(
                pub enum E<T> {
                    A(::c::W<Self>),
                    B(::c::W<T>),
                }
            ),
            &["::c::W<T>"],
            Some("pub enum E < T > { A (:: c :: W < Self >) , B (P < 0usize >) , }"),
        ),
        (
            parse_quote!(
                pub union U<T> {
                    a: ::core::mem::ManuallyDrop<::c::W<Self>>,
                    b: ::core::mem::ManuallyDrop<::c::W<T>>,
                }
            ),
            &["::c::W<T>"],
            Some(
                "pub union U < T > { a : :: core :: mem :: ManuallyDrop < :: c :: W < Self > > , b : \
                 :: core :: mem :: ManuallyDrop < P < 0usize > > , }",
            ),
        ),
        // The ways out that F37 suggests for the relative types that name `Self` and a bound that
        // names it: the absolute path is accepted, and copied as written.
        (
            parse_quote!(
                pub enum E<T: ::core::convert::AsRef<Self>> {
                    A(::c::Rel<Self>),
                    B(T),
                }
            ),
            &[],
            None,
        ),
        (
            parse_quote!(
                pub struct S<T>(Vec<::c::Rel2<Self>>, T)
                where
                    T: ::core::convert::AsRef<(Self, u8)>;
            ),
            &[],
            None,
        ),
    ];
    for (item, entries, expected) in &cases {
        for nest in NESTS {
            let what = format!("`{}` in {:?}", s(item), nest);
            let (copy, referrer, calls) = nested_copy_logged(nest, item);
            assert_eq!(entries_text(&referrer), *entries, "{}", what);
            // With no entry, the closure of `with_nested_self()` is not asked.
            if entries.is_empty() {
                assert!(calls.is_empty(), "{}: {:?}", what, calls);
            }
            assert_eq!(
                s(&copy),
                expected.map_or_else(|| s(item), String::from),
                "{}",
                what
            );
        }
    }
}

/// F38, the controls: types that must be leaked and name the own `Self` are entries, written by
/// `with_nested_self()`. The item analyzed as itself, a nested trait and a nested impl keep their
/// optional entries that name `Self`.
#[test]
fn f38_the_relative_types_and_the_other_items_are_unchanged() {
    // Relative types that name `Self` are entries: the copy holds what the macro writes. The
    // absolute one beside them is not.
    let item: Item = parse_quote!(
        pub struct S<T> {
            a: Rel<Self>,
            b: inner::W<Self>,
            c: crate::W<Self>,
            d: ::c::W<Self>,
            e: ::c::W<(Self, Rel2<Self>)>,
        }
    );
    for nest in NESTS {
        let what = format!("{:?}", nest);
        let (copy, referrer, calls) = nested_copy_logged(nest, &item);
        assert_eq!(calls, ["Self = S < T >"], "{}", what);
        assert_eq!(
            entries_text(&referrer),
            [
                "Rel<Self>",
                "Rel2<Self>",
                "crate::W<Self>",
                "inner::W<Self>"
            ],
            "{}",
            what
        );
        for ix in 0..referrer.iter().count() {
            assert!(
                matches!(
                    common::entry(&referrer, ix).self_ty.as_ref(),
                    Some(SelfRequirement::Type(_))
                ),
                "{}",
                what
            );
        }
        let (a, b, c, rel2) = (
            entry_index(&referrer, "Rel < Self >"),
            entry_index(&referrer, "inner :: W < Self >"),
            entry_index(&referrer, "crate :: W < Self >"),
            entry_index(&referrer, "Rel2 < Self >"),
        );
        let expected: Item = parse_quote!(
            pub struct S<T> {
                a: P<#a>,
                b: P<#b>,
                c: P<#c>,
                d: ::c::W<Self>,
                e: ::c::W<(Self, P<#rel2>)>,
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
    }

    // The item analyzed as itself: `Self` is the Leaker's type, which the impl of a `pub` struct
    // writes (`SelfRequirement::Public`), so the optional entry that names it is as before.
    let node: ItemStruct = parse_quote!(
        pub struct Node {
            next: ::std::boxed::Box<Self>,
        }
    );
    let mut leaker = common::std_leaker();
    leaker.intern_struct(&node);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(entries_text(&referrer), ["::std::boxed::Box<Self>"]);
    assert!(matches!(
        common::entry(&referrer, 0).self_ty.as_ref(),
        Some(SelfRequirement::Public(_))
    ));

    // A nested trait: `Self` is the implementor, for which the macro writes a type: the optional
    // entry stays an entry, and the copy replaces it.
    let tr: Item = parse_quote!(
        pub trait Tr {
            fn f(&self) -> ::c::W<Self>;
        }
    );
    for nest in NESTS {
        let (copy, referrer, calls) = nested_copy_logged(nest, &tr);
        assert_eq!(calls, ["Self: Tr"], "{:?}", nest);
        assert_eq!(entries_text(&referrer), ["::c::W<Self>"], "{:?}", nest);
        assert!(
            matches!(
                common::entry(&referrer, 0).self_ty.as_ref(),
                Some(SelfRequirement::Bound(_))
            ),
            "{:?}",
            nest
        );
        let expected: Item = parse_quote!(
            pub trait Tr {
                fn f(&self) -> P<0usize>;
            }
        );
        assert_eq!(s(&copy), s(&expected), "{:?}", nest);
    }

    // A nested impl: `Self` is the self type as written, the same in the copy; the entry stays an
    // entry.
    let imp: Item = parse_quote!(
        impl<T> ::p::W for ::p::S<T> {
            fn f() -> ::c::W<Self> {
                loop {}
            }
        }
    );
    for nest in NESTS {
        let (copy, referrer, calls) = nested_copy_logged(nest, &imp);
        assert_eq!(calls, ["Self = :: p :: S < T >"], "{:?}", nest);
        let ix = entry_index(&referrer, ":: c :: W < Self >");
        assert!(
            matches!(
                common::entry(&referrer, ix).self_ty.as_ref(),
                Some(SelfRequirement::Type(_))
            ),
            "{:?}",
            nest
        );
        assert!(!s(&copy).contains("W < Self >"), "{:?}", nest);
    }
}

// ── F39 ──────────────────────────────────────────────────────────────────────

/// F39 (fixed): the default of a nested trait's parameter, with an entry that needs the trait's
/// `Self`, was left as written by the Visitor.
///
/// Trigger: `trait Tr<T: AsRef<Self>, U = Rel<T>> { fn f(&self, u: U); }` visited by
/// `View::visit_item()`: the copy kept `Rel<T>`; the same type in a method was replaced.
/// Cause: the Leaker analyzed the default with the trait's own `Self`, the Visitor looked it up
/// without.
/// Fix: a default that does not name `Self` is analyzed alone, as for a trait the macro entered
/// (F65). One that names `Self` (`U = Rel<Self>`) is an entry for `Self: Tr<T, U>`, written by
/// `with_nested_self()`.
#[test]
fn f39_the_default_of_a_nested_trait_that_needs_its_self_is_written_through_the_host() {
    let item: Item = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel<T>> {
            fn f(&self, u: U);
        }
    );
    // The default does not name `Self`, only the bound of `T` does: it is analyzed alone, as the
    // default of a trait that the macro entered (F65), so its entry is for any type that the bound
    // holds for, with no `Self` requirement.
    for nest in NESTS {
        let what = format!("{:?}", nest);
        let (copy, referrer, calls) = nested_copy_logged(nest, &item);
        // A plain entry: no closure.
        assert!(calls.is_empty(), "{}: {:?}", what, calls);
        assert_eq!(referrer.iter().count(), 1, "{}", what);
        assert_eq!(entries_of(&referrer, "Rel < T >"), [(0, false)], "{}", what);
        assert!(
            common::needs_self(&referrer, common::entry_id_at(&referrer, 0)),
            "{}",
            what
        );
        assert!(common::entry(&referrer, 0).self_ty.is_none(), "{}", what);
        assert_eq!(
            context_text(&referrer, 0),
            "< T : :: core :: convert :: AsRef < Self > >",
            "{}",
            what
        );
        let expected: Item = parse_quote!(
            pub trait Tr<T: ::core::convert::AsRef<Self>, U = P<0usize>> {
                fn f(&self, u: U);
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
    }

    // As a macro writes it. The Repeater's arguments of the entry do not include `U`: the default
    // can name them.
    let mut leaker = common::std_leaker();
    let (context, ()) = leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
    let referrer = leaker.into_referrer().clean();
    let file = macro_copy(&referrer, context, &item, 7);
    // The default needs `Self` through the bound of `T`: the host of the call is `Self`.
    let call = common::entry_path(
        &parse_quote!(Repeater),
        7,
        common::entry_id_at(&referrer, 0),
        &parse_quote!(Self),
        quote!(T,),
    );
    let expected: Item = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = #call> {
            fn f(&self, u: U);
        }
    );
    assert_eq!(common::compact(&file.items[0]), common::compact(&expected));
    let args =
        common::repeater_args(common::entry(&referrer, 0), common::identity(), None).unwrap();
    assert_eq!(s(&args), "(T ,)");

    // A default that names `Self` (`Rhs = Self`) cannot be analyzed alone: its entry is for the
    // implementors, `Self: Tr<T, U>`, which the Visitor writes through the host. The arguments of
    // the Repeater include the defaulted parameter, which a declaration cannot name in its own
    // default (E0128): the macro passes a type for it that the host implements the trait for.
    let named: Item = parse_quote!(
        pub trait Tr<T, U = Rel<Self>> {
            fn f(&self, u: U);
        }
    );
    for nest in NESTS {
        let what = format!("{:?}", nest);
        let (copy, referrer, calls) = nested_copy_logged(nest, &named);
        assert_eq!(calls, ["Self: Tr < T , U >"], "{}", what);
        assert_eq!(referrer.iter().count(), 1, "{}", what);
        match common::entry(&referrer, 0).self_ty.as_ref() {
            Some(SelfRequirement::Bound(path)) => {
                assert_eq!(s(path), "Tr < T , U >", "{}", what)
            }
            other => panic!("{}: {:?}", what, other),
        }
        let expected: Item = parse_quote!(
            pub trait Tr<T, U = P<0usize>> {
                fn f(&self, u: U);
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
        // Without the closure the default is left as written: it needs the trait's `Self`.
        let (copy, _) = nested_copy_unhooked(nest, &named);
        assert_eq!(s(&copy), s(&named), "{}", what);
    }

    // Without the closure, the default that does not name `Self` is still written (no closure is
    // asked for it above), and the same type in a method is an entry of the trait's `Self`, which
    // is left as written.
    let method: Item = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>> {
            fn f(&self, u: Rel<T>);
        }
    );
    for nest in NESTS {
        let (copy, _) = nested_copy_unhooked(nest, &method);
        assert_eq!(s(&copy), s(&method), "{:?}", nest);
    }
}

/// F39, the controls: a nested trait whose default does not need its `Self` is replaced as before,
/// and so is a method that does. Nothing in a trait is for any type.
#[test]
fn f39_the_other_traits_are_unchanged() {
    // The item, and its copy with `P` for each entry.
    let cases: Vec<(Item, Item)> = vec![
        (
            parse_quote!(
                pub trait Tr<T, U = Rel<T>> {
                    fn f(&self, u: U);
                }
            ),
            parse_quote!(
                pub trait Tr<T, U = P<0usize>> {
                    fn f(&self, u: U);
                }
            ),
        ),
        (
            parse_quote!(
                pub trait Tr<T: Clone, U = Rel<T>> {
                    fn f(&self, u: U);
                }
            ),
            parse_quote!(
                pub trait Tr<T: Clone, U = P<0usize>> {
                    fn f(&self, u: U);
                }
            ),
        ),
        // The bound names `Self`, and the default does not use the generic.
        (
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel> {
                    fn f(&self, t: T, u: U);
                }
            ),
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>, U = P<0usize>> {
                    fn f(&self, t: T, u: U);
                }
            ),
        ),
        // The same entry in a method: written for the trait's `Self`.
        (
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>> {
                    fn f(&self, u: Rel<T>);
                }
            ),
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>> {
                    fn f(&self, u: P<0usize>);
                }
            ),
        ),
        // An associated type and a constant keep the `Self` of the trait.
        (
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>> {
                    type A = Rel<T>;
                    const C: Rel2<T>;
                }
            ),
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>> {
                    type A = P<0usize>;
                    const C: P<1usize>;
                }
            ),
        ),
    ];
    for (item, expected) in &cases {
        for nest in NESTS {
            let what = format!("{:?} `{}`", nest, s(item));
            let (copy, referrer) = nested_copy(nest, item);
            assert_eq!(s(&copy), s(expected), "{}", what);
            for ix in 0..referrer.iter().count() {
                assert!(
                    !matches!(
                        common::entry(&referrer, ix).self_ty.as_ref(),
                        Some(SelfRequirement::Any)
                    ),
                    "{}",
                    what
                );
            }
        }
    }
}

/// How a trait analyzed as the item itself is analyzed.
#[derive(Clone, Copy, Debug)]
enum Root {
    /// `intern_trait()`.
    InternTrait,
    /// `enter_trait()` and a walk of the item, as a macro that enters the scope itself does.
    EnterTrait,
    /// `enter_trait()` and `view.visit_item(&item)`: the item is visited again, as a nested item.
    EnterTraitItem,
    /// A scope of a view inside `enter_generics()` (a nested `enter_trait()`) and a walk of the
    /// item.
    NestedEnterTrait,
    /// `enter_generics()` and `view.visit_item()`: the trait is nested in a scope (not in `ROOTS`).
    Nested,
}

const ROOTS: [Root; 4] = [
    Root::InternTrait,
    Root::EnterTrait,
    Root::EnterTraitItem,
    Root::NestedEnterTrait,
];

fn root_analysis(root: Root, item: &ItemTrait) -> (Referrer, ContextId) {
    let mut leaker = common::std_leaker();
    let context = match root {
        Root::InternTrait => leaker.intern_trait(item),
        Root::EnterTrait => {
            leaker
                .enter_trait(&item.ident, &item.generics, |view| {
                    syn::visit::visit_item_trait(view, item)
                })
                .0
        }
        Root::EnterTraitItem => {
            let nested = Item::Trait(item.clone());
            leaker
                .enter_trait(&item.ident, &item.generics, |view| view.visit_item(&nested))
                .0
        }
        Root::NestedEnterTrait => {
            leaker
                .enter_generics(&Generics::default(), |view| {
                    view.enter_trait(&item.ident, &item.generics, |view| {
                        syn::visit::visit_item_trait(view, item)
                    })
                    .0
                })
                .1
        }
        Root::Nested => {
            let item = Item::Trait(item.clone());
            leaker
                .enter_generics(&Generics::default(), |view| view.visit_item(&item))
                .0
        }
    };
    (leaker.into_referrer().clean(), context)
}

/// The entries of `referrer` of the type `ty`, with what `Self` means in their context.
fn entries_of(referrer: &Referrer, ty: &str) -> Vec<(usize, bool)> {
    (0..referrer.iter().count())
        .filter(|&ix| s(common::types(referrer).nth(ix).unwrap()) == ty)
        .map(|ix| (ix, common::entry(referrer, ix).self_ty.is_some()))
        .collect()
}

/// F39: the default of a trait analyzed as the item (`intern_trait()`, `enter_trait()`) and copied
/// with `with_self(host)` is analyzed alone, and the Visitor looks it up the same way, also when
/// another entry (`Rel2<Self>`) gives the scope a `Self`. It is recorded once: the walk must not
/// analyze it again (`View::enter_trait()` then `visit_item()` gave a second entry and impl).
#[test]
fn f39_the_default_of_the_trait_itself_is_looked_up_without_self() {
    let host: Type = parse_quote!(Host);
    let item: ItemTrait = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel<T>> {
            fn f(&self, u: U) -> Rel2<Self>;
        }
    );
    for root in ROOTS {
        let what = format!("{:?}", root);
        let (referrer, context) = root_analysis(root, &item);
        // The entry analyzed alone has no `Self`; its generics have the bound.
        let alone: Vec<usize> = entries_of(&referrer, "Rel < T >")
            .into_iter()
            .filter(|(_, has_self)| !has_self)
            .map(|(ix, _)| ix)
            .collect();
        assert_eq!(alone.len(), 1, "{}", what);
        let (default, rel2) = (alone[0], entry_index(&referrer, "Rel2 < Self >"));
        // Each is recorded once.
        assert_eq!(referrer.iter().count(), 2, "{}", what);
        assert_eq!(
            context_text(&referrer, default),
            "< T : :: core :: convert :: AsRef < Self > >",
            "{}",
            what
        );
        let mut copy = item.clone();
        common::visitor(&referrer, context, common::placeholder)
            .with_self(host.clone())
            .visit_item_trait_mut(&mut copy);
        let expected: ItemTrait = parse_quote!(
            pub trait Tr<T: ::core::convert::AsRef<Host>, U = P<#default>> {
                fn f(&self, u: U) -> P<#rel2>;
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
    }

    // Only the default: the scope has no `Self`. It is recorded once: the entry analyzed alone
    // (no `Self`, and the generics before `U`) is the only one.
    let item: ItemTrait = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel<T>> {
            fn f(&self, u: U);
        }
    );
    for root in ROOTS {
        let what = format!("{:?}", root);
        let (referrer, context) = root_analysis(root, &item);
        assert_eq!(referrer.iter().count(), 1, "{}", what);
        assert_eq!(entries_of(&referrer, "Rel < T >"), [(0, false)], "{}", what);
        assert_eq!(
            context_text(&referrer, 0),
            "< T : :: core :: convert :: AsRef < Self > >",
            "{}",
            what
        );
        let mut copy = item.clone();
        common::visitor(&referrer, context, common::placeholder)
            .with_self(host.clone())
            .visit_item_trait_mut(&mut copy);
        let expected: ItemTrait = parse_quote!(
            pub trait Tr<T: ::core::convert::AsRef<Host>, U = P<0usize>> {
                fn f(&self, u: U);
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
    }

    // The same type in the default and in a method: the method's entry is for the trait's `Self`,
    // the default's is not.
    let item: ItemTrait = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel<T>> {
            fn f(&self, u: Rel<T>);
        }
    );
    for root in ROOTS {
        let what = format!("{:?}", root);
        let (referrer, context) = root_analysis(root, &item);
        let entries = entries_of(&referrer, "Rel < T >");
        assert_eq!(referrer.iter().count(), 2, "{}: {:?}", what, entries);
        let default = entries.iter().find(|(_, has_self)| !has_self).unwrap().0;
        let method = entries.iter().find(|(_, has_self)| *has_self).unwrap().0;
        let mut copy = item.clone();
        common::visitor(&referrer, context, common::placeholder)
            .with_self(host.clone())
            .visit_item_trait_mut(&mut copy);
        let expected: ItemTrait = parse_quote!(
            pub trait Tr<T: ::core::convert::AsRef<Host>, U = P<#default>> {
                fn f(&self, u: P<#method>);
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
    }

    // A default whose type does not depend on `Self`: one entry for the scope and the walk.
    let item: ItemTrait = parse_quote!(
        pub trait Tr<T, U = Rel<T>> {
            fn f(&self, u: U);
        }
    );
    for root in ROOTS {
        let (referrer, _) = root_analysis(root, &item);
        assert_eq!(referrer.iter().count(), 1, "{:?}", root);
    }

    // A trait nested in the scope that is not the one it was entered for is analyzed in full: its
    // default is another type, and an entry of its own.
    let item: ItemTrait = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel<T>> {
            fn f(&self, u: U);
        }
    );
    let other: Item = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel2<T>> {
            fn f(&self, u: U);
        }
    );
    let mut leaker = common::std_leaker();
    leaker.enter_trait(&item.ident, &item.generics, |view| view.visit_item(&other));
    let referrer = leaker.into_referrer().clean();
    assert_eq!(referrer.iter().count(), 2);
    let rel = entries_of(&referrer, "Rel < T >");
    assert!(matches!(rel[..], [(_, false)]), "{:?}", rel);
    let rel2 = entries_of(&referrer, "Rel2 < T >");
    assert!(matches!(rel2[..], [(_, false)]), "{:?}", rel2);
}

/// F39, the contrast: the same default in a struct has an entry without `Self` and without the
/// bound that names it (E0735), nested or analyzed as itself (F159), whereas a trait's keeps the
/// bound (F65).
#[test]
fn f39_a_nested_struct_has_no_self_in_the_entry_of_the_default() {
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>, U = Rel<T>>(pub T, pub U);
    );
    let referrer = assert_accepted(&item, nested_analysis(&item).finished());
    assert_eq!(entries_of(&referrer, "Rel < T >"), [(0, false)],);
    // The bound that names `Self` is not in the context.
    assert_eq!(context_text(&referrer, 0), "< T >");
    // The item itself: its default is analyzed alone, with the generics before it, and the same.
    let (_, referrer) = analyze_in(common::std_leaker(), &item).unwrap();
    assert_eq!(entries_of(&referrer, "Rel < T >"), [(0, false)]);
    assert_eq!(context_text(&referrer, 0), "< T >");
}

// ── F40 ──────────────────────────────────────────────────────────────────────

/// A Leaker that reads values and bodies (`check_values`, `check_bodies`), as F40's downstream
/// crate has it: primitive types and the standard prelude are allowed.
fn values_leaker() -> Leaker<impl Allow> {
    let mut leaker = Leaker::with_rule(common::std_config());
    leaker.check_values = true;
    leaker.check_bodies = true;
    leaker
}

/// Analyzes the trait `source` with `check_values`, and returns its Referrer and its context.
fn f40_referrer(source: &str) -> (ItemTrait, Referrer, ContextId) {
    let item: ItemTrait = parse_str(source).unwrap_or_else(|e| panic!("{}: {}", source, e));
    let mut leaker = values_leaker();
    let context = leaker.intern_trait(&item);
    (item, leaker.into_referrer(), context)
}

/// Analyzes the trait `source` with `check_values`, and returns its Referrer and its context.
fn f40_trait(source: &str) -> (ItemTrait, Referrer, ContextId) {
    let (item, result, context) = f40_referrer(source);
    let referrer = assert_accepted_as(source, result.finished());
    (item, referrer, context)
}

/// The copy of `item` in the scope `context`, with the `ix`-th entry replaced by `P<ix>`.
fn f40_copy(referrer: &Referrer, context: ContextId, item: &ItemTrait) -> String {
    rewrite(referrer, context, Item::Trait(item.clone()))
}

/// The messages and the notes of the errors that `check_values` gives to the trait `source`.
fn f40_errors(source: &str) -> Vec<(String, String)> {
    let errors = crate::downstream_findings::value_errors(source);
    assert!(!errors.is_empty(), "`{}` is accepted", source);
    errors
        .into_iter()
        .map(|(message, note, _)| (message, note))
        .collect()
}

/// F40 (fixed): a type in a value is an entry when the Leaker reads the values.
///
/// Trigger: `trait Tr { const N: usize = ::core::mem::size_of::<inner::Local>(); }`: `inner::Local`
/// was no entry, so the copy kept a path that does not resolve in the Referrer's crate (E0433);
/// with `check_values` every relative path was rejected, a type too.
/// Fix: with `check_values` (and `check_bodies` for a body), a type in a type position of a value
/// is analyzed like any type of the item, with the generics and `Self` in scope. A path that is no
/// type is still rejected. Without `check_values` a value is not read.
#[test]
fn f40_a_type_in_the_default_of_an_associated_const_is_carried() {
    let source = "trait Tr { const N: usize = ::core::mem::size_of::<inner::Local>(); }";
    let item: ItemTrait = parse_str(source).unwrap();

    // Not read without `check_values`: no entry, no error, as before.
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&item);
    assert!(leaker.into_referrer().clean().is_empty());

    // Read with it: the type is an entry.
    let (item, result, context) = f40_referrer(source);
    let referrer = assert_accepted_as(source, result.clone().finished());
    assert_eq!(common::type_texts(&referrer), ["inner :: Local"]);
    assert_eq!(context_text(&referrer, 0), "");
    assert!(common::entry(&referrer, 0).self_ty.is_none());
    // The Visitor replaces it where it stands in the default.
    let expected: ItemTrait = parse_quote!(
        trait Tr {
            const N: usize = ::core::mem::size_of::<P<0usize>>();
        }
    );
    assert_eq!(f40_copy(&referrer, context, &item), s(&expected));

    // The Repeater's impl is written like the one of an entry of a signature.
    assert_eq!(s(&impl_of(&result, 0).ty), "inner :: Local");

    // A type is replaced, a path that is not a type is still rejected.
    assert_eq!(
        f40_errors("trait Tr { const N: usize = inner::X; }"),
        [(
            "`inner::X` is a path in a value, and a Repeater carries types only".to_string(),
            "it is in the default value of `N`, which the copy writes as it is".to_string()
        )]
    );
}

/// F40: the default body of a method, and the body of an impl's method, are read the same way, in
/// the method's generics.
#[test]
fn f40_a_type_in_a_default_body_is_carried_in_the_generics_of_the_method() {
    let source = "trait Tr<T: ::core::default::Default> {
        fn f<U: ::core::default::Default>(&self) -> usize {
            let a: inner::Local = ::core::unimplemented!();
            let b: inner::Wrap<U> = ::core::unimplemented!();
            let c: inner::Wrap<T> = ::core::unimplemented!();
            let d: inner::Wrap<Self> = ::core::unimplemented!();
            ::core::mem::size_of::<inner::Wrap<U>>()
        }
    }";
    let (item, referrer, context) = f40_trait(source);
    let generics = |ty: &str| context_text(&referrer, entry_index(&referrer, ty));
    // The context of an entry is the generics it uses, and their bounds, as in a signature.
    assert_eq!(generics("inner :: Local"), "");
    assert_eq!(
        generics("inner :: Wrap < U >"),
        "< U : :: core :: default :: Default >"
    );
    assert_eq!(
        generics("inner :: Wrap < T >"),
        "< T : :: core :: default :: Default >"
    );
    // `Self` is the implementor of the trait.
    let with_self = entry_index(&referrer, "inner :: Wrap < Self >");
    assert!(matches!(
        common::entry(&referrer, with_self).self_ty.as_ref(),
        Some(SelfRequirement::Bound(_))
    ));
    assert_eq!(referrer.iter().count(), 4);
    // Every one is replaced where it stands. (`inner::Wrap<U>` twice, by one entry.)
    let ix = |ty: &str| entry_index(&referrer, ty);
    let expected: ItemTrait = parse_str(
        &"trait Tr<T: ::core::default::Default> {
            fn f<U: ::core::default::Default>(&self) -> usize {
                let a: @0 = ::core::unimplemented!();
                let b: @1 = ::core::unimplemented!();
                let c: @2 = ::core::unimplemented!();
                let d: @3 = ::core::unimplemented!();
                ::core::mem::size_of::<@1>()
            }
        }"
        .replace("@0", &format!("P<{}usize>", ix("inner :: Local")))
        .replace("@1", &format!("P<{}usize>", ix("inner :: Wrap < U >")))
        .replace("@2", &format!("P<{}usize>", ix("inner :: Wrap < T >")))
        .replace("@3", &format!("P<{}usize>", ix("inner :: Wrap < Self >"))),
    )
    .unwrap();
    assert_eq!(f40_copy(&referrer, context, &item), s(&expected));

    // The same in an impl: the body of a method, the value of a const, the generics of the impl.
    let item: ItemImpl = parse_quote! {
        impl<T: ::core::default::Default> ::p::Tr<T> for ::p::S<T> {
            const N: usize = ::core::mem::size_of::<inner::Local>();
            fn f(&self) -> usize {
                let w: inner::Wrap<T> = ::core::unimplemented!();
                ::core::mem::size_of::<inner::Wrap<Self>>()
            }
        }
    };
    let mut leaker = values_leaker();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    // The contexts are numbered in the order they are met. The self type `::p::S<T>` is no entry.
    let entries: Vec<String> = common::type_texts(&referrer);
    assert_eq!(
        entries,
        [
            "inner :: Local",
            "inner :: Wrap < T >",
            "inner :: Wrap < Self >"
        ]
    );
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_impl_mut(&mut copy);
    let expected: ItemImpl = parse_quote! {
        impl<T: ::core::default::Default> ::p::Tr<T> for ::p::S<T> {
            const N: usize = ::core::mem::size_of::<P<0usize>>();
            fn f(&self) -> usize {
                let w: P<1usize> = ::core::unimplemented!();
                ::core::mem::size_of::<P<2usize>>()
            }
        }
    };
    assert_eq!(s(&copy), s(&expected));
}

/// F40: every type position that the Visitor walks in a value is read and replaced (cast, `let`,
/// closure, path arguments, method call, struct literal, pattern, qualified path, block, branch,
/// array length).
#[test]
fn f40_every_type_position_of_a_value_is_replaced() {
    // The body, the entries in order of the `@k`, and the body the copy must have.
    let table: &[(&str, &[&str], &str)] = &[
        ("let _ = p as inner::C;", &["inner :: C"], "let _ = p as @0;"),
        (
            "let _: inner::A = ::core::unimplemented!();",
            &["inner :: A"],
            "let _: @0 = ::core::unimplemented!();",
        ),
        (
            "let c = |a: inner::A, b: u8| -> inner::B { ::core::unimplemented!() }; let _ = c;",
            &["inner :: A", "inner :: B"],
            "let c = |a: @0, b: u8| -> @1 { ::core::unimplemented!() }; let _ = c;",
        ),
        (
            "let _ = ::core::mem::size_of::<inner::Local>();",
            &["inner :: Local"],
            "let _ = ::core::mem::size_of::<@0>();",
        ),
        (
            "let _ = Vec::<Local>::new();",
            &["Local"],
            "let _ = Vec::<@0>::new();",
        ),
        (
            "let _ = ::core::iter::empty().collect::<Vec<inner::A>>();",
            &["inner :: A"],
            "let _ = ::core::iter::empty().collect::<Vec<@0>>();",
        ),
        (
            "let _ = <inner::A>::new(); let _ = <inner::B as ::core::default::Default>::default();",
            &["inner :: A", "inner :: B"],
            "let _ = <@0>::new(); let _ = <@1 as ::core::default::Default>::default();",
        ),
        (
            "let _ = <u8 as ::p::Tr<inner::A>>::f();",
            &["inner :: A"],
            "let _ = <u8 as ::p::Tr<@0>>::f();",
        ),
        (
            "let y = ::core::unimplemented!(); let _ = ::p::S::<inner::A> { x: 1 }; let ::p::S::<inner::B> { x } = y;",
            &["inner :: A", "inner :: B"],
            "let y = ::core::unimplemented!(); let _ = ::p::S::<@0> { x: 1 }; let ::p::S::<@1> { x } = y;",
        ),
        (
            "let _: ::core::option::Option<(inner::A, &inner::B)> = ::core::unimplemented!();",
            &["inner :: A", "inner :: B"],
            "let _: ::core::option::Option<(@0, &@1)> = ::core::unimplemented!();",
        ),
        (
            "let _: [inner::A; 2] = ::core::unimplemented!();",
            &["inner :: A"],
            "let _: [@0; 2] = ::core::unimplemented!();",
        ),
        (
            "let _ = [0u8; ::core::mem::size_of::<inner::A>()];",
            &["inner :: A"],
            "let _ = [0u8; ::core::mem::size_of::<@0>()];",
        ),
        (
            "if p > 0 { let _: inner::A = ::core::unimplemented!(); } else { match p { 0 => { let _ = p as inner::B; } _ => {} } }",
            &["inner :: A", "inner :: B"],
            "if p > 0 { let _: @0 = ::core::unimplemented!(); } else { match p { 0 => { let _ = p as @1; } _ => {} } }",
        ),
        (
            "let _: Box<dyn inner::Tr> = ::core::unimplemented!();",
            &["dyn inner :: Tr"],
            "let _: Box<@0> = ::core::unimplemented!();",
        ),
    ];
    for (body, entries, copy) in table {
        let source = format!("trait Tr<T> {{ fn f<U>(&self, p: u8) {{ {} }} }}", body);
        let (item, referrer, context) = f40_trait(&source);
        let found: Vec<String> = common::type_texts(&referrer);
        let mut sorted = found.clone();
        sorted.sort();
        let mut wanted: Vec<String> = entries.iter().map(|e| e.to_string()).collect();
        wanted.sort();
        assert_eq!(sorted, wanted, "{}", body);
        let mut text = copy.to_string();
        for (k, ty) in entries.iter().enumerate() {
            text = text.replace(
                &format!("@{}", k),
                &format!("P<{}usize>", entry_index(&referrer, ty)),
            );
        }
        let expected: ItemTrait = parse_str(&format!(
            "trait Tr<T> {{ fn f<U>(&self, p: u8) {{ {} }} }}",
            text
        ))
        .unwrap();
        assert_eq!(
            f40_copy(&referrer, context, &item),
            s(&expected),
            "{}",
            body
        );
    }
}

/// F40: an absolute type in a value is an entry as in a signature: required if it holds a relative
/// type, else optional (no entry when the rule allows its crate).
#[test]
fn f40_an_absolute_type_of_a_value_is_an_optional_entry() {
    let source =
        "trait Tr { fn f(&self) { let _: ::p::Wrap<inner::Local> = ::core::unimplemented!(); } }";
    let (item, result, context) = f40_referrer(source);
    let referrer = result.clean();
    assert_eq!(
        common::type_texts(&referrer),
        [":: p :: Wrap < inner :: Local >"]
    );
    let expected: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self) {
                let _: P<0usize> = ::core::unimplemented!();
            }
        }
    );
    assert_eq!(f40_copy(&referrer, context, &item), s(&expected));
    // One with no relative type in it is an optional entry.
    let source = "trait Tr { fn f(&self) { let _: ::p::Wrap<()> = ::core::unimplemented!(); } }";
    let (item, result, context) = f40_referrer(source);
    let referrer = result.clean();
    assert_eq!(common::type_texts(&referrer), [":: p :: Wrap < () >"]);
    assert_eq!(f40_copy(&referrer, context, &item), s(&expected));
    // With the crate allowed by the rule of the Leaker it is no entry: the copy writes it as it is.
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude().external_crates());
    leaker.check_values = true;
    leaker.check_bodies = true;
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().clean();
    assert!(referrer.is_empty());
    assert_eq!(f40_copy(&referrer, context, &item), s(&item));
}

/// F40, the nested trait: the `Self` of a trait nested in a scope is its own, and an entry of a
/// value that names it is written by `with_nested_self()`.
#[test]
fn f40_a_nested_trait_writes_the_entry_that_names_its_self() {
    let item: Item = parse_quote!(
        pub trait Tr {
            const N: usize = ::core::mem::size_of::<inner::Local>();
            fn f(&self) -> usize {
                let w: inner::Wrap<Self> = ::core::unimplemented!();
                ::core::mem::size_of::<inner::Local>()
            }
        }
    );
    for nest in NESTS {
        let (copy, referrer, calls) = nested_run(values_leaker(), nest, &item, false, true);
        assert_eq!(calls, ["Self: Tr"], "{:?}", nest);
        let local = entry_index(&referrer, "inner :: Local");
        let wrap = entry_index(&referrer, "inner :: Wrap < Self >");
        let expected: Item = parse_str(
            &"pub trait Tr {
                const N: usize = ::core::mem::size_of::<P<@0>>();
                fn f(&self) -> usize {
                    let w: P<@1> = ::core::unimplemented!();
                    ::core::mem::size_of::<P<@0>>()
                }
            }"
            .replace("@0", &format!("{}usize", local))
            .replace("@1", &format!("{}usize", wrap)),
        )
        .unwrap();
        assert_eq!(s(&copy), s(&expected), "{:?}", nest);
    }
}

/// F40, the controls: a path that is no type, a type that names what the value declares, a type
/// with `_`, macro tokens and an item nested in a body are not leaked whole. `Self` in a trait's
/// body is the implementor; in a function nested in a scope it has no meaning.
#[test]
fn f40_what_is_not_a_type_position_stays_rejected() {
    let rejected = |path: &str| {
        // The trait of a qualified path is a trait path.
        let what = if path.ends_with("Tr") {
            "a trait path"
        } else {
            "a path in a value"
        };
        format!(
            "`{}` is {}, and a Repeater carries types only",
            plain(path),
            what
        )
    };
    let value = "it is in the default body of `f`, which the copy writes as it is";
    // Not a type: a function, an associated function, a struct literal, a variant, a constant,
    // the trait of a qualified path.
    for (body, path) in [
        ("let _ = inner::f();", "inner :: f"),
        ("let _ = Local::new();", "Local :: new"),
        ("let _ = Local { a: 1 };", "Local"),
        ("let _ = inner::E::V;", "inner :: E :: V"),
        ("let _ = inner::X + 1;", "inner :: X"),
        ("let _ = <u8 as inner::Tr>::f();", "inner :: Tr"),
        (
            "let _ = Wrap2::<inner::A>::new();",
            "Wrap2 :: < inner :: A > :: new",
        ),
    ] {
        let source = format!("trait Tr {{ fn f(&self) {{ {} }} }}", body);
        assert_eq!(
            f40_errors(&source),
            [(rejected(path), value.to_string())],
            "{}",
            body
        );
    }
    // A type that names something the value declares is read, not leaked: the relative path in
    // it is rejected, and the note says why. Without one it is fine, and leaks nothing.
    let declared = format!(
        "{}; the type names `Loc`, which the value declares, so it is not leaked",
        value
    );
    assert_eq!(
        f40_errors("trait Tr { fn f(&self) { struct Loc; let _: ::p::Pair<Loc, inner::A> = ::core::unimplemented!(); } }"),
        [(rejected("inner :: A"), declared.clone())]
    );
    assert_eq!(
        f40_errors("trait Tr { fn f(&self) { use ::p::Loc; let _: ::p::Pair<Loc, inner::A> = ::core::unimplemented!(); } }"),
        [(rejected("inner :: A"), declared)]
    );
    assert_eq!(
        f40_errors("trait Tr { fn f(&self) { let _ = for<'a> |x: &'a inner::A| x; } }"),
        [(
            rejected("inner :: A"),
            format!(
                "{}; the type names `'a`, which the value declares, so it is not leaked",
                value
            )
        )]
    );
    for body in [
        "struct Loc; let _: Loc = ::core::unimplemented!();",
        "struct Loc; let _: ::p::Pair<Loc, u8> = ::core::unimplemented!();",
        "fn id<V>(v: V) -> V { let w: V = v; w } let _ = id(1);",
        "struct Loc<'a>(&'a u8); let _: Loc<'_> = ::core::unimplemented!();",
    ] {
        let source = format!("trait Tr {{ fn f(&self) {{ {} }} }}", body);
        let (_, referrer, _) = f40_trait(&source);
        assert!(referrer.is_empty(), "{}", body);
    }
    // The tokens of a macro are not walked by the Visitor.
    assert_eq!(
        f40_errors("trait Tr { fn f(&self) { ::core::assert_eq!(::core::mem::size_of::<inner::A>(), 4); } }"),
        [(rejected("inner :: A"), value.to_string())]
    );
    // The types of an item that the body declares are the item's, not the body's.
    assert_eq!(
        f40_errors("trait Tr { fn f(&self) { fn g<V>() { let _: inner::Wrap<V> = ::core::unimplemented!(); } } }"),
        [(rejected("inner :: Wrap < V >"), value.to_string())]
    );
    assert_eq!(
        f40_errors("trait Tr { fn f(&self) { struct L(inner::A); } }"),
        [(rejected("inner :: A"), value.to_string())]
    );
    // `_` is inferred where it is written, so no impl of the Repeater can hold it.
    let (_, referrer, _) = f40_trait(
        "trait Tr { fn f(&self, p: u8) { let _: Vec<_> = ::core::unimplemented!(); let _: ::p::Wrap<_> = ::core::unimplemented!(); let _ = p as _; } }",
    );
    assert!(referrer.is_empty());
    let (_, referrer, _) = f40_trait(
        "trait Tr { fn f(&self) { let _: ::p::Wrap<inner::A, _> = ::core::unimplemented!(); } }",
    );
    assert_eq!(common::type_texts(&referrer), ["inner :: A"]);
    let errors =
        f40_errors("trait Tr { fn f(&self) { let _: Rel<_> = ::core::unimplemented!(); } }");
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].0,
        "`Rel<_>` cannot be leaked because of `_`, which rustc infers only where it is written"
    );
    assert_eq!(errors[0].1, "it cannot be leaked as a whole because of `_`");
    // A lifetime that is elided: the type that has it is not leaked whole, as in a signature.
    let errors =
        f40_errors("trait Tr { fn f(&self) { let _: Rel<'_> = ::core::unimplemented!(); } }");
    assert_eq!(
        errors[0].0,
        "`Rel<'_>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"
    );
    let (_, referrer, _) =
        f40_trait("trait Tr { fn f(&self) { let _: &inner::A = ::core::unimplemented!(); } }");
    assert_eq!(common::type_texts(&referrer), ["inner :: A"]);
    // `Self` in a trait's body is the implementor, as in a signature.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self) {
                let _: inner::A<Self> = ::core::unimplemented!();
            }
        }
    );
    let mut leaker = values_leaker();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    assert!(result.finish().is_ok());
    // Without a trait: `Self` has no meaning in a function nested in a scope.
    let item: Item = parse_quote!(
        pub fn f() {
            let _: inner::A<Self> = ::core::unimplemented!();
        }
    );
    let mut leaker = values_leaker();
    leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
    let result = leaker.into_referrer();
    // No error: rustc tells the `Self`, and the type around it is written as written.
    assert!(result.errors().is_empty(), "{}", messages(result.errors()));
    assert!(result.clean().is_empty());
}

/// F40: a type of a body that names a lifetime of the method is an entry: the body is no input of
/// the signature (no E0195).
#[test]
fn f40_a_lifetime_of_the_method_in_a_type_of_its_body() {
    let source = "trait Tr {
        fn f<'a>(&self, x: &'a u8) -> &'a u8 {
            let w: inner::Lt<'a> = ::core::unimplemented!();
            let r: &'a inner::A = ::core::unimplemented!();
            x
        }
    }";
    let (item, referrer, context) = f40_trait(source);
    assert_eq!(referrer.iter().count(), 2);
    let (lt, a) = (
        entry_index(&referrer, "inner :: Lt < 'a >"),
        entry_index(&referrer, "inner :: A"),
    );
    // `'a` is a lifetime of the method: the entry is for it.
    assert_eq!(context_text(&referrer, lt), "< 'a >");
    assert_eq!(context_text(&referrer, a), "");
    let expected: ItemTrait = parse_str(
        &"trait Tr {
            fn f<'a>(&self, x: &'a u8) -> &'a u8 {
                let w: P<@0> = ::core::unimplemented!();
                let r: &'a P<@1> = ::core::unimplemented!();
                x
            }
        }"
        .replace("@0", &format!("{}usize", lt))
        .replace("@1", &format!("{}usize", a)),
    )
    .unwrap();
    assert_eq!(f40_copy(&referrer, context, &item), s(&expected));
}

/// F40: a function that a scope visits (`enter_generics()`, `View::visit_item()`) has its body read
/// too.
#[test]
fn f40_a_function_visited_through_a_scope() {
    let item: Item = parse_quote! {
        fn f<T: ::core::default::Default>() -> usize {
            let x: inner::Wrap<T> = ::core::unimplemented!();
            ::core::mem::size_of::<inner::Local>()
        }
    };
    let mut leaker = values_leaker();
    let (context, ()) = leaker.enter_generics(&parse_quote!(<>), |view| view.visit_item(&item));
    let referrer = leaker.into_referrer().clean();
    let mut found: Vec<String> = common::type_texts(&referrer);
    found.sort();
    assert_eq!(found, ["inner :: Local", "inner :: Wrap < T >"]);
    let wrap = entry_index(&referrer, "inner :: Wrap < T >");
    let local = entry_index(&referrer, "inner :: Local");
    let expected: Item = parse_str(
        &"fn f<T: ::core::default::Default>() -> usize {
            let x: P<@0> = ::core::unimplemented!();
            ::core::mem::size_of::<P<@1>>()
        }"
        .replace("@0", &format!("{}usize", wrap))
        .replace("@1", &format!("{}usize", local)),
    )
    .unwrap();
    // The copy is the function of a body, nested in the scope: its generics are its own.
    assert_eq!(rewrite(&referrer, context, item), s(&expected));
}

// ── F41 ──────────────────────────────────────────────────────────────────────

/// The items of F41, with the item's name and the generics of the default entry's context: a nested
/// struct, enum or union whose default (`U = Wrap<T>`) uses a generic with a bound that names
/// `Self`. The context lacks the bounds that name `Self`.
fn f41_items() -> Vec<(Item, &'static str)> {
    vec![
        (
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>, U = Wrap<T>>(pub T, pub U);
            ),
            "< T >",
        ),
        (
            parse_quote!(
                pub struct S<T: Clone + ::core::convert::AsRef<Self>, U = Wrap<T>>(pub T, pub U);
            ),
            "< T : Clone >",
        ),
        // The bound is a where predicate, and names `Self` among other types.
        (
            parse_quote!(
                pub struct S<T, U = Wrap<T>>(pub T, pub U)
                where
                    T: Clone + ::core::convert::AsRef<(Self, u8)>;
            ),
            "< T : Clone >",
        ),
        (
            parse_quote!(
                pub enum E<T: Clone + ::core::convert::AsRef<Self>, U = Wrap<T>> {
                    A(T),
                    B(U),
                }
            ),
            "< T : Clone >",
        ),
        (
            parse_quote!(
                pub union Un<T: Copy + ::core::convert::AsRef<Self>, U: Copy = Wrap<T>> {
                    a: ::core::mem::ManuallyDrop<T>,
                    b: ::core::mem::ManuallyDrop<U>,
                }
            ),
            "< T : Copy >",
        ),
        // A lifetime, and `Self: 'a`, which is not in the context either.
        (
            parse_quote!(
                pub struct S<'a, T: ::core::convert::AsRef<Self> + 'a, U = Wrap<&'a T>>(
                    pub &'a T,
                    pub U,
                );
            ),
            "< 'a , T : 'a >",
        ),
        (
            parse_quote!(
                pub struct S<'a, T: ::core::convert::AsRef<Self>, U = Wrap<&'a T>>(
                    pub &'a T,
                    pub U,
                )
                where
                    Self: 'a;
            ),
            "< 'a , T : 'a >",
        ),
    ]
}

/// F41 (fixed): a nested struct, enum or union whose default uses a generic with a bound that names
/// `Self` was rejected, though rustc accepts it.
///
/// Trigger: `pub struct S<T: Clone + AsRef<Self>, U = Wrap<T>>(pub T, pub U);` nested in a scope:
/// by F37 the entry is for any type, but a default cannot write `Self` (E0735).
/// Fix: rustc checks a default where it is used, so its entry needs no `Self`: the context is the
/// generics before it without the bounds that name `Self`, and the copy writes an ordinary default.
/// Limitation: if `Wrap` needs a bound that only a dropped bound implies, the impl fails (E0277).
#[test]
fn f41_a_default_that_needs_self_only_through_a_bound_is_accepted() {
    for (item, generics) in &f41_items() {
        let what = format!("`{}`", s(item));
        let result = nested_analysis(item);
        let referrer = assert_accepted_as(&what, result.clone().finished());
        assert_eq!(referrer.iter().count(), 1, "{}", what);
        // The entry has no `Self`, and none of the bounds that name it.
        assert!(common::entry(&referrer, 0).self_ty.is_none(), "{}", what);
        assert_eq!(context_text(&referrer, 0), *generics, "{}", what);
        // Its impl is for `()`, with no parameter for `Self`.
        let r = impl_of(&result, 0);
        assert_eq!(r.self_ty, parse_quote!(()), "{}", what);
        assert!(!s(&r.generics).contains("__S"), "{}", what);
        assert!(!s(&r.generics).contains("Self"), "{}", what);
        // The serialized form keeps it.
        let again: Referrer = parse2(quote!(#referrer)).unwrap();
        assert_eq!(again, referrer, "{}", what);
        assert!(common::entry(&again, 0).self_ty.is_none(), "{}", what);
    }
    // The impl as a whole, for the item of the report.
    let item: Item = parse_quote!(
        pub struct S<T: Clone + ::core::convert::AsRef<Self>, U = Wrap<T>>(pub T, pub U);
    );
    let result = nested_analysis(&item);
    result.clone().clean();
    let imp = repeater_impl_item(&result, 0, 7);
    let key = key_of(&result, 7, 0);
    let expected: ItemImpl = parse_quote! {
        impl<T: Clone> crate::Repeater<(T,), #key> for () {
            type Type = Wrap<T>;
        }
    };
    assert_eq!(imp, expected);
}

/// F41: the Visitor finds the default's entry without the bounds that name `Self`; the copy keeps
/// the bound and writes an ordinary default.
#[test]
fn f41_the_copy_writes_an_ordinary_default() {
    for (item, _) in &f41_items() {
        for nest in NESTS {
            let what = format!("{:?} `{}`", nest, s(item));
            let (copy, referrer, calls) = nested_copy_logged(nest, item);
            // The entry of a default is a plain one: the closure of `with_nested_self()` is not asked.
            assert!(calls.is_empty(), "{}: {:?}", what, calls);
            let ty = s(common::types(&referrer).next().unwrap());
            assert_eq!(s(&copy), s(item).replace(&ty, "P < 0usize >"), "{}", what);
        }
    }

    // The closure of a macro writes the path through the Repeater with `()` as the implementor.
    let item: Item = parse_quote!(
        pub struct S<T: Clone + ::core::convert::AsRef<Self>, U = Wrap<T>>(pub T, pub U);
    );
    let mut leaker = common::std_leaker();
    let (context, ()) = leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
    let referrer = leaker.into_referrer().clean();
    let mut module: ItemMod = parse_quote!(mod w { #item });
    let repeater: Path = parse_quote!(Repeater);
    common::visitor(&referrer, context, |_, ix, context| {
        common::projection(repeater.clone(), 7)
            .type_of(&parse_quote!(()), context, ix)
            .unwrap()
    })
    .visit_item_mod_mut(&mut module);
    let copy = module.content.unwrap().1.remove(0);
    // (Parsed from text: a formatter would add a comma after the last generic.)
    let call = common::entry_path(
        &repeater,
        7,
        common::entry_id_at(&referrer, 0),
        &parse_quote!(()),
        quote!(T,),
    );
    let expected: Item = parse_str(&format!(
        "pub struct S<T: Clone + ::core::convert::AsRef<Self>, U = {}>(pub T, pub U);",
        s(&call)
    ))
    .unwrap();
    assert_eq!(common::compact(&copy), common::compact(&expected));
}

/// F41: a default and a field of the same type (`Wrap<T>`) are two entries, one without `Self` and
/// one for any type; a second default that names the first (`V = Pair<Rel, U>`) has its own entry,
/// with `U` only.
#[test]
fn f41_the_default_and_the_field_have_their_own_entries() {
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>, U = Wrap<T>, V = Pair<Rel, U>>(
            pub T,
            pub U,
            pub V,
            pub Wrap<T>,
        );
    );
    for nest in NESTS {
        let what = format!("{:?}", nest);
        let (copy, referrer) = nested_copy(nest, &item);
        let wrap = entries_of(&referrer, "Wrap < T >");
        assert_eq!(wrap.len(), 2, "{}: {:?}", what, wrap);
        let default = wrap.iter().find(|(_, has_self)| !has_self).unwrap().0;
        let field = wrap.iter().find(|(_, has_self)| *has_self).unwrap().0;
        let pair = entry_index(&referrer, "Pair < Rel , U >");
        assert!(common::entry(&referrer, pair).self_ty.is_none(), "{}", what);
        assert_eq!(context_text(&referrer, pair), "< U >", "{}", what);
        assert!(
            matches!(
                common::entry(&referrer, field).self_ty.as_ref(),
                Some(SelfRequirement::Any)
            ),
            "{}",
            what
        );
        let expected: Item = parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Self>, U = P<#default>, V = P<#pair>>(
                pub T,
                pub U,
                pub V,
                pub P<#field>,
            );
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
    }
}

/// F41, the control: a bound that names no `Self` stays in the default's context.
#[test]
fn f41_the_controls_are_unchanged() {
    // No bound names `Self`: the entry has the bound, as ever.
    let item: Item = parse_quote!(
        pub struct S<T: Clone, U = Wrap<T>>(pub T, pub U);
    );
    let referrer = nested_analysis(&item).clean();
    assert_eq!(entries_of(&referrer, "Wrap < T >"), [(0, false)]);
    assert_eq!(context_text(&referrer, 0), "< T : Clone >");
}

// ── F42 ──────────────────────────────────────────────────────────────────────

/// The items of F42, with the item's name, the entry's type, and its impl (`KEY` for the entry's
/// key): the items that F37 rejected. The entry is for any type that the bounds hold for; `Self` is
/// the parameter in the type too.
fn f42_items() -> Vec<(Item, &'static str, &'static str)> {
    vec![
        (
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>> {
                    pub b: Rel2<Self, T>,
                }
            ),
            "Rel2 < Self , T >",
            "impl<T: ::core::convert::AsRef<__S>, __S> crate::Repeater<(T,), KEY> for __S {
                type Type = Rel2<__S, T>;
            }",
        ),
        (
            parse_quote!(
                pub enum E<T: ::core::convert::AsRef<Self>> {
                    A(Rel<Self>),
                    B(T),
                }
            ),
            "Rel < Self >",
            "impl<__S> crate::Repeater<(), KEY> for __S {
                type Type = Rel<__S>;
            }",
        ),
        (
            parse_quote!(
                pub struct S<T>(Vec<Rel2<Self>>, T)
                where
                    T: ::core::convert::AsRef<(Self, u8)>;
            ),
            "Rel2 < Self >",
            "impl<__S> crate::Repeater<(), KEY> for __S {
                type Type = Rel2<__S>;
            }",
        ),
        (
            parse_quote!(
                pub union Un<T: Copy + ::core::convert::AsRef<Self>> {
                    a: ::core::mem::ManuallyDrop<Rel2<Self, T>>,
                }
            ),
            "Rel2 < Self , T >",
            "impl<T: ::core::convert::AsRef<__S> + Copy, __S> crate::Repeater<(T,), KEY> for __S {
                type Type = Rel2<__S, T>;
            }",
        ),
        // The generic `U`, which the type does not use, is not in the impl.
        (
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>, U> {
                    pub b: Rel2<Self, T>,
                    pub c: U,
                }
            ),
            "Rel2 < Self , T >",
            "impl<T: ::core::convert::AsRef<__S>, __S> crate::Repeater<(T,), KEY> for __S {
                type Type = Rel2<__S, T>;
            }",
        ),
        // A predicate on `Self` is a predicate on the parameter.
        (
            parse_quote!(
                pub enum E<T: ::core::convert::AsRef<Self>>
                where
                    Self: Sized,
                {
                    A(Rel<Self>),
                    B(T),
                }
            ),
            "Rel < Self >",
            "impl<__S> crate::Repeater<(), KEY> for __S where __S: Sized {
                type Type = Rel<__S>;
            }",
        ),
    ]
}

/// F42 (fixed): a nested struct, enum or union whose bound and type both name its `Self` was
/// rejected.
///
/// Trigger: `struct S<T: AsRef<Self>> { b: Rel2<Self, T> }` nested in a scope: an entry for the
/// Leaker's type fails in the copy, where the bound holds for the copy's own type only (E0277).
/// Fix: the entry is for any type that the bound holds for (`SelfRequirement::Any`), with `Self`
/// the impl's parameter in the type too; the copy passes its own `Self`. Risks: a bound on the
/// leaked type's parameter that gets `Self` fails at the impl (E0277); before rustc 1.70, E0275 for
/// the entry in a last field.
#[test]
fn f42_a_type_that_names_self_with_a_bound_that_names_it_is_an_entry_with_a_risk() {
    for (item, ty, expected) in &f42_items() {
        let result = nested_analysis(item);
        let (ix, _) = assert_any_entry(item, &result, ty);
        // The impl: `Self` is the parameter in the type and in the bounds. It is `Sized`
        // (not `?Sized`), as the type needs it.
        let imp = repeater_impl_item(&result, ix, 7);
        let key = s(&common::key(
            7,
            common::entry_id_at(&result.clone().clean(), ix),
        ));
        let expected: ItemImpl = syn::parse_str(&expected.replace("KEY", &key)).unwrap();
        assert_eq!(s(&imp), s(&expected), "`{}`", s(item));
    }
}

/// F42: the Visitor finds the entry in the nested item's copy, and writes it with the copy's own
/// `Self`.
#[test]
fn f42_the_copy_passes_its_own_type() {
    for (item, ty, _) in &f42_items() {
        for nest in NESTS {
            let what = format!("{:?} `{}`", nest, s(item));
            let (copy, referrer, calls) = nested_run(common::std_leaker(), nest, item, false, true);
            // The entry is for any type: it needs no closure.
            assert!(calls.is_empty(), "{}: {:?}", what, calls);
            let ix = entry_index(&referrer, ty);
            // The type of the entry becomes `P<ix>`, wherever it is. (`Vec<Rel2<Self>>` keeps
            // the vector.)
            assert_eq!(
                s(&copy),
                s(item).replace(ty, &format!("P < {}usize >", ix)),
                "{}",
                what
            );
        }
    }

    // The visitor writes the path through the Repeater with `Self`: the field is the type of the
    // original, with the copy's own `S` for the first argument.
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>> {
            pub b: Rel2<Self, T>,
        }
    );
    let mut leaker = common::std_leaker();
    let (context, ()) = leaker.enter_generics(&Generics::default(), |view| view.visit_item(&item));
    let referrer = leaker.into_referrer().clean();
    let copy = macro_copy(&referrer, context, &item, 7);
    let call = common::entry_path(
        &parse_quote!(Repeater),
        7,
        common::entry_id_at(&referrer, 0),
        &parse_quote!(Self),
        quote!(T,),
    );
    let expected: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>> {
            pub b: #call,
        }
    );
    assert_eq!(common::compact(&copy.items[0]), common::compact(&expected));
}

/// F42: the impl is `?Sized` only if every `Self` in the type is directly behind a reference or raw
/// pointer, or an argument that `std` takes unsized (`Box<Self>`); `&Wrap<Self>`, a slice or a
/// macro keeps `Sized`.
#[test]
fn f42_the_impl_of_a_risk_entry_is_sized_as_the_uses_of_self_in_its_type_need() {
    let cases: [(&str, bool); 11] = [
        ("Rel2<Self, T>", true),
        ("Rel2<&'static Self, T>", false),
        ("Rel2<*const Self, T>", false),
        ("Rel2<*mut Self, T>", false),
        ("Rel2<Box<Self>, T>", false),
        ("Rel2<(&'static Self, u8), T>", false),
        ("Rel2<Wrap<*const Self>, T>", false),
        // A reference or a pointer to another type that names `Self`, a slice, a macro.
        ("Rel2<&'static Wrap<Self>, T>", true),
        ("Rel2<*const Wrap<Self>, T>", true),
        ("Rel2<&'static [Self], T>", true),
        ("Rel2<m!(Self), T>", true),
    ];
    let unsized_param: GenericParam = parse_quote!(__S: ?::core::marker::Sized);
    let sized_param: GenericParam = parse_quote!(__S);
    for (ty, needs_sized) in cases {
        let ty: Type = parse_str(ty).unwrap();
        let item: Item = parse_quote!(
            pub struct S<T: ::core::convert::AsRef<Self>>(pub u8, pub #ty);
        );
        let result = nested_analysis(&item);
        let referrer = result.clone().clean();
        let ix = entry_index(&referrer, &s(&ty));
        assert!(
            matches!(
                common::entry(&referrer, ix).self_ty.as_ref(),
                Some(SelfRequirement::Any)
            ),
            "`{}`",
            s(&ty)
        );
        let imp = repeater_impl_item(&result, ix, 7);
        assert_eq!(
            imp.generics.params.last().unwrap(),
            if needs_sized {
                &sized_param
            } else {
                &unsized_param
            },
            "`{}`: {}",
            s(&ty),
            s(&imp.generics)
        );
    }
}

/// F42, the controls: a type that names `Self` under bounds that do not is for the Leaker's type
/// (`SelfRequirement::Type`); what F37 and F41 accepted is still accepted; an absolute type that
/// names `Self` is copied as written; `Self::A` in a bound is rejected.
#[test]
fn f42_the_controls_are_unchanged() {
    // The bound names no `Self`: the entry is for the Leaker's type, whose impl has the bounds.
    let item: Item = parse_quote!(
        pub struct S<T: Clone, U> {
            pub b: Rel2<Self, T>,
            pub c: U,
        }
    );
    let referrer = nested_analysis(&item).clean();
    let ix = entry_index(&referrer, "Rel2 < Self , T >");
    assert!(matches!(
        common::entry(&referrer, ix).self_ty.as_ref(),
        Some(SelfRequirement::Type(_))
    ),);

    // Everything that was accepted still is: the entries for any type of F37, the defaults of
    // F41, the nested ones that name `Self` with no bound that does, and the others.
    let accepted: Vec<Item> = f37_supported()
        .into_iter()
        .chain(f41_items())
        .map(|(item, _)| item)
        .chain(vec![
            parse_quote!(
                pub struct S<T: Clone>(Rel<Self>, T);
            ),
            // A bound on `Self`, or on a type that an impl proves.
            parse_quote!(
                pub struct S<T>(Rel<Self>, T)
                where
                    Self: Sized;
            ),
            parse_quote!(
                pub struct S<T>(Rel<T>, Vec<Self>)
                where
                    Vec<Self>: Clone;
            ),
            // The generic whose bound names `Self` is not used by the entry.
            parse_quote!(
                pub struct S<T: ::core::convert::AsRef<Self>, U>(Rel<U>, T);
            ),
            // `Self: 'a` is encoded by the Repeater's impl of the Leaker's type.
            parse_quote!(
                pub struct S<'a, T: 'a>(&'a Rel<Self>, &'a T);
            ),
            // A trait: its `Self` is the implementor, which the copy's impl for a host writes.
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>> {
                    fn f(&self, x: Rel<Self>) -> Rel<T>;
                }
            ),
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>> {
                    fn f(&self) -> Rel<T>;
                }
            ),
        ])
        .collect();
    for item in &accepted {
        let plain = assert_accepted(item, nested_analysis(item).finished());
        assert!(plain.iter().count() > 0, "`{}`", s(item));
    }

    // The item itself: `Self` is written as the Leaker's type, which has the bound: no risk.
    for (item, _, _) in &f42_items() {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, item);
        let plain = leaker.into_referrer().clean();
        assert!(
            (0..plain.iter().count()).all(|ix| !matches!(
                common::entry(&plain, ix).self_ty.as_ref(),
                Some(SelfRequirement::Any)
            )),
            "`{}`",
            s(item)
        );
    }

    // An absolute type that names `Self` is no entry, with the risk accepted too: it is copied as
    // written.
    let item: Item = parse_quote!(
        pub struct S<T: ::core::convert::AsRef<Self>> {
            pub b: ::p::Rel2<Self, T>,
        }
    );
    for nest in NESTS {
        let (copy, referrer) = nested_copy(nest, &item);
        assert_eq!(referrer.iter().count(), 0, "{:?}", nest);
        assert_eq!(s(&copy), s(&item), "{:?}", nest);
    }

    // Accepting the risk does not accept `Self::A` in a bound, whose impl has no trait to take `A`
    // from.
    let item: Item = parse_quote!(
        pub struct S<T: ::core::iter::Iterator<Item = Self::A>> {
            pub b: Rel2<Self, T>,
        }
    );
    let result = nested_analysis(&item);
    assert!(result.finish().is_err());
}

// ── parts ────────────────────────────────────────────────────────────────────

/// The Referrer that the serialized `parts` give, with the generics `generics` after the list.
fn read_parts(parts: &str, generics: &str) -> std::result::Result<Referrer, String> {
    let tag = format!("\"type-leak-format-{}\"", Referrer::FORMAT_VERSION);
    parse_str::<Referrer>(&format!("{} [{}] 2 (Rel) {} ; ()", tag, parts, generics))
        .map_err(|e| e.to_string())
}

/// Asserts that each of `parts` is read, read back to the same Referrer after it is written, and
/// written again as it was.
fn assert_parts_read_back(parts: &[&str], generics: &str) {
    for parts in parts {
        let referrer = read_parts(parts, generics).unwrap_or_else(|e| panic!("{}: {}", parts, e));
        let written = parts_of(&referrer);
        let again: Referrer = parse2(quote!(#referrer)).unwrap();
        assert_eq!(again, referrer, "{}", parts);
        assert_eq!(parts_of(&again), written, "{}", parts);
        assert_eq!(
            written.join(" , ").replace(' ', ""),
            parts.replace(' ', ""),
            "{}",
            parts
        );
    }
}

/// Asserts that each of `parts` is refused, with an error that has the message.
fn assert_parts_refused(rows: &[(&str, &str)], generics: &str) {
    for (parts, message) in rows {
        let error = read_parts(parts, generics)
            .err()
            .unwrap_or_else(|| panic!("read: {}", parts));
        assert!(error.contains(message), "{}: {}", parts, error);
    }
}

// ── F44 ──────────────────────────────────────────────────────────────────────

/// The copy of the trait, once with `Self`, once with `with_self(Host)`.
fn f44_copies(referrer: &Referrer, context: ContextId, item: &ItemTrait) -> [String; 2] {
    let plain = {
        let mut copy = item.clone();
        common::visitor(referrer, context, common::placeholder).visit_item_trait_mut(&mut copy);
        s(&copy)
    };
    let hosted = {
        let mut copy = item.clone();
        common::visitor(referrer, context, common::placeholder)
            .with_self(parse_quote!(Host))
            .visit_item_trait_mut(&mut copy);
        s(&copy)
    };
    [plain, hosted]
}

/// F44 (fixed): a part whose context names `Self` was not found when no entry named `Self`, so the
/// Visitor replaced the types inside it.
///
/// Trigger: `trait Tr where Rel<Self, Other>: Sized { fn g(&self, y: Other); }`: the part
/// `Rel<Self, Other>` (`BoundCycle`) had `Other` replaced; with a position-sensitive entry the copy
/// is E0308.
/// Fix: a part copied as written whose context depends on `Self` counts too (the top-level context
/// recorded `Self` only if an entry named it).
#[test]
fn f44_a_part_that_names_self_is_found_when_no_entry_does() {
    // BoundCycle; the entry beside is `Other`, in `g`.
    let item: ItemTrait = parse_quote!(
        trait Tr
        where
            Rel<Self, Other>: Sized,
        {
            fn g(&self, y: Other);
        }
    );
    let mut leaker = Leaker::with_rule(common::p_config());
    let context = leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    assert_eq!(result.errors().len(), 1);
    assert_eq!(result.errors()[0].reason, Reason::BoundCycle);
    let referrer = result.kept();
    // In a predicate: whole.
    let parts = parts_of(&referrer);
    assert_eq!(parts.len(), 1);
    assert!(
        parts[0].starts_with("type (Rel < Self , Other >)"),
        "{}",
        parts[0]
    );
    // The part is as written, with `Self` or the host; the entry beside it is replaced.
    let expected =
        "trait Tr where Rel < SELF , Other > : Sized , { fn g (& self , y : P < 0usize >) ; }";
    let [plain, hosted] = f44_copies(&referrer, context, &item);
    assert_eq!(plain, expected.replace("SELF", "Self"));
    assert_eq!(hosted, expected.replace("SELF", "Host"));
    // It is written and read back.
    let again: Referrer = parse2(quote!(#referrer)).unwrap();
    assert_eq!(again, referrer);
    let _ = referrer.finish();
}

/// F44: `impl<T> S<T, (Other,)> where T: AsRef<Option<Self>>`: the self type is no entry (since the
/// self-type step; it was a `BoundCycle`), and the visitor replaces `Other` in the self type as in
/// the method, as an entry has its tokens and context (ISSUES #22 i-1).
#[test]
fn f44_the_self_type_of_an_impl_is_found_when_no_entry_names_self() {
    let item: ItemImpl = parse_quote!(
        impl<T> S<T, (Other,)>
        where
            T: AsRef<Option<Self>>,
        {
            fn g(&self, y: Other) {}
        }
    );
    let mut leaker = Leaker::with_rule(common::p_config());
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    assert!(parts_of(&referrer).is_empty());
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_impl_mut(&mut copy);
    // The self type is as written but for `Other`.
    let expected: ItemImpl = parse_quote!(
        impl<T> S<T, (P<0usize>,)>
        where
            T: AsRef<Option<Self>>,
        {
            fn g(&self, y: P<0usize>) {}
        }
    );
    assert_eq!(s(&copy), s(&expected));
}

// ── F45 ──────────────────────────────────────────────────────────────────────

/// F45 (fixed): a part in an item nested in a scope was not found by a Visitor without
/// `with_nested_self()`, so the types inside it were replaced.
///
/// Trigger: a nested `pub trait Tr where Rel<Self, Other>: Sized { fn g(&self, y: Other); }`
/// (`BoundCycle`): the copy replaced `Other` in the part.
/// Fix: a part matches whether or not the Visitor looks up the nested `Self`'s entries: a part is
/// protected, not replaced.
#[test]
fn f45_a_part_in_a_nested_item_is_left_as_written() {
    let items: Vec<(Item, &str, usize)> = vec![
        (
            parse_quote!(
                pub trait Tr
                where
                    Rel<Self, Other>: Sized,
                {
                    fn g(&self, y: Other);
                }
            ),
            "pub trait Tr where Rel < Self , Other > : Sized , { fn g (& self , y : P < 0usize >) ; }",
            1,
        ),
        // The same for a bound whose trait path conflicts, which is a node and no type.
        (
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>> {
                    fn m<U: RelTrait<T, Other>>(&self, u: U);
                    fn g(&self, y: Other);
                }
            ),
            "pub trait Tr < T : :: core :: convert :: AsRef < Self > > { fn m < U : RelTrait < T , Other > > (& self , u : U) ; fn g (& self , y : P < 0usize >) ; }",
            1,
        ),
    ];
    for (item, expected, parts) in &items {
        for nest in NESTS {
            for hooked in [false, true] {
                let what = format!("{:?} `{}`, hooked {}", nest, s(item), hooked);
                let (copy, referrer, calls) =
                    nested_run(common::std_leaker(), nest, item, true, hooked);
                assert_eq!(s(&copy), *expected, "{}", what);
                // The part is no entry, so the closure of `with_nested_self()` is not asked.
                assert!(calls.is_empty(), "{}: {:?}", what, calls);
                assert_eq!(parts_of(&referrer).len(), *parts, "{}", what);
            }
        }
    }
}

// ── F46 ──────────────────────────────────────────────────────────────────────

/// F46 (fixed): the help for a relative path that starts with `core`, `std` or `alloc` suggested a
/// path in the Leaker's crate.
///
/// Trigger: `trait Tr: core::fmt::Debug {}`: the help said "write `core::fmt::Debug` with an
/// absolute path (e.g. `::my_crate::core::fmt::Debug`)".
/// Fix: the help gives the path with leading colons (`::core::fmt::Debug`). Any other relative
/// path, also `m::core::X`, has the forms for this crate and for another crate.
#[test]
fn f46_the_help_for_a_relative_std_path_suggests_the_crate_itself() {
    let help_of = |item: Item| -> Vec<String> {
        let mut leaker = Leaker::new();
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        all_helps(result.errors())
    };
    let help =
        |path: &str, forms: &str| format!("write `{}` with an absolute path ({})", path, forms);
    for (item, path, forms) in [
        // A bound, and a type; the three crates.
        (
            parse_quote!(
                trait Tr: core::fmt::Debug {}
            ),
            "core::fmt::Debug",
            "`::core::fmt::Debug`",
        ),
        (
            parse_quote!(
                trait Tr: std::fmt::Display {}
            ),
            "std::fmt::Display",
            "`::std::fmt::Display`",
        ),
        (
            parse_quote!(
                trait Tr: alloc::fmt::Write {}
            ),
            "alloc::fmt::Write",
            "`::alloc::fmt::Write`",
        ),
        (
            parse_quote!(
                struct S {
                    a: std::cell::Ref<'_, u8>,
                }
            ),
            "std::cell::Ref",
            "`::std::cell::Ref`",
        ),
        // Not a path of std: a name later in the path, a path of the crate, and a name that is
        // not one of the three.
        (
            parse_quote!(
                trait Tr: m::core::Bound {}
            ),
            "m::core::Bound",
            "`::m::core::Bound` for another crate",
        ),
        (
            parse_quote!(
                trait Tr: crate::core::Bound {}
            ),
            "crate::core::Bound",
            "`::<crate>::core::Bound`, with the name of this crate",
        ),
        (
            parse_quote!(
                trait Tr: stdx::Bound {}
            ),
            "stdx::Bound",
            "`::stdx::Bound` for another crate",
        ),
    ] {
        assert_eq!(help_of(item), [help(path, forms)], "{}", path);
    }
}

// ── F47 ──────────────────────────────────────────────────────────────────────

/// F47 (fixed): `Self: 'x` made an entry's context keep the bounds that F26 leaves out.
///
/// Trigger: `trait Tr { fn m<'x, Y: 'x + Iterator<Item = u8>>(&self) where Self: 'x, Y:
/// Fn(::p::WIt<Y>) -> u8, Rel<Y>: Default; }`: E0277 in the copy.
/// Cause: `Y: 'x` pulls in `Self: 'x`, so `Rel<Y>`'s context depended on `Self`, and such a context
/// kept every bound (F26).
/// Fix: an entry that names `Self` or writes out the self type keeps every bound; one that depends
/// on `Self` only through a bound keeps the bounds of the generics that the description of `Self`
/// names (`impl<T> S<T>`, `Tr<T>`). Since F143 `Self: 'x` gives no `Self` to the context at all.
#[test]
fn f47_self_in_an_outlives_predicate_keeps_the_bounds_of_the_description_of_self_only() {
    let leaked = |item: &Item| f19_copy_with(common::p_leaker(), item).unwrap();
    // `Self: 'x` only: `Y: Fn(WIt<Y>)` is left out, in a trait and in an impl, and the context has
    // no `Self` (F143). (`Sized`: with another trait the predicate is F139's.)
    let outlives: Vec<(Item, SelfRequirement)> = vec![
        (
            parse_quote!(
                pub trait Tr {
                    fn m<'x, Y: 'x + Iterator<Item = u8>>(&self)
                    where
                        Self: 'x,
                        Y: Fn(::p::WIt<Y>) -> u8,
                        Rel<Y>: Sized;
                }
            ),
            SelfRequirement::Bound(parse_quote!(Tr)),
        ),
        (
            parse_quote!(
                impl<'a> ::p::Tr<'a> for ::p::W {
                    fn m<'x, Y: 'x + Iterator<Item = u8>>(&'x self) -> u8
                    where
                        Self: 'x,
                        Y: Fn(::p::WIt<Y>) -> u8,
                        Rel<Y>: Sized,
                    {
                        loop {}
                    }
                }
            ),
            SelfRequirement::Type(parse_quote!(::p::W)),
        ),
    ];
    for (item, self_req) in &outlives {
        let (referrer, copy) = leaked(item);
        let ix = entry_index(&referrer, "Rel < Y >");
        assert_eq!(
            context_text_with_where(&referrer, ix),
            "< 'x , Y : 'x + Iterator < Item = u8 > > where Rel < Y > : Sized",
            "{}",
            s(item)
        );
        assert_eq!(common::entry(&referrer, ix).self_ty, None, "{}", s(item));
        let _ = self_req;
        assert!(has_replacement_in_predicate(&copy), "{}", s(&copy));
        // The context is written and read back.
        let again: Referrer = parse2(quote!(#referrer)).unwrap();
        assert_eq!(again, referrer);
    }
    // A bound that names `Self` ties the entry to it: the generic that the description of `Self`
    // names keeps every bound (`Tr<T>`, `S<T>`), a generic of the method does not. The entry is in
    // an argument: in a predicate it is an error (F64, below), as the bound of `T` stays.
    let described: Vec<Item> = vec![
        parse_quote!(
            pub trait Tr<T: Iterator<Item = u8>>
            where
                T: Fn(::p::WIt<T>),
            {
                fn m<'x, Y: 'x + Iterator<Item = u8>>(&'x self, a: Rel<T, Y>)
                where
                    Y: ::core::convert::AsRef<Self>,
                    Y: Fn(::p::WIt<Y>) -> u8;
            }
        ),
        parse_quote!(
            impl<T: Iterator<Item = u8> + Fn(::p::WIt<T>)> ::p::S<T> {
                fn m<'x, Y: 'x + Iterator<Item = u8>>(&'x self, a: Rel<T, Y>)
                where
                    Y: ::core::convert::AsRef<Self>,
                    Y: Fn(::p::WIt<Y>) -> u8,
                {
                }
            }
        ),
    ];
    for item in &described {
        let (referrer, copy) = leaked(item);
        assert_eq!(
            context_text(&referrer, entry_index(&referrer, "Rel < T , Y >")),
            "< 'x , T : Fn (:: p :: WIt < T >) + Iterator < Item = u8 > , Y : 'x + :: core :: \
             convert :: AsRef < Self > + Iterator < Item = u8 > >",
            "{}",
            s(item)
        );
        assert!(!has_replacement_in_predicate(&copy), "{}", s(&copy));
        assert!(s(&copy).contains("a : P < "), "{}", s(&copy));
    }
    // An entry that names `Self` keeps every bound, also those of the generics of the method.
    let names_self: Item = parse_quote!(
        pub trait Tr {
            type A;
            fn m<Y: Iterator<Item = u8> + Fn(::p::WIt<Y>)>(&self, x: Rel<Self::A, Y>);
        }
    );
    let (referrer, _) = leaked(&names_self);
    assert_eq!(
        context_text(&referrer, entry_index(&referrer, "Rel < Self :: A , Y >")),
        "< Y : Fn (:: p :: WIt < Y >) + Iterator < Item = u8 > >"
    );
}

// ── F48 ──────────────────────────────────────────────────────────────────────

/// The items of F48 in one Leaker, with the errors that remain and their top-level contexts.
fn f48_leak(items: &[Item]) -> (Referrer, Vec<ContextId>, Vec<Reason>) {
    let mut leaker = common::std_leaker();
    let contexts = items
        .iter()
        .map(|item| common::intern_item(&mut leaker, item))
        .collect();
    let result = leaker.into_referrer();
    let reasons = result.errors().iter().map(|e| e.reason).collect();
    (result.kept(), contexts, reasons)
}

/// The copies of `items`, each with the entries replaced by `P<ix>`, made by a clone of `referrer`.
fn f48_copies(referrer: &Referrer, contexts: &[ContextId], items: &[Item]) -> Vec<String> {
    let referrer = referrer.clone();
    let copies = items
        .iter()
        .zip(contexts)
        .map(|(item, context)| {
            let mut copy = item.clone();
            common::visitor(&referrer, *context, common::placeholder).visit_item_mut(&mut copy);
            s(&copy)
        })
        .collect();
    let _ = referrer.finish();
    copies
}

/// F48 (fixed): a type copied as written for the signature it is in was left so everywhere.
///
/// Trigger: `fn f<'x>(&self, a: Wrap<'x>) -> &'x u8` in a trait: `Wrap<'x>` leaked would leave `'x`
/// unconstrained (E0195), so it is an error and, allowed, copied as written. The part had no
/// anchor, so every `Wrap<'x>` of the context stayed as written (`fn g<'x>(&self, a: Wrap<'x>)`, a
/// field: E0412). Same for E0106 (`fn f(x: Iter<u8>, y: Wrap<T>) -> &u8` in `trait Tr<'a, T: 'a>`,
/// where `Iter` hides the lifetime; with `x: &u8` the copy names it since F141).
/// Fix: the part carries a mark: `sig ('x)` (method lifetimes that the output names and no bound
/// does) or `sig (elided)` (the signature relies on elision and the type adds lifetimes). The
/// Visitor applies it only in the inputs of a signature with the same fault (F72).
#[test]
fn f48_a_type_corrected_for_a_signature_is_left_only_in_a_signature_like_it() {
    // E0195. `Tr::f` and `Tr2::f` output the lifetime, `Tr3::f` does not, and `Tr4::f` names it in
    // the output as an entry too.
    let items: Vec<Item> = vec![
        parse_quote!(
            trait Tr {
                fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
                fn g<'x>(&self, a: Wrap<'x>);
            }
        ),
        parse_quote!(
            struct S<'x> {
                w: Wrap<'x>,
            }
        ),
        parse_quote!(
            trait Tr2 {
                fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            }
        ),
        parse_quote!(
            trait Tr3 {
                fn f<'x>(&self, a: Wrap<'x>);
            }
        ),
        parse_quote!(
            trait Tr4 {
                fn f<'x>(&self, a: Wrap<'x>) -> Wrap<'x>;
            }
        ),
    ];
    let (referrer, contexts, reasons) = f48_leak(&items);
    assert_eq!(reasons, [Reason::UnconstrainedLifetime; 3]);
    assert_eq!(parts_of(&referrer), ["type (Wrap < 'x >) 0 sig ('x)"]);
    assert_eq!(
        f48_copies(&referrer, &contexts, &items),
        [
            "trait Tr { fn f < 'x > (& self , a : Wrap < 'x >) -> & 'x u8 ; fn g < 'x > (& self , a : P < 0usize >) ; }",
            "struct S < 'x > { w : P < 0usize > , }",
            "trait Tr2 { fn f < 'x > (& self , a : Wrap < 'x >) -> & 'x u8 ; }",
            "trait Tr3 { fn f < 'x > (& self , a : P < 0usize >) ; }",
            "trait Tr4 { fn f < 'x > (& self , a : Wrap < 'x >) -> P < 0usize > ; }",
        ]
    );
    // Without the mark, a part that is whole is left everywhere: the field of `S` and `g` too. (A
    // part that is neither whole nor marked nor anchored is not looked at.)
    let unmarked: Referrer = parse_str(&s(&referrer).replace(" sig ('x)", " whole")).unwrap();
    assert_eq!(parts_of(&unmarked), ["type (Wrap < 'x >) 0 whole"]);
    let copies = f48_copies(&unmarked, &contexts, &items);
    assert_eq!(copies[1], "struct S < 'x > { w : Wrap < 'x > , }");
    assert!(copies[0].contains("fn g < 'x > (& self , a : Wrap < 'x >)"));

    // E0106. `f` has no receiver and an elided output, and `Wrap<T>` adds `'a` to its one input
    // lifetime, which a path hides. `g` and `k` have a receiver that gives its lifetime to the
    // output, and `h` has no output.
    let items: Vec<Item> = vec![
        parse_quote!(
            trait Tr<'a, T: 'a> {
                fn f(x: ::core::slice::Iter<u8>, y: Wrap<T>) -> &u8;
                fn g(&self, y: Wrap<T>);
                fn h(y: Wrap<T>);
                fn k(&self, y: Wrap<T>) -> &u8;
            }
        ),
        parse_quote!(
            struct S<'a, T: 'a>(::core::marker::PhantomData<&'a T>, Wrap<T>);
        ),
    ];
    let (referrer, contexts, reasons) = f48_leak(&items);
    assert_eq!(reasons, [Reason::ElidedLifetime]);
    assert_eq!(parts_of(&referrer), ["type (Wrap < T >) 0 sig (elided)"]);
    assert_eq!(
        f48_copies(&referrer, &contexts, &items),
        [
            "trait Tr < 'a , T : 'a > { fn f (x : :: core :: slice :: Iter < u8 > , y : Wrap < T >) -> & u8 ; fn g (& self , y : P < 0usize >) ; fn h (y : P < 0usize >) ; fn k (& self , y : P < 0usize >) -> & u8 ; }",
            "struct S < 'a , T : 'a > (:: core :: marker :: PhantomData < & 'a T > , P < 0usize >) ;",
        ]
    );
}

/// F48: the mark is written after the context, and the parser reads what the serializer writes.
#[test]
fn f48_a_mark_is_serialized_and_read_back() {
    let generics = "< 'x , 'y >";
    assert_parts_read_back(
        &[
            "type (R<'x>) 0 sig ('x)",
            "type (R<'x, 'y>) 1 sig ('x, 'y) predicate",
            "type (R<T>) 0 sig (elided) in (Wrap<R<T>>) 1",
            "type (R<T>) 1 sig (elided) predicate in (Wrap<R<T>>) 0",
            "type (R<'x>) 0 whole, type (R<'x>) 0 sig ('x), type (R) 1 sig (elided)",
        ],
        generics,
    );
    // A part with a mark is not the part without.
    assert_ne!(
        read_parts("type (R<'x>) 0 whole sig ('x)", generics).unwrap(),
        read_parts("type (R<'x>) 0 whole", generics).unwrap()
    );
    assert_parts_refused(
        &[
            ("type (R) 0 sig", "expected parentheses"),
            ("type (R) 0 sig ()", "expected lifetime"),
            ("type (R) 0 sig (nope)", "expected `elided` or lifetimes"),
            (
                "type (R) 0 sig (elided, 'x)",
                "expected `elided` or lifetimes",
            ),
            ("type (R) 0 sig ('x,)", "expected lifetime"),
            ("type (R) 0 sig ('x, 'x)", "the lifetime is written twice"),
            ("type (R) 0 sig ('x 'y)", "expected `,`"),
            ("type (R) 0 sig ('x) sig ('x)", "unexpected `sig`"),
            ("type (R) 0 whole predicate sig ('x)", "unexpected `sig`"),
            ("type (R) 0 nope", "unexpected `nope`"),
            ("type (R) 0 whole nope", "unexpected `nope`"),
            ("type (R) 0 sig ('x) whole", "unexpected `whole`"),
        ],
        generics,
    );
}

// ── F49 ──────────────────────────────────────────────────────────────────────

/// F49 (fixed): the E0106 check ignored a lifetime that another input keeps.
///
/// Trigger: `fn f(x: &'a u8, y: Wrap<T>) -> &u8` in `trait Tr<'a, T: 'a>`: the copy of `Wrap<T>`
/// names `'a`, so two inputs have a lifetime and the elided output fails (E0106).
/// Cause: rustc counts each input apart: an elided output needs exactly one input with a lifetime,
/// with one distinct lifetime; a reference receiver gives its lifetime to the output.
/// Fix: the Leaker and the Referrer count per input (method, function pointer, `Fn(..)`). A type in
/// an input that does not hold the lifetime the inputs keep adds it: in a method the copy names the
/// output with that lifetime (F141; it was an error, `sig (elided)`, F48), a function pointer is
/// leaked whole, and a bound is an error.
#[test]
fn f49_a_lifetime_that_another_input_keeps_breaks_elision() {
    // `f` and `g` are broken, in either order. The others are controls: `Wrap<T>` is the entry.
    let item: ItemTrait = parse_quote!(
        trait Tr<'a, T: 'a> {
            fn f(x: &'a u8, y: Wrap<T>) -> &u8;
            fn g(y: Wrap<T>, x: &'a u8) -> &u8;
            fn h(x: &'a Wrap<T>) -> &u8;
            fn i(x: (&'a u8, Wrap<T>)) -> &u8;
            fn j(x: &'a u8, y: Wrap<T>) -> &'a u8;
            fn k(&self, x: &'a u8, y: Wrap<T>) -> &u8;
            fn l(x: &'a u8, y: Wrap<T>);
            fn m(x: &'a u8, y: Wrap<u8>) -> &u8;
        }
    );
    let (referrer, contexts, reasons) = f48_leak(&[Item::Trait(item.clone())]);
    assert!(reasons.is_empty(), "{:?}", reasons);
    assert!(parts_of(&referrer).is_empty());
    // The copy of `f` and `g` names the output with `'a`, which `x` keeps, and so does that of `h`,
    // which has `'a` only in a projection.
    let referrer = referrer.clone();
    let mut copy = item.clone();
    let projection = common::projection(repeater(), 7);
    (referrer.visitor(contexts[0], &projection)).visit_item_trait_mut(&mut copy);
    let _ = referrer.finish();
    let outputs: Vec<String> = (copy.items.iter())
        .filter_map(|member| match member {
            TraitItem::Fn(f) => Some(format!("{} {}", f.sig.ident, s(&f.sig.output))),
            _ => None,
        })
        .collect();
    assert_eq!(
        outputs,
        [
            "f -> & 'a u8",
            "g -> & 'a u8",
            "h -> & 'a u8",
            "i -> & u8",
            "j -> & 'a u8",
            "k -> & u8",
            "l ",
            "m -> & u8"
        ]
    );
}

/// F49: a function pointer and `Fn(..)` count each input too: in a type the whole signature is
/// leaked, in a bound it is an error.
#[test]
fn f49_a_function_pointer_and_fn_sugar_count_each_input() {
    let items: Vec<Item> = vec![
        parse_quote!(
            struct S<'a, T: 'a> {
                f: fn(&'a u8, Wrap<T>) -> &u8,
                g: fn(&'a Wrap<T>) -> &u8,
                h: fn((&'a u8, Wrap<T>)) -> &u8,
                i: fn(&'a u8, Wrap<T>) -> &'a u8,
            }
        ),
        parse_quote!(
            trait Tr<'a, T: 'a> {
                fn m(&self, f: Box<dyn Fn(&'a u8, Wrap<T>) -> &u8>);
                fn n(&self, f: Box<dyn Fn(&'a u8, Wrap<T>) -> &'a u8>);
            }
        ),
    ];
    let (referrer, contexts, reasons) = f48_leak(&items);
    assert!(reasons.is_empty());
    let entries: Vec<String> = common::type_texts(&referrer);
    assert_eq!(
        entries,
        [
            "& 'a Wrap < T >",
            "Wrap < T >",
            "dyn Fn (& 'a u8 , Wrap < T >) -> & u8",
            "fn (& 'a u8 , Wrap < T >) -> & u8",
        ]
    );
    assert_eq!(
        f48_copies(&referrer, &contexts, &items),
        [
            "struct S < 'a , T : 'a > { f : P < 3usize > , g : fn (P < 0usize >) -> & 'a u8 , \
             h : fn ((& 'a u8 , P < 1usize >)) -> & u8 , i : fn (& 'a u8 , P < 1usize >) -> & 'a u8 , }",
            "trait Tr < 'a , T : 'a > { fn m (& self , f : Box < P < 2usize > >) ; \
             fn n (& self , f : Box < dyn Fn (& 'a u8 , P < 1usize >) -> & 'a u8 >) ; }",
        ]
    );
    // In a bound nothing can hold the signature: the error, with the type as written.
    let bound: ItemTrait = parse_quote!(
        trait Tr<'a, T: 'a> {
            fn m<F: Fn(&'a u8, Wrap<T>) -> &u8>(&self, f: F);
        }
    );
    let err = assert_rejected(
        &bound,
        analyze_in(common::std_leaker(), &Item::Trait(bound.clone())),
        &["`Wrap<T>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"],
    );
    assert!(
        all_notes(&err)[0].ends_with("as rustc counts the lifetimes of each input apart (E0106)")
    );
}

// ── F50 ──────────────────────────────────────────────────────────────────────

/// The analysis of `item` with `check_values` and the primitive types allowed, and the path rule
/// `rule` (`"std"`, `"crate"` or the prelude) if there is one.
fn f50_analyze(item: &ItemTrait, rule: Option<&str>) -> Referrer {
    fn run<A: Allow>(item: &ItemTrait, config: A) -> Referrer {
        let mut leaker = Leaker::with_rule(config);
        leaker.check_values = true;
        leaker.check_bodies = true;
        leaker.intern_trait(item);
        leaker.into_referrer()
    }
    let config = Rules::new().primitive().bare_types();
    let config = match rule {
        None => config,
        Some("std") => config.std_crates(),
        Some("crate") => config.crate_paths(),
        Some(_) => config.prelude(),
    };
    run(item, config)
}

/// The paths of the error `at` of `result`, as text.
fn f50_paths(result: &Referrer, at: usize) -> Vec<String> {
    result.errors()[at].assumptions.iter().map(s).collect()
}

/// F50 (fixed): a path rule given to `assume()` dropped the error of a value's path and left the
/// relative types in its arguments as written.
///
/// Trigger: `core::mem::size_of::<*const Rel>()` in a default method, `check_values` and
/// `check_bodies`: `Rules::std_crates()` dropped the error for `core::mem::size_of`, and `Rel`
/// stayed relative in the copy.
/// Fix: only the value's path is written as it is; the types in its arguments are leaked as in any
/// type position of a value.
#[test]
fn f50_the_relative_types_in_the_arguments_of_a_value_path_are_leaked() {
    // The value, the rule (`std`, `crate` or `prelude`) given to `assume()` and to the config, the
    // paths of the error, and the entries of the config that has the rule, which are those of the
    // Referrer after `assume()`.
    struct Case {
        item: ItemTrait,
        rule: &'static str,
        paths: &'static [&'static str],
        entries: &'static [&'static str],
    }
    let case = |item, rule, paths, entries| Case {
        item,
        rule,
        paths,
        entries,
    };
    let cases = vec![
        case(
            parse_quote!(
                trait Tr {
                    fn f(&self) {
                        let _ = core::mem::size_of::<*const Rel>();
                    }
                }
            ),
            "std",
            &["core :: mem :: size_of"],
            &["Rel"],
        ),
        case(
            parse_quote!(
                trait Tr {
                    fn f(&self) {
                        crate::base::bg::<*const R0>();
                    }
                }
            ),
            "crate",
            &["crate :: base :: bg"],
            &["R0"],
        ),
        // Deeper: the arguments of the arguments.
        case(
            parse_quote!(
                trait Tr {
                    fn f(&self) {
                        let _ = Vec::<Option<Rel>>::new();
                    }
                }
            ),
            "prelude",
            &["Vec :: new"],
            &["Option < Rel >"],
        ),
        // The default of an associated const.
        case(
            parse_quote!(
                trait Tr {
                    const C: usize = core::mem::size_of::<*const Rel>();
                }
            ),
            "std",
            &["core :: mem :: size_of"],
            &["Rel"],
        ),
        // The trait of a qualified path.
        case(
            parse_quote!(
                trait Tr {
                    fn f(&self) {
                        let _ = <u8 as core::convert::From<Rel>>::from;
                    }
                }
            ),
            "std",
            &["core :: convert :: From"],
            &["Rel"],
        ),
    ];
    for Case {
        item,
        rule,
        paths,
        entries,
    } in cases
    {
        let what = s(&item);
        let result = f50_analyze(&item, None);
        assert_eq!(result.errors().len(), 1, "{}", what);
        assert_eq!(f50_paths(&result, 0), paths, "{}", what);
        // The Referrer has the entries of the config already: the arguments are leaked, not written as
        // they are.
        let found: Vec<String> = result
            .clone()
            .recovered()
            .iter()
            .map(|(_, ty, _)| s(ty))
            .collect();
        assert_eq!(found, entries, "{}", what);
        // The rule drops the error, as the config that has it has none.
        let after = result.clone();
        let after = match rule {
            "std" => after.assume(Rules::new().std_crates()),
            "crate" => after.assume(Rules::new().crate_paths()),
            _ => after.assume(Rules::new().prelude()),
        };
        assert!(after.errors().is_empty(), "{}", what);
        let config = f50_analyze(&item, Some(rule));
        assert!(config.errors().is_empty(), "{}", what);
        assert_eq!(config.clean(), after.clean(), "{}", what);
    }

    // Not paths of the error: a generic, and what the value declares.
    for item in [
        parse_quote!(
            trait Tr {
                fn f<T>(&self) {
                    let _ = core::mem::size_of::<*const T>();
                }
            }
        ),
        parse_quote!(
            trait Tr {
                fn f(&self) {
                    struct L;
                    let _ = core::mem::size_of::<*const L>();
                }
            }
        ),
    ] {
        let result = f50_analyze(&item, None);
        assert_eq!(
            f50_paths(&result, 0),
            ["core :: mem :: size_of"],
            "{}",
            s(&item)
        );
    }
}

// ── F51 ──────────────────────────────────────────────────────────────────────

/// F51 (fixed): a nested item with the risk allowed took a bound that names a leaked type that
/// names `Self`, which `intern_struct()` rejects.
///
/// Trigger: `struct S<T: Clone + AsRef<R1<Self>>> { f0: T, f1: R1<(Self, T)> }` nested in a scope:
/// E0277 `T: AsRef<R1<S<T>>>` in the copy.
/// Cause: the entry `R1<Self>` in the bound is for any type, and its context has no generic, so the
/// check of its bounds found none.
/// Fix: such an entry in a predicate is checked with the context of the type of `Self`, as
/// `intern_struct()` does: `BoundCycle`.
#[test]
fn f51_a_nested_item_with_a_bound_that_names_a_leaked_type_is_rejected() {
    let items: Vec<Item> = vec![
        parse_quote!(
            pub struct S<T: Clone + AsRef<R1<Self>>> {
                pub f0: T,
                pub f1: R1<(Self, T)>,
            }
        ),
        // A where predicate, and no entry that uses `T`.
        parse_quote!(
            pub struct S<T>(pub T)
            where
                T: AsRef<R1<Self>>;
        ),
        parse_quote!(
            pub enum E<T: AsRef<R1<Self>>> {
                A(T, R1<(Self, T)>),
            }
        ),
    ];
    let message = "`R1<Self>` is in a bound or where predicate, and a bound of its generics \
                   names a leaked type";
    for item in &items {
        let what = format!("`{}`", s(item));
        let result = nested_analysis(item);
        let errors = result.errors();
        assert_eq!(errors.len(), 1, "{}", what);
        assert_eq!(errors[0].reason, Reason::BoundCycle, "{}", what);
        assert_eq!(errors[0].message, message, "{}", what);
    }
    // `intern_struct()` reports the same.
    let item: ItemStruct = parse_quote!(
        pub struct S<T: Clone + AsRef<R1<Self>>> {
            pub f0: T,
            pub f1: R1<(Self, T)>,
        }
    );
    let mut leaker = common::std_leaker();
    leaker.intern_struct(&item);
    let direct = leaker.into_referrer();
    assert_eq!(direct.errors().len(), 1);
    assert_eq!(direct.errors()[0].message, message);

    // Controls: a bound that names `Self` without a leaked type is accepted, as F42 says.
    let item: Item = parse_quote!(
        pub struct S<T: Clone + AsRef<Self>> {
            pub f0: T,
            pub f1: R1<(Self, T)>,
        }
    );
    let referrer = assert_accepted(&item, nested_analysis(&item).finished());
    let entries: Vec<String> = common::type_texts(&referrer);
    assert_eq!(entries, ["R1 < (Self , T) >"]);
}

// ── F52 ──────────────────────────────────────────────────────────────────────

/// F52 (fixed): an unrelated error made the optional entries of a trait's predicates entries.
///
/// Trigger: `trait Tr<T> where T: Fn(&::ext::B2<T, ::ext::B0>) -> u8 { type A0; fn m<Y>(&self)
/// where Y: RelTr<Self::A0>; }`, `::ext` not allowed: the copy replaced `::ext::B0`, and the host's
/// impl failed (E0277).
/// Cause: `Self::A0` in a predicate is resolved with the bounds as written, so `::ext::B0` must
/// stay (F17); but `RelTr<..>` is an error copied whole, and the visit that keeps `B0` did not run
/// inside it.
/// Fix: the probe inside the part keeps what its `Self` and `Self::A` make not optional.
/// Limitation: a part with no relative path to probe for is not probed.
#[test]
fn f52_an_unrelated_error_does_not_make_an_optional_entry_of_the_predicate() {
    let item = |method: &str| -> ItemTrait {
        let method: proc_macro2::TokenStream = method.parse().unwrap();
        parse_quote!(
            pub trait Tr<T>
            where
                T: ::core::ops::Fn(&::ext::B2<T, ::ext::B0>) -> u8,
            {
                type A0;
                #method
            }
        )
    };
    let entries = |method: &str| -> (usize, Vec<String>) {
        let mut leaker = common::std_leaker();
        leaker.intern_trait(&item(method));
        let result = leaker.into_referrer();
        (
            result.errors().len(),
            common::type_texts(&result.recovered()),
        )
    };
    // The error is `RelTr<Self::A0>`, and `Self::A0` in it is resolved by the host: no entry.
    assert_eq!(
        entries("fn m<Y>(&self) where Y: RelTr<Self::A0>;"),
        (1, vec![])
    );
    // The same without the error.
    assert_eq!(
        entries("fn m<Y>(&self) where Y: ::core::convert::Into<Self::A0>;"),
        (0, vec![])
    );
    // Controls: nothing resolves `Self::A0`, the host has the predicate as it is in the trait and
    // the optional entry is one.
    assert_eq!(
        entries("fn m<Y>(&self) where Y: RelTr<u8>;"),
        (1, vec![":: ext :: B0".to_string()])
    );
    assert_eq!(entries(""), (0, vec![":: ext :: B0".to_string()]));
    // The path of the part allowed in the config: it is not an error, and `Self::A0` is visited.
    let config = Rules::new()
        .primitive()
        .prelude()
        .or_if(starts_with(parse_quote!(RelTr)));
    let mut leaker = Leaker::with_rule(config);
    leaker.intern_trait(&item("fn m<Y>(&self) where Y: RelTr<Self::A0>;"));
    let result = leaker.into_referrer();
    assert!(result.errors().is_empty());
    assert!(common::type_texts(&result.clean()).is_empty());
}

// ── F53 ──────────────────────────────────────────────────────────────────────

/// The generics of the Repeater impl of the entry `entry` of `referrer`, and its type, as text.
fn f53_declared(result: &Referrer, entry: &str) -> (String, String) {
    let referrer = result.clone().clean();
    let ix = common::types(&referrer)
        .position(|ty| s(ty) == entry)
        .unwrap();
    let r = common::impls(result, &common::projection(repeater(), 3)).remove(ix);
    (with_where(&r.generics), s(&r.self_ty))
}

/// F53 (fixed): the parameter for the implementor was declared after the const parameters.
///
/// Trigger: `trait Tr<'a, T: 'a, const N: usize> { fn f(&self, x: &'a Wrap<T, N>); }` with an impl
/// that declares `__S`: `impl<'a, T, const N: usize, __S: ?Sized>` is rejected before rustc 1.59
/// (the MSRV is 1.56).
/// Fix: `repeater_impls()` declares the parameter after the lifetimes and types, before the first
/// const parameter.
#[test]
fn f53_the_parameter_for_the_implementor_is_declared_before_the_const_parameters() {
    let analyze = |item: Item| assert_accepted(&item, analyze_in(common::std_leaker(), &item)).1;
    let declared = |generics: Generics| with_where(&generics);
    // A trait: an entry for `()`, and one for the implementor (`Self::Out` is bound by it).
    let result = analyze(parse_quote! {
        trait Tr<'a, T: 'a, const N: usize> {
            type Out;
            fn f(&self, x: &'a Wrap<T, N>) -> Rel<Self::Out, N>;
        }
    });
    let any = "& 'a Wrap < T , N >";
    let implementor = "Rel < Self :: Out , N >";
    let (generics, self_ty) = f53_declared(&result, any);
    assert_eq!(generics, declared(parse_quote!(<'a, T, const N: usize>)));
    assert_eq!(self_ty, "()");
    let (generics, self_ty) = f53_declared(&result, implementor);
    assert_eq!(
        generics,
        declared(parse_quote!(<
            'a,
            T,
            __S: ?::core::marker::Sized + Tr<'a, T, N>,
            const N: usize
        >))
    );
    assert_eq!(self_ty, "__S");
    // A struct: an entry for `()`, and one for the type; neither declares a parameter.
    let result = analyze(parse_quote! {
        struct S<'a, T: 'a, const N: usize> { a: &'a Wrap<T, N>, b: Rel<Self, N> }
    });
    let (generics, self_ty) = f53_declared(&result, any);
    assert_eq!(generics, declared(parse_quote!(<'a, T, const N: usize>)));
    assert_eq!(self_ty, "()");
    let (generics, self_ty) = f53_declared(&result, "Rel < Self , N >");
    assert_eq!(generics, declared(parse_quote!(<'a, T, const N: usize>)));
    assert_eq!(self_ty, "S < 'a , T , N >");
    // A nested struct whose bound names its own `Self`: the impl is for any type that holds it.
    let result = nested_analysis(&parse_quote! {
        pub struct S<T: AsRef<Self>, const N: usize>(T, Wrap<T, N>);
    });
    let (generics, self_ty) = f53_declared(&result, "Wrap < T , N >");
    assert_eq!(
        generics,
        declared(parse_quote!(<T: AsRef<__S>, __S: ?::core::marker::Sized, const N: usize>))
    );
    assert_eq!(self_ty, "__S");
}

// ── F54 ──────────────────────────────────────────────────────────────────────

/// F54 (fixed): serializing a Referrer panicked for an entry headed by `::crate`, `::self`,
/// `::super` or `::Self`.
///
/// Trigger: `struct S { a: ::crate::X }` (the Leaker accepts it; rustc rejects it later): the
/// entry's crate list held `crate`, and `r#crate` panics.
/// Fix: the Referrer has no crate list any more. The test keeps the round trip.
#[test]
fn f54_an_entry_headed_by_a_path_keyword_serializes() {
    for head in ["crate", "self", "super", "Self"] {
        let head: Ident = Ident::new(head, proc_macro2::Span::call_site());
        let items: Vec<(ItemStruct, &str)> = vec![
            (parse_quote!(struct S { a: ::#head::X }), "a path"),
            // A real crate next to it.
            (
                parse_quote!(struct S { a: ::#head::X<::p::Y> }),
                "a path with a crate",
            ),
            // The tokens of a macro, in which paths are not parsed.
            (
                parse_quote!(
                    struct S {
                        a: ::q::m!(::#head::X, ::p::Y),
                    }
                ),
                "a macro",
            ),
        ];
        for (item, what) in items {
            let what = format!("`{}` ({})", s(&item), what);
            let mut leaker = common::std_leaker();
            leaker.intern_struct(&item);
            let result = leaker.into_referrer();
            let tokens = template_quote::ToTokens::to_token_stream(&result);
            let referrer = result.clean();
            assert!(!referrer.is_empty(), "{}", what);
            // The tokens parse back to the same Referrer.
            let read = parse2::<Referrer>(tokens).unwrap();
            assert_eq!(read.clean(), referrer, "{}", what);
        }
    }
}

// ── F56 ──────────────────────────────────────────────────────────────────────

/// What the Leaker finds in `source`, a struct or an enum, under `Rules::primitive()`: each error's
/// cause, then the entries. `check_values` on and off must not matter.
fn f56_read(source: &str) -> (Vec<String>, Vec<String>) {
    let item: Item = parse_str(source).unwrap();
    let mut found = Vec::new();
    for check_values in [false, true] {
        let mut leaker = Leaker::with_rule(Rules::new().primitive().bare_types());
        leaker.check_values = check_values;
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        // A path in a value is no type; a macro in an array length is a type's expression that no
        // impl can write.
        let reason = if source.contains("[u8; two!()]") {
            Reason::Unreadable
        } else {
            Reason::NotAType
        };
        assert!(
            result.errors().iter().all(|error| error.reason == reason),
            "{}",
            source
        );
        let errors = result.errors().iter().map(|e| s(&e.syntax)).collect();
        let entries = result.recovered().iter().map(|(_, ty, _)| s(ty)).collect();
        found.push((errors, entries));
    }
    let read = found.pop().unwrap();
    assert_eq!(found.pop().unwrap(), read, "{}", source);
    read
}

/// F56 (fixed): a relative macro or struct literal in an enum discriminant or a const parameter's
/// default was no error, and a local binding there was one.
///
/// Trigger: `enum E { B = two!() }` and `struct S<const N: usize = { Rel { a: 1 }.a }>(..)` gave no
/// error; `enum E { B = { let x: Rel = 1; x } }` reported `x`.
/// Fix: the value walk reads both, with or without `check_values`: a binding, item, generic or
/// `Self` is local; a relative macro, struct literal, function or constant is `NotAType`; a type in
/// a type position is leaked.
#[test]
fn f56_a_discriminant_and_the_default_of_a_const_parameter_are_read_like_a_value() {
    // The source, the causes of the errors, the entries.
    let cases: &[(&str, &[&str], &[&str])] = &[
        // The macro and the struct literal are errors.
        ("enum E { B = two!() }", &["two !"], &[]),
        ("enum E { B = 1 + two!() }", &["two !"], &[]),
        ("enum E { A = 1, B = { two!() } }", &["two !"], &[]),
        (
            "struct S<const N: usize = { two!() }>([u8; N]);",
            &["two !"],
            &[],
        ),
        ("enum E { B = Rel { a: 1 }.a }", &["Rel"], &[]),
        (
            "struct S<const N: usize = { Rel { a: 1 }.a }>([u8; N]);",
            &["Rel"],
            &[],
        ),
        // A binding is local: a `let`, a closure parameter, a `match` arm, an item of the block.
        // The types in their type positions are leaked.
        ("enum E { B = { let x: Rel = 1; x } }", &[], &["Rel"]),
        ("enum E { B = (|x: u8| x)(1) as isize }", &[], &[]),
        ("enum E { B = match 2 { y => y } }", &[], &[]),
        ("enum E { B = { let (a, b) = (1, 2); a + b } }", &[], &[]),
        ("enum E { B = { const K: u8 = 1; K as isize } }", &[], &[]),
        (
            "struct S<const N: usize = { let x = 1; x }>([u8; N]);",
            &[],
            &[],
        ),
        (
            "struct S<const N: usize = { (|x: usize| x)(1) }>([u8; N]);",
            &[],
            &[],
        ),
        // Controls: what was right stays.
        ("enum E { B = REL }", &["REL"], &[]),
        ("enum E { B = ::m::two!() }", &[], &[]),
        ("struct S([u8; two!()]);", &["two !"], &[]),
        // A binding in an array length is local too (F110): the array names nothing relative.
        ("struct S([u8; { let x = 1; x }]);", &[], &[]),
        ("enum E { B = 1 as Rel }", &[], &["Rel"]),
        ("enum E { B = <Rel as ::p::Tr>::N }", &[], &["Rel"]),
        // The path is written as it is, and the type in its arguments is leaked, as it is of an
        // absolute path (the next case).
        (
            "enum E { B = rel_fn::<Rel2>() }",
            &["rel_fn :: < Rel2 >"],
            &["Rel2"],
        ),
        ("enum E { B = ::p::f::<Rel2>() }", &[], &["Rel2"]),
        (
            "enum E { B = match 1 { Rel::A => 1, _ => 2 } }",
            &["Rel :: A"],
            &[],
        ),
        // The trait of a qualified path is the cause, and its self type an entry.
        (
            "enum E { B = <::p::S as Rel>::N }",
            &["Rel"],
            &[":: p :: S"],
        ),
    ];
    for (source, causes, entries) in cases {
        let (errors, found) = f56_read(source);
        assert_eq!(&errors, causes, "{}", source);
        assert_eq!(&found, entries, "{}", source);
    }

    // The error is the one of a relative path: its headline and note.
    let item: ItemEnum = parse_quote!(
        enum E {
            B = two!(),
        }
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive());
    leaker.intern_enum(&item);
    let err = assert_rejected(
        &item,
        leaker.into_referrer().finished(),
        &["`two!` is a macro, and a Repeater carries types only"],
    );
    assert_eq!(
        all_notes(&err),
        ["it is in the discriminant of `B`, which the copy writes as it is"]
    );
    let item: ItemStruct = parse_quote!(
        struct S<const N: usize = { Rel { a: 1 }.a }>([u8; N]);
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive());
    leaker.intern_struct(&item);
    let err = assert_rejected(
        &item,
        leaker.into_referrer().finished(),
        &["`Rel` is a path in a value, and a Repeater carries types only"],
    );
    assert_eq!(
        all_notes(&err),
        ["it is in the default of `N`, which the copy writes as it is"]
    );

    // `Self` is read as in a value of `check_values`: no error, no entry.
    let item = "enum E { B = Self::K }";
    assert_eq!(f56_read(item), (vec![], vec![]));
}

// ── F57 ──────────────────────────────────────────────────────────────────────

/// The primitive names that `tokens` (`Leaker::assertions()`) checks, in order.
fn f57_names(tokens: proc_macro2::TokenStream) -> Vec<String> {
    let mut names = Vec::new();
    for token in tokens {
        match token {
            proc_macro2::TokenTree::Group(group) => names.extend(f57_names(group.stream())),
            proc_macro2::TokenTree::Ident(ident) => {
                let ident = ident.to_string();
                let name = ident.strip_prefix("__type_leak_assert_");
                names.extend(
                    name.and_then(|name| name.strip_suffix("_is_primitive"))
                        .map(str::to_string),
                );
            }
            _ => (),
        }
    }
    names
}

/// The primitive names that `source`'s assertions check under `Rules::primitive()`: the same with a
/// rule that drops every error whose cause is no bare path.
fn f57_assertions(source: &str, check_values: bool) -> Vec<String> {
    let item: Item = parse_str(source).unwrap();
    let mut leaker = Leaker::with_rule(Rules::new().primitive());
    leaker.check_values = check_values;
    leaker.check_bodies = check_values;
    common::intern_item(&mut leaker, &item);
    let text = leaker.into_referrer().assertions().to_string();
    let config = Rules::new()
        .primitive()
        .or_if(|cause| common::bare_path(cause).is_none());
    let mut leaker = Leaker::with_rule(config);
    leaker.check_values = check_values;
    leaker.check_bodies = check_values;
    common::intern_item(&mut leaker, &item);
    assert_eq!(
        text,
        leaker.into_referrer().assertions().to_string(),
        "{}",
        source
    );
    f57_names(text.parse().unwrap())
}

/// F57 (fixed): `Leaker::assertions()` left out the primitive names in a part copied as written.
///
/// Trigger: `struct A { a: Rel<'_, u8> }` (also `&dyn RelTr<u8>`, `T: Into<u32>`) with
/// `Rules::primitive()`: no assertion for `u8`, which the copy writes as it is.
/// Cause: a conflicting type is copied whole and its components' primitive names were dropped; a
/// conflicting bound or value path was not visited at all.
/// Fix: a part keeps the primitive names it is copied with: its components' and those of the types
/// leaked whole in it, or, for a bound or value path, those of its syntax.
#[test]
fn f57_the_primitive_names_in_a_part_copied_as_written_are_asserted() {
    let cases: &[(&str, &[&str])] = &[
        // The three of the trigger.
        ("struct A { a: Rel<'_, u8> }", &["u8"]),
        ("struct A { a: &dyn RelTr<u8> }", &["u8"]),
        ("struct A<T: Into<u32>> { a: T }", &["u32"]),
        // In order of appearance, at any depth of the part.
        (
            "struct A { a: Rel<'_, ::core::option::Option<(u8, u16)>> }",
            &["u8", "u16"],
        ),
        (
            "struct A<T: Into<(u32, u16)> + From<u8>> { a: T }",
            &["u32", "u16", "u8"],
        ),
        // A path in a where predicate.
        ("struct A<T> where T: Into<u32> { a: T }", &["u32"]),
        // Only the part: the entry beside it, and the types it holds, assert nothing.
        ("struct A { a: Rel<'_, u8>, b: Rel2<u16> }", &["u8"]),
        ("struct A { a: Rel<u8>, b: Wrap<Rel2<u16>> }", &[]),
        ("struct A { a: [u8; size_of::<u16>()] }", &[]),
        // The same without an error: copied, so assumed.
        ("struct A { a: ::core::option::Option<u8> }", &["u8"]),
    ];
    for (source, names) in cases {
        assert_eq!(&f57_assertions(source, false), names, "{}", source);
    }
    // Nothing is assumed where `u8` is a relative path, which the error tells.
    let item: ItemStruct = parse_quote!(
        struct A {
            a: Rel<'_, u8>,
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_struct(&item);
    assert!(f57_names(leaker.into_referrer().assertions()).is_empty());

    // The path of a value that is a part, with `check_values` or not (a discriminant, the default
    // of a const parameter).
    let value_cases: &[(&str, bool, &[&str])] = &[
        (
            "trait Tr { fn f(&self) { rel_fn::<u8>(); } }",
            true,
            &["u8"],
        ),
        (
            "trait Tr { const C: usize = rel_fn::<u16>(); }",
            true,
            &["usize", "u16"],
        ),
        ("enum E { B = rel_fn::<u8>() }", false, &["u8"]),
        ("enum E { B = rel_fn::<u8>() }", true, &["u8"]),
        (
            "struct S<const N: usize = { rel_fn::<u32>() }>([u8; N]);",
            false,
            &["usize", "u32", "u8"],
        ),
        ("trait Tr { fn f(&self) { rel_fn::<Rel>(); } }", true, &[]),
    ];
    for (source, check_values, names) in value_cases {
        assert_eq!(&f57_assertions(source, *check_values), names, "{}", source);
    }

    // The self type of an impl is not analyzed (the copy writes its own header): it asserts
    // nothing, whatever its bounds name.
    let item: ItemImpl = parse_quote!(
        impl<T: Clone> ::p::Tr for Rel<u8, T>
        where
            Self: ::core::marker::Sized,
            T: AsRef<Self>,
        {
        }
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive());
    leaker.intern_impl(&item);
    let referrer = leaker.into_referrer();
    assert!(f57_names(referrer.assertions()).is_empty());
    // A type that names a `Self` where it has no meaning is copied as written, and keeps its
    // names.
    let mut leaker = Leaker::with_rule(Rules::new().primitive());
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Rel<u8, Self>))
    });
    assert_eq!(f57_names(leaker.into_referrer().assertions()), ["u8"]);
    // Control: the same type without `Self` is an entry, and asserts nothing.
    let mut leaker = Leaker::with_rule(Rules::new().primitive());
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(Rel<u8>))
    });
    assert!(f57_names(leaker.into_referrer().assertions()).is_empty());
}

// ── F58 ──────────────────────────────────────────────────────────────────────

/// What `intern_impl()` and the scope are compared by: the serialized Referrer, and the errors'
/// headlines and helps (for a readable failure).
fn f58_snapshot(result: Referrer) -> (String, Vec<String>, Vec<String>) {
    let errors = result.errors();
    let messages = errors.iter().map(|e| e.message.clone()).collect();
    (s(&result), messages, all_helps(errors))
}

/// `item` analyzed by `intern_impl()`.
fn f58_interned(item: &ItemImpl) -> (String, Vec<String>, Vec<String>) {
    let mut leaker = common::std_leaker();
    leaker.intern_impl(item);
    f58_snapshot(leaker.into_referrer())
}

/// The walk of syn over `item` (`syn::visit::visit_item_impl()`) without the self type, which the
/// Leaker does not analyze.
fn f58_walk<A: Allow>(view: &mut View<'_, '_, A>, item: &ItemImpl) {
    view.visit_generics(&item.generics);
    if let Some((_, path, _)) = &item.trait_ {
        view.visit_path(path);
    }
    for member in &item.items {
        view.visit_impl_item(member);
    }
}

/// `item` analyzed by `enter_impl()` with the trait of the impl, and the walk of the impl.
fn f58_entered(item: &ItemImpl) -> (String, Vec<String>, Vec<String>) {
    let trait_ = item.trait_.as_ref().map(|(_, path, _)| path);
    let mut leaker = common::std_leaker();
    leaker.enter_impl(&item.generics, &item.self_ty, trait_, |view| {
        f58_walk(view, item)
    });
    f58_snapshot(leaker.into_referrer())
}

/// F58 (fixed): `enter_impl()` could not say whether the impl is inherent or of which trait.
///
/// Trigger: `impl S { fn f<'a>(&self, x: Wrap<'a>) -> &'a u8 { .. } }` walked in `enter_impl()`
/// gave E0195 and no entry, while `intern_impl()` accepts it; `impl RelTr for S {}` had no error,
/// and the help for `Self::A` named a placeholder.
/// Fix: `enter_impl(generics, self_ty, trait_: Option<&Path>, f)`: `None` is inherent (methods not
/// compared), `Some(path)` is the trait.
/// The Referrer of `item` entered by `Leaker::enter_impl()`, or by `View::enter_impl()` in a scope
/// around it (`nested`), with the trait `trait_`, and walked if `walk`.
fn f58_impl_scope(nested: bool, item: &ItemImpl, trait_: Option<&Path>, walk: bool) -> Referrer {
    let mut leaker = common::std_leaker();
    if nested {
        leaker.enter_generics(&Generics::default(), |view| {
            view.enter_impl(&item.generics, &item.self_ty, trait_, |view| {
                if walk {
                    f58_walk(view, item)
                }
            });
        });
    } else {
        leaker.enter_impl(&item.generics, &item.self_ty, trait_, |view| {
            if walk {
                f58_walk(view, item)
            }
        });
    }
    leaker.into_referrer()
}

#[test]
fn f58_enter_impl_is_told_the_trait_of_the_impl() {
    // Each check holds for `Leaker::enter_impl()` and for `View::enter_impl()`.
    for nested in [false, true] {
        // The inherent impl: no error, one entry (`u8` is allowed, the self type is no entry).
        let item: ItemImpl = parse_quote!(
            impl S {
                fn f<'a>(&self, x: Wrap<'a>) -> &'a u8 {
                    todo!()
                }
            }
        );
        let result = f58_impl_scope(nested, &item, None, true);
        assert!(result.errors().is_empty(), "{}: {}", nested, s(&result));
        let entries: Vec<String> = result
            .finished()
            .unwrap()
            .iter()
            .map(|(_, ty, _)| s(ty))
            .collect();
        assert_eq!(entries, ["Wrap < 'a >"], "{}", nested);
        // The same method in an impl of a trait is compared with the trait's signature: E0195.
        let item: ItemImpl = parse_quote!(
            impl ::p::Tr for S {
                fn f<'a>(&self, x: Wrap<'a>) -> &'a u8 {
                    todo!()
                }
            }
        );
        let trait_ = item.trait_.as_ref().map(|(_, path, _)| path);
        let reasons: Vec<Reason> = f58_impl_scope(nested, &item, trait_, true)
            .errors()
            .iter()
            .map(|e| e.reason)
            .collect();
        assert_eq!(reasons, [Reason::UnconstrainedLifetime], "{}", nested);
        // The path of the trait is checked on entering the scope.
        let item: ItemImpl = parse_quote!(impl RelTr for S {});
        let trait_ = item.trait_.as_ref().map(|(_, path, _)| path);
        let result = f58_impl_scope(nested, &item, trait_, false);
        assert_eq!(
            messages(result.errors()),
            "`RelTr` is a trait path, and a Repeater carries types only",
            "{}",
            nested
        );
        // The help for `Self::A` names the trait.
        let item: ItemImpl = parse_quote!(
            impl ::p::Tr for S {
                type A = u8;
                fn f(&self) -> Wrap<Self::A> {
                    todo!()
                }
            }
        );
        let trait_ = item.trait_.as_ref().map(|(_, path, _)| path);
        let result = f58_impl_scope(nested, &item, trait_, true);
        let helps = all_helps(result.errors());
        assert_eq!(helps.len(), 1, "{}: {}", nested, s(&result));
        assert_eq!(
            helps[0], "replace `Self::A` with `<Self as ::p::Tr>::A`",
            "{}",
            nested
        );
    }
}

/// F58: `enter_impl()` with the trait and the walk of the impl gives what `intern_impl()` gives,
/// for inherent and trait impls, with a method lifetime or a `Self::A`.
#[test]
fn f58_the_scope_of_an_impl_gives_what_intern_impl_gives() {
    let impls: Vec<ItemImpl> = vec![
        // Inherent.
        parse_quote!(impl S {}),
        parse_quote!(
            impl<T> S<T>
            where
                T: Clone,
            {
                fn g(&self) -> Wrap<T> {
                    todo!()
                }
            }
        ),
        parse_quote!(impl S { fn f<'a>(&self, x: Wrap<'a>) -> &'a u8 { todo!() } }),
        parse_quote!(
            impl<'b> S<'b> {
                fn f<'a>(&self, x: &'a Rel<'b>) -> Rel2<'a> {
                    todo!()
                }
            }
        ),
        parse_quote!(impl S { const C: Rel = todo!(); }),
        parse_quote!(impl ::p::S { fn f(&self, x: Wrap<Self>) {} }),
        parse_quote!(
            impl<T> S<T> {
                fn f(&self) -> Wrap<<Self as ::p::Tr>::A> {
                    todo!()
                }
            }
        ),
        // A trait with an absolute path.
        parse_quote!(impl ::p::Tr for S {}),
        parse_quote!(
            impl<T> ::p::Tr<Rel<T>, Rel2> for S<T> {}
        ),
        parse_quote!(
            impl<T> ::p::Tr<T, Rel<T>> for ::p::S<T> where T: ::p::Bound<Rel2> {}
        ),
        parse_quote!(impl ::p::Tr for S { fn f<'a>(&self, x: Wrap<'a>) -> &'a u8 { todo!() } }),
        parse_quote!(impl ::p::Tr for S { type A = Rel; fn f(&self) -> Wrap<Self::A> { todo!() } }),
        parse_quote!(
            impl<T> ::p::Tr<T> for S<T> {
                type A = u8;
                fn f(&self) -> Wrap<Self::A> {
                    todo!()
                }
            }
        ),
        parse_quote!(impl ::p::Tr for ::p::S { fn f(&self, x: Rel<Self>) { todo!() } }),
        // A trait with a relative path.
        parse_quote!(impl RelTr for S {}),
        parse_quote!(
            impl<T> RelTr<Rel<T>> for S<T> {}
        ),
        parse_quote!(impl m::RelTr<Rel> for S { fn f(&self) -> Wrap<Self::A> { todo!() } }),
        parse_quote!(impl RelTr for ::p::S { fn f<'a>(&self, x: Wrap<'a>) -> &'a u8 { todo!() } }),
        // A bound that names `Self`, where the self type has no entry.
        parse_quote!(
            impl<T> ::p::Tr<T> for u8 where T: AsRef<Self> {}
        ),
        parse_quote!(
            impl<T: ::p::Bound<Rel<Self>>> ::p::Tr<T> for u8 {}
        ),
    ];
    let mut errors = 0;
    for item in &impls {
        let interned = f58_interned(item);
        let entered = f58_entered(item);
        assert_eq!(interned, entered, "`{}`", s(item));
        errors += interned.1.len();
    }
    // The impls with an error are compared with it, not only the clean ones.
    assert!(errors >= 8, "{}", errors);
}

/// F58 (fixed): the walk of a whole impl in `enter_impl()` did not cut the entries of the self type
/// of an impl whose bound names `Self`.
///
/// Trigger: `impl<T> ::p::S<Rel<T>> where T: AsRef<Self> {}`: `intern_impl()` reported `Rel<T>`
/// (`BoundCycle`, E0391) and copied an optional self type as written;
/// `syn::visit::visit_item_impl(view, &item)` reported only the bound's `Self`, and `::p::S<T>` was
/// an optional entry.
/// Fix: first the scope cut the self type at its end; since the self-type step neither
/// `intern_impl()` nor `enter_impl()` analyzes the self type: no error and no entry.
#[test]
fn f58_the_walk_in_the_scope_does_not_cut_the_self_type_of_the_impl() {
    let analyze = |item: &ItemImpl, interned: bool| -> Referrer {
        let mut leaker = common::std_leaker();
        if interned {
            leaker.intern_impl(item);
        } else {
            leaker.enter_impl(&item.generics, &item.self_ty, None, |view| {
                f58_walk(view, item)
            });
        }
        leaker.into_referrer()
    };
    for item in [
        parse_quote!(
            impl<T> ::p::S<Rel<T>> where T: AsRef<Self> {}
        ),
        parse_quote!(
            impl<T> ::p::S<T> where T: AsRef<Self> {}
        ),
    ] {
        let item: ItemImpl = item;
        for interned in [true, false] {
            let referrer = analyze(&item, interned);
            assert!(referrer.errors().is_empty(), "{}", s(&item));
            assert!(referrer.is_empty(), "{}", s(&item));
        }
    }
}

// ── F59 and F60 ──────────────────────────────────────────────────────────────

/// `given` completed for an impl of an item with the parameters `params`, as `complete_args()` does
/// it in a scope where every path is allowed as written, so a default is what it says.
fn complete_args_of(
    params: &Punctuated<GenericParam, Token![,]>,
    given: &[GenericArgument],
) -> std::result::Result<Vec<GenericArgument>, DigitProjectionError> {
    let generics = Generics {
        params: params.clone(),
        ..Default::default()
    };
    common::complete_generics(&generics, given)
}

/// The entries of `trait Tr<'a, T, U = Rel2<T>>`, which use `'a`, `T` and `U` (and `T` alone), and
/// the context of the trait.
fn f59_trait() -> (ItemTrait, Referrer, ContextId) {
    let tr: ItemTrait = parse_quote! {
        trait Tr<'a, T, U = Rel2<T>> {
            type Item;
            fn f(&self, x: &'a T) -> Wrap<'a, T, U>;
            fn g(&self) -> Rel<U>;
            fn h(&self) -> Rel3<T>;
        }
    };
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&tr);
    (tr, leaker.into_referrer().clean(), context)
}

/// F59 (fixed): the arguments of a use site were taken by position and nothing was checked.
///
/// Trigger: `trait Tr<'a, T, U = Rel2<T>>` with `impl Tr<'static, Item = u8, u8>`: `Rel<U>` was
/// encoded as `(u8,)`, `T`'s argument; too many arguments or a wrong kind were taken as they came.
/// Fix: `complete_args()` fails with `UnexpectedArgument` (too many, or the wrong kind) or
/// `MissingArgument`; a binding is no argument. A name with no argument stays.
#[test]
fn f59_the_arguments_of_a_use_site_are_checked_against_the_parameters() {
    let (tr, referrer, context) = f59_trait();
    let params = &tr.generics.params;
    let g = entry_index(&referrer, "Rel < U >");
    let h = entry_index(&referrer, "Rel3 < T >");
    let f = entry_index(&referrer, "Wrap < 'a , T , U >");
    // The arguments as written: completed (the default is written through the Repeater, and the
    // parameters before it are replaced), then written at the site.
    let written = |ix: usize, args: &[&str]| {
        let completed = common::completed_args(&referrer, context, &tr.generics, &arguments(args))?;
        common::repeater_args(
            common::entry(&referrer, ix),
            common::answers(params, &completed),
            None,
        )
    };
    // The arguments as completed.
    let encode = |ix: usize, args: &[&str]| {
        let args = arguments(args);
        common::repeater_args(
            common::entry(&referrer, ix),
            common::answers(params, &args),
            None,
        )
    };
    let unexpected =
        |result: std::result::Result<Type, DigitProjectionError>, arg: &str| match result {
            Err(DigitProjectionError::UnexpectedArgument(found)) => assert_eq!(s(&*found), arg),
            other => panic!("{:?}, not an unexpected `{}`", other, arg),
        };

    // The arguments as written, with a binding: it was `(u8,)` for `Rel<U>`. A binding is no
    // argument, so `U` takes its default, `Rel2<u8>` through the Repeater.
    // (`Rel2<T>` needs no `Self`: the host of its call is `()`.)
    let call = common::entry_path(
        &common::repeater(),
        0,
        common::entry_id_at(&referrer, entry_index(&referrer, "Rel2 < T >")),
        &parse_quote!(()),
        quote!(u8,),
    );
    assert_eq!(
        common::compact(&written(g, &["'static", "Item = u8", "u8"]).unwrap()),
        common::compact(&quote!((#call,)))
    );
    assert_eq!(
        written(h, &["'static", "Item = u8", "u8"]).unwrap(),
        parse_quote!((u8,))
    );
    // Too many.
    unexpected(written(g, &["'static", "u8", "u16", "u32"]), "u32");
    unexpected(written(g, &["'static", "'static", "u8", "u16"]), "'static");
    unexpected(written(g, &["'static", "u8", "u16", "'x"]), "'x");
    // A parameter with no default and no argument is missing.
    assert!(matches!(
        written(g, &["'static"]),
        Err(DigitProjectionError::MissingArgument(_))
    ));
    assert!(matches!(
        written(g, &[]),
        Err(DigitProjectionError::MissingArgument(_))
    ));

    // The right arguments, as before.
    assert_eq!(
        encode(g, &["'static", "u8", "u16"]).unwrap(),
        parse_quote!((u16,))
    );
    assert_eq!(
        encode(f, &["'static", "u8", "u16"]).unwrap(),
        parse_quote!((&'static (), u8, u16))
    );
    // They may stop early: an entry that uses what is given is encoded, and a name that has no
    // answer stays.
    assert_eq!(encode(h, &["'static", "u8"]).unwrap(), parse_quote!((u8,)));
    assert_eq!(encode(g, &["'static", "u8"]).unwrap(), parse_quote!((U,)));
    assert_eq!(encode(g, &[]).unwrap(), parse_quote!((U,)));
    // The scope of the analysis has no root parameter.
    assert_eq!(
        common::repeater_args(common::entry(&referrer, g), common::identity(), None).unwrap(),
        parse_quote!((U,))
    );

    // The arguments of the generics of an entry are what the encoder is given.
    let args = arguments(&["'static", "u8"]);
    let generic_args = common::generic_args(
        &common::entry(&referrer, h).generics,
        common::answers(params, &args),
    )
    .unwrap();
    assert_eq!(generic_args, [parse_quote!(u8)]);
}

/// F59: a const parameter takes a const argument, a block, or a bare identifier (syn parses it as a
/// type); anything else is `UnexpectedArgument`.
#[test]
fn f59_a_const_parameter_takes_a_const_a_block_or_an_identifier() {
    let tr: ItemTrait = parse_quote!(
        trait Tr<'a, const N: usize> {
            fn f(&self) -> Wrap<'a, N>;
        }
    );
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    let encode = |args: &[&str]| {
        let args = arguments(args);
        common::repeater_args(
            common::entry(&referrer, 0),
            common::answers(&tr.generics.params, &args),
            None,
        )
        .map(|ty| s(&ty))
    };
    for (written, encoded) in [
        ("3", "(& 'x () , [() ; { 3 }])"),
        ("{ 1 + 1 }", "(& 'x () , [() ; { 1 + 1 }])"),
        ("M", "(& 'x () , [() ; { M }])"),
    ] {
        assert_eq!(encode(&["'x", written]).unwrap(), encoded, "{}", written);
    }
    // `complete_args()` refuses another kind of argument, and a third argument.
    let complete = |args: &[&str]| common::complete_generics(&tr.generics, &arguments(args));
    for written in ["Vec<u8>", "::m::M", "&u8"] {
        match complete(&["'x", written]) {
            Err(DigitProjectionError::UnexpectedArgument(found)) => {
                assert_eq!(s(&*found).replace(' ', ""), written)
            }
            other => panic!("{}: {:?}", written, other),
        }
    }
    assert!(matches!(
        complete(&["'x", "3", "4"]),
        Err(DigitProjectionError::UnexpectedArgument(_))
    ));
}

/// F60 (fixed): a macro had no way to write the copy's non-entry types with the use site's
/// arguments.
///
/// Trigger: `t: T` in `impl Tr<u8> for ..` stays as written, and each macro wrote its own
/// substitution, with gaps (lifetimes, consts, `Self`, a trait object behind a reference).
/// Fix: the `Substitute` of `complete_args()` writes a type in one pass: each name replaced by its
/// argument, never again; a trait object with several bounds is parenthesized behind a pointer.
#[test]
fn f60_a_type_is_written_at_the_use_site() {
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!('a, T, const N: usize);
    // The site: the arguments of the root parameters (none: the scope of the analysis).
    let site = |args: &[&str]| arguments(args);
    let write = |site: &[GenericArgument], ty: Type| {
        s(&common::substitute_type(&ty, common::answers(&params, site), None).unwrap())
    };
    let given = site(&["'static", "Vec<u8>", "3"]);

    // Lifetimes, types and consts.
    assert_eq!(
        write(&given, parse_quote!(&'a Wrap<T, N>)),
        t(parse_quote!(&'static Wrap<Vec<u8>, 3>))
    );
    assert_eq!(
        write(&given, parse_quote!([T; N])),
        t(parse_quote!([Vec<u8>; { 3 }]))
    );
    assert_eq!(
        write(&given, parse_quote!(fn(&'a T) -> <T as Tr<'a>>::A)),
        t(parse_quote!(
            fn(&'static Vec<u8>) -> <Vec<u8> as Tr<'static>>::A
        ))
    );
    // A bare identifier is a const argument too.
    let named = site(&["'a", "T", "M"]);
    assert_eq!(
        write(&named, parse_quote!(Wrap<N, [u8; N]>)),
        t(parse_quote!(Wrap<M, [u8; { M }]>))
    );
    // The projection of a parameter is the projection of its argument, with the trait written, or
    // of an identifier, which rustc resolves as a type parameter (F90).
    assert_eq!(
        write(&given, parse_quote!(Option<<T as Iterator>::Item>)),
        t(parse_quote!(Option<<Vec<u8> as Iterator>::Item>))
    );
    assert_eq!(
        write(&named, parse_quote!(Option<T::Item>)),
        t(parse_quote!(Option<<T>::Item>))
    );
    // What the site gives no argument stays, and so does what is not a parameter.
    let early = site(&["'static"]);
    assert_eq!(
        write(&early, parse_quote!(&'a Wrap<T, U>)),
        t(parse_quote!(&'static Wrap<T, U>))
    );
    assert_eq!(
        write(&[], parse_quote!(&'a Wrap<T, Self::A>)),
        t(parse_quote!(&'a Wrap<T, Self::A>))
    );

    // `Self` is no parameter: it stays.
    let hosted = site(&["'static", "u8", "3"]);
    assert_eq!(
        write(&hosted, parse_quote!(m!(Self, T))),
        t(parse_quote!(m!(Self, T)))
    );

    // A trait object with several bounds needs parentheses behind a reference or a pointer, one
    // with a single bound does not.
    let object = site(&["'a", "dyn ::core::fmt::Debug + 'a", "3"]);
    assert_eq!(
        write(&object, parse_quote!(&'a T)),
        t(parse_quote!(&'a (dyn ::core::fmt::Debug + 'a)))
    );
    assert_eq!(
        write(&object, parse_quote!(*const T)),
        t(parse_quote!(*const (dyn ::core::fmt::Debug + 'a)))
    );
    assert_eq!(
        write(&object, parse_quote!(Box<T>)),
        t(parse_quote!(Box<dyn ::core::fmt::Debug + 'a>))
    );
    let object = site(&["'a", "dyn ::core::fmt::Debug", "3"]);
    assert_eq!(
        write(&object, parse_quote!(&'a T)),
        t(parse_quote!(&'a dyn ::core::fmt::Debug))
    );
}

// ── F62 ──────────────────────────────────────────────────────────────────────

/// F62 (fixed): macros wrote the Repeater's projection by hand.
///
/// Trigger: `<X as Repeater<#args, #id, #ix>>::Type` in a macro broke when the Repeater's
/// parameters changed.
/// Fix: `Projection::type_of(self_ty, context, entry)` writes the projection,
/// `<HOST as MODULE::Repeater{N}<(ARGS), KEY>>::Type`, with `HOST` the given type only for an entry
/// that needs `Self`.
#[test]
fn f62_the_repeater_path_and_the_projection_are_what_a_macro_wrote_by_hand() {
    let tr: ItemTrait = parse_quote! {
        trait Tr<'a, T: 'a, const N: usize> { fn f(&self, x: &'a Wrap<T, N>) -> Rel; }
    };
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    let entry = common::entry(&referrer, entry_index(&referrer, "& 'a Wrap < T , N >"));
    let host: Type = parse_quote!(Host<T>);
    for repeater in [
        "crate::Repeater",
        "::repo::Repeater",
        "repo::m::Repeater",
        "Repeater",
    ] {
        let repeater: Path = parse_str(repeater).unwrap();
        for (id, ix) in [(7u64, 3usize), (0, 0), (u64::MAX, 1000)] {
            let ix: EntryId = parse_quote!(#ix);
            // As a macro writes it by hand, with the digits and the key of `id` and `ix`. The
            // entry needs no `Self`, so the host is `()` whatever the given type is.
            let by_hand = common::entry_path(
                &repeater,
                id,
                ix,
                &parse_quote!(()),
                quote!(&'a (), T, [(); N], &'a T,),
            );
            let written = common::projection(repeater.clone(), id)
                .type_of(&host, entry, ix)
                .unwrap();
            assert_eq!(common::compact(&written), common::compact(&by_hand));
        }
    }
    // An entry that needs `Self` has the given type for its host.
    let repeater = common::repeater();
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&parse_quote! { trait Tr2<T> { fn f(&self) -> Rel<Self, T>; } });
    let referrer = leaker.into_referrer().clean();
    let (self_entry, _, self_context) = referrer.iter().next().unwrap();
    let written = common::projection(repeater.clone(), 7)
        .type_of(&host, self_context, self_entry)
        .unwrap();
    let by_hand = common::entry_path(&repeater, 7, self_entry, &host, quote!(T,));
    assert_eq!(common::compact(&written), common::compact(&by_hand));
}

/// F62: the impl that `common::Impl` writes as tokens (with the `KEY`, which `path` lacks) is the
/// impl a macro writes by hand, for several Leakers.
#[test]
fn f62_the_impl_written_through_the_path_is_the_impl_written_by_hand() {
    let traits: [ItemTrait; 2] = [
        parse_quote! {
            trait Tr<'a, T: 'a, const N: usize> {
                type Out;
                fn f(&self, x: &'a Wrap<T, N>) -> Rel;
                fn g(&self) -> Wrap2<Self::Out>;
            }
        },
        parse_quote! {
            trait Tr<'a, T: 'a, const N: usize> {
                fn f(&self, x: &'a Wrap<T, N>) -> Rel;
            }
        },
    ];
    let repeater = common::repeater();
    let mut written = 0;
    for tr in &traits {
        let mut leaker = common::std_leaker();
        leaker.intern_trait(tr);
        let result = leaker.into_referrer();
        result.clone().clean();
        for id in [42u64, 43, 44] {
            let impls = common::impls(&result, &common::projection(repeater.clone(), id));
            for r in impls {
                let entry = r.entry;
                let (impl_generics, _, where_clause) = r.generics.split_for_impl();
                let (args, self_ty, ty) = (common::impl_args(&r), &r.self_ty, &r.ty);
                let key = common::key(id, entry);
                let module_trait = common::repeater_trait(&r);
                let by_hand: ItemImpl = common::attributed(parse_quote! {
                    impl #impl_generics #module_trait<#args, #key> for #self_ty #where_clause {
                        type Type = #ty;
                    }
                });
                // `ToTokens` of the impl writes it too, with the `KEY`, which `path` has not.
                assert_eq!(
                    r.path,
                    parse_quote!(#module_trait<#args>),
                    "{} ({})",
                    entry,
                    id
                );
                let through_tokens: ItemImpl = parse_quote!(#r);
                assert_eq!(through_tokens, by_hand, "{} ({})", entry, id);
                written += 1;
            }
        }
    }
    assert!(written >= 12, "{}", written);
}

// ── F63 ──────────────────────────────────────────────────────────────────────

/// The copy of the trait `item` with the entries replaced by `P<ix>`, the errors (the reason and
/// the cause of each), and the entries, with the rule `config` given to the Leaker.
fn f63_leak<A: Allow>(config: A, item: &ItemTrait) -> (String, Vec<(Reason, String)>, Vec<String>) {
    let mut leaker = Leaker::with_rule(config);
    let context = leaker.intern_trait(item);
    let result = leaker.into_referrer();
    let errors = result
        .errors()
        .iter()
        .map(|error| (error.reason, s(&error.syntax)))
        .collect();
    let referrer = result.kept();
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_trait_mut(&mut copy);
    let entries = common::type_texts(&referrer);
    let _ = referrer.finish();
    (s(&copy), errors, entries)
}

/// F63 (fixed): a method lifetime that the output names and only leaked types keep was reported on
/// the outermost of them only; the types inside it that keep it too were still leaked.
///
/// Trigger: `fn m<'x>(&mut self, a0: crate::base::B2<Result<RU<255>, I0>, *mut crate::base::BL<'x,
/// i64>>) -> &'x u8` in a trait: `B2<..>` is reported and written as is, so `BL<'x, i64>` stayed an
/// entry and `'x` only in a projection (E0195), with no error naming `BL`.
/// Fix: after the error types, the check looks again along the ways to the lifetime: while every
/// way still meets a type leaked whole, the next type on each way is an error too (`B2`, then
/// `BL`). A way that reaches the lifetime ends it. Optional types on the way are no entries.
#[test]
fn f63_the_types_that_hold_a_method_lifetime_inside_a_type_written_as_it_is_are_errors_too() {
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn m<'x>(
                &mut self,
                a0: crate::base::B2<Result<RU<255>, I0>, *mut crate::base::BL<'x, i64>>,
            ) -> &'x u8;
        }
    );
    let unconstrained = Reason::UnconstrainedLifetime;
    let b2 = "crate :: base :: B2 < Result < RU < 255 > , I0 > , * mut crate :: base :: BL < 'x , i64 > >";
    let bl = "crate :: base :: BL < 'x , i64 >";
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&item);
    let result = leaker.into_referrer();
    // The outer type first, then the one in it, each with its own path.
    let errors: Vec<(Reason, String, Vec<String>)> = result
        .errors()
        .iter()
        .map(|e| {
            (
                e.reason,
                s(&e.syntax),
                e.assumptions.iter().map(s).collect(),
            )
        })
        .collect();
    assert_eq!(
        errors,
        [
            (
                unconstrained,
                b2.to_string(),
                vec!["crate :: base :: B2".to_string()]
            ),
            (
                unconstrained,
                bl.to_string(),
                vec!["crate :: base :: BL".to_string()]
            ),
        ]
    );
    // `Result<RU<255>, I0>` is the only entry: both heads are written as they are, in this
    // signature only (`sig ('x)`).
    let referrer = result.recovered();
    assert_eq!(
        common::type_texts(&referrer),
        ["Result < RU < 255 > , I0 >"]
    );
    assert_eq!(
        parts_of(&referrer),
        [
            "type (crate :: base :: B2 < Result < RU < 255 > , I0 > , * mut crate :: base :: BL < 'x , i64 > >) 0 sig ('x)",
            "type (crate :: base :: BL < 'x , i64 >) 0 sig ('x)",
        ]
    );
    let (copy, _, _) = f63_leak(common::std_config(), &item);
    assert_eq!(
        copy,
        "trait Tr { fn m < 'x > (& mut self , a0 : crate :: base :: B2 < P < 0usize > , * mut crate :: base :: BL < 'x , i64 > > ,) -> & 'x u8 ; }"
    );

    // A rule that allows the two paths leaves no error, in the analysis or after it, and the copy
    // is the same.
    let base: Path = parse_quote!(crate::base);
    let allow_base = starts_with(base);
    let rule = Rules::new().primitive().prelude().or_if(allow_base.clone());
    let (allowed_copy, errors, entries) = f63_leak(rule, &item);
    assert_eq!(errors, []);
    assert_eq!(entries, ["Result < RU < 255 > , I0 >"]);
    assert_eq!(allowed_copy, copy);
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&item);
    let referrer = leaker
        .into_referrer()
        .assume(Rules::new().or_if(allow_base))
        .finished()
        .unwrap();
    let mut after = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_trait_mut(&mut after);
    assert_eq!(s(&after), copy);

    // The shapes: the errors (outer types first, the types of a way in order, each way's in the
    // order of the ways) and the entries that remain.
    let cases: Vec<(ItemTrait, Vec<&str>, Vec<&str>)> = vec![
        // Three types on the way.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: R2<R3<Rel<'x>>>) -> &'x u8;
                }
            ),
            vec![
                "R2 < R3 < Rel < 'x > > >",
                "R3 < Rel < 'x > >",
                "Rel < 'x >",
            ],
            vec![],
        ),
        // Two ways, each through a type leaked whole: both are errors.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: R2<Rel<'x>, *mut Rel<'x>>) -> &'x u8;
                }
            ),
            vec![
                "R2 < Rel < 'x > , * mut Rel < 'x > >",
                "Rel < 'x >",
                "Rel < 'x >",
            ],
            vec![],
        ),
        // One way keeps the lifetime as written (`&'x u8`): the first round is the whole error,
        // and `Rel<'x>` is an entry as it was.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: R2<Rel<'x>, &'x u8>) -> &'x u8;
                }
            ),
            vec!["R2 < Rel < 'x > , & 'x u8 >"],
            vec!["Rel < 'x >"],
        ),
        // The same when the free way is another input.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: R2<Rel<'x>>, b: &'x u8) -> &'x u8;
                }
            ),
            vec![],
            vec!["R2 < Rel < 'x > >"],
        ),
        // An optional entry on the way (`::ext::W` is not allowed) is not one: it holds the
        // lifetime, so the copy must not replace it.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: R2<::ext::W<Rel<'x>>>) -> &'x u8;
                }
            ),
            vec!["R2 < :: ext :: W < Rel < 'x > > >", "Rel < 'x >"],
            vec![],
        ),
        // No error, and as before: the lifetime is not named by the output.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a: R2<Rel<'x>>);
                }
            ),
            vec![],
            vec!["R2 < Rel < 'x > >"],
        ),
    ];
    for (item, causes, entries) in cases {
        let (_, errors, found) = f63_leak(common::std_config(), &item);
        let (reasons, found_causes): (Vec<Reason>, Vec<String>) = errors.into_iter().unzip();
        assert_eq!(reasons, vec![unconstrained; causes.len()], "{}", s(&item));
        assert_eq!(found_causes, causes, "{}", s(&item));
        assert_eq!(found, entries, "{}", s(&item));
    }
}

// ── F64 ──────────────────────────────────────────────────────────────────────

/// F64 (fixed): a bound that names its generic through a type alias was not an unstable bound.
///
/// Trigger: `impl<T, U: Iterator<Item = u8>> S<T, U> where U: Fn(WIt<U>) -> u8 { fn m(&self, a: u8)
/// where T: Fn(&Self) -> u8 {} }`, `type WIt<T> = <T as Iterator>::Item;`: E0277 in the Referrer's
/// crate.
/// Cause: an entry that names `Self` keeps the bounds that F26 leaves out (F21, F25, F26's cycle);
/// a projection there was rejected, an alias was not.
/// Fix: a bound that names its parameter in its path's arguments is unstable (`BoundCycle`) if
/// another bound of it fixes an associated type, or an equation on it is in scope. Limitation: a
/// struct there (`U: Fn(WFoo<U>)`) is rejected too. Since the self-type step the self type of an
/// impl is no entry, so the trigger is accepted; the rule still holds for an entry that names
/// `Self` in a trait.
#[test]
fn f64_an_alias_in_a_bound_that_the_context_keeps_is_rejected_in_a_predicate() {
    let wit = "Fn (:: p :: WIt < U >) -> u8";
    // The item, the type that the error names, the bound it blames, and what the bound names.
    // `Self` of an impl, the bug: since the self-type step the self type is no entry, so `Self`
    // is no leaked type and these are accepted.
    let of_self: Vec<Item> = vec![
        parse_quote!(
            impl<T, U: Iterator<Item = u8>> S<T, U>
            where
                U: Fn(::p::WIt<U>) -> u8,
            {
                fn m(&self, a: u8)
                where
                    T: Fn(&Self) -> u8,
                {
                }
            }
        ),
        parse_quote!(
            impl<T, U: Iterator<Item = u8>> S<T, U>
            where
                U: Fn(<U as Iterator>::Item) -> u8,
            {
                fn m(&self, a: u8)
                where
                    T: Fn(&Self) -> u8,
                {
                }
            }
        ),
        parse_quote!(
            impl<T, U: Iterator<Item = u8>> S<T, U>
            where
                U: Into<::core::option::Option<::p::WIt<U>>>,
            {
                fn m(&self, a: u8)
                where
                    T: Fn(&Self) -> u8,
                {
                }
            }
        ),
        parse_quote!(
            impl<T, U: Iterator<Item = u8>> S<T, U>
            where
                U: Fn(::p::WFoo<U>) -> u8,
            {
                fn m(&self, a: u8)
                where
                    T: Fn(&Self) -> u8,
                {
                }
            }
        ),
    ];
    for item in &of_self {
        assert_accepted(item, f19_copy_with(common::p_leaker(), item));
    }
    let rejected: Vec<(Item, &str, String, Blames)> = vec![
        // An entry that names `Self` in a trait, and one that depends on it through a bound (F47;
        // `Self: 'x` does not tie it since F143), in the predicate of a method.
        (
            parse_quote!(
                pub trait Tr<T, U: Iterator<Item = u8>>
                where
                    U: Fn(::p::WIt<U>) -> u8,
                {
                    fn m(&self)
                    where
                        Wrap<Self>: Default;
                }
            ),
            "Wrap < Self >",
            format!("U : {} + Iterator < Item = u8 >", wit),
            Blames::Hidden("U", wit),
        ),
        (
            parse_quote!(
                pub trait Tr<T: Iterator<Item = u8>>
                where
                    T: Fn(::p::WIt<T>),
                {
                    fn m<'x, Y: 'x + Iterator<Item = u8>>(&'x self)
                    where
                        Y: ::core::convert::AsRef<Self>,
                        Y: Fn(::p::WIt<Y>) -> u8,
                        Rel<T, Y>: Default;
                }
            ),
            "Rel < T , Y >",
            "T : Fn (:: p :: WIt < T >) + Iterator < Item = u8 >".to_string(),
            Blames::Hidden("T", "Fn (:: p :: WIt < T >)"),
        ),
    ];
    for (item, ty, bound, blames) in &rejected {
        let result = f19_copy_with(common::p_leaker(), item);
        assert_unstable(item, result, ty, bound, *blames);
    }
    // The equation as a bound of the method's generic: it is in the scope that declares the
    // generic, so F26 leaves the bound out and the entry is accepted. (`Sized`: with another trait
    // the predicate is F139's.)
    let method_generic: Item = parse_quote!(
        pub trait Tr {
            fn m<T: Iterator<Item = u8> + Fn(::p::WIt<T>)>(&self, a: u8)
            where
                Rel<T>: Sized;
        }
    );
    let (referrer, _) = f19_copy_with(common::p_leaker(), &method_generic).unwrap();
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "Rel < T >")),
        "< T : Iterator < Item = u8 > > where Rel < T > : Sized"
    );
    // The equation in a predicate of the method, on a generic of the impl: since F119 it is a bound
    // of `T` in the context of the entry, so F26 leaves the alias bound out as above and the entry
    // is accepted (it was rejected, with the bound kept). Its copy compiles: the Repeater's impl
    // has no `Fn` bound to prove.
    let method_equation: Item = parse_quote!(
        impl<T: Iterator + Fn(::p::WIt<T>)> S<T> {
            fn m(&self, a: u8)
            where
                T: Iterator<Item = u8>,
                Rel<T>: Default,
            {
            }
        }
    );
    let (referrer, _) = assert_accepted(
        &method_equation,
        f19_copy_with(common::p_leaker(), &method_equation),
    );
    assert_eq!(
        context_text_with_where(&referrer, entry_index(&referrer, "Rel < T >")),
        "< T : Iterator + Iterator < Item = u8 > >"
    );
}

/// F64: the controls that compile stay accepted.
#[test]
fn f64_what_compiles_stays_accepted() {
    let accepted: Vec<(&str, Item)> = vec![
        // Nothing fixes the `Item` of `U`: it is rigid, and the bound is as the impl has it.
        (
            "rigid",
            parse_quote!(
                impl<T, U: Iterator> S<T, U>
                where
                    U: Fn(::p::WIt<U>) -> u8,
                {
                    fn m(&self, a: u8)
                    where
                        T: Fn(&Self) -> u8,
                    {
                    }
                }
            ),
        ),
        // `Self` outside a predicate: the Repeater's impl is proved when the type is named.
        (
            "position",
            parse_quote!(
                impl<T, U: Iterator<Item = u8>> S<T, U>
                where
                    U: Fn(::p::WIt<U>) -> u8,
                {
                    fn m(&self, a: Option<Self>) {}
                }
            ),
        ),
        // An entry that does not name `Self` leaves the bound out of its context (F26).
        (
            "left out",
            parse_quote!(
                impl<T, U: Iterator<Item = u8>> S<T, U>
                where
                    U: Fn(::p::WIt<U>) -> u8,
                {
                    fn m(&self, a: u8)
                    where
                        Rel<U>: Default,
                    {
                    }
                }
            ),
        ),
        // The generic itself, a type that syntax builds and a path of the standard library in the
        // arguments are no alias of a projection.
        (
            "generic itself",
            parse_quote!(
                impl<T, U: Iterator<Item = u8> + From<U> + Fn(&U) + Into<(U, [U; 2])>> S<T, U>
                where
                    U: Into<::core::option::Option<U>>,
                {
                    fn m(&self, a: u8)
                    where
                        T: Fn(&Self) -> u8,
                    {
                    }
                }
            ),
        ),
        // A bound that does not name its generic.
        (
            "not named",
            parse_quote!(
                impl<T, U: Iterator<Item = u8>> S<T, U>
                where
                    U: Fn(u8) -> u8,
                {
                    fn m(&self, a: u8)
                    where
                        T: Fn(&Self) -> u8,
                    {
                    }
                }
            ),
        ),
    ];
    for (name, item) in &accepted {
        assert_accepted_as(
            &format!("{}: `{}`", name, s(item)),
            f19_copy_with(common::p_leaker(), item),
        );
    }
    // The limitation of F26: the bound of another generic behind an alias, which the context
    // leaves as it is.
    let other: Item = parse_quote!(
        pub trait Tr<T: Iterator<Item = u8>, U: Fn(::p::WIt<T>)> {
            fn m(&self)
            where
                Rel<U>: Default;
        }
    );
    f19_copy_with(common::p_leaker(), &other).unwrap();
}

// ── F65 ──────────────────────────────────────────────────────────────────────

/// F65 (fixed): the default of a trait nested in a scope was left as written when a bound of an
/// earlier parameter names `Self`.
///
/// Trigger: `pub trait Tr<T: AsRef<Self>, U = R1<T>>` visited by `view.visit_item()`: the default
/// `R1<T>` was not written through the Repeater (`intern_trait()` was fine).
/// Cause: the default was analyzed with the trait's own `Self`, so its entry named `U`, which the
/// default fills.
/// Fix: a nested trait analyzes the defaults that do not name `Self` alone, as `intern_trait()`
/// does. One that names `Self` (`U = R1<Self>`) keeps its entry, left as written without
/// `with_nested_self()`.
#[test]
fn f65_the_default_of_a_nested_trait_is_found() {
    for bound in ["AsRef<Self>", "Clone"] {
        let tr: ItemTrait = parse_str(&format!(
            "pub trait Tr<T: {}, U = R1<T>> {{ fn f(&self, u: U); }}",
            bound
        ))
        .unwrap();
        for root in [Root::InternTrait, Root::Nested] {
            let what = format!("{}, {:?}", bound, root);
            let (referrer, context) = root_analysis(root, &tr);
            // One entry, for any implementor that the bound holds for.
            assert_eq!(referrer.iter().count(), 1, "{}", what);
            let ix = entry_index(&referrer, "R1 < T >");
            assert!(common::entry(&referrer, ix).self_ty.is_none(), "{}", what);
            assert_eq!(
                common::needs_self(&referrer, common::entry_id_at(&referrer, ix)),
                bound != "Clone",
                "{}",
                what
            );

            // The visitor writes the default of the trait that it visits, in each shape.
            let mut calls = Vec::new();
            let visited = common::visited_trait(&referrer, context, &tr, |ty, ix, _| {
                calls.push((s(&ty), ix.index()));
                parse_quote!(<Self as R<#ix>>::Type)
            });
            assert_eq!(calls, [("R1 < T >".to_string(), ix)], "{}", what);
            match &visited.generics.params[1] {
                GenericParam::Type(TypeParam {
                    default: Some(default),
                    ..
                }) => assert_eq!(s(default), "< Self as R < 0usize > > :: Type", "{}", what),
                other => panic!("{}: {}", what, s(other)),
            }
            // The scope of the trait completes the arguments of an impl.
            if let Root::InternTrait = root {
                // The host is `Self` where the bound names it, else `()`.
                let host: Type = if bound == "Clone" {
                    parse_quote!(())
                } else {
                    parse_quote!(Self)
                };
                let call = common::entry_path(
                    &common::repeater(),
                    0,
                    common::entry_id_at(&referrer, ix),
                    &host,
                    quote!(u8,),
                );
                let expected = [common::compact(&quote!(u8)), common::compact(&call)];
                let completed =
                    common::completed_args(&referrer, context, &tr.generics, &arguments(&["u8"]))
                        .unwrap();
                assert_eq!(
                    completed.iter().map(common::compact).collect::<Vec<_>>(),
                    expected,
                    "{}",
                    what
                );
                // A default that is given is not completed.
                let given = arguments(&["u8", "u16"]);
                let completed =
                    common::completed_args(&referrer, context, &tr.generics, &given).unwrap();
                assert_eq!(s(&completed[1]), "u16", "{}", what);
            }
        }
    }

    // A default that names `Self` has the entry for the trait's `Self` only, which cannot be
    // completed before `U` exists: with no closure it is returned as written, as before.
    let tr: ItemTrait = parse_quote!(
        pub trait Tr<T, U = R1<Self>> {
            fn f(&self, u: U);
        }
    );
    let (referrer, context) = root_analysis(Root::Nested, &tr);
    let ix = entry_index(&referrer, "R1 < Self >");
    assert!(matches!(
        common::entry(&referrer, ix).self_ty.as_ref(),
        Some(SelfRequirement::Bound(_))
    ));
    let visited = common::visited_trait(&referrer, context, &tr, |_, _, _| unreachable!());
    match &visited.generics.params[1] {
        GenericParam::Type(TypeParam {
            default: Some(default),
            ..
        }) => assert_eq!(s(default), "R1 < Self >"),
        other => panic!("{}", s(other)),
    }
}

// ── F66 ──────────────────────────────────────────────────────────────────────

/// F66 (fixed): `complete_args()` and its `Substitute` doubled the braces of a braced use of a const
/// parameter.
///
/// Trigger: the site `<const N: usize>` with `[M]`: `[u8; { N }]` became `[u8; { { M } }]`,
/// rejected for a generic `M`; likewise `Rel<{ N }>` and a default `U = [u8; { N }]`.
/// Fix: a block that holds the parameter alone is the parameter: braced once. Any other block is
/// walked.
#[test]
fn f66_a_braced_const_parameter_is_braced_once_at_a_use_site() {
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(const N: usize);
    let site = |arg: &str| arguments(&[arg]);
    let substituted = |site: &[GenericArgument], written: &str| {
        let ty: Type = parse_str(written).unwrap();
        s(&common::substitute_type(&ty, common::answers(&params, site), None).unwrap())
    };
    for (written, arg, expected) in [
        ("[u8; { N }]", "M", "[u8 ; { M }]"),
        ("Rel<{ N }>", "M", "Rel < { M } >"),
        ("[u8; N]", "M", "[u8 ; { M }]"),
        ("Rel<N>", "M", "Rel < M >"),
        ("[u8; { N }]", "3", "[u8 ; { 3 }]"),
        ("[u8; { N }]", "{ M }", "[u8 ; { M }]"),
        ("Rel<{ N }>", "{ 1 + 1 }", "Rel < { 1 + 1 } >"),
        // A block in a block is the parameter braced once too.
        ("[u8; { { N } }]", "M", "[u8 ; { M }]"),
        // A block that does not hold the parameter alone is walked as before.
        ("[u8; { N + 1 }]", "M", "[u8 ; { ({ M }) + 1 }]"),
    ] {
        assert_eq!(
            substituted(&site(arg), written),
            expected,
            "{} with {}",
            written,
            arg
        );
        // The default of a parameter that names `N` so is completed the same way
        // (`complete_args()` and its `Substitute` replace the parameter alike).
        let default: Type = parse_str(written).unwrap();
        let params: Punctuated<GenericParam, Token![,]> =
            parse_quote!(const N: usize, U = #default);
        let completed = complete_args_of(&params, &arguments(&[arg])).unwrap();
        assert_eq!(s(&completed[1]), expected, "{} with {}", written, arg);
    }
    // The default of a parameter that names the const parameter the same way is completed once braced.
    let tr: ItemTrait = parse_quote!(
        pub trait Tr<const N: usize, U = [u8; { N }]> {
            fn f(&self, u: U);
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    let completed =
        common::completed_args(&referrer, context, &tr.generics, &arguments(&["M"])).unwrap();
    let completed: Vec<String> = completed.iter().map(s).collect();
    assert_eq!(completed, ["M", "[u8 ; { M }]"]);
}

// ── F67 ──────────────────────────────────────────────────────────────────────

/// F67 (fixed): of the optional types around a trait object bounded by a method lifetime, only the
/// outermost was kept from being an entry.
///
/// Trigger: `fn m<'x>(a0: ::std::vec::Vec<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>) -> &'x
/// ()` in a trait, `::std` not allowed: only `Vec` was written as is; `Box<dyn Fn(R0) + 'x>` was an
/// entry, so `'x` was only in a projection (E0195).
/// Fix: F18's scan goes on inside the types that stopped it until a way reaches the lifetime: every
/// optional type on the way is written as is, only `R0` is replaced.
#[test]
fn f67_the_optional_types_on_the_way_to_a_method_lifetime_are_all_written_as_they_are() {
    let shapes: Vec<ItemTrait> = vec![
        parse_quote!(
            trait Tr {
                fn m<'x>(
                    a0: ::std::vec::Vec<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>,
                ) -> &'x ();
            }
        ),
        parse_quote!(
            trait Tr {
                fn m<'x>(
                    a0: ::std::vec::Vec<
                        ::std::option::Option<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>,
                    >,
                ) -> &'x ();
            }
        ),
        parse_quote!(
            trait Tr {
                fn m<'x>(
                    a0: ::std::vec::Vec<
                        ::std::boxed::Box<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>,
                    >,
                ) -> &'x ();
            }
        ),
        parse_quote!(
            trait Tr {
                fn m<'x>(
                    a0: ::std::vec::Vec<(::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>, u8)>,
                ) -> &'x ();
            }
        ),
        // Two inputs, each with the lifetime in a trait object under a crate's type.
        parse_quote!(
            trait Tr {
                fn m<'x>(
                    a0: ::std::vec::Vec<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>,
                    a1: ::ext::Opt<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>,
                ) -> &'x ();
            }
        ),
    ];
    for item in &shapes {
        // Only `R0` is an entry, and it is no error; the types around stay as written, with `'x`.
        let (copy, errors, entries) = f63_leak(Rules::new().primitive(), item);
        assert_eq!(errors, [], "{}", s(item));
        assert_eq!(entries, ["R0"], "{}", s(item));
        assert_eq!(
            copy,
            s(item).replace("(R0)", "(P < 0usize >)"),
            "{}",
            s(item)
        );
        // A Leaker that allows every crate writes the same.
        let (trusted, errors, entries) = f63_leak(Rules::new().primitive().external_crates(), item);
        assert_eq!((errors, entries), (vec![], vec!["R0".to_string()]));
        assert_eq!(trusted, copy);
    }

    // With no `R0` in the object, no optional type is an entry either: `'x` stays in the input.
    let (_, errors, entries) = f63_leak(
        Rules::new().primitive(),
        &parse_quote!(
            trait Tr {
                fn m<'x>(a0: ::std::vec::Vec<::std::boxed::Box<dyn ::ext::Tr0 + 'x>>) -> &'x ();
            }
        ),
    );
    assert_eq!((errors, entries), (vec![], vec![]));

    // Controls: where some input keeps the lifetime (`&'x u8`), or the output does not name it, the
    // outermost optional type is the entry, as before.
    let whole =
        ":: std :: vec :: Vec < :: std :: boxed :: Box < dyn :: core :: ops :: Fn (R0) + 'x > >";
    for item in [
        parse_quote!(
            trait Tr {
                fn m<'x>(
                    a0: ::std::vec::Vec<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>,
                    a1: &'x u8,
                ) -> &'x ();
            }
        ),
        parse_quote!(
            trait Tr {
                fn m<'x>(
                    a0: ::std::vec::Vec<::std::boxed::Box<dyn ::core::ops::Fn(R0) + 'x>>,
                ) -> u8;
            }
        ),
    ] {
        let (_, errors, entries) = f63_leak(Rules::new().primitive(), &item);
        assert_eq!((errors, entries), (vec![], vec![whole.to_string()]));
    }

    // A leaked type that holds the lifetime is still the error of F63, and `R0<u8>` the entry.
    let (_, errors, entries) = f63_leak(
        Rules::new().primitive(),
        &parse_quote!(
            trait Tr {
                fn m<'x>(a0: ::std::vec::Vec<Wrap<'x, R0<u8>>>) -> &'x ();
            }
        ),
    );
    assert_eq!(
        errors,
        [(
            Reason::UnconstrainedLifetime,
            "Wrap < 'x , R0 < u8 > >".to_string()
        )]
    );
    assert_eq!(entries, ["R0 < u8 >"]);
    // `::ext::Wrap<'x, R0>` is leaked whole for its bare `R0`, which may be a const: it is written
    // whole, and the error is `R0`'s (F122).
    let (_, errors, entries) = f63_leak(
        Rules::new().primitive(),
        &parse_quote!(
            trait Tr {
                fn m<'x>(a0: ::std::vec::Vec<::ext::Wrap<'x, R0>>) -> &'x ();
            }
        ),
    );
    assert_eq!(errors, [(Reason::UnknownKind, "R0".to_string())]);
    assert_eq!(entries, Vec::<String>::new());
}

// ── F68 ──────────────────────────────────────────────────────────────────────

/// What a Referrer makes of `item` (analyzed with the rule `config`): the errors of the analysis,
/// the entries (as written), and the self type of the copy, with the entries replaced by `P<ix>`.
fn f68_copy<A: Allow>(config: A, item: &ItemImpl) -> (Vec<Reason>, Vec<String>, String) {
    let mut leaker = Leaker::with_rule(config);
    let context = leaker.intern_impl(item);
    let result = leaker.into_referrer();
    let reasons = result.errors().iter().map(|e| e.reason).collect();
    let referrer = result.recovered();
    let entries = common::type_texts(&referrer);
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_impl_mut(&mut copy);
    (reasons, entries, s(&*copy.self_ty))
}

/// F68 (fixed): an optional self type of an impl was an entry when another unstable bound hid the
/// bound that names `Self`.
///
/// Trigger: `impl ::ext::BI<0> { fn m<X>(&self, a0: X) where X: AsRef<(&'static ::ext::B0, bool)>,
/// X: Fn(&Self) -> u8, crate::base::B1<X>: Default { .. } }`, `::ext` not allowed: `Self` was a
/// projection rustc does not normalize in the predicate (E0277).
/// Fix: every unstable bound counts, not the first only: one that names `Self` keeps the optional
/// self type from being an entry. No error. Since the self-type step the self type is no entry.
#[test]
fn f68_every_unstable_bound_keeps_an_optional_self_type_from_being_an_entry() {
    let b1 = "crate :: base :: B1 < X >".to_string();
    let kept = ":: ext :: BI < 0 >";
    // The item, and the self type of its copy. The only entry is `B1<X>`; the self type, and `B0`,
    // are no optional entries, and the copy writes the self type as it is. (`Sized`: with another
    // trait the predicate is F139's.)
    let cases: Vec<(ItemImpl, &str)> = vec![
        (
            parse_quote!(
                impl ::ext::BI<0> {
                    fn m<X>(&self, a0: X)
                    where
                        X: ::core::convert::AsRef<(&'static ::ext::B0, bool)>,
                        X: ::core::ops::Fn(&Self) -> u8,
                        crate::base::B1<X>: ::core::marker::Sized,
                    {
                        loop {}
                    }
                }
            ),
            kept,
        ),
        // The same with the bounds in the other order, with the bounds in the generics of the
        // method, and with a bound that names a projection of the generic before the one that
        // names `Self` (that was no entry before, a control).
        (
            parse_quote!(
                impl ::ext::BI<0> {
                    fn m<X>(&self, a0: X)
                    where
                        X: ::core::ops::Fn(&Self) -> u8,
                        X: ::core::convert::AsRef<(&'static ::ext::B0, bool)>,
                        crate::base::B1<X>: ::core::marker::Sized,
                    {
                        loop {}
                    }
                }
            ),
            kept,
        ),
        (
            parse_quote!(
                impl ::ext::BI<0> {
                    fn m<X: ::core::convert::AsRef<(&'static ::ext::B0, bool)> + ::core::ops::Fn(&Self) -> u8>(&self, a0: X)
                    where
                        crate::base::B1<X>: ::core::marker::Sized,
                    {
                        loop {}
                    }
                }
            ),
            kept,
        ),
        (
            parse_quote!(
                impl ::ext::BI<0> {
                    fn m<X>(&self, a0: X)
                    where
                        X: ::core::iter::Iterator,
                        X: ::core::ops::Fn(<X as ::core::iter::Iterator>::Item) -> u8,
                        X: ::core::ops::Fn(&Self) -> u8,
                        crate::base::B1<X>: ::core::marker::Sized,
                    {
                        loop {}
                    }
                }
            ),
            kept,
        ),
        // Without the bound that names an optional type, it was so already.
        (
            parse_quote!(
                impl ::ext::BI<0> {
                    fn m<X>(&self, a0: X)
                    where
                        X: ::core::ops::Fn(&Self) -> u8,
                        crate::base::B1<X>: ::core::marker::Sized,
                    {
                        loop {}
                    }
                }
            ),
            kept,
        ),
        // The self type names two crates (its own, and a trait that its generic is bound by): the
        // same.
        (
            parse_quote!(
                impl<T: ::other::Tr> ::ext::W<T> {
                    fn m<X>(&self, a0: X)
                    where
                        X: ::core::convert::AsRef<(&'static ::ext::B0, bool)>,
                        X: ::core::ops::Fn(&Self) -> u8,
                        crate::base::B1<X>: ::core::marker::Sized,
                    {
                        loop {}
                    }
                }
            ),
            ":: ext :: W < T >",
        ),
    ];
    for (item, kept) in &cases {
        let (errors, entries, self_ty) = f68_copy(Rules::new().primitive(), item);
        assert_eq!(
            (errors, entries, self_ty.as_str()),
            (vec![], vec![b1.clone()], *kept),
            "{}",
            s(item)
        );
    }

    // The entry in a position (`a0: B1<X>`), which rustc normalizes once the environment is built:
    // the self type was an optional entry. Since the self-type step it is none, whatever the rule.
    let in_position: ItemImpl = parse_quote!(
        impl ::ext::BI<0> {
            fn m<X>(&self, a0: crate::base::B1<X>)
            where
                X: ::core::convert::AsRef<(&'static ::ext::B0, bool)>,
                X: ::core::ops::Fn(&Self) -> u8,
            {
                loop {}
            }
        }
    );
    for rule in [
        Rules::new().primitive(),
        Rules::new().primitive().external_crates(),
    ] {
        let (errors, entries, written) = f68_copy(rule, &in_position);
        assert_eq!(errors, []);
        assert!(!entries.contains(&kept.to_string()), "{:?}", entries);
        assert_eq!(written, kept);
    }

    // A relative self type: the predicate is F139's.
    let relative: ItemImpl = parse_quote!(
        impl crate::base::BI<0> {
            fn m<X>(&self, a0: X)
            where
                X: ::core::convert::AsRef<(&'static ::ext::B0, bool)>,
                X: ::core::ops::Fn(&Self) -> u8,
                crate::base::B1<X>: ::core::default::Default,
            {
                loop {}
            }
        }
    );
    let (errors, _, _) = f68_copy(Rules::new().primitive(), &relative);
    assert_eq!(errors, [Reason::BoundCycle]);
}

// ── F69 ──────────────────────────────────────────────────────────────────────

/// F69 (fixed): `complete_args()` and its `Substitute` wrote an argument with lifetimes into a
/// function pointer or `Fn(..)` whose output elides its lifetime (E0106).
///
/// Trigger: the site `<U>` with `[&'static str]`: `fn(&::core::cell::Cell<[U; 1]>) -> &u8` got two
/// input lifetimes; same for `&dyn Fn(&U) -> &u8`, and a completed default `U = fn(&T) -> &u8`.
/// Fix: where the inputs then show more than one lifetime, the elided one is named with a fresh
/// binder (`for<'__tl_s0> fn(&'__tl_s0 ..) -> &'__tl_s0 u8`); inputs that name their lifetime give
/// it to the output. Limitation: a lifetime a path hides (`fn(::core::cell::Ref<U>) -> &u8`) cannot
/// be named.
#[test]
fn f69_the_elided_lifetime_of_a_signature_is_named_where_a_use_site_adds_lifetimes() {
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(U);
    let site = |arg: &str| arguments(&[arg]);
    let same = |site: &[GenericArgument], ty: &str, expected: &str| {
        let ty = parse_str::<Type>(ty).unwrap();
        assert_eq!(
            s(&common::substitute_type(&ty, common::answers(&params, site), None).unwrap()),
            s(&parse_str::<Type>(expected).unwrap()),
            "{}",
            s(&ty)
        )
    };

    // The inputs show one lifetime and the argument adds one: named.
    let site_static = site("&'static str");
    same(
        &site_static,
        "fn(&::core::cell::Cell<[U; 1]>) -> &u8",
        "for<'__tl_s0> fn(&'__tl_s0 ::core::cell::Cell<[&'static str; 1]>) -> &'__tl_s0 u8",
    );
    same(
        &site_static,
        "&dyn Fn(&U) -> &u8",
        "&dyn for<'__tl_s0> Fn(&'__tl_s0 &'static str) -> &'__tl_s0 u8",
    );
    same(
        &site_static,
        "Box<dyn Fn(&U) -> &u8>",
        "Box<dyn for<'__tl_s0> Fn(&'__tl_s0 &'static str) -> &'__tl_s0 u8>",
    );
    same(
        &site_static,
        "impl Fn(&U) -> &u8",
        "impl for<'__tl_s0> Fn(&'__tl_s0 &'static str) -> &'__tl_s0 u8",
    );
    same(
        &site_static,
        "fn(&<U as Tr>::A) -> &u8",
        "for<'__tl_s0> fn(&'__tl_s0 <&'static str as Tr>::A) -> &'__tl_s0 u8",
    );
    // A named lifetime too, and a binder that the signature has already.
    let site_wrap = site("Wrap<'a>");
    same(
        &site_wrap,
        "fn(&::core::cell::Cell<[U; 1]>) -> &u8",
        "for<'__tl_s0> fn(&'__tl_s0 ::core::cell::Cell<[Wrap<'a>; 1]>) -> &'__tl_s0 u8",
    );
    same(
        &site_static,
        "for<'x> fn(&U) -> &u8",
        "for<'x, '__tl_s0> fn(&'__tl_s0 &'static str) -> &'__tl_s0 u8",
    );
    // The lifetime of a signature inside another is named apart from the one around.
    same(
        &site_static,
        "fn(&U, fn(&U) -> &u8) -> &u8",
        "for<'__tl_s0> fn(&'__tl_s0 &'static str, for<'__tl_s1> fn(&'__tl_s1 &'static str) -> \
         &'__tl_s1 u8) -> &'__tl_s0 u8",
    );
    // Two signatures side by side may use the same name.
    same(
        &site_static,
        "(fn(&U) -> &u8, fn(&U) -> &u8)",
        "(for<'__tl_s0> fn(&'__tl_s0 &'static str) -> &'__tl_s0 u8, \
         for<'__tl_s0> fn(&'__tl_s0 &'static str) -> &'__tl_s0 u8)",
    );
    // No lifetime of the argument or the type is a fresh name.
    let site_taken = site("&'__tl_s0 str");
    same(
        &site_taken,
        "fn(&U) -> &u8",
        "for<'__tl_s1> fn(&'__tl_s1 &'__tl_s0 str) -> &'__tl_s1 u8",
    );
    same(
        &site_static,
        "fn(&'__tl_s0 u8, fn(&U) -> &u8) -> &'__tl_s0 u8",
        "fn(&'__tl_s0 u8, for<'__tl_s1> fn(&'__tl_s1 &'static str) -> &'__tl_s1 u8) -> \
         &'__tl_s0 u8",
    );

    // The inputs name their lifetime: the output takes it.
    same(
        &site_static,
        "fn(&'a U) -> &u8",
        "fn(&'a &'static str) -> &'a u8",
    );
    same(&site_wrap, "fn(&'a U) -> &u8", "fn(&'a Wrap<'a>) -> &u8");

    // Unchanged: no lifetime added, the lifetime already named, an output that does not elide, no
    // elision to keep (two lifetimes: not valid as written), a lifetime that a path hides.
    let site_u8 = site("u8");
    same(
        &site_u8,
        "fn(&::core::cell::Cell<[U; 1]>) -> &u8",
        "fn(&::core::cell::Cell<[u8; 1]>) -> &u8",
    );
    same(
        &site_static,
        "for<'x> fn(&'x U) -> &'x u8",
        "for<'x> fn(&'x &'static str) -> &'x u8",
    );
    same(&site_static, "fn(&U) -> u8", "fn(&&'static str) -> u8");
    same(
        &site_static,
        "fn(&U) -> &'static u8",
        "fn(&&'static str) -> &'static u8",
    );
    same(&site_static, "fn(U) -> &u8", "fn(&'static str) -> &u8");
    same(
        &site_static,
        "fn(&U, &u8) -> &u8",
        "fn(&&'static str, &u8) -> &u8",
    );
    same(
        &site_static,
        "fn(::core::cell::Ref<U>) -> &u8",
        "fn(::core::cell::Ref<&'static str>) -> &u8",
    );
    same(&[], "fn(&U) -> &u8", "fn(&U) -> &u8");

    // `complete_args()` completes the default that is such a signature.
    let tr: ItemTrait = parse_quote!(
        pub trait Tr<T, U = fn(&T) -> &u8, V = Box<dyn Fn(&T, &T) -> u8>> {
            fn f(&self, t: T) -> U;
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    let complete = |arg: &str| -> Vec<GenericArgument> {
        common::completed_args(&referrer, context, &tr.generics, &arguments(&[arg])).unwrap()
    };
    let strings = |args: Vec<GenericArgument>| -> Vec<String> { args.iter().map(s).collect() };
    assert_eq!(
        strings(complete("&'static str")),
        strings(arguments(&[
            "&'static str",
            "for<'__tl_s0> fn(&'__tl_s0 &'static str) -> &'__tl_s0 u8",
            "Box<dyn Fn(&&'static str, &&'static str) -> u8>",
        ]))
    );
    assert_eq!(
        strings(complete("u8")),
        strings(arguments(&[
            "u8",
            "fn(&u8) -> &u8",
            "Box<dyn Fn(&u8, &u8) -> u8>"
        ]))
    );
}

// ── F70 ──────────────────────────────────────────────────────────────────────

/// The copy of `item`, a struct with the entry `::std::vec::Vec<T>`, that a macro makes at a use
/// site: the visitor writes the path through the Repeater (`Self` as `self_ty` if given), then one
/// pass writes the site's `args` into the fields.
fn f70_copy(item: &ItemStruct, args: &[&str], self_ty: Option<Type>) -> ItemStruct {
    let mut leaker = common::std_leaker();
    let context = leaker.intern_struct(item);
    let referrer = leaker.into_referrer().clean();
    let entries: Vec<String> = common::type_texts(&referrer);
    assert_eq!(entries, [":: std :: vec :: Vec < T >"], "{}", s(item));
    let given = arguments(args);
    let repeater = common::repeater();
    let mut copy = item.clone();
    let mut visitor = common::visitor(&referrer, context, |_, ix, entry| {
        let self_ty: Type = parse_quote!(Self);
        common::projection(repeater.clone(), 7)
            .type_of(&self_ty, entry, ix)
            .unwrap()
    });
    if let Some(self_ty) = self_ty {
        visitor = visitor.with_self(self_ty);
    }
    visitor.visit_item_struct_mut(&mut copy);
    // The arguments of the site, in one pass over the types of the copy.
    common::Written::new(common::answers(&item.generics.params, &given)).item(copy)
}

/// F70 (fixed): an entry's projection in the inputs of a function pointer or `Fn(..)` whose output
/// elides its lifetime broke the elision once a site gave it a lifetime (E0106).
///
/// Trigger: `struct S<T> { f: fn(&::std::vec::Vec<T>) -> &u8 }`, `::std` not allowed, at the site
/// `T := &'static str` (also `dyn Fn(&Vec<T>) -> &u8`).
/// Cause: the elided lifetime was named only for `Self` (F15).
/// Fix: the Visitor reads what the signature relies on before it folds it, and names the lifetime
/// that its path or `Self` adds (`'__tl_e<n>`); the site's pass names the one its arguments add.
/// Limitation: a lifetime named inside an entry or hidden by a path (F69) is not named.
#[test]
fn f70_the_elided_lifetime_of_a_signature_is_named_where_the_visitor_writes_lifetimes_into_its_inputs(
) {
    // The path through the Repeater, at the site `T := &'static str`, and at `T := u8`.
    // (Format 17 writes the call of the macro of the module, with `()` as the host of an entry that
    // needs no `Self`; `<Self as crate::Repeater<(ARGS,), KEY>>::Type` before.)
    let entry: EntryId = parse_quote!(0);
    let projection = |args: &str| {
        let args: proc_macro2::TokenStream = args.parse().unwrap();
        s(&common::entry_path(
            &common::repeater(),
            7,
            entry,
            &parse_quote!(()),
            quote!(#args,),
        ))
    };
    let p = &projection("&'static str");
    let p_u8 = &projection("u8");
    let same =
        |generics: &str, field: &str, args: &[&str], self_ty: Option<&str>, expected: &str| {
            let item: ItemStruct =
                parse_str(&format!("pub struct S{} {{ pub f: {} }}", generics, field)).unwrap();
            let copy = f70_copy(&item, args, self_ty.map(|ty| parse_str(ty).unwrap()));
            let expected: ItemStruct = parse_str(&format!(
                "pub struct S{} {{ pub f: {} }}",
                generics, expected
            ))
            .unwrap();
            assert_eq!(
                common::compact(&copy),
                common::compact(&expected),
                "{}",
                field
            );
        };
    let t = "<T>";
    let lt = &["&'static str"];

    // The inputs show the elided lifetime and the path adds one: named, in the inputs and the output.
    same(
        t,
        "fn(&::std::vec::Vec<T>) -> &u8",
        lt,
        None,
        &format!("for<'__tl_s0> fn(&'__tl_s0 {}) -> &'__tl_s0 u8", p),
    );
    same(
        t,
        "::core::marker::PhantomData<dyn ::core::ops::Fn(&::std::vec::Vec<T>) -> &u8 + 'static>",
        lt,
        None,
        &format!(
            "::core::marker::PhantomData<dyn for<'__tl_s0> ::core::ops::Fn(&'__tl_s0 {}) -> \
             &'__tl_s0 u8 + 'static>",
            p
        ),
    );
    same(
        t,
        "fn(&::std::vec::Vec<T>, u8) -> &u8",
        lt,
        None,
        &format!("for<'__tl_s0> fn(&'__tl_s0 {}, u8) -> &'__tl_s0 u8", p),
    );
    // The inputs name their lifetime: the output takes it.
    same(
        t,
        "for<'x> fn(&'x ::std::vec::Vec<T>) -> &u8",
        lt,
        None,
        &format!("for<'x> fn(&'x {}) -> &'x u8", p),
    );
    // A signature inside another has its own, named apart; its own elided lifetime stays.
    same(
        t,
        "fn(&::std::vec::Vec<T>, fn(&::std::vec::Vec<T>) -> &u8) -> &u8",
        lt,
        None,
        &format!(
            "for<'__tl_s0> fn(&'__tl_s0 {p}, for<'__tl_s1> fn(&'__tl_s1 {p}) -> &'__tl_s1 u8) -> \
             &'__tl_s0 u8",
            p = p
        ),
    );
    same(
        t,
        "fn(&::std::vec::Vec<T>, fn(&u8) -> &u8) -> &u8",
        lt,
        None,
        &format!(
            "for<'__tl_s0> fn(&'__tl_s0 {}, fn(&u8) -> &u8) -> &'__tl_s0 u8",
            p
        ),
    );
    // `Self` that adds no lifetime, next to the path that does; and `Self` that adds one, which F15
    // named before (one binder, not two).
    same(
        t,
        "fn(&(Self, ::std::vec::Vec<T>)) -> &u8",
        lt,
        Some("::p::S<u8>"),
        &format!(
            "for<'__tl_s0> fn(&'__tl_s0 (::p::S<u8>, {})) -> &'__tl_s0 u8",
            p
        ),
    );
    same(
        "<'a, T>",
        "fn(&(Self, ::std::vec::Vec<T>)) -> &u8",
        &["'static", "&'static str"],
        Some("::p::S<'static, u8>"),
        &format!(
            "for<'__tl_e0> fn(&'__tl_e0 (::p::S<'static, u8>, {})) -> &'__tl_e0 u8",
            p
        ),
    );

    // Unchanged: no lifetime added, the lifetime already named, an output that does not elide.
    same(
        t,
        "fn(&::std::vec::Vec<T>) -> &u8",
        &["u8"],
        None,
        &format!("fn(&{}) -> &u8", p_u8),
    );
    same(
        t,
        "for<'x> fn(&'x ::std::vec::Vec<T>) -> &'x u8",
        lt,
        None,
        &format!("for<'x> fn(&'x {}) -> &'x u8", p),
    );
    same(
        t,
        "fn(&::std::vec::Vec<T>) -> u8",
        lt,
        None,
        &format!("fn(&{}) -> u8", p),
    );
    // (The site's one pass names the elided lifetime of the original even if the argument has an
    // elided lifetime of its own: it is not the Visitor that writes the argument.)
    same(
        t,
        "fn(&::std::vec::Vec<T>) -> &u8",
        &["&str"],
        None,
        &format!(
            "for<'__tl_s0> fn(&'__tl_s0 {}) -> &'__tl_s0 u8",
            projection("&str")
        ),
    );

    // `complete_args()` writes the path for the entry of a default the same way.
    let tr: ItemTrait = parse_quote!(
        pub trait Tr<T, U = fn(&::std::vec::Vec<T>) -> &u8> {
            fn f(&self, t: T) -> U;
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer().clean();
    let repeater = common::repeater();
    let complete = |arg: &str| -> Vec<String> {
        common::completed_args_for(
            &referrer,
            context,
            &tr.generics,
            &arguments(&[arg]),
            &common::projection(repeater.clone(), 7),
        )
        .unwrap()
        .iter()
        .map(common::compact)
        .collect()
    };
    let expected =
        |texts: &[&str]| -> Vec<String> { arguments(texts).iter().map(common::compact).collect() };
    assert_eq!(
        complete("&'static str"),
        expected(&[
            "&'static str",
            &format!("for<'__tl_s0> fn(&'__tl_s0 {}) -> &'__tl_s0 u8", p),
        ])
    );
    assert_eq!(
        complete("u8"),
        expected(&["u8", &format!("fn(&{}) -> &u8", p_u8)])
    );
}

/// F70: a const in the path of the entry is read with the types of the call: the site's arguments
/// are written into the call, the lifetime that the first adds is named, and the const stays one
/// token tree in its `@const` call.
#[test]
fn f70_a_const_in_the_path_of_an_entry_is_read_like_its_types() {
    let item: ItemStruct = parse_quote!(
        pub struct S<T, const B: bool> {
            pub f: fn(&::std::vec::Vec<T, { B }>) -> &u8,
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(referrer.iter().count(), 1);
    let mut copy = item.clone();
    common::visitor(&referrer, context, |_, ix, entry| {
        common::projection(common::repeater(), 7)
            .type_of(&parse_quote!(Self), entry, ix)
            .unwrap()
    })
    .visit_item_struct_mut(&mut copy);
    let given = arguments(&["&'static str", "true"]);
    let copy = common::Written::new(common::answers(&item.generics.params, &given)).item(copy);
    let call = common::entry_path(
        &common::repeater(),
        7,
        common::entry_id_at(&referrer, 0),
        &parse_quote!(()),
        quote!(
            &'static str,
            *const dyn crate::__repeater::Repeater0<(), 0, true, Type = ()>,
        ),
    );
    let expected: ItemStruct = parse_quote!(
        pub struct S<T, const B: bool> {
            pub f: for<'__tl_s0> fn(&'__tl_s0 #call) -> &'__tl_s0 u8,
        }
    );
    assert_eq!(common::compact(&copy), common::compact(&expected));
}

// ── F71 ──────────────────────────────────────────────────────────────────────

/// What a Referrer makes of `item` (analyzed with the rule `config`, no error): the entries (as
/// written), and the copy, with each entry replaced by `P<ix>`.
fn f71_copy<A: Allow>(config: A, item: &Item) -> (Vec<String>, String) {
    let (context, referrer) = analyze_in(Leaker::with_rule(config), item).unwrap();
    (
        common::type_texts(&referrer),
        rewrite(&referrer, context, item.clone()),
    )
}

/// An error as the tests of F71 and F139 compare it: the reason, the syntax, and the paths that it
/// assumes to resolve.
type Assumed = (Reason, String, Vec<String>);

/// Like `f71_copy()` for an item with errors: the errors (`Assumed`), then the entries and the copy
/// once the errors are vouched for.
fn f71_vouched<A: Allow>(config: A, item: &Item) -> (Vec<Assumed>, Vec<String>, String) {
    let mut leaker = Leaker::with_rule(config);
    let context = common::intern_item(&mut leaker, item);
    let result = leaker.into_referrer();
    let errors = (result.errors().iter())
        .map(|error| {
            let paths = (error.assumptions.iter())
                .map(|assumption| match assumption {
                    Assumption::Resolves(path) => s(path),
                    other => format!("{:?}", other),
                })
                .collect();
            (error.reason, s(&error.syntax), paths)
        })
        .collect();
    let referrer = result.recovered();
    (
        errors,
        common::type_texts(&referrer),
        rewrite(&referrer, context, item.clone()),
    )
}

/// F71 (fixed): an optional type in a where predicate that a context carries is written as it is.
///
/// Trigger: `struct S<T> where ::std::vec::Vec<T>: Clone { cl: Cl<T> }`: `Vec<T>` and `Cl<T>` were
/// entries, each impl with `where Vec<T>: Clone`, which the copy cannot prove (E0277).
/// Fix: an optional type in any where predicate of a context is no entry (as F17, F18, F68). A type
/// that names no generic (`Vec<u8>: Into<U>`) has an empty context and stays an entry. A type that
/// must be an entry there (a relative `Pair<T, T>: Clone`) is F139's: it is written as written too,
/// with an error.
#[test]
fn f71_an_optional_type_in_a_where_predicate_that_a_context_carries_is_written_as_it_is() {
    // The entries of the item, and the copy: the item with each entry replaced by `P<ix>`.
    let cases: Vec<(Item, Vec<&str>)> = vec![
        // The bounded type, with the entry that has the predicate in its context (the fixture 9005).
        (
            parse_quote!(
                pub struct S<T>
                where
                    ::std::vec::Vec<T>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                }
            ),
            vec!["Cl < T >"],
        ),
        // The type in the bound of a predicate on a type that is no generic, and in one on another.
        (
            parse_quote!(
                pub struct S<T>
                where
                    u8: ::core::convert::Into<::std::vec::Vec<T>>,
                {
                    pub cl: Cl<T>,
                }
            ),
            vec!["Cl < T >"],
        ),
        (
            parse_quote!(
                pub struct S<T, U>
                where
                    ::std::vec::Vec<T>: ::core::convert::Into<U>,
                {
                    pub cl: Cl<U>,
                }
            ),
            vec!["Cl < U >"],
        ),
        // Nested: neither type is an entry.
        (
            parse_quote!(
                pub struct S<T>
                where
                    ::std::vec::Vec<::std::boxed::Box<T>>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                }
            ),
            vec!["Cl < T >"],
        ),
        // Behind a reference with a binder.
        (
            parse_quote!(
                pub struct S<T>
                where
                    for<'a> &'a ::std::vec::Vec<T>: ::core::iter::IntoIterator,
                {
                    pub cl: Cl<T>,
                }
            ),
            vec!["Cl < T >"],
        ),
        // The type is in a field too: the same type in the same context is no entry there either.
        (
            parse_quote!(
                pub struct S<T>
                where
                    ::std::vec::Vec<T>: ::core::clone::Clone,
                {
                    pub held: ::std::vec::Vec<T>,
                    pub cl: Cl<T>,
                }
            ),
            vec!["Cl < T >"],
        ),
        // No other entry: the type in the predicate was the only one, and its own context carries it.
        (
            parse_quote!(
                pub struct S<T>
                where
                    ::std::vec::Vec<T>: ::core::clone::Clone,
                {
                    pub marker: ::core::marker::PhantomData<T>,
                }
            ),
            vec![],
        ),
        // The predicate of a method (on a generic of the method), of a trait and of an impl.
        (
            parse_quote!(
                pub trait Tr {
                    fn m<U>(&self, a: Cl<U>) -> Cl<U>
                    where
                        ::std::vec::Vec<U>: ::core::clone::Clone;
                }
            ),
            vec!["Cl < U >"],
        ),
        (
            parse_quote!(
                pub trait Tr<T>
                where
                    ::std::vec::Vec<T>: ::core::clone::Clone,
                {
                    fn m(&self, a: Cl<T>) -> Cl<T>;
                }
            ),
            vec!["Cl < T >"],
        ),
        (
            parse_quote!(
                impl<T> Holder<T>
                where
                    ::std::vec::Vec<T>: ::core::clone::Clone,
                {
                    pub fn m(&self, a: Cl<T>) -> Cl<T> {
                        a
                    }
                }
            ),
            vec!["Cl < T >"],
        ),
        // What an impl would prove (`T: Clone` is a bound of the generic), a lifetime, a const: the
        // Leaker cannot tell, the type is written as it is.
        (
            parse_quote!(
                pub struct S<T: ::core::clone::Clone>
                where
                    ::std::vec::Vec<T>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                }
            ),
            vec!["Cl < T >"],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a>
                where
                    ::std::vec::Vec<&'a T>: ::core::clone::Clone,
                {
                    pub cl: Cl<&'a T>,
                }
            ),
            vec!["Cl < & 'a T >"],
        ),
        (
            parse_quote!(
                pub struct S<const N: usize>
                where
                    ::std::vec::Vec<[u8; N]>: ::core::fmt::Debug,
                {
                    pub cl: Cl<[u8; N]>,
                }
            ),
            vec!["Cl < [u8 ; N] >"],
        ),
    ];
    for (item, entries) in &cases {
        // The types of `::std` are no entries, whether the Leaker allows `::std` or not.
        for trusting in [false, true] {
            let (found, copy) = if trusting {
                f71_copy(Rules::new().primitive().prelude().external_crates(), item)
            } else {
                f71_copy(Rules::new().primitive().prelude(), item)
            };
            assert_eq!(&found, entries, "{}", s(item));
            // The copy is the item, with the entries replaced and the types of `::std` as written.
            let mut expected = s(item);
            for (ix, entry) in entries.iter().enumerate() {
                expected = expected.replace(entry, &format!("P < {}usize >", ix));
            }
            assert_eq!(copy, expected, "{}", s(item));
        }
    }

    // Controls, what was an entry and is. A type that names no generic: its context is empty (it
    // has no predicate), and the entry that carries the predicate finds it normalized.
    let concrete: Item = parse_quote!(
        pub struct S<U>
        where
            ::std::vec::Vec<u8>: ::core::convert::Into<U>,
        {
            pub cl: Cl<U>,
        }
    );
    let (entries, copy) = f71_copy(Rules::new().primitive().prelude(), &concrete);
    assert_eq!(entries, ["Cl < U >", ":: std :: vec :: Vec < u8 >"]);
    assert_eq!(
        copy,
        s(&concrete)
            .replace("Cl < U >", "P < 0usize >")
            .replace(":: std :: vec :: Vec < u8 >", "P < 1usize >")
    );
    // The type of another generic: it has no predicate in its context.
    let other: Item = parse_quote!(
        pub struct S<T, U>
        where
            ::std::vec::Vec<T>: ::core::clone::Clone,
        {
            pub v: ::std::vec::Vec<U>,
            pub cl: Cl<T>,
        }
    );
    let (entries, copy) = f71_copy(Rules::new().primitive().prelude(), &other);
    assert_eq!(entries, ["Cl < T >", ":: std :: vec :: Vec < U >"]);
    assert_eq!(
        copy,
        s(&other)
            .replace("Cl < T >", "P < 0usize >")
            .replace(":: std :: vec :: Vec < U >", "P < 1usize >")
    );
    // No predicate: the type is an entry, unless the rule of the Leaker allows `::std`.
    let plain: Item = parse_quote!(
        pub struct S<T> {
            pub v: ::std::vec::Vec<T>,
        }
    );
    let (entries, _) = f71_copy(Rules::new().primitive().prelude(), &plain);
    assert_eq!(entries, [":: std :: vec :: Vec < T >"]);
    let (entries, _) = f71_copy(Rules::new().primitive().prelude().external_crates(), &plain);
    assert_eq!(entries, Vec::<String>::new());
    // The bound of a generic: no entry before the fix either (F2, F17).
    let bound: Item = parse_quote!(
        pub struct S<T: ::core::convert::Into<::std::vec::Vec<T>>> {
            pub cl: Cl<T>,
        }
    );
    let (entries, _) = f71_copy(Rules::new().primitive().prelude(), &bound);
    assert_eq!(entries, ["Cl < T >"]);

    // A type that must be an entry in the predicate is F139's: it is written as written, with an
    // error that assumes that its path resolves.
    let required: Item = parse_quote!(
        pub struct S<T>
        where
            Pair<T, T>: ::core::clone::Clone,
        {
            pub cl: Cl<T>,
        }
    );
    let cl = |item: &Item| s(item).replace("Cl < T >", "P < 0usize >");
    assert_eq!(
        f71_vouched(Rules::new().primitive().prelude(), &required),
        (
            vec![(
                Reason::BoundCycle,
                "Pair < T , T >".to_string(),
                vec!["Pair".to_string()]
            )],
            vec!["Cl < T >".to_string()],
            cl(&required)
        )
    );
    // The same for a primitive type that the rule does not allow, which must be an entry: the map
    // that holds it is written whole. With the primitive types allowed, the map is no entry.
    let primitive: Item = parse_quote!(
        pub struct S<T>
        where
            ::std::collections::BTreeMap<T, u8>: ::core::clone::Clone,
        {
            pub cl: Cl<T>,
        }
    );
    assert_eq!(
        f71_vouched(Rules::new().prelude(), &primitive),
        (
            vec![(
                Reason::BoundCycle,
                ":: std :: collections :: BTreeMap < T , u8 >".to_string(),
                vec!["u8".to_string()]
            )],
            vec!["Cl < T >".to_string()],
            cl(&primitive)
        )
    );
    let (entries, _) = f71_copy(Rules::new().primitive().prelude(), &primitive);
    assert_eq!(entries, ["Cl < T >"]);
}

// ── F72 ──────────────────────────────────────────────────────────────────────

/// The type of the first typed argument of the method `name` of `copy`, as tokens.
fn f72_first_input(copy: &ItemTrait, name: &str) -> String {
    let sig = copy
        .items
        .iter()
        .find_map(|item| match item {
            TraitItem::Fn(method) if method.sig.ident == name => Some(&method.sig),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no method `{}`", name));
    sig.inputs
        .iter()
        .find_map(|input| match input {
            FnArg::Typed(arg) => Some(s(&*arg.ty)),
            FnArg::Receiver(_) => None,
        })
        .unwrap_or_else(|| panic!("`{}` has no typed input", name))
}

/// F72 (fixed): a type copied as written for a method lifetime is so only where the copy leaves the
/// lifetime unconstrained.
///
/// Trigger: `fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;` and `fn g<'x>(&self, a: Wrap<'x>, b: &'x u8)
/// -> &'x u8;` in one trait: `f` keeps `Wrap<'x>` as written (F48); in `g`, where `b` keeps `'x`,
/// it is an entry, but the copy kept it as written too (E0412).
/// Fix: the Visitor scans the inputs with the entries replaced, with the Leaker's own scan, and
/// applies the part only where the lifetime stays unconstrained. Limitation: per signature, not per
/// place.
#[test]
fn f72_a_type_copied_as_written_for_a_method_lifetime_is_left_only_where_the_copy_leaves_it_unconstrained(
) {
    let unconstrained = Reason::UnconstrainedLifetime;
    let wrap = "Wrap < 'x >";
    let as_written = wrap.to_string();
    let entry = "P < 0usize >".to_string();

    // The trigger: `f` has the error and keeps the type, `g` has the entry.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            fn g<'x>(&self, a: Wrap<'x>, b: &'x u8) -> &'x u8;
        }
    );
    let (copy, errors, entries) = f63_leak(common::std_config(), &item);
    assert_eq!(errors, [(unconstrained, wrap.to_string())]);
    assert_eq!(entries, [wrap]);
    assert_eq!(
        copy,
        "trait Tr { fn f < 'x > (& self , a : Wrap < 'x >) -> & 'x u8 ; \
         fn g < 'x > (& self , a : P < 0usize > , b : & 'x u8) -> & 'x u8 ; }"
    );
    // `g` alone, as it was.
    let item_g: ItemTrait = parse_quote!(
        trait Tr {
            fn g<'x>(&self, a: Wrap<'x>, b: &'x u8) -> &'x u8;
        }
    );
    let (copy_g, errors, _) = f63_leak(common::std_config(), &item_g);
    assert_eq!(errors, []);
    assert_eq!(
        copy_g,
        "trait Tr { fn g < 'x > (& self , a : P < 0usize > , b : & 'x u8) -> & 'x u8 ; }"
    );

    // The same for a macro that writes the methods one by one (`visit_signature_mut()`).
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().kept();
    let replace = |_: Type, ix: EntryId, _: &Context| -> Type { parse_quote!(P<#ix>) };
    let signatures: [(Signature, &str); 2] = [
        (
            parse_quote!(fn f<'x>(&self, a: Wrap<'x>) -> &'x u8),
            "fn f < 'x > (& self , a : Wrap < 'x >) -> & 'x u8",
        ),
        (
            parse_quote!(fn g<'x>(&self, a: Wrap<'x>, b: &'x u8) -> &'x u8),
            "fn g < 'x > (& self , a : P < 0usize > , b : & 'x u8) -> & 'x u8",
        ),
    ];
    for (sig, expected) in signatures {
        let mut copy = sig.clone();
        common::visitor(&referrer, context, replace).visit_signature_mut(&mut copy);
        assert_eq!(s(&copy), expected, "{}", s(&sig));
    }
    let _ = referrer.finish();

    // The input that keeps the lifetime, in other positions: the type is the entry in `g`.
    let keepers = [
        "&'x u8",
        "&'x mut u8",
        "Option<&'x u8>",
        "(u8, &'x u8)",
        "[&'x u8; 2]",
        "Box<&'x u8>",
        "fn(&'x u8)",
        "Box<dyn Fn(&'x u8)>",
        "*const &'x u8",
    ];
    for keeper in keepers {
        let keeper: Type = syn::parse_str(keeper).unwrap();
        let item: ItemTrait = parse_quote!(
            trait Tr {
                fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
                fn g<'x>(&self, a: Wrap<'x>, b: #keeper) -> &'x u8;
            }
        );
        let (copy, errors, _) = f63_leak(common::std_config(), &item);
        let copy: ItemTrait = syn::parse_str(&copy).unwrap();
        let what = s(&keeper);
        assert_eq!(errors, [(unconstrained, wrap.to_string())], "{}", what);
        assert_eq!(f72_first_input(&copy, "f"), as_written, "{}", what);
        assert_eq!(f72_first_input(&copy, "g"), entry, "{}", what);
    }
    // The receiver keeps it: the type is the entry in `h`.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            fn h<'x>(&'x self, a: Wrap<'x>) -> &'x u8;
        }
    );
    let (copy, errors, _) = f63_leak(common::std_config(), &item);
    let copy: ItemTrait = syn::parse_str(&copy).unwrap();
    assert_eq!(errors, [(unconstrained, wrap.to_string())]);
    assert_eq!(f72_first_input(&copy, "f"), as_written);
    assert_eq!(f72_first_input(&copy, "h"), entry);

    // Both signatures are errors, so both keep the type as written: `f2` and `f3` (two ways, each
    // through a `Wrap<'x>`) and `f4` (a lifetime that only a projection of the trait keeps, which
    // constrains nothing); `g` has the entry. The projection is a `Self::A<'x>` of a GAT.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            type A<'a>;
            fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            fn f2<'x>(&self, a: Wrap<'x>) -> &'x u8;
            fn f3<'x>(&self, a: Wrap<'x>, b: *mut Wrap<'x>) -> &'x u8;
            fn f4<'x>(&self, a: Wrap<'x>, b: Self::A<'x>) -> &'x u8;
            fn g<'x>(&self, a: Wrap<'x>, b: &'x u8) -> &'x u8;
        }
    );
    let (copy, errors, entries) = f63_leak(common::std_config(), &item);
    let copy: ItemTrait = syn::parse_str(&copy).unwrap();
    assert_eq!(errors, vec![(unconstrained, wrap.to_string()); 5]);
    assert_eq!(entries, [wrap]);
    for name in ["f", "f2", "f3", "f4"] {
        assert_eq!(f72_first_input(&copy, name), as_written, "{}", name);
    }
    assert_eq!(f72_first_input(&copy, "g"), entry);
    assert!(s(&copy)
        .contains("fn f3 < 'x > (& self , a : Wrap < 'x > , b : * mut Wrap < 'x >) -> & 'x u8"));

    // A rule that allows no `Option`: it is leaked too, so `g` has two errors, and both types stay
    // as written there; `k` keeps the lifetime in a reference, and has the entry.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            fn g<'x>(&self, a: Wrap<'x>, b: Option<&'x u8>) -> &'x u8;
            fn k<'x>(&self, a: Wrap<'x>, b: &'x u8) -> &'x u8;
        }
    );
    let (copy, errors, entries) = f63_leak(Rules::new().primitive(), &item);
    let causes: Vec<String> = errors.iter().map(|(_, cause)| cause.clone()).collect();
    assert_eq!(causes, [wrap, wrap, "Option < & 'x u8 >"].map(String::from));
    assert_eq!(entries, [wrap]);
    let copy: ItemTrait = syn::parse_str(&copy).unwrap();
    assert_eq!(f72_first_input(&copy, "f"), as_written);
    assert_eq!(f72_first_input(&copy, "g"), as_written);
    assert_eq!(f72_first_input(&copy, "k"), entry);

    // The mark names two lifetimes, and one of them is kept: `f` and `h` have the error for `'x`
    // (`Wrap2<'x, 'y>` is the only input that names it), so the type stays as written; in `g` every
    // input keeps one of them, so it is the entry.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'x, 'y>(&self, a: Wrap2<'x, 'y>, b: &'y u8) -> (&'x u8, &'y u8);
            fn g<'x, 'y>(&self, a: Wrap2<'x, 'y>, b: &'x u8, c: &'y u8) -> (&'x u8, &'y u8);
            fn h<'x, 'y>(&self, a: Wrap2<'x, 'y>, b: &'y u8) -> (&'x u8, &'y u8);
        }
    );
    let (copy, errors, entries) = f63_leak(common::std_config(), &item);
    let copy: ItemTrait = syn::parse_str(&copy).unwrap();
    assert_eq!(
        errors,
        vec![(unconstrained, "Wrap2 < 'x , 'y >".to_string()); 2]
    );
    assert_eq!(entries, ["Wrap2 < 'x , 'y >"]);
    assert_eq!(f72_first_input(&copy, "f"), "Wrap2 < 'x , 'y >");
    assert_eq!(f72_first_input(&copy, "g"), entry);
    assert_eq!(f72_first_input(&copy, "h"), "Wrap2 < 'x , 'y >");

    // Another lifetime name is another type: the part of `f` is not the one of `g`.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f<'x>(&self, a: Wrap<'x>) -> &'x u8;
            fn g<'y>(&self, a: Wrap<'y>, b: &'y u8) -> &'y u8;
        }
    );
    let (copy, _, entries) = f63_leak(common::std_config(), &item);
    assert_eq!(entries, ["Wrap < 'y >"]);
    assert_eq!(
        copy,
        "trait Tr { fn f < 'x > (& self , a : Wrap < 'x >) -> & 'x u8 ; \
         fn g < 'y > (& self , a : P < 0usize > , b : & 'y u8) -> & 'y u8 ; }"
    );
}

// ── F73 ──────────────────────────────────────────────────────────────────────

/// F73 (fixed): `Referrer::complete_args()` braced a braced const argument twice, where its
/// `Substitute` braces it once (F66).
///
/// Trigger: `trait Tr<const N: usize, U = [u8; { N }], V = Rel<{ N }>>` and `impl<const M: usize>
/// Tr<{ M }> for G<M>`: the default became `[u8; { { M } }]` (fixture 9246).
/// Cause: the completion braced the given block `{ M }` as it was.
/// Fix: both write the value with one helper: a block that holds the value alone is taken off, then
/// the value is braced once.
#[test]
fn f73_complete_args_braces_a_braced_const_argument_once() {
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(
        const N: usize,
        U = [u8; { N }],
        V = Rel<{ N }>,
        W = [u8; N],
        X = Rel<N>,
        Y = [u8; { N + 1 }]
    );
    let defaults: Vec<Type> = params
        .iter()
        .filter_map(|param| match param {
            GenericParam::Type(param) => param.default.clone(),
            _ => None,
        })
        .collect();
    let only_n: Punctuated<GenericParam, Token![,]> = parse_quote!(const N: usize);
    for arg in ["{ M }", "M", "3", "{ 3 }", "{ 1 + 1 }", "{ { M } }"] {
        let site = arguments(&[arg]);
        let completed = complete_args_of(&params, &site).unwrap();
        assert_eq!(completed.len(), params.len(), "{}", arg);
        for (default, completed) in defaults.iter().zip(&completed[1..]) {
            let expected =
                common::substitute_type(default, common::answers(&only_n, &site), None).unwrap();
            assert_eq!(s(completed), s(&expected), "{} with {}", s(default), arg);
        }
    }
    // The trigger, with the exact tokens.
    let completed = complete_args_of(&params, &arguments(&["{ M }"])).unwrap();
    let tokens: Vec<String> = completed.iter().map(s).collect();
    assert_eq!(
        tokens[..5],
        [
            "M",
            "[u8 ; { M }]",
            "Rel < { M } >",
            "[u8 ; { M }]",
            "Rel < M >"
        ]
    );
    let completed = complete_args_of(&params, &arguments(&["{ 1 + 1 }"])).unwrap();
    assert_eq!(s(&completed[1]), "[u8 ; { 1 + 1 }]");
    assert_eq!(s(&completed[2]), "Rel < { 1 + 1 } >");
}

// ── F75 ──────────────────────────────────────────────────────────────────────

/// F75 (fixed): a `common::Impl` that declared the parameter for the implementor had generics
/// without angle brackets, so `r.item` differed from the impl written by hand.
///
/// Trigger: `trait Tr { fn f(&self) -> Rel<Self>; }`: the impl declares `__S` alone; the tokens
/// were right, but `syn` compares `<` and `>` as `Option`s.
/// Fix: the impl sets them when it inserts the parameter. The test compares each impl with what
/// `syn` reads from its tokens.
#[test]
fn f75_the_generics_of_a_repeater_impl_have_their_angle_brackets() {
    let item: ItemStruct = parse_quote!(
        struct S(Rel);
    );
    let mut leaker = common::std_leaker();
    leaker.intern_struct(&item);
    let result = leaker.into_referrer();
    let repeater = common::repeater();
    let r = common::impls(&result, &common::projection(repeater.clone(), 5)).remove(0);
    let key = common::key(5, r.entry);
    let module_trait = common::repeater_trait(&r);
    let expected: ItemImpl = parse_quote!(
        impl #module_trait<(), #key> for () {
            type Type = Rel;
        }
    );
    assert_eq!(r.item, common::attributed(expected));
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&parse_quote!(
        trait Tr {
            fn f(&self) -> Rel<Self>;
        }
    ));
    let r = common::impls(
        &leaker.into_referrer(),
        &common::projection(repeater.clone(), 5),
    )
    .remove(0);
    let key = common::key(5, r.entry);
    let module_trait = common::repeater_trait(&r);
    let expected: ItemImpl = parse_quote!(
        impl<__S: ?::core::marker::Sized + Tr> #module_trait<(), #key> for __S {
            type Type = Rel<__S>;
        }
    );
    assert_eq!(r.item, common::attributed(expected));

    // The impl is what `syn` reads from its tokens, whether the context has generics or not, and
    // for each way to name the implementor.
    let items: Vec<Item> = vec![
        parse_quote!(
            struct S(Rel);
        ),
        parse_quote!(
            struct S<T>(Rel<T>);
        ),
        parse_quote!(
            struct S<'a, T: 'a, const N: usize>(&'a Rel<T, N>);
        ),
        parse_quote!(
            trait Tr {
                fn f(&self) -> Rel;
            }
        ),
        parse_quote!(
            trait Tr<T> {
                fn f(&self) -> Rel<T, Self>;
            }
        ),
    ];
    let mut compared = 0;
    for item in items {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        for id in [5, 6, 7] {
            let impls = common::impls(&result, &common::projection(repeater.clone(), id));
            for r in impls {
                let what = format!("{}: {} ({})", s(&item), r.entry, id);
                let read: ItemImpl = parse2(quote!(#r)).unwrap();
                assert_eq!(r.item, read, "{}", what);
                compared += 1;
            }
        }
    }
    assert!(compared >= 10, "{}", compared);
}

// ── F74 ──────────────────────────────────────────────────────────────────────

/// F74 (fixed): `complete_args()` left the associated type of an earlier parameter in a default as
/// written (`U = T::Item`), where its `Substitute` writes `<value>::Item`.
///
/// Trigger: `trait Tr<T: Iterator, U = T::Item>` and `impl<I: Iterator> Tr<I> for G<I>`: the
/// completed arguments were `[I, T::Item]`, and `T` is not in the impl (E0433). No fixture: stable
/// rustc rejects `T::Item` in a default.
/// Fix: `T::A..` with `T` an earlier parameter is written `<value>::A..`; an argument that is no
/// identifier gets the trait of the one bound (F90).
#[test]
fn f74_complete_args_writes_the_associated_type_of_an_earlier_parameter() {
    // The trigger.
    let params: Punctuated<GenericParam, Token![,]> =
        parse_quote!(T, U = T::Item, V = Vec<T::Item>);
    let completed = complete_args_of(&params, &arguments(&["I"])).unwrap();
    let completed: Vec<String> = completed.iter().map(s).collect();
    assert_eq!(completed, ["I", "< I > :: Item", "Vec < < I > :: Item >"]);
    // An argument that is not an identifier needs the trait (F90): the one bound of `T`.
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(T: Iterator, U = T::Item);
    let completed = complete_args_of(&params, &arguments(&["IntoIter<u8>"])).unwrap();
    assert_eq!(s(&completed[1]), "< IntoIter < u8 > as Iterator > :: Item");

    // Each default is what the `Substitute` writes for it, whatever the argument. Where `T::A` needs
    // a trait (`T` has no bound here), only the default fails, with the first such path; the
    // `Substitute` writes it for rustc to report.
    let only_t: Punctuated<GenericParam, Token![,]> = parse_quote!(T);
    for written in [
        "T::Item",
        "Vec<T::Item>",
        "Option<(T, T::Item)>",
        "&'static T::Item",
        "[T::Item; 3]",
        "T::A<T>",
        "T::A<T::B>",
        "T::A::B",
        "<T as Iterator>::Item",
        "Box<dyn Fn(T::Item) -> T::Other>",
        "fn(T::Item) -> u8",
        // Not a parameter: left as written.
        "X::Item",
        "::T::Item",
    ] {
        for arg in [
            "I",
            "IntoIter<u8>",
            "(u8, i8)",
            "&'static str",
            "dyn Tr + Send",
        ] {
            let default: Type = parse_str(written).unwrap();
            let params: Punctuated<GenericParam, Token![,]> = parse_quote!(T, U = #default);
            let site = arguments(&[arg]);
            let expected = common::substitute_type(&default, common::answers(&only_t, &site), None)
                .map(|expected| s(&expected))
                .unwrap();
            match complete_args_of(&params, &site) {
                Ok(completed) => assert_eq!(s(&completed[1]), expected, "{} with {}", written, arg),
                Err(DigitProjectionError::AmbiguousAssociatedType(path)) => {
                    assert!(expected.contains(&s(&*path)), "{} with {}", written, arg)
                }
                Err(other) => panic!("{} with {}: {}", written, arg, other),
            }
        }
    }
    // A name that is no parameter before the default is not an argument.
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(T, U = X::Item);
    let completed = complete_args_of(&params, &arguments(&["I"])).unwrap();
    assert_eq!(s(&completed[1]), "X :: Item");
}

// ── F76 ──────────────────────────────────────────────────────────────────────

/// The impl with its trait `crate::__repeater::Repeater{N}` written `crate::Repeater`, as the
/// tables of F76 name it.
fn plain_repeater(imp: ItemImpl) -> ItemImpl {
    common::with_plain_repeater(imp, &common::repeater(), &parse_quote!(crate::Repeater))
}

/// F76 (fixed): the parameter that an impl declares for `Self` clashed with a generic of the entry
/// that has the same name.
///
/// Trigger: `struct S<__S>(Rel<__S>)`, or a trait `Tr<__S>` whose method returns `Rel<Self, __S>`:
/// the impl declared `__S` twice (E0403, fixture 9248). Only traits need the case now.
/// Fix: the impl takes the given name unless the entry, its context or its bound uses it, else the
/// first free of `{name}0`, `{name}1`, ... A lifetime of that name is no clash.
#[test]
fn f76_the_parameter_for_self_does_not_clash_with_a_generic_of_the_entry() {
    let repeater = common::repeater();
    let impls_of = |item: Item| -> Vec<ItemImpl> {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        assert!(result.errors().is_empty(), "{}", s(&item));
        let impls = result.repeater_impls(&common::projection(repeater.clone(), 5));
        impls.into_iter().map(plain_repeater).collect()
    };
    let key0 = common::key(5, parse_quote!(0));

    // The trigger: the generic of the entry is `__S`, and the entry needs `Self`.
    // The trait's `Self` is `__S0`, and the bound names the trait's own `__S`.
    let item_self: Item = parse_quote!(
        trait Tr<__S> {
            fn f(&self) -> Rel<Self, __S>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S, __S0: ?::core::marker::Sized + Tr<__S>> crate::Repeater<(__S,), #key0> for __S0 {
            type Type = Rel<__S0, __S>;
        }
    );
    assert_eq!(impls_of(item_self), [expected]);

    // The next free name: `__S0` is used too. A const parameter keeps its place after the types.
    let item: Item = parse_quote!(
        trait Tr<__S, __S0, const N: usize> {
            fn f(&self) -> Rel<Self, __S, __S0, N>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S, __S0, __S1: ?::core::marker::Sized + Tr<__S, __S0, N>, const N: usize>
            crate::Repeater<(__S, __S0, [(); N]), #key0> for __S1
        {
            type Type = Rel<__S1, __S, __S0, N>;
        }
    );
    assert_eq!(impls_of(item), [expected]);

    // A lifetime named like the parameter is no clash, a type of that name that is not declared is.
    let item: Item = parse_quote!(
        trait Tr<'__S> {
            fn f(&self) -> Rel<'__S, Self>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<'__S, __S: ?::core::marker::Sized + Tr<'__S>>
            crate::Repeater<(&'__S (),), #key0> for __S
        {
            type Type = Rel<'__S, __S>;
        }
    );
    assert_eq!(impls_of(item), [expected]);
    let item: Item = parse_quote!(
        trait Tr<T> {
            fn f(&self) -> Rel<Self, T, __S>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<T, __S0: ?::core::marker::Sized + Tr<T>> crate::Repeater<(T,), #key0> for __S0 {
            type Type = Rel<__S0, T, __S>;
        }
    );
    assert_eq!(impls_of(item), [expected]);

    // No clash, no change: the name is the one given.
    let item: Item = parse_quote!(
        trait Tr<T> {
            fn f(&self) -> Rel<Self, T>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<T, __S: ?::core::marker::Sized + Tr<T>> crate::Repeater<(T,), #key0> for __S {
            type Type = Rel<__S, T>;
        }
    );
    assert_eq!(impls_of(item), [expected]);
    // A struct that names `Self` declares none, nor does an entry that does not need it: its impl
    // is for `()`, so nothing is renamed.
    let item: Item = parse_quote!(
        struct S<__S>(Rel<Self, __S>);
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S> crate::Repeater<(__S,), #key0> for S<__S> {
            type Type = Rel<Self, __S>;
        }
    );
    assert_eq!(impls_of(item), [expected]);
    let item: Item = parse_quote!(
        struct S<__S>(Rel<__S>);
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S> crate::Repeater<(__S,), #key0> for () {
            type Type = Rel<__S>;
        }
    );
    assert_eq!(impls_of(item), [expected]);
}

/// F76: a name that only the tokens of a macro use (`::p::m!(__S)`) is taken too, and so is the
/// parameter of an entry for any type, in the bound that names `Self` too.
#[test]
fn f76_the_name_in_the_tokens_of_a_macro_is_taken_and_so_is_the_one_of_an_any_entry() {
    let repeater = common::repeater();
    let impls_of = |result: Referrer| -> Vec<ItemImpl> {
        assert!(result.errors().is_empty());
        let impls = result.repeater_impls(&common::projection(repeater.clone(), 5));
        impls.into_iter().map(plain_repeater).collect()
    };
    let top_level = |item: Item| -> Referrer {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, &item);
        leaker.into_referrer()
    };
    let (key0, key1) = (
        common::key(5, parse_quote!(0)),
        common::key(5, parse_quote!(1)),
    );

    // The macro is in the type of an entry that needs no `Self`: its impl is for `()` and declares
    // no parameter, so nothing is renamed.
    let item: Item = parse_quote!(
        struct S<T>(Rel<T, ::p::m!(__S)>);
    );
    let expected: ItemImpl = parse_quote!(
        impl<T> crate::Repeater<(T,), #key0> for () {
            type Type = Rel<T, ::p::m!(__S)>;
        }
    );
    assert_eq!(impls_of(top_level(item)), [expected]);

    // The macro is in a bound of the generic that the entry uses: the entry `::p::m!(__S)` has no
    // generics and its own tokens, and `Rel<T>` carries the bound. Both are for `()`.
    let item: Item = parse_quote!(
        struct S<T: ::p::Tr<::p::m!(__S)>>(Rel<T>);
    );
    let expected: [ItemImpl; 2] = [
        parse_quote!(
            impl crate::Repeater<(), #key0> for () {
                type Type = ::p::m!(__S);
            }
        ),
        parse_quote!(
            impl<T: ::p::Tr<::p::m!(__S)>> crate::Repeater<(T,), #key1> for () {
                type Type = Rel<T>;
            }
        ),
    ];
    assert_eq!(impls_of(top_level(item)), expected);
    // The entry of a trait's `Self` has the parameter, which the name in the bound takes.
    let item: Item = parse_quote!(
        trait Tr<T: ::p::Tr<::p::m!(__S)>> {
            fn f(&self) -> Rel<Self, T>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<T: ::p::Tr<::p::m!(__S)>, __S0: ?::core::marker::Sized + Tr<T>>
            crate::Repeater<(T,), #key1> for __S0
        {
            type Type = Rel<__S0, T>;
        }
    );
    assert_eq!(impls_of(top_level(item))[1], expected);
    let item: Item = parse_quote!(
        struct S<T>(Rel<T>)
        where
            ::p::m!(__S): Clone;
    );
    let expected: [ItemImpl; 2] = [
        parse_quote!(
            impl crate::Repeater<(), #key0> for () {
                type Type = ::p::m!(__S);
            }
        ),
        parse_quote!(
            impl<T> crate::Repeater<(T,), #key1> for () {
                type Type = Rel<T>;
            }
        ),
    ];
    assert_eq!(impls_of(top_level(item)), expected);

    // The implementor of a trait is a parameter too, and the macro is in the type.
    let item: Item = parse_quote!(
        trait Tr<T> {
            fn f(&self) -> Rel<Self, T, ::p::m!(__S)>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<T, __S0: ?::core::marker::Sized + Tr<T>> crate::Repeater<(T,), #key0> for __S0 {
            type Type = Rel<__S0, T, ::p::m!(__S)>;
        }
    );
    assert_eq!(impls_of(top_level(item)), [expected]);

    // An entry for any type: the generic of the nested struct is `__S`, and so is the parameter
    // that the impl would declare for the type.
    let item: Item = parse_quote!(
        pub struct S<__S: ::core::convert::AsRef<Self>>(pub u8, pub Rel<__S>);
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S: ::core::convert::AsRef<__S0>, __S0: ?::core::marker::Sized>
            crate::Repeater<(__S,), #key0> for __S0
        {
            type Type = Rel<__S>;
        }
    );
    let result = nested_analysis(&item);
    let referrer = result.clone().clean();
    assert!(matches!(
        common::entry(&referrer, 0).self_ty.as_ref(),
        Some(SelfRequirement::Any)
    ),);
    assert_eq!(impls_of(result), std::slice::from_ref(&expected),);
}

// ── F77 ──────────────────────────────────────────────────────────────────────

/// F77 (fixed): a path of the Repeater with arguments was not refused, and each place that wrote
/// the trait's arguments put them after the path's.
///
/// Trigger: `crate::Repeater<u8>` as the Repeater's path: impls, projections and slots were written
/// `crate::Repeater<u8><(T,)>`, which `parse_quote!` refused late.
/// Fix: one helper appends the arguments to the last segment and panics, naming the path, if it has
/// any ("the path of the Repeater module has no arguments: `..`"; an empty `<>` counts as none).
/// `DigitRepeater::try_new()` checks it, and the path of a projection cannot change afterwards.
#[test]
fn f77_the_path_of_the_repeater_is_checked_before_it_is_used() {
    let item: Item = parse_quote!(
        struct S<T, const N: u8, const B: bool, const M: u128, const L: usize>(Rel<T, N, B, M, L>);
    );
    let mut leaker = common::std_leaker();
    common::intern_item(&mut leaker, &item);
    let result = leaker.into_referrer();

    // `<>` is the same as no arguments, for the impls, the projection and the slots (the consts of
    // the item have one each: `u8`, `bool`, `u128` and `usize`). The paths
    // with an empty list are parsed from text: rustfmt removes `<>` inside `parse_quote!`.
    let pairs: Vec<(Path, Vec<Path>)> = ["crate::Repeater", "::a::Repeater", "Repeater"]
        .iter()
        .map(|&bare| {
            let empties: Vec<Path> = [format!("{}<>", bare), format!("{}::<>", bare)]
                .iter()
                .map(|text| {
                    let path = parse_str::<Path>(text).unwrap();
                    match &path.segments.last().unwrap().arguments {
                        PathArguments::AngleBracketed(args) => {
                            assert!(args.args.is_empty(), "{}", text)
                        }
                        other => panic!("{} has {:?}", text, other),
                    }
                    path
                })
                .collect();
            let bare = parse_str::<Path>(bare).unwrap();
            assert!(bare.segments.last().unwrap().arguments.is_none());
            (bare, empties)
        })
        .collect();
    let referrer = result.clone().clean();
    let (ix, _, context) = referrer.iter().next().unwrap();
    let mut compared = 0;
    for (bare, empties) in &pairs {
        let impls = |repeater: &Path| -> Vec<common::Impl> {
            common::impls(&result, &common::projection(repeater.clone(), 5))
        };
        for empty in empties {
            {
                let (without, with) = (impls(bare), impls(empty));
                assert_eq!(with, without, "{}", s(empty));
                // The path of the trait is a trait of the module (`bare`) with the one argument of
                // the entry, after no other.
                let mut expected = bare.clone();
                expected.segments.push(
                    common::repeater_trait(&with[0])
                        .segments
                        .last()
                        .unwrap()
                        .clone(),
                );
                let args = common::impl_args(&with[0]);
                expected.segments.last_mut().unwrap().arguments =
                    PathArguments::AngleBracketed(parse_quote!(<#args>));
                assert_eq!(with[0].path, expected);
                assert_eq!(s(&with[0]), s(&without[0]));
                compared += 1;
            }
            let self_ty: Type = parse_quote!(Self);
            let projection = |repeater: &Path| {
                common::projection(repeater.clone(), 5).type_of(&self_ty, context, ix)
            };
            assert_eq!(
                projection(empty).unwrap(),
                projection(bare).unwrap(),
                "{}",
                s(empty)
            );
            assert!(
                DigitRepeater::try_new(empty.clone(), 17).is_ok(),
                "{}",
                s(empty)
            );
        }
    }
    assert_eq!(compared, 3 * 2);

    // Arguments are refused, with a message that names the path.
    let mut parenthesized: Path = parse_quote!(a::Repeater);
    parenthesized.segments.last_mut().unwrap().arguments =
        PathArguments::Parenthesized(parse_quote!((u8)));
    let bad: [(Path, &str); 4] = [
        (parse_quote!(crate::Repeater<u8>), "crate::Repeater<u8>"),
        (
            parse_quote!(::a::Repeater<(u8, T)>),
            "::a::Repeater<(u8, T)>",
        ),
        (parse_quote!(Repeater<'a>), "Repeater<'a>"),
        (parenthesized, "a::Repeater (u8)"),
    ];
    for (repeater, written) in bad {
        let message = format!(
            "the path of the Repeater module has no arguments: `{}`",
            written
        );
        // `DigitRepeater::try_new()` returns it as an error, and `common::projection()` panics
        // with it.
        assert_eq!(
            DigitRepeater::try_new(repeater.clone(), 17)
                .unwrap_err()
                .to_string(),
            message,
            "DigitRepeater::try_new with {}",
            written
        );
        assert_eq!(
            common::panic_message(|| {
                let _ = common::projection(repeater.clone(), 5);
            }),
            message,
            "DigitRepeater::new with {}",
            written
        );
    }
}

// ── F78 ──────────────────────────────────────────────────────────────────────

/// F78 (fixed): the panic for a context id that the Referrer does not have did not name it.
///
/// Trigger: `visitor()` with a `ContextId` of another Referrer panicked with `no entry found for
/// key`.
/// Fix: `visitor()` panics with `the context N is not one of this Referrer`.
#[test]
fn f78_an_id_that_the_referrer_does_not_have_is_named_in_the_panic() {
    let item: Item = parse_quote!(
        struct S(Rel);
    );
    let (_, referrer) = analyze_in(common::std_leaker(), &item).unwrap();
    // A context of another Referrer: the ids are small numbers, so one beyond them.
    let unknown: ContextId = parse_quote!(99);
    assert_eq!(
        common::panic_message(|| {
            let _ = common::visitor(&referrer, unknown, |ty, _, _| ty);
        }),
        "the context 99 is not one of this Referrer"
    );
}

// ── F79 ──────────────────────────────────────────────────────────────────────

/// F79 (fixed, docs only): the docs said that the rule is never asked about a path that starts with
/// `Self`, but a rule on `Self` accepts the error of a `Self` that has no meaning.
///
/// That error (`SelfWithoutMeaning`) is gone: rustc reports a `Self` without meaning (E0411),
/// `Self` and `Rel<Self>` have no error, and the rule is never asked about `Self`.
#[test]
fn f79_a_rule_on_self_is_never_asked_and_accepts_nothing() {
    let ty: Type = parse_quote!(Rel<Self>);
    let self_ty = Assumption::Resolves(parse_quote!(Self));
    let rel = Assumption::Resolves(parse_quote!(Rel));
    fn scope<A: Allow>(leaker: &mut Leaker<A>, ty: &Type) {
        leaker.enter_generics(&Generics::default(), |view| view.visit_type(ty));
    }

    // Without a rule: no error, and no entry.
    let mut leaker = Leaker::new();
    scope(&mut leaker, &ty);
    assert!(leaker.into_referrer().clean().is_empty());

    // The rule is asked about `Rel` as the analysis walks (more than once), never about `Self`.
    let asked = std::cell::RefCell::new(Vec::new());
    let on_self = |assumption: &Assumption| {
        asked.borrow_mut().push(assumption.clone());
        *assumption == Assumption::Resolves(parse_quote!(Self))
    };
    let mut leaker = Leaker::with_rule(on_self);
    scope(&mut leaker, &ty);
    assert!(leaker.into_referrer().finish().is_ok());
    let asked = asked.borrow();
    assert!(!asked.is_empty());
    assert!(asked.iter().all(|cause| *cause == rel));
    assert!(!asked.contains(&self_ty));
    drop(asked);

    // `Self::Item` and `Self` alone have no error either.
    let mut leaker = Leaker::new();
    scope(&mut leaker, &parse_quote!(Wrap<Self::Item>));
    scope(&mut leaker, &parse_quote!(Self));
    scope(&mut leaker, &parse_quote!(Self::Item));
    assert!(leaker.into_referrer().finish().is_ok());
}

// ── F82 ──────────────────────────────────────────────────────────────────────

/// F82 (fixed): a receiver `self: &Box<Self>` (or `&Rc<Self>`, `&Arc<Self>`) was taken to give its
/// lifetime to the elided output, as rustc does only from 1.81 (the MSRV is 1.56).
///
/// Trigger: `impl S { fn m<'a, T: 'a>(self: &Box<Self>, y: &u8, x: Rel<T>) -> &u8 { .. } }` was
/// accepted with the entry `Rel<T>`, whose copy names `'a`: before 1.81 the receiver is not
/// counted, so the inputs have two lifetimes (E0106).
/// Fix: only a reference to `Self` (`&self`, `self: &mut Self`, `Pin<&Self>`, `Box<&Self>`) or to
/// another type that may be the impl's (`&S`) counts; another receiver is left out, so `Rel<T>` is
/// an error where the receiver has a lifetime (without one the copy names the output, F141).
/// Limitation: `&Box<S>` counts as a reference to another type.
#[test]
fn f82_a_reference_to_a_box_of_self_gives_no_lifetime_to_the_output() {
    let analyze = |receiver: FnArg| -> Vec<String> {
        let item: ItemImpl = parse_quote!(
            impl S {
                fn m<'a, T: 'a>(#receiver, y: &u8, x: Rel<T>) -> &u8 {
                    loop {}
                }
            }
        );
        let mut leaker = Leaker::with_rule(Rules::new().primitive().std_crates());
        leaker.intern_impl(&item);
        let result = leaker.into_referrer();
        result
            .errors()
            .iter()
            .map(|error| error.message.clone())
            .collect()
    };

    // The receivers that have a reference to `Self`: it gives its lifetime to the output, so adding
    // `'a` to `x` is fine (rustc 1.56 and later).
    let giving: Vec<FnArg> = vec![
        parse_quote!(&self),
        parse_quote!(&mut self),
        parse_quote!(&'a self),
        parse_quote!(self: &Self),
        parse_quote!(self: &mut Self),
        parse_quote!(self: &'a Self),
        parse_quote!(self: &S),
        parse_quote!(self: ::std::boxed::Box<&Self>),
        parse_quote!(self: ::std::rc::Rc<&Self>),
        parse_quote!(self: ::std::pin::Pin<&Self>),
        parse_quote!(self: ::std::pin::Pin<&mut Self>),
        parse_quote!(self: &::std::pin::Pin<&Self>),
    ];
    for receiver in giving {
        let what = s(&receiver);
        assert_eq!(analyze(receiver), Vec::<String>::new(), "{}", what);
    }

    // A receiver with no lifetime: the inputs have `y` and, in the copy, `'a`, and the copy names
    // the output with the one of `y` (F141).
    assert_eq!(
        analyze(parse_quote!(self: ::std::boxed::Box<Self>)),
        Vec::<String>::new()
    );
    assert_eq!(analyze(parse_quote!(self)), Vec::<String>::new());
    // A reference to a type that holds `Self`: rustc before 1.81 leaves it out of the count, and
    // the copy cannot name the output, whose lifetime it does not know.
    let expected =
        ["`Rel<T>` cannot be leaked because of an elided lifetime, which a Repeater impl cannot name"];
    let leaving: Vec<FnArg> = vec![
        parse_quote!(self: &::std::boxed::Box<Self>),
        parse_quote!(self: &::std::rc::Rc<Self>),
        parse_quote!(self: &::std::sync::Arc<Self>),
        parse_quote!(self: &mut ::std::boxed::Box<Self>),
    ];
    for receiver in leaving {
        let what = s(&receiver);
        assert_eq!(analyze(receiver), expected, "{}", what);
    }
}

// ── F83 ──────────────────────────────────────────────────────────────────────

/// F83 (fixed): the Referrer did not see every name that a block declares, so it replaced a type in
/// the block that names one by the entry of the same tokens outside.
///
/// Trigger: `impl S { pub fn f(_x: b) { use ::p::m::b::{self}; let _y: b = b::X; } }` with
/// `check_values`: the parameter's `b` is an entry, the body's `b` is what the block imports; the
/// copy replaced both (E0308). Same for a block's `const fn n` with `[u8; n()]` (fixture 9249) and
/// a `macro_rules!` named like a type.
/// Fix: one list of declared names serves Leaker and Referrer: types, traits, consts, statics,
/// functions, modules, `macro_rules!`, extern crates, and what a `use` brings in (`as _` and a glob
/// bring none). Namespaces are not told apart.
#[test]
fn f83_a_block_hides_the_entries_that_name_what_it_declares() {
    let copy = |item: &ItemImpl| -> String {
        let mut leaker = Leaker::with_rule(Rules::new().primitive());
        leaker.check_values = true;
        leaker.check_bodies = true;
        let context = leaker.intern_impl(item);
        let referrer = leaker.into_referrer().recovered();
        let mut copy = item.clone();
        let mut visitor = common::visitor(&referrer, context, common::placeholder);
        visitor.visit_item_impl_mut(&mut copy);
        s(&copy)
    };
    // Each item has the entry of its first parameter, `P<0usize>` (the self type is none), and a
    // type in the block that either is the same tokens or is not.
    let cases: Vec<(&str, ItemImpl, ItemImpl)> = vec![
        (
            "use a::b::{self}",
            parse_quote!(
                impl S {
                    pub fn f(_x: b) {
                        use ::p::m::b::{self};
                        let _y: b = b::X;
                    }
                }
            ),
            parse_quote!(
                impl S {
                    pub fn f(_x: P<0usize>) {
                        use ::p::m::b::{self};
                        let _y: b = b::X;
                    }
                }
            ),
        ),
        (
            "use a::{b::{self}, c}",
            parse_quote!(
                impl S {
                    pub fn f(_x: b) {
                        use ::p::m::{b::{self}, c};
                        let _y: b = b::X;
                    }
                }
            ),
            parse_quote!(
                impl S {
                    pub fn f(_x: P<0usize>) {
                        use ::p::m::{b::{self}, c};
                        let _y: b = b::X;
                    }
                }
            ),
        ),
        (
            "use a::b (the name was seen)",
            parse_quote!(
                impl S {
                    pub fn f(_x: b) {
                        use ::p::m::b;
                        let _y: b = b::X;
                    }
                }
            ),
            parse_quote!(
                impl S {
                    pub fn f(_x: P<0usize>) {
                        use ::p::m::b;
                        let _y: b = b::X;
                    }
                }
            ),
        ),
        (
            "const fn n",
            parse_quote!(
                impl S {
                    pub fn f(_x: [u8; n()]) {
                        const fn n() -> usize {
                            3
                        }
                        let _a: [u8; n()] = [0; 3];
                    }
                }
            ),
            parse_quote!(
                impl S {
                    pub fn f(_x: P<0usize>) {
                        const fn n() -> usize {
                            3
                        }
                        let _a: [u8; n()] = [0; 3];
                    }
                }
            ),
        ),
        (
            "macro_rules! m, named like a type",
            parse_quote!(
                impl S {
                    pub fn f(_x: Wrap<m>) {
                        macro_rules! m {
                            () => {};
                        }
                        let _a: Wrap<m> = loop {};
                    }
                }
            ),
            parse_quote!(
                impl S {
                    pub fn f(_x: P<0usize>) {
                        macro_rules! m {
                            () => {};
                        }
                        let _a: Wrap<m> = loop {};
                    }
                }
            ),
        ),
        // The names that a `use` does not bring: `self as c` brings `c`, `as _` none.
        (
            "use a::b::{self as c}",
            parse_quote!(
                impl S {
                    pub fn f(_x: b) {
                        use ::p::m::b::{self as c};
                        let _y: b = c::X;
                    }
                }
            ),
            parse_quote!(
                impl S {
                    pub fn f(_x: P<0usize>) {
                        use ::p::m::b::{self as c};
                        let _y: P<0usize> = c::X;
                    }
                }
            ),
        ),
        (
            "use a::b as _",
            parse_quote!(
                impl S {
                    pub fn f(_x: b) {
                        use ::p::m::b as _;
                        let _y: b = loop {};
                    }
                }
            ),
            parse_quote!(
                impl S {
                    pub fn f(_x: P<0usize>) {
                        use ::p::m::b as _;
                        let _y: P<0usize> = loop {};
                    }
                }
            ),
        ),
    ];
    for (name, item, expected) in cases {
        assert_eq!(copy(&item), s(&expected), "{}", name);
    }
}

// ── F84 ──────────────────────────────────────────────────────────────────────

/// F84 (fixed): a where predicate whose bounded type is a generic in parentheses (`where (T): ..`)
/// or in an invisible group (`$t:ty`) was not a bound of the generic.
///
/// Trigger: `fn f<'b, T>(&self, t: T) where (T): ::p::Bound<&'b dyn RelTr>;` in a trait was
/// rejected (`BoundCycle`), where `T: ::p::Bound<..>` has the entry `&'b dyn RelTr`.
/// Fix: the code that tells a generic's bound from another predicate, and the code that moves it to
/// the generic, look through parentheses and groups.
#[test]
fn f84_a_predicate_on_a_generic_in_parentheses_or_a_group_is_a_bound_of_it() {
    // Wraps the bounded type of each predicate in an invisible group.
    struct Group;
    impl VisitMut for Group {
        fn visit_predicate_type_mut(&mut self, i: &mut PredicateType) {
            let inner = std::mem::replace(&mut i.bounded_ty, Type::Verbatim(Default::default()));
            i.bounded_ty = Type::Group(TypeGroup {
                group_token: Default::default(),
                elem: Box::new(inner),
            });
        }
    }
    // The errors, the entries with their generics, the serialized Referrer, whether it reads back
    // equal, and the copy with `P<ix>` for each entry.
    let outcome = |item: &Item| {
        let mut leaker = common::std_leaker();
        let context = common::intern_item(&mut leaker, item);
        let result = leaker.into_referrer();
        let errors = messages(result.errors());
        let referrer = result.clean();
        let entries: Vec<(String, String)> = referrer
            .iter()
            .map(|(_, ty, context)| (s(ty), s(&context.generics)))
            .collect();
        let tokens = s(&referrer);
        let back: Referrer = syn::parse_str(&tokens).unwrap();
        assert!(back == referrer, "{} reads back as another", tokens);
        let mut copy = item.clone();
        common::visitor(&referrer, context, common::placeholder).visit_item_mut(&mut copy);
        (errors, entries, tokens, s(&copy))
    };
    // The same item with the predicate written in each way, and its entry with its generics.
    let forms: Vec<(Item, Item, Item, [&str; 2])> = vec![
        (
            parse_quote!(
                trait Tr {
                    fn f<'b, T>(&self, t: T)
                    where
                        T: ::p::Bound<&'b dyn RelTr>;
                }
            ),
            parse_quote!(
                trait Tr {
                    fn f<'b, T>(&self, t: T)
                    where
                        (T): ::p::Bound<&'b dyn RelTr>;
                }
            ),
            parse_quote!(
                trait Tr {
                    fn f<'b, T>(&self, t: T)
                    where
                        T: ::p::Bound<P<0usize>>;
                }
            ),
            ["& 'b dyn RelTr", "< 'b >"],
        ),
        (
            parse_quote!(
                struct S<'a, T>(&'a (), T)
                where
                    T: Iterator<Item = Rel<'a>>;
            ),
            parse_quote!(
                struct S<'a, T>(&'a (), T)
                where
                    (T): Iterator<Item = Rel<'a>>;
            ),
            parse_quote!(
                struct S<'a, T>(&'a (), T)
                where
                    T: Iterator<Item = P<0usize>>;
            ),
            ["Rel < 'a >", "< 'a >"],
        ),
    ];
    for (bare, parenthesized, replaced, [ty, generics]) in forms {
        let (errors, entries, tokens, copy) = outcome(&bare);
        assert_eq!(errors, "", "{}", s(&bare));
        assert_eq!(entries, [common::e(ty, generics)], "{}", s(&bare));
        assert_eq!(copy, s(&replaced));
        let mut grouped = bare.clone();
        Group.visit_item_mut(&mut grouped);
        for (form, item) in [("parentheses", &parenthesized), ("group", &grouped)] {
            let (errors, got, serialized, copied) = outcome(item);
            assert_eq!(errors, "", "{}: {}", form, s(item));
            assert_eq!(got, entries, "{}: {}", form, s(item));
            // The contexts are the same, but for the generics as declared, which the scope's
            // context keeps as they are written (`(T)`).
            let split = |text: &str| {
                let at = text.find(" declared ").unwrap();
                (text[..at].to_string(), text[at..].replace("(T)", "T"))
            };
            assert_eq!(split(&serialized), split(&tokens), "{}: {}", form, s(item));
            // The predicate stays as it was written, with the type replaced.
            assert_eq!(copied.replace("(T)", "T"), copy, "{}: {}", form, s(item));
        }
    }
}

// ── F86 ──────────────────────────────────────────────────────────────────────

/// Analyzes `[u8; block]` as a field and in a type parameter's default (of a struct as a second
/// parameter, an enum, a union, a trait), with `check_values` on and off. Asserts that each default
/// gives the field's entries, and that `<T = [u8; block]>` gives no error in `enter_generics()` and
/// `enter_type()`. Returns the field's entries, with whether their context has `Self`.
fn assert_default_like_field(name: &str, block: &Expr) -> Vec<(String, bool)> {
    let ty: Type = parse_quote!([u8; #block]);
    let entries = |item: &Item, check_values: bool| {
        let mut leaker = common::std_leaker();
        leaker.check_values = check_values;
        common::intern_item(&mut leaker, item);
        let referrer = (leaker.into_referrer().finished())
            .unwrap_or_else(|e| panic!("{}: {}", s(item), messages(&e)));
        (referrer.iter())
            .map(|(_, ty, context)| (s(ty), context.self_ty.is_some()))
            .collect::<Vec<_>>()
    };
    let field = entries(&parse_quote!(struct S(#ty);), false);
    for check_values in [false, true] {
        let what = format!("{}, check_values {}", name, check_values);
        assert_eq!(
            entries(&parse_quote!(struct S(#ty);), check_values),
            field,
            "{}",
            what
        );
        for (place, item) in [
            ("struct", parse_quote!(struct S<T = #ty>(T);)),
            (
                "second parameter",
                parse_quote!(struct S<U, T = #ty>(U, T);),
            ),
            ("enum", parse_quote!(enum E<T = #ty> { A(T) })),
            ("union", parse_quote!(union Un<T = #ty> { a: T })),
            ("trait", parse_quote!(trait Tr<T = #ty> {})),
        ] {
            assert_eq!(
                entries(&item, check_values),
                field,
                "{} in a {}",
                what,
                place
            );
        }
        let generics: Generics = parse_quote!(<T = #ty>);
        let mut leaker = common::std_leaker();
        leaker.check_values = check_values;
        leaker.enter_generics(&generics, |_| ());
        assert_eq!(
            messages(leaker.into_referrer().errors()),
            "",
            "{} in enter_generics",
            what
        );
        let mut leaker = common::std_leaker();
        leaker.check_values = check_values;
        leaker.enter_type(&parse_quote!(S), &generics, |_| ());
        assert_eq!(
            messages(leaker.into_referrer().errors()),
            "",
            "{} in enter_type",
            what
        );
    }
    field
}

/// F86 (fixed): a generic of an item nested in the default of a type parameter was taken for a
/// relative path.
///
/// Trigger: `struct S<T = [u8; { struct Z<U>(U); 3 }]>(T)` made the array an entry (as a field it
/// is none); same for a `fn`, enum, union, trait or impl in the block, and in a trait's default.
/// Cause: the visitor for a root item's defaults started outside every item, so `U` was a relative
/// path.
/// Fix: that visitor starts inside the scope: an item in a default is nested, with its own generics
/// and `Self`.
#[test]
fn f86_the_generics_of_an_item_in_the_default_of_a_type_parameter_are_its_own() {
    // The block, and the entries of the type: none where the generics of the item are its own.
    let blocks: Vec<(&str, Expr, &[&str])> = vec![
        (
            "struct",
            parse_quote!({
                struct Z<U>(U);
                3
            }),
            &[],
        ),
        (
            "enum",
            parse_quote!({
                enum Z<U> {
                    A(U),
                }
                3
            }),
            &[],
        ),
        (
            "union",
            parse_quote!({
                union Z<U> {
                    a: U,
                }
                3
            }),
            &[],
        ),
        (
            "fn",
            parse_quote!({
                fn f<U>(_u: U) {}
                3
            }),
            &[],
        ),
        (
            "trait",
            parse_quote!({
                trait Tr<U> {
                    fn f(&self, u: U);
                }
                3
            }),
            &[],
        ),
        (
            "impl",
            parse_quote!({
                impl<U> Z<U> {}
                3
            }),
            &["[u8 ; { impl < U > Z < U > { } 3 }]"],
        ),
        (
            "Self of the item",
            parse_quote!({
                struct Z<U>(U, Option<Self>);
                3
            }),
            &[],
        ),
        (
            "a relative type in the item",
            parse_quote!({
                struct Z<U>(U, Rel);
                3
            }),
            &["[u8 ; { struct Z < U > (U , Rel) ; 3 }]"],
        ),
        (
            "two generics",
            parse_quote!({
                struct Z<U, V: Into<U>>(U, V);
                3
            }),
            &[],
        ),
        // F85: a relative path in a value is part of the array, which is the entry (F101).
        (
            "a relative path in a value",
            parse_quote!({
                const C: usize = rel::N;
                3
            }),
            &["[u8 ; { const C : usize = rel :: N ; 3 }]"],
        ),
        (
            "no relative path in a value",
            parse_quote!({
                const C: usize = 2;
                3
            }),
            &[],
        ),
    ];
    for (name, block, expected) in &blocks {
        let entries = assert_default_like_field(name, block);
        let entries: Vec<&str> = entries.iter().map(|(ty, _)| ty.as_str()).collect();
        assert_eq!(entries, *expected, "{}", name);
    }
}

// ── F88 ──────────────────────────────────────────────────────────────────────

/// F88 (fixed): a `Self` projection in parentheses or an invisible group, in a bound, was reported
/// twice.
///
/// Trigger: `struct S<T: ::p::Bound<(Self::A)>>(T)` gave two `BoundCycle` (`((Self::A))` three) and
/// two parts; same with a `$t:ty` group, `<Self as Tr>::A`, `Self::A::B`, and a bare `Self` in an
/// impl's bound.
/// Cause: the check looks through wrappers and ran for the wrapper and the type inside.
/// Fix: the check skips the wrapper.
#[test]
fn f88_a_self_projection_in_parentheses_or_a_group_has_one_error() {
    // Wraps each type headed by `Self` (`Self`, `Self::A`, `<Self as Tr>::A`) `times` times in
    // parentheses, or in an invisible group.
    struct Wrap {
        group: bool,
        times: usize,
        wrapped: usize,
    }
    impl VisitMut for Wrap {
        fn visit_type_mut(&mut self, i: &mut Type) {
            let headed = match &*i {
                Type::Path(path) => match &path.qself {
                    Some(qself) => matches!(&*qself.ty, Type::Path(p) if p.path.is_ident("Self")),
                    None => path
                        .path
                        .segments
                        .first()
                        .map_or(false, |s| s.ident == "Self"),
                },
                _ => false,
            };
            if !headed {
                return syn::visit_mut::visit_type_mut(self, i);
            }
            for _ in 0..self.times {
                let elem = Box::new(i.clone());
                *i = if self.group {
                    Type::Group(TypeGroup {
                        group_token: Default::default(),
                        elem,
                    })
                } else {
                    Type::Paren(TypeParen {
                        paren_token: Default::default(),
                        elem,
                    })
                };
                self.wrapped += 1;
            }
        }
    }
    // Replaces `Rel` by the entry that the copy writes for it.
    struct Replace;
    impl VisitMut for Replace {
        fn visit_type_mut(&mut self, i: &mut Type) {
            if matches!(&*i, Type::Path(p) if p.path.is_ident("Rel")) {
                *i = parse_quote!(P<0usize>);
            }
            syn::visit_mut::visit_type_mut(self, i);
        }
    }
    // The items, and the reasons of the errors of each.
    let items: Vec<(&str, Item, Vec<Reason>)> = vec![
        (
            "a bound",
            parse_quote!(
                struct S<T: ::p::Bound<Self::A>>(T);
            ),
            vec![Reason::BoundCycle],
        ),
        (
            "a where predicate",
            parse_quote!(
                struct S<T>(T)
                where
                    T: ::p::Bound<Self::A>;
            ),
            vec![Reason::BoundCycle],
        ),
        (
            "a qualified path",
            parse_quote!(
                struct S<T: ::p::Bound<<Self as ::p::Tr>::A>>(T);
            ),
            vec![Reason::BoundCycle],
        ),
        (
            "two segments after Self",
            parse_quote!(
                struct S<T: ::p::Bound<Self::A::B>>(T);
            ),
            vec![Reason::BoundCycle],
        ),
        (
            "in the arguments of a path",
            parse_quote!(
                struct S<T: ::p::Bound<Vec<Self::A>>>(T);
            ),
            vec![Reason::BoundCycle],
        ),
        // A bare `Self` of an impl, and a leaked type: no error (the self type is no entry).
        (
            "Self of an impl, and a leaked type",
            parse_quote!(
                impl<T: Into<Self> + AsRef<Rel>> S<T> {}
            ),
            vec![],
        ),
    ];
    // The reasons and messages of the errors, and the entries, and the copy of the item.
    let analyze = |item: &Item| -> (Vec<(Reason, String)>, Vec<String>, String) {
        let mut leaker = common::std_leaker();
        let context = common::intern_item(&mut leaker, item);
        let result = leaker.into_referrer();
        let errors = (result.errors().iter())
            .map(|error| (error.reason, error.message.clone()))
            .collect();
        let referrer = result.recovered();
        let entries = referrer.iter().map(|(_, ty, _)| s(ty)).collect();
        let mut copy = item.clone();
        common::visitor(&referrer, context, common::placeholder).visit_item_mut(&mut copy);
        (errors, entries, s(&copy))
    };
    for (name, item, reasons) in &items {
        let (errors, entries, _) = analyze(item);
        assert_eq!(
            errors.iter().map(|(reason, _)| *reason).collect::<Vec<_>>(),
            *reasons,
            "{}",
            name
        );
        for group in [false, true] {
            for times in [1, 2] {
                let mut wrapped = item.clone();
                let mut wrap = Wrap {
                    group,
                    times,
                    wrapped: 0,
                };
                wrap.visit_item_mut(&mut wrapped);
                assert!(wrap.wrapped >= times, "{}: nothing to wrap", name);
                let what = format!("{}, group: {}, times: {}", name, group, times);
                let (got_errors, got_entries, got_copy) = analyze(&wrapped);
                // The same errors and entries as without the wrapper.
                assert_eq!(got_errors, errors, "{}", what);
                assert_eq!(got_entries, entries, "{}", what);
                // The copy is the item with the wrapper, and the entry replaced.
                let mut expected = wrapped.clone();
                Replace.visit_item_mut(&mut expected);
                assert_eq!(got_copy, s(&expected), "{}", what);
            }
        }
    }
}

// ── F89 ──────────────────────────────────────────────────────────────────────

/// F89 (fixed): the outlives relations of a GAT's where clause were written for the wrong generics
/// when the argument for its parameter is not a name.
///
/// Trigger: `trait Tr { type G<'b, U: Deref> where U: 'b, U::Target: 'b; fn f<'x, W: Deref>(&self,
/// u: W, a: Rel<&'x Self::G<'x, &'x u8>>); }`: the context had `U::Target: 'x` with the GAT's own
/// `U`, which the impl does not declare (E0412; fixture 9251).
/// Fix: a name is replaced as before (`T::Item`); any other argument gives `<Arg>::Item`. It can be
/// stricter than the original (`T::IntoIter: 'x` for `<T::IntoIter as Iterator>::Item: 'x`).
#[test]
fn f89_the_arguments_of_a_generic_associated_type_replace_its_parameters_in_its_where_clause() {
    // The context of the entry `Rel<..>` of the method `f` of the trait: its generics and its
    // predicates.
    let context_of = |item: ItemTrait| -> String {
        let rule = Rules::new().primitive().prelude().std_crates();
        let (_, referrer) = analyze_in(Leaker::with_rule(rule), &Item::Trait(item)).unwrap();
        assert_eq!(referrer.iter().count(), 1);
        context_text_with_where(&referrer, 0)
    };
    // Each trait declares `type G` with a relation on a projection of a parameter (of `G`, or of
    // the trait), and `f` uses it with the argument for the parameter. The context has the
    // relation of the argument: `X::Item: 'x` for the name `X`, the parts of the argument for a type
    // that is no name, and none for a type with no generic.
    let gat = |params: &str, arg: &str| -> ItemTrait {
        parse_str(&format!(
            "trait Tr {{ type G<'b, U: Iterator> where U::Item: 'b; \
             fn f<'x{}>(&self, a: Rel<&'x Self::G<'x, {}>>); }}",
            params, arg
        ))
        .unwrap()
    };
    let trait_param = |params: &str, arg: &str| -> ItemTrait {
        parse_str(&format!(
            "trait Tr<V: Iterator> {{ type G<'b> where V::Item: 'b; \
             fn f<'x{}>(&self, a: Rel<&'x <Self as Tr<{}>>::G<'x>>); }}",
            params, arg
        ))
        .unwrap()
    };
    let cases: Vec<(&str, ItemTrait, &str)> = vec![
        // A name: the projection of the generic.
        (
            "a generic",
            gat(", T: Iterator", "T"),
            "< 'x , T : Iterator > where Self :: G < 'x , T > : 'x , T :: Item : 'x",
        ),
        (
            "the trait parameter, a generic",
            trait_param(", T: Iterator", "T"),
            "< 'x , T : Iterator , V : Iterator > where < Self as Tr < T > > :: G < 'x > : 'x , T :: Item : 'x",
        ),
        // A type with no generic: nothing to prove.
        (
            "a concrete type",
            gat("", "::std::vec::IntoIter<u8>"),
            "< 'x > where Self :: G < 'x , :: std :: vec :: IntoIter < u8 > > : 'x",
        ),
        (
            "the trait parameter, a concrete type",
            trait_param("", "::std::vec::IntoIter<u8>"),
            "< 'x , V : Iterator > where < Self as Tr < :: std :: vec :: IntoIter < u8 > > > :: G < 'x > : 'x",
        ),
        // A type that is no name: its parts, not the parameter of the declaration.
        (
            "a reference to a generic",
            gat(", T: Iterator", "&'x mut T"),
            "< 'x , T : 'x + Iterator > where Self :: G < 'x , & 'x mut T > : 'x",
        ),
        (
            "the trait parameter, a reference to a generic",
            trait_param(", T: Iterator", "&'x mut T"),
            "< 'x , T : 'x + Iterator , V : Iterator > where < Self as Tr < & 'x mut T > > :: G < 'x > : 'x",
        ),
        // The same name in the method as the parameter of the declaration: not taken for it.
        (
            "a reference to a generic that has the name of the parameter",
            gat(", U: Iterator", "&'x mut U"),
            "< 'x , U : 'x + Iterator > where Self :: G < 'x , & 'x mut U > : 'x",
        ),
        (
            "the trait parameter, a reference to a generic with its name",
            trait_param(", V2: Iterator", "&'x mut V2"),
            "< 'x , V : Iterator , V2 : 'x + Iterator > where < Self as Tr < & 'x mut V2 > > :: G < 'x > : 'x",
        ),
        // A projection of a generic: `<T::IntoIter>::Item` is the projection of `T::IntoIter`, and
        // names no `T::IntoIter::Item`.
        (
            "a projection of a generic",
            gat(", T: IntoIterator", "T::IntoIter"),
            "< 'x , T : IntoIterator > where Self :: G < 'x , T :: IntoIter > : 'x , T :: IntoIter : 'x",
        ),
    ];
    for (name, item, expected) in cases {
        assert_eq!(context_of(item), expected, "{}", name);
    }
    // The case of the fixture: the parameter of `G` is named `U` and no generic of the method is.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            type G<'b, U: ::core::ops::Deref>
            where
                U: 'b,
                U::Target: 'b;
            fn f<'x, W: ::core::ops::Deref>(&self, u: W, a: Rel<&'x Self::G<'x, &'x u8>>);
        }
    );
    assert_eq!(
        context_of(item),
        "< 'x > where Self :: G < 'x , & 'x u8 > : 'x"
    );
}

// ── F90 ──────────────────────────────────────────────────────────────────────

/// F90 (fixed): `complete_args()` wrote the associated type of an argument that is no type parameter
/// as `<arg>::A`, which rustc rejects.
///
/// Trigger: `trait Tr<T: Iterator> { fn f(&self) -> Option<T::Item>; }` with `impl
/// Tr<::std::vec::IntoIter<u8>> for ..`: `<::std::vec::IntoIter<u8>>::Item` is E0223 (fixture
/// 9252).
/// Fix: `complete_args()` writes `<value as Trait>::A` with the parameter's one trait bound (one
/// identifier too, since #22 i-3: it may name a concrete type). Without that bound, one identifier
/// keeps `<V>::A`; another value fails with `DigitProjectionError::AmbiguousAssociatedType` and
/// changes nothing. Limit: the trait must declare the type itself.
#[test]
fn f90_the_associated_type_of_an_argument_is_written_through_a_bound_or_refused() {
    let complete = |params: Punctuated<GenericParam, Token![,]>, given: &[&str]| {
        complete_args_of(&params, &arguments(given))
            .map(|completed| s(completed.last().unwrap()))
            .map_err(|error| error.to_string())
    };
    let ambiguous =
        |params: Punctuated<GenericParam, Token![,]>, given: &[&str]| match complete_args_of(
            &params,
            &arguments(given),
        ) {
            Err(DigitProjectionError::AmbiguousAssociatedType(ty)) => s(&*ty),
            other => panic!("{}: {:?}", s(&params), other),
        };
    let into_iter = ["::std::vec::IntoIter<u8>"];

    // The trigger, in a default: the one bound of `T`.
    assert_eq!(
        complete(parse_quote!(T: Iterator, U = Option<T::Item>), &into_iter),
        Ok(t(parse_quote!(
            Option<<::std::vec::IntoIter<u8> as Iterator>::Item>
        )))
    );
    // The bindings of the bound go; the path, the lifetime and `?Sized` are as they are.
    for (bound, trait_path) in [
        ("Iterator<Item = u8>", "Iterator"),
        (
            "::core::iter::Iterator<Item = u8>",
            "::core::iter::Iterator",
        ),
        ("'a + ?Sized + Iterator", "Iterator"),
        ("Iterator<Item: Clone>", "Iterator"),
        ("Tr<'a, u8, Item = u8>", "Tr<'static, u8>"),
    ] {
        let generics: Generics = parse_str(&format!("<'a, T: {}, U = T::Item>", bound)).unwrap();
        let params = generics.params;
        let expected = format!("<::std::vec::IntoIter<u8> as {}>::Item", trait_path);
        assert_eq!(
            complete(params, &["'static", "::std::vec::IntoIter<u8>"]),
            Ok(t(parse_str(&expected).unwrap())),
            "{}",
            bound
        );
    }
    // The earlier parameters are replaced in the arguments of the bound and in the path after `T`
    // (`T::A<U>`), and `<T>::A` is the same path as `T::A`.
    assert_eq!(
        complete(parse_quote!(U, T: Tr<U>, V = T::A<U>), &["u8", "Vec<u8>"]),
        Ok(t(parse_quote!(<Vec<u8> as Tr<u8>>::A<u8>)))
    );
    assert_eq!(
        complete(parse_quote!(T: Iterator, U = <T>::Item), &into_iter),
        Ok(t(parse_quote!(
            <::std::vec::IntoIter<u8> as Iterator>::Item
        )))
    );
    // An argument that is one identifier goes through the one bound too (it may be a concrete type,
    // `<u8>::A` is E0223); without exactly one bound it keeps `<V>::A`.
    assert_eq!(
        complete(parse_quote!(T: Iterator, U = T::Item), &["I"]),
        Ok(t(parse_quote!(<I as Iterator>::Item)))
    );
    // #22 i-3: a concrete type of one identifier (`<u8>::A` is E0223).
    assert_eq!(
        complete(parse_quote!(T: ::a::HasA, U = T::A), &["u8"]),
        Ok(t(parse_quote!(<u8 as ::a::HasA>::A)))
    );
    for params in [
        parse_quote!(T, U = T::Item),
        parse_quote!(T: Clone + Iterator, U = T::Item),
    ] {
        assert_eq!(complete(params, &["I"]), Ok(t(parse_quote!(<I>::Item))));
    }

    // The bound may be in the where clause, which counts with the bound of the parameter: one
    // bound, with either; two, with both.
    for (generics, expected) in [
        (
            "<T, U = T::Item> where T: Iterator",
            Ok("<::std::vec::IntoIter<u8> as Iterator>::Item"),
        ),
        (
            "<T: ?Sized, U = T::Item> where T: Iterator<Item = u8>",
            Ok("<::std::vec::IntoIter<u8> as Iterator>::Item"),
        ),
        (
            "<T: Iterator, U = T::Item> where T: Clone",
            Err("<::std::vec::IntoIter<u8>>::Item"),
        ),
        (
            "<T, U = T::Item> where T: Iterator, T: Clone",
            Err("<::std::vec::IntoIter<u8>>::Item"),
        ),
        // A predicate on another type is no bound of `T`.
        (
            "<T: Iterator, U = T::Item> where Vec<T>: Clone",
            Ok("<::std::vec::IntoIter<u8> as Iterator>::Item"),
        ),
    ] {
        let item: ItemTrait = parse_str(&format!("trait Tr {} {{}}", generics)).unwrap();
        match (
            common::complete_generics(&item.generics, &arguments(&into_iter)),
            expected,
        ) {
            (Ok(completed), Ok(expected)) => assert_eq!(
                s(&completed[1]),
                t(parse_str(expected).unwrap()),
                "{}",
                generics
            ),
            (Err(DigitProjectionError::AmbiguousAssociatedType(found)), Err(expected)) => {
                assert_eq!(s(&*found), t(parse_str(expected).unwrap()), "{}", generics)
            }
            (other, _) => panic!("{}: {:?}", generics, other),
        }
    }

    // No bound, several, or a binder: the error has the path as it would be written.
    for params in [
        parse_quote!(T, U = T::Item),
        parse_quote!(T: ?Sized, U = T::Item),
        parse_quote!(T: 'static, U = T::Item),
        parse_quote!(T: Clone + Iterator, U = T::Item),
        parse_quote!(T: for<'a> Tr<'a>, U = T::Item),
    ] {
        assert_eq!(
            ambiguous(params, &into_iter),
            t(parse_quote!(<::std::vec::IntoIter<u8>>::Item))
        );
    }
    // The first one in the default is reported.
    assert_eq!(
        ambiguous(parse_quote!(T, U = (T::A, T::B)), &into_iter),
        t(parse_quote!(<::std::vec::IntoIter<u8>>::A))
    );
    // The error converts into a `syn::Error`.
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(T, U = T::Item);
    let error = complete_args_of(&params, &arguments(&into_iter)).unwrap_err();
    assert_eq!(
        syn::Error::from(error).to_string(),
        "the associated type `<::std::vec::IntoIter<u8>>::Item` needs its trait: \
         rustc resolves `<Type>::Item` only for a type parameter; write `<Type as Trait>::Item`"
    );
}

// ── F91 ──────────────────────────────────────────────────────────────────────

/// F91 (fixed): a copy wrote `where <Host>::A: Clone` as its first where predicate, which rustc
/// reads as generics of the `where`.
///
/// Trigger: `fn m(&self) -> Rel where Self::A: Clone` copied with `with_self(Host)`, or `where
/// T::Item: Clone` written for `impl<I: Iterator> Tr<I> for ..` by `complete_args()`'s `Substitute`
/// (fixture 9254).
/// Fix: the Visitor and the `Substitute` parenthesize the first predicate whose bounded type is a
/// qualified path without `as` (`where (<Host>::A): Clone`), as the Repeater's impl did.
#[test]
fn f91_a_qualified_path_at_the_start_of_a_where_predicate_is_parenthesized() {
    let projection = common::projection(parse_quote!(Repeater), 7);
    let where_of = |imp: &ItemImpl| -> Vec<String> {
        imp.items
            .iter()
            .filter_map(|item| match item {
                ImplItem::Fn(f) => Some(s(&f.sig.generics.where_clause)),
                _ => None,
            })
            .collect()
    };

    // `Visitor::with_self()`: `Self::A` becomes `<Host>::A`.
    for (written, expected) in [
        (
            "where Self::A: ::core::clone::Clone",
            "where (< Host > :: A) : :: core :: clone :: Clone",
        ),
        (
            "where Self::A: ::core::clone::Clone, u8: Copy",
            "where (< Host > :: A) : :: core :: clone :: Clone , u8 : Copy",
        ),
        // Only the first predicate is read as generics of the `where`.
        (
            "where u8: Copy, Self::A: ::core::clone::Clone",
            "where u8 : Copy , < Host > :: A : :: core :: clone :: Clone",
        ),
        (
            "where for<'a> Self::A: Tr2<'a>",
            "where for < 'a > < Host > :: A : Tr2 < 'a >",
        ),
        // A type that is not a path, a path that has its trait and a `Self` alone.
        (
            "where &'static Self::A: Send",
            "where & 'static < Host > :: A : Send",
        ),
        (
            "where <Self as Tr>::A: Send",
            "where < Host as Tr > :: A : Send",
        ),
        ("where Self: Send", "where Host : Send"),
    ] {
        let item: ItemTrait = parse_quote!(
            pub trait Tr {
                type A;
                fn m(&self) -> Rel;
            }
        );
        let mut leaker = common::std_leaker();
        let top = leaker.intern_trait(&item);
        let referrer = leaker.into_referrer().clean();
        let method: ImplItemFn =
            parse_str(&format!("fn m(&self) -> Rel {} {{ todo!() }}", written)).unwrap();
        let mut imp: ItemImpl = parse_quote!(impl Tr for Host { type A = u8; });
        imp.items.push(ImplItem::Fn(method));
        referrer
            .visitor(top, &projection)
            .with_self(parse_quote!(Host))
            .visit_item_impl_mut(&mut imp);
        assert_eq!(where_of(&imp), [expected], "{}", written);
    }

    // `Referrer::complete_args()`: `T::Item` of the trait becomes `<I>::Item` (`T` has no bound, so
    // the value is written without a trait).
    let item: ItemTrait = parse_quote!(
        pub trait Tr<T> {
            fn m(&self) -> Rel;
        }
    );
    let mut leaker = common::std_leaker();
    let top = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().clean();
    let given: Vec<GenericArgument> = vec![parse_quote!(I)];
    for (written, expected) in [
        (
            "where T::Item: ::core::clone::Clone",
            "where (< I > :: Item) : :: core :: clone :: Clone",
        ),
        (
            "where T::Item: ::core::clone::Clone, u8: Copy",
            "where (< I > :: Item) : :: core :: clone :: Clone , u8 : Copy",
        ),
        (
            "where u8: Copy, T::Item: ::core::clone::Clone",
            "where u8 : Copy , < I > :: Item : :: core :: clone :: Clone",
        ),
        // `where <T>::Item` does not parse (as rustc, syn reads `<T>` as generics of the `where`).
        (
            "where (<T>::Item): ::core::clone::Clone",
            "where (< I > :: Item) : :: core :: clone :: Clone",
        ),
        (
            "where u8: Copy, <T>::Item: ::core::clone::Clone",
            "where u8 : Copy , < I > :: Item : :: core :: clone :: Clone",
        ),
        (
            "where for<'a> T::Item: Tr2<'a>",
            "where for < 'a > < I > :: Item : Tr2 < 'a >",
        ),
        // Already in parentheses, with its trait, and no associated type.
        (
            "where (T::Item): ::core::clone::Clone",
            "where (< I > :: Item) : :: core :: clone :: Clone",
        ),
        (
            "where <T as ::core::iter::Iterator>::Item: Send",
            "where < I as :: core :: iter :: Iterator > :: Item : Send",
        ),
        ("where T: Send", "where I : Send"),
    ] {
        let mut sub = referrer.complete_args(top, &given, &projection).unwrap();
        let mut method: ImplItemFn =
            parse_str(&format!("fn m(&self) -> Rel {} {{ todo!() }}", written)).unwrap();
        sub.visit_impl_item_fn_mut(&mut method);
        assert_eq!(
            s(&method.sig.generics.where_clause),
            expected,
            "{}",
            written
        );
    }
}

// ── F92 ──────────────────────────────────────────────────────────────────────

/// F92 (fixed): `Referrer::complete_args()` wrote a trait object with several bounds behind a
/// reference or pointer without parentheses, where its `Substitute` writes them.
///
/// Trigger: `trait Tr<T: ?Sized, U = &'static T>` with `dyn A + Send` for `T`: the default became
/// `&'static dyn A + Send`, "ambiguous `+`" (fixture 9255).
/// Fix: the completion parenthesizes the pointee as the `Substitute` does; one bound needs none.
#[test]
fn f92_complete_args_parenthesizes_a_trait_object_with_several_bounds_behind_a_pointer() {
    let only_t: Punctuated<GenericParam, Token![,]> = parse_quote!(T: ?Sized);
    for (written, argument, expected) in [
        // The trigger.
        ("&'static T", "dyn A + Send", "& 'static (dyn A + Send)"),
        (
            "&'static mut T",
            "dyn A + Send",
            "& 'static mut (dyn A + Send)",
        ),
        ("*const T", "dyn A + Send", "* const (dyn A + Send)"),
        ("*mut T", "dyn A + Send", "* mut (dyn A + Send)"),
        (
            "&'static T",
            "dyn A + 'static",
            "& 'static (dyn A + 'static)",
        ),
        // Inside other types.
        (
            "Box<&'static T>",
            "dyn A + Send",
            "Box < & 'static (dyn A + Send) >",
        ),
        (
            "&'static &'static T",
            "dyn A + Send",
            "& 'static & 'static (dyn A + Send)",
        ),
        (
            "(&'static T, u8)",
            "dyn A + Send",
            "(& 'static (dyn A + Send) , u8)",
        ),
        // One bound needs none, and a value that is not behind a pointer is as it is.
        ("&'static T", "dyn A", "& 'static dyn A"),
        ("Box<T>", "dyn A + Send", "Box < dyn A + Send >"),
        ("T", "dyn A + Send", "dyn A + Send"),
    ] {
        let default: Type = parse_str(written).unwrap();
        let params: Punctuated<GenericParam, Token![,]> = parse_quote!(T: ?Sized, U = #default);
        let site = arguments(&[argument]);
        let completed = complete_args_of(&params, &site).unwrap();
        assert_eq!(s(&completed[1]), expected, "{} with {}", written, argument);
        // The same as the `Substitute` writes for the default.
        let substituted =
            common::substitute_type(&default, common::answers(&only_t, &site), None).unwrap();
        assert_eq!(
            s(&completed[1]),
            s(&substituted),
            "{} with {}",
            written,
            argument
        );
    }
}

// ── F93 ──────────────────────────────────────────────────────────────────────

/// F93 (fixed): the `Debug` text of `Substitute`, `Referrer` and `Visitor` differed from run to run
/// for the same value.
///
/// Cause: some fields are `HashMap`s and `HashSet`s, which the derived `Debug` prints in iteration
/// order.
/// Fix: those fields are wrapped in a crate-private type whose `Debug` lists the entries sorted by
/// text.
#[test]
fn f93_the_debug_of_the_public_types_is_the_same_in_every_run() {
    // The same value 20 times, from the same input, in this process. The names of the types that
    // print differently are kept, to report them all.
    let mut differ: Vec<&str> = Vec::new();
    let mut same = |name: &'static str, print: &dyn Fn() -> String| {
        let first = print();
        // It has what the test is about: many keys.
        assert!(first.matches("Ident(").count() >= 20, "{}: {}", name, first);
        if (1..20).any(|_| print() != first) {
            differ.push(name);
        }
    };

    // A `Substitute` with many parameters, which have bounds (`bounds`), lifetimes, types and a
    // const.
    let generics: Generics = parse_quote!(
        <'a, 'b, 'c, A: Iterator, B: Clone, C: Send, D: Sync, E: Copy, F: Sized, G, H, I,
            const N: usize>
    );
    let given: Vec<GenericArgument> = arguments(&[
        "'static", "'static", "'static", "IA", "IB", "IC", "ID", "IE", "IF", "IG", "IH", "II", "3",
    ]);
    same("Substitute", &|| {
        format!("{:?}", common::substitute_for(&generics, &given).unwrap())
    });

    // A trait with many entries and many errors (a relative trait in each bound), whose parts hold
    // the entry `::p::X`.
    let build = || {
        let item: ItemTrait = parse_quote!(
            trait Tr<'a, T> {
                fn f<
                    A: RelA<::p::X>,
                    B: RelB<::p::X>,
                    C: RelC<::p::X>,
                    D: RelD<::p::X>,
                    E: RelE<::p::X>,
                    F: RelF<::p::X>,
                    G: RelG<::p::X>,
                    H: RelH<::p::X>,
                    I: RelI<::p::X>,
                >(
                    &self,
                    a: A,
                    b: B,
                    c: C,
                    d: D,
                    e: E,
                    f: F,
                    g: G,
                    h: H,
                    i: I,
                ) -> Wrap<T>;
                fn g(
                    &self,
                    a: Rel0,
                    b: Rel1,
                    c: Rel2,
                    d: Rel3,
                    e: Rel4,
                    f: Rel5,
                    g: Rel6,
                    h: Rel7,
                    i: Rel8,
                    x: ::p::X,
                ) -> Wrap<&'a T>;
            }
        );
        let mut leaker = common::std_leaker();
        let top = leaker.intern_trait(&item);
        (leaker.into_referrer(), top)
    };
    same("Referrer", &|| {
        let (result, _) = build();
        assert_eq!(result.errors().len(), 9);
        format!("{:?}", result)
    });
    // The Referrer of the errors that are allowed: each one is a part.
    let allowed = || {
        let (result, top) = build();
        (result.recovered(), top)
    };
    same("Referrer", &|| format!("{:?}", allowed().0));
    // The Visitor prints its Referrer.
    let projection = common::projection(parse_quote!(Repeater), 7);
    same("Visitor", &|| {
        let (referrer, top) = allowed();
        format!("{:?}", referrer.visitor(top, &projection))
    });

    assert!(
        differ.is_empty(),
        "the Debug text of the same input differs between builds: {:?}",
        differ
    );
}

// ── F95 ──────────────────────────────────────────────────────────────────────

/// F95 (fixed): a conflict that holds a bare identifier (`N`, which may be a const) was copied with
/// its parts leaked, where the same rule given to the Leaker copies it whole (`UnknownKind`).
///
/// Trigger: `struct S(Rel<N, [u8; { let _f = || 0; 3 }]>)` or `Rel<N, Self::A>` in an impl, then
/// `assume()` of every assumption: `N` was an entry, so the impl wrote a const as a type (E0573)
/// and the copy a type where a const may be expected (E0747). Fixture 9256.
/// Cause: the search for bare identifiers stopped at a type that has a cause of its own.
/// Fix: such a conflict is copied whole, with the identifier among the paths of its error.
#[test]
fn f95_a_conflict_that_holds_a_bare_identifier_is_copied_whole() {
    let items: Vec<Item> = vec![
        parse_quote!(
            struct S(
                Rel<
                    N,
                    [u8; {
                        let _f = || 0;
                        3
                    }],
                >,
            );
        ),
        parse_quote!(impl Tr for X { type A = u8; fn f(&self, _x: Rel<N, Self::A>) {} }),
    ];
    for item in &items {
        let case = s(item);
        // The rule given to the Leaker: `N` may be a const, so the type is copied whole.
        let mut early = Leaker::with_rule(|assumption: &Assumption| {
            assumption
                .path()
                .map_or(false, |path| path.is_ident("Rel") || path.is_ident("Tr"))
        });
        common::intern_item(&mut early, item);
        let early = early.into_referrer();
        assert_eq!(
            early.errors().iter().map(|e| e.reason).collect::<Vec<_>>(),
            [Reason::UnknownKind],
            "{}",
            case
        );
        // The rule given to `assume()`: the type has errors of its own, and `N` is among the paths
        // of the one of the part.
        let mut late = Leaker::new();
        common::intern_item(&mut late, item);
        let late = late.into_referrer();
        assert!(
            late.errors().iter().any(|e| e
                .assumptions
                .iter()
                .any(|path| path.path().map_or(false, |path| path.is_ident("N")))),
            "{}: {}",
            case,
            messages(late.errors())
        );
        let (early, late) = (early.recovered(), late.recovered());
        assert!(
            !common::type_texts(&late).contains(&"N".to_string()),
            "{}",
            case
        );
        assert!(
            parts_of(&late).iter().all(|part| part.ends_with("whole")),
            "{}: {:?}",
            case,
            parts_of(&late)
        );
        assert_eq!(late, early, "{}", case);
        // Every relative path that the copy writes as written is among the paths of an error.
        assert_eq!(
            common::strict_path_problems((), item),
            Vec::<String>::new(),
            "{}",
            case
        );
    }
}

// ── F94 ──────────────────────────────────────────────────────────────────────

/// F94 (fixed): `Visitor::with_self()` refused a host that is a trait object without a lifetime
/// bound (`dyn Shape`) because of an entry that the host is never written for.
///
/// Trigger: one Leaker analyzes `trait Borrowing<'a> where Self: 'a { fn get(&self) -> Ref<'a,
/// Self>; }` and `trait Plain { fn name(&self) -> Name<Self>; }`: `visitor(plain, ..).with_self(dyn
/// Shape)` was `Err(UnboundedTraitObject)` (also for a nested item).
/// Fix: `with_self()` checked only the entries whose `self_ty` is the visited context's. Now it
/// refuses nothing: for an entry with `Self: 'a`, `dyn Shape` is written `(dyn Shape + 'static)`
/// (#22 W1, F157), and a host of another `Self` is never written.
#[test]
fn f94_with_self_checks_only_the_entries_of_the_visited_self() {
    let projection = common::projection(parse_quote!(Repeater), 7);
    let bare: Type = parse_quote!(dyn Shape);
    let bounded: Type = parse_quote!(dyn Shape + 'static);
    let bare_written: Type = parse_quote!((dyn Shape + 'static));
    // The copy of `item` that the visitor writes with the host.
    let written = |referrer: &Referrer, context: ContextId, host: &Type, mut item: Item| {
        referrer
            .visitor(context, &projection)
            .with_self(host.clone())
            .visit_item_mut(&mut item);
        s(&item)
    };
    // Some entry with `Self: 'a` in its context is in the Referrer.
    let has_outlives = |referrer: &Referrer, ty: &str| {
        referrer
            .iter()
            .any(|(_, t, context)| s(t) == ty && !context.self_outlives.is_empty())
    };

    // (1) An entry of another top-level item of the same Leaker.
    let borrowing: ItemTrait = parse_quote!(
        pub trait Borrowing<'a>
        where
            Self: 'a,
        {
            fn get(&self) -> Ref<'a, Self>;
        }
    );
    let plain: ItemTrait = parse_quote!(
        pub trait Plain {
            fn name(&self) -> Name<Self>;
        }
    );
    let mut leaker = Leaker::new();
    let borrowing_id = leaker.intern_trait(&borrowing);
    let plain_id = leaker.intern_trait(&plain);
    let referrer = leaker.into_referrer().clean();
    assert!(has_outlives(&referrer, "Ref < 'a , Self >"));
    let name_entry = common::entry_id_at(&referrer, entry_index(&referrer, "Name < Self >"));
    // No `Self: 'a`: the host as given.
    for host in [&bare, &bounded] {
        let call = common::entry_path(&parse_quote!(Repeater), 7, name_entry, host, quote!());
        let expected: ItemTrait = parse_quote!(
            pub trait Plain {
                fn name(&self) -> #call;
            }
        );
        assert_eq!(
            written(&referrer, plain_id, host, Item::Trait(plain.clone())).replace(' ', ""),
            common::compact(&expected),
            "{}",
            s(host)
        );
    }
    // The entry of the visited item itself, with `Self: 'a`, fits the host without a bound too: its
    // path has `+ 'static`, the `Self` of the copy is the host as given.
    for (host, written_host) in [(&bare, &bare_written), (&bounded, &bounded)] {
        let ref_entry = common::entry_id_at(&referrer, entry_index(&referrer, "Ref < 'a , Self >"));
        let call = common::entry_path(
            &parse_quote!(Repeater),
            7,
            ref_entry,
            written_host,
            quote!(&'a (), &'a #bare_written),
        );
        let expected: ItemTrait = parse_quote!(
            pub trait Borrowing<'a>
            where
                #host: 'a,
            {
                fn get(&self) -> #call;
            }
        );
        assert_eq!(
            written(
                &referrer,
                borrowing_id,
                host,
                Item::Trait(borrowing.clone())
            )
            .replace(' ', ""),
            common::compact(&expected),
            "{}",
            s(host)
        );
    }

    // (2) An entry of an item nested in the visited syntax: it has a `Self` of its own.
    let inner: Item = parse_quote!(
        trait Inner<'a>
        where
            Self: 'a,
        {
            fn f(&self) -> Rel<'a, Self>;
        }
    );
    let mut leaker = Leaker::new();
    leaker.enter_generics(&Generics::default(), |view| view.visit_item(&inner));
    let referrer = leaker.into_referrer().clean();
    assert!(has_outlives(&referrer, "Rel < 'a , Self >"));
    // Inside an impl, whose context has a `Self` of its own: the nested trait is a nested item, the
    // host is not written in it and its entry stays as written.
    let mut leaker = Leaker::new();
    let (_, context) = leaker.enter_generics(&Generics::default(), |view| {
        view.enter_impl(&Generics::default(), &parse_quote!(::p::W), None, |view| {
            view.visit_item(&inner)
        })
        .0
    });
    let referrer = leaker.into_referrer().clean();
    assert!(has_outlives(&referrer, "Rel < 'a , Self >"));
    let imp: ItemImpl = parse_quote!(
        impl ::p::W {
            fn m(&self) {
                trait Inner<'a>
                where
                    Self: 'a,
                {
                    fn f(&self) -> Rel<'a, Self>;
                }
            }
        }
    );
    for host in [&bare, &bounded] {
        assert_eq!(
            written(&referrer, context, host, Item::Impl(imp.clone())),
            s(&imp),
            "{}",
            s(host)
        );
    }

    // The same in a trait: the item nested in the body of a method has a `Self` of its own.
    let mut leaker = Leaker::new();
    let (outer_id, ()) = leaker.enter_trait(&parse_quote!(Outer), &Generics::default(), |view| {
        view.visit_type(&parse_quote!(Name<Self>));
        view.visit_item(&inner);
    });
    let referrer = leaker.into_referrer().clean();
    assert!(has_outlives(&referrer, "Rel < 'a , Self >"));
    let name_entry = common::entry_id_at(&referrer, entry_index(&referrer, "Name < Self >"));
    let outer: ItemTrait = parse_quote!(
        pub trait Outer {
            fn name(&self) -> Name<Self>;
            fn make(&self) {
                trait Inner<'a>
                where
                    Self: 'a,
                {
                    fn f(&self) -> Rel<'a, Self>;
                }
            }
        }
    );
    for host in [&bare, &bounded] {
        let call = common::entry_path(&parse_quote!(Repeater), 7, name_entry, host, quote!());
        let expected = common::compact(&outer).replace("Name<Self>", &common::compact(&call));
        assert_eq!(
            written(&referrer, outer_id, host, Item::Trait(outer.clone())).replace(' ', ""),
            expected,
            "{}",
            s(host)
        );
    }
}

// ── F101 ─────────────────────────────────────────────────────────────────────

/// What `rule` makes of `item` with `check_values` (and `check_bodies`): each error's reason and
/// syntax, the entries and the copy (both without spaces), every error assumed.
fn leaked_copy<A: Allow>(
    rule: A,
    check_values: bool,
    item: &Item,
) -> (Vec<(Reason, String)>, Vec<String>, String) {
    let mut leaker = Leaker::with_rule(rule);
    leaker.check_values = check_values;
    leaker.check_bodies = check_values;
    let context = common::intern_item(&mut leaker, item);
    let result = leaker.into_referrer();
    let errors = (result.errors().iter())
        .map(|error| (error.reason, s(&error.syntax)))
        .collect();
    let referrer = result.recovered();
    let copy = s(&copied(&referrer, context, item.clone())).replace(' ', "");
    (errors, entries_text(&referrer), copy)
}

/// F101 (fixed): an item in a block in an array length is part of the type, whatever
/// `Leaker::check_values` says.
///
/// Trigger: `struct S<T>([Rel<T>; { const X: usize = rel::N; 3 }])`: with `check_values` off `X`'s
/// value was not read, so `Rel<T>` alone was the entry and the copy wrote `rel::N` unresolved
/// (E0425); on, `NotAType`. Same for a `static`, `fn`, a nested trait's defaults, an enum
/// discriminant, a const parameter's default.
/// Fix: in a type the value or body is read as the rest of the length is; a type that holds a
/// relative path is an entry whole. Outside a type `check_values` keeps its meaning. A closure,
/// assignment or macro in a nested body that names a relative path is still an error.
#[test]
fn f101_a_value_in_a_block_in_an_array_length_is_part_of_the_type() {
    let found = |check_values: bool, array: &Type| {
        let item: Item = parse_quote!(struct S<T>(#array););
        let (errors, entries, _) = leaked_copy(Rules::new().primitive(), check_values, &item);
        (errors, entries)
    };
    let whole = |array: &Type| vec![s(array).replace(' ', "")];
    // The blocks that name `rel::N` in a value: the leaked array is the same as for the `let`.
    let blocks: Vec<(&str, Block)> = vec![
        (
            "let",
            parse_quote!({
                let _x = rel::N;
                3
            }),
        ),
        (
            "const",
            parse_quote!({
                const X: usize = rel::N;
                3
            }),
        ),
        (
            "static",
            parse_quote!({
                static X: usize = rel::N;
                3
            }),
        ),
        (
            "fn",
            parse_quote!({
                fn f() -> usize {
                    rel::N
                }
                3
            }),
        ),
        (
            "fn with a parameter and a generic",
            parse_quote!({
                fn f<U>(a: U) -> usize {
                    rel::g(a)
                }
                3
            }),
        ),
        (
            "default of an associated const and of a method",
            parse_quote!({
                trait Z {
                    const A: usize = rel::N;
                    fn f() -> usize {
                        rel::N
                    }
                }
                3
            }),
        ),
        (
            "inherent impl",
            parse_quote!({
                struct Z;
                impl Z {
                    const A: usize = rel::N;
                }
                3
            }),
        ),
        (
            "discriminant",
            parse_quote!({
                enum E {
                    A = rel::N,
                }
                3
            }),
        ),
        (
            "default of a const parameter",
            parse_quote!({
                struct Z<const N: usize = { rel::N }>;
                3
            }),
        ),
        (
            "cast to a relative type",
            parse_quote!({
                const X: usize = 1u8 as Alias;
                3
            }),
        ),
    ];
    let absolute: Vec<Block> = vec![
        parse_quote!({
            const X: usize = ::core::mem::size_of::<u8>();
            3
        }),
        // The names that the block declares (F110).
        parse_quote!({
            const X: usize = 3;
            const Y: usize = X;
            3
        }),
        parse_quote!({
            fn f() -> usize {
                ::core::mem::size_of::<T>()
            }
            3
        }),
        parse_quote!({
            fn f() -> usize {
                ::core::unimplemented!()
            }
            3
        }),
    ];
    for check_values in [false, true] {
        for (name, block) in &blocks {
            let array: Type = parse_quote!([Rel<T>; #block]);
            assert_eq!(
                found(check_values, &array),
                (vec![], whole(&array)),
                "{}, check_values {}",
                name,
                check_values
            );
        }
        // The values that name nothing relative leave `Rel<T>` alone the entry.
        for block in &absolute {
            let array: Type = parse_quote!([Rel<T>; #block]);
            assert_eq!(
                found(check_values, &array),
                (vec![], vec!["Rel<T>".to_string()]),
                "{}, check_values {}",
                s(block),
                check_values
            );
        }
    }

    // Outside a type `check_values` keeps its meaning: the default of an associated const and a
    // default method of a trait, and the value and the body of a `const` and a `fn` that a View
    // visits, are read with it (the error is in a value) and not without it.
    let trait_item: Item = parse_quote!(
        trait Tr {
            const A: usize = rel::N;
            fn f(&self) -> usize {
                rel::N
            }
        }
    );
    let items: Vec<(&str, Item, usize)> = vec![
        ("trait", trait_item, 2),
        (
            "const",
            parse_quote!(
                const X: usize = rel::N;
            ),
            1,
        ),
        (
            "static",
            parse_quote!(
                static X: usize = rel::N;
            ),
            1,
        ),
        (
            "fn",
            parse_quote!(
                fn f() -> usize {
                    rel::N
                }
            ),
            1,
        ),
    ];
    for (name, item, count) in &items {
        for check_values in [false, true] {
            let mut leaker = Leaker::with_rule(Rules::new().primitive());
            leaker.check_values = check_values;
            leaker.check_bodies = check_values;
            match item {
                Item::Trait(item) => {
                    leaker.intern_trait(item);
                }
                _ => {
                    leaker.enter_generics(&Generics::default(), |view| view.visit_item(item));
                }
            }
            let result = leaker.into_referrer();
            let errors: Vec<(Reason, String)> = (result.errors().iter())
                .map(|error| (error.reason, s(&error.syntax)))
                .collect();
            let expected = if check_values {
                vec![(Reason::NotAType, "rel :: N".to_string()); *count]
            } else {
                vec![]
            };
            assert_eq!(errors, expected, "{}, check_values {}", name, check_values);
            assert_eq!(result.recovered().iter().count(), 0, "{}", name);
        }
    }
}

// ── F96 ──────────────────────────────────────────────────────────────────────

/// F96 (fixed): a const argument that starts a statement or a match arm was written as a block that
/// is the left operand of an operator, cast or call (`{ 3 + 0 } * 2`), which rustc reads as a
/// statement ending at the block.
///
/// Trigger: `complete_args()` for `trait Tr<const N: usize>` with `{ 3 + 0 }`, then `Substitute`
/// over `fn len(&self) -> usize { N * 2 }` (also `N.pow(2)`, `N as u64`, and a const argument `{ N
/// * 2 }`): E0308, E0614.
/// Cause: `syn` before 2.0.67 prints `Binary(Block, *, 2)` without parentheses.
/// Fix: a block written as the leftmost operand of an expression that starts a statement or an arm
/// gets parentheses (`({ 3 + 0 }) * 2`). A block that was there, and a const elsewhere, stay.
#[test]
fn f96_a_const_that_starts_a_statement_or_an_arm_is_written_in_parentheses() {
    let generics: Generics = parse_quote!(<const N: usize>);
    let given = arguments(&["{ 3 + 0 }"]);
    let impl_with = |body: &str| -> ItemImpl {
        parse_str(&format!(
            "impl Tr<{{ 3 + 0 }}> for Host {{ fn len(&self) -> usize {{ {} }} }}",
            body
        ))
        .unwrap()
    };
    for (written, expected) in [
        // The trigger, and the other forms that go on from the operand.
        ("N * 2", "({ 3 + 0 }) * 2"),
        ("N.pow(2)", "({ 3 + 0 }).pow(2)"),
        ("N as usize", "({ 3 + 0 }) as usize"),
        ("N + 1 + 2", "({ 3 + 0 }) + 1 + 2"),
        ("N[0]", "({ 3 + 0 })[0]"),
        ("N..5", "({ 3 + 0 })..5"),
        ("N.0.pow(2)", "({ 3 + 0 }).0.pow(2)"),
        ("N * 2; 0", "({ 3 + 0 }) * 2; 0"),
        ("let x = 1; N * x", "let x = 1; ({ 3 + 0 }) * x"),
        // In a match arm, and in the statements of a nested block.
        (
            "match 1 { _ => N * 2, _ => 0 }",
            "match 1 { _ => ({ 3 + 0 }) * 2, _ => 0 }",
        ),
        (
            "if true { N * 2 } else { 0 }",
            "if true { ({ 3 + 0 }) * 2 } else { 0 }",
        ),
        (
            "let f = || { N * 2 }; f()",
            "let f = || { ({ 3 + 0 }) * 2 }; f()",
        ),
        // A const alone, or where an expression goes on from something else, is as before.
        ("N", "{ 3 + 0 }"),
        ("1 + N", "1 + { 3 + 0 }"),
        ("let x = N * 2; x", "let x = { 3 + 0 } * 2; x"),
        ("[0u8; N].len()", "[0u8; { 3 + 0 }].len()"),
        ("(N).pow(2)", "({ 3 + 0 }).pow(2)"),
        ("0 + N * 2", "0 + { 3 + 0 } * 2"),
        // A block of the item stays as it is.
        ("{ 1 }.pow(2)", "{ 1 }.pow(2)"),
    ] {
        let mut substitute = common::substitute_for(&generics, &given).unwrap();
        let mut imp = impl_with(written);
        substitute.visit_item_impl_mut(&mut imp);
        assert_eq!(imp, impl_with(expected), "{}", written);
    }

    // A statement that is visited alone.
    let mut substitute = common::substitute_for(&generics, &given).unwrap();
    let mut stmt: Stmt = parse_quote!(N * 2;);
    substitute.visit_stmt_mut(&mut stmt);
    assert_eq!(stmt, parse_quote!(({ 3 + 0 }) * 2;));

    // A const argument with a block: its statements.
    let given = arguments(&["3"]);
    for (written, expected) in [
        ("{ N * 2 }", "{ ({ 3 }) * 2 }"),
        ("{ N.pow(2) }", "{ ({ 3 }).pow(2) }"),
        ("{ N as u64 }", "{ ({ 3 }) as u64 }"),
        ("{ 1 + N }", "{ 1 + { 3 } }"),
        ("{ N }", "{ 3 }"),
    ] {
        let mut args = arguments(&[written]);
        let mut substitute = common::substitute_for(&generics, &given).unwrap();
        substitute.visit_generic_argument_mut(&mut args[0]);
        assert_eq!(args, arguments(&[expected]), "{}", written);
    }
}

// ── F97 ──────────────────────────────────────────────────────────────────────

/// F97 (fixed): the head of a path in an expression was substituted only for `Self`, in the
/// qualified form: `T::LEN` and `T::default()` kept the parameter, which the copy does not declare
/// (E0433).
///
/// Trigger: `complete_args()` for `trait Tr<K: Default>` with `u8`, then `Substitute` over `fn
/// make(&self) -> K { let a: K = K::default(); a }` gave `K::default()`; a const argument `{
/// T::LEN }` the same.
/// Fix: the first segment of an expression path whose argument is a type is written `<value>::f`. A
/// lifetime of that name leaves the path as written (`a::f()` may be a module path).
#[test]
fn f97_the_head_of_a_path_in_an_expression_is_substituted() {
    // The trigger.
    let generics: Generics = parse_quote!(<K: ::core::default::Default>);
    let given = arguments(&["u8"]);
    let impl_with = |body: &str| -> ItemImpl {
        parse_str(&format!(
            "impl Tr<u8> for Host {{ fn make(&self) -> u8 {{ {} }} }}",
            body
        ))
        .unwrap()
    };
    for (written, expected) in [
        (
            "let a: K = K::default(); a",
            "let a: u8 = <u8>::default(); a",
        ),
        // `<K>::f` and `Self::f` were written before.
        ("<K>::default()", "<u8>::default()"),
        ("Self::default()", "Self::default()"),
        // The rest of the path, with arguments that name the parameter.
        ("K::default::<K>()", "<u8>::default::<u8>()"),
        ("K::A::B", "<u8>::A::B"),
        ("[K::default(); K::LEN]", "[<u8>::default(); <u8>::LEN]"),
        ("K::default().max(K::MIN)", "<u8>::default().max(<u8>::MIN)"),
        // A path that is not headed by a parameter, or has arguments on its head, stays.
        ("std::mem::drop(1)", "std::mem::drop(1)"),
        ("Vec::<K>::new()", "Vec::<u8>::new()"),
        ("::K::default()", "::K::default()"),
        ("a::f()", "a::f()"),
    ] {
        let mut substitute = common::substitute_for(&generics, &given).unwrap();
        let mut imp = impl_with(written);
        substitute.visit_item_impl_mut(&mut imp);
        assert_eq!(imp, impl_with(expected), "{}", written);
    }

    // The same in a const argument, and a module that has the name of a lifetime.
    let generics: Generics = parse_quote!(<'a, T, V, const N: usize>);
    let given = arguments(&["'static", "U", "Vec<u8>", "3"]);
    for (written, expected) in [
        ("{ T::LEN }", "{ <U>::LEN }"),
        ("{ <T>::LEN }", "{ <U>::LEN }"),
        ("[u8; T::LEN]", "[u8; <U>::LEN]"),
        ("{ T::f::<T, N>() }", "{ <U>::f::<U, 3>() }"),
        // A type that is not an identifier is written the same.
        ("{ V::LEN }", "{ <Vec<u8>>::LEN }"),
        ("{ m!(T::LEN) }", "{ m!(T::LEN) }"),
        // The lifetime `'a` is not the module `a`.
        ("{ a::f() }", "{ a::f() }"),
        (
            "{ std::mem::size_of::<T>() }",
            "{ std::mem::size_of::<U>() }",
        ),
        ("{ crate::LEN }", "{ crate::LEN }"),
    ] {
        let mut args = arguments(&[written]);
        let mut substitute = common::substitute_for(&generics, &given).unwrap();
        substitute.visit_generic_argument_mut(&mut args[0]);
        assert_eq!(args, arguments(&[expected]), "{}", written);
    }
}

// ── F98 ──────────────────────────────────────────────────────────────────────

/// F98 (fixed): the help of a relative path wrote an absolute example that disagreed with other
/// helps (`crate::m!` gave `::my_crate::crate::m!`).
///
/// Trigger: `check_values` with `crate::m!(1)`, `super::m!()`, `std::line!()`, `include!("x.rs")`
/// in a const's value, and `impl<T: core::ops::Add<Output = Self::Output>> core::ops::Add for
/// W<Rel<T>>`.
/// Fix: one function writes the forms: `::{path}` for a path of two or more segments under `std`,
/// `core` or `alloc`, else the forms for this crate and for another crate (a path that starts with
/// `crate`, `self` or `super` needs the name of its crate).
#[test]
fn f98_the_example_of_an_absolute_path_is_the_same_for_every_help() {
    let help_of = |value: &str| -> Vec<String> {
        let item: ItemImpl =
            parse_str(&format!("impl S {{ const C: usize = {}; }}", value)).unwrap();
        let mut leaker = Leaker::new();
        leaker.check_values = true;
        leaker.intern_impl(&item);
        all_helps(leaker.into_referrer().errors())
    };
    for (value, help) in [
        (
            "crate::m!(1)",
            "write `crate::m!` with an absolute path (`::<crate>::m!`, with the name of this crate)",
        ),
        (
            "super::m!()",
            "write `super::m!` with an absolute path (`::<crate>::<module>::m!`, with the name of this \
             crate and the path of the module that `super` names)",
        ),
        (
            "m::n!()",
            "write `m::n!` with an absolute path (`::m::n!` for another crate)",
        ),
        (
            "std::line!()",
            "write `std::line!` with an absolute path (`::std::line!`)",
        ),
        (
            "core::line!()",
            "write `core::line!` with an absolute path (`::core::line!`)",
        ),
        (
            "include!(\"x.rs\")",
            "use `::core::include!` instead of `include!`",
        ),
        (
            "is_x86_feature_detected!(\"avx2\")",
            "use `::std::is_x86_feature_detected!` instead of `is_x86_feature_detected!`",
        ),
    ] {
        // The macro is the one error, and an `include!` is no format string.
        assert_eq!(help_of(value), [help], "{}", value);
    }
    // A path of the trait of an impl, which `Self::Output` is replaced through.
    let item: ItemImpl = parse_quote!(
        impl<T: core::ops::Add<Output = Self::Output>> core::ops::Add for W<T> {
            type Output = u8;
            fn add(self, other: Rel<T>) -> Self::Output {
                0
            }
        }
    );
    let mut leaker = Leaker::new();
    leaker.intern_impl(&item);
    let helps = all_helps(leaker.into_referrer().errors());
    assert!(
        helps.contains(
            &"replace `Self::Output` with `<Self as core::ops::Add>::Output`, with \
              `core::ops::Add` written as an absolute path (`::core::ops::Add`)"
                .to_string()
        ),
        "{:?}",
        helps
    );
    assert!(
        helps.iter().all(|help| !help.contains("::my_crate::core")),
        "{:?}",
        helps
    );
    // A macro that cannot be read in an array length has its `!` too.
    let mut leaker = Leaker::new();
    leaker.intern_struct(&parse_quote!(
        struct S {
            a: [u8; m!()],
        }
    ));
    assert_eq!(
        all_helps(leaker.into_referrer().errors()),
        ["write `m!` with an absolute path (`::other::m!` for another crate)"]
    );
}

// ── F99 ──────────────────────────────────────────────────────────────────────

/// F99 (fixed): the help and span of `BoundCycle` blamed the first `Self` in the impl's where
/// clause, not the `Self: 'a` that ties the entry to `Self`.
///
/// Trigger: `impl<'a, T, U> Tr<U> for W<'a, Rel<'a, T>> where U: Into<Self::Y>, Self: 'a {}`:
/// `Rel<'a, T>`'s context has no `U`; `Self: 'a` made it depend on `Self`, but the help named `U:
/// Into<Self::Y>`.
/// Fix: the search looked at the bounds that the entry's context has. Since F143 `Self: 'a` alone
/// ties nothing, and since the self-type step the self type of an impl is no entry: no such item
/// has the error.
#[test]
fn f99_the_self_that_ties_the_entry_is_the_one_in_the_outlives_predicate() {
    for item in [
        parse_quote!(
            impl<'a, T, U> Tr<U> for W<'a, Rel<'a, T>>
            where
                U: Into<Self::Y>,
                T: AsRef<Self>,
            {
            }
        ),
        parse_quote!(
            impl<'a, T, U> Tr<U> for W<'a, Rel<'a, T>>
            where
                U: Into<Self::Y>,
                Self: 'a,
            {
            }
        ),
        parse_quote!(
            impl<'a, T, U> Tr<U> for W<'a, Rel<'a, T>> where U: Into<Self::Y> {}
        ),
    ] {
        let item: ItemImpl = item;
        let mut leaker = Leaker::new();
        leaker.intern_impl(&item);
        let referrer = leaker.into_referrer();
        assert!(
            !messages(referrer.errors()).contains("self type"),
            "{}",
            s(&item)
        );
        assert!(common::types(&referrer).all(|ty| *ty != *item.self_ty));
    }
}

// ── F100 ─────────────────────────────────────────────────────────────────────

/// F100 (fixed): the text of `DigitProjectionError::NeedsSelf` said that the entry "names `Self`, or its
/// generics do".
///
/// Trigger: `trait Tr<'a> where Self: 'a { fn f(&self) -> Rel<'a>; }`: neither `Rel<'a>` nor `<'a>`
/// names `Self`; its context had `Self: 'a`.
/// Fix: "(it names it, or its context does)". `NeedsSelf` is gone (format 17); the rule stays: an
/// entry whose context names `Self` needs it as much as one that names it (its call's host is
/// `Self`, `()` otherwise). Since F143 `Self: 'a` alone is no part of a context.
#[test]
fn f100_an_entry_whose_context_has_self_outlives_needs_self_as_one_that_names_it() {
    let projection = common::projection(parse_quote!(Repeater), 7);
    let host: Type = parse_quote!(Host);
    for (what, item, ty, needs_self) in [
        (
            "the context has `Self: 'a` only (F143)",
            parse_quote!(
                trait Tr<'a>
                where
                    Self: 'a,
                {
                    fn f(&self) -> Rel<'a>;
                }
            ),
            "Rel < 'a >",
            false,
        ),
        (
            "the context names `Self`, then has `Self: 'a`",
            parse_quote!(
                trait Tr<'a, T: ::core::convert::AsRef<Self>>
                where
                    Self: 'a,
                {
                    fn f(&self) -> Rel<'a, T>;
                }
            ),
            "Rel < 'a , T >",
            true,
        ),
        (
            "the entry names `Self`",
            parse_quote!(
                trait Tr {
                    fn f(&self) -> Rel<Self>;
                }
            ),
            "Rel < Self >",
            true,
        ),
    ] {
        let item: ItemTrait = item;
        let mut leaker = Leaker::new();
        leaker.intern_trait(&item);
        let referrer = leaker.into_referrer().clean();
        let (entry, found, context) = referrer.iter().next().unwrap();
        assert_eq!(s(found), ty, "{}", what);
        let written = projection.type_of(&host, context, entry).unwrap();
        let expected: Type = if needs_self {
            host.clone()
        } else {
            parse_quote!(())
        };
        assert_eq!(common::projection_self(&written), expected, "{}", what);
        assert_eq!(referrer.has_self(), needs_self, "{}", what);
    }
}

// ── F102 ─────────────────────────────────────────────────────────────────────

/// F102 (fixed): the `Self` of an item nested in the default of a type parameter was taken for the
/// scope's `Self`.
///
/// Trigger: `struct S<T = [u8; { struct Z<U>(U, Rel<Self>); 3 }]>(T)` was rejected with
/// `SelfInDefault` (also a trait, `enter_type()`); as a field it had no error, but the entry's
/// context had `Self = S` for nothing.
/// Fix: a nested item clears the default and the mention of `Self` while it is visited (it cannot
/// name the scope's `Self`: E0401). A `Self` outside the item in the default still keeps the type
/// around it from being leaked.
#[test]
fn f102_the_self_of_an_item_in_the_default_of_a_parameter_is_its_own() {
    let blocks: Vec<(&str, Expr)> = vec![
        (
            "struct with an entry",
            parse_quote!({
                struct Z<U>(U, Rel<Self>);
                3
            }),
        ),
        (
            "struct with a box",
            parse_quote!({
                struct Z(Option<Box<Self>>);
                3
            }),
        ),
        (
            "enum",
            parse_quote!({
                enum Z {
                    A(Rel<Self>),
                }
                3
            }),
        ),
        (
            "union",
            parse_quote!({
                union Z {
                    a: std::mem::ManuallyDrop<Rel<Self>>,
                }
                3
            }),
        ),
        (
            "trait",
            parse_quote!({
                trait Tr {
                    fn f(x: Rel<Self>);
                }
                3
            }),
        ),
        (
            "impl",
            parse_quote!({
                impl<U> Z<U> {
                    fn f(x: Rel<Self>) {}
                }
                3
            }),
        ),
    ];
    for (name, block) in &blocks {
        let entries = assert_default_like_field(name, block);
        assert!(
            entries.iter().all(|(_, has_self)| !has_self),
            "{} as a field: {:?}",
            name,
            entries
        );
    }
    // The block alone, in a scope with no `Self`: no error.
    let mut leaker = common::std_leaker();
    leaker.enter_generics(&Generics::default(), |view| {
        view.visit_type(&parse_quote!(
            [u8; {
                struct Z(Option<Box<Self>>);
                3
            }]
        ))
    });
    assert_eq!(messages(leaker.into_referrer().errors()), "");
    // A `Self` outside the item, in the default of a scope with no `Self`, still keeps the type
    // around it from being leaked: the error is rustc's, and the Leaker has none.
    let mut leaker = common::std_leaker();
    leaker.enter_generics(&parse_quote!(<T = Rel<Self>>), |_| ());
    let result = leaker.into_referrer();
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    assert!(result.clean().is_empty());
    // And in the default of a trait, beside a block with an item: the trait's `Self`.
    let mut leaker = common::std_leaker();
    leaker.intern_trait(&parse_quote!(
        trait Tr<
            T = (
                Rel<Self>,
                [u8; {
                    struct Z(Self);
                    3
                }],
            ),
        >
        {
        }
    ));
    let errors = leaker.into_referrer().errors().to_vec();
    assert_eq!(errors.len(), 1, "{:?}", errors);
    assert_eq!(errors[0].reason, Reason::DefaultNeedsItself);
}

// ── F103 ─────────────────────────────────────────────────────────────────────

/// F103 (fixed): the default of a const parameter was not read when the type of the parameter is
/// relative.
///
/// Trigger: `struct S<const N: Idx = { rel::X }> { a: [u8; N] }` reported `Idx` only; with `Idx`
/// allowed, given to the Referrer by `assume()`, `finish()` was `Ok` and the copy wrote `{ rel::X
/// }` unchecked.
/// Cause: `visit_const_param()` returned after the error for the type.
/// Fix: the default is read after the error too.
#[test]
fn f103_the_default_of_a_const_parameter_is_read_when_its_type_is_relative() {
    let item: ItemStruct = parse_quote!(
        struct S<const N: Idx = { rel::X }> {
            a: [u8; N],
        }
    );
    let allow_idx = || {
        Rules::new()
            .primitive()
            .prelude()
            .or_if(starts_with(parse_quote!(Idx)))
    };
    // Both are reported, in this order.
    let mut leaker = common::std_leaker();
    leaker.intern_struct(&item);
    let result = leaker.into_referrer();
    assert_eq!(
        messages(result.errors()),
        "`Idx` cannot be leaked because of a const parameter of a non-primitive type, which a Repeater cannot pass\n`rel::X` is a path in a value, and a Repeater carries types only"
    );
    // The rule given after the analysis leaves the second, as the one given to the Leaker does.
    let unchecked = "the default is accepted unchecked";
    let after = (result.assume(allow_idx()).finished()).expect_err(unchecked);
    let mut leaker = Leaker::with_rule(allow_idx());
    leaker.intern_struct(&item);
    let before = leaker.into_referrer().finish().expect_err(unchecked);
    assert_eq!(
        messages(&after),
        "`rel::X` is a path in a value, and a Repeater carries types only"
    );
    assert_eq!(after.to_vec(), before.to_vec());
}

// ── F104 ─────────────────────────────────────────────────────────────────────

/// The Referrer of `item` nested in a scope with no generics, read with `check_values` and
/// `check_bodies`.
fn read_nested<A: Allow>(rule: A, item: &Item) -> Referrer {
    let mut leaker = Leaker::with_rule(rule);
    leaker.check_values = true;
    leaker.check_bodies = true;
    leaker.enter_generics(&Generics::default(), |view| view.visit_item(item));
    leaker.into_referrer()
}

/// F104 (fixed): the `Self` of an item that a value declares was checked against the scope.
///
/// Trigger: with `check_values`, `enter_generics(<>, |view| view.visit_item(..))` of `fn f() {
/// struct L; impl L { fn g() -> Self { L } } }` was an error for `Self` (twice for a trait with a
/// default method naming `Self::X`).
/// Fix: inside a struct, enum, union, trait or impl in a block the walk does not check `Self`: it
/// is the item's own, and the copy writes it as is.
#[test]
fn f104_the_self_of_an_item_that_a_value_declares_is_its_own() {
    let analyze = |item: &Item| -> Vec<(Reason, String)> {
        let result = read_nested(Rules::new().primitive().prelude(), item);
        (result.errors().iter())
            .map(|error| (error.reason, error.message.clone()))
            .collect()
    };
    for (name, item) in [
        (
            "an impl in a function",
            parse_quote!(
                fn f() {
                    struct L;
                    impl L {
                        fn g() -> Self {
                            L
                        }
                    }
                }
            ),
        ),
        (
            "a trait in a constant",
            parse_quote!(
                const C: usize = {
                    trait Q {
                        fn q(&self) -> usize {
                            Self::X
                        }
                        const X: usize;
                    }
                    0
                };
            ),
        ),
        (
            "a struct with a method in a static",
            parse_quote!(
                static S: usize = {
                    struct L(usize);
                    impl L {
                        fn get(&self) -> usize {
                            let _s: Self = L(self.0);
                            Self::N
                        }
                        const N: usize = 1;
                    }
                    0
                };
            ),
        ),
        (
            "an enum and a union",
            parse_quote!(
                fn f() -> usize {
                    enum E {
                        A,
                    }
                    impl E {
                        fn a() -> Self {
                            Self::A
                        }
                    }
                    union U {
                        a: u8,
                    }
                    impl U {
                        fn new() -> Self {
                            Self { a: 0 }
                        }
                    }
                    0
                }
            ),
        ),
    ] {
        assert_eq!(analyze(&item), vec![], "{}", name);
    }
    // A `Self` of the value itself, where the scope has none, is no error of the Leaker's now: rustc
    // reports it, with a relative path around it (`Rel<Self>`) or not. Only another fault around
    // it (`Rel<'_, Self>`) is an error, for that fault: before the item, after it, and in an item
    // that has no `Self` of its own.
    for (name, item) in [
        (
            "alone",
            parse_quote!(
                const X: usize = Self::N;
            ),
        ),
        (
            "after the item",
            parse_quote!(
                fn f() -> usize {
                    struct L;
                    impl L {
                        fn g() -> Self {
                            L
                        }
                    }
                    Self::N
                }
            ),
        ),
        (
            "before the item",
            parse_quote!(
                fn f() -> usize {
                    let _n = Self::N;
                    struct L;
                    0
                }
            ),
        ),
        (
            "in a function beside the item",
            parse_quote!(
                fn f() {
                    struct L;
                    fn g() -> usize {
                        Self::N
                    }
                }
            ),
        ),
    ] {
        assert_eq!(analyze(&item), vec![], "{}", name);
    }
    for (name, item) in [
        (
            "alone",
            parse_quote!(
                const X: usize = {
                    let _: Rel<'_, Self> = ::core::unimplemented!();
                    0
                };
            ),
        ),
        (
            "after the item",
            parse_quote!(
                fn f() -> usize {
                    struct L;
                    impl L {
                        fn g() -> Self {
                            L
                        }
                    }
                    let _: Rel<'_, Self> = ::core::unimplemented!();
                    0
                }
            ),
        ),
        (
            "before the item",
            parse_quote!(
                fn f() -> usize {
                    let _: Rel<'_, Self> = ::core::unimplemented!();
                    struct L;
                    0
                }
            ),
        ),
        (
            "in a function beside the item",
            parse_quote!(
                fn f() {
                    struct L;
                    fn g() {
                        let _: Rel<'_, Self> = ::core::unimplemented!();
                    }
                }
            ),
        ),
    ] {
        let errors = analyze(&item);
        assert_eq!(errors.len(), 1, "{}: {:?}", name, errors);
        // A type in a function in the value is read as a path of the value, not leaked: the path
        // is the error, no type. Else the type is leaked, and `'_` keeps it from being so whole.
        let reason = if name == "in a function beside the item" {
            Reason::NotAType
        } else {
            Reason::ElidedLifetime
        };
        assert_eq!(errors[0].0, reason, "{}: {:?}", name, errors);
        let message = if reason == Reason::NotAType {
            "`Rel<'_, Self>` is a path in a value, and a Repeater carries types only"
        } else {
            "`Rel<'_, Self>` cannot be leaked because of an elided lifetime, which a Repeater impl \
             cannot name"
        };
        assert_eq!(errors[0].1, message, "{}", name);
    }
}

// ── F105 ─────────────────────────────────────────────────────────────────────

/// F105 (fixed): `::alloc::vec![..]` and a relative `std::vec![..]` were read as macros of the
/// user.
///
/// Trigger: with `check_values` and `Rules::std_crates()`, `::alloc::vec!["{x}"]` and
/// `std::vec!["{x}"]` gave a false `NotAType` for `x`: the string was read as a format string.
/// Cause: the walk knew a library macro only by a bare name, or under `::core::` and `::std::`.
/// Fix: `::alloc::` counts too, and so does a relative path to `std`, `core` or `alloc` that the
/// rule allows and the value does not declare.
#[test]
fn f105_a_macro_of_alloc_or_a_relative_std_macro_is_one_of_the_library() {
    fn headlines<A: Allow>(rule: A, item: &Item) -> Vec<String> {
        let result = read_nested(rule, item);
        (result.errors().iter())
            .map(|error| error.message.clone())
            .collect()
    }
    let std_crates = || Rules::new().std_crates();
    for path in [
        "::std::vec",
        "::alloc::vec",
        "::core::format_args",
        "std::vec",
        "alloc::vec",
        "core::format_args",
    ] {
        let source = format!(
            "fn f() {{ let _ = {}![\"{{x}}\"]; let _ = {}![\"{{y}} {{}}\", 1]; }}",
            path, path
        );
        let item: Item = parse_str(&source).unwrap();
        // `format_args` formats: `x` and `y` are captured, so they are paths.
        let expected: &[&str] = if path.ends_with("format_args") {
            &[
                "`x` is a path in a value, and a Repeater carries types only",
                "`y` is a path in a value, and a Repeater carries types only",
            ]
        } else {
            &[]
        };
        assert_eq!(headlines(std_crates(), &item), expected, "{}", path);
    }
    // A relative path that the rule does not allow is rejected, and its string is read as a
    // format string.
    let item: Item = parse_quote!(
        fn f() {
            let _ = std::vec!["{x}"];
        }
    );
    assert_eq!(
        headlines(Rules::new(), &item),
        [
            "`std::vec!` is a macro, and a Repeater carries types only",
            "`x` is a path in a value, and a Repeater carries types only"
        ]
    );
    // A `std` that the value declares is the user's own.
    let item: Item = parse_quote!(
        fn f() {
            mod std {
                pub struct Z;
            }
            let _ = std::vec!["{x}"];
        }
    );
    assert_eq!(
        headlines(std_crates(), &item),
        ["`x` is a path in a value, and a Repeater carries types only"]
    );
}

// ── F106 ─────────────────────────────────────────────────────────────────────

/// F106 (fixed): a qualified struct literal or pattern was reported as a path of its own.
///
/// Trigger: with `check_values`, `<T as Tr2>::Out { a: 1 }` was reported as the expression
/// `Tr2::Out`, whereas `<T as Tr2>::OUT` is the trait `Tr2`; same for the patterns `<T as Tr2>::Out
/// { a }` and `::Out(a)`.
/// Cause: the walk took the struct literal's or pattern's path, with the trait inside it, as one
/// path.
/// Fix: they go through the same check as an expression path, then their fields are read.
#[test]
fn f106_a_qualified_struct_literal_or_pattern_is_checked_like_a_qualified_path() {
    let causes = |body: &str| -> (Vec<String>, Vec<Vec<Assumption>>) {
        let source = format!("fn f<T: ::p::Tr0, U>(x: U) {{ {} }}", body);
        let item: Item = parse_str(&source).unwrap();
        let result = read_nested(Rules::new().primitive().prelude(), &item);
        let errors = result.errors();
        (
            errors.iter().map(|error| s(&error.syntax)).collect(),
            errors
                .iter()
                .map(|error| error.assumptions.clone())
                .collect(),
        )
    };
    let path = causes("let _v = <T as Tr2>::OUT;");
    assert_eq!(path.0, ["Tr2"]);
    assert_eq!(path.1, [vec![Assumption::Resolves(parse_quote!(Tr2))]]);
    for (what, body) in [
        ("a struct literal", "let _v = <T as Tr2>::Out { a: 1 };"),
        (
            "a struct literal with a base",
            "let _v = <T as Tr2>::Out { a: 1, ..<T as Tr2>::OUT };",
        ),
        ("a struct pattern", "let <T as Tr2>::Out { a, .. } = x;"),
        ("a tuple struct pattern", "let <T as Tr2>::Out(a, ..) = x;"),
    ] {
        let found = causes(body);
        // The base of the literal is the same trait: the error is once per place.
        assert_eq!(found.0.first(), path.0.first(), "{}", what);
        assert_eq!(found.1.first(), path.1.first(), "{}", what);
        assert!(
            found.0.iter().all(|cause| *cause == "Tr2"),
            "{}: {:?}",
            what,
            found.0
        );
    }
    // An unqualified one is a path of an expression, as before.
    let found = causes("let _v = Out { a: 1 };");
    assert_eq!(found.0, ["Out"]);
    // The fields are read: a relative path in one is reported.
    let found = causes("let _v = <T as ::p::Tr2>::Out { a: rel::X };");
    assert_eq!(found.0, ["rel :: X"]);
    // And the qualified self type is leaked, as in a path.
    for body in [
        "let _v = <Rel as ::p::Tr2>::OUT;",
        "let _v = <Rel as ::p::Tr2>::Out { a: 1 };",
        "let <Rel as ::p::Tr2>::Out { a, .. } = x;",
        "let <Rel as ::p::Tr2>::Out(a, ..) = x;",
    ] {
        let source = format!("fn f<U>(x: U) {{ {} }}", body);
        let item: Item = parse_str(&source).unwrap();
        let referrer = read_nested(Rules::new().primitive().prelude(), &item).clean();
        assert_eq!(common::type_texts(&referrer), ["Rel"], "{}", body);
    }
}

// ── F107 ─────────────────────────────────────────────────────────────────────

/// F107 (fixed): the Visitor did not replace an entry that names a GAT through the trait with its
/// arguments (`<Self as Tr<B, A>>::G<'x>`) when the trait's parameters were not declared in the
/// order the context writes them (types by name, consts last).
///
/// Trigger: `trait Tr<B, A> { type G<'b> where B: 'b; fn m<'x>(&self, a: Rel<<Self as Tr<B,
/// A>>::G<'x>>); }`: the copy left `a: Rel<..>` as written; with `Tr<A, B>` it was replaced.
/// Fix: the scope keeps the parameters as declared and pairs the written arguments with those, not
/// by the context's order (`B: 'b` had become `A: 'x`).
#[test]
fn f107_the_trait_arguments_of_a_gat_projection_are_paired_with_the_declared_parameters() {
    for (name, generics, outlives, args) in [
        ("types in order", "A, B", "A", "A, B"),
        ("types out of order", "B, A", "B", "B, A"),
        ("names", "Item, Error", "Item", "Item, Error"),
        ("names out of order", "Item, Error", "Error", "Item, Error"),
        ("a const before a type", "const N: usize, T", "T", "N, T"),
        (
            "a const between types",
            "A, const N: usize, B",
            "B",
            "A, N, B",
        ),
    ] {
        let item: ItemTrait = parse_str(&format!(
            "pub trait Tr<{}> {{ \
                 type G<'b> where {}: 'b; \
                 fn m<'x>(&self, a: Rel<<Self as Tr<{}>>::G<'x>>); \
             }}",
            generics, outlives, args
        ))
        .unwrap();
        let mut leaker = Leaker::new();
        let context = leaker.intern_trait(&item);
        let referrer = leaker.into_referrer().clean();
        assert_eq!(referrer.iter().count(), 1, "{}", name);
        let text = rewrite(&referrer, context, Item::Trait(item));
        assert!(text.contains("a : P < 0usize >"), "{}: {}", name, text);
    }
}

// ── F108 ─────────────────────────────────────────────────────────────────────

/// F108 (fixed): `Self::LEN` in the tokens of a macro became `Vec<u8>::LEN` for the host `Vec<u8>`,
/// which is no expression (`<Vec<u8>>::LEN` is); a host like `dyn A + B` broke every `Self::..` in
/// tokens.
///
/// Trigger: `Visitor::with_self()` on a copy that keeps a macro as written (`{ m!(Self::LEN) }`).
/// Fix: a `Self` that a `::` follows is replaced by `<host>`, unless the host is a path without
/// arguments (`Host`, `a::Host`).
/// Limit, F118 (not a bug): the `::` must be a `Joint` colon and a colon, as the lexer, `quote!`
/// and syn write it; two `Alone` colons are no path to rustc or syn, so `Self` is replaced as
/// before.
#[test]
fn f108_self_with_a_path_after_it_in_macro_tokens_is_written_in_angle_brackets() {
    // The tokens in a const argument of a bound, which the copy keeps as written.
    let in_bound = |argument: &str| -> ItemTrait {
        let item = format!(
            "trait Tr<T: ::p::Tr<{}>> {{ fn f(&self, t: T); }}",
            argument
        );
        parse_str(&item).unwrap()
    };
    for (host, written, expected) in [
        // The trigger.
        ("Vec<u8>", "::p::m!(Self::LEN)", "::p::m!(<Vec<u8>>::LEN)"),
        (
            "dyn A + B",
            "::p::m!(Self::LEN)",
            "::p::m!(<dyn A + B>::LEN)",
        ),
        // In groups, and more than one.
        (
            "Vec<u8>",
            "::p::m!([Self::A; 2], (Self::B, Self::C::D))",
            "::p::m!([<Vec<u8>>::A; 2], (<Vec<u8>>::B, <Vec<u8>>::C::D))",
        ),
        // A host that is a qualified path, a reference, a tuple.
        (
            "<T as Tr>::X",
            "::p::m!(Self::LEN)",
            "::p::m!(<<T as Tr>::X>::LEN)",
        ),
        ("&'a Host", "::p::m!(Self::LEN)", "::p::m!(<&'a Host>::LEN)"),
        ("(A, B)", "::p::m!(Self::LEN)", "::p::m!(<(A, B)>::LEN)"),
        // A host that is a path with no arguments stays as it was.
        ("Host", "::p::m!(Self::LEN)", "::p::m!(Host::LEN)"),
        ("a::Host", "::p::m!(Self::LEN)", "::p::m!(a::Host::LEN)"),
        (
            "::a::Host",
            "::p::m!(Self::A::B)",
            "::p::m!(::a::Host::A::B)",
        ),
        // `Self` that no `::` follows is replaced as it was: a bound (`Self: ::p::Tr`, where the
        // `::` is the start of a path), a cast, a type.
        (
            "Vec<u8>",
            "::p::m!(Self, Self: ::p::Tr, Self as Tr, Self<T>)",
            "::p::m!(Vec<u8>, Vec<u8>: ::p::Tr, Vec<u8> as Tr, Vec<u8><T>)",
        ),
        // Two colons with a space between them are two `Alone` puncts, like a pair built by hand:
        // no path, so the host is written as it was (F118).
        ("Vec<u8>", "::p::m!(Self : : X)", "::p::m!(Vec<u8> : : X)"),
    ] {
        let tr = in_bound(written);
        let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
        let context = leaker.intern_trait(&tr);
        let referrer = leaker.into_referrer().recovered();
        let mut copy = tr.clone();
        common::visitor(&referrer, context, common::placeholder)
            .with_self(parse_str(host).unwrap())
            .visit_item_trait_mut(&mut copy);
        // Without spaces: the spacing of the tokens that were written differs from the parsed ones.
        assert_eq!(
            s(&copy).replace(' ', ""),
            s(&in_bound(expected)).replace(' ', ""),
            "{}: {}",
            host,
            written
        );
    }

    // `Visitor::with_self()` does the same in a macro that the copy keeps as written (a bound of a
    // generic whose type names `Self` is an error of the Leaker, `BoundCycle`).
    let tr: ItemTrait = parse_quote!(
        trait Tr<T: ::p::Tr<::p::m!(Self::LEN, [Self::A; 2])>> {
            fn f(&self, t: T);
        }
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
    let context = leaker.intern_trait(&tr);
    let result = leaker.into_referrer();
    assert_eq!(result.errors().len(), 1, "{}", messages(result.errors()));
    assert_eq!(result.errors()[0].reason, Reason::BoundCycle);
    let referrer = result.recovered();
    assert_eq!(referrer.iter().count(), 0);
    for (host, expected) in [
        (
            "Vec<u8>",
            quote!(::p::m!(<Vec<u8>>::LEN, [<Vec<u8>>::A; 2])),
        ),
        (
            "dyn A + B",
            quote!(::p::m!(<dyn A + B>::LEN, [<dyn A + B>::A; 2])),
        ),
        ("Host", quote!(::p::m!(Host::LEN, [Host::A; 2]))),
    ] {
        let mut copy = tr.clone();
        common::visitor(&referrer, context, common::placeholder)
            .with_self(parse_str(host).unwrap())
            .visit_item_trait_mut(&mut copy);
        let expected: ItemTrait = parse_quote!(
            trait Tr<T: ::p::Tr<#expected>> {
                fn f(&self, t: T);
            }
        );
        assert_eq!(
            s(&copy).replace(' ', ""),
            s(&expected).replace(' ', ""),
            "with_self, {}",
            host
        );
    }
}

// ── F109 ─────────────────────────────────────────────────────────────────────

/// F109 (fixed): `complete_args()` took the one bound of `T` for the trait of `T::Out` when a where
/// predicate with its own binder (`where for<'a> T: Other<'a>`) was a second bound.
///
/// Trigger: `trait Tr<T: ::p::Iter, U = T::Out> where for<'a> T: ::p::Other<'a>`, `Out` declared by
/// `Other`, for `::std::vec::IntoIter<u8>`: `<IntoIter<u8> as ::p::Iter>::Out` is the wrong trait
/// (E0576). The copy fails either way; only rustc's message was wrong. No fixture.
/// Fix: a trait bound in a predicate with a binder ends the search: `AmbiguousAssociatedType`, or
/// `<V>::Out` for an identifier.
#[test]
fn f109_a_where_predicate_with_a_binder_is_not_a_single_bound() {
    let into_iter = ["::std::vec::IntoIter<u8>"];
    for (generics, binder) in [
        (
            "<T: ::p::Iter, U = T::Out> where for<'a> T: ::p::Other<'a>",
            "on the predicate",
        ),
        (
            "<T: ::p::Iter, U = T::Out> where T: for<'a> ::p::Other<'a>",
            "on the bound",
        ),
        (
            "<T, U = T::Out> where for<'a> T: ::p::Other<'a>",
            "on the predicate, alone",
        ),
    ] {
        let item: ItemTrait = parse_str(&format!("trait Tr {} {{}}", generics)).unwrap();
        match common::complete_generics(&item.generics, &arguments(&into_iter)) {
            Err(DigitProjectionError::AmbiguousAssociatedType(found)) => assert_eq!(
                s(&*found),
                t(parse_quote!(<::std::vec::IntoIter<u8>>::Out)),
                "{}",
                binder
            ),
            other => panic!("{}: {:?}", binder, other),
        }
        let completed = common::complete_generics(&item.generics, &arguments(&["I"])).unwrap();
        assert_eq!(s(&completed[1]), t(parse_quote!(<I>::Out)), "{}", binder);
    }
}

// ── F110 ─────────────────────────────────────────────────────────────────────

/// F110 (fixed): a name that a block in a type declares (a `let` binding, a closure or function
/// parameter, an item of the block) was taken for a relative path.
///
/// Trigger: `struct S<T>([Rel<T>; { let c = |a: u8| a; 3 }])` was `NotAType` at `a`; without a
/// closure a local (`{ let x = 3; let _y = x; 3 }`) made the whole array the entry. Same for a
/// match arm, `if let`, `for`, a label, a receiver, and a block in a bound's const argument.
/// Fix: the walk keeps the names its blocks declare, as the walk of a value does: a `let` binds
/// from the next statement, parameters, arms and loops in their bodies, items and labels in the
/// whole block. A nested item does not see the bindings around it.
#[test]
fn f110_a_name_that_a_block_in_a_type_declares_is_no_relative_path() {
    let found = |check_values: bool, block: &Block| {
        let item: Item = parse_quote!(struct S<T>([Rel<T>; #block]););
        let rule = Rules::new().crate_paths().external_crates();
        leaked_copy(rule.primitive().prelude(), check_values, &item)
    };
    // The locals: `Rel<T>` alone is the entry, and the copy writes the length as it is.
    let local: Vec<(&str, Block)> = vec![
        (
            "a parameter of a closure",
            parse_quote!({
                let c = |a: u8| a;
                3
            }),
        ),
        (
            "a local of a nested function",
            parse_quote!({
                fn f() -> usize {
                    let c = || 1;
                    c()
                }
                3
            }),
        ),
        (
            "a `let` binding",
            parse_quote!({
                let x = 3;
                let _y = x;
                3
            }),
        ),
        (
            "no local (control)",
            parse_quote!({
                let _c = || 1;
                3
            }),
        ),
        (
            "a parameter of a nested function",
            parse_quote!({
                fn f(a: usize) -> usize {
                    let c = |b: usize| a + b;
                    c(1)
                }
                f(2)
            }),
        ),
        (
            "an item of the block, before it",
            parse_quote!({
                let _c = || X;
                const X: usize = 3;
                X
            }),
        ),
        (
            "a struct of the block and its impl",
            parse_quote!({
                struct Z(usize);
                impl Z {
                    const A: usize = 3;
                }
                let _c = || Z(1);
                let _z: Z = Z(2);
                Z::A
            }),
        ),
        (
            "a trait of the block and its impl",
            parse_quote!({
                trait Tr {
                    const A: usize;
                }
                struct Z;
                impl Tr for Z {
                    const A: usize = 3;
                }
                let _c = || 1;
                <Z as Tr>::A
            }),
        ),
        (
            "the receiver of a method",
            parse_quote!({
                struct Z(usize);
                impl Z {
                    fn get(&self) -> usize {
                        self.0
                    }
                }
                let _c = || 1;
                3
            }),
        ),
        (
            "a module of the block and its items",
            parse_quote!({
                mod m {
                    pub const N: usize = 3;
                    pub const M: usize = N;
                }
                let _c = || 1;
                m::M
            }),
        ),
        (
            "a label",
            parse_quote!({
                let _c = || 1;
                'outer: loop {
                    break 'outer 3;
                }
            }),
        ),
        (
            "a match arm",
            parse_quote!({
                let _c = || 1;
                match 3 {
                    n if n > 0 => n,
                    _ => 0,
                }
            }),
        ),
        (
            "`if let`",
            parse_quote!({
                let _c = || 1;
                if let Some(v) = Some(3) {
                    v
                } else {
                    3
                }
            }),
        ),
        (
            "`while let`",
            parse_quote!({
                let _c = || 1;
                let mut n = 0;
                while let Some(v) = Some(n).filter(|m| *m < 3) {
                    n = v + 1;
                }
                n
            }),
        ),
        (
            "`for`",
            parse_quote!({
                let _c = || 1;
                let mut n = 0;
                for i in 0..3 {
                    n += i;
                }
                n
            }),
        ),
    ];
    // The relative paths: still an error with a closure, the whole array the entry without one.
    let relative: Vec<(&str, Block, &str)> = vec![
        (
            "a relative path in a closure",
            parse_quote!({
                let c = |a: u8| rel::N;
                3
            }),
            "rel :: N",
        ),
        (
            "a relative function in a closure, with its parameter",
            parse_quote!({
                let c = |a: u8| g(a);
                3
            }),
            "g",
        ),
        (
            "a name used before its `let`",
            parse_quote!({
                let _c = || 1;
                let _y = x;
                let x = 3;
                3
            }),
            "x",
        ),
        (
            "a parameter of a closure after it",
            parse_quote!({
                let _c = |a: u8| a;
                let _d = a;
                3
            }),
            "a",
        ),
        (
            "a binding of a match arm after it",
            parse_quote!({
                let _c = || 1;
                match 3 {
                    n => n,
                };
                n
            }),
            "n",
        ),
        (
            "a binding around a nested function",
            parse_quote!({
                let x = 3;
                fn f() -> usize {
                    let _c = || 1;
                    x
                }
                3
            }),
            "x",
        ),
        // F113: the root of the `use` is the relative path, and the name it brings is local.
        (
            "the root of a `use`",
            parse_quote!({
                use rel::N;
                let _c = || 1;
                N
            }),
            "rel",
        ),
    ];
    let without_closure: Block = parse_quote!({
        let _y = x;
        let x = 3;
        3
    });
    for check_values in [false, true] {
        for (name, block) in &local {
            let item: Item = parse_quote!(struct S<T>([P<0usize>; #block]););
            assert_eq!(
                found(check_values, block),
                (
                    vec![],
                    vec!["Rel<T>".to_string()],
                    s(&item).replace(' ', "")
                ),
                "{}, check_values {}",
                name,
                check_values
            );
        }
        for (name, block, cause) in &relative {
            let (errors, entries, _) = found(check_values, block);
            assert_eq!(
                (errors, entries),
                (
                    vec![(Reason::Unreadable, cause.to_string())],
                    vec!["Rel<T>".to_string()]
                ),
                "{}, check_values {}",
                name,
                check_values
            );
        }
        let array: Type = parse_quote!([Rel<T>; #without_closure]);
        let (errors, entries, copy) = found(check_values, &without_closure);
        assert_eq!(
            (errors, entries, copy),
            (
                vec![],
                vec![s(&array).replace(' ', "")],
                "structS<T>(P<0usize>);".to_string()
            ),
            "a name used before its `let`, without a closure, check_values {}",
            check_values
        );
        // A const argument of a bound is read outside a type, where a relative path is an error
        // with or without a closure: the locals there are local too.
        for (item, cause) in [
            (
                "struct S<T: ::p::Tr<{ let c = |a: usize| a; 3 }>>(Rel<T>);",
                None,
            ),
            (
                "struct S<T>(Rel<T>) where T: ::p::Tr<{ let x = 3; x }>;",
                None,
            ),
            (
                "struct S<T>(Rel<T>) where T: ::p::Tr<{ let x = 3; y }>;",
                Some("y"),
            ),
        ] {
            let item: Item = parse_str(item).unwrap();
            let rule = Rules::new().external_crates().primitive().prelude();
            let mut leaker = Leaker::with_rule(rule);
            leaker.check_values = check_values;
            common::intern_item(&mut leaker, &item);
            let result = leaker.into_referrer();
            let errors: Vec<(Reason, String)> = (result.errors().iter())
                .map(|error| (error.reason, s(&error.syntax)))
                .collect();
            let expected: Vec<(Reason, String)> = (cause.into_iter())
                .map(|cause| (Reason::NotAType, cause.to_string()))
                .collect();
            assert_eq!(
                (errors, entries_text(&result.recovered())),
                (expected, vec!["Rel<T>".to_string()]),
                "{}, check_values {}",
                s(&item),
                check_values
            );
        }
    }
}

// ── F111 ─────────────────────────────────────────────────────────────────────

/// F111 (fixed): an array that is an optional entry only through its length was replaced, though it
/// is the only input that keeps a method lifetime.
///
/// Trigger: `fn m<'x>(&self, a0: [&'x String; ::l::base::BLEN]) -> super::base::Bl<'x>` in a trait,
/// `::l` not allowed: the length names another crate's const, so the array was an optional entry
/// and the copy had `'x` only in projections (E0195). No error.
/// Fix: F18's search no longer looks into an array whose length names another crate (it took `&'x
/// String` for a keeper), so the array is no entry and is written as it is (its crate must resolve
/// in the Referrer's crate); a relative type in it is the entry.
#[test]
fn f111_an_array_optional_through_its_length_that_keeps_a_method_lifetime_is_written_as_it_is() {
    // An item, the errors, the entries and the copy (`P<ix>` for an entry).
    type Case = (
        ItemTrait,
        Vec<(Reason, String)>,
        Vec<&'static str>,
        &'static str,
    );
    let bl = "super :: base :: Bl < 'x >";
    let cases: Vec<Case> = vec![
        // The array alone keeps `'x`: it is written as it is.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a0: [&'x String; ::l::base::BLEN]) -> super::base::Bl<'x>;
                }
            ),
            vec![],
            vec![bl],
            "trait Tr { fn m < 'x > (& self , a0 : [& 'x String ; :: l :: base :: BLEN]) -> P < 0usize > ; }",
        ),
        // The element is of another crate too: both are written as they are.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(
                        &self,
                        a0: [::l::base::B1<&'x u8>; ::l::base::BLEN],
                    ) -> super::base::Bl<'x>;
                }
            ),
            vec![],
            vec![bl],
            "trait Tr { fn m < 'x > (& self , a0 : [:: l :: base :: B1 < & 'x u8 > ; :: l :: base :: BLEN] ,) -> P < 0usize > ; }",
        ),
        // The element holds a relative type: it is the entry, not the array around it.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a0: [&'x Rel; ::l::base::BLEN]) -> super::base::Bl<'x>;
                }
            ),
            vec![],
            vec![bl, "Rel"],
            "trait Tr { fn m < 'x > (& self , a0 : [& 'x P < 1usize > ; :: l :: base :: BLEN]) -> P < 0usize > ; }",
        ),
        // The shape that the property test found: the array and a type of another crate.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(
                        &self,
                        a0: [&'x String; ::l::base::BLEN],
                        a1: ::l::base::B1<&'x u8>,
                    ) -> super::base::Bl<'x>;
                }
            ),
            vec![],
            vec![bl],
            "trait Tr { fn m < 'x > (& self , a0 : [& 'x String ; :: l :: base :: BLEN] , a1 : :: l :: base :: B1 < & 'x u8 > ,) -> P < 0usize > ; }",
        ),
        // A relative length: the array is a required entry, reported (the cause is the length)
        // and written as it is.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a0: [&'x String; super::base::BLEN]) -> super::base::Bl<'x>;
                }
            ),
            vec![(
                Reason::UnconstrainedLifetime,
                "super :: base :: BLEN".to_string(),
            )],
            vec![bl],
            "trait Tr { fn m < 'x > (& self , a0 : [& 'x String ; super :: base :: BLEN]) -> P < 0usize > ; }",
        ),
        // Controls: a type of another crate in its place is written as it is, as before (F18);
        // another input keeps `'x` as written, so the array is an optional entry, as before.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(&self, a0: ::l::base::B1<&'x u8>) -> super::base::Bl<'x>;
                }
            ),
            vec![],
            vec![bl],
            "trait Tr { fn m < 'x > (& self , a0 : :: l :: base :: B1 < & 'x u8 >) -> P < 0usize > ; }",
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(
                        &self,
                        a0: [&'x String; ::l::base::BLEN],
                        a1: &'x u8,
                    ) -> super::base::Bl<'x>;
                }
            ),
            vec![],
            vec![bl, "[& 'x String ; :: l :: base :: BLEN]"],
            "trait Tr { fn m < 'x > (& self , a0 : P < 1usize > , a1 : & 'x u8 ,) -> P < 0usize > ; }",
        ),
        // A trait object of this crate behind `&'x` beside the array takes its lifetime from the
        // reference, which only it keeps then: it is the error, and the array stays an optional
        // entry, as beside a type of another crate.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(
                        &self,
                        a0: [&'x String; ::l::base::BLEN],
                        a1: &'x dyn Tr0,
                    ) -> super::base::Bl<'x>;
                }
            ),
            vec![(Reason::UnconstrainedLifetime, "Tr0".to_string())],
            vec![bl, "[& 'x String ; :: l :: base :: BLEN]"],
            "trait Tr { fn m < 'x > (& self , a0 : P < 1usize > , a1 : & 'x dyn Tr0 ,) -> P < 0usize > ; }",
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'x>(
                        &self,
                        a0: ::l::base::B1<&'x u8>,
                        a1: &'x dyn Tr0,
                    ) -> super::base::Bl<'x>;
                }
            ),
            vec![(Reason::UnconstrainedLifetime, "Tr0".to_string())],
            vec![bl, ":: l :: base :: B1 < & 'x u8 >"],
            "trait Tr { fn m < 'x > (& self , a0 : P < 1usize > , a1 : & 'x dyn Tr0 ,) -> P < 0usize > ; }",
        ),
    ];
    for (item, errors, entries, copy) in cases {
        let found = f63_leak(common::std_config(), &item);
        let entries: Vec<String> = entries.into_iter().map(String::from).collect();
        assert_eq!(found, (copy.to_string(), errors, entries), "{}", s(&item));
    }
}

// ── F112 ─────────────────────────────────────────────────────────────────────

/// F112 (fixed): a raw identifier was a name of its own, though Rust takes `r#T` for `T`.
///
/// Trigger: `struct S<r#T>(T, Rel<r#T>, Rel<T>)` gave two entries; `'r#a` was not `'a` (E0261);
/// `r#Option`, `r#u8`, `::r#std::..` were entries or errors; a body declaring `struct r#Rel` did
/// not hide the entry `Rel` (E0308).
/// Fix: every comparison (names, lifetimes, prelude, primitive and std names, type/context/cause
/// keys) takes the name without `r#`. What is written keeps its spelling: an entry has the first
/// one met. The serialized form is unchanged.
#[test]
fn f112_a_raw_identifier_is_its_name_without_r_hash() {
    // The entries with their generics, and the causes of the errors.
    let leak = |item: &str, rule: Rules| -> (Vec<(String, String)>, Vec<String>) {
        let item: Item = parse_str(item).unwrap();
        let mut leaker = Leaker::with_rule(rule);
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        let errors = common::syntax_texts(result.errors());
        (common::entries_with_generics(&result.recovered()), errors)
    };
    // An item, the rule, and the entries with their generics.
    type Case = (&'static str, Rules, Vec<(&'static str, &'static str)>);
    let cases: Vec<Case> = vec![
        // One entry, with the spelling met first.
        (
            "struct S<r#T>(T, Rel<r#T>, Rel<T>);",
            Rules::new(),
            vec![("Rel < r#T >", "< r#T >")],
        ),
        (
            "struct S<T>(Rel<T>, Rel<r#T>);",
            Rules::new(),
            vec![("Rel < T >", "< T >")],
        ),
        // A raw lifetime is the parameter of its name, and `'r#static` is `'static`.
        (
            "struct S<'r#a, T>(Rel<'r#a, T>, Rel<'a, T>, Rel<'r#static, T>);",
            Rules::new(),
            vec![
                ("Rel < 'r#a , T >", "< 'r#a , T >"),
                ("Rel < 'r#static , T >", "< T >"),
            ],
        ),
        (
            "struct S<'a, T>(&'r#a T, Rel<'a, T>);",
            Rules::new(),
            vec![("Rel < 'a , T >", "< 'a , T >")],
        ),
        // `?r#Sized` is `?Sized`, and the rules allow `r#Sized`, `r#Option`, `r#u8` and the
        // const type `r#usize` as they allow the names.
        (
            "struct S<T: ?r#Sized, U: r#Sized, const N: r#usize>(Box<T>, r#Option<U>, r#u8, Rel<T, N>);",
            common::std_config(),
            vec![("Rel < T , N >", "< T : ? r#Sized , const N : r#usize >")],
        ),
        // `::r#core` is `::core`, which is no entry, and `std_crates()` allows `::r#std`.
        (
            "struct S<T>(::r#core::marker::PhantomData<T>, ::r#std::vec::Vec<T>);",
            Rules::new().std_crates(),
            vec![],
        ),
        // Else `::r#std` is an optional entry, the one of `::std`.
        (
            "struct S<T>(::r#std::vec::Vec<T>, ::std::vec::Vec<T>);",
            Rules::new(),
            vec![(":: r#std :: vec :: Vec < T >", "< T >")],
        ),
        // A control: a keyword of a later edition is a name like any other, written raw.
        (
            "struct S<r#async>(r#try<r#async>, Rel<r#async>);",
            Rules::new(),
            vec![
                ("Rel < r#async >", "< r#async >"),
                ("r#try < r#async >", "< r#async >"),
            ],
        ),
    ];
    for (item, rule, entries) in cases {
        let entries: Vec<(String, String)> = entries
            .into_iter()
            .map(|(ty, generics)| (ty.to_string(), generics.to_string()))
            .collect();
        assert_eq!(leak(item, rule), (entries, Vec::new()), "{}", item);
    }
}

/// F112: the copy finds the entry whatever the spelling, also read back from tokens, keeps the raw
/// identifiers it writes, and a local of a body hides the entry of its name.
#[test]
fn f112_the_copy_takes_a_raw_identifier_for_its_name() {
    let copy = |item: &str, copied: &str| -> (String, String) {
        let item: Item = parse_str(item).unwrap();
        let mut leaker = Leaker::with_rule(common::std_config());
        leaker.check_values = true;
        leaker.check_bodies = true;
        let context = common::intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer().recovered();
        let read_back: Referrer = parse2(quote!(#referrer)).unwrap();
        let written = |referrer: &Referrer| {
            let mut copy: Item = parse_str(copied).unwrap();
            common::visitor(referrer, context, common::placeholder).visit_item_mut(&mut copy);
            s(&copy)
        };
        assert_eq!(written(&referrer), written(&read_back), "{}", copied);
        (written(&referrer), quote!(#referrer).to_string())
    };
    let cases: Vec<(&str, &str, &str)> = vec![
        (
            "struct S<r#T>(T, Rel<r#T>, Rel<T>);",
            "struct S<r#T>(T, Rel<r#T>, Rel<T>);",
            "struct S < r#T > (T , P < 0usize > , P < 0usize >) ;",
        ),
        // The copy spells the parameter otherwise.
        (
            "struct S<r#T>(Rel<r#T>);",
            "struct S<T>(Rel<T>);",
            "struct S < T > (P < 0usize >) ;",
        ),
        (
            "struct S<'r#a>(Rel<'a>);",
            "struct S<'a>(Rel<'r#a>);",
            "struct S < 'a > (P < 0usize >) ;",
        ),
        // The struct that the body declares is the type of `_y`: `P<0usize>` would be E0308.
        (
            "impl S { pub fn f(_x: Rel) { struct r#Rel; let _y: Rel = r#Rel; } }",
            "impl S { pub fn f(_x: Rel) { struct r#Rel; let _y: Rel = r#Rel; } }",
            "impl S { pub fn f (_x : P < 0usize >) { struct r#Rel ; let _y : Rel = r#Rel ; } }",
        ),
    ];
    let mut serialized = vec![];
    for (item, copied, expected) in cases {
        let (written, tokens) = copy(item, copied);
        assert_eq!(written, expected, "{}", item);
        serialized.push(tokens);
    }
    // The serialized form keeps the spelling.
    assert!(serialized[0].ends_with("2 < r#T > ; (Rel < r#T >) declared < r#T > ; ()"));
}

/// F112: a raw lifetime of a method is its parameter, also in macro tokens (it panicked before:
/// `"'r#a" is not a valid lifetime name`).
#[test]
fn f112_a_raw_lifetime_of_a_method_is_its_parameter() {
    let leak = |item: &str| -> (Vec<Reason>, Vec<String>) {
        let item: ItemTrait = parse_str(item).unwrap();
        let mut leaker = Leaker::with_rule(common::std_config());
        leaker.intern_trait(&item);
        let result = leaker.into_referrer();
        let reasons = result.errors().iter().map(|error| error.reason).collect();
        (reasons, common::type_texts(&result.recovered()))
    };
    let unconstrained = vec![Reason::UnconstrainedLifetime];
    assert_eq!(
        leak("trait Tr { fn f<'r#a>(&self, x: Rel<'r#a>) -> m!('r#a); }"),
        (unconstrained.clone(), vec!["m ! ('r#a)".to_string()])
    );
    assert_eq!(
        leak("trait Tr { fn f<'r#a>(&self, x: Rel<'a>) -> &'r#a u8; }"),
        (unconstrained, Vec::new())
    );
}

/// F112: the impls and the assertions write the names as the item does, each primitive name once.
#[test]
fn f112_the_impls_and_the_assertions_keep_the_spelling() {
    let item: ItemStruct = parse_quote!(
        struct S<r#async>(r#try<r#async>, u8, r#u8);
    );
    let mut leaker = Leaker::with_rule(common::std_config());
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer();
    let assertions = referrer.assertions().to_string();
    assert_eq!(
        assertions
            .matches("fn __type_leak_assert_u8_is_primitive")
            .count(),
        1,
        "{}",
        assertions
    );
    let impls = common::impls(&referrer, &common::projection(repeater(), 7));
    let written: Vec<String> = impls.iter().map(|r| s(&r.ty)).collect();
    assert_eq!(written, ["r#try < r#async >"]);
    // The entry needs no `Self`: its impl is for `()` and declares only the generic.
    assert_eq!(s(&impls[0].generics), "< r#async >");
    assert_eq!(s(&impls[0].self_ty), "()");
}

/// F112: `complete_args()` writes the argument of `r#T` for `T` too.
#[test]
fn f112_the_arguments_of_a_site_replace_a_raw_name_and_its_plain_one() {
    let item: ItemTrait = parse_quote! {
        trait Tr<r#T, 'r> { fn f(&'r self, a: Rel<r#T>, b: Option<T>) -> &'r T; }
    };
    let mut leaker = Leaker::with_rule(common::std_config());
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer().recovered();
    let given = arguments(&["'static", "u8"]);
    let projection = common::projection(repeater(), 1);
    let mut substitute = referrer
        .complete_args(context, &given, &projection)
        .unwrap();
    let mut method: ImplItemFn = parse_quote! {
        fn f(&'r self, a: Rel<r#T>, b: Option<T>) -> &'r r#T { todo!() }
    };
    substitute.visit_impl_item_fn_mut(&mut method);
    assert_eq!(
        s(&method.sig),
        "fn f (& 'static self , a : Rel < u8 > , b : Option < u8 >) -> & 'static u8"
    );
}

// ── F113 ─────────────────────────────────────────────────────────────────────

/// F113 (fixed): the path of a `use` in a block in a type was not read.
///
/// Trigger: `struct S<T>([rel::Rel<T>; { use rel::N; 3 }])`: the entry was `rel::Rel<T>` alone, and
/// the copy wrote `use rel::N;`, which does not resolve there (E0432), with no error. Same in a
/// const argument, a parameter's default, and the value or body of an item there (F101).
/// Fix: the walk reads the root of each path of a `use` as an expression path of unknown kind
/// (`rel` of `rel::N`): a name that a block around declares is local, but not through the `use`'s
/// own names; an absolute or allowed root is written as it is; else the type is leaked whole
/// (outside a type: `NotAType`). The names a `use` brings are local; a glob brings none.
#[test]
fn f113_the_root_of_a_use_in_a_block_in_a_type_is_read() {
    // An error: its reason, its syntax and its assumptions.
    type Reported = (Reason, String, Vec<Assumption>);
    let found = |check_values: bool, crate_paths: bool, item: &Item| {
        let rule = Rules::new().external_crates().primitive().prelude();
        let rule = if crate_paths {
            rule.crate_paths()
        } else {
            rule
        };
        let mut leaker = Leaker::with_rule(rule);
        leaker.check_values = check_values;
        let context = common::intern_item(&mut leaker, item);
        let result = leaker.into_referrer();
        let errors: Vec<Reported> = (result.errors().iter())
            .map(|error| (error.reason, s(&error.syntax), error.assumptions.clone()))
            .collect();
        let referrer = result.recovered();
        let copy = s(&copied(&referrer, context, item.clone())).replace(' ', "");
        (errors, entries_text(&referrer), copy)
    };
    // Where the block is: the type that holds it with an element, and the item with that type.
    type Position = (&'static str, fn(&Type, &Block) -> Type, fn(&Type) -> Item);
    let positions: Vec<Position> = vec![
        (
            "an array length",
            |element, block| parse_quote!([#element; #block]),
            |ty| parse_quote!(struct S<T>(#ty);),
        ),
        (
            "a const argument",
            |element, block| parse_quote!(::p::W<#element, #block>),
            |ty| parse_quote!(struct S<T>(#ty);),
        ),
        (
            "the default of a parameter",
            |element, block| parse_quote!([#element; #block]),
            |ty| parse_quote!(struct S<T, U = #ty>(T, U);),
        ),
    ];
    // The blocks, whether `crate` is allowed, and whether the type that holds the block is the
    // entry (else `rel::Rel<T>` alone is, and the copy writes the block as it is).
    let blocks: Vec<(&str, Block, bool, bool)> = vec![
        (
            "the name it brings is used",
            parse_quote!({
                use rel::N;
                N
            }),
            false,
            true,
        ),
        (
            "the name it brings is not used",
            parse_quote!({
                use rel::N;
                3
            }),
            false,
            true,
        ),
        (
            "a group",
            parse_quote!({
                use rel::{M, N};
                3
            }),
            false,
            true,
        ),
        (
            "a glob",
            parse_quote!({
                use rel::*;
                3
            }),
            false,
            true,
        ),
        (
            "the root is the name it brings",
            parse_quote!({
                use rel::{self};
                rel::N
            }),
            false,
            true,
        ),
        (
            "a block is no module of `self`",
            parse_quote!({
                mod m {
                    pub const X: usize = 1;
                }
                use self::m::X;
                X
            }),
            false,
            true,
        ),
        (
            "`crate` not allowed",
            parse_quote!({
                use crate::rel::N;
                N
            }),
            false,
            true,
        ),
        (
            "in the body of a function of the block",
            parse_quote!({
                fn f() -> usize {
                    use rel::N;
                    N
                }
                f()
            }),
            false,
            true,
        ),
        (
            "in the value of a const of the block",
            parse_quote!({
                const C: usize = {
                    use rel::N;
                    3
                };
                C
            }),
            false,
            true,
        ),
        (
            "in a module of the block",
            parse_quote!({
                mod m {
                    use rel::N;
                    pub const X: usize = N;
                }
                m::X
            }),
            false,
            true,
        ),
        (
            "left unparsed by `syn`",
            parse_quote!({
                use {::abs::M, rel::N};
                3
            }),
            false,
            true,
        ),
        (
            "a relative path in a `let` (control)",
            parse_quote!({
                let _x = rel::N;
                3
            }),
            false,
            true,
        ),
        (
            "a module of the block",
            parse_quote!({
                mod m {
                    pub const X: usize = 1;
                }
                use m::X;
                X
            }),
            false,
            false,
        ),
        (
            "through another `use` of the block",
            parse_quote!({
                mod m {
                    pub mod n {
                        pub const X: usize = 1;
                    }
                }
                use m::n;
                use n::X;
                X
            }),
            false,
            false,
        ),
        (
            "an allowed absolute path",
            parse_quote!({
                use ::abs::N;
                N
            }),
            false,
            false,
        ),
        (
            "`crate` allowed",
            parse_quote!({
                use crate::rel::N;
                N
            }),
            true,
            false,
        ),
    ];
    let element: Type = parse_quote!(rel::Rel<T>);
    let placeholder: Type = parse_quote!(P<0usize>);
    for check_values in [false, true] {
        for (position, holder, item_of) in &positions {
            for (name, block, crate_paths, whole) in &blocks {
                let ty = holder(&element, block);
                let (entry, copy) = if *whole {
                    (ty.clone(), item_of(&placeholder))
                } else {
                    (element.clone(), item_of(&holder(&placeholder, block)))
                };
                assert_eq!(
                    found(check_values, *crate_paths, &item_of(&ty)),
                    (
                        vec![],
                        vec![s(&entry).replace(' ', "")],
                        s(&copy).replace(' ', "")
                    ),
                    "{} in {}, check_values {}",
                    name,
                    position,
                    check_values
                );
            }
        }
    }
    // Where the type cannot be leaked whole (a closure), the root is the error, once for the
    // `use`, and the names it brings are local. Outside a type, in a const argument of a bound, the
    // same.
    let rel = || vec![Assumption::Resolves(parse_quote!(rel))];
    let unparsed = || "use { :: abs :: M , rel :: N } ;".to_string();
    // The `use` that `syn` leaves unparsed is written as written.
    let same = || vec![Assumption::SameTokens(parse_str(&unparsed()).unwrap())];
    let errors: Vec<(&str, Vec<Reported>)> = vec![
        (
            "struct S<T>([rel::Rel<T>; { use rel::{M, N}; let _c = || 1; M + N }]);",
            vec![(Reason::Unreadable, "rel".to_string(), rel())],
        ),
        (
            "struct S<T>([rel::Rel<T>; { use {::abs::M, rel::N}; let _c = || 1; 3 }]);",
            vec![(Reason::Unreadable, unparsed(), same())],
        ),
        (
            "struct S<T>([rel::Rel<T>; { use ::abs::N; let _c = || 1; N }]);",
            vec![],
        ),
        (
            "struct S<T: ::p::Tr<{ use rel::N; N }>>(rel::Rel<T>);",
            vec![(Reason::NotAType, "rel".to_string(), rel())],
        ),
        (
            "struct S<T: ::p::Tr<{ use {::abs::M, rel::N}; 3 }>>(rel::Rel<T>);",
            vec![(Reason::Unreadable, unparsed(), same())],
        ),
        (
            "struct S<T: ::p::Tr<{ use ::abs::N; N }>>(rel::Rel<T>);",
            vec![],
        ),
    ];
    for check_values in [false, true] {
        for (item, expected) in &errors {
            let item: Item = parse_str(item).unwrap();
            let (errors, entries, _) = found(check_values, false, &item);
            assert_eq!(
                (errors, entries),
                (expected.clone(), vec!["rel::Rel<T>".to_string()]),
                "{}, check_values {}",
                s(&item),
                check_values
            );
        }
    }
}

// ── F114 ─────────────────────────────────────────────────────────────────────

/// F114 (fixed): in a value, the root of a `use` that the same `use` brings was taken for a local.
///
/// Trigger: `const C: usize = { use rel::{self}; rel::N };` with `check_values`, and `use
/// rel::rel;` (also a body with `check_bodies`): no error, and the copy wrote the import as is
/// (E0432).
/// Fix: both walks (F113's too) read a `use`'s roots with the names that it brings hidden, as rustc
/// resolves `rel` of `use rel::rel;` outside the `use`.
#[test]
fn f114_the_root_of_a_use_in_a_value_is_no_name_that_the_use_brings() {
    // An error: its reason, its syntax and its assumptions.
    type Reported = (Reason, String, Vec<Assumption>);
    let found = |check_values: bool, check_bodies: bool, item: &str| -> Vec<Reported> {
        let item: Item = parse_str(item).unwrap();
        let mut leaker = Leaker::with_rule(Rules::new().external_crates().primitive().prelude());
        leaker.check_values = check_values;
        leaker.check_bodies = check_bodies;
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        (result.errors().iter())
            .map(|error| (error.reason, s(&error.syntax), error.assumptions.clone()))
            .collect()
    };
    let rel: Vec<Reported> = vec![(
        Reason::NotAType,
        "rel".to_string(),
        vec![Assumption::Resolves(parse_quote!(rel))],
    )];
    // The blocks, and whether the root `rel` is a relative path.
    let blocks: Vec<(&str, &str, bool)> = vec![
        ("`self` in a group", "{ use rel::{self}; rel::N }", true),
        ("the name of the root", "{ use rel::rel; rel::N }", true),
        (
            "`self` renamed as the root",
            "{ use rel::{self as rel}; rel::N }",
            true,
        ),
        ("another name (control)", "{ use rel::N; N }", true),
        (
            "a module of a block around",
            "{ mod rel { pub mod rel { pub const N: usize = 3; } } { use rel::rel; rel::N } }",
            false,
        ),
        ("an absolute root", "{ use ::rel::{self}; rel::N }", false),
    ];
    // Where the block is: a value that `check_values` reads, a body that `check_bodies` reads.
    type Position = (&'static str, fn(&str) -> String, bool, bool);
    let positions: Vec<Position> = vec![
        (
            "the value of a const",
            |block| format!("trait Tr {{ const C: usize = {}; }}", block),
            true,
            false,
        ),
        (
            "the body of a method",
            |block| format!("trait Tr {{ fn f(&self) -> usize {} }}", block),
            false,
            true,
        ),
    ];
    for (position, item_of, check_values, check_bodies) in &positions {
        for (name, block, relative) in &blocks {
            let item = item_of(block);
            let expected = if *relative { rel.clone() } else { vec![] };
            assert_eq!(
                found(*check_values, *check_bodies, &item),
                expected,
                "{} in {}",
                name,
                position
            );
            // Unread, the value or body has no error.
            assert_eq!(
                found(false, false, &item),
                vec![],
                "{} in {}",
                name,
                position
            );
        }
    }
}

// ── F115 ─────────────────────────────────────────────────────────────────────

/// F115 (fixed): a relative macro in a const argument of a bound was written as it is.
///
/// Trigger: `struct S<T: ::p::Tr<{ m!() }>>(T)` (also a where clause, a supertrait, an impl's
/// trait): "cannot find macro `m`" in the Referrer's crate, with no error, where a relative path
/// there (`{ rel::N }`) is `NotAType`.
/// Fix: a relative macro there is `NotAType`. An absolute or allowed one is written as is; a macro
/// declared in the argument's own block counts as relative.
#[test]
fn f115_a_relative_macro_in_a_const_argument_of_a_bound_is_an_error() {
    // An error: its reason, its syntax, its assumptions, its headline, its notes and its help.
    type Reported = (
        Reason,
        String,
        Vec<Assumption>,
        String,
        Vec<String>,
        Option<String>,
    );
    let found = |check_values: bool, item: &str| -> Vec<Reported> {
        let item: Item = parse_str(item).unwrap();
        let rule = Rules::new()
            .external_crates()
            .std_crates()
            .primitive()
            .prelude();
        let mut leaker = Leaker::with_rule(rule);
        leaker.check_values = check_values;
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        let errors = (result.errors().iter())
            .map(|error| {
                (
                    error.reason,
                    s(&error.syntax),
                    error.assumptions.clone(),
                    error.message.clone(),
                    error.notes.iter().map(|(_, note)| note.clone()).collect(),
                    error.help.as_ref().map(|(_, help)| help.clone()),
                )
            })
            .collect();
        // Nothing is leaked: the copy writes the argument as it is.
        assert_eq!(entries_text(&result.recovered()), Vec::<String>::new());
        errors
    };
    // The error of the macro `mac` in a value, without its note.
    let in_value = |mac: &str| -> Vec<Reported> {
        let mut errors = found(false, &format!("enum E {{ B = {} }}", mac));
        for error in &mut errors {
            error.4.clear();
        }
        errors
    };
    let shapes = [
        "struct S<T: ::p::Tr<{ MAC }>>(T);",
        "struct S<T>(T) where T: ::p::Tr<{ MAC }>;",
        "trait Tr: ::p::Tr<{ MAC }> {}",
        "impl ::p::Tr<{ MAC }> for ::p::X {}",
        "struct S<T: ::p::Tr<{ let x = MAC; x }>>(T);",
        "struct S<T: ::p::Tr<N = { MAC }>>(T);",
    ];
    // The macros, and whether each is relative.
    let macros = [
        ("m!()", true),
        ("rel::m!()", true),
        ("line!()", true),
        ("::m::m!()", false),
        ("std::line!()", false),
    ];
    for check_values in [false, true] {
        for shape in &shapes {
            for (mac, relative) in &macros {
                let item = shape.replace("MAC", mac);
                let expected = if *relative { in_value(mac) } else { vec![] };
                assert_eq!(
                    found(check_values, &item),
                    expected,
                    "{}, check_values {}",
                    item,
                    check_values
                );
            }
        }
        // The texts are those of a relative macro in a value.
        let m = |name: &str| Assumption::Resolves(parse_str(name).unwrap());
        assert_eq!(
            found(check_values, "struct S<T: ::p::Tr<{ m!() }>>(T);"),
            vec![(
                Reason::NotAType,
                "m !".to_string(),
                vec![m("m")],
                "`m!` is a macro, and a Repeater carries types only".to_string(),
                vec![],
                Some(
                    "write `m!` with an absolute path (`::other::m!` for another crate)"
                        .to_string()
                ),
            )]
        );
        assert_eq!(
            found(check_values, "struct S<T: ::p::Tr<{ line!() }>>(T);")[0].5,
            Some("use `::core::line!` instead of `line!`".to_string())
        );
        // No error: a `macro_rules!` declares a macro, and a value outside a const argument is
        // not one of a bound.
        for item in [
            "struct S<T: ::p::Tr<{ macro_rules! m { () => { 3 }; } 3 }>>(T);",
            "#[doc = include_str!(\"x\")] struct S<T>(T);",
        ] {
            assert_eq!(found(check_values, item), vec![], "{}", item);
        }
    }
}

/// Blocks of built-in attributes and of the derives that `prelude()` allows (F116, F120).
/// `CLOSURE` marks where F116 writes a closure or nothing.
const BUILTIN_BLOCKS: [(&str, &str); 5] = [
    (
        "lint levels",
        "{ CLOSURE #[allow(dead_code)] const C: usize = 1; #[warn(unused)] let x = 1;
         #[deny(unused)] let _y = x; #[forbid(unused)] #[expect(unused)] let _z = 2; 3 }",
    ),
    (
        "`cfg`, `doc` and the tools",
        "{ CLOSURE #[cfg(all())] #[doc = \"x\"] #[doc(hidden)] #[rustfmt::skip]
         #[clippy::msrv = \"1.56\"] const C: usize = 1; 3 }",
    ),
    (
        "on a function",
        "{ CLOSURE #[inline] #[cold] #[must_use] #[track_caller] #[deprecated(note = \"x\")]
         fn f() -> usize { 3 } f() }",
    ),
    (
        "on a struct, its field, and the derives that `prelude()` allows",
        "{ CLOSURE #[repr(C)] #[non_exhaustive]
         #[derive(Clone, Copy, Default, Eq, Ord, PartialEq, PartialOrd, ::core::fmt::Debug)]
         struct Z(#[allow(unused)] u8); 3 }",
    ),
    (
        "a `cfg_attr` of built-in attributes",
        "{ CLOSURE #[cfg_attr(all(), allow(unused), derive(Clone), cfg_attr(unix, inline))]
         struct Z; 3 }",
    ),
];

/// Blocks with a custom attribute or derive, and the path that is read (F120).
const CUSTOM_BLOCKS: [(&str, &str, &str); 5] = [
    (
        "a custom derive",
        "{ #[derive(MyDerive)] struct Z; 3 }",
        "MyDerive",
    ),
    (
        "a custom attribute on a nested function",
        "{ #[my_attr] fn f() {} 3 }",
        "my_attr",
    ),
    (
        "a custom attribute in a `cfg_attr`",
        "{ #[cfg_attr(test, allow(unused), my_attr)] struct Z; 3 }",
        "my_attr",
    ),
    (
        "a custom attribute on a statement",
        "{ #[my_attr] let x = 3; x }",
        "my_attr",
    ),
    (
        "a `derive` whose arguments do not parse",
        "{ #[derive(Clone +)] struct Z; 3 }",
        "derive",
    ),
];

/// The derives of the prelude, with the absolute path of the trait each takes (F120).
/// `Rules::prelude()` allows all but `Debug` and `Hash`.
const PRELUDE_DERIVES: [(&str, &str); 9] = [
    ("Clone", "::core::clone::Clone"),
    ("Copy", "::core::marker::Copy"),
    ("Debug", "::core::fmt::Debug"),
    ("Default", "::core::default::Default"),
    ("Eq", "::core::cmp::Eq"),
    ("Hash", "::core::hash::Hash"),
    ("Ord", "::core::cmp::Ord"),
    ("PartialEq", "::core::cmp::PartialEq"),
    ("PartialOrd", "::core::cmp::PartialOrd"),
];

// ── F116 ─────────────────────────────────────────────────────────────────────

/// F116 (fixed): the path of a built-in attribute in a block in a type was read as a relative path.
///
/// Trigger: `struct S<T>([Rel<T>; { #[allow(dead_code)] const C: usize = 1; 3 }])` leaked the whole
/// array, where `Rel<T>` alone is the entry; beside a closure it was `NotAType` at `allow`.
/// Fix: in an expression of a type, a built-in attribute's path (`allow`, `cfg`, `doc`, `repr`,
/// `rustfmt::skip`, `clippy::..`) is not read; a `derive`'s paths and a `cfg_attr`'s non-built-in
/// attributes are. Any other attribute (`#[my_attr]`, `#[derive(MyDerive)]`) is read as before, so
/// the type is leaked whole.
#[test]
fn f116_a_builtin_attribute_in_a_block_in_a_type_is_not_read() {
    let found = |check_values: bool, block: &str| {
        let block: Block = parse_str(block).unwrap();
        let item: Item = parse_quote!(struct S<T>([Rel<T>; #block]););
        let rule = Rules::new().crate_paths().external_crates();
        leaked_copy(rule.primitive().prelude(), check_values, &item)
    };
    // `CLOSURE` is nothing, or a closure that keeps the array from being leaked whole.
    let builtin = BUILTIN_BLOCKS.iter().copied().chain([(
        "on a match arm and a closure parameter",
        "{ CLOSURE let _f = |#[allow(unused)] a: u8| a;
             match 3 { #[allow(unused)] n => n } }",
    )]);
    // The other attributes, and the path that is read.
    let other: Vec<(&str, &str, &str)> = vec![
        (
            "a custom attribute",
            "{ CLOSURE #[my_attr] const C: usize = 1; 3 }",
            "my_attr",
        ),
        (
            "an attribute of another tool",
            "{ CLOSURE #[my_tool::skip] const C: usize = 1; 3 }",
            "my_tool :: skip",
        ),
        (
            "a custom derive beside one of the prelude",
            "{ CLOSURE #[derive(Clone, MyDerive)] struct Z; 3 }",
            "MyDerive",
        ),
        (
            "a custom attribute in a `cfg_attr`",
            "{ CLOSURE #[cfg_attr(all(), allow(unused), my_attr)] struct Z; 3 }",
            "my_attr",
        ),
        (
            "a custom derive in a `cfg_attr`",
            "{ CLOSURE #[cfg_attr(all(), derive(Clone, MyDerive))] struct Z; 3 }",
            "MyDerive",
        ),
        (
            "a `derive` that does not parse",
            "{ CLOSURE #[derive(Clone +)] struct Z; 3 }",
            "derive",
        ),
    ];
    let placeholder: Type = parse_quote!(P<0usize>);
    let with_closure = |block: &str| block.replace("CLOSURE", "let _c = || 1;");
    let without_closure = |block: &str| block.replace("CLOSURE", "");
    for check_values in [false, true] {
        for (name, block) in builtin.clone() {
            for block in [with_closure(block), without_closure(block)] {
                let length: Block = parse_str(&block).unwrap();
                let copy: Item = parse_quote!(struct S<T>([#placeholder; #length]););
                assert_eq!(
                    found(check_values, &block),
                    (
                        vec![],
                        vec!["Rel<T>".to_string()],
                        s(&copy).replace(' ', "")
                    ),
                    "{}: {}, check_values {}",
                    name,
                    block,
                    check_values
                );
            }
        }
        for (name, block, path) in &other {
            // Leaked whole.
            let whole = without_closure(block);
            let length: Block = parse_str(&whole).unwrap();
            let array: Type = parse_quote!([Rel<T>; #length]);
            assert_eq!(
                found(check_values, &whole),
                (
                    vec![],
                    vec![s(&array).replace(' ', "")],
                    "structS<T>(P<0usize>);".to_string()
                ),
                "{}: {}, check_values {}",
                name,
                whole,
                check_values
            );
            // Beside a closure, the error of the path, for the closure.
            let beside = with_closure(block);
            let (errors, entries, _) = found(check_values, &beside);
            assert_eq!(
                (errors, entries),
                (
                    vec![(Reason::Unreadable, path.to_string())],
                    vec!["Rel<T>".to_string()]
                ),
                "{}: {}, check_values {}",
                name,
                beside,
                check_values
            );
        }
    }
}

// ── F120 ─────────────────────────────────────────────────────────────────────

/// F120 (fixed): attributes in a block that a copy writes as it is were read in part only.
///
/// Trigger: (1) `struct S<T>([Rel<T>; { let _c = || 1; #[derive(Debug)] struct Z; 3 }])`: F116
/// skipped the prelude's derives. (2) `const C: usize = { #[derive(MyDerive)] struct Z; 3 };` and
/// `fn m(&self) -> usize { #[my_attr] fn f() {} 3 }` with `check_values`/`check_bodies`: the walk
/// of a value skipped attributes. (3) `T: Tr<{ #[my_attr] fn f() {} 3 }>`: no walk read a bound's
/// const argument's attributes.
/// Fix: (1) every path a `derive` names is asked of the rule: `Rules::prelude()` allows `Clone`,
/// `Copy`, `Default`, `Eq`, `Ord`, `PartialEq`, `PartialOrd`; `Debug` and `Hash` need a custom rule
/// or the trait's path. (2) The walk of a value reads attributes as the walk of a type does. (3)
/// Read in a bound's const argument too, where a relative path is an error (F115).
#[test]
fn f120_a_derive_of_the_prelude_is_read_like_any_other_name() {
    let found = |prelude: bool, block: &str| {
        let block: Block = parse_str(block).unwrap();
        let item: Item = parse_quote!(struct S<T>([Rel<T>; #block]););
        let rules = Rules::new().crate_paths().external_crates().primitive();
        let rules = if prelude { rules.prelude() } else { rules };
        let mut leaker = Leaker::with_rule(rules);
        let context = common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        let errors: Vec<(Reason, String, String)> = (result.errors().iter())
            .map(|error| {
                (
                    error.reason,
                    s(&error.syntax),
                    error.help_text().unwrap_or("").to_string(),
                )
            })
            .collect();
        let referrer = result.recovered();
        let copy = s(&copied(&referrer, context, item)).replace(' ', "");
        (errors, entries_text(&referrer), copy)
    };
    // `crate_paths()` vouches for `crate::MyDerive`.
    let custom = "write `MyDerive` with an absolute path (`crate::MyDerive` for this crate, \
                  `::other::MyDerive` for another crate)";
    let names: Vec<(&str, String)> = (PRELUDE_DERIVES.iter())
        .map(|(name, absolute)| (*name, format!("use `{}` instead of `{}`", absolute, name)))
        .chain(Some(("MyDerive", custom.to_string())))
        .collect();
    for prelude in [false, true] {
        for (name, help) in &names {
            let read = !prelude || ["Debug", "Hash", "MyDerive"].contains(name);
            // Beside a closure, which keeps the array from being leaked whole: the error, or none.
            let block = format!("{{ let _c = || 1; #[derive({})] struct Z; 3 }}", name);
            let (errors, entries, _) = found(prelude, &block);
            let expected = if read {
                vec![(Reason::Unreadable, name.to_string(), help.clone())]
            } else {
                vec![]
            };
            assert_eq!(
                (errors, entries),
                (expected, vec!["Rel<T>".to_string()]),
                "{}, prelude {}",
                block,
                prelude
            );
            // Else the array is leaked whole when the name is read: it is the entry.
            let block = format!("{{ #[derive({})] struct Z; 3 }}", name);
            let (errors, entries, copy) = found(prelude, &block);
            let length: Block = parse_str(&block).unwrap();
            let array: Type = parse_quote!([Rel<T>; #length]);
            let expected = if read {
                (s(&array).replace(' ', ""), "structS<T>(P<0usize>);")
            } else {
                (
                    "Rel<T>".to_string(),
                    "structS<T>([P<0usize>;{#[derive(NAME)]structZ;3}]);",
                )
            };
            let expected_copy = expected.1.replace("NAME", name);
            assert_eq!(
                (errors, entries, copy),
                (vec![], vec![expected.0], expected_copy),
                "{}, prelude {}",
                block,
                prelude
            );
        }
    }
    // Several derives are one error, at the first name that is read, with its help; the paths of
    // the error are all the names that are read.
    let block: Block = parse_quote!({
        let _c = || 1;
        #[derive(Clone, Debug, MyDerive)]
        struct Z;
        3
    });
    let item: Item = parse_quote!(struct S<T>([Rel<T>; #block]););
    for (prelude, cause, help, paths) in [
        (
            false,
            "Clone",
            "use `::core::clone::Clone` instead of `Clone`",
            "Clone Debug MyDerive",
        ),
        (
            true,
            "Debug",
            "use `::core::fmt::Debug` instead of `Debug`",
            "Debug MyDerive",
        ),
    ] {
        let rules = Rules::new().crate_paths().external_crates().primitive();
        let rules = if prelude { rules.prelude() } else { rules };
        let mut leaker = Leaker::with_rule(rules);
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        assert_eq!(result.errors().len(), 1, "prelude {}", prelude);
        let error = &result.errors()[0];
        assert_eq!(
            (
                s(&error.syntax),
                error.help_text(),
                (error.assumptions.iter().map(s).collect::<Vec<_>>()).join(" ")
            ),
            (cause.to_string(), Some(help), paths.to_string()),
            "prelude {}",
            prelude
        );
    }
    // The absolute path that the help gives is no error: the derives of the prelude by the path of
    // their traits.
    let block = format!(
        "{{ let _c = || 1; #[derive({})] struct Z; 3 }}",
        (PRELUDE_DERIVES.iter())
            .map(|(_, absolute)| *absolute)
            .collect::<Vec<_>>()
            .join(", ")
    );
    for prelude in [false, true] {
        let (errors, entries, _) = found(prelude, &block);
        assert_eq!(
            (errors, entries),
            (vec![], vec!["Rel<T>".to_string()]),
            "prelude {}",
            prelude
        );
    }
    // `default`, the helper attribute of the `Default` derive, is built in: only the derive is read,
    // so `prelude()` allows the block, and the array stays out of the entries.
    let block = "{ let _c = || 1; #[derive(Default)] enum Z { #[default] A } 3 }";
    let (errors, entries, _) = found(true, block);
    assert_eq!((errors, entries), (vec![], vec!["Rel<T>".to_string()]));
    // Else the one error is the one of the derive.
    let (errors, _, _) = found(false, block);
    assert_eq!(
        errors,
        vec![(
            Reason::Unreadable,
            "Default".to_string(),
            "use `::core::default::Default` instead of `Default`".to_string()
        )]
    );
    // Only the name of a derive has this help: `Debug` as a trait is as it was.
    let item: Item = parse_quote!(
        struct S<T: Debug>(T);
    );
    let mut leaker = Leaker::with_rule(Rules::new().prelude());
    common::intern_item(&mut leaker, &item);
    let result = leaker.into_referrer();
    assert_eq!(
        (result.errors().iter())
            .map(|error| (error.message.as_str(), error.help_text().unwrap_or("")))
            .collect::<Vec<_>>(),
        [(
            "`Debug` is a trait path, and a Repeater carries types only",
            "write `Debug` with an absolute path (`::other::Debug` for another crate)"
        )]
    );
}

/// F120: the attributes in a value and in a body (part 2).
#[test]
fn f120_the_attributes_in_a_value_and_in_a_body_are_read() {
    // The errors of `item`: the reason, the path and the help of each.
    let found = |values: bool, bodies: bool, prelude: bool, item: &Item| {
        let rules = Rules::new().crate_paths().external_crates().primitive();
        let rules = if prelude { rules.prelude() } else { rules };
        let mut leaker = Leaker::with_rule(rules);
        leaker.check_values = values;
        leaker.check_bodies = bodies;
        common::intern_item(&mut leaker, item);
        let result = leaker.into_referrer();
        (result.errors().iter())
            .map(|error| {
                (
                    error.reason,
                    s(&error.syntax),
                    error.help_text().unwrap_or("").to_string(),
                )
            })
            .collect::<Vec<_>>()
    };
    let value = |block: &str| -> Item {
        let block: Block = parse_str(block).unwrap();
        parse_quote!(impl<T> S<T> { const C: usize = #block; })
    };
    let body = |block: &str| -> Item {
        let block: Block = parse_str(block).unwrap();
        parse_quote!(impl<T> S<T> { fn m(&self) -> usize #block })
    };
    let relative = |path: &str| {
        (
            Reason::NotAType,
            path.to_string(),
            common::absolute_help(&path.replace(' ', ""), true),
        )
    };
    // Each block with the errors that it has under `prelude()`.
    let custom: Vec<_> = (CUSTOM_BLOCKS.iter())
        .map(|(name, block, path)| (*name, *block, vec![relative(path)]))
        .chain(vec![
            (
                "a custom attribute on a field",
                "{ struct Z(#[my_attr] u8); 3 }",
                vec![relative("my_attr")],
            ),
            (
                "a custom derive in a `cfg_attr`, beside one of the prelude",
                "{ #[cfg_attr(test, derive(Clone, MyDerive))] struct Z; 3 }",
                vec![relative("MyDerive")],
            ),
            (
                "a custom attribute on an expression",
                "{ #[my_attr] { 3 } }",
                vec![relative("my_attr")],
            ),
            (
                "a custom attribute on a match arm",
                "{ match 3 { #[my_attr] n => n } }",
                vec![relative("my_attr")],
            ),
            (
                "a custom attribute on a closure parameter",
                "{ let f = |#[my_attr] a: usize| a; f(3) }",
                vec![relative("my_attr")],
            ),
            (
                "a custom attribute on a `use`",
                "{ #[my_attr] use ::core::fmt; 3 }",
                vec![relative("my_attr")],
            ),
            (
                "an attribute of another tool",
                "{ #[my_tool::skip] struct Z; 3 }",
                vec![relative("my_tool :: skip")],
            ),
            (
                "the derives, the second one of the prelude that `prelude()` does not allow",
                "{ #[derive(Clone, Debug, MyDerive)] struct Z; 3 }",
                vec![
                    (
                        Reason::NotAType,
                        "Debug".to_string(),
                        "use `::core::fmt::Debug` instead of `Debug`".to_string(),
                    ),
                    relative("MyDerive"),
                ],
            ),
            (
                "the value of an attribute, a relative macro",
                "{ #[doc = include_str!(\"x\")] struct Z; 3 }",
                vec![(
                    Reason::NotAType,
                    "include_str !".to_string(),
                    "use `::core::include_str!` instead of `include_str!`".to_string(),
                )],
            ),
        ])
        .collect();
    // Built-in attributes, and the derives that `prelude()` allows or are written absolute.
    let builtin: Vec<(&str, String)> = (BUILTIN_BLOCKS.iter().copied())
        .chain(vec![
            (
                "the helper `default` of the `Default` derive",
                "{ #[derive(Default)] enum Z { #[default] A } 3 }",
            ),
            (
                "on a statement, an expression, a match arm, a closure parameter and a `use`",
                "{ #[allow(unused)] let x = 3; let _f = |#[allow(unused)] a: usize| a;
             #[allow(unused_imports)] use ::core::fmt;
             match x { #[allow(unused)] n => #[allow(unused)] { n } } }",
            ),
        ])
        .map(|(name, block)| (name, block.replace("CLOSURE ", "")))
        .collect();
    let flags = [(false, false), (true, false), (false, true), (true, true)];
    for (values, bodies) in flags {
        for (name, block, errors) in &custom {
            // A value is read with `check_values`, a body with `check_bodies`.
            for (item, read) in [(value(block), values), (body(block), bodies)] {
                let expected = if read { errors.clone() } else { vec![] };
                assert_eq!(
                    found(values, bodies, true, &item),
                    expected,
                    "{}: {}, values {}, bodies {}",
                    name,
                    s(&item),
                    values,
                    bodies
                );
            }
        }
        for (name, block) in &builtin {
            for item in [value(block), body(block)] {
                assert_eq!(
                    found(values, bodies, true, &item),
                    vec![],
                    "{}: {}, values {}, bodies {}",
                    name,
                    s(&item),
                    values,
                    bodies
                );
            }
        }
    }
    // The names of the derives of the prelude, in a value, under no rule and under `prelude()`.
    for prelude in [false, true] {
        for (name, absolute) in PRELUDE_DERIVES {
            let allowed = prelude && !["Debug", "Hash"].contains(&name);
            let item = value(&format!("{{ #[derive({})] struct Z; 3 }}", name));
            let expected = if allowed {
                vec![]
            } else {
                vec![(
                    Reason::NotAType,
                    name.to_string(),
                    format!("use `{}` instead of `{}`", absolute, name),
                )]
            };
            assert_eq!(
                found(true, false, prelude, &item),
                expected,
                "{}, prelude {}",
                name,
                prelude
            );
        }
    }
    // The attributes of the item whose value or body is read are not part of it: they are read
    // by nobody, with or without the flags.
    for text in [
        "impl<T> S<T> { #[my_attr] #[derive(MyDerive)] const C: usize = 3; \
         #[my_attr] #[derive(MyDerive)] fn m(&self) -> usize { 3 } }",
        "#[my_attr] #[derive(MyDerive)] struct S<T>(T);",
    ] {
        let item: Item = parse_str(text).unwrap();
        for (values, bodies) in flags {
            assert_eq!(found(values, bodies, true, &item), vec![], "{}", text);
        }
    }
    // An enum discriminant and the default of a const parameter are read whatever the flags,
    // with their attributes.
    for (name, item, what) in [
        (
            "a discriminant",
            "enum E { A = { #[derive(MyDerive)] struct Z; 3 } }",
            "the discriminant of `A`",
        ),
        (
            "a default",
            "struct S<const N: usize = { #[my_attr] fn f() {} 3 }>;",
            "the default of `N`",
        ),
    ] {
        let item: Item = parse_str(item).unwrap();
        for (values, bodies) in flags {
            let mut leaker = Leaker::with_rule(Rules::new().prelude());
            leaker.check_values = values;
            leaker.check_bodies = bodies;
            common::intern_item(&mut leaker, &item);
            let errors = errors_of(leaker);
            let case = format!("{}, values {}, bodies {}", name, values, bodies);
            let reasons: Vec<Reason> = errors.iter().map(|error| error.reason).collect();
            assert_eq!(reasons, [Reason::NotAType], "{}", case);
            let note = format!("it is in {}, which the copy writes as it is", what);
            assert_eq!(all_notes(&errors), [note], "{}", case);
        }
    }
    // The error is the error of a relative path in a value.
    let item = value("{ #[derive(MyDerive)] struct Z; 3 }");
    let mut leaker = Leaker::with_rule(Rules::new().prelude());
    leaker.check_values = true;
    common::intern_item(&mut leaker, &item);
    let errors = errors_of(leaker);
    assert_eq!(
        messages(&errors),
        "`MyDerive` is a path in a value, and a Repeater carries types only"
    );
    assert_eq!(s(&errors[0].syntax), "MyDerive");
    assert_eq!(
        all_notes(&errors),
        ["it is in the value of `C`, which the copy writes as it is"]
    );
    assert_eq!(common::path_texts(&errors[0]), ["MyDerive"]);
}

/// F120: the attributes in a const argument of a bound (part 3): the walk read no attribute at the
/// top of an item there, so `T: Tr<{ #[derive(MyDerive)] struct Z; 3 }>` was accepted and its copy
/// named `MyDerive`. A relative path of an attribute there is an error, as a relative macro is
/// (F115).
#[test]
fn f120_the_attributes_in_a_const_argument_of_a_bound_are_read() {
    // The errors of `item`: the reason, the path, the help, and the assumptions.
    let found = |prelude: bool, item: &Item| {
        let rules = Rules::new().crate_paths().external_crates().primitive();
        let rules = if prelude { rules.prelude() } else { rules };
        let mut leaker = Leaker::with_rule(rules);
        common::intern_item(&mut leaker, item);
        let result = leaker.into_referrer();
        (result.errors().iter())
            .map(|error| {
                (
                    error.reason,
                    s(&error.syntax),
                    error.help_text().unwrap_or("").to_string(),
                    error.assumptions.iter().map(s).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };
    // The const argument of the bound of a parameter, of a where predicate, and of the trait of an
    // impl.
    let items = |block: &str| -> Vec<Item> {
        let block: Block = parse_str(block).unwrap();
        vec![
            parse_quote!(struct S<T: ::t::Tr<#block>>(T);),
            parse_quote!(struct S<T>(T) where T: ::t::Tr<#block>;),
            parse_quote!(impl ::t::Tr<#block> for S {}),
        ]
    };
    let relative = |path: &str| {
        (
            Reason::NotAType,
            path.to_string(),
            common::absolute_help(&path.replace(' ', ""), true),
            vec![path.to_string()],
        )
    };
    let derive = |name: &str, absolute: &str| {
        (
            Reason::NotAType,
            name.to_string(),
            format!("use `{}` instead of `{}`", absolute, name),
            vec![name.to_string()],
        )
    };
    let custom: Vec<_> = (CUSTOM_BLOCKS.iter())
        .map(|(name, block, path)| (*name, *block, vec![relative(path)]))
        .chain(vec![
            (
                "a name that the block declares",
                "{ use ::core::fmt::Debug as Dbg; #[derive(Dbg)] struct Z; 3 }",
                vec![],
            ),
            (
                "built-in attributes and the derives that `prelude()` allows",
                "{ #[allow(dead_code)] #[cfg(all())] #[doc = \"x\"] #[rustfmt::skip] #[inline]
             #[derive(Clone, Default, ::core::fmt::Debug)] struct Z; 3 }",
                vec![],
            ),
            (
                "the helper `default` of the `Default` derive",
                "{ #[derive(Default)] enum Z { #[default] A } 3 }",
                vec![],
            ),
        ])
        .collect();
    for (name, block, errors) in &custom {
        for item in items(block) {
            assert_eq!(found(true, &item), *errors, "{}: {}", name, s(&item));
        }
    }
    for prelude in [false, true] {
        for (name, absolute) in PRELUDE_DERIVES {
            let allowed = prelude && !["Debug", "Hash"].contains(&name);
            let expected = if allowed {
                vec![]
            } else {
                vec![derive(name, absolute)]
            };
            for item in items(&format!("{{ #[derive({})] struct Z; 3 }}", name)) {
                assert_eq!(
                    found(prelude, &item),
                    expected,
                    "{}, prelude {}: {}",
                    name,
                    prelude,
                    s(&item)
                );
            }
        }
        let expected = vec![relative("MyDerive")];
        for item in items("{ #[derive(MyDerive)] struct Z; 3 }") {
            assert_eq!(found(prelude, &item), expected, "prelude {}", prelude);
        }
    }
}

// ── F117 ─────────────────────────────────────────────────────────────────────

/// F117 (fixed): the parameter that an impl declares for `Self` hid the module that the Repeater's
/// path starts with.
///
/// Trigger: a Repeater at `__S::Repeater`: `impl<T, __S: ?Sized> __S::Repeater<(T,), KEY> for __S`
/// reads `__S::Repeater` through the parameter (E0405, fixture 9278).
/// Fix: the path's first segment counts as used (unless a leading `::` makes it a crate); the
/// parameter is then `__S0`. If a generic of the item itself has the segment's name, no parameter
/// helps.
#[test]
fn f117_the_parameter_for_self_does_not_hide_the_module_of_the_repeater_path() {
    // The impls, with the trait of the module written as the module (`MODULE::Repeater{N}` is
    // `MODULE`, so the tables name the module as they named the trait).
    let impls_of = |repeater: Path, item: Item| -> Vec<ItemImpl> {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, &item);
        let result = leaker.into_referrer();
        assert!(result.errors().is_empty(), "{}", s(&item));
        let impls = result.repeater_impls(&common::projection(repeater.clone(), 5));
        impls
            .into_iter()
            .map(|imp| common::with_plain_repeater(imp, &repeater, &repeater))
            .collect()
    };
    let key0 = common::key(5, parse_quote!(0));

    // The trigger: the path starts with the name of the parameter.
    let item: Item = parse_quote!(
        trait Tr<T> {
            fn f(&self) -> Rel<Self, T>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<T, __S0: ?::core::marker::Sized + Tr<T>> __S::Repeater<(T,), #key0> for __S0 {
            type Type = Rel<__S0, T>;
        }
    );
    assert_eq!(
        impls_of(parse_quote!(__S::Repeater), item.clone()),
        [expected]
    );
    // A raw identifier is the same name.
    let expected: ItemImpl = parse_quote!(
        impl<T, __S0: ?::core::marker::Sized + Tr<T>> r#__S::Repeater<(T,), #key0> for __S0 {
            type Type = Rel<__S0, T>;
        }
    );
    assert_eq!(
        impls_of(parse_quote!(r#__S::Repeater), item.clone()),
        [expected]
    );
    // An entry that needs `Self`, with no generics.
    let item_self: Item = parse_quote!(
        trait Tr {
            fn f(&self) -> Rel<Self>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S0: ?::core::marker::Sized + Tr> __S::Repeater<(), #key0> for __S0 {
            type Type = Rel<__S0>;
        }
    );
    assert_eq!(impls_of(parse_quote!(__S::Repeater), item_self), [expected]);
    // The slot of a `u128` const names the Repeater again, in the arguments.
    let item_u128: Item = parse_quote!(
        trait Tr<const N: u128> {
            fn f(&self) -> Rel<Self, N>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S0: ?::core::marker::Sized + Tr<N>, const N: u128>
            __S::Repeater<(*const dyn __S::Repeater::Repeater0<(), N, Type = ()>,), #key0> for __S0
        {
            type Type = Rel<__S0, N>;
        }
    );
    assert_eq!(impls_of(parse_quote!(__S::Repeater), item_u128), [expected]);

    // The name that the path takes is skipped by the next free one: `__S1` beside the generic
    // `__S0`.
    let item: Item = parse_quote!(
        trait Tr<__S0> {
            fn f(&self) -> Rel<Self, __S0>;
        }
    );
    let expected: ItemImpl = parse_quote!(
        impl<__S0, __S1: ?::core::marker::Sized + Tr<__S0>>
            __S::Repeater<(__S0,), #key0> for __S1
        {
            type Type = Rel<__S1, __S0>;
        }
    );
    assert_eq!(impls_of(parse_quote!(__S::Repeater), item), [expected]);

    // An entry that needs no `Self` has an impl for `()`, which declares no parameter to hide the
    // module.
    let item: Item = parse_quote!(
        struct S<T>(Rel<T>);
    );
    let expected: ItemImpl = parse_quote!(
        impl<T> __S::Repeater<(T,), #key0> for () {
            type Type = Rel<T>;
        }
    );
    assert_eq!(impls_of(parse_quote!(__S::Repeater), item), [expected]);

    // No clash, no change: the path of another crate (`::__S::Repeater`, a leading `::`), a
    // crate-relative path, a later segment, another first segment.
    for path in [
        parse_quote!(::__S::Repeater),
        parse_quote!(crate::__S::Repeater),
        parse_quote!(m::__S::Repeater),
        parse_quote!(__S0::Repeater),
        parse_quote!(crate::Repeater),
    ] {
        let path: Path = path;
        let item: Item = parse_quote!(
            trait Tr<T> {
                fn f(&self) -> Rel<Self, T>;
            }
        );
        let expected: ItemImpl = parse_quote!(
            impl<T, __S: ?::core::marker::Sized + Tr<T>> #path<(T,), #key0> for __S {
                type Type = Rel<__S, T>;
            }
        );
        assert_eq!(impls_of(path.clone(), item), [expected], "{}", s(&path));
    }
}

// ── F119 ─────────────────────────────────────────────────────────────────────

/// F119 (fixed): the context of an entry left out the where predicates that a scope inside (a
/// method, a GAT) writes on a generic of the scope around it.
///
/// Trigger: `impl<T> S<T> { pub fn m(&self, a: Cl<T>) where T: Clone {} }` (also in a trait),
/// `struct Cl<T: Clone>`: the context of `Cl<T>` was `<T>`, so the entry's impl was E0277 in the
/// Leaker's crate, unreported (fixture 9279).
/// Fix: the scopes inside add the predicates that bound the generic or an associated type of it
/// (`T: Clone`, `T: 'a`, `T::Item: Clone`, `T: Into<U>`); a predicate on a generic belongs to that
/// generic only, and F26 reads every bound in scope. A predicate on another type (`Rel<T>:
/// Default`) is a condition of the method and is not taken (F71's limitation). `Self` and `Self::A`
/// take nothing from inside.
/// Cost: a method bound that names an entry using the generic (`T: Iterator<Item = Rel<T>>`) is
/// F2's cycle; the same type in two methods with other predicates is two entries.
#[test]
fn f119_the_context_of_an_entry_has_the_predicates_of_the_scopes_inside() {
    let entries_of = |item: &Item| -> Vec<(String, String)> {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, item);
        let referrer = assert_accepted(item, leaker.into_referrer().finished());
        common::entries_with_generics(&referrer)
    };
    let e = common::e;
    let cases: Vec<(Item, Vec<(String, String)>)> = vec![
        // The trigger: `<T>` before the fix.
        (
            parse_quote!(
                impl<T> S<T> {
                    pub fn m(&self, a: Cl<T>)
                    where
                        T: Clone,
                    {
                    }
                }
            ),
            vec![e("Cl < T >", "< T : Clone >")],
        ),
        // In a trait: `<T>` before the fix.
        (
            parse_quote!(
                pub trait Tr<T> {
                    fn m(&self, a: Cl<T>)
                    where
                        T: Clone;
                }
            ),
            vec![e("Cl < T >", "< T : Clone >")],
        ),
        // The control: the predicate is on the impl.
        (
            parse_quote!(
                impl<T> S<T>
                where
                    T: Clone,
                {
                    pub fn m(&self, a: Cl<T>) {}
                }
            ),
            vec![e("Cl < T >", "< T : Clone >")],
        ),
        // The generic of the method had its predicate already; `Cl<T>` had `<T>`.
        (
            parse_quote!(
                impl<T> S<T> {
                    fn m<U>(&self, a: Cl<T>, b: Cl<U>)
                    where
                        T: Clone,
                        U: Clone,
                    {
                    }
                }
            ),
            vec![
                e("Cl < T >", "< T : Clone >"),
                e("Cl < U >", "< U : Clone >"),
            ],
        ),
        // `T: Into<U>` takes `U` in, as on the impl. It is a bound of `T` only: `Cl<U>` had it,
        // with `T`, when the method declares `U` (`Cl<T>` had `<T>`).
        (
            parse_quote!(
                impl<T> S<T> {
                    fn m<U>(&self, a: Cl<T>, b: Cl<U>)
                    where
                        T: Into<U>,
                    {
                    }
                }
            ),
            vec![
                e("Cl < T >", "< T : Into < U > , U >"),
                e("Cl < U >", "< U >"),
            ],
        ),
        (
            parse_quote!(
                impl<T, V> S<T, V> {
                    fn m(&self, a: Cl<T>, b: Cl<V>)
                    where
                        T: Into<V>,
                    {
                    }
                }
            ),
            vec![
                e("Cl < T >", "< T : Into < V > , V >"),
                e("Cl < V >", "< V >"),
            ],
        ),
        (
            parse_quote!(
                impl<T, V> S<T, V>
                where
                    T: Into<V>,
                {
                    fn m(&self, a: Cl<T>, b: Cl<V>) {}
                }
            ),
            vec![
                e("Cl < T >", "< T : Into < V > , V >"),
                e("Cl < V >", "< V >"),
            ],
        ),
        // An outlives predicate takes the lifetime in.
        (
            parse_quote!(
                impl<'a, T> S<'a, T> {
                    fn m(&self, a: Cl<T>)
                    where
                        T: 'a,
                    {
                    }
                }
            ),
            vec![e("Cl < T >", "< 'a , T : 'a >")],
        ),
        // The where clause of a generic associated type, in a trait and in an impl.
        (
            parse_quote!(
                pub trait Tr<T> {
                    type A<U>: Into<Cl<T>>
                    where
                        T: Clone;
                }
            ),
            vec![e("Cl < T >", "< T : Clone >")],
        ),
        (
            parse_quote!(
                impl<T> ::p::Tr<T> for S<T> {
                    type A<U>
                        = Cl<T>
                    where
                        T: Clone;
                }
            ),
            vec![e("Cl < T >", "< T : Clone >")],
        ),
        // An associated type of the generic.
        (
            parse_quote!(
                impl<T: Iterator> S<T> {
                    fn m(&self, a: Cl<T::Item>)
                    where
                        T::Item: Clone,
                    {
                    }
                }
            ),
            vec![e(
                "Cl < T :: Item >",
                "< T : Iterator > where T :: Item : Clone",
            )],
        ),
        // A predicate on another type is the method's own, as before.
        (
            parse_quote!(
                impl<T> S<T> {
                    fn m(&self, a: Rel<T>)
                    where
                        Rel<T>: Default,
                    {
                    }
                }
            ),
            vec![e("Rel < T >", "< T >")],
        ),
    ];
    for (item, expected) in &cases {
        assert_eq!(entries_of(item), *expected, "{}", s(item));
    }

    // Two methods with other predicates: two entries, which `reduce_roots()` keeps, and the copy
    // finds each in its method, also through the tokens of the Referrer.
    let two: ItemImpl = parse_quote!(
        impl<T> S<T> {
            fn m(&self, a: Cl<T>)
            where
                T: Clone,
            {
            }
            fn n(&self, a: Cl<T>)
            where
                T: Default,
            {
            }
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_impl(&two);
    leaker.reduce_roots();
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        common::entries_with_generics(&referrer),
        [
            e("Cl < T >", "< T : Clone >"),
            e("Cl < T >", "< T : Default >"),
        ]
    );
    let parsed: Referrer = parse2(quote!(#referrer)).unwrap();
    assert_eq!(parsed, referrer);
    for referrer in [&referrer, &parsed] {
        let mut copy = two.clone();
        common::visitor(referrer, context, common::placeholder).visit_item_impl_mut(&mut copy);
        assert_eq!(
            s(&copy),
            "impl < T > S < T > { fn m (& self , a : P < 0usize >) where T : Clone , { } fn n (& \
             self , a : P < 1usize >) where T : Default , { } }"
        );
    }

    // The cost: a bound of a method that names an entry that uses the generic is the cycle of F2,
    // as in the bounds of the impl (it was accepted; the copy with the bound in the context is
    // E0275).
    let cycle: Item = parse_quote!(
        impl<T> S<T> {
            fn m(&self)
            where
                T: Iterator<Item = Rel<T>>,
            {
            }
        }
    );
    assert_unstable(
        &cycle,
        f19_copy(&cycle),
        "Rel < T >",
        "T : Iterator < Item = Rel < T > >",
        Blames::Leaked,
    );
}

// ── F121 ─────────────────────────────────────────────────────────────────────

/// What the Leaker finds in an item: the errors (reason, cause without spaces, message), the
/// entries without spaces, and the number of impls from `repeater_impls()` (`ok N`).
type F121Found = (Vec<(Reason, String, String)>, Vec<String>, String);

/// What the Leaker finds in `item` with `Rules::new().crate_paths().external_crates().prelude()`,
/// and `primitive()` if asked.
fn f121_found(item: &Item, primitive: bool) -> F121Found {
    let rules = (Rules::new().crate_paths().external_crates().prelude()).bare_types();
    let rules = if primitive { rules.primitive() } else { rules };
    let mut leaker = Leaker::with_rule(rules);
    common::intern_item(&mut leaker, item);
    f121_report(leaker.into_referrer())
}

/// The report of `f121_found()` for `result`.
fn f121_report(result: Referrer) -> F121Found {
    let errors = (result.errors().iter())
        .map(|error| {
            (
                error.reason,
                s(&error.syntax).replace(' ', ""),
                error.message.clone(),
            )
        })
        .collect();
    let entries = entries_text(&result.clone().recovered());
    let impls = common::impls(&result, &common::projection(parse_quote!(crate::R), 1));
    let impls = format!("ok {}", impls.len());
    (errors, entries, impls)
}

/// F121 (fixed): a leaked type in a where predicate that names `Self` was an entry, and the copy
/// could not prove the predicate.
///
/// Trigger: `pub struct S<T: From<u8>>(pub T) where inner::G<Self>: Copy;` with `G<X>: Copy` only
/// for `X: Send` (fixture 9281): the entry's impl carries the predicate, but the copy has it only
/// as `<S<T> as Repeater<..>>::Type: Copy`, which needs `inner::G<S<T>>: Copy` (E0277). Same for
/// `where inner::G<T>: Into<Self>`, a const generic, an enum, union, impl, and a method's where
/// clause.
/// Fix: `self_predicate()`: a type in a bound or where predicate whose context is for the item's
/// own `Self`, with a type or const generic, and whose where clause has a predicate that names
/// `Self` and holds the type, is no entry: the predicate is copied as written, with a `BoundCycle`
/// error. Not covered: no generics or only lifetimes, a predicate without `Self`, a type outside a
/// predicate, a nested item's `Self`, a trait.
#[test]
fn f121_a_leaked_type_in_a_where_predicate_that_names_self_is_an_error_in_an_item_with_generics() {
    let new = |ty: &str| {
        format!(
            "`{}` is in a where predicate that names `Self`, in an item with generics",
            ty
        )
    };
    let old = |ty: &str| {
        format!(
            "`{}` is in a bound or where predicate, and a bound of its generics names a leaked type",
            ty
        )
    };
    let (fine, none) = ("ok 1", "ok 0");
    let from_u8 = "::core::convert::From<u8>";
    let from_local = "::core::convert::From<Local>";
    let (copy, into) = ("::core::marker::Copy", "::core::convert::Into");
    // (item, primitive, errors, entries, impls)
    #[allow(clippy::type_complexity)]
    let rows: Vec<(String, bool, Vec<(Reason, &str, String)>, Vec<&str>, &str)> = vec![
        // The table of announce issue 19: the first row was no error.
        (
            format!("pub struct S<T: {from_u8}>(pub T) where inner::G<Self>: {copy};"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec![],
            none,
        ),
        (
            format!("pub struct S<T: {from_u8}>(pub T) where inner::G<Self>: {copy};"),
            false,
            vec![(Reason::BoundCycle, "inner::G<Self>", old("inner::G<Self>"))],
            vec!["u8"],
            fine,
        ),
        (
            format!("pub struct S<T: {from_local}>(pub T) where inner::G<Self>: {copy};"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", old("inner::G<Self>"))],
            vec!["Local"],
            fine,
        ),
        (
            format!("pub struct S<T: {from_local}>(pub T) where inner::G<Self>: {copy};"),
            false,
            vec![(Reason::BoundCycle, "inner::G<Self>", old("inner::G<Self>"))],
            vec!["Local"],
            fine,
        ),
        // The type is in the bound of the predicate, and the predicate names `Self` only there or
        // in the bounded type.
        (
            format!("pub struct S<T: {from_u8}>(pub T) where inner::G<T>: {into}<Self>;"),
            true,
            vec![(Reason::BoundCycle, "inner::G<T>", new("inner::G<T>"))],
            vec![],
            none,
        ),
        // A predicate on `Self` is no part of the context of a type that does not name `Self`
        // (F143): `inner::G<T>` needs no `Self`, and the copy proves the predicate.
        (
            format!("pub struct S<T: {from_u8}>(pub T) where Self: {into}<inner::G<T>>;"),
            true,
            vec![],
            vec!["inner::G<T>"],
            fine,
        ),
        (
            format!("pub struct S<T: {from_u8}>(pub T) where inner::G<T>: {into}<Self>;"),
            false,
            vec![(Reason::BoundCycle, "inner::G<T>", old("inner::G<T>"))],
            vec!["u8"],
            fine,
        ),
        // A bound of a generic that names the type is an error that has always been one.
        (
            format!("pub struct S<T: {from_u8} + {into}<inner::G<Self>>>(pub T);"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", old("inner::G<Self>"))],
            vec![],
            none,
        ),
        (
            format!("pub struct S<T: {from_u8}>(pub T) where T: {into}<inner::G<Self>>;"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", old("inner::G<Self>"))],
            vec![],
            none,
        ),
        // Two predicates, and a binder.
        (
            format!(
                "pub struct S<T: {from_u8}>(pub T) where inner::G<Self>: {copy}, \
                 inner::G<(Self, u8)>: ::core::clone::Clone;"
            ),
            true,
            vec![
                (Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>")),
                (
                    Reason::BoundCycle,
                    "inner::G<(Self,u8)>",
                    new("inner::G<(Self, u8)>"),
                ),
            ],
            vec![],
            none,
        ),
        (
            format!("pub struct S<T: {from_u8}>(pub T) where for<'a> inner::G<&'a Self>: {copy};"),
            true,
            vec![(
                Reason::BoundCycle,
                "inner::G<&'aSelf>",
                new("inner::G<&'a Self>"),
            )],
            vec![],
            none,
        ),
        // A const generic, an enum, a union.
        (
            format!("pub struct S<const N: usize>(pub [u8; N]) where inner::G<Self>: {copy};"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec![],
            none,
        ),
        (
            format!("pub enum E<T: {from_u8}> where inner::G<Self>: {copy} {{ A(T) }}"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec![],
            none,
        ),
        (
            format!("pub union U<T: Copy> where inner::G<Self>: {copy} {{ a: T }}"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec![],
            none,
        ),
        // An impl (its self type is no entry).
        (
            format!("impl<T: {from_u8}> S<T> where inner::G<Self>: {copy} {{}}"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec![],
            none,
        ),
        // The predicate is on `Self`: `inner::G<T>` names no `Self`, so it is an entry (F143).
        (
            format!("impl<T: {from_u8}> S<T> where Self: {into}<inner::G<T>> {{}}"),
            true,
            vec![],
            vec!["inner::G<T>"],
            fine,
        ),
        (
            format!("impl<T: {from_u8}> {into}<T> for S<T> where inner::G<Self>: {copy} {{}}"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec![],
            none,
        ),
        // The where clause of a method, with a generic of the impl and with one of the method.
        (
            format!("impl<T: {from_u8}> S<T> {{ fn m(&self) where inner::G<Self>: {copy} {{}} }}"),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec![],
            none,
        ),
        (
            format!("impl S {{ fn m<U>(&self) where inner::G<(Self, U)>: {copy} {{}} }}"),
            true,
            vec![(
                Reason::BoundCycle,
                "inner::G<(Self,U)>",
                new("inner::G<(Self, U)>"),
            )],
            vec![],
            none,
        ),
        // The same type in an argument is an entry: its impl carries the predicate, which the copy
        // writes as it is (see below).
        (
            format!(
                "impl<T: {from_u8}> S<T> {{ fn m(&self, a: inner::G<Self>) where inner::G<Self>: \
                 {copy} {{}} }}"
            ),
            true,
            vec![(Reason::BoundCycle, "inner::G<Self>", new("inner::G<Self>"))],
            vec!["inner::G<Self>"],
            fine,
        ),
        // Controls, as they were. No generics: crate A proves the predicate, and the copy proves it
        // by the impl, as there is nothing to constrain.
        (
            format!("pub struct S(pub u8) where inner::G<Self>: {copy};"),
            true,
            vec![],
            vec!["inner::G<Self>"],
            "ok 1",
        ),
        (
            format!("pub struct S(pub u8) where inner::G<Self>: {copy};"),
            false,
            vec![],
            vec!["inner::G<Self>", "u8"],
            "ok 2",
        ),
        (
            format!("impl S {{ fn m(&self) where inner::G<Self>: {copy} {{}} }}"),
            true,
            vec![],
            vec!["inner::G<Self>"],
            fine,
        ),
        // Only lifetimes: the Repeater's impl has no type to constrain (the copy compiles).
        (
            format!("pub struct S<'a>(pub &'a u8) where inner::G<Self>: {copy};"),
            true,
            vec![],
            vec!["inner::G<Self>"],
            "ok 1",
        ),
        // The type is in a bound of an `impl Trait` argument, which no predicate of the item
        // carries: the impl of the entry has no predicate to prove.
        (
            format!("impl<T> S<T> {{ fn m(&self, a: impl {into}<inner::G<Self>>) {{}} }}"),
            true,
            vec![],
            vec!["inner::G<Self>"],
            fine,
        ),
        // A predicate that names no `Self` is not one, though a bound of `T` brings `Self` into the
        // context: it is F139's.
        (
            format!("pub struct S<T: {into}<Self>>(pub T) where Rel<T>: ::core::clone::Clone;"),
            true,
            vec![(
                Reason::BoundCycle,
                "Rel<T>",
                "`Rel<T>` is in a where predicate that holds a leaked type, which the copy cannot \
                 prove"
                    .to_string(),
            )],
            vec![],
            "ok 0",
        ),
        // A trait has its own error.
        (
            format!("pub trait Tr where inner::G<Self>: {copy} {{}}"),
            true,
            vec![(
                Reason::BoundCycle,
                "inner::G<Self>",
                "`inner::G<Self>` names `Self` in a bound or where predicate of its trait"
                    .to_string(),
            )],
            vec![],
            none,
        ),
    ];
    for (source, primitive, errors, entries, impls) in rows {
        let item: Item = parse_str(&source).unwrap();
        let errors: Vec<(Reason, String, String)> = errors
            .into_iter()
            .map(|(reason, cause, message)| (reason, cause.to_string(), message))
            .collect();
        let entries: Vec<String> = entries.into_iter().map(str::to_string).collect();
        assert_eq!(
            f121_found(&item, primitive),
            (errors, entries, impls.to_string()),
            "{}, primitive {}",
            source,
            primitive
        );
    }
}

/// F121: the error says what the copy cannot do, and the help what to write. Allowed, the predicate
/// is written as it is, and a field that holds the same type is still an entry.
#[test]
fn f121_the_error_tells_why_and_the_predicate_is_written_as_it_is() {
    let item: ItemStruct = parse_quote!(
        pub struct S<T: ::core::convert::From<u8>>(pub T, pub inner::G<Self>)
        where
            inner::G<Self>: ::core::marker::Copy;
    );
    let mut leaker = Leaker::with_rule(Rules::new().crate_paths().prelude().primitive());
    let context = leaker.intern_struct(&item);
    let result = leaker.into_referrer();
    let errors = result.errors().to_vec();
    assert_eq!(errors.len(), 1);
    let error = &errors[0];
    assert_eq!(
        (
            error.reason,
            s(&error.syntax),
            (error.assumptions.iter().map(s).collect::<Vec<_>>()),
            error.message.as_str(),
        ),
        (
            Reason::BoundCycle,
            "inner :: G < Self >".to_string(),
            vec!["inner :: G".to_string()],
            "`inner::G<Self>` is in a where predicate that names `Self`, in an item with generics",
        )
    );
    assert_eq!(
        all_notes(&errors),
        [
            "the copy writes it as a path through the Repeater, whose impl is for the type of the \
             item (its `Self`) and must carry the predicate `inner::G<Self> : ::core::marker::Copy`, \
             and the copy has that predicate only as the same path, which rustc cannot use to prove \
             it for the generics of the item (E0277)"
        ]
    );
    assert_eq!(
        all_helps(&errors),
        [
            "write `inner::G<Self>` with an absolute path, or use `inner::G<Self>` outside the \
             bounds and where predicates"
        ]
    );
    // Allowed (the rule of the macro accepts `inner::G`): the predicate stays, the field is replaced.
    let referrer = result.recovered();
    assert_eq!(
        entries_text(&referrer),
        ["inner::G<Self>"],
        "the field is the entry"
    );
    let copy = copied(&referrer, context, Item::Struct(item.clone()));
    let expected: Item = parse_quote!(
        pub struct S<T: ::core::convert::From<u8>>(pub T, pub P<0usize>)
        where
            inner::G<Self>: ::core::marker::Copy;
    );
    assert_eq!(s(&copy), s(&expected));
    // The Visitor reads it back from the tokens too.
    let again: Referrer = parse2(quote!(#referrer)).unwrap();
    assert_eq!(again, referrer);
    assert_eq!(
        s(&copied(&again, context, Item::Struct(item))),
        s(&expected)
    );

    // An absolute path is the fix: the type is no entry in a predicate.
    let item: ItemStruct = parse_quote!(
        pub struct S<T: ::core::convert::From<u8>>(pub T)
        where
            ::inner::G<Self>: ::core::marker::Copy;
    );
    let mut leaker = Leaker::with_rule(Rules::new().crate_paths().prelude().primitive());
    leaker.intern_struct(&item);
    assert_eq!(
        f121_report(leaker.into_referrer()),
        (vec![], vec![], "ok 0".to_string())
    );
}

/// F121: `enter_type()` and `enter_impl()` give the error as the whole item does; a nested struct's
/// `Self` is left as it was.
#[test]
fn f121_the_scopes_give_the_error_and_a_nested_struct_is_left_as_it_was() {
    let rules = || {
        Rules::new()
            .crate_paths()
            .external_crates()
            .prelude()
            .primitive()
    };
    let expected = |ty: &str| {
        (
            vec![(
                Reason::BoundCycle,
                ty.replace(' ', ""),
                format!(
                    "`{}` is in a where predicate that names `Self`, in an item with generics",
                    ty
                ),
            )],
            vec![],
            "ok 0".to_string(),
        )
    };
    let item: ItemStruct = parse_quote!(
        pub struct S<T: ::core::convert::From<u8>>(pub T)
        where
            inner::G<Self>: ::core::marker::Copy;
    );
    let where_clause = item.generics.where_clause.as_ref().unwrap();
    let mut leaker = Leaker::with_rule(rules());
    leaker.enter_type(&item.ident, &item.generics, |view| {
        view.visit_where_clause(where_clause)
    });
    assert_eq!(
        f121_report(leaker.into_referrer()),
        expected("inner::G<Self>")
    );
    // An impl.
    let item: ItemImpl = parse_quote!(
        impl<T: ::core::convert::From<u8>> S<T> where inner::G<T>: ::core::convert::Into<Self> {}
    );
    let where_clause = item.generics.where_clause.as_ref().unwrap();
    let mut leaker = Leaker::with_rule(rules());
    leaker.enter_impl(&item.generics, &item.self_ty, None, |view| {
        view.visit_where_clause(where_clause)
    });
    let entered = f121_report(leaker.into_referrer());
    assert_eq!(entered.0[0], expected("inner::G<T>").0[0]);
    // The self type, whose context has that predicate, is cut as `intern_impl()` cuts it.
    let mut leaker = Leaker::with_rule(rules());
    leaker.intern_impl(&item);
    assert_eq!(entered.0, f121_report(leaker.into_referrer()).0);
    // A struct nested in the analyzed syntax: its `Self` is the copy's own, and the entry is left
    // as before (the copy writes it as it is, unless a macro gives the self type).
    let nested: Item = parse_quote!(
        pub struct S<T: ::core::convert::From<u8>>(pub T)
        where
            inner::G<Self>: ::core::marker::Copy;
    );
    let mut leaker = Leaker::with_rule(rules());
    leaker.enter_generics(&Generics::default(), |view| view.visit_item(&nested));
    let (errors, entries, _) = f121_report(leaker.into_referrer());
    assert_eq!(
        (errors, entries),
        (vec![], vec!["inner::G<Self>".to_string()])
    );
}

// ── F122 ─────────────────────────────────────────────────────────────────────

/// The errors (the reason, the cause and the paths of each), the entries and the copy of the trait
/// `item` with the entries replaced by `P<ix>` (every cause allowed), for the rule `rule`.
/// With `values` the Leaker reads the values and the bodies.
type F122Leak = (Vec<(Reason, String, Vec<String>)>, Vec<String>, String);

fn f122_leak<A: Allow>(rule: A, item: &ItemTrait, values: bool) -> F122Leak {
    let mut leaker = Leaker::with_rule(rule);
    leaker.check_values = values;
    leaker.check_bodies = values;
    let context = leaker.intern_trait(item);
    let result = leaker.into_referrer();
    let errors = result
        .errors()
        .iter()
        .map(|error| {
            let paths = error.assumptions.iter().map(s).collect();
            (error.reason, s(&error.syntax), paths)
        })
        .collect();
    let referrer = result.recovered();
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_trait_mut(&mut copy);
    (errors, common::type_texts(&referrer), s(&copy))
}

/// F122 (fixed): a type leaked whole for its bare identifier, which alone keeps a method lifetime,
/// gave an `UnconstrainedLifetime` error that named the identifier, and the identifier was leaked
/// alone.
///
/// Trigger: `fn f<'x>(&self, a: ::p::Wrap<'x, Local>) -> &'x u8` in a trait,
/// `Rules::new().primitive().external_crates()`: the error named `Local` (paths `[Local]`) and
/// `Local` was an entry; a const `Local` was a type in the impl (E0573) and the copy (E0747).
/// Fixture 9285.
/// Cause: `Local` may be a const, so the holder takes its cause and is leaked whole; the F63 check
/// then reported it with `Local`'s cause and copied only its head.
/// Fix: such a type is copied whole, with the relative paths in it among its error's paths. The
/// error is `UnknownKind` for the identifier if the holder has no cause of its own, else its own
/// (`UnconstrainedLifetime`) with the identifier among its paths.
#[test]
fn f122_a_type_leaked_whole_for_a_bare_identifier_that_keeps_a_method_lifetime_is_written_whole() {
    use Reason::{UnconstrainedLifetime, UnknownKind};
    let local = |reason: Reason, cause: &str, paths: &[&str]| {
        (
            reason,
            cause.to_string(),
            paths
                .iter()
                .map(|path| path.to_string())
                .collect::<Vec<_>>(),
        )
    };
    let in_trait = |input: &str| -> ItemTrait {
        parse_str(&format!(
            "trait Tr {{ fn f<'x>(&self, a: {}) -> &'x u8; }}",
            input
        ))
        .unwrap()
    };
    // The input of `f`, the errors, the entries, and the copy of the input. The same with and
    // without `external_crates()`.
    let cases: Vec<(&str, Vec<_>, Vec<&str>, &str)> = vec![
        // The finding: the holder is written whole.
        (
            "::p::Wrap<'x, Local>",
            vec![local(UnknownKind, "Local", &["Local"])],
            vec![],
            ":: p :: Wrap < 'x , Local >",
        ),
        // A relative head: its own error, with `Local` among its paths (it was `[Wrap]`, and
        // `Local` an entry).
        (
            "Wrap<'x, Local>",
            vec![local(
                UnconstrainedLifetime,
                "Wrap < 'x , Local >",
                &["Wrap", "Local"],
            )],
            vec![],
            "Wrap < 'x , Local >",
        ),
        // The holder deeper: in an absolute type, in a tuple beside an entry, and in a relative
        // type, which is an error of its own first (F63).
        (
            "::p::Outer<::p::Wrap<'x, Local>>",
            vec![local(UnknownKind, "Local", &["Local"])],
            vec![],
            ":: p :: Outer < :: p :: Wrap < 'x , Local > >",
        ),
        (
            "(::p::Wrap<'x, Local>, Rel)",
            vec![local(UnknownKind, "Local", &["Local"])],
            vec!["Rel"],
            "(:: p :: Wrap < 'x , Local > , P < 0usize >)",
        ),
        (
            "Rel<::p::Wrap<'x, Local>>",
            vec![
                local(
                    UnconstrainedLifetime,
                    "Rel < :: p :: Wrap < 'x , Local > >",
                    &["Rel"],
                ),
                local(UnknownKind, "Local", &["Local"]),
            ],
            vec![],
            "Rel < :: p :: Wrap < 'x , Local > >",
        ),
        // The relative types in the holder are written with it, so they are among its paths, and
        // the types in it are not reported again (`Rel<'x>` was an error of its own).
        (
            "::p::Wrap<'x, Local, Rel<'x>>",
            vec![local(UnknownKind, "Local", &["Local", "Rel"])],
            vec![],
            ":: p :: Wrap < 'x , Local , Rel < 'x > >",
        ),
        (
            "::p::Wrap<Rel<'x>, Local>",
            vec![local(UnknownKind, "Local", &["Local", "Rel"])],
            vec![],
            ":: p :: Wrap < Rel < 'x > , Local >",
        ),
        // The reference keeps `'x`: the holder is the entry, as before.
        (
            "&'x ::p::Wrap<Local>",
            vec![],
            vec![":: p :: Wrap < Local >"],
            "& 'x P < 0usize >",
        ),
        // Controls: no bare identifier, so the holder is not leaked whole and keeps `'x`.
        (
            "::p::Wrap<'x, Local<u8>>",
            vec![],
            vec!["Local < u8 >"],
            ":: p :: Wrap < 'x , P < 0usize > >",
        ),
        (
            "::p::Wrap<'x, m::Local>",
            vec![],
            vec!["m :: Local"],
            ":: p :: Wrap < 'x , P < 0usize > >",
        ),
    ];
    for (input, errors, entries, copy) in cases {
        let item = in_trait(input);
        let expected = (
            errors,
            entries.iter().map(|entry| entry.to_string()).collect(),
            s(&in_trait(&copy.replace("P < 0usize >", "P<0usize>"))),
        );
        let external = Rules::new().primitive().external_crates();
        assert_eq!(
            f122_leak(external.clone(), &item, false),
            expected,
            "{}",
            input
        );
        assert_eq!(
            f122_leak(Rules::new().primitive(), &item, false),
            expected,
            "{}",
            input
        );
        // The paths of the errors are every relative path that the copy writes as written.
        let item = Item::Trait(item);
        assert_eq!(
            common::strict_path_problems(external, &item),
            Vec::<String>::new(),
            "{}",
            input
        );
        assert_eq!(
            common::strict_path_problems(Rules::new().primitive(), &item),
            Vec::<String>::new(),
            "{}",
            input
        );
    }

    // The error says what keeps the holder from being leaked, and that `Local` needs braces if it
    // is a const.
    let mut leaker = Leaker::with_rule(Rules::new().primitive().external_crates());
    leaker.intern_trait(&in_trait("::p::Wrap<'x, Local>"));
    let result = leaker.into_referrer();
    let error = &result.errors()[0];
    assert_eq!(
        error.message,
        "`Local` may be a const, and the type that holds it cannot be leaked as a whole"
    );
    assert_eq!(
        error.help.as_ref().map(|(_, help)| help.as_str()),
        Some(
            "keep `'x` in another argument of the method (for example `&'x self`), or write \
             `Local` with an absolute path (`::other::Local` for another crate; a const needs \
             braces, `{ ::other::Local }`)"
        )
    );
    assert!(
        error.notes[0]
            .1
            .starts_with("the type that holds it names `'x`"),
        "{:?}",
        error.notes
    );

    // The rule given to the Leaker gives the copy that `assume()` gives.
    let allow_local =
        |assumption: &Assumption| assumption.path().map_or(false, |p| p.is_ident("Local"));
    for input in ["::p::Wrap<'x, Local>", "(::p::Wrap<'x, Local>, Rel)"] {
        let item = in_trait(input);
        let rule = Rules::new().primitive().external_crates();
        let (_, entries, copy) = f122_leak(rule.clone().or_if(allow_local), &item, false);
        let (_, after_entries, after) = f122_leak(rule, &item, false);
        assert_eq!((entries, copy), (after_entries, after), "{}", input);
    }

    // Another way keeps `'x`, or the output does not name it: the holder is the entry.
    for item in [
        parse_quote!(
            trait Tr {
                fn f<'x>(&self, a: ::p::Wrap<'x, Local>, b: &'x u8) -> &'x u8;
            }
        ),
        parse_quote!(
            trait Tr {
                fn f<'x>(&self, a: ::p::Wrap<'x, Local>);
            }
        ),
    ] {
        let (errors, entries, _) =
            f122_leak(Rules::new().primitive().external_crates(), &item, false);
        assert_eq!(errors, [], "{}", s(&item));
        assert_eq!(entries, [":: p :: Wrap < 'x , Local >"], "{}", s(&item));
    }
}

// ── F123 and F124 ────────────────────────────────────────────────────────────

/// The errors (the reason and the paths of each), the entries and the copy of an item with the
/// entries replaced by `P<ix>` (every error allowed).
type PathsLeak = (Vec<(Reason, Vec<String>)>, Vec<String>, String);

/// Where the paths `names` are allowed: nowhere, in the rule of the Leaker, or in `assume()`.
#[derive(Clone, Copy)]
enum Names<'a> {
    Nowhere,
    InLeaker(&'a [String]),
    OnResult(&'a [String]),
}

/// The rule that allows the paths among `names`, by their text without arguments.
fn by_name(names: &[String]) -> impl Fn(&Assumption) -> bool + Clone {
    let names = names.to_vec();
    move |assumption: &Assumption| {
        assumption
            .path()
            .map_or(false, |path| names.contains(&common::path_name(path)))
    }
}

/// What the Leaker with `rule` makes of `item` ([`PathsLeak`]), with `names` allowed.
fn paths_leak<A: Allow + Clone>(rule: A, names: Names, item: &Item) -> PathsLeak {
    let (context, result) = match names {
        Names::InLeaker(names) => {
            let mut leaker = Leaker::with_rule((rule, by_name(names)));
            (
                common::intern_item(&mut leaker, item),
                leaker.into_referrer(),
            )
        }
        _ => {
            let mut leaker = Leaker::with_rule(rule);
            (
                common::intern_item(&mut leaker, item),
                leaker.into_referrer(),
            )
        }
    };
    let result = match names {
        Names::OnResult(names) => result.assume(by_name(names)),
        _ => result,
    };
    let errors = result
        .errors()
        .iter()
        .map(|error| (error.reason, error.assumptions.iter().map(s).collect()))
        .collect();
    let referrer = result.kept();
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_mut(&mut copy);
    let entries = common::type_texts(&referrer);
    let _ = referrer.finish();
    (errors, entries, s(&copy))
}

/// The names of the paths that the errors of `item` list under `rule`, each once, in order.
fn listed_paths<A: Allow + Clone>(rule: A, item: &Item) -> Vec<String> {
    let mut leaker = Leaker::with_rule(rule);
    common::intern_item(&mut leaker, item);
    let mut listed: Vec<String> = Vec::new();
    for path in leaker
        .into_referrer()
        .errors()
        .iter()
        .flat_map(|error| &error.assumptions)
        .filter_map(Assumption::path)
    {
        let name = common::path_name(path);
        if !listed.contains(&name) {
            listed.push(name);
        }
    }
    listed
}

/// Checks what the paths that `item`'s errors list promise, under `rule` (F123, F124): the copy
/// writes no relative path that they leave out; allowing exactly them gives the copy that the
/// Leaker gives with that rule; allowing all but one leaves that one's error (`bare`: the first
/// listed name).
fn assert_paths_promise<A: Allow + Clone>(rule: A, item: &Item, what: &str) {
    assert_paths_promise_with(rule, item, what, true)
}

/// Like `assert_paths_promise()`; without `same`, the Leaker's rule may write more as written than
/// `assume()` does (a type the rule allows is no entry anywhere; one whose error `assume()` drops
/// is still an entry where it is not cut: F127), so the checks that compare them are skipped.
fn assert_paths_promise_with<A: Allow + Clone>(rule: A, item: &Item, what: &str, same: bool) {
    assert_eq!(
        common::strict_path_problems(rule.clone(), item),
        Vec::<String>::new(),
        "{}",
        what
    );
    let listed = listed_paths(rule.clone(), item);
    let on_referrer = paths_leak(rule.clone(), Names::OnResult(&listed), item);
    assert_eq!(on_referrer.0, [], "{}: allowing every path", what);
    if same {
        assert_eq!(
            paths_leak(rule.clone(), Names::InLeaker(&listed), item),
            on_referrer,
            "{}: the rule in the Leaker",
            what
        );
    }
    for (at, left) in listed.iter().enumerate() {
        let mut rest = listed.clone();
        rest.remove(at);
        let (errors, _, _) = paths_leak(rule.clone(), Names::OnResult(&rest), item);
        let remaining: Vec<&Vec<String>> = errors.iter().map(|(_, paths)| paths).collect();
        assert!(
            !remaining.is_empty()
                && remaining
                    .iter()
                    .all(|paths| paths.as_slice() == [left.clone()]),
            "{}: `{}` left alone: {:?}",
            what,
            left,
            errors
        );
        if at == 0 && same {
            let in_leaker = paths_leak(rule.clone(), Names::InLeaker(&rest), item);
            let on_referrer = paths_leak(rule.clone(), Names::OnResult(&rest), item);
            assert_eq!(in_leaker, on_referrer, "{}: all but `{}`", what, left);
        }
    }
}

/// The rules of F123 and F124: `strict_config()`, and the same with `external_crates()`.
fn strict_rules() -> [Rules; 2] {
    [
        common::strict_config(),
        common::strict_config().external_crates(),
    ]
}

/// F124 (fixed): the error of a type leaked whole for its bare identifier and copied as written
/// listed the identifier only, though the relative paths of the other types in it were written as
/// written too.
///
/// Trigger: `fn f<'b>(&self, x: ::p::Wrap<&'b dyn ::p::Tr, Rel, Other<u8>>) -> &'b ()` in a trait,
/// `Rules::new().primitive().prelude()`: the error was `UnknownKind` for `Rel` (paths `[Rel]`), so
/// `assume()` of `Rel` made `finish()` `Ok` with an `Other` that nobody promised to resolve.
/// Fix: `decide()` copies the type with `as_written()`, as `conflict_inside()` does: the paths are
/// the bare identifiers, then the other relative paths in it. The same gap is fixed in the
/// arguments of `Self::G<..>` and in a reference that a bound cycle keeps from being an entry.
#[test]
fn f124_the_error_of_a_type_copied_whole_for_a_bare_identifier_lists_every_relative_path_in_it() {
    use Reason::UnknownKind;
    let in_trait = |input: &str| -> Item {
        parse_str(&format!(
            "pub trait Tr {{ fn f<'b>(&self, x: {}) -> &'b (); }}",
            input
        ))
        .unwrap()
    };
    let wrap = "::p::Wrap<&'b dyn ::p::Tr, Rel, Other<u8>>";
    // The input of `f`, the paths of the error (none: no error), the entries and the input of the
    // copy. The same with and without `external_crates()`.
    let cases: Vec<(String, Vec<&str>, Vec<&str>, String)> = vec![
        // The finding: `Other` was missing.
        (wrap.into(), vec!["Rel", "Other"], vec![], wrap.into()),
        (
            "::p::Wrap<&'b dyn ::p::Tr, Other<u8>, Rel>".into(),
            vec!["Rel", "Other"],
            vec![],
            "::p::Wrap<&'b dyn ::p::Tr, Other<u8>, Rel>".into(),
        ),
        // The holder deeper: in a tuple, in an absolute type, beside an entry.
        (
            format!("({},)", wrap),
            vec!["Rel", "Other"],
            vec![],
            format!("({},)", wrap),
        ),
        (
            format!("::p::Outer<{}>", wrap),
            vec!["Rel", "Other"],
            vec![],
            format!("::p::Outer<{}>", wrap),
        ),
        (
            format!("({}, Third)", wrap),
            vec!["Rel", "Other"],
            vec!["Third"],
            format!("({}, P<0usize>)", wrap),
        ),
        // What is inside the types in it: a type inside an entry, a trait, an array length, and
        // more than one entry.
        (
            "::p::Wrap<&'b dyn ::p::Tr, Rel, Other<Inner<u8>>>".into(),
            vec!["Rel", "Other", "Inner"],
            vec![],
            "::p::Wrap<&'b dyn ::p::Tr, Rel, Other<Inner<u8>>>".into(),
        ),
        (
            "::p::Wrap<&'b dyn ::p::Tr, Rel, Box<dyn Rel2<u8>>>".into(),
            vec!["Rel", "Rel2"],
            vec![],
            "::p::Wrap<&'b dyn ::p::Tr, Rel, Box<dyn Rel2<u8>>>".into(),
        ),
        (
            "::p::Wrap<&'b dyn ::p::Tr, Rel, [u8; { Len }]>".into(),
            vec!["Rel", "Len"],
            vec![],
            "::p::Wrap<&'b dyn ::p::Tr, Rel, [u8; { Len }]>".into(),
        ),
        (
            "::p::Wrap<&'b dyn ::p::Tr, Rel, Other<u8>, Another<u16>>".into(),
            vec!["Rel", "Other", "Another"],
            vec![],
            "::p::Wrap<&'b dyn ::p::Tr, Rel, Other<u8>, Another<u16>>".into(),
        ),
        // Controls: no bare identifier, so each type is an entry and `'b` is kept by the holder.
        (
            "::p::Wrap<&'b dyn ::p::Tr, Rel<u8>, Other<u8>>".into(),
            vec![],
            vec!["Other < u8 >", "Rel < u8 >"],
            "::p::Wrap<&'b dyn ::p::Tr, P<1usize>, P<0usize>>".into(),
        ),
        (
            "::p::Wrap<&'b dyn ::p::Tr, (Rel,), Other<u8>>".into(),
            vec![],
            vec!["Other < u8 >", "Rel"],
            "::p::Wrap<&'b dyn ::p::Tr, (P<1usize>,), P<0usize>>".into(),
        ),
    ];
    for (input, paths, entries, copy) in cases {
        let item = in_trait(&input);
        let errors: Vec<(Reason, Vec<String>)> = if paths.is_empty() {
            vec![]
        } else {
            vec![(UnknownKind, paths.iter().map(|p| p.to_string()).collect())]
        };
        let entries = entries.iter().map(|entry| entry.to_string()).collect();
        let expected = (errors, entries, s(&in_trait(&copy)));
        for rule in strict_rules() {
            assert_eq!(
                paths_leak(rule.clone(), Names::Nowhere, &item),
                expected,
                "{}",
                input
            );
            assert_paths_promise(rule, &item, &input);
        }
    }

    // The other places: the type is copied whole in a predicate, and what is in it is dropped (one
    // error, the paths of the entries and of the errors in it). The item is its own copy but for
    // the entries that are left.
    for (source, paths, entries, copy) in [
        (
            "pub trait Tr where Self::G<Rel<u8>, Leaf>: Copy { type G<X, Y>; }",
            vec!["Rel", "Leaf"],
            vec![],
            "pub trait Tr where Self::G<Rel<u8>, Leaf>: Copy { type G<X, Y>; }",
        ),
        (
            "pub trait Tr where Self::G<Other<Rel<u8>>>: Copy { type G<X>; }",
            vec!["Other", "Rel"],
            vec![],
            "pub trait Tr where Self::G<Other<Rel<u8>>>: Copy { type G<X>; }",
        ),
        // The error of `Rel<Self>` is dropped with it.
        (
            "pub trait Tr where Self::G<Rel<Self>>: Copy { type G<X>; }",
            vec!["Rel"],
            vec![],
            "pub trait Tr where Self::G<Rel<Self>>: Copy { type G<X>; }",
        ),
        (
            "pub struct S<'a, T: Fn(&'a Rel<T>)>(T, &'a (), Other<u8>);",
            vec!["Rel"],
            vec!["Other < u8 >"],
            "pub struct S<'a, T: Fn(&'a Rel<T>)>(T, &'a (), P<0usize>);",
        ),
    ] {
        let item: Item = parse_str(source).unwrap();
        let expected = (
            vec![(
                Reason::BoundCycle,
                paths.iter().map(|p| p.to_string()).collect(),
            )],
            entries
                .iter()
                .map(|entry: &&str| entry.to_string())
                .collect(),
            s(&parse_str::<Item>(copy).unwrap()),
        );
        for rule in strict_rules() {
            assert_eq!(
                paths_leak(rule.clone(), Names::Nowhere, &item),
                expected,
                "{}",
                source
            );
            assert_eq!(
                common::strict_path_problems(rule, &item),
                Vec::<String>::new(),
                "{}",
                source
            );
        }
    }

    // An absolute type of another crate adds no relative path. It is an optional entry for a rule
    // that does not allow its crate, which the rule in the Leaker would replace: the same copy
    // only if the rule allows the crate.
    let item = in_trait("::p::Wrap<&'b dyn ::p::Tr, Rel, ::q::Ext<u8>>");
    for rule in strict_rules() {
        let expected = (
            vec![(UnknownKind, vec!["Rel".to_string()])],
            vec![],
            s(&item),
        );
        assert_eq!(paths_leak(rule.clone(), Names::Nowhere, &item), expected);
        assert_eq!(
            common::strict_path_problems(rule, &item),
            Vec::<String>::new(),
            "an absolute type of another crate"
        );
    }

    // The message and the paths: the bare identifier is the cause, the others are written with it.
    let item = in_trait(wrap);
    let mut leaker = Leaker::with_rule(common::strict_config());
    common::intern_item(&mut leaker, &item);
    let errors = errors_of(leaker);
    assert_eq!(
        messages(&errors),
        "`Rel` may be a const, and the type that holds it cannot be leaked as a whole"
    );
    assert_eq!(s(&errors[0].syntax), "Rel");
}

/// F123 (fixed): an impl whose self type holds a bare identifier, and that a bound of its generics
/// keeps from having entries in it, was copied as written with the identifier leaked alone.
///
/// Trigger: `impl<T: AsRef<Option<Self>>> ::p::Two<T, Leaf> { pub fn g(&self) {} }`,
/// `Rules::new().primitive().prelude()`: the self type is no entry (`BoundCycle`) and the error
/// listed `[Leaf]`, but `Leaf` was an entry: E0573 if it is a const (fixture 9286). A type beside
/// it was an entry the error listed; with a relative head the paths were `[Two]` only (fixture
/// 9220).
/// Fix: first the part was whole with every relative path in the error. Since the self-type step
/// the self type is not analyzed: no error, no entry, and the copy writes it as written. A type
/// in it that an entry elsewhere has the tokens and context of is still replaced there (`_y:
/// Leaf`, ISSUES #22 i-1).
#[test]
fn f123_the_self_type_of_an_impl_that_a_bound_cuts_is_written_whole_for_a_bare_identifier() {
    let bound = "T: ::core::convert::AsRef<Option<Self>>";
    let in_impl = |self_ty: &str, method: &str| -> Item {
        parse_str(&format!(
            "impl<{}> {} {{ pub fn g(&self{}) {{}} }}",
            bound, self_ty, method
        ))
        .unwrap()
    };
    for self_ty in [
        "::p::Two<T, Leaf>",
        "Two<T, Leaf>",
        "::p::Outer<(::p::Two<T, Leaf>, Other)>",
        "::p::Two<T, Leaf, Other<u8>>",
        "::p::Two<T, LEN>",
        "::p::Two<T, Leaf<u8>>",
        "Two<T, (Leaf,)>",
        "::p::Two<T, { LEN }>",
    ] {
        let item = in_impl(self_ty, "");
        for rule in strict_rules() {
            let found = paths_leak(rule.clone(), Names::Nowhere, &item);
            assert_eq!(found, (vec![], vec![], s(&item)), "{}", self_ty);
            assert_paths_promise(rule, &item, self_ty);
        }
    }
    // `_y: Leaf` proves that `Leaf` is a type: an entry, which the visitor replaces in the self
    // type too.
    let item = in_impl("::p::Two<T, Leaf>", ", _y: Leaf");
    let copy = s(&in_impl("::p::Two<T, P<0usize>>", ", _y: P<0usize>"));
    let found = paths_leak(Rules::new().primitive().prelude(), Names::Nowhere, &item);
    assert_eq!(found, (vec![], vec!["Leaf".to_string()], copy));
}

// ── F126 ─────────────────────────────────────────────────────────────────────

/// F126 (fixed): a bare identifier among the generic arguments of a path in a value that the Leaker
/// reads (`::p::f::<LEN>()`) was leaked alone, as a type: E0573 in the impl if it is a const.
///
/// Trigger: `const C: usize = ::p::f::<LEN>();` in a trait, `check_values` and `::p` allowed: no
/// error, and the entry `LEN` (fixture 9294).
/// Fix: the walk marks the bare identifiers among a path's arguments, and one that the rule does
/// not vouch to be a type (`Assumption::IsType`) is not leaked: it is written as written, and its
/// error assumes that it resolves. With `Rules::bare_types()` it is leaked alone.
#[test]
fn f126_a_bare_identifier_among_the_arguments_of_a_path_in_a_value_is_written_as_written() {
    let len = |paths: &[&str]| {
        let paths = paths.iter().map(|path| path.to_string()).collect();
        vec![(Reason::UnknownKind, "LEN".to_string(), paths)]
    };
    // The value, the errors and the entries without the rule, and the entries with it.
    let rows: [(&str, _, &[&str], &[&str]); 4] = [
        (
            "const C: usize = ::p::f::<LEN>();",
            len(&["LEN"]),
            &[],
            &["LEN"],
        ),
        (
            "fn g(&self) { let _ = <u8 as ::p::Tr<LEN>>::f(); }",
            len(&["LEN"]),
            &[],
            &["LEN"],
        ),
        (
            "fn g(&self) { let _ = ::p::S::<LEN, Rel<u8>>::new(); }",
            len(&["LEN"]),
            &["Rel < u8 >"],
            &["LEN", "Rel < u8 >"],
        ),
        // In a tuple it is a type.
        (
            "fn g(&self) { let _ = ::p::f::<(LEN,)>(); }",
            vec![],
            &["LEN"],
            &["LEN"],
        ),
    ];
    for (value, errors, entries, typed) in rows {
        let item: ItemTrait = parse_str(&format!("trait Tr {{ {} }}", value)).unwrap();
        let (found_errors, found_entries, copy) = f122_leak(common::strict_p_config(), &item, true);
        assert_eq!(found_errors, errors, "{}", value);
        assert_eq!(found_entries, *entries, "{}", value);
        // The copy writes `LEN` as written where it is no entry.
        assert_eq!(copy.contains("LEN"), !entries.contains(&"LEN"), "{}", copy);
        let (typed_errors, typed_entries, _) = f122_leak(common::p_config(), &item, true);
        assert!(typed_errors.is_empty(), "{}", value);
        assert_eq!(typed_entries, *typed, "{}", value);
    }
    // In an item that the body declares, the walk reads the name like any path there: it is an
    // error of its own, with the rule or not.
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn g(&self) {
                fn h() -> usize {
                    ::p::f::<LEN>()
                }
            }
        }
    );
    let errors = vec![(Reason::NotAType, "LEN".to_string(), vec!["LEN".to_string()])];
    let expected = (errors, vec![], s(&item));
    assert_eq!(f122_leak(common::strict_p_config(), &item, true), expected);
    assert_eq!(f122_leak(common::p_config(), &item, true), expected);
}

// ── F127 ─────────────────────────────────────────────────────────────────────

/// F127 (fixed): a bare `Self` in a bound or where predicate of an impl gave an error with no
/// assumption, which no rule drops, where a type in the self type is at fault.
///
/// Trigger (`Rules::new().primitive().prelude()`): `impl<T> S<T> where T: AsRef<Self> {}` gave the
/// errors `S<T>` (`Resolves(S)`) and `Self` (none); `impl<T: Into<R0>> S1<T> { fn m<Y:
/// AsRef<Self>>(y: Y) {} }` gave `Self` alone (also with `Self` in a where predicate, in a trait
/// impl, or with the type at fault inside the self type: `::p::W<Rel<U>, T>`).
/// Cause: the self type was an entry; a bound that names `Self` cut it, and a type in it whose
/// context has a bound that names a leaked type made `Self` unstable.
/// Fix: first the cut type was an error copied as written, with a position (`self_type`) that the
/// Visitor applied only in an impl's self type (fixtures 9291, 9292). Since the self-type step the
/// self type is no entry: no such error, no position, and the entries are those of the rest of
/// the impl. A visited header still has a type replaced where an entry elsewhere in the impl has
/// its tokens and context (ISSUES #22 i-1).
#[test]
fn f127_a_bare_self_in_a_predicate_has_no_error_of_its_own() {
    // The source, the entries, and the copy with `P<ix>` for an entry.
    let cases: Vec<(&str, Vec<&str>, &str)> = vec![
        // A bound of the impl that names `Self`.
        (
            "impl<T> S<T> where T: ::core::convert::AsRef<Self> {}",
            vec![],
            "impl<T> S<T> where T: ::core::convert::AsRef<Self> {}",
        ),
        (
            "impl<T: ::core::convert::AsRef<Self>, U> ::p::W<Rel<T>, Rel2<U>> {}",
            vec![],
            "impl<T: ::core::convert::AsRef<Self>, U> ::p::W<Rel<T>, Rel2<U>> {}",
        ),
        // A bound that names a leaked type, and `Self` in a method bound, a method where predicate,
        // a trait impl, the where clause of the impl.
        (
            "impl<T: Into<R0>> S1<T> { pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y) {} }",
            vec!["R0"],
            "impl<T: Into<P<0usize>>> S1<T> { pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y) {} }",
        ),
        (
            "impl<T: Into<R0>> ::p::Tr for S1<T> { fn m<Y>(_a: u16) where Y: Fn(&Self) -> u8 {} }",
            vec!["R0"],
            "impl<T: Into<P<0usize>>> ::p::Tr for S1<T> { fn m<Y>(_a: u16) where Y: Fn(&Self) -> u8 {} }",
        ),
        (
            "impl<T, U: Into<R0>> ::p::W<Rel<U>, T> where T: ::core::convert::AsRef<Self> {}",
            vec!["R0"],
            "impl<T, U: Into<P<0usize>>> ::p::W<Rel<U>, T> where T: ::core::convert::AsRef<Self> {}",
        ),
        (
            "impl<'a, T: Into<R0>> ::p::Tr for &'a ::p::W<Rel<T>> { fn m<Y: ::core::convert::AsRef<Self>>(_y: Y) {} }",
            vec!["R0"],
            "impl<'a, T: Into<P<0usize>>> ::p::Tr for &'a ::p::W<Rel<T>> { fn m<Y: ::core::convert::AsRef<Self>>(_y: Y) {} }",
        ),
        // The same type in a method: an entry, which the visitor replaces in the header too.
        (
            "impl<T> S<T> where T: ::core::convert::AsRef<Self> { pub fn f(&self, _x: S<T>) {} }",
            vec!["S<T>"],
            "impl<T> P<0usize> where T: ::core::convert::AsRef<Self> { pub fn f(&self, _x: P<0usize>) {} }",
        ),
        (
            "impl<T: Into<R0>> S1<T> { pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y, _x: S1<T>) {} }",
            vec!["R0", "S1<T>"],
            "impl<T: Into<P<0usize>>> P<1usize> { pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y, _x: P<1usize>) {} }",
        ),
        // `Self::A` as before: its error assumes that the projection names the same type.
        (
            "impl<T: Into<R0>> ::p::Tr for S1<T> { fn m<Y: ::core::convert::AsRef<<Self as ::p::Tr>::A>>(_y: Y) {} }",
            vec!["R0"],
            "impl<T: Into<P<0usize>>> ::p::Tr for S1<T> { fn m<Y: ::core::convert::AsRef<<Self as ::p::Tr>::A>>(_y: Y) {} }",
        ),
    ];
    for (source, entries, copy) in cases {
        let item: Item = parse_str(source).unwrap();
        let entries: Vec<String> = entries
            .iter()
            .map(|entry| t(parse_str(entry).unwrap()))
            .collect();
        let copy: Item = parse_str(copy).unwrap();
        for rule in [common::std_config(), common::std_config().external_crates()] {
            let (errors, found, written) = paths_leak(rule.clone(), Names::Nowhere, &item);
            let self_assoc = source.contains("<Self as");
            assert_eq!(errors.is_empty(), !self_assoc, "{}", source);
            assert_eq!((found, written), (entries.clone(), s(&copy)), "{}", source);
            // (A projection is no path: the helper does not allow it.)
            if !self_assoc {
                assert_paths_promise(rule, &item, source);
            }
        }
    }
}

/// F127's position, a word of a part in the serialized form until the self-type step: refused now.
#[test]
fn f127_the_word_of_the_position_is_refused() {
    let generics = "< 'x , T >";
    assert_parts_refused(
        &[
            ("type (R) 1 whole self_type", "unexpected `self_type`"),
            ("type (R) 1 predicate self_type", "unexpected `self_type`"),
        ],
        generics,
    );
}

/// F127's hole, for the default of a trait parameter that names `Self` (`DefaultNeedsItself`):
/// none. The error is for a type copied as written only in the default of an outermost trait, which
/// the Visitor looks up without `Self`, so it never finds the entry that the type has in a method.
#[test]
fn f127_a_default_that_names_self_is_not_replaced_by_the_entry_of_the_same_type() {
    let item: Item = parse_quote!(
        trait Tr<U = Wrap<Self>> {
            fn f(&self, x: Wrap<Self>) -> U;
        }
    );
    let rule = Rules::new().primitive().prelude();
    let (errors, entries, copy) = paths_leak(rule.clone(), Names::Nowhere, &item);
    assert_eq!(
        errors,
        [(Reason::DefaultNeedsItself, vec!["Wrap".to_string()])]
    );
    assert_eq!(entries, ["Wrap < Self >"]);
    // The default as written, the argument through the entry.
    let expected: Item = parse_quote!(
        trait Tr<U = Wrap<Self>> {
            fn f(&self, x: P<0usize>) -> U;
        }
    );
    assert_eq!(copy, s(&expected));
    // Also with the host that replaces `Self`.
    let mut leaker = Leaker::with_rule(rule);
    let context = common::intern_item(&mut leaker, &item);
    let referrer = leaker.into_referrer().recovered();
    let mut hosted = item.clone();
    common::visitor(&referrer, context, common::placeholder)
        .with_self(parse_quote!(Host))
        .visit_item_mut(&mut hosted);
    let expected: Item = parse_quote!(
        trait Tr<U = Wrap<Host>> {
            fn f(&self, x: P<0usize>) -> U;
        }
    );
    assert_eq!(s(&hosted), s(&expected));
}

/// F127: an impl nested in a scope (`enter_generics` and `visit_item`), copied in a method body and
/// in a `mod`: no error, and the visitor replaces the type of the header that an entry in a method
/// has the tokens and context of (ISSUES #22 i-1).
#[test]
fn f127_an_impl_nested_in_a_scope_has_no_error() {
    let rows = [
        (
            "impl<T: Into<R0>> S1<T> { pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y, _x: S1<T>) {} }",
            "impl<T: Into<P<0usize>>> P<1usize> { pub fn m<Y: ::core::convert::AsRef<Self>>(_y: Y, _x: P<1usize>) {} }",
        ),
        (
            "impl<T: ::core::convert::AsRef<Self>> S<T> { pub fn f(&self, _x: S<T>) {} }",
            "impl<T: ::core::convert::AsRef<Self>> P<0usize> { pub fn f(&self, _x: P<0usize>) {} }",
        ),
    ];
    for (source, expected) in rows {
        let item: Item = parse_str(source).unwrap();
        for nest in NESTS {
            let (copy, _, _) = nested_run(common::std_leaker(), nest, &item, true, true);
            let expected: Item = parse_str(expected).unwrap();
            assert_eq!(s(&copy), s(&expected), "{:?}: {}", nest, source);
        }
    }
}

/// F132 (fixed): rustc counts the lifetimes of each input apart, so the host that the copy writes
/// for `Self` breaks the elision of `Fn(Self, &'a u8) -> &u8` although it only names `'a`, which
/// the inputs keep (E0106).
///
/// Trigger: `pub struct S<'a, T>(pub T, pub &'a u8) where T: Fn(Self, &'a u8) -> &u8;` with the
/// host `S<'a, T>` (also a field `fn(Self, &'a u8) -> &u8`). With `pub Rel<Self>` the entry was
/// `SelfRequirement::Public`, and crate A's impl wrote `S<'a, T>` for `Self` (E0106).
/// Fix: `Elision::added_by_self()` leaves the kept lifetime out only in the input that names it,
/// and the visitor names the output with it where it is in two inputs (`-> &'a u8`). `Rel<Self>`
/// keeps `SelfRequirement::Type`.
#[test]
fn f132_the_host_for_self_counts_the_lifetimes_of_each_input_apart() {
    let rule = Rules::new().primitive().prelude();
    let rows: [(ItemStruct, WherePredicate); 2] = [
        (
            parse_quote!(
                pub struct S<'a, T>(pub T, pub &'a u8)
                where
                    T: Fn(Self, &'a u8) -> &u8;
            ),
            parse_quote!(T: Fn(::p::S<'a, T>, &'a u8) -> &'a u8),
        ),
        // One input that names `'a` twice: elision is kept.
        (
            parse_quote!(
                pub struct S<'a, T>(pub T, pub &'a u8)
                where
                    T: Fn((Self, &'a u8)) -> &u8;
            ),
            parse_quote!(T: Fn((::p::S<'a, T>, &'a u8)) -> &u8),
        ),
    ];
    for (item, expected) in rows {
        let (copy, errors, reported, _) = copied_under(rule.clone(), &item, None);
        assert_eq!((copy, errors.len(), reported), (s(&expected), 0, 0));
    }
    // The entry of a `pub` item's own `Self` is for the item's type, not for `()`; where `Self` is
    // in the input that keeps `'a`, it stays `Public`.
    for (predicate, selves) in [
        (quote!(T: Fn(Self, &'a u8) -> &u8), "Self = S < 'a , T >"),
        (
            quote!(T: Fn((Self, &'a u8)) -> &u8),
            "Self pub = S < 'a , T >",
        ),
    ] {
        let item: ItemStruct =
            parse_quote!(pub struct S<'a, T>(pub T, pub &'a u8, pub Rel<Self>) where #predicate;);
        let (_, _, _, found) = copied_under(rule.clone(), &item, None);
        assert_eq!(found, [selves], "{}", predicate);
    }
}

/// F133 (fixed): an output whose elided lifetime a path hides (`-> Ref<u8>`) was no elided output.
///
/// Trigger: `pub struct S<'a, T>(pub T, pub &'a u8, pub Rel<Self>) where T: Fn(Iter<u8>, Self) ->
/// Ref<u8>;`: `Rel<Self>` was `SelfRequirement::Public`, so crate A's impl wrote `S<'a, T>` for
/// `Self` (E0106, no error). Without the entry, the copy with a host was E0106 in crate B, also
/// with no error.
/// Fix: a path in the output that may hide a lifetime counts as an elided output for the copy of
/// `Self` (`Elision::output_hidden`): the entry keeps `Self`, and `Self` in such a signature is
/// F128's error. The copy names the lifetime in the output where the path is a std type with one
/// lifetime parameter (`ONE_LIFETIME`); else `finish()` reports the error where a host is written.
#[test]
fn f133_an_output_whose_elided_lifetime_a_path_hides_is_named_for_the_host() {
    let item: ItemStruct = parse_quote!(
        pub struct S<'a, T>(pub T, pub &'a u8, pub Rel<Self>)
        where
            T: Fn(::core::slice::Iter<u8>, Self) -> ::core::cell::Ref<u8>;
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude().std_crates());
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer();
    let (_, _, context) = referrer.iter().next().unwrap();
    assert!(matches!(context.self_ty, Some(SelfRequirement::Type(_))));
    let rows: [(WherePredicate, WherePredicate, usize); 5] = [
        (
            parse_quote!(T: Fn(::core::slice::Iter<u8>, Self) -> ::core::cell::Ref<u8>),
            parse_quote!(T: for<'__tl_h0> Fn(::core::slice::Iter<'__tl_h0, u8>, ::p::S<'a, T>) -> ::core::cell::Ref<'__tl_h0, u8>),
            0,
        ),
        // The lifetime that the inputs name, or their one elided lifetime.
        (
            parse_quote!(T: Fn(&'a u8, Self) -> ::core::cell::Ref<u8>),
            parse_quote!(T: Fn(&'a u8, ::p::S<'a, T>) -> ::core::cell::Ref<'a, u8>),
            0,
        ),
        (
            parse_quote!(T: Fn(&u8, Self) -> (::core::str::Chars, &u8)),
            parse_quote!(T: for<'__tl_e0> Fn(&'__tl_e0 u8, ::p::S<'a, T>) -> (::core::str::Chars<'__tl_e0>, &'__tl_e0 u8)),
            0,
        ),
        // A path that may have no lifetime (E0107 if the copy gave it one): `finish()` reports.
        (
            parse_quote!(T: Fn(&u8, Self) -> ::p::Wrapper<u8>),
            parse_quote!(T: Fn(&u8, ::p::S<'a, T>) -> ::p::Wrapper<u8>),
            1,
        ),
        // No lifetime in the inputs: the item is E0106 by itself.
        (
            parse_quote!(T: Fn(u8, Self) -> ::core::cell::Ref<u8>),
            parse_quote!(T: Fn(u8, ::p::S<'a, T>) -> ::core::cell::Ref<u8>),
            0,
        ),
    ];
    for (predicate, expected, reported) in rows {
        let item: ItemStruct =
            parse_quote!(pub struct S<'a, T>(pub T, pub &'a u8) where #predicate;);
        let (copy, _, n, _) = copied_under(hosted_rule(), &item, None);
        assert_eq!((copy, n), (s(&expected), reported), "{}", s(&predicate));
    }
    // A field: the function pointer is leaked whole, with the host.
    let item: ItemStruct = parse_quote!(
        pub struct S<'a>(
            pub &'a u8,
            pub fn(::core::slice::Iter<u8>, Self) -> ::core::cell::Ref<u8>,
        );
    );
    let (_, _, n, selves) = copied_under(hosted_rule(), &item, None);
    assert_eq!((selves.len(), n), (1, 0));
}

/// F134 (fixed): the copy named an elided lifetime with `for<'e>` on a bound in a where predicate
/// that has `for<'x>` (E0316).
///
/// Trigger: `where for<'x> T: Fn(&Self) -> &u8 + AsRef<&'x u8>` with a host that has a lifetime
/// (F23's naming), a path that hides the lifetime (Fix 1 gave up), or a `Substitute` that writes an
/// argument with a lifetime (F69).
/// Fix: the predicate declares what the copy binds on its bounds (`merge_binders()`); the same name
/// from two bounds is one lifetime there.
#[test]
fn f134_a_bound_in_a_for_predicate_has_no_binder_of_its_own() {
    let rows: [(WherePredicate, WherePredicate); 2] = [
        (
            parse_quote!(for<'x> T: Fn(&Self) -> &u8 + ::core::convert::AsRef<&'x u8>),
            parse_quote!(for<'x, '__tl_e0> T: Fn(&'__tl_e0 ::p::S<'a, T>) -> &'__tl_e0 u8 + ::core::convert::AsRef<&'x u8>),
        ),
        (
            parse_quote!(for<'x> T: Fn(&Self) -> &u8 + Fn(&Self, u16) -> &u8 + ::core::convert::AsRef<&'x u8>),
            parse_quote!(for<'x, '__tl_e0> T: Fn(&'__tl_e0 ::p::S<'a, T>) -> &'__tl_e0 u8 + Fn(&'__tl_e0 ::p::S<'a, T>, u16) -> &'__tl_e0 u8 + ::core::convert::AsRef<&'x u8>),
        ),
    ];
    for (predicate, expected) in rows {
        let item: ItemStruct =
            parse_quote!(pub struct S<'a, T>(pub T, pub &'a u8) where #predicate;);
        let (copy, _, n, _) = copied_under(hosted_rule(), &item, None);
        assert_eq!((copy, n), (s(&expected), 0), "{}", s(&predicate));
    }
    // The `Substitute` of `complete_args()` writes an argument with a lifetime.
    let tr: ItemTrait = parse_quote! {
        trait Tr<K> {
            fn f<F>(&self) where for<'x> F: Fn(&u8, K) -> &u8 + ::core::convert::AsRef<&'x u8>;
        }
    };
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&tr);
    let referrer = leaker.into_referrer();
    let given: Vec<GenericArgument> = vec![parse_quote!(&'static u16)];
    let mut substitute = referrer
        .complete_args(context, &given, common::test_projection())
        .unwrap();
    let mut item: TraitItem = tr.items[0].clone();
    substitute.visit_trait_item_mut(&mut item);
    let text = s(&item);
    assert!(text.contains("for < 'x , '__tl_s0 > F :"), "{}", text);
    let _ = referrer.finish();
}

/// The rule of the tests of the host: the absolute paths are allowed.
fn hosted_rule() -> Rules {
    Rules::new()
        .primitive()
        .prelude()
        .std_crates()
        .external_crates()
}

/// The struct `item` analyzed under `rule`, its copy written with the host `::p::S<'a, T>` after
/// `assume` (if any): the where predicates' texts, the errors' syntax and assumptions, what
/// `finish()` reports, and the entries' `Self` (`common::selfs()`).
fn copied_under<R: Allow>(
    rule: R,
    item: &ItemStruct,
    assume: Option<fn(&Assumption) -> bool>,
) -> (String, Vec<String>, usize, Vec<String>) {
    let mut leaker = Leaker::with_rule(rule);
    let context = leaker.intern_struct(item);
    let mut referrer = leaker.into_referrer();
    if let Some(assume) = assume {
        referrer = referrer.assume(assume);
    }
    // The tokens give the same Referrer.
    let again: Referrer = parse2(quote!(#referrer)).unwrap();
    assert_eq!(again, referrer);
    let errors = (referrer.errors().iter())
        .map(|error| {
            format!(
                "{} {:?}",
                error.syntax,
                error.assumptions.iter().map(s).collect::<Vec<_>>()
            )
        })
        .collect();
    let selves = common::selfs(&referrer);
    let mut copy = item.clone();
    referrer
        .visitor(context, common::test_projection())
        .with_self(parse_quote!(::p::S<'a, T>))
        .visit_item_struct_mut(&mut copy);
    let reported = referrer.finish().map_or_else(|errors| errors.len(), |()| 0);
    let predicates = (copy.generics.where_clause).map_or_else(String::new, |w| s(&w.predicates));
    (predicates, errors, reported, selves)
}

/// F133, the remedy: a path in the output of a signature whose elision the host for `Self` breaks,
/// and whose type the Leaker does not know to have no lifetime parameter, is an
/// `Assumption::NoLifetimes` of the error of `Self`. The copy writes it as written, and `finish()`
/// reports the error where the visitor wrote the host, unless a rule vouches for it, to the Leaker
/// or in `assume()`. A path the Leaker's rule vouches for is no candidate in the inputs either (Fix
/// 1 names the one left), and the Referrer keeps it (`no_lifetimes [..]`). A path that the copy
/// leaks needs no promise. The prelude rule vouches for `Option<&u8>`.
#[test]
fn f133_a_path_in_the_output_that_a_rule_vouches_for_hides_no_lifetime() {
    let vouch: fn(&Assumption) -> bool = |a| *a == Assumption::NoLifetimes(parse_quote!(::p::Wrap));
    let output: ItemStruct = parse_quote!(
        pub struct S<'a, T>(pub T, pub &'a u8)
        where
            T: Fn(&u8, Self) -> ::p::Wrap<u8>;
    );
    let written = "T : Fn (& u8 , :: p :: S < 'a , T >) -> :: p :: Wrap < u8 >";
    // The error assumes it; `assume()` or the Leaker's rule vouches for it.
    let (copy, errors, reported, _) = copied_under(hosted_rule(), &output, None);
    assert_eq!(
        (&copy[..], errors, reported),
        (written, vec!["Self [\":: p :: Wrap\"]".to_string()], 1)
    );
    let (copy, errors, reported, _) = copied_under(hosted_rule(), &output, Some(vouch));
    assert_eq!((&copy[..], errors.len(), reported), (written, 0, 0));
    let (copy, errors, reported, _) = copied_under(hosted_rule().or_if(vouch), &output, None);
    assert_eq!((&copy[..], errors.len(), reported), (written, 0, 0));
    // A `pub` struct whose impls write its type for `Self`, where the rule vouches for the path.
    let public: ItemStruct = parse_quote!(
        pub struct S<'a, T>(pub T, pub &'a u8, pub Rel<Self>)
        where
            T: Fn(::core::slice::Iter<u8>, Self) -> ::p::Wrap<u8>;
    );
    let (_, _, _, selves) = copied_under(hosted_rule(), &public, None);
    let (_, _, _, vouched) = copied_under(hosted_rule().or_if(vouch), &public, None);
    assert_eq!(selves, ["Self = S < 'a , T >"]);
    assert_eq!(vouched, ["Self pub = S < 'a , T >"]);
    // In the inputs, the path that the Leaker's rule vouches for hides none: `Lines` does.
    let input: ItemStruct = parse_quote!(
        pub struct S<'a, T>(pub T, pub &'a u8)
        where
            T: Fn(::p::Wrap<u8>, ::core::str::Lines, Self) -> &u8;
    );
    let (copy, _, reported, _) = copied_under(hosted_rule().or_if(vouch), &input, None);
    let named = "T : for < '__tl_h0 > Fn (:: p :: Wrap < u8 > , :: core :: str :: Lines < '__tl_h0 > , :: p :: S < 'a , T >) -> & '__tl_h0 u8";
    assert_eq!((&copy[..], reported), (named, 0));
    let (copy, _, reported, _) = copied_under(hosted_rule(), &input, None);
    assert_eq!(reported, 1, "{}", copy);
    // A path that the copy leaks: crate A's impl writes its type alone, which has no elided
    // lifetime.
    let entry: ItemStruct = parse_quote!(
        pub struct S<'a, T>(pub T, pub &'a u8)
        where
            T: Fn(::core::slice::Iter<u8>, Self) -> (&u8, Rel<u8>);
    );
    let (copy, errors, reported, _) = copied_under(hosted_rule(), &entry, None);
    assert_eq!(
        (errors, reported),
        (vec!["Self [\"Rel\"]".to_string()], 0),
        "{}",
        copy
    );
    assert!(
        copy.starts_with("T : for < '__tl_h0 > Fn (:: core :: slice :: Iter < '__tl_h0 , u8 >"),
        "{}",
        copy
    );
    // `Option<&u8>`: the prelude rule vouches for `Option`, else the error assumes it.
    let option: ItemStruct = parse_quote!(
        pub struct S<'a, T>(pub T, pub &'a u8)
        where
            T: Fn(&u8, Self) -> Option<&u8>;
    );
    let (_, errors, _, _) = copied_under(hosted_rule(), &option, None);
    assert!(errors.is_empty(), "{:?}", errors);
    let (_, errors, _, _) = copied_under(Rules::new().primitive(), &option, None);
    assert!(
        errors.contains(&"Self [\"Option\"]".to_string()),
        "{:?}",
        errors
    );
    // A std type without a lifetime parameter needs no promise (written as written by a rule that
    // vouches no `NoLifetimes`); one with a lifetime parameter does.
    let rule = || Rules::new().primitive().prelude().external_crates();
    let outputs: [(Type, &[&str]); 5] = [
        (parse_quote!(::std::collections::HashMap<u8, u8>), &[]),
        (parse_quote!(::alloc::collections::BTreeMap<u8, u8>), &[]),
        (parse_quote!(::std::sync::Mutex<u8>), &[]),
        (parse_quote!(::std::time::Instant), &[]),
        (
            parse_quote!(::std::sync::MutexGuard<u8>),
            &["Self [\":: std :: sync :: MutexGuard\"]"],
        ),
    ];
    for (output, expected) in &outputs {
        let item: ItemStruct = parse_quote!(
            pub struct S<'a, T>(pub T, pub &'a u8) where T: Fn(&u8, Self) -> #output;
        );
        let (_, errors, _, _) = copied_under(rule(), &item, None);
        assert_eq!(errors, *expected, "{}", s(output));
    }
    // The paths that a rule vouched for are written after the removed entries; the parser refuses
    // an empty list and a path with arguments.
    let mut leaker = Leaker::with_rule(hosted_rule().or_if(vouch));
    leaker.intern_struct(&input);
    let referrer = leaker.into_referrer();
    let text = quote!(#referrer).to_string();
    assert!(text.contains("no_lifetimes [:: p :: Wrap]"), "{}", text);
    for list in ["no_lifetimes []", "no_lifetimes [a < b >]"] {
        let tokens = format!("\"{}\" {} ()", common::format_tag(), list);
        assert!(parse_str::<Referrer>(&tokens).is_err(), "{}", tokens);
    }
}

/// Fix 1 and projections (owner, 2026-11-25): `T::A` and `<Q as Tr>::A` in the inputs hide no
/// lifetime of their own (a GAT's lifetime cannot be elided, E0107), as in the output, nor do the
/// paths in `Q` and in the arguments where crate A builds the item: rustc counts what they hide,
/// but the output cannot take it (E0582), and a second one is E0106. So the copy names the
/// lifetime that the one other path hides, and `Fn(T::A, Self) -> &u8` is no error (E0106 in
/// crate A), nor `Fn(<Iter<u8> as Tr>::A, Self) -> &u8` (E0582).
#[test]
fn fix1_a_projection_in_the_inputs_hides_no_lifetime_of_its_own() {
    let named: [(WherePredicate, WherePredicate); 4] = [
        (
            parse_quote!(T: Fn(U::A, ::core::slice::Iter<u8>, Self) -> &u8),
            parse_quote!(T: for<'__tl_h0> Fn(U::A, ::core::slice::Iter<'__tl_h0, u8>, ::p::S<'a, T>) -> &'__tl_h0 u8),
        ),
        (
            parse_quote!(T: Fn(<U as ::p::Tr>::A, ::core::slice::Iter<u8>, Self) -> &u8),
            parse_quote!(T: for<'__tl_h0> Fn(<U as ::p::Tr>::A, ::core::slice::Iter<'__tl_h0, u8>, ::p::S<'a, T>) -> &'__tl_h0 u8),
        ),
        // A GAT with arguments; a generic as the argument of the trait.
        (
            parse_quote!(T: Fn(U::C<u8>, ::core::slice::Iter<u8>, Self) -> &u8),
            parse_quote!(T: for<'__tl_h0> Fn(U::C<u8>, ::core::slice::Iter<'__tl_h0, u8>, ::p::S<'a, T>) -> &'__tl_h0 u8),
        ),
        (
            parse_quote!(T: Fn(<u8 as ::p::Tr2<U>>::A, ::core::slice::Iter<u8>, Self) -> &u8),
            parse_quote!(T: for<'__tl_h0> Fn(<u8 as ::p::Tr2<U>>::A, ::core::slice::Iter<'__tl_h0, u8>, ::p::S<'a, T>) -> &'__tl_h0 u8),
        ),
    ];
    let item = |predicate: &WherePredicate| -> ItemStruct {
        parse_quote!(pub struct S<'a, T, U>(pub T, pub &'a u8, pub U) where #predicate;)
    };
    for (predicate, expected) in &named {
        let (copy, errors, reported, _) = copied_under(hosted_rule(), &item(predicate), None);
        assert_eq!(
            (copy, errors, reported),
            (s(expected), vec!["Self []".to_string()], 0),
            "{}",
            s(predicate)
        );
    }
    // The help names that path too.
    let mut leaker = Leaker::with_rule(hosted_rule());
    leaker.intern_struct(&item(&named[0].0));
    let referrer = leaker.into_referrer();
    let help = &referrer.errors()[0].help.as_ref().unwrap().1;
    assert_eq!(
        help,
        "name the lifetime that `::core::slice::Iter<u8>` hides: \
         `for<'r> Fn(U::A, ::core::slice::Iter<'r, u8>, Self) -> &'r u8`"
    );
    // A path in `Q` or in an argument is no candidate: `::p::Bar` is the one.
    for projection in [
        quote!(<::p::Wrap<u8> as ::p::Tr>::A),
        quote!(<u8 as ::p::Tr2<::p::Wrap<u8>>>::A),
        quote!(U::C<::p::Wrap<u8>>),
    ] {
        let predicate: WherePredicate = parse_quote!(T: Fn(#projection, ::p::Bar, Self) -> &u8);
        let expected: WherePredicate = parse_quote!(
            T: for<'__tl_h0> Fn(#projection, ::p::Bar<'__tl_h0>, ::p::S<'a, T>) -> &'__tl_h0 u8
        );
        let (copy, _, reported, _) = copied_under(hosted_rule(), &item(&predicate), None);
        assert_eq!((copy, reported), (s(&expected), 0));
    }
    // No other path: the inputs have no lifetime that the output can take.
    for inputs in [
        quote!(U::A, Self),
        quote!(<::core::slice::Iter<u8> as ::p::Tr>::A, Self),
        quote!(U::C<::core::slice::Iter<u8>>, Self),
    ] {
        let alone: WherePredicate = parse_quote!(T: Fn(#inputs) -> &u8);
        let (_, errors, reported, _) = copied_under(hosted_rule(), &item(&alone), None);
        assert_eq!((errors.len(), reported), (0, 0), "{}", inputs);
    }
}

/// Fix 1 and projections in the output: the paths in `Q` and in the arguments of a projection may
/// hide the lifetime that the output takes (`-> <Iter<u8> as Tr>::A`), as a path there does
/// (F133). Before, the scan stopped at the projection: no error, the copy with a host was E0106 in
/// crate B, and the impl of crate A wrote `S<'a, T>` for `Self` there for a `pub` struct (E0106 in
/// crate A, rustc stable and 1.56).
#[test]
fn fix1_the_paths_in_a_projection_of_the_output_may_hide_its_lifetime() {
    let rows: [(WherePredicate, WherePredicate, &[&str], usize); 3] = [
        (
            parse_quote!(T: Fn(&u8, Self) -> <::core::slice::Iter<u8> as ::p::Tr>::A),
            parse_quote!(T: for<'__tl_h0> Fn(&'__tl_h0 u8, ::p::S<'a, T>) -> <::core::slice::Iter<'__tl_h0, u8> as ::p::Tr>::A),
            &["Self []"],
            0,
        ),
        (
            parse_quote!(T: Fn(&u8, Self) -> U::C<::core::slice::Iter<u8>>),
            parse_quote!(T: for<'__tl_h0> Fn(&'__tl_h0 u8, ::p::S<'a, T>) -> U::C<::core::slice::Iter<'__tl_h0, u8>>),
            &["Self []"],
            0,
        ),
        // A path that may have no lifetime: the error assumes it.
        (
            parse_quote!(T: Fn(&u8, Self) -> <::p::Wrap<u8> as ::p::Tr>::A),
            parse_quote!(T: Fn(&u8, ::p::S<'a, T>) -> <::p::Wrap<u8> as ::p::Tr>::A),
            &["Self [\":: p :: Wrap\"]"],
            1,
        ),
    ];
    for (predicate, expected, errors, reported) in &rows {
        let item: ItemStruct =
            parse_quote!(pub struct S<'a, T, U>(pub T, pub &'a u8, pub U) where #predicate;);
        let (copy, got, n, _) = copied_under(hosted_rule(), &item, None);
        assert_eq!(
            (copy, got, n),
            (
                s(expected),
                errors.iter().map(|e| e.to_string()).collect(),
                *reported
            )
        );
    }
    // The impls of crate A keep `Self` there.
    let item: ItemStruct = parse_quote!(
        pub struct S<'a, T>(pub T, pub &'a u8, pub Rel<Self>)
        where
            T: Fn(&u8, Self) -> <::core::slice::Iter<u8> as ::p::Tr>::A;
    );
    let (_, _, _, selves) = copied_under(hosted_rule(), &item, None);
    assert_eq!(selves, ["Self = S < 'a , T >"]);
}

/// Fix 1 and entries (owner, 2026-11-25): a path that the copy replaces by an entry hides no
/// lifetime, as the impl of crate A writes its type alone (E0106 there if it hid one). So the copy
/// names the lifetime that the one path that it writes as written hides. With none left, the
/// inputs had no lifetime to give (E0106 in crate A): the error does not count either.
#[test]
fn fix1_a_path_that_the_copy_leaks_hides_no_lifetime() {
    let item = |inputs: proc_macro2::TokenStream| -> ItemStruct {
        parse_quote!(pub struct S<'a, T>(pub T, pub &'a u8) where T: Fn(#inputs) -> &u8;)
    };
    // The inputs, and whether `finish()` reports the error.
    let rows: [(proc_macro2::TokenStream, usize); 5] = [
        (quote!(Rel<u8>, ::p::Bar, Self), 0),
        // Two paths are left.
        (quote!(Rel<u8>, ::p::Wrap<u8>, ::p::Bar, Self), 1),
        (quote!(::p::Wrap<Rel<u8>>, ::p::Bar, Self), 1),
        // None is left.
        (quote!(Rel<u8>, Self), 0),
        (quote!(Rel<::core::slice::Iter<u8>>, Self), 0),
    ];
    for (n, (inputs, reported)) in rows.iter().enumerate() {
        let (copy, errors, got, _) = copied_under(hosted_rule(), &item(inputs.clone()), None);
        let errors = (errors, got);
        assert_eq!(errors, (vec!["Self []".to_string()], *reported), "{}", copy);
        // Only the first is named.
        assert_eq!(copy.contains("for < '__tl_h0 >"), n == 0, "{}", copy);
    }
    let (copy, _, _, _) = copied_under(hosted_rule(), &item(rows[0].0.clone()), None);
    assert!(
        copy.ends_with(", :: p :: Bar < '__tl_h0 > , :: p :: S < 'a , T >) -> & '__tl_h0 u8"),
        "{}",
        copy
    );
}

/// Fix 1 and std types (owner, 2026-11-25): a std type of one lifetime parameter written without
/// it (`Iter<u8>`) has the one lifetime of the inputs where crate A builds the item, so the other
/// paths hide none. The Leaker and the copy agree: the help names it, the error assumes what the
/// output needs (`Assumption::NoLifetimes`), and the copy names it. Two such types: the item is
/// E0106 in crate A, and the copy gives up, as next to what the scan cannot tell.
#[test]
fn fix1_a_std_type_of_one_lifetime_is_the_path_that_hides_it() {
    let item = |inputs: proc_macro2::TokenStream, output: proc_macro2::TokenStream| {
        let item: ItemStruct =
            parse_quote!(pub struct S<'a, T>(pub T, pub &'a u8) where T: Fn(#inputs) -> #output;);
        item
    };
    let one = quote!(::core::slice::Iter<u8>, ::p::Bar, Self);
    let (copy, errors, reported, _) =
        copied_under(hosted_rule(), &item(one.clone(), quote!(&u8)), None);
    let named = "T : for < '__tl_h0 > Fn (:: core :: slice :: Iter < '__tl_h0 , u8 > , :: p :: Bar , :: p :: S < 'a , T >) -> & '__tl_h0 u8";
    assert_eq!(
        (&copy[..], errors, reported),
        (named, vec!["Self []".to_string()], 0)
    );
    let mut leaker = Leaker::with_rule(hosted_rule());
    leaker.intern_struct(&item(one.clone(), quote!(&u8)));
    let referrer = leaker.into_referrer();
    let help = &referrer.errors()[0].help.as_ref().unwrap().1;
    assert_eq!(
        help,
        "name the lifetime that `::core::slice::Iter<u8>` hides: \
         `for<'r> Fn(::core::slice::Iter<'r, u8>, ::p::Bar, Self) -> &'r u8`"
    );
    // A path in the output: the error assumes it, and a rule may vouch for it.
    let output = item(one, quote!((&u8, ::p::Out<u8>)));
    let (_, errors, reported, _) = copied_under(hosted_rule(), &output, None);
    assert_eq!(
        (errors, reported),
        (vec!["Self [\":: p :: Out\"]".to_string()], 1)
    );
    let vouch: fn(&Assumption) -> bool = |a| *a == Assumption::NoLifetimes(parse_quote!(::p::Out));
    let (_, errors, reported, _) = copied_under(hosted_rule(), &output, Some(vouch));
    assert_eq!((errors.len(), reported), (0, 0));
    // Two such types, or what the scan cannot tell: the copy gives up.
    for inputs in [
        quote!(::core::slice::Iter<u8>, ::core::str::Chars, ::p::Bar, Self),
        quote!(
            ::core::slice::Iter<u8>,
            ::std::boxed::Box<dyn ::p::Tr>,
            Self
        ),
    ] {
        let (copy, errors, reported, _) =
            copied_under(hosted_rule(), &item(inputs, quote!(&u8)), None);
        assert_eq!((errors.len(), reported), (1, 1), "{}", copy);
    }
}

// ── F129 ─────────────────────────────────────────────────────────────────────

/// F129 (fixed): a name in a pattern that is no binding (a const) was not read.
///
/// Trigger: `struct S<T>([Rel<T>; match 0 { FOO => 1, _ => 2 }])` had the entry `Rel<T>` alone,
/// and the copy wrote `FOO` as it is: a new binding where the Referrer's crate has no `FOO`.
/// Cause: syn's walk of a pattern reads no path. Fix: the walk reads the name as a value's path,
/// as the walk of a value does, and makes the bindings itself.
#[test]
fn f129_a_name_in_a_pattern_that_is_no_binding_is_read() {
    let found = |check_values: bool, item: &Item| {
        let rule = Rules::new().external_crates().primitive().prelude();
        let (errors, entries, _) = leaked_copy(rule, check_values, item);
        (errors, entries)
    };
    // A const in a pattern: the array is the entry.
    let read: Vec<Expr> = vec![
        parse_quote!(match 0 {
            FOO => 1,
            _ => 2,
        }),
        parse_quote!(match Some(0) {
            Some(FOO | 7) => 1,
            _ => 2,
        }),
        parse_quote!(if let FOO = 0 { 1 } else { 2 }),
        parse_quote!({
            let x = 0;
            match x {
                n @ FOO => n,
                _ => 2,
            }
        }),
    ];
    // Bindings, and a const that the block declares: `Rel<T>` alone.
    let local: Vec<Expr> = vec![
        parse_quote!(match 0 {
            n => n,
        }),
        parse_quote!(match 0 {
            ref n => *n,
        }),
        parse_quote!({
            const FOO: usize = 0;
            match 0 {
                FOO => 1,
                _ => 2,
            }
        }),
        parse_quote!({
            let n = 1;
            let m = n;
            m
        }),
    ];
    for check_values in [false, true] {
        for len in &read {
            let item: Item = parse_quote!(struct S<T>([Rel<T>; #len]););
            let array: Type = parse_quote!([Rel<T>; #len]);
            assert_eq!(
                found(check_values, &item),
                (vec![], vec![s(&array).replace(' ', "")]),
                "{}, check_values {}",
                s(len),
                check_values
            );
        }
        for len in &local {
            let item: Item = parse_quote!(struct S<T>([Rel<T>; #len]););
            assert_eq!(
                found(check_values, &item),
                (vec![], vec!["Rel<T>".to_string()]),
                "{}, check_values {}",
                s(len),
                check_values
            );
        }
        // In a const argument of a bound the name is an error, as a relative path there is.
        let item: Item = parse_quote! {
            struct S<T>(Rel<T>) where T: ::p::Tr<{ match 0 { FOO => 1, _ => 2 } }>;
        };
        assert_eq!(
            found(check_values, &item),
            (
                vec![(Reason::NotAType, "FOO".to_string())],
                vec!["Rel<T>".to_string()]
            ),
            "a const argument of a bound, check_values {}",
            check_values
        );
        // A parameter of a method is not read: it is no expression of a type.
        let item: Item = parse_quote! {
            trait Tr {
                fn f(&self, X: u8) -> Rel;
            }
        };
        assert_eq!(
            found(check_values, &item),
            (vec![], vec!["Rel".to_string()]),
            "a parameter, check_values {}",
            check_values
        );
    }
}

// ── F130 ─────────────────────────────────────────────────────────────────────

/// F130 (fixed): a label at the top of an array length was no local: the array was the entry.
///
/// Trigger: `struct S<T>([Rel<T>; 'a: { break 'a 1 }])` leaked the whole array, while
/// `[Rel<T>; { 'a: { break 'a 1 } }]` leaked `Rel<T>`. Cause: the names of an expression had no
/// scope at its top, so the label was not declared. Fix: the expression of a type has a scope. No
/// build shows it: the entry was needless, not wrong.
#[test]
fn f130_a_label_at_the_top_of_an_array_length_is_local() {
    let lengths: Vec<Expr> = vec![
        parse_quote!('a: { break 'a 1 }),
        parse_quote!('a: loop {
            break 'a 1;
        }),
        parse_quote!({
            'a: {
                break 'a 1;
            }
        }),
    ];
    for len in &lengths {
        let item: Item = parse_quote!(struct S<T>([Rel<T>; #len]););
        let rule = Rules::new().external_crates().primitive().prelude();
        let copy: Item = parse_quote!(struct S<T>([P<0usize>; #len]););
        assert_eq!(
            leaked_copy(rule, false, &item),
            (
                vec![],
                vec!["Rel<T>".to_string()],
                s(&copy).replace(' ', "")
            ),
            "{}",
            s(len)
        );
    }
}

// ── F131 ─────────────────────────────────────────────────────────────────────

/// F131 (fixed): a `Substitute` wrote the type argument of a parameter for its name in an
/// expression, as a const: `f(K)` became `f({ u8 })` for `K` given `u8`.
///
/// Trigger: `trait Tr<K> { fn get(&self, a: [u8; { const K: usize = 3; K }]); }` implemented as
/// `Tr<u8>`: the signature was `[u8; { const K: usize = 3; { u8 } }]` (E0423). A type parameter is
/// no value, so a name there is a local or a const that hides it. Cause: an argument of one
/// identifier was taken for a bare const argument. Fix: a `Substitute` writes only a const there.
#[test]
fn f131_a_substitute_writes_no_type_for_a_name_in_an_expression() {
    let generics: Generics = parse_quote!(<K, V, const N: usize>);
    let given = arguments(&["u8", "Vec<u8>", "3"]);
    for (body, expected) in [
        ("let K = 1u8; f(K)", "let K = 1u8; f(K)"),
        ("const K: u8 = 1; f({ K })", "const K: u8 = 1; f({ K })"),
        ("f(N)", "f({ 3 })"),
        ("[K::default(); N]", "[<u8>::default(); { 3 }]"),
    ] {
        let item = |body: &str| -> ImplItemFn {
            parse_str(&format!("fn get(&self) -> u8 {{ {} }}", body)).unwrap()
        };
        let mut written = item(body);
        let mut substitute = common::substitute_for(&generics, &given).unwrap();
        substitute.visit_impl_item_fn_mut(&mut written);
        assert_eq!(s(&written), s(&item(expected)), "{}", body);
    }
    // The signature of the trait, for `Tr<u8>`.
    let mut sig: Signature = parse_quote!(fn get(&self, a: [u8; { const K: usize = 3; K }]));
    let expected = sig.clone();
    let mut substitute = common::substitute_for(&generics, &given).unwrap();
    substitute.visit_signature_mut(&mut sig);
    assert_eq!(s(&sig), s(&expected));
}

/// F137 (fixed): an output whose elided lifetime a path may hide (`-> Ref<u8>`) was no elided
/// output for a leaked type in the inputs.
///
/// Trigger: `pub struct S<'a, T: 'a>(pub &'a T, pub fn(&u8, Rel<T>) -> ::core::cell::Ref<u8>);`:
/// the entry `Rel<T>` names `'a` in its projection, so `&u8` was no longer the only lifetime of the
/// inputs (E0106, no error). Also for `dyn Fn(..)`, a bound, a method, and a binder lifetime that
/// only the entry keeps (`for<'x> fn(Rel<&'x u8>) -> Ref<u8>`, E0581).
/// Fix: such an output counts as elided where a leaked type adds lifetimes: the holder is leaked
/// whole, else it is an error. Not where the rule vouches that the path has no lifetime
/// (`Assumption::NoLifetimes`), nor for a path that the copy leaks too (relative, or optional
/// outside a predicate), nor where the inputs hold no lifetime. Elision counts no lifetime of an
/// `impl Trait` argument (rustc).
#[test]
fn f137_a_path_that_may_hide_the_lifetime_of_an_output_counts_for_a_leaked_type() {
    let wrap = |assumption: &Assumption| matches!(assumption, Assumption::NoLifetimes(path) if s(path) == ":: p :: Wrap");
    let rule = || {
        Rules::new()
            .primitive()
            .prelude()
            .std_crates()
            .external_crates()
            .or_if(wrap)
    };
    // The entries (without spaces) and the errors (reason and syntax) of each item.
    let rows: Vec<(Item, &[&str], &[&str])> = vec![
        (
            parse_quote!(
                pub struct S<'a, T: 'a>(pub &'a T, pub fn(&u8, Rel<T>) -> ::core::cell::Ref<u8>);
            ),
            &["fn(&u8,Rel<T>)->::core::cell::Ref<u8>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a>(pub &'a T, pub Box<dyn Fn(&u8, Rel<T>) -> ::p::Unsure<u8>>);
            ),
            &["dynFn(&u8,Rel<T>)->::p::Unsure<u8>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a>(
                    pub &'a T,
                    pub for<'x> fn(Rel<&'x u8>) -> ::core::cell::Ref<u8>,
                );
            ),
            &["for<'x>fn(Rel<&'xu8>)->::core::cell::Ref<u8>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a, F>(pub &'a T, pub F)
                where
                    F: Fn(&u8, Rel<T>) -> ::core::cell::Ref<u8>;
            ),
            &[],
            &["ElidedLifetime Rel < T >"],
        ),
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: &u8, y: Rel<T>) -> ::core::cell::Ref<u8>;
                }
            ),
            &[],
            &["ElidedLifetime Rel < T >"],
        ),
        // The controls: the entry adds no lifetime, the output names it, has a generic, a type of
        // the prelude, a path that the rule vouches for, or the entry itself.
        (
            parse_quote!(
                pub struct S<'a, T>(pub &'a T, pub fn(&u8, Rel<T>) -> ::core::cell::Ref<u8>);
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a>(
                    pub &'a T,
                    pub for<'x> fn(&'x u8, Rel<T>) -> ::core::cell::Ref<'x, u8>,
                );
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a + Iterator>(pub &'a T, pub fn(&u8, Rel<T>) -> T::Item);
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a>(pub &'a T, pub fn(&u8, Rel<T>) -> Option<u8>);
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a, F>(pub &'a T, pub F)
                where
                    F: Fn(&u8, Rel<T>) -> ::p::Wrap<u8>;
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a>(pub &'a T, pub Box<dyn Fn(&u8, Rel<T>) -> Rel<T>>);
            ),
            &["Rel<T>"],
            &[],
        ),
    ];
    // Elision counts no lifetime of an `impl Trait` argument (rustc): the entry there breaks none,
    // with `-> &u8` too (an error before). `impl Fn(..)` has an elision of its own. Inputs that
    // hold no lifetime (the entry hides none either) give the output none: nothing to break.
    let more: Vec<(Item, &[&str], &[&str])> = vec![
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: Rel<T>, y: f64) -> ::p::Unsure<u8>;
                }
            ),
            &["Rel<T>"],
            &[],
        ),
        // A std type without a lifetime parameter hides none, one with a lifetime parameter may.
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: &u8, y: Rel<T>) -> ::std::collections::HashMap<u8, Rel<T>>;
                    fn n(x: &u8, y: Rel<T>) -> ::alloc::collections::BTreeMap<u8, u8>;
                    fn o(x: &u8, y: Rel<T>) -> ::std::rc::Weak<::core::cell::RefCell<u8>>;
                }
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: &u8, y: Rel<T>) -> ::std::sync::MutexGuard<u8>;
                }
            ),
            &[],
            &["ElidedLifetime Rel < T >"],
        ),
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: ::p::Unsure<u8>, y: Rel<T>) -> ::p::Unsure<u8>;
                }
            ),
            &[],
            &["ElidedLifetime Rel < T >"],
        ),
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: &u8, y: impl Into<Rel<T>>) -> &u8;
                }
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: &u8, y: impl Into<Rel<T>>) -> ::core::cell::Ref<u8>;
                }
            ),
            &["Rel<T>"],
            &[],
        ),
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(y: impl Fn(&u8, Rel<T>) -> ::core::cell::Ref<u8>);
                }
            ),
            &[],
            &["ImplTrait Rel < T >"],
        ),
    ];
    for (item, entries, errors) in rows.into_iter().chain(more) {
        let mut leaker = Leaker::with_rule(rule());
        common::intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer();
        let found: Vec<String> = (referrer.errors().iter())
            .map(|error| format!("{:?} {}", error.reason, error.syntax))
            .collect();
        assert_eq!(entries_text(&referrer), entries, "{}", s(&item));
        assert_eq!(found, errors, "{}", s(&item));
    }
    // Without `external_crates()`, `::p::Unsure` is an optional entry, which hides none either,
    // but in a predicate, where the copy may write it as written.
    let rows: [(Item, &[&str], &[&str]); 2] = [
        (
            parse_quote!(
                pub trait M<'a, T: 'a> {
                    fn m(x: &u8, y: Rel<T>) -> ::p::Unsure<u8>;
                }
            ),
            &["Rel<T>", "::p::Unsure<u8>"],
            &[],
        ),
        (
            parse_quote!(
                pub struct S<'a, T: 'a, F>(pub &'a T, pub F)
                where
                    F: Fn(&u8, Rel<T>) -> ::p::Unsure<u8>;
            ),
            &["::p::Unsure<u8>"],
            &["ElidedLifetime Rel < T >"],
        ),
    ];
    for (item, entries, errors) in rows {
        let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude().std_crates());
        common::intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer();
        let found: Vec<String> = (referrer.errors().iter())
            .map(|error| format!("{:?} {}", error.reason, error.syntax))
            .collect();
        assert_eq!(entries_text(&referrer), entries, "{}", s(&item));
        assert_eq!(found, errors, "{}", s(&item));
    }
    // The note of the error says that the output may have the lifetime, and the copy relies on the
    // rule's answer for `::p::Wrap`, which the Referrer keeps.
    let item: ItemStruct = parse_quote!(
        pub struct S<'a, T: 'a, F>(pub &'a T, pub F)
        where
            F: Fn(&u8, Rel<T>) -> ::p::Unsure<u8>;
    );
    let mut leaker = Leaker::with_rule(rule());
    leaker.intern_struct(&item);
    let referrer = leaker.into_referrer();
    assert!(
        referrer.errors()[0].notes[0].1.starts_with(
            "the output `::p::Unsure<u8>` may have an elided lifetime that a path hides, which \
             elision takes from the only lifetime of the inputs, but a leaked type"
        ),
        "{:?}",
        referrer.errors()[0].notes
    );
    let item: ItemStruct = parse_quote!(
        pub struct S<'a, T: 'a>(pub &'a T, pub fn(&u8, Rel<T>) -> ::p::Wrap<u8>);
    );
    let mut leaker = Leaker::with_rule(rule());
    leaker.intern_struct(&item);
    assert!(s(&leaker.into_referrer()).contains("no_lifetimes [:: p :: Wrap]"));
}

// ── F139 ─────────────────────────────────────────────────────────────────────

/// What a macro makes of `item` (analyzed with primitive and prelude names allowed, or prelude only
/// with `prelude_only`): the errors (the reason, the syntax and the paths that each assumes to
/// resolve), the entries once the errors are vouched for, and the where clause of each Repeater impl.
fn f139_leak(item: &Item, prelude_only: bool) -> (Vec<Assumed>, Vec<String>, Vec<String>) {
    let rule = Rules::new().prelude();
    let rule = if prelude_only { rule } else { rule.primitive() };
    f139_leak_with(item, rule)
}

/// Like `f139_leak()`, with the rule `rule`.
fn f139_leak_with<A: Allow>(item: &Item, rule: A) -> (Vec<Assumed>, Vec<String>, Vec<String>) {
    let mut leaker = Leaker::with_rule(rule);
    common::intern_item(&mut leaker, item);
    let result = leaker.into_referrer();
    let errors = (result.errors().iter())
        .map(|error| {
            let paths = (error.assumptions.iter())
                .map(|assumption| match assumption {
                    Assumption::Resolves(path) => s(path),
                    other => format!("{:?}", other),
                })
                .collect();
            (error.reason, s(&error.syntax).replace(' ', ""), paths)
        })
        .collect();
    let impls = common::impls(&result, &common::projection(repeater(), 7));
    let impls = (impls.iter())
        .map(|r| s(&r.generics.where_clause).replace(' ', ""))
        .collect();
    (errors, entries_text(&result.recovered()), impls)
}

/// F139 (fixed): a where predicate on a type that held a leaked type (ISSUES #25).
///
/// Trigger: `pub struct S<T> where Pair<T, T>: Clone { cl: Cl<T> }`, with `Clone` derived for `Pair`:
/// the copy wrote `where P<Pair<T, T>>: Clone`, and rustc resolves that path only through its impl,
/// which needs the predicate, as the impl of `Cl<T>` does (E0277 `T: Clone`). Also a predicate that
/// links two entries (`Pair<T, T>: PartialEq<Cl<T>>`), of a method, a trait or a GAT, with a
/// binder, an outlives bound, a primitive type that the rule does not allow.
/// Fix: a type in a where predicate of its context that is on a type that is no generic, holds a
/// leaked type and names a type or const generic, is copied as written, with a `BoundCycle` error
/// that assumes that its paths resolve; the impls keep the predicate. A type outside that predicate
/// stays an entry. Not a predicate of `Sized` only (rustc proves it by the fields), one that names
/// `Self` (F121's), nor one with no type or const generic. Limitation: the Leaker cannot tell
/// whether the impl that proves the predicate needs it, so an item whose copy compiled is rejected
/// too (`T: Clone`).
#[test]
fn f139_a_where_predicate_on_a_type_that_holds_a_leaked_type_is_copied_as_written() {
    let pair = || {
        (
            Reason::BoundCycle,
            "Pair<T,T>".to_string(),
            vec!["Pair".to_string()],
        )
    };
    let cl = || {
        (
            Reason::BoundCycle,
            "Cl<T>".to_string(),
            vec!["Cl".to_string()],
        )
    };
    let rel = || {
        (
            Reason::BoundCycle,
            "Rel<T>".to_string(),
            vec!["Rel".to_string()],
        )
    };
    // Each item, the rule (prelude only if `true`), its errors and its entries once vouched for.
    let rows: Vec<(Item, bool, Vec<Assumed>, Vec<&str>)> = vec![
        // The trigger, also with the type in a field (vouched for, the field is written as written).
        (
            parse_quote!(
                pub struct S<T>
                where
                    Pair<T, T>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                }
            ),
            false,
            vec![pair()],
            vec!["Cl<T>"],
        ),
        (
            parse_quote!(
                pub struct S<T>
                where
                    Pair<T, T>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                    pub p: Pair<T, T>,
                }
            ),
            false,
            vec![pair()],
            vec!["Cl<T>"],
        ),
        // The predicate links two entries: each is copied as written.
        (
            parse_quote!(
                pub struct S<T>
                where
                    Pair<T, T>: ::core::cmp::PartialEq<Cl<T>>,
                {
                    pub cl: Cl<T>,
                }
            ),
            false,
            vec![pair(), cl()],
            vec![],
        ),
        // A method, a trait, a GAT, a binder, an outlives bound.
        (
            parse_quote!(
                pub trait Tr {
                    fn m<T>(&self, a: Cl<T>)
                    where
                        Pair<T, T>: ::core::clone::Clone;
                }
            ),
            false,
            vec![pair()],
            vec!["Cl<T>"],
        ),
        (
            parse_quote!(
                pub trait Tr<T>
                where
                    Pair<T, T>: ::core::clone::Clone,
                {
                    fn m(&self, a: Cl<T>);
                }
            ),
            false,
            vec![pair()],
            vec!["Cl<T>"],
        ),
        (
            parse_quote!(
                pub trait Tr {
                    type G<T>
                    where
                        Pair<T, T>: ::core::clone::Clone;
                }
            ),
            false,
            vec![pair()],
            vec![],
        ),
        (
            parse_quote!(
                pub struct S<T>
                where
                    for<'a> &'a Pair<T, T>: ::core::iter::IntoIterator,
                {
                    pub cl: Cl<T>,
                }
            ),
            false,
            vec![pair()],
            vec!["Cl<T>"],
        ),
        (
            parse_quote!(
                pub struct S<'a, T>
                where
                    Pair<T, T>: 'a,
                {
                    pub cl: Cl<T>,
                    pub m: ::core::marker::PhantomData<&'a ()>,
                }
            ),
            false,
            vec![pair()],
            vec!["Cl<T>"],
        ),
        // A primitive type that the rule does not allow: the map that holds it is written whole.
        (
            parse_quote!(
                pub struct S<T>
                where
                    ::std::collections::BTreeMap<T, u8>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                }
            ),
            true,
            vec![(
                Reason::BoundCycle,
                "::std::collections::BTreeMap<T,u8>".to_string(),
                vec!["u8".to_string()],
            )],
            vec!["Cl<T>"],
        ),
        // The price: `T: Clone` lets the derived impl prove the predicate, and the Leaker cannot
        // tell.
        (
            parse_quote!(
                pub struct S<T: ::core::clone::Clone>
                where
                    Pair<T, T>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                }
            ),
            false,
            vec![pair()],
            vec!["Cl<T>"],
        ),
        // Left as they were, with the type an entry: a predicate of `Sized` only, one that names no
        // type or const generic, one of a method on a generic of the impl (no context has it, F119)
        // and the bound of a generic (F2's cycle, another error).
        (
            parse_quote!(
                pub struct S<T>
                where
                    Pair<T, T>: ::core::marker::Sized,
                {
                    pub cl: Cl<T>,
                }
            ),
            false,
            vec![],
            vec!["Cl<T>", "Pair<T,T>"],
        ),
        (
            parse_quote!(
                pub struct S<'a, T>
                where
                    Pair<u8, &'a u8>: ::core::clone::Clone,
                {
                    pub cl: Cl<T>,
                    pub m: ::core::marker::PhantomData<&'a ()>,
                }
            ),
            false,
            vec![],
            vec!["Pair<u8,&'au8>", "Cl<T>"],
        ),
        (
            parse_quote!(
                pub trait Tr<T> {
                    fn m(&self, a: Cl<T>)
                    where
                        Pair<T, T>: ::core::clone::Clone;
                }
            ),
            false,
            vec![],
            vec!["Cl<T>", "Pair<T,T>"],
        ),
    ];
    for (item, prelude_only, errors, entries) in &rows {
        let (found, recovered, _) = f139_leak(item, *prelude_only);
        assert_eq!(
            (&found, recovered),
            (errors, entries.iter().map(|e| e.to_string()).collect()),
            "{}",
            s(item)
        );
    }

    // The same type outside the predicate is an entry, though its tokens are the same: in the
    // bound of an `impl Trait`, a predicate of a method (no context has it) or the bound of an
    // associated type.
    let outside: Vec<Item> = vec![
        parse_quote!(
            impl<T> S<T>
            where
                Rel<T>: Clone,
            {
                fn f(x: impl ::p::Tr<Rel<T>>) {}
            }
        ),
        parse_quote!(
            impl<T> S<T>
            where
                Rel<T>: Clone,
            {
                fn f()
                where
                    u8: ::core::convert::From<Rel<T>>,
                {
                }
            }
        ),
        parse_quote!(
            pub trait Tr<T>
            where
                Rel<T>: Clone,
            {
                type A: ::p::Tr<Rel<T>>;
            }
        ),
    ];
    for item in &outside {
        let (found, _, _) = f139_leak(item, false);
        assert_eq!(found, [rel()], "{}", s(item));
        let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
        common::intern_item(&mut leaker, item);
        assert_eq!(
            common::type_texts(&leaker.into_referrer()),
            ["Rel < T >"],
            "{}",
            s(item)
        );
    }

    // Without the prelude, `<T as Iterator>::Item` is leaked: in the predicate it is copied as
    // written (the copy was E0277 `<T as Iterator>::Item: Clone`). A leaked type outside the
    // predicate stays an entry (here F26 leaves out the bound that holds it): the copy writes the
    // predicate as written, which its impl needs.
    let projection: Item = parse_quote!(
        pub struct S<T: ::core::iter::Iterator>
        where
            ::core::option::Option<<T as Iterator>::Item>: ::core::clone::Clone,
        {
            pub cl: Cl<T>,
        }
    );
    let (errors, recovered, _) = f139_leak_with(&projection, Rules::new().primitive());
    assert_eq!(
        (errors, recovered),
        (
            vec![(
                Reason::BoundCycle,
                "<TasIterator>::Item".to_string(),
                vec!["Iterator".to_string()]
            )],
            vec!["Cl<T>".to_string()]
        )
    );
    let outside: Item = parse_quote!(
        pub struct S<T: ::p::WIter>
        where
            T: ::core::ops::Fn(<T as Iterator>::Item) -> u8,
            Cl<T>: ::core::default::Default,
        {
            pub t: T,
        }
    );
    let (errors, recovered, _) = f139_leak_with(&outside, Rules::new().primitive());
    assert_eq!(
        (errors, recovered),
        (
            vec![(
                Reason::BoundCycle,
                "Cl<T>".to_string(),
                vec!["Cl".to_string()]
            )],
            vec!["<TasIterator>::Item".to_string()]
        )
    );

    // The error says why, and what to write.
    let item: Item = parse_quote!(
        pub struct S<T>
        where
            Pair<T, T>: ::core::clone::Clone,
        {
            pub cl: Cl<T>,
        }
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
    common::intern_item(&mut leaker, &item);
    let errors = leaker.into_referrer().errors().to_vec();
    assert_eq!(
        messages(&errors),
        "`Pair<T, T>` is in a where predicate that holds a leaked type, which the copy cannot prove"
    );
    assert_eq!(
        all_notes(&errors),
        ["the copy writes the leaked type in `Pair<T, T> : ::core::clone::Clone` as a path through \
          the Repeater, whose impl needs that predicate, and rustc cannot prove it while it checks \
          the predicates (E0277)"]
    );
    assert_eq!(
        all_helps(&errors),
        ["write `Pair<T, T>` with absolute paths, or use it outside the where predicates"]
    );

    // The type whose declaration needs the predicate on itself: the impls keep the predicate, so
    // the Leaker's crate builds, and the copy writes it as written.
    let named: Item = parse_quote!(
        pub struct W<T>
        where
            W<T>: ::p::Tr,
        {
            pub cl: Cl<T>,
        }
    );
    let (errors, recovered, impls) = f139_leak(&named, false);
    assert_eq!(
        errors,
        [(
            Reason::BoundCycle,
            "W<T>".to_string(),
            vec!["W".to_string()]
        )]
    );
    assert_eq!(recovered, ["Cl<T>"]);
    assert_eq!(impls, ["whereW<T>:::p::Tr"]);
}

// ── F140 ─────────────────────────────────────────────────────────────────────

/// The copy `copy` that a macro makes of `item` (an impl or a trait) with the host `host` for
/// `Self`, and the number of errors that `finish()` reports.
fn f140_copy(item: &Item, mut copy: Item, host: Type) -> (Item, usize) {
    let mut leaker = common::p_leaker();
    let context = common::intern_item(&mut leaker, item);
    let referrer = leaker.into_referrer();
    let projection = common::projection(parse_quote!(::p::__repeater), 7);
    referrer
        .visitor(context, &projection)
        .with_self(host)
        .visit_item_mut(&mut copy);
    let errors = referrer.finish().err().map_or(0, |errors| errors.len());
    (copy, errors)
}

/// F140 (fixed): the host broke the elided output of a method whose inputs name `Self` (ISSUES #22
/// W2).
///
/// Trigger: `impl<'a, T> S<'a, T> { pub fn m(x: Self, y: &u8) -> &u8 { y } }` copied with the host
/// `::p::S<'a, T>` (fixture 9308): elision does not count the lifetimes of `Self`, but it counts
/// those of the host (E0106, with no error). Same for a trait's method copied with a host.
/// Fix: the Visitor names the elided output as a lifetime of the method, after its lifetimes:
/// `fn m<'__tl_e0>(x: ::p::S<'a, T>, y: &'__tl_e0 u8) -> &'__tl_e0 u8`; the output takes the lifetime
/// that the inputs name, or the one that one path hides (`'__tl_h0`, as Fix 1 of F128 does for a
/// function pointer). Not named, as before: a receiver with a lifetime (it gives the output its
/// own), and where Fix 1 gives up (two paths, a macro or a trait object may hide the lifetime; a
/// path in the output may hide one): the copy is E0106 there if the lifetime is real, and nothing
/// reports it for an impl.
#[test]
fn f140_the_host_breaks_the_elided_output_of_a_method_that_names_self() {
    let host: Type = parse_quote!(::p::S<'a, T>);
    // Each method of `impl<'a, T> S<'a, T>`, and its copy.
    let named: Vec<(ImplItemFn, ImplItemFn)> = vec![
        (
            parse_quote!(
                pub fn m(x: Self, y: &u8) -> &u8 {
                    y
                }
            ),
            parse_quote!(
                pub fn m<'__tl_e0>(x: ::p::S<'a, T>, y: &'__tl_e0 u8) -> &'__tl_e0 u8 {
                    y
                }
            ),
        ),
        // The inputs name the lifetime: the output takes it.
        (
            parse_quote!(
                pub fn k<'x>(x: Self, y: &'x u8) -> &u8 {
                    y
                }
            ),
            parse_quote!(
                pub fn k<'x>(x: ::p::S<'a, T>, y: &'x u8) -> &'x u8 {
                    y
                }
            ),
        ),
        // After the lifetimes of the method.
        (
            parse_quote!(
                pub fn h<'b, U: 'b>(x: Self, y: &u8, z: U) -> &u8 {
                    y
                }
            ),
            parse_quote!(
                pub fn h<'b, '__tl_e0, U: 'b>(
                    x: ::p::S<'a, T>,
                    y: &'__tl_e0 u8,
                    z: U,
                ) -> &'__tl_e0 u8 {
                    y
                }
            ),
        ),
        // The one path that may hide the lifetime.
        (
            parse_quote!(
                pub fn n(x: Self, y: ::core::slice::Iter<u8>) -> &u8 {
                    loop {}
                }
            ),
            parse_quote!(
                pub fn n<'__tl_h0>(
                    x: ::p::S<'a, T>,
                    y: ::core::slice::Iter<'__tl_h0, u8>,
                ) -> &'__tl_h0 u8 {
                    loop {}
                }
            ),
        ),
        // A receiver without a lifetime counts none.
        (
            parse_quote!(
                pub fn v(self, x: Self, y: &u8) -> &u8 {
                    y
                }
            ),
            parse_quote!(
                pub fn v<'__tl_e0>(self, x: ::p::S<'a, T>, y: &'__tl_e0 u8) -> &'__tl_e0 u8 {
                    y
                }
            ),
        ),
    ];
    // Left with only `Self` written.
    let left: Vec<ImplItemFn> = vec![
        // The receiver gives the output its lifetime.
        parse_quote!(
            pub fn r(&self, x: Self, y: &u8) -> &u8 {
                y
            }
        ),
        // Two paths may hide the lifetime, which the copy cannot tell.
        parse_quote!(
            pub fn t(x: Self, y: ::p::A<u8>, z: ::p::B<u8>) -> &u8 {
                loop {}
            }
        ),
        // A path in the output may hide one.
        parse_quote!(
            pub fn o(x: Self, y: &u8) -> ::p::Out<u8> {
                loop {}
            }
        ),
    ];
    let rows = (named.into_iter()).chain(left.into_iter().map(|method| {
        let mut copy = method.clone();
        copy.sig.inputs = (copy.sig.inputs.into_iter())
            .map(|input| match input {
                FnArg::Typed(arg) if s(&arg.ty) == "Self" => parse_quote!(x: ::p::S<'a, T>),
                input => input,
            })
            .collect();
        (method, copy)
    }));
    for (method, expected) in rows {
        let item: Item = parse_quote!(impl<'a, T> S<'a, T> { #method });
        let copy: Item = parse_quote!(impl<'a, T> L<'a, T> { #method });
        let (copy, errors) = f140_copy(&item, copy, host.clone());
        let expected: Item = parse_quote!(impl<'a, T> L<'a, T> { #expected });
        // rustfmt writes a comma after the last input of a long one.
        let expected = s(&expected).replace(" ,)", ")");
        assert_eq!(s(&copy), expected, "{}", s(&method));
        assert_eq!(errors, 0, "{}", s(&method));
    }
    // A trait impl, and a trait's method copied for a host.
    for item in [
        parse_quote!(
            impl<'a, T> ::p::Tr for S<'a, T> {
                fn m(x: Self, y: &u8) -> &u8 {
                    y
                }
            }
        ),
        parse_quote!(
            trait Tr {
                fn m(x: Self, y: &u8) -> &u8;
            }
        ),
    ] {
        let copy: Item = parse_quote!(
            impl<'a, T> ::p::Tr for L<'a, T> {
                fn m(x: Self, y: &u8) -> &u8 {
                    y
                }
            }
        );
        let (copy, errors) = f140_copy(&item, copy, host.clone());
        let expected: Item = parse_quote!(
            impl<'a, T> ::p::Tr for L<'a, T> {
                fn m<'__tl_e0>(x: ::p::S<'a, T>, y: &'__tl_e0 u8) -> &'__tl_e0 u8 {
                    y
                }
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", s(&item));
        assert_eq!(errors, 0, "{}", s(&item));
    }
}

// ── F141 ─────────────────────────────────────────────────────────────────────

/// The errors of `item` (their syntax), and the signatures of the methods of its copy (with the
/// paths through the Repeater) as `name<generics> output`.
fn f141_copy(item: &Item) -> (Vec<String>, Vec<String>) {
    let mut leaker = common::std_leaker();
    let context = common::intern_item(&mut leaker, item);
    let referrer = leaker.into_referrer();
    let errors = common::syntax_texts(referrer.errors());
    let mut copy = item.clone();
    let projection = common::projection(repeater(), 7);
    referrer
        .visitor(context, &projection)
        .visit_item_mut(&mut copy);
    let _ = referrer.finish();
    let signatures: Vec<&Signature> = match &copy {
        Item::Impl(imp) => (imp.items.iter())
            .filter_map(|member| match member {
                ImplItem::Fn(f) => Some(&f.sig),
                _ => None,
            })
            .collect(),
        Item::Trait(tr) => (tr.items.iter())
            .filter_map(|member| match member {
                TraitItem::Fn(f) => Some(&f.sig),
                _ => None,
            })
            .collect(),
        _ => unreachable!(),
    };
    let signatures = (signatures.into_iter())
        .map(|sig| format!("{} {} {}", sig.ident, s(&sig.generics), s(&sig.output)))
        .collect();
    (errors, signatures)
}

/// F141 (fixed): an entry that adds a lifetime to the inputs of a method whose output is elided was
/// an error (ISSUES #22 R3).
///
/// Trigger: `impl<'a, T> S<'a, T> { pub fn g(x: Rel<Self>, y: &u8) -> &u8 { y } }`: the projection of
/// `Rel<Self>` names `'a`, a generic of `Self`, so the inputs of the copy have two lifetimes. It
/// was `ElidedLifetime`, but the copy can name the output (fixture 9309).
/// Fix: no error where the Visitor names the elided output as a lifetime of the method, after the
/// entries are written (it counts the lifetimes of each input apart, F49): the inputs show their
/// one lifetime, no receiver has one, and no path in the output may hide one (unless the rule
/// vouches `NoLifetimes`). Still an error: a path hides the lifetime of the inputs, the output has
/// a path or a trait object that may hide one, a receiver has a lifetime. Limitation: a macro that
/// writes the types of a method one by one does not name it (E0106 in its copy).
#[test]
fn f141_an_entry_that_adds_a_lifetime_to_a_method_with_an_elided_output_is_named() {
    // The item, and the signature of its method in the copy.
    let named: Vec<(Item, &str)> = vec![
        (
            parse_quote!(
                impl<'a, T> S<'a, T> {
                    pub fn g(x: Rel<Self>, y: &u8) -> &u8 {
                        y
                    }
                }
            ),
            "g < '__tl_e0 > -> & '__tl_e0 u8",
        ),
        (
            parse_quote!(
                trait Tr<'a, T: 'a> {
                    fn g(x: Rel<T>, y: &u8) -> &u8;
                }
            ),
            "g < '__tl_e0 > -> & '__tl_e0 u8",
        ),
        // The inputs name the lifetime.
        (
            parse_quote!(
                impl<'a, T> S<'a, T> {
                    pub fn g<'x>(x: Rel<Self>, y: &'x u8) -> &u8 {
                        y
                    }
                }
            ),
            "g < 'x > -> & 'x u8",
        ),
        // A receiver without a lifetime.
        (
            parse_quote!(
                impl<'a, T> S<'a, T> {
                    pub fn g(self, x: Rel<Self>, y: &u8) -> &u8 {
                        y
                    }
                }
            ),
            "g < '__tl_e0 > -> & '__tl_e0 u8",
        ),
    ];
    for (item, signature) in &named {
        let (errors, signatures) = f141_copy(item);
        assert!(errors.is_empty(), "{}: {:?}", s(item), errors);
        assert_eq!(signatures, [*signature], "{}", s(item));
    }
    // The error stays where the copy cannot name the lifetime.
    let rejected: Vec<Item> = vec![
        // A path hides the lifetime of the inputs.
        parse_quote!(
            impl<'a, T> S<'a, T> {
                pub fn g(x: Rel<Self>, y: ::core::slice::Iter<u8>) -> &u8 {
                    loop {}
                }
            }
        ),
        // A path in the output may hide one.
        parse_quote!(
            impl<'a, T> S<'a, T> {
                pub fn g(x: Rel<Self>, y: &u8) -> &::core::cell::Ref<u8> {
                    loop {}
                }
            }
        ),
        // A receiver with a lifetime.
        parse_quote!(
            impl<'a, T> S<'a, T> {
                pub fn g(self: &Box<Self>, x: Rel<Self>, y: &u8) -> &u8 {
                    loop {}
                }
            }
        ),
    ];
    for item in &rejected {
        let (errors, _) = f141_copy(item);
        assert_eq!(errors, ["Rel < Self >"], "{}", s(item));
    }
}

// ── F142 ─────────────────────────────────────────────────────────────────────

/// F142 (fixed): an argument with a lifetime broke the elided output of a method that `Substitute`
/// wrote for a use site.
///
/// Trigger: `trait Tr<T> { fn m(x: T, y: &u8) -> &u8; }` implemented as `impl<'b> Tr<L<'b>> for W`,
/// with the methods written by the `Substitute` of `complete_args()` (fixture 9310): `fn m(x: L<'b>,
/// y: &u8) -> &u8` (E0106). Same for a path through the Repeater whose arguments name `T`.
/// Fix: `Substitute` writes the types of a signature as one function pointer, whose elided output
/// it names where the arguments add lifetimes to the inputs (F70), and declares the name on the
/// method: `fn m<'__tl_s0>(x: L<'b>, y: &'__tl_s0 u8) -> &'__tl_s0 u8`. Not where a receiver has a
/// lifetime.
#[test]
fn f142_an_argument_with_a_lifetime_breaks_the_elided_output_of_a_method_at_a_use_site() {
    let item: ItemTrait = parse_quote!(
        trait Tr<T> {
            fn m(x: T, y: &u8) -> &u8;
            fn n(x: Rel<T>, y: &u8) -> &u8;
            fn k(&self, x: T, y: &u8) -> &u8;
            fn b(self: &Box<Self>, x: T, y: &u8) -> &u8;
            fn o<'__tl_s0>(x: T, y: &u8) -> &u8;
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_trait(&item);
    let referrer = leaker.into_referrer();
    let projection = common::projection(repeater(), 7);
    let mut copy = item.clone();
    referrer
        .visitor(context, &projection)
        .visit_item_trait_mut(&mut copy);
    let given: Vec<GenericArgument> = vec![parse_quote!(L<'b>)];
    let mut substitute = referrer
        .complete_args(context, &given, &projection)
        .unwrap();
    let _ = referrer.finish();
    let mut signatures = Vec::new();
    for member in &mut copy.items {
        if let TraitItem::Fn(f) = member {
            substitute.visit_signature_mut(&mut f.sig);
            let inputs: Vec<String> = (f.sig.inputs.iter())
                .map(|input| match input {
                    FnArg::Typed(arg) if s(&arg.ty).starts_with("< ()") => "P".to_string(),
                    input => s(input),
                })
                .collect();
            signatures.push(format!(
                "{} {} ({}) {}",
                f.sig.ident,
                s(&f.sig.generics),
                inputs.join(", "),
                s(&f.sig.output)
            ));
        }
    }
    assert_eq!(
        signatures,
        [
            "m < '__tl_s0 > (x : L < 'b >, y : & '__tl_s0 u8) -> & '__tl_s0 u8",
            "n < '__tl_s0 > (P, y : & '__tl_s0 u8) -> & '__tl_s0 u8",
            // The receiver gives the output its lifetime.
            "k  (& self, x : L < 'b >, y : & u8) -> & u8",
            // A receiver with a lifetime: each type alone, as before.
            "b  (self : & Box < Self >, x : L < 'b >, y : & u8) -> & u8",
            // A name that the method declares is not made again (E0403).
            "o < '__tl_s0 , '__tl_s1 > (x : L < 'b >, y : & '__tl_s1 u8) -> & '__tl_s1 u8",
        ]
    );
    // The path of `n` has the argument.
    assert!(s(&copy).contains("(L < 'b > ,)"), "{}", s(&copy));
}

// ── F143 ─────────────────────────────────────────────────────────────────────

/// The errors of `item` (reason and syntax) and its entries as `type | generics | Self`, where `Self`
/// is `-` for an entry that does not need it.
fn f143_leak(item: &Item) -> (Vec<String>, Vec<String>) {
    let mut leaker = common::p_leaker();
    common::intern_item(&mut leaker, item);
    let referrer = leaker.into_referrer();
    let errors = (referrer.errors().iter())
        .map(|error| format!("{:?} {}", error.reason, s(&error.syntax)))
        .collect();
    let entries = (referrer.clean().iter())
        .map(|(_, ty, context)| {
            let outlives: Vec<String> = context.self_outlives.iter().map(s).collect();
            format!(
                "{} | {} | {}{}",
                s(ty),
                s(&context.generics),
                if context.self_ty.is_some() {
                    "Self"
                } else {
                    "-"
                },
                if outlives.is_empty() {
                    String::new()
                } else {
                    format!(": {}", outlives.join(" + "))
                }
            )
        })
        .collect();
    (errors, entries)
}

/// F143 (fixed): a predicate on `Self` belonged to each generic it names (ISSUES #22 R1).
///
/// Trigger: `impl<'a, T: 'a> Tr<'a> for MyType<T> where Self: 'a { type O = Rel<&'a Self>; }`: `T:
/// 'a` brings `'a`, and `Self: 'a` came with it, so the context of the self type `MyType<T>` named
/// `Self`: a `BoundCycle`, though the item compiles. Also every entry that names `'a` needed `Self`
/// (the host), for nothing.
/// Fix: a where predicate on `Self` (`Self: 'a`, `Self: Tr`, `Self::A: Tr`) belongs only to an entry
/// whose type or context names `Self`, which takes them all. For a context without `Self`, what
/// `Self: 'a` says of the generics of the type that `Self` is stays: `T: 'a` for `MyType<T>` (the
/// Referrer then needs the self type: the top-level context records it); rustc proves it from the
/// predicate in the copy. Another scope's `Self` (E0401) and a `Self` without meaning keep the old
/// way. Fixture 9311.
#[test]
fn f143_a_predicate_on_self_belongs_only_to_what_names_self() {
    // Each item, its errors and its entries.
    let rows: Vec<(Item, Vec<&str>, Vec<&str>)> = vec![
        // The trigger (since the self-type step the self type is no entry).
        (
            parse_quote!(
                impl<'a, T: 'a> ::p::TrL<'a> for MyType<T>
                where
                    Self: 'a,
                {
                    type O = Rel<&'a Self>;
                }
            ),
            vec![],
            vec!["Rel < & 'a Self > | < 'a , T : 'a > | Self: 'a"],
        ),
        // An entry that names `'a` and not `Self` needs no host.
        (
            parse_quote!(
                impl<'a, T> ::p::TrL<'a> for ::p::MyType<T>
                where
                    Self: 'a,
                {
                    type O = Rel<&'a T>;
                }
            ),
            vec![],
            vec!["Rel < & 'a T > | < 'a , T : 'a > | -"],
        ),
        // A path with a lifetime implies nothing, but `Self: 'a` says `T: 'a` of `MyType<T>`.
        (
            parse_quote!(
                impl<'a, T> ::p::TrL<'a> for ::p::MyType<T>
                where
                    Self: 'a,
                {
                    type O = Wrap<'a, T>;
                }
            ),
            vec![],
            vec!["Wrap < 'a , T > | < 'a , T : 'a > | -"],
        ),
        // The same in a trait, whose `Self` says nothing of `T`.
        (
            parse_quote!(
                trait Tr<'a, T>
                where
                    Self: 'a,
                {
                    fn f(&self) -> Wrap<'a, T>;
                }
            ),
            vec![],
            vec!["Wrap < 'a , T > | < 'a , T > | -"],
        ),
        // Other predicates on `Self`, and one entry that names `Self`, which takes them.
        (
            parse_quote!(
                trait Tr<T>
                where
                    Self: ::core::marker::Sized + ::p::Other<T>,
                {
                    type A;
                    fn f(&self) -> Wrap2<T>;
                    fn g(&self) -> Wrap2<Self>;
                }
            ),
            vec![],
            vec!["Wrap2 < T > | < T > | -", "Wrap2 < Self > | < T > | Self"],
        ),
    ];
    for (item, errors, entries) in &rows {
        let (found_errors, found_entries) = f143_leak(item);
        assert_eq!(found_errors, *errors, "{}", s(item));
        assert_eq!(found_entries, *entries, "{}", s(item));
    }
}

// ── F144 ─────────────────────────────────────────────────────────────────────

/// F144 (fixed): the outlives bounds that the self type of an impl implies were not in the context
/// of an entry that needs `Self` (ISSUES #22 L2).
///
/// Trigger: `impl<'a, T> ::p::TrL<'a> for &'a MyType<T> { type O = Rel<Self>; }`: `&'a MyType<T>`
/// implies `T: 'a`, but `Rel<Self>` had the context `<'a, T>`. A copy on another type that writes
/// `T: 'a` did not find the entry (E0425, `finish()` Ok), and one without it was E0309.
/// Fix: the context of an entry that needs `Self` (`SelfRequirement::Type`) takes the outlives
/// bounds that the references in the self type imply, as rustc gives them to the impl (fixture
/// 9313). The Referrer adds them the same way, so a copy finds the entry whether it writes them or
/// not, and must prove them where it writes the host. A path implies nothing to the Leaker
/// (`Leaker` docs, "Outlives bounds").
#[test]
fn f144_the_outlives_bounds_that_the_self_type_implies_are_in_the_context_of_self() {
    let item: ItemImpl = parse_quote!(
        impl<'a, T> ::p::TrL<'a> for &'a MyType<T> {
            type O = Rel<Self>;
            type P = Rel2<T>;
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    // `Rel2<T>` needs no `Self`: its context is as before.
    assert_eq!(
        common::entries_with_generics(&referrer),
        [
            common::e("Rel < Self >", "< 'a , T : 'a >"),
            common::e("Rel2 < T >", "< T >"),
        ]
    );
    assert_eq!(
        common::impl_args(&impl_of(&referrer, 0)),
        parse_quote!((&'a (), T, &'a T))
    );
    // A copy on another type finds the entry of `Self`, with `T: 'a` written (which it needs where
    // it writes the host) or not. The entry of `Rel2<T>` has its context: with `T: 'a` written, only
    // `with_outer_generics()` finds it.
    let host: Type = parse_quote!(&'a ::a::MyType<T>);
    for (copy, bound) in [
        (
            quote!(
                impl<'a, T: 'a> LocalTrL<'a> for Local<T> {
                    type O = Rel<Self>;
                    type P = Rel2<T>;
                }
            ),
            true,
        ),
        (
            quote!(
                impl<'a, T> LocalTrL<'a> for Local<T> {
                    type O = Rel<Self>;
                    type P = Rel2<T>;
                }
            ),
            false,
        ),
    ] {
        for outer in [false, true] {
            let mut copy: ItemImpl = parse2(copy.clone()).unwrap();
            let visitor = common::visitor(&referrer, context, common::placeholder);
            let mut visitor = match outer {
                true => visitor.with_outer_generics(),
                false => visitor,
            };
            visitor = visitor.with_self(host.clone());
            visitor.visit_item_impl_mut(&mut copy);
            let text = s(&copy);
            assert!(text.contains("type O = P < 0usize >"), "{}", text);
            let found = text.contains("type P = P < 1usize >");
            assert_eq!(found, outer || !bound, "{}", text);
        }
    }
    // A use site of the impl: its arguments go into the entry's.
    let given: Vec<GenericArgument> = vec![parse_quote!('x), parse_quote!(u8)];
    let mut ty: Type = parse_quote!(Rel<Self>);
    referrer
        .visitor(context, common::test_projection())
        .with_self(host)
        .visit_type_mut(&mut ty);
    let mut substitute = referrer
        .complete_args(context, &given, common::test_projection())
        .unwrap();
    substitute.visit_type_mut(&mut ty);
    let text = s(&ty);
    assert!(
        text.contains("& 'x :: a :: MyType < u8 >") && text.contains("(& 'x () , u8 , & 'x u8)"),
        "{}",
        text
    );
}

// ── F145 ─────────────────────────────────────────────────────────────────────

/// F145 (fixed): an impl for a trait object of two bounds with `Self: 'a` panicked.
///
/// Trigger: `impl<'a, T> Tr<'a, T> for dyn Foo + Send where Self: 'a { .. }` with an entry that
/// names `'a` and not `Self`: what `Self: 'a` gives the generics was read from the type `&'a dyn
/// Foo + Send` made by parsing tokens, where `+ Send` is left over (also `dyn Foo + 'b`, the 2015
/// form `Foo + Send`).
/// Fix: the reference is built as a node (fixture 9314).
#[test]
fn f145_an_impl_for_a_trait_object_with_self_outliving_a_lifetime_is_read() {
    let rows: Vec<(Item, Vec<&str>)> = vec![
        (
            parse_quote!(
                impl<'a, T> ::p::Tr<'a, T> for dyn ::p::Foo + Send
                where
                    Self: 'a,
                {
                    fn f(&self, x: Wrap<'a, T>) {}
                }
            ),
            vec!["Wrap < 'a , T > | < 'a , T > | -"],
        ),
        // `T: 'a` from `Self: 'a`, as rustc gives it.
        (
            parse_quote!(
                impl<'a, 'b, T> ::p::TrL<'a> for dyn ::p::Foo<T> + 'b
                where
                    Self: 'a,
                {
                    type O = Wrap<'a, T>;
                }
            ),
            vec!["Wrap < 'a , T > | < 'a , T : 'a > | -"],
        ),
        (
            parse_quote!(
                impl<'a, T> ::p::TrL<'a> for ::p::Foo<T> + Send
                where
                    Self: 'a,
                {
                    type O = Wrap<'a, T>;
                }
            ),
            vec!["Wrap < 'a , T > | < 'a , T : 'a > | -"],
        ),
    ];
    for (item, entries) in &rows {
        let (errors, found) = f143_leak(item);
        assert!(errors.is_empty(), "{:?}", errors);
        assert_eq!(found, *entries, "{}", s(item));
    }
    // The Visitor reads the copy's self type the same way.
    let item: ItemImpl = parse_quote!(
        impl<'a, T> ::p::TrL<'a> for dyn ::p::Foo<T> + Send
        where
            Self: 'a,
        {
            type O = Wrap<'a, T>;
        }
    );
    let mut leaker = common::p_leaker();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    let mut copy: ItemImpl = parse_quote!(
        impl<'a, T> LocalTrL<'a> for dyn LocalFoo<T> + Send
        where
            Self: 'a,
        {
            type O = Wrap<'a, T>;
        }
    );
    common::visitor(&referrer, context, common::placeholder).visit_item_impl_mut(&mut copy);
    assert!(s(&copy).contains("type O = P < 0usize >"), "{}", s(&copy));
}

// ── F146 ─────────────────────────────────────────────────────────────────────

/// F146 (fixed): the outlives bound of a projection that the self type of an impl implies was not
/// in the context of an entry that needs `Self`.
///
/// Trigger: `impl<'a, T: Iterator> TrL<'a> for (&'a T::Item, T) { type O = Rel<Self>; }`: the self
/// type implies `T::Item: 'a`, which only a where predicate can say, and it was dropped. A copy
/// that writes it did not find the entry (`Rel<Self>` as written, `finish()` Ok).
/// Fix: the projection's bound is a where predicate of the context (fixture 9315).
#[test]
fn f146_the_outlives_bound_of_a_projection_that_the_self_type_implies_is_in_the_context() {
    let item: ItemImpl = parse_quote!(
        impl<'a, T: Iterator> ::p::TrL<'a> for (&'a T::Item, T) {
            type O = Rel<Self>;
        }
    );
    let mut leaker = common::p_leaker();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        common::entries_with_generics(&referrer),
        [common::e(
            "Rel < Self >",
            "< 'a , T : Iterator > where T :: Item : 'a"
        )]
    );
    // A copy on another type that writes the bound finds the entry.
    let mut copy: ItemImpl = parse_quote!(
        impl<'a, T: Iterator> LocalTrL<'a> for Local<T>
        where
            T::Item: 'a,
        {
            type O = Rel<Self>;
        }
    );
    common::visitor(&referrer, context, common::placeholder)
        .with_self(parse_quote!((&'a T::Item, T)))
        .visit_item_impl_mut(&mut copy);
    assert!(s(&copy).contains("type O = P < 0usize >"), "{}", s(&copy));
}

// ── F147 ─────────────────────────────────────────────────────────────────────

/// F147 (fixed): `'static` bounded nothing in the context of an entry.
///
/// Trigger: `impl<T> S<T> { fn f(x: Rel<&'static T>) {} }`: the signature implies `T: 'static`, but
/// the context was `<T>`, so the Repeater's impl was E0310 in the Leaker's crate. Also a trait
/// method, `Rel<&'static Self>` (`Self: 'static`), and `where Self: 'static` on an impl whose entry
/// needs the bound of the self type's generic (`struct RelS<X: 'static>`).
/// Fix: `'static` bounds what it refers to as a lifetime of the context does; it is never a
/// parameter, so the impl declares the bound, and `Self: 'static` is a where predicate, as written
/// (fixture 9316).
#[test]
fn f147_static_bounds_what_it_refers_to_in_the_context() {
    let rows: Vec<(Item, Vec<(&str, &str)>)> = vec![
        (
            parse_quote!(
                impl<T> S<T> {
                    fn f(x: Rel<&'static T>) {}
                }
            ),
            vec![("Rel < & 'static T >", "< T : 'static >")],
        ),
        (
            parse_quote!(
                trait Tr<T> {
                    fn f(&self, x: Rel<&'static T>);
                }
            ),
            vec![("Rel < & 'static T >", "< T : 'static >")],
        ),
        (
            parse_quote!(
                trait Tr {
                    fn f(&self) -> Rel<&'static Self>;
                }
            ),
            vec![("Rel < & 'static Self >", "where Self : 'static")],
        ),
        (
            parse_quote!(
                impl<T> S<T>
                where
                    Self: 'static,
                {
                    fn f(x: RelS<T>) {}
                }
            ),
            vec![("RelS < T >", "< T : 'static >")],
        ),
        // A lifetime and a projection.
        (
            parse_quote!(
                impl<'a, T: Iterator> S<'a, T> {
                    fn f(x: Rel<&'static &'a T>, y: Rel2<&'static T::Item>) {}
                }
            ),
            vec![
                (
                    "Rel < & 'static & 'a T >",
                    "< 'a : 'static , T : 'a + 'static + Iterator >",
                ),
                (
                    "Rel2 < & 'static T :: Item >",
                    "< T : Iterator > where T :: Item : 'static",
                ),
            ],
        ),
    ];
    for (item, entries) in &rows {
        let mut leaker = common::p_leaker();
        common::intern_item(&mut leaker, item);
        let found = common::entries_with_generics(&leaker.into_referrer().clean());
        let entries: Vec<(String, String)> = (entries.iter())
            .map(|(ty, generics)| common::e(ty, generics))
            .collect();
        assert_eq!(found, entries, "{}", s(item));
    }
    // The impls declare the bounds.
    let mut leaker = common::p_leaker();
    common::intern_item(
        &mut leaker,
        &parse_quote!(
            trait Tr<T> {
                fn f(&self, x: Rel<&'static T>) -> Rel2<&'static Self>;
            }
        ),
    );
    let referrer = leaker.into_referrer().clean();
    let impls = common::impls(&referrer, &common::projection(repeater(), 7));
    let headers: Vec<String> = (impls.iter())
        .map(|r| s(&quote!(#{&r.generics} #{&r.generics.where_clause})))
        .collect();
    assert_eq!(
        headers,
        [
            "< T : 'static >",
            "< T , __S : ? :: core :: marker :: Sized + Tr < T > > where __S : 'static"
        ]
    );
}

// ── F148 ─────────────────────────────────────────────────────────────────────

/// The errors of `item` (reason and syntax), its entries, and the copy that the Visitor writes.
fn f148_leak(item: &Item) -> (Vec<String>, Vec<String>, String) {
    let mut leaker = common::p_leaker();
    let context = common::intern_item(&mut leaker, item);
    let referrer = leaker.into_referrer();
    let errors = (referrer.errors().iter())
        .map(|error| format!("{:?} {}", error.reason, s(&error.syntax)))
        .collect();
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder).visit_item_mut(&mut copy);
    let entries = common::type_texts(&referrer);
    let _ = referrer.finish();
    (errors, entries, s(&copy))
}

/// F148 (fixed): a method's elided output took a lifetime that only a leaked type kept.
///
/// Trigger: `impl ::p::Tr for S { fn m<'x>(y: Rel<'x>) -> &u8 { .. } }`: the output takes `'x` by
/// elision, and in the copy only a projection has `'x`, so `'x` is early-bound against the trait's
/// late-bound one (E0195; E0581 before about rustc 1.6x). `-> &'x u8` gave `UnconstrainedLifetime`.
/// Also a second entry (the Visitor named the output, `-> &'x u8`) and a trait's method.
/// Fix: a lifetime that the output takes by elision counts as one it names (fixture 9317).
#[test]
fn f148_a_lifetime_that_an_elided_output_takes_is_one_that_it_names() {
    let unconstrained = |ty: &str| format!("UnconstrainedLifetime {}", ty);
    let rows: Vec<(Item, Vec<String>, Vec<&str>)> = vec![
        (
            parse_quote!(
                impl ::p::Tr for S {
                    fn m<'x>(y: Rel<'x>) -> &u8 {
                        y.0
                    }
                }
            ),
            vec![unconstrained("Rel < 'x >")],
            vec![],
        ),
        (
            parse_quote!(
                impl<'a, T: 'a> ::p::Tr2<'a, T> for S {
                    fn m<'x>(y: Rel<'x>, z: Rel2<T>) -> &u8 {
                        y.0
                    }
                }
            ),
            vec![unconstrained("Rel < 'x >")],
            vec!["Rel2 < T >"],
        ),
        (
            parse_quote!(
                trait Tr3 {
                    fn m<'x>(y: Rel<'x>) -> &u8;
                }
            ),
            vec![unconstrained("Rel < 'x >")],
            vec![],
        ),
        // An inherent method is compared with no trait.
        (
            parse_quote!(
                impl S {
                    pub fn m<'x>(y: Rel<'x>) -> &u8 {
                        y.0
                    }
                }
            ),
            vec![],
            vec!["Rel < 'x >"],
        ),
    ];
    for (item, errors, entries) in &rows {
        let (found_errors, found_entries, _) = f148_leak(item);
        assert_eq!(found_errors, *errors, "{}", s(item));
        assert_eq!(found_entries, *entries, "{}", s(item));
    }
    // The copy keeps `Rel<'x>`, and the output names `'x`.
    let (_, _, copy) = f148_leak(&rows[1].0);
    assert!(
        copy.contains("fn m < 'x > (y : Rel < 'x > , z : P < 0usize >) -> & 'x u8"),
        "{}",
        copy
    );
    // The note says how the output takes the lifetime.
    let mut leaker = common::p_leaker();
    common::intern_item(&mut leaker, &rows[0].0);
    let referrer = leaker.into_referrer();
    assert!(
        referrer.errors()[0].notes[0]
            .1
            .contains("a lifetime of the method which its return type takes by elision and"),
        "{:?}",
        referrer.errors()[0].notes
    );
}

// ── F149 ─────────────────────────────────────────────────────────────────────

/// F149 (fixed): the copy of an elided output kept `-> &u8` where the inputs' one lifetime was only
/// in a projection, or nowhere (`'static`).
///
/// Trigger: `impl S { pub fn m<'x>(y: Rel<'x>) -> &u8 { .. } }`: the copy has `'x` only in the path
/// through the Repeater, which rustc before about 1.65 leaves unconstrained (E0581). And `fn f(x:
/// Rel<&'static T>) -> &u8`: the copy's inputs have no lifetime (E0106).
/// Fix: the Visitor writes the lifetime in the output (`-> &'x u8`, `-> &'static u8`), which
/// `Substitute` keeps (fixture 9318).
#[test]
fn f149_the_copy_writes_the_lifetime_that_an_elided_output_takes_from_a_projection() {
    let item: ItemImpl = parse_quote!(
        impl<T> S<T> {
            pub fn m<'x>(y: Rel<'x>) -> &u8 {
                y.0
            }
            pub fn f(x: Rel2<&'static T>) -> &u8 {
                &0
            }
        }
    );
    let mut leaker = common::std_leaker();
    let context = leaker.intern_impl(&item);
    let referrer = leaker.into_referrer();
    let projection = common::projection(repeater(), 7);
    let mut copy = item.clone();
    referrer
        .visitor(context, &projection)
        .visit_item_impl_mut(&mut copy);
    let outputs = |copy: &ItemImpl| -> Vec<String> {
        (copy.items.iter())
            .filter_map(|member| match member {
                ImplItem::Fn(f) => Some(format!("{} {}", f.sig.ident, s(&f.sig.output))),
                _ => None,
            })
            .collect()
    };
    assert_eq!(outputs(&copy), ["m -> & 'x u8", "f -> & 'static u8"]);
    // A use site with an argument that has a lifetime.
    let given: Vec<GenericArgument> = vec![parse_quote!(&'q u8)];
    let mut substitute = referrer
        .complete_args(context, &given, &projection)
        .unwrap();
    substitute.visit_item_impl_mut(&mut copy);
    assert_eq!(outputs(&copy), ["m -> & 'x u8", "f -> & 'static u8"]);
    assert!(s(&copy).contains("(& 'q u8 ,)"), "{}", s(&copy));
    referrer.finish().unwrap();
}

// ── F150 ─────────────────────────────────────────────────────────────────────

/// F150 (fixed): the lifetimes of an `impl Trait` argument counted for elision.
///
/// Trigger: `fn m<'a>(x: impl Sized + 'a, y: &u8, z: Rel2<T>) -> &u8` with `T: 'b`: rustc leaves an
/// `impl Trait` argument out of elision, so the output takes the lifetime of `y`, but the Leaker
/// counted `'a` too and saw no elision: the copy of `Rel2<T>` added `'b`, and the output stayed
/// `-> &u8` (E0106). Also a trait method, and the host of `Self`.
/// Fix: the inputs leave out the lifetimes of an `impl Trait` (an output still counts them), so the
/// copy names the output (fixture 9319).
#[test]
fn f150_the_lifetimes_of_an_impl_trait_argument_do_not_count_for_elision() {
    let named = "fn m < 'a , '__tl_e0 > (x : impl Sized + 'a , y : & '__tl_e0 u8 , z :";
    let rows: Vec<(Item, Option<Type>)> = vec![
        (
            parse_quote!(
                impl<'b, T: 'b> W<'b, T> {
                    pub fn m<'a>(x: impl Sized + 'a, y: &u8, z: Rel2<T>) -> &u8 {
                        y
                    }
                }
            ),
            None,
        ),
        (
            parse_quote!(
                trait Tr<'b, T: 'b> {
                    fn m<'a>(x: impl Sized + 'a, y: &u8, z: Rel2<T>) -> &u8;
                }
            ),
            None,
        ),
        (
            parse_quote!(
                trait Tr {
                    fn m<'a>(x: impl Sized + 'a, y: &u8, z: Rel2<Self>) -> &u8;
                }
            ),
            Some(parse_quote!(Host<'h>)),
        ),
    ];
    for (item, host) in rows {
        let mut leaker = common::p_leaker();
        let context = common::intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer();
        assert!(referrer.errors().is_empty(), "{}", s(&item));
        let mut copy = item.clone();
        let visitor = common::visitor(&referrer, context, common::placeholder);
        match host {
            Some(host) => visitor.with_self(host).visit_item_mut(&mut copy),
            None => {
                let mut visitor = visitor;
                visitor.visit_item_mut(&mut copy)
            }
        }
        let text = s(&copy);
        assert!(
            text.contains(named) && text.contains("-> & '__tl_e0 u8"),
            "{}",
            text
        );
        referrer.finish().unwrap();
    }
}

// ── F151 ─────────────────────────────────────────────────────────────────────

/// F151 (fixed): a lifetime in the bounds of an `impl Trait` argument did not bound it.
///
/// Trigger: `impl ::p::Tr for S { fn m<'x>(a: impl ::p::Q<'x>, y: Rel<'x>) -> &'x u8 { .. } }`: the
/// bound makes `'x` early-bound, in the trait and in the copy, so the copy builds, but the Leaker
/// gave `UnconstrainedLifetime` at `Rel<'x>`, as it did not for `fn m<'x, A: ::p::Q<'x>>(a: A,
/// ..)`.
/// Fix: the bounds of an `impl Trait` argument count as those of a type parameter (fixture 9320).
#[test]
fn f151_a_lifetime_in_the_bounds_of_an_impl_trait_argument_is_bounded() {
    let rows: Vec<(Item, Vec<String>, Vec<&str>)> = vec![
        (
            parse_quote!(
                impl ::p::Tr for S {
                    fn m<'x>(a: impl ::p::Q<'x>, y: Rel<'x>) -> &'x u8 {
                        y.0
                    }
                }
            ),
            vec![],
            vec!["Rel < 'x >"],
        ),
        (
            parse_quote!(
                impl ::p::Tr for S {
                    fn m<'x>(a: impl Sized + 'x, y: Rel<'x>) -> &'x u8 {
                        y.0
                    }
                }
            ),
            vec![],
            vec!["Rel < 'x >"],
        ),
        // A bound without `'x` does not bound it.
        (
            parse_quote!(
                impl ::p::Tr for S {
                    fn m<'x>(a: impl Sized, y: Rel<'x>) -> &'x u8 {
                        y.0
                    }
                }
            ),
            vec!["UnconstrainedLifetime Rel < 'x >".to_string()],
            vec![],
        ),
    ];
    for (item, errors, entries) in &rows {
        let (found_errors, found_entries, _) = f148_leak(item);
        assert_eq!(found_errors, *errors, "{}", s(item));
        assert_eq!(found_entries, *entries, "{}", s(item));
    }
}

// ── F152 ─────────────────────────────────────────────────────────────────────

/// F152 (fixed): the self type of an impl no longer proved that its bare names are types.
///
/// Trigger: `impl ::p::Tr for Local { fn f(&self, x: ::p::W<'_, Local>) {} }` under a rule without
/// `Rules::bare_types()`: `Local` may be a const in `W<'_, Local>`, and since the self type is no
/// entry nothing read it alone as a type: `UnknownKind`, `W<'_, Local>` as written.
/// Fix: the bare names that the self type writes alone as a type (not as a generic argument) are
/// proved without reading it: no entry, error or question of the rule (more rows in
/// `bare_const.rs`).
#[test]
fn f152_the_self_type_of_an_impl_proves_its_bare_names() {
    use std::cell::RefCell;
    use std::rc::Rc;
    let mut leaker = Leaker::with_rule(common::strict_p_config());
    leaker.intern_impl(&parse_quote!(
        impl ::p::Tr for Local {
            fn f(&self, x: ::p::W<'_, Local>) {}
        }
    ));
    let referrer = leaker.into_referrer();
    assert!(referrer.errors().is_empty(), "{:?}", referrer.errors());
    assert_eq!(common::type_texts(&referrer), ["Local"]);
    // The self type asks the rule nothing.
    let asked = Rc::new(RefCell::new(Vec::new()));
    let seen = Rc::clone(&asked);
    let mut leaker = Leaker::with_rule(move |a: &Assumption| {
        seen.borrow_mut().push(s(a));
        false
    });
    leaker.intern_impl(&parse_quote!(
        impl ::p::Tr for (Local, [Other; 2]) {}
    ));
    assert!(leaker.into_referrer().clean().is_empty());
    assert!(asked.borrow().is_empty(), "{:?}", asked.borrow());
}

// ── F153 ─────────────────────────────────────────────────────────────────────

/// F153 (fixed): a type equal to that of a where predicate on a type (F139) had its own
/// `BoundCycle` outside that predicate.
///
/// Trigger: `impl<T> S<T> where Rel<T>: Clone { fn f(x: impl ::p::Tr<Rel<T>>) {} }`: the second
/// `Rel<T>` got "`Rel<T>` is in a where predicate that holds a leaked type", though it is in the
/// bound of an `impl Trait`; also in a predicate of a method that no context has, or in the bound
/// of an associated type. The predicates of the context were matched by tokens.
/// Fix: only the where predicate being visited counts; the other type is an entry (rows in the F139
/// test, fixture 9321). The copy still writes it as written there: the part of the predicate covers
/// a bound with the same tokens and context.
#[test]
fn f153_only_the_where_predicate_being_visited_holds_its_type() {
    let item: Item = parse_quote!(
        impl<T> S<T>
        where
            Rel<T>: Clone,
        {
            fn f(x: impl ::p::Tr<Rel<T>>, y: Rel<T>) {}
        }
    );
    let (errors, entries, copy) = f148_leak(&item);
    assert_eq!(errors, ["BoundCycle Rel < T >"]);
    assert_eq!(entries, ["Rel < T >"]);
    assert!(
        copy.contains("x : impl :: p :: Tr < Rel < T > > , y : P < 0usize >"),
        "{}",
        copy
    );
}

// ── F154 ─────────────────────────────────────────────────────────────────────

/// F154 (fixed): `View::visit_item_impl()` in the `enter_impl()` scope entered for the impl
/// reported a relative trait path twice.
///
/// Trigger: `enter_impl(&g, &self_ty, Some(&RelTr<Rel<T>>), |v| v.visit_item_impl(&item))`: the
/// scope checked the trait, and the impl, visited as a nested item, checked it again.
/// Fix: the impl that the scope was entered for (same `Self`, generics and trait) is not checked
/// again (more in `the_impl_that_enter_impl_is_for_gives_the_result_of_intern_impl`).
#[test]
fn f154_the_trait_of_the_impl_of_the_scope_is_checked_once() {
    use syn::visit::Visit;
    let item: ItemImpl = parse_quote!(
        impl<T> RelTr<Rel<T>> for ::p::S<T> {}
    );
    let trait_path = item.trait_.as_ref().map(|(_, path, _)| path);
    let mut leaker = common::std_leaker();
    leaker.enter_impl(&item.generics, &item.self_ty, trait_path, |view| {
        view.visit_item_impl(&item)
    });
    let referrer = leaker.into_referrer();
    assert_eq!(
        messages(referrer.errors()),
        "`RelTr<Rel<T>>` is a trait path, and a Repeater carries types only"
    );
    // Another trait is checked.
    let mut leaker = common::std_leaker();
    leaker.enter_impl(&item.generics, &item.self_ty, None, |view| {
        view.visit_item_impl(&item)
    });
    assert_eq!(leaker.into_referrer().errors().len(), 1);
}

// ── F155 ─────────────────────────────────────────────────────────────────────

/// F155 (fixed): the copy of an impl nested in a module was not rewritten when the Leaker also held
/// a `pub` struct of the same type.
///
/// Trigger: one Leaker with `pub struct S(Rel2<Self>);` and `impl S { fn f(&self) -> Rel<Self> }`
/// (interned, or visited in a scope); the copy `mod m { impl S { .. } }` kept `Rel<Self>` with
/// `finish()` Ok, so crate B did not find `Rel`, and `with_nested_self()` was not asked (fixture
/// 9324).
/// Cause: the Visitor gave every nested item of that type the struct's `Public` `Self`, but the
/// Leaker gives the entries of an impl the impl's own `Type`.
/// Fix: only a nested struct, enum or union takes the `Public` `Self`.
#[test]
fn f155_the_copy_of_an_impl_of_a_pub_struct_in_a_module_is_written() {
    let adt: Item = parse_quote!(
        pub struct S(Rel2<Self>);
    );
    let imp: Item = parse_quote!(
        impl S {
            fn f(&self) -> Rel<Self> {
                todo!()
            }
        }
    );
    for with_struct in [false, true] {
        for in_scope in [false, true] {
            let case = format!("struct {}, scope {}", with_struct, in_scope);
            let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
            if with_struct {
                common::intern_item(&mut leaker, &adt);
            }
            let context = if in_scope {
                (leaker.enter_generics(&Generics::default(), |view| view.visit_item(&imp))).0
            } else {
                common::intern_item(&mut leaker, &imp)
            };
            let referrer = leaker.into_referrer().clean();
            let mut copy: Item = if with_struct {
                parse_quote!(mod m { #adt #imp })
            } else {
                parse_quote!(mod m { #imp })
            };
            let (mut visitor, calls) = nested_visitor(&referrer, context);
            visitor.visit_item_mut(&mut copy);
            drop(visitor);
            referrer.finish().unwrap();
            let text = s(&copy);
            // The struct's entry needs no answer: its `Self` is `Public`.
            assert!(!text.contains("Rel < Self >"), "{}: {}", case, text);
            assert!(!text.contains("Rel2 < Self >"), "{}: {}", case, text);
            assert_eq!(*calls.borrow(), ["Self = S"], "{}: {}", case, text);
        }
    }
}

// ── F156 ─────────────────────────────────────────────────────────────────────

/// F156 (fixed): `<Rel>::N` in an expression of a type was an `UnknownTrait` error.
///
/// Trigger: `struct S { a: [u8; <Rel>::N] }`: the qualified path without a trait was read as an
/// associated type, which no Repeater impl can resolve, while `[u8; Rel::N]` was one entry.
/// Fix: a value path names an inherent item (a value has no inherent associated type), which crate
/// A's impl writes as written: the type that owns the expression is leaked whole (fixture 9322).
#[test]
fn f156_an_inherent_item_of_a_qualified_type_in_an_array_length_is_leaked_with_the_array() {
    for (item, entry) in [
        (
            parse_quote!(
                struct S {
                    a: [u8; <Rel>::N],
                }
            ),
            "[u8 ; < Rel > :: N]",
        ),
        (
            parse_quote!(
                struct S {
                    a: [u8; Rel::N],
                }
            ),
            "[u8 ; Rel :: N]",
        ),
    ] {
        let item: ItemStruct = item;
        let mut leaker = common::p_leaker();
        leaker.intern_struct(&item);
        let referrer = leaker.into_referrer();
        assert!(referrer.errors().is_empty(), "{:?}", referrer.errors());
        assert_eq!(common::type_texts(&referrer), [entry]);
    }
}

// ── F157 ─────────────────────────────────────────────────────────────────────

/// F157 (fixed): `with_self()` wrote every trait object host with no lifetime bound with `+
/// 'static` (#22 W1), which is not the impl's type for a trait with a lifetime bound of its own.
///
/// Trigger: crate A's `impl<'a> Plain<'a> for dyn Inner<'a>` with `trait Inner<'a>: 'a`, whose
/// entry `Rel<Self>` needs no `Self: 'a`, copied with the host `dyn Inner<'a>`: the copy wrote
/// `<(dyn Inner<'a> + 'static) as ..>::Type`, while the impl's `dyn Inner<'a>` is `+ 'a` (fixture
/// 9326: a lifetime error on stable, E0495 on 1.56).
/// Fix: the host is written as given; a trait object with no lifetime bound gets `+ 'static` only
/// for an entry that needs `Self: 'a`, which refused it before #22 W1. There a host whose trait has
/// its own lifetime bound must be written with it (`dyn Inner<'a> + 'a`).
#[test]
fn f157_a_trait_object_host_is_written_as_given_where_no_entry_needs_self_outlives() {
    let plain: ItemTrait = parse_quote!(
        trait Plain<'a> {
            fn rel(&self) -> Rel<Self>;
        }
    );
    let hosted: ItemTrait = parse_quote!(
        trait Hosted<'a>
        where
            Self: 'a,
        {
            fn me(&self) -> Wrap<'a, Self>;
        }
    );
    // The trait, the host, and the host of the entry's path with what `&'a` holds, if any.
    let rows: Vec<(&ItemTrait, Type, &str)> = vec![
        // As given: `<dyn Inner<'a> as ..>` is the impl's `dyn Inner<'a> + 'a`.
        (&plain, parse_quote!(dyn Inner<'a>), "<dynInner<'a>as"),
        (
            &plain,
            parse_quote!(dyn Inner<'a> + 'a),
            "<dynInner<'a>+'aas",
        ),
        // `Self: 'a`: the bound must be written, else it is `'static`.
        (
            &hosted,
            parse_quote!(dyn Inner<'a> + 'a),
            "<dynInner<'a>+'aasRepeater",
        ),
        (
            &hosted,
            parse_quote!(dyn Inner<'a>),
            "<(dynInner<'a>+'static)asRepeater",
        ),
    ];
    for (tr, host, written) in rows {
        let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
        let context = leaker.intern_trait(tr);
        let referrer = leaker.into_referrer().clean();
        let projection = common::projection(parse_quote!(Repeater), 7);
        let mut copy = tr.clone();
        referrer
            .visitor(context, &projection)
            .with_self(host.clone())
            .visit_item_trait_mut(&mut copy);
        let text = common::compact(&copy);
        assert!(text.contains(written), "{}: {}", s(&host), text);
        // `'static` is written only where the row says so.
        assert_eq!(
            text.contains("'static"),
            written.contains("'static"),
            "{}",
            text
        );
        let _ = referrer.finish();
    }
}

// ── F158 ─────────────────────────────────────────────────────────────────────

/// The outputs of the functions of `item` (a trait or an impl), each as `name -> output`.
fn f158_outputs(item: &Item) -> Vec<String> {
    let sigs: Vec<&Signature> = match item {
        Item::Trait(item) => (item.items.iter())
            .filter_map(|member| match member {
                TraitItem::Fn(f) => Some(&f.sig),
                _ => None,
            })
            .collect(),
        Item::Impl(item) => (item.items.iter())
            .filter_map(|member| match member {
                ImplItem::Fn(f) => Some(&f.sig),
                _ => None,
            })
            .collect(),
        _ => unreachable!("a trait or an impl"),
    };
    (sigs.iter())
        .map(|sig| format!("{} {}", sig.ident, s(&sig.output)))
        .collect()
}

/// F158 (fixed): the copy of an elided output took the lifetime that an entry wrote in place of
/// the original's `'static`.
///
/// Trigger: `trait Tr<'a> { fn m(x: Rel<&'static Self>) -> &u8; }`: the output takes `'static`.
/// The entry writes `'static` as a bound, so the copy's inputs show only the trait's `'a`, and
/// `-> &u8` took it (E0308 against the trait, `finish()` Ok). Also with `T: 'a` (the context has
/// `'a`) and with a lifetime of the method (`fn m<'x, U: 'x>`).
/// Fix: the copy keeps `-> &u8` only where its inputs show the original's lifetime alone; else it
/// writes that lifetime in the output (`-> &'static u8`), which `Substitute` keeps (fixture 9327).
#[test]
fn f158_the_copy_keeps_an_elided_output_only_where_its_inputs_show_the_original_lifetime() {
    let rows: Vec<(Item, Vec<&str>)> = vec![
        (
            parse_quote!(
                trait Tr<'a> {
                    fn m(x: Rel<&'static Self>) -> &u8;
                }
            ),
            vec!["m -> & 'static u8"],
        ),
        (
            parse_quote!(
                trait Tr<'a, T: 'a> {
                    fn m(x: Rel<&'static T>) -> &u8;
                }
            ),
            vec!["m -> & 'static u8"],
        ),
        // A lifetime of the method.
        (
            parse_quote!(
                trait Tr {
                    fn m<'x, U: 'x>(x: Rel<&'static U>) -> &u8;
                }
            ),
            vec!["m -> & 'static u8"],
        ),
        (
            parse_quote!(
                impl<'a, T: 'a> S<'a, T> {
                    pub fn m(x: Rel<&'static T>) -> &u8 {
                        &0
                    }
                }
            ),
            vec!["m -> & 'static u8"],
        ),
        // Controls: no `'a` (the inputs show none), and a second entry that adds `'a` (two inputs).
        (
            parse_quote!(
                trait Tr {
                    fn m(x: Rel<&'static Self>) -> &u8;
                }
            ),
            vec!["m -> & 'static u8"],
        ),
        (
            parse_quote!(
                trait Tr<'a, T: 'a> {
                    fn m(x: Rel<&'static T>, y: Rel2<T>) -> &u8;
                }
            ),
            vec!["m -> & 'static u8"],
        ),
        // The original's lifetime alone in the copy's inputs: kept.
        (
            parse_quote!(
                trait Tr<'a, T> {
                    fn m(x: &'a u8, y: Rel2<T>) -> &u8;
                }
            ),
            vec!["m -> & u8"],
        ),
    ];
    let projection = common::projection(repeater(), 7);
    // The copy of `item`, for `host` if any, with the Referrer and the top-level context.
    let copy_of = |item: &Item, host: Option<Type>| {
        let mut leaker = common::std_leaker();
        let context = common::intern_item(&mut leaker, item);
        let referrer = leaker.into_referrer();
        assert!(referrer.errors().is_empty(), "{}", s(item));
        let mut copy = item.clone();
        let mut visitor = referrer.visitor(context, &projection);
        match host {
            Some(host) => visitor.with_self(host).visit_item_mut(&mut copy),
            None => visitor.visit_item_mut(&mut copy),
        }
        (copy, referrer, context)
    };
    for (item, outputs) in &rows {
        let (copy, referrer, _) = copy_of(item, None);
        assert_eq!(f158_outputs(&copy), *outputs, "{}", s(item));
        referrer.finish().unwrap();
    }
    // A host with no lifetime.
    let (copy, referrer, _) = copy_of(&rows[0].0, Some(parse_quote!(Host)));
    assert_eq!(f158_outputs(&copy), ["m -> & 'static u8"]);
    referrer.finish().unwrap();
    // A use site with an argument that has a lifetime.
    let (mut copy, referrer, context) = copy_of(&rows[1].0, None);
    let given: Vec<GenericArgument> = vec![parse_quote!('q), parse_quote!(&'q u8)];
    let mut substitute = referrer
        .complete_args(context, &given, &projection)
        .unwrap();
    substitute.visit_item_mut(&mut copy);
    assert_eq!(f158_outputs(&copy), ["m -> & 'static u8"]);
    let args = "(& 'q () , & 'q u8 , & 'q & 'q u8)";
    assert!(s(&copy).contains(args), "{}", s(&copy));
    referrer.finish().unwrap();
}

// ── F160 ─────────────────────────────────────────────────────────────────────

/// F160 (fixed): an item in a block of a type was read with the scopes around it.
///
/// Trigger: `struct S<T: Clone> { a: Rel<T>, b: [u8; { struct L<T>(Rel<T>); 3 }] }`: the copy did
/// not find the entry of the array and wrote `struct L<T>(..)` with the entry of `a`, whose impl
/// needs `T: Clone` (E0277 in crate B, fixture 9330), with `finish()` Ok.
/// Cause: the context of a type took the names and `Self` in such an item for its own, and the copy
/// went into the item with the generics, `Self` and host around, and without the items of the
/// block. Crate A's impl wrote the self type into the item's `Self` (fixture 9331),
/// `complete_args()` a parameter into its own, and elision counted its lifetimes for the signature.
/// Fix: the item has its own scope, as in the Leaker: it names no generic of the type, the copy
/// visits it as a nested item, and a block declares its items for the types in it.
#[test]
fn f160_an_item_in_a_block_of_a_type_has_its_own_scope() {
    let leaked = "struct S < T : Clone > { a : P < 0usize > , b : P < 1usize > , }";
    for (item, contexts, copy) in [
        // The example, and `L<U>`, which was right.
        (
            quote!(
                struct S<T: Clone> {
                    a: Rel<T>,
                    b: [u8; {
                        struct L<T>(Rel<T>);
                        3
                    }],
                }
            ),
            ["< T : Clone >", ""],
            leaked,
        ),
        (
            quote!(
                struct S<T: Clone> {
                    a: Rel<T>,
                    b: [u8; {
                        struct L<U>(Rel<U>);
                        3
                    }],
                }
            ),
            ["< T : Clone >", ""],
            leaked,
        ),
        // A function and an impl.
        (
            quote!(
                struct S<T: Clone> {
                    a: Rel<T>,
                    b: [u8; {
                        fn f<T>(x: Rel<T>) {}
                        3
                    }],
                }
            ),
            ["< T : Clone >", ""],
            leaked,
        ),
        (
            quote!(
                struct S<T: Clone> {
                    a: Rel<T>,
                    b: [u8; {
                        struct L<T>(T);
                        impl<T> L<T> {
                            fn f(x: Rel<T>) {}
                        }
                        3
                    }],
                }
            ),
            ["< T : Clone >", ""],
            leaked,
        ),
        // A generic that the type names takes no other.
        (
            quote!(
                struct S<T: Clone, const N: usize> {
                    a: Rel<T>,
                    b: [u8; {
                        struct L<T>(Rel<T>);
                        N
                    }],
                }
            ),
            ["< T : Clone >", "< const N : usize >"],
            "struct S < T : Clone , const N : usize > { a : P < 0usize > , b : P < 1usize > , }",
        ),
    ] {
        let item: Item = parse2(item).unwrap();
        let mut leaker = common::p_leaker();
        let context = common::intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer().clean();
        let found: Vec<String> = (0..2).map(|ix| context_text(&referrer, ix)).collect();
        assert_eq!(found, contexts, "`{}`", s(&item));
        assert_eq!(
            rewrite(&referrer, context, item.clone()),
            copy,
            "`{}`",
            s(&item)
        );
        referrer.finish().unwrap();
    }
    // Copied as written for an error, the array is a part: nothing in it is replaced.
    let item: ItemStruct = parse_quote!(
        struct S<T: Clone> {
            a: Rel<T>,
            b: [u8; {
                struct L<T>(Rel<T>);
                m!()
            }],
        }
    );
    let mut leaker = common::p_leaker();
    let context = leaker.intern_struct(&item);
    let referrer = leaker.into_referrer();
    assert_eq!(referrer.errors().len(), 1);
    let copy = rewrite(&referrer, context, Item::Struct(item));
    assert!(copy.contains("struct L < T > (Rel < T >)"), "{}", copy);
    assert_eq!(referrer.finish().unwrap_err().len(), 1);
}

/// F160: the copy writes no host and no entry of the scope around in an item of a block of a type,
/// and the items of the block hide the entries that name them there.
#[test]
fn f160_the_copy_of_an_item_in_a_block_of_a_type_keeps_its_meaning() {
    // The own `Self` of `L` is not the host.
    let item: Item = parse_quote!(
        impl<T> ::p::Tr for S<T> {
            fn f(
                &self,
                a: Rel<T>,
                x: [u8; {
                    struct L(Option<Box<Self>>);
                    3
                }],
            ) {
            }
        }
    );
    let mut leaker = common::p_leaker();
    let context = common::intern_item(&mut leaker, &item);
    let referrer = leaker.into_referrer();
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder)
        .with_self(parse_quote!(Host<T>))
        .visit_item_mut(&mut copy);
    let text = s(&copy);
    assert!(
        text.contains("struct L (Option < Box < Self > >)"),
        "{}",
        text
    );
    referrer.finish().unwrap();
    // `Rel` is the block's own in `A`, and `T` is that of `L`; `Rel` of the module hides it.
    let item: ItemStruct = parse_quote!(
        struct S<T: Clone> {
            a: Option<Rel>,
            b: [u8; {
                struct Rel;
                type A = Option<Rel>;
                3
            }],
            c: [u8; {
                struct L<T>(Rel2<T>);
                3
            }],
        }
    );
    let mut leaker = common::p_leaker();
    let context = leaker.intern_struct(&item);
    let referrer = leaker.into_referrer().clean();
    assert_eq!(
        rewrite(&referrer, context, Item::Struct(item.clone())),
        "struct S < T : Clone > { a : P < 0usize > , \
         b : [u8 ; { struct Rel ; type A = Option < Rel > ; 3 }] , c : P < 1usize > , }"
    );
    for (declared, hidden) in [("T", false), ("Rel2", true)] {
        let declared = common::ident(declared);
        let copy = rewrite(
            &referrer,
            context,
            parse_quote!(mod m { pub struct #declared; #item }),
        );
        assert_eq!(copy.contains("P < 1usize >"), !hidden, "{}", copy);
    }
}

/// F160: crate A's impl keeps the own `Self` of an item of a block of a type, `complete_args()` its
/// own generics, and elision counts none of the lifetimes in an expression of a type.
#[test]
fn f160_an_item_in_a_block_of_a_type_is_left_alone() {
    for item in [
        quote!(
            trait Tr {
                fn f(
                    &self,
                ) -> Rel<
                    Self,
                    [u8; {
                        struct L(Option<Box<Self>>);
                        3
                    }],
                >;
            }
        ),
        quote!(
            pub struct S<T> {
                a: Rel<
                    Self,
                    [u8; {
                        struct L(Option<Box<Self>>);
                        3
                    }],
                >,
                t: T,
            }
        ),
    ] {
        let item: Item = parse2(item).unwrap();
        let mut leaker = common::p_leaker();
        common::intern_item(&mut leaker, &item);
        let referrer = leaker.into_referrer().clean();
        let impls = common::impls(&referrer, common::test_projection());
        let ty = s(&impls[0].ty);
        assert!(ty.contains("struct L (Option < Box < Self > >)"), "{}", ty);
    }
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(
        T,
        U = [u8; {
            struct L<T>(T);
            3
        }]
    );
    let completed = complete_args_of(&params, &arguments(&["u8"])).unwrap();
    assert_eq!(s(&completed[1]), "[u8 ; { struct L < T > (T) ; 3 }]");
    // F128's signature, with a function in an array length: its `&u8` are not inputs of the bound.
    let item: Item = parse_quote!(
        struct S<'a, T>(T, &'a u8)
        where
            T: Fn(
                ::core::slice::Iter<u8>,
                Self,
                [u8; {
                    fn g(a: &u8) -> &u8 {
                        a
                    }
                    3
                }],
            ) -> &u8;
    );
    let mut leaker = common::p_leaker();
    let context = common::intern_item(&mut leaker, &item);
    let referrer = leaker.into_referrer();
    let mut copy = item.clone();
    common::visitor(&referrer, context, common::placeholder)
        .with_self(parse_quote!(Host<'a, T>))
        .visit_item_mut(&mut copy);
    assert_eq!(
        s(&copy),
        "struct S < 'a , T > (T , & 'a u8) where T : for < '__tl_h0 > Fn (:: core :: slice :: \
         Iter < '__tl_h0 , u8 > , Host < 'a , T > , [u8 ; { fn g (a : & u8) -> & u8 { a } 3 }] ,) \
         -> & '__tl_h0 u8 ;"
    );
    referrer.finish().unwrap();
}

// ── F159 ─────────────────────────────────────────────────────────────────────

/// F159 (fixed): the entry in a default of a struct, an enum or a union kept the bounds that name
/// `Self`, though it had no `Self`.
///
/// Trigger: `pub struct S<'a, U: 'a, V: ?Sized = Rel<U>> where U: Fn(&Self) -> &u8 { .. }`: the
/// impl of `Rel<U>` was for any `__S` with `U: Fn(&__S) -> &u8`, so the copy wrote a host in the
/// default: its own type names `V` there (E0128), `()` needs `U: Fn(&()) -> &u8` (E0277).
/// Fix: as F41 for a nested item: the entry takes none of the bounds that name `Self` (rustc reads
/// a default without them: `T::A` is E0220 there, `<T as Tr<Self>>::A` E0735), so its impl is for
/// `()`. A trait's default keeps them: the copy writes `Self` there (F65). Fixture 9328.
#[test]
fn f159_an_entry_in_a_default_of_a_struct_takes_no_bound_that_names_self() {
    let rows: Vec<(Item, &str)> = vec![
        (
            parse_quote!(
                pub struct S<'a, U: 'a, V: ?Sized = Rel<U>>
                where
                    U: ::core::ops::Fn(&Self) -> &u8,
                {
                    a: U,
                    b: &'a V,
                }
            ),
            "< 'a , U : 'a >",
        ),
        (
            parse_quote!(
                pub enum E<T: Clone + ::core::convert::AsRef<Self>, U = Rel<T>> {
                    A(T),
                    B(U),
                }
            ),
            "< T : Clone >",
        ),
        (
            parse_quote!(
                pub union Un<T: Copy + ::core::convert::AsRef<Self>, U: Copy = Rel<T>> {
                    a: ::core::mem::ManuallyDrop<T>,
                    b: ::core::mem::ManuallyDrop<U>,
                }
            ),
            "< T : Copy >",
        ),
        // `Self: 'a` goes too.
        (
            parse_quote!(
                pub struct S<'a, T: ::core::convert::AsRef<Self>, U = Rel<&'a T>>(&'a T, U)
                where
                    Self: 'a;
            ),
            "< 'a , T : 'a >",
        ),
    ];
    let projection = common::projection(repeater(), 7);
    for (item, generics) in &rows {
        let what = s(item);
        let mut leaker = common::std_leaker();
        let context = common::intern_item(&mut leaker, item);
        let referrer = leaker.into_referrer();
        assert_eq!(referrer.iter().count(), 1, "{}", what);
        assert!(common::entry(&referrer, 0).self_ty.is_none(), "{}", what);
        assert_eq!(context_text_with_where(&referrer, 0), *generics, "{}", what);
        let r = impl_of(&referrer, 0);
        assert_eq!(r.self_ty, parse_quote!(()), "{}", what);
        assert!(
            !s(&r.item).contains("Self") && !s(&r.item).contains("__S"),
            "{}",
            what
        );
        // The copy writes the default with the host `()`, whatever host it is given.
        let mut copy = item.clone();
        let host: Type = parse_quote!(::l::S);
        let mut visitor = referrer.visitor(context, &projection).with_self(host);
        visitor.visit_item_mut(&mut copy);
        drop(visitor);
        let default = common::projection(repeater(), 7)
            .type_of(
                &parse_quote!(()),
                common::entry(&referrer, 0),
                common::entry_id_at(&referrer, 0),
            )
            .unwrap();
        assert!(
            s(&copy).contains(&format!("= {}", s(&default))),
            "{}: {}",
            what,
            s(&copy)
        );
        referrer.finish().unwrap();
    }

    // A struct entered with `enter_type()`, as the outermost scope or nested in one: the same.
    let (generics, ident) = match &rows[0].0 {
        Item::Struct(item) => (item.generics.clone(), item.ident.clone()),
        _ => unreachable!(),
    };
    let mut leaker = common::std_leaker();
    leaker.enter_type(&ident, &generics, |_| ());
    leaker.enter_generics(&Generics::default(), |view| {
        view.enter_type(&ident, &generics, |_| ());
    });
    let referrer = leaker.into_referrer();
    assert_eq!(referrer.iter().count(), 1);
    assert_eq!(context_text_with_where(&referrer, 0), rows[0].1);

    // A use site writes the default through `()` too.
    let item = &rows[0].0;
    let mut leaker = common::std_leaker();
    let context = common::intern_item(&mut leaker, item);
    let referrer = leaker.into_referrer();
    let args = common::completed_args_for(
        &referrer,
        context,
        &generics,
        &[parse_quote!('q), parse_quote!(X)],
        &projection,
    )
    .unwrap();
    assert!(s(&args[2]).starts_with("< () as"), "{}", s(&args[2]));

    // The control: a trait keeps the bound, and its copy writes `Self` in the default.
    let item: Item = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = Rel<T>> {
            fn f(&self, u: U);
        }
    );
    let mut leaker = common::std_leaker();
    let context = common::intern_item(&mut leaker, &item);
    let referrer = leaker.into_referrer();
    assert_eq!(
        context_text(&referrer, 0),
        "< T : :: core :: convert :: AsRef < Self > >"
    );
    let mut copy = item.clone();
    referrer
        .visitor(context, &projection)
        .visit_item_mut(&mut copy);
    assert!(s(&copy).contains("U = < Self as"), "{}", s(&copy));
    referrer.finish().unwrap();
}

// ── F161 ─────────────────────────────────────────────────────────────────────

/// F161 (fixed): the entry in a default of a struct, an enum or a union lost the whole bound that
/// named `Self` in a binding, though the leaked type may need the rest.
///
/// Trigger: `pub struct S<T: Iterator<Item = Self>, U = W<T>>` with `struct W<T: Iterator>`: the
/// entry `W<T>` had the context `<T>`, so the impl of crate A failed (E0277).
/// Fix: a binding or constraint that names `Self` goes, and the rest of the bound stays, as the
/// bound implies it (`T: Iterator`); a bound that names `Self` elsewhere goes whole (`AsRef<Self>`,
/// and `Fn(u8) -> Self`, as `Fn(u8)` means `-> ()`). Fixture 9336.
#[test]
fn f161_a_default_keeps_a_bound_without_the_bindings_that_name_self() {
    let rows: Vec<(Item, &str)> = vec![
        (
            parse_quote!(
                pub struct S<T: Iterator<Item = Self>, U = W<T>>(pub T, pub U);
            ),
            "< T : Iterator >",
        ),
        (
            parse_quote!(
                pub struct S<T, U = W<T>>(pub T, pub U)
                where
                    T: Clone + Iterator<Item = Self>;
            ),
            "< T : Clone + Iterator >",
        ),
        (
            parse_quote!(
                pub enum E<T: Clone + Iterator<Item = (u8, Self)>, U = W<T>> {
                    A(T),
                    B(U),
                }
            ),
            "< T : Clone + Iterator >",
        ),
        (
            parse_quote!(
                pub struct S<T: ::p::Tr<A = Vec<Self>, B = u8>, U = W<T>>(pub T, pub U);
            ),
            "< T : :: p :: Tr < B = u8 > >",
        ),
        // A generic associated type, a binder, a constraint.
        (
            parse_quote!(
                pub struct S<T: ::p::G<A<'static> = Self>, U = W<T>>(pub T, pub U);
            ),
            "< T : :: p :: G >",
        ),
        (
            parse_quote!(
                pub struct S<T, U = W<T>>(pub T, pub U)
                where
                    for<'x> T: ::p::G<A<'x> = &'x Self>;
            ),
            "< T > where for < 'x > T : :: p :: G",
        ),
        (
            parse_quote!(
                pub struct S<T: ::p::H<A: Into<Self>>, U = W<T>>(pub T, pub U);
            ),
            "< T : :: p :: H >",
        ),
        // The controls: `Self` in a trait argument or in a parenthesized bound drops it whole.
        (
            parse_quote!(
                pub struct S<T: Clone + AsRef<Self>, U = W<T>>(pub T, pub U);
            ),
            "< T : Clone >",
        ),
        (
            parse_quote!(
                pub struct S<T: ::p::Tr<Vec<Self>, B = u8>, U = W<T>>(pub T, pub U);
            ),
            "< T >",
        ),
        (
            parse_quote!(
                pub struct S<T: Fn(u8) -> Self, U = W<T>>(pub T, pub U);
            ),
            "< T >",
        ),
    ];
    let projection = common::projection(repeater(), 7);
    for (item, generics) in &rows {
        let what = s(item);
        // Analyzed as the item, and nested in a scope (F41): the same context.
        let mut leaker = common::std_leaker();
        let context = common::intern_item(&mut leaker, item);
        let referrer = leaker.into_referrer();
        let nested = nested_analysis(item).clean();
        for referrer in [&referrer, &nested] {
            assert_eq!(referrer.iter().count(), 1, "{}", what);
            assert!(common::entry(referrer, 0).self_ty.is_none(), "{}", what);
            assert_eq!(context_text_with_where(referrer, 0), *generics, "{}", what);
            assert_eq!(impl_of(referrer, 0).self_ty, parse_quote!(()), "{}", what);
        }
        let again: Referrer = parse2(quote!(#referrer)).unwrap();
        assert_eq!(again, referrer, "{}", what);
        // The copies find the entry of the default.
        let mut copy = item.clone();
        referrer
            .visitor(context, &projection)
            .visit_item_mut(&mut copy);
        assert!(s(&copy).contains("= < () as"), "{}: {}", what, s(&copy));
        for nest in NESTS {
            let (copy, _) = nested_copy(nest, item);
            assert!(
                s(&copy).contains("= P < 0usize >"),
                "{}: {}",
                what,
                s(&copy)
            );
        }
        // So does a use site.
        let generics = match item {
            Item::Struct(item) => &item.generics,
            Item::Enum(item) => &item.generics,
            _ => unreachable!(),
        };
        let args = common::completed_args_for(
            &referrer,
            context,
            generics,
            &[parse_quote!(X)],
            &projection,
        )
        .unwrap();
        assert!(
            s(&args[1]).starts_with("< () as"),
            "{}: {}",
            what,
            s(&args[1])
        );
        referrer.finish().unwrap();
    }
}

// ── F162 ─────────────────────────────────────────────────────────────────────

/// F162 (fixed): the default of a nested trait's parameter, inside a `for<..>`, was looked up with
/// the trait's `Self`.
///
/// Trigger: `trait Tr<T: AsRef<Self>, U = for<'x> fn(&'x Rel<T>)>` visited by `View::visit_item()`:
/// the copy kept `Rel<T>` as written, or took the entry of a method for the trait's `Self`, whose
/// arguments name `U` (E0128).
/// Cause: the Visitor unset `Self` on the innermost scope, the binder's, not the trait's.
/// Fix: the lookup unsets it on the trait's scope, as for a struct (`Defaults::OwnDefault`).
/// Fixture 9337.
#[test]
fn f162_the_default_of_a_nested_trait_is_found_inside_a_binder() {
    let rows: Vec<(Item, Item)> = vec![
        (
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>, U = for<'x> fn(&'x Rel<T>)> {
                    fn f(&self, u: U);
                }
            ),
            parse_quote!(
                pub trait Tr<T: ::core::convert::AsRef<Self>, U = for<'x> fn(&'x P<0usize>)> {
                    fn f(&self, u: U);
                }
            ),
        ),
        (
            parse_quote!(
                pub trait Tr<
                    T: ::core::convert::AsRef<Self>,
                    U: ?Sized = dyn for<'x> Fn(&'x Rel<T>),
                >
                {
                    fn f(&self, u: &U);
                }
            ),
            parse_quote!(
                pub trait Tr<
                    T: ::core::convert::AsRef<Self>,
                    U: ?Sized = dyn for<'x> Fn(&'x P<0usize>),
                >
                {
                    fn f(&self, u: &U);
                }
            ),
        ),
        (
            parse_quote!(
                pub trait Tr<
                    T: ::core::convert::AsRef<Self>,
                    U = Box<dyn for<'x> Fn(&'x u8) -> Rel<T>>,
                >
                {
                    fn f(&self, u: U);
                }
            ),
            parse_quote!(
                pub trait Tr<
                    T: ::core::convert::AsRef<Self>,
                    U = Box<dyn for<'x> Fn(&'x u8) -> P<0usize>>,
                >
                {
                    fn f(&self, u: U);
                }
            ),
        ),
    ];
    for (item, expected) in &rows {
        for nest in NESTS {
            let what = format!("{:?} `{}`", nest, s(item));
            let (copy, referrer, calls) = nested_copy_logged(nest, item);
            // The entry analyzed without `Self`: no closure.
            assert!(calls.is_empty(), "{}: {:?}", what, calls);
            assert_eq!(entries_of(&referrer, "Rel < T >"), [(0, false)], "{}", what);
            assert_eq!(s(&copy), s(expected), "{}", what);
        }
    }

    // A method has the same type, an entry for the trait's `Self`: the default takes the other.
    let item: Item = parse_quote!(
        pub trait Tr<T: ::core::convert::AsRef<Self>, U = for<'x> fn(&'x Rel<T>)> {
            fn f(&self, u: U);
            fn g(&self, x: Rel<T>);
        }
    );
    for nest in NESTS {
        let what = format!("{:?}", nest);
        let (copy, referrer, calls) = nested_copy_logged(nest, &item);
        assert_eq!(calls, ["Self: Tr < T , U >"], "{}", what);
        let own = entries_of(&referrer, "Rel < T >");
        let alone = own
            .iter()
            .find(|(ix, _)| common::entry(&referrer, *ix).self_ty.is_none());
        let trait_self = own
            .iter()
            .find(|(ix, _)| common::entry(&referrer, *ix).self_ty.is_some());
        let (alone, trait_self) = (alone.unwrap().0, trait_self.unwrap().0);
        let expected: Item = parse_quote!(
            pub trait Tr<T: ::core::convert::AsRef<Self>, U = for<'x> fn(&'x P<#alone>)> {
                fn f(&self, u: U);
                fn g(&self, x: P<#trait_self>);
            }
        );
        assert_eq!(s(&copy), s(&expected), "{}", what);
    }
}

// ── F163 ─────────────────────────────────────────────────────────────────────

/// F163 (fixed): the names of a bound or a where predicate were read in its tokens, also in an item
/// of a block, whose generics are its own.
///
/// Trigger: `struct S<T, U = W<T>>(T, U) where T: ::p::Tr<{ struct L<U>(U); 3 }>`: the default's
/// generics left out the predicate (it seemed to name `U`) and the Visitor's lookup took `U`, so the
/// copy wrote `W<T>` as written. A method's `where [u8; { struct L<'b>(..); 3 }]: Sized` bound its
/// `'b` (no error, E0195 in a copy); `where [u8; { struct L<T>(T); 3 }]: Sized` went to `T`.
/// Fix: the names are read as syntax, not in the items of blocks (`util::outer_names()`).
/// Fixture 9338.
#[test]
fn f163_an_item_in_a_block_of_a_predicate_names_no_generic_around() {
    let item: Item = parse_quote!(
        pub struct S<T: Clone>
        where
            [u8; {
                struct L<T>(T);
                3
            }]: Sized,
        {
            pub a: Rel<T>,
        }
    );
    let mut leaker = common::std_leaker();
    common::intern_item(&mut leaker, &item);
    let referrer = leaker.into_referrer();
    assert_eq!(context_text_with_where(&referrer, 0), "< T : Clone >");

    // The default's entry has the predicate, and the copy finds it.
    let item: Item = parse_quote!(
        pub struct S<T, U = W<T>>(pub T, pub U)
        where
            T: ::p::Tr<
                {
                    struct L<U>(U);
                    3
                },
            >;
    );
    let mut leaker = common::std_leaker();
    let context = common::intern_item(&mut leaker, &item);
    let referrer = leaker.into_referrer();
    assert_eq!(
        context_text_with_where(&referrer, 0),
        "< T : :: p :: Tr < { struct L < U > (U) ; 3 } , > >"
    );
    let mut copy = item.clone();
    let projection = common::projection(repeater(), 7);
    referrer
        .visitor(context, &projection)
        .visit_item_mut(&mut copy);
    assert!(s(&copy).contains("U = < () as"), "{}", s(&copy));
    referrer.finish().unwrap();

    // A lifetime of an item in a block does not bound the method's: the error is that of the
    // method without the predicate.
    let errors = |item: &Item| {
        let mut leaker = common::std_leaker();
        common::intern_item(&mut leaker, item);
        common::described(leaker.into_referrer().errors())
    };
    let with: Item = parse_quote!(
        pub trait Tr {
            fn m<'b>(&self, x: Held<'b>) -> &'b u8
            where
                [u8; {
                    struct L<'b>(&'b u8);
                    3
                }]: Sized;
        }
    );
    let without: Item = parse_quote!(
        pub trait Tr {
            fn m<'b>(&self, x: Held<'b>) -> &'b u8;
        }
    );
    assert_eq!(errors(&with), errors(&without));
    assert_eq!(errors(&without).len(), 1);
}

// ── F164 ─────────────────────────────────────────────────────────────────────

/// F164 (fixed): a local of an expression in a type (a binding, an item of a block, a label), named
/// like a generic, was read as the generic by the context.
///
/// Trigger: `struct S<T, const N: usize> { b: [u8; { let mut N = 3; N += Rel::<u8>::N; N }], .. }`:
/// the Leaker's walk knows the local, so the entry had no context, but the Visitor's context took
/// `N` and did not find the entry: the copy wrote the array as written (E0433). A label (`'a: loop
/// { break 'a .. }`) gave a context with `'a`.
/// Fix: the context's name walk leaves out the locals of the outermost expression (in valid Rust it
/// names a generic only alone) and the labels. A capital name in a pattern is still a path, as for
/// the Leaker's walk. Fixture 9339.
#[test]
fn f164_a_local_of_an_expression_in_a_type_is_no_generic() {
    let rows: Vec<(Item, &str)> = vec![
        (
            parse_quote!(
                pub struct S<T: Clone> {
                    pub b: [u8; {
                        struct T;
                        Rel::<T>::N
                    }],
                    pub t: T,
                }
            ),
            "",
        ),
        (
            parse_quote!(
                pub struct S<T, const N: usize> {
                    pub b: [u8; {
                        let mut N = 3;
                        N += Rel::<u8>::N;
                        N
                    }],
                    pub t: T,
                }
            ),
            "",
        ),
        (
            parse_quote!(
                pub struct S<T, const x: usize> {
                    pub b: [u8; match Rel::<u8>::N {
                        x => x + 1,
                    }],
                    pub t: T,
                }
            ),
            "",
        ),
        (
            parse_quote!(
                pub struct S<'a, T> {
                    pub b: [u8; 'a: loop {
                        break 'a Rel::<u8>::N;
                    }],
                    pub t: T,
                    pub r: &'a u8,
                }
            ),
            "",
        ),
        // The control: a capital name in a pattern is read as a path.
        (
            parse_quote!(
                pub struct S<T: Clone> {
                    pub b: [u8; {
                        let T = 3;
                        T + Rel::<u8>::N
                    }],
                    pub t: T,
                }
            ),
            "< T : Clone >",
        ),
    ];
    let projection = common::projection(repeater(), 7);
    for (item, generics) in &rows {
        let what = s(item);
        let mut leaker = common::std_leaker();
        let context = common::intern_item(&mut leaker, item);
        let referrer = leaker.into_referrer();
        assert_eq!(referrer.iter().count(), 1, "{}", what);
        assert_eq!(context_text_with_where(&referrer, 0), *generics, "{}", what);
        let mut copy = item.clone();
        referrer
            .visitor(context, &projection)
            .visit_item_mut(&mut copy);
        assert!(s(&copy).contains("b : < () as"), "{}: {}", what, s(&copy));
        referrer.finish().unwrap();
    }
}

// ── F165 ─────────────────────────────────────────────────────────────────────

/// F165 (fixed): an entry was hidden by an item declared beside the copy whose name only a generic
/// of a method or an associated type, in an item in a block of the entry, had.
///
/// Trigger: `mod m { struct U9; struct S9 { a: [u8; { struct L; impl L { fn m<U9>(_: U9) {} }
/// crate::Rel::<u8>::N }] } }`: the copy wrote the array as written, and `crate::Rel` failed to
/// resolve in crate B (E0433).
/// Fix: `Referrer::hidden_by()` leaves out the generics of methods and associated types too, as
/// the Leaker reads them as generics. Fixture 9340.
#[test]
fn f165_a_generic_of_a_method_in_a_block_hides_no_entry() {
    let rows: Vec<(Item, bool)> = vec![
        (
            parse_quote!(
                pub mod m {
                    pub struct U9;
                    pub struct S9 {
                        pub a: [u8; {
                            struct L;
                            impl L {
                                fn m<U9>(_: U9) {}
                            }
                            crate::Rel::<u8>::N
                        }],
                    }
                }
            ),
            false,
        ),
        (
            parse_quote!(
                pub mod m {
                    pub struct U9;
                    pub struct S9 {
                        pub a: [u8; {
                            trait L {
                                fn m<U9>(_: U9) {}
                            }
                            crate::Rel::<u8>::N
                        }],
                    }
                }
            ),
            false,
        ),
        (
            parse_quote!(
                pub mod m {
                    pub struct U9;
                    pub struct S9 {
                        pub a: [u8; {
                            trait Tr {
                                type G<X>;
                            }
                            struct L;
                            impl Tr for L {
                                type G<U9> = Option<U9>;
                            }
                            crate::Rel::<u8>::N
                        }],
                    }
                }
            ),
            false,
        ),
        // The control: the method names the item beside the copy, which hides the entry.
        (
            parse_quote!(
                pub mod m {
                    pub struct U9;
                    pub struct S9 {
                        pub a: [u8; {
                            struct L;
                            impl L {
                                fn m(_: U9) {}
                            }
                            crate::Rel::<u8>::N
                        }],
                    }
                }
            ),
            true,
        ),
    ];
    let projection = common::projection(repeater(), 7);
    for (item, hidden) in &rows {
        let what = s(item);
        let mut leaker = common::std_leaker();
        let context = common::intern_item(&mut leaker, item);
        let referrer = leaker.into_referrer();
        assert_eq!(referrer.iter().count(), 1, "{}", what);
        let mut copy = item.clone();
        referrer
            .visitor(context, &projection)
            .visit_item_mut(&mut copy);
        assert_eq!(s(&copy) == s(item), *hidden, "{}: {}", what, s(&copy));
        referrer.finish().unwrap();
    }
}
