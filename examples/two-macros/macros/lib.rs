//! The proc macros of the two-macro example of `type-leak`.
//!
//! The example is a trait defined in one crate and implemented for a wrapper in another:
//!
//! ```text
//!  repo (crate A)                              app (crate B)
//!  ---------------                             -------------
//!  #[export_trait]                             #[repo::forward(repo::Repo)]
//!  pub trait Repo<K> { .. }                    struct Cached(InMemory);
//!    |  analyzes the trait with type-leak         |  asks `repo` for the Referrer
//!    |  emits the Repeater impls                  v
//!    |  emits macro_rules! __tl_Repo  ----->  repo::__tl_Repo! { .. }
//!    v                                            |  adds `$crate::Repeater`, the id, the
//!  (the trait, as written)                        |  Referrer and the top-level ContextId
//!                                                 v
//!                                              repo_macros::__forward_finish! { .. }
//!                                                 writes `impl Repo<K> for Cached`, with
//!                                                 the types of the signatures replaced
//! ```
//!
//! What a macro of this kind has to decide, and where this example decides it:
//!
//! - The Repeater is a module of crate A (`repo::__repeater`, here at its root), which
//!   `define_repeater!` writes with `repeater_definition()`: 17 traits and the macro
//!   `__repeater_proj!`. It cannot be in the proc-macro crate (which exports only macros), and it
//!   cannot be in a third crate: crate A implements the traits for any `Self`
//!   (`impl<S: ?Sized> __repeater::Repeater9<..> for S`), which the orphan rule allows only for a
//!   local trait. The macros write the Repeater impls with `ToTokens` of `RepeaterImpl` (which
//!   writes the `KEY` itself) and the projection with `Projection::of()`, a call of that macro,
//!   not by hand. Crate B needs only the path of the module.
//! - Crate B cannot be given the Referrer by crate A directly, because crate A does not know the
//!   input of B's macro. So crate A defines a `macro_rules!` which B calls; it adds what only A
//!   knows (`$crate::__repeater`, the id, the Referrer, the top-level `ContextId`, the trait) to the
//!   input and calls the proc macro of crate B's side. `repo` re-exports this crate, so that B
//!   needs `repo` alone.
//! - The id of a trait (the high half of the `KEY` of the Repeater, `Projection::key()`) is a
//!   hash of the name of the crate and of the trait. A proc macro does not know the path of the
//!   item, and it needs only a number that no other exported trait of the crate has. It is written
//!   into both the impls and the macro of A, so both sides agree.
//! - The Repeater impls are written for all the entries (`Referrer::repeater_impls()`): crate
//!   B's macro replaces every one. A type of another crate (`::foo::X`) is an entry too; to have
//!   the copy write it as it is, give the Leaker `Rules::external_crates()` (the crate must be the
//!   same crate on both sides).
//! - Crate A vouches that a primitive type (`usize`) is the same in crate B
//!   (`Referrer::assume()` with `Rules::primitive()`): such a type is no entry, and the copy writes
//!   it as written. Crate A emits `Referrer::assertions()` too, which fails if a primitive name is
//!   shadowed there. Give a rule to `Leaker::with_rule()` instead if you can: it finds more.
//! - The errors. Crate A reads the default bodies too (`check_bodies`), and refuses the errors
//!   in the parts that crate B copies: the signatures. An error in a default body goes on, inside
//!   the Referrer: crate B cuts the bodies (the impl it writes calls the wrapped type), so its
//!   copy does not write that path. Crate B ends with `Referrer::finish()?`, which reports only
//!   the errors that its copy writes.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::{format_ident, quote, ToTokens};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use syn::parse::{Parse, ParseStream};
use syn::visit_mut::VisitMut;
use syn::{
    parse_macro_input, parse_quote, GenericArgument, GenericParam, Ident, ImplItem, ItemStruct,
    ItemTrait, Path, PathArguments, Token, TraitItem,
};
use type_leak::{repeater_definition, ContextId, ErrorItem, Leaker, Projection, Referrer, Rules};

// ---------------------------------------------------------------------------------------------
// Crate A: `define_repeater!` and `#[export_trait]`

/// Writes the Repeater module of crate A: `define_repeater!(__repeater);`. This example puts it at
/// the root of the crate, `crate::__repeater` (see `repeater_definition()`).
#[proc_macro]
pub fn define_repeater(input: TokenStream) -> TokenStream {
    let module = parse_macro_input!(input as Ident);
    repeater_definition(&parse_quote!(crate::#module))
        .into_token_stream()
        .into()
}

/// Analyzes the trait, and writes it back with the Repeater impls for its leaked types and the
/// macro `__tl_<Trait>!` that crate B calls (see the documentation of the crate).
#[proc_macro_attribute]
pub fn export_trait(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let item_trait = parse_macro_input!(item as ItemTrait);

    // 1. Analyze the trait. The `ContextId` names the scope of its generics and `Self`: crate B
    //    needs it to rewrite a copy. A type that names `Self` is leaked whole. The default bodies
    //    are read too: crate B cuts them, so an error in one is not for this macro to refuse.
    let mut leaker = Leaker::new();
    leaker.check_bodies = true;
    let top_level = leaker.intern_trait(&item_trait);
    // The copy writes a primitive type as written: it is the same type in crate B. So it is no
    // entry, and `assertions()` checks that crate A does not shadow its name.
    let referrer = leaker.into_referrer().assume(Rules::new().primitive());
    // The other errors are in the parts that crate B copies. This macro accepts none of them. The
    // trait is still written as it is, which the crate needs, and crate B gets neither the impls
    // nor the macro.
    let errors: TokenStream2 = (referrer.errors().iter())
        .filter(|error| !error.place.in_value)
        .map(ErrorItem::emit)
        .collect();
    if !errors.is_empty() {
        // Each path that cannot be leaked, at its own span, with the notes and the help.
        return quote!(#item_trait #errors).into();
    }

    // 2. One Repeater impl for each entry, written next to the trait, where the relative paths of
    //    the entries mean what they mean in the trait. `ToTokens` of each writes its `KEY`.
    let id = id_of(&item_trait);
    let projection = Projection::new(parse_quote!(crate::__repeater), id);
    let impls = referrer.repeater_impls(&projection);
    let assertions = referrer.assertions();

    // 3. The macro that crate B calls. `$crate` is crate A, whatever the name B gives it.
    let macro_name = format_ident!("__tl_{}", item_trait.ident);
    quote! {
        #item_trait
        #(#impls)*
        #assertions
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #macro_name {
            ($($input:tt)*) => {
                $crate::__macros::__forward_finish! {
                    $crate::__repeater, #id, #referrer, #top_level, #item_trait ; $($input)*
                }
            };
        }
    }
    .into()
}

fn id_of(item: &ItemTrait) -> u64 {
    let mut hasher = DefaultHasher::new();
    std::env::var("CARGO_CRATE_NAME")
        .unwrap_or_default()
        .hash(&mut hasher);
    item.ident.to_string().hash(&mut hasher);
    hasher.finish()
}

// ---------------------------------------------------------------------------------------------
// Crate B: `#[forward(path::Trait)]` or `#[forward(path::Trait<Args>)]`

/// Implements the trait for a wrapper `struct W(Inner);` by calling `Inner`.
///
/// With `#[forward(repo::Repo)]` the impl is generic over the generics of the trait
/// (`impl<K> Repo<K> for W`). With `#[forward(repo::Repo<u8>)]` it is for these arguments.
#[proc_macro_attribute]
pub fn forward(attr: TokenStream, item: TokenStream) -> TokenStream {
    let trait_path = parse_macro_input!(attr as Path);
    let item = TokenStream2::from(item);
    // `repo::Repo<u8>` is exported by `repo::__tl_Repo!`.
    let mut macro_path = trait_path.clone();
    let last = macro_path
        .segments
        .last_mut()
        .expect("a path has a segment");
    last.ident = format_ident!("__tl_{}", last.ident);
    last.arguments = PathArguments::None;
    quote!(#macro_path! { #trait_path ; #item }).into()
}

/// The input that `repo::__tl_<Trait>!` gives, then the arguments of `#[forward(..)]` and the item.
struct Finish {
    /// The Repeater module as crate B names it: its path and the id of the Leaker.
    projection: Projection,
    referrer: Referrer,
    top_level: ContextId,
    item_trait: ItemTrait,
    trait_path: Path,
    wrapper: ItemStruct,
}

impl Parse for Finish {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let repeater = input.parse()?;
        input.parse::<Token![,]>()?;
        let id = input.parse::<syn::LitInt>()?.base10_parse()?;
        input.parse::<Token![,]>()?;
        let projection = Projection::new(repeater, id);
        // `Referrer` and `ContextId` read what `ToTokens` wrote.
        let referrer = input.parse()?;
        input.parse::<Token![,]>()?;
        let top_level = input.parse()?;
        input.parse::<Token![,]>()?;
        let item_trait = input.parse()?;
        input.parse::<Token![;]>()?;
        let trait_path = input.parse()?;
        input.parse::<Token![;]>()?;
        let wrapper = input.parse()?;
        Ok(Finish {
            projection,
            referrer,
            top_level,
            item_trait,
            trait_path,
            wrapper,
        })
    }
}

#[doc(hidden)]
#[proc_macro]
pub fn __forward_finish(input: TokenStream) -> TokenStream {
    let finish = parse_macro_input!(input as Finish);
    match forward_impl(finish) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

fn forward_impl(finish: Finish) -> syn::Result<TokenStream2> {
    let Finish {
        projection,
        referrer,
        top_level,
        item_trait,
        trait_path,
        wrapper,
    } = finish;
    let name = &wrapper.ident;
    let inner = match wrapper.fields.iter().next() {
        Some(field) if wrapper.fields.len() == 1 => &field.ty,
        _ => {
            return Err(syn::Error::new_spanned(
                &wrapper,
                "expected a struct of one field",
            ))
        }
    };
    let generics = &item_trait.generics;

    // Where the copy is: `impl<K> Repo<K> for W` declares the generics of the trait itself (nothing
    // is substituted). `impl Repo<u8> for W` gives them arguments, which the `Substitute` of
    // `complete_args()` writes into the signatures of the copy (`t: K`, `&'a self`, and the paths
    // through the Repeater).
    let explicit: Option<Vec<GenericArgument>> =
        match &trait_path.segments.last().unwrap().arguments {
            PathArguments::AngleBracketed(args) => Some(args.args.iter().cloned().collect()),
            _ => None,
        };
    let (impl_generics, trait_path, mut substitute) = match &explicit {
        Some(args) => {
            // 2. Arguments the copy omits take the defaults of the trait, with the leaked types in
            //    them written through the Repeater. The `Substitute` answers each parameter of the
            //    trait with its argument.
            let substitute = referrer.complete_args(top_level, args, &projection)?;
            (quote!(), trait_path, Some(substitute))
        }
        None => {
            let args: Vec<GenericArgument> = generics.params.iter().map(own_name).collect();
            let mut path = trait_path;
            if !args.is_empty() {
                path.segments.last_mut().unwrap().arguments =
                    PathArguments::AngleBracketed(parse_quote!(<#(#args),*>));
            }
            let (impl_generics, _, _) = generics.split_for_impl();
            (quote!(#impl_generics), path, None)
        }
    };

    let mut items: Vec<ImplItem> = vec![];
    // The impl has the signatures of the trait and a body of its own for each method. The default
    // bodies of the trait are cut: they are not copied, so they are not visited, and an error about
    // one is not reported.
    for item in &item_trait.items {
        match item {
            TraitItem::Type(ty) => {
                let assoc = &ty.ident;
                items.push(parse_quote!(type #assoc = <#inner as #trait_path>::#assoc;));
            }
            TraitItem::Fn(method) => {
                let mut sig = method.sig.clone();
                // 1. Replace each leaked type with its path through the Repeater, by the names of
                //    the generics of the entry. The paths come out as the impls of crate A have
                //    them, because both use the same `Projection`. The visitor needs the whole
                //    signature, and the `ContextId` of the trait.
                referrer
                    .visitor(top_level, &projection)
                    .visit_signature_mut(&mut sig);
                // 3. Write the arguments of the impl into the signature: its types, and the lifetimes
                //    outside them (`&'a self`, `T: 'a`). The names that the method declares itself
                //    stay (`substitute` knows the trait's parameters only).
                if let Some(substitute) = &mut substitute {
                    substitute.visit_signature_mut(&mut sig);
                }
                let receiver = match sig.receiver() {
                    Some(r) if r.reference.is_some() && r.mutability.is_some() => {
                        quote!(&mut self.0)
                    }
                    Some(r) if r.reference.is_some() => quote!(&self.0),
                    _ => {
                        return Err(syn::Error::new_spanned(
                            &sig,
                            "expected `&self` or `&mut self`",
                        ))
                    }
                };
                let call = &sig.ident;
                let args = sig.inputs.iter().filter_map(|arg| match arg {
                    syn::FnArg::Typed(arg) => Some(&arg.pat),
                    syn::FnArg::Receiver(_) => None,
                });
                items.push(
                    parse_quote!(#sig { <#inner as #trait_path>::#call(#receiver, #(#args),*) }),
                );
            }
            _ => {}
        }
    }
    // 4. Report the errors that the copy writes: those that the visitor met in the signatures. An
    //    error in a default body is not among them. `?` makes one `syn::Error` of the rest.
    referrer.finish()?;
    Ok(quote! {
        #wrapper
        impl #impl_generics #trait_path for #name where #inner: #trait_path {
            #(#items)*
        }
    })
}

/// The argument that names a generic parameter itself (`K` for `K: Clone`).
fn own_name(param: &GenericParam) -> GenericArgument {
    match param {
        GenericParam::Type(p) => {
            let ident = &p.ident;
            parse_quote!(#ident)
        }
        GenericParam::Lifetime(p) => {
            let lifetime = &p.lifetime;
            parse_quote!(#lifetime)
        }
        GenericParam::Const(p) => {
            let ident = &p.ident;
            parse_quote!(#ident)
        }
    }
}
