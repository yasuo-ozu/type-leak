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
//!    v                                            |  adds `$crate::__repeater`, the id, M, the
//!  (the trait, as written)                        |  Referrer and the top-level ContextId
//!                                                 v
//!                                              repo_macros::__forward_finish! { .. }
//!                                                 writes `impl Repo<K> for Cached`, with
//!                                                 the types of the signatures replaced
//! ```
//!
//! What a macro of this kind decides, and where this example decides it:
//!
//! - The Repeater is a module of crate A (`repo::__repeater`), written by `define_repeater!`
//!   with `DigitRepeater::define()`. It cannot be in this proc-macro crate, or in a third crate:
//!   crate A implements the traits for any `Self`, which only a local trait allows. Crate B needs
//!   only the path of the module and its number of traits.
//! - Crate A cannot give the Referrer to crate B: it does not know the input of B's macro. So it
//!   defines a `macro_rules!` that B calls. The macro adds what only A knows (the projection, the
//!   Referrer, the top-level `ContextId`, the trait) and calls the proc macro of B's side.
//!   `repo` re-exports this crate, so B needs `repo` alone.
//! - The id of a trait is a hash of the crate name and the trait name: a number that no other
//!   exported trait of the crate has. The impls and the macro of A both carry it.
//! - The impls are for all the entries (`Referrer::repeater_impls()`), as B's macro replaces every
//!   one. A type of another crate (`::foo::X`) is an entry too: `Rules::external_crates()` makes
//!   the copy write it as it is (the crate must be the same on both sides).
//! - Crate A vouches that a primitive type (`usize`) is the same in crate B
//!   (`Referrer::assume()` with `Rules::primitive()`), so it is no entry. It emits
//!   `Referrer::assertions()` too. `Leaker::with_rule()` takes the same rule and finds more.
//! - Errors: crate A reads the default bodies (`check_bodies`) and refuses none. Crate B cuts the
//!   bodies and ends with `Referrer::finish()`, which reports only the errors that its copy
//!   writes, those in the signatures. So the author of a trait sees its errors only when a crate
//!   forwards it (`cargo check -p app --features bad`).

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
use type_leak::repeater::{DigitProjection, DigitRepeater, Repeater};
use type_leak::{ContextId, Leaker, Referrer, Rules};

/// The number of traits of the Repeater module.
const TRAITS: usize = 17;

// ---------------------------------------------------------------------------------------------
// Crate A: `define_repeater!` and `#[export_trait]`

/// Writes the Repeater module at the root of crate A: `define_repeater!(__repeater);`.
#[proc_macro]
pub fn define_repeater(input: TokenStream) -> TokenStream {
    let module = parse_macro_input!(input as Ident);
    match DigitRepeater::new(parse_quote!(crate::#module), TRAITS).define() {
        Ok(module) => module.into_token_stream(),
        Err(error) => error.to_compile_error(),
    }
    .into()
}

/// Writes the trait back, with the Repeater impls for its leaked types and the macro
/// `__tl_<Trait>!` that crate B calls.
#[proc_macro_attribute]
pub fn export_trait(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let item_trait = parse_macro_input!(item as ItemTrait);

    // 1. Analyze the trait and its default bodies. Crate B needs the `ContextId` to rewrite a copy.
    let mut leaker = Leaker::new();
    leaker.check_bodies = true;
    let top_level = leaker.intern_trait(&item_trait);
    // A primitive type is the same in crate B: no entry. `assertions()` checks that crate A does not
    // shadow its name.
    let referrer = leaker.into_referrer().assume(Rules::new().primitive());
    // The other errors go on, inside the Referrer: crate B reports those that its copy writes.

    // 2. One Repeater impl for each entry, next to the trait: its relative paths mean what they
    //    mean there.
    let id = id_of(&item_trait);
    let projection = DigitRepeater::new(parse_quote!(crate::__repeater), TRAITS).projection(id);
    let impls = referrer.repeater_impls(&projection);
    let assertions = referrer.assertions();

    // 3. The macro that crate B calls. `$crate` is crate A, whatever name B gives it.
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
                    $crate::__repeater #id #TRAITS, #referrer, #top_level, #item_trait ; $($input)*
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
/// `#[forward(repo::Repo)]` gives `impl<K> Repo<K> for W`; `#[forward(repo::Repo<u8>)]` gives the
/// impl for `u8`.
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

/// The input of `__forward_finish!`: what `repo::__tl_<Trait>!` gives, then the `#[forward(..)]`
/// arguments and the item.
struct Finish {
    /// The Repeater module as crate B names it, with the Leaker's id and `M`.
    projection: DigitProjection,
    referrer: Referrer,
    top_level: ContextId,
    item_trait: ItemTrait,
    trait_path: Path,
    wrapper: ItemStruct,
}

impl Parse for Finish {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        // `PATH ID M`, as `ToTokens` of a `DigitProjection` writes it (crate A writes `$crate` for
        // `crate`).
        let projection = input.parse()?;
        input.parse::<Token![,]>()?;
        // They read what `ToTokens` wrote.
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

    // `impl<K> Repo<K> for W` declares the trait's generics: nothing to substitute. `impl Repo<u8>
    // for W` gives arguments: the `Substitute` of `complete_args()` writes them into the signatures.
    let explicit: Option<Vec<GenericArgument>> =
        match &trait_path.segments.last().unwrap().arguments {
            PathArguments::AngleBracketed(args) => Some(args.args.iter().cloned().collect()),
            _ => None,
        };
    let (impl_generics, trait_path, mut substitute) = match &explicit {
        Some(args) => {
            // 2. Omitted arguments take the trait's defaults, written through the Repeater.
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
    // A method without `&self` is an error, but the loop goes on: the Referrer must reach
    // `finish()` below, or dropping it panics.
    let mut errors: Vec<syn::Error> = vec![];
    // Each method has the trait's signature and a body of its own. Default bodies are cut: not
    // visited, so an error in one is not reported.
    for item in &item_trait.items {
        match item {
            TraitItem::Type(ty) => {
                let assoc = &ty.ident;
                items.push(parse_quote!(type #assoc = <#inner as #trait_path>::#assoc;));
            }
            TraitItem::Fn(method) => {
                let mut sig = method.sig.clone();
                // 1. Replace each leaked type with its path through the Repeater.
                referrer
                    .visitor(top_level, &projection)
                    .visit_signature_mut(&mut sig);
                // 3. Write the impl's arguments into the signature, also the lifetimes outside
                //    types (`&'a self`). The method's own generics stay.
                if let Some(substitute) = &mut substitute {
                    substitute.visit_signature_mut(&mut sig);
                }
                let receiver = match sig.receiver() {
                    Some(r) if r.reference.is_some() && r.mutability.is_some() => {
                        quote!(&mut self.0)
                    }
                    Some(r) if r.reference.is_some() => quote!(&self.0),
                    _ => {
                        let message = "expected `&self` or `&mut self`";
                        errors.push(syn::Error::new_spanned(&sig, message));
                        continue;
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
    // 4. Report the errors that the copy writes. All become one `syn::Error`.
    errors.extend(referrer.finish().err().map(syn::Error::from));
    let mut errors = errors.into_iter();
    if let Some(mut error) = errors.next() {
        error.extend(errors);
        return Err(error);
    }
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
