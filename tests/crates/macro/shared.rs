//! A macro that analyzes several items with one Leaker, and the copy of each item alone in another
//! crate, as a downstream crate does that expands one macro for each item of a module.
//!
//! `shared_leak!` (the Leaker's side) is given the items:
//!
//! ```ignore
//! shared_leak! {
//!     id = 1;
//!     items [
//!         pub trait Tr { fn f<'b>(&self, x: Held<'b>) -> &'b u8; fn g<'b>(&self, x: Held<'b>); }
//!         pub struct S<'b> { pub held: Held<'b> }
//!     ];
//! }
//! ```
//!
//! It emits the items, checks that the assumptions of the errors drop them all, and emits the
//! Repeater's implementation of every entry and the exported macros `__shared_report_<id>!` (what
//! it found) and `__shared_apply_<id>!`, which carries the Referrer with its errors: the copy
//! writes the part of each as written.
//!
//! In the Referrer's crate, `__shared_apply_<id>!(path = ::leaker::kinds, copy(1))` copies the
//! item 1 alone, with the types rewritten by `Referrer::visitor(context, ..)`: a struct, an enum
//! or a union as a new item (and a function that moves the fields of the Leaker's into it, which
//! compiles only if their types are the same), a trait as an implementation for a host type (which
//! rustc compares with the trait). The module that expands it names what the parts that are copied
//! as written name, and nothing else. `nested(m, 0, 1)` copies the items 0 and 1 together in `pub
//! mod m`, where each is a nested item, with the context of the last; `with_nested_self()` gives
//! the Leaker's type for a `Self` that is a type.

use proc_macro2::{Punct, Spacing, Span, TokenStream};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::{quote, ToTokens};
use type_leak::*;

fn ident(name: &str) -> Ident {
    Ident::new(name, Span::call_site())
}

fn keyword(input: ParseStream, word: &str) -> Result<()> {
    let found = input.call(Ident::parse_any)?;
    if found != word {
        return Err(Error::new(found.span(), format!("expected `{}`", word)));
    }
    Ok(())
}

/// `id = 7; items [ item .. ];`
struct Shared {
    id: u64,
    items: Vec<Item>,
}

impl Parse for Shared {
    fn parse(input: ParseStream) -> Result<Self> {
        keyword(input, "id")?;
        input.parse::<Token![=]>()?;
        let id = input.parse::<LitInt>()?.base10_parse()?;
        input.parse::<Token![;]>()?;
        keyword(input, "items")?;
        let content;
        bracketed!(content in input);
        let mut items = Vec::new();
        while !content.is_empty() {
            items.push(content.parse()?);
        }
        input.parse::<Token![;]>()?;
        Ok(Self { id, items })
    }
}

/// `shared_leak!`, the Leaker's side.
pub(crate) fn leak(input: TokenStream) -> Result<TokenStream> {
    let Shared { id, items } = parse2(input)?;
    let config = Rules::new().primitive().prelude().bare_types();
    let mut leaker = Leaker::with_rule(config);
    let mut contexts = Vec::new();
    for item in &items {
        contexts.push(match item {
            Item::Trait(i) => leaker.intern_trait(i),
            Item::Struct(i) => leaker.intern_struct(i),
            Item::Enum(i) => leaker.intern_enum(i),
            Item::Union(i) => leaker.intern_union(i),
            Item::Impl(i) => leaker.intern_impl(i),
            other => return Err(Error::new_spanned(other, "unsupported item")),
        });
    }
    let referrer = leaker.into_referrer();
    let errors: Vec<ErrorItem> = referrer.errors().to_vec();
    if let Some(error) = crate::allow_every_cause(referrer.clone()).errors().first() {
        return Err(Error::new(Span::call_site(), &error.message));
    }
    let projection = crate::projection(parse_quote!(crate::Repeater), id);
    let mut impls = TokenStream::new();
    for r in referrer.repeater_impls(&projection) {
        impls.extend(r.to_token_stream());
    }
    let reasons: Vec<String> = errors.iter().map(|e| format!("{:?}", e.reason)).collect();
    let report = format!(
        "{}|entries={}|errors={}",
        id,
        referrer.iter().count(),
        reasons.join(",")
    );
    let report_name = ident(&format!("__shared_report_{}", id));
    let apply_name = ident(&format!("__shared_apply_{}", id));
    let dollar = Punct::new('$', Spacing::Alone);
    Ok(quote! {
        #(#items)*
        #impls
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #report_name { () => { #report }; }
        #[doc(hidden)]
        #[macro_export]
        macro_rules! #apply_name {
            (#dollar(#dollar t:tt)*) => {
                #dollar crate::__macro::__shared_apply! {
                    { #referrer } { #(#contexts),* } { #id #(#items)* }
                    #dollar(#dollar t)*
                }
            };
        }
    })
}

/// Input of `__shared_apply!`: the Referrer, the contexts, the id and the items, `path =
/// ::leaker::mod`, and the items to copy (`, copy(1)`, `, nested(m, 0, 1)`).
struct Apply {
    referrer: Referrer,
    contexts: Vec<ContextId>,
    id: u64,
    items: Vec<Item>,
    path: Path,
    copies: Vec<usize>,
    nested: Vec<(Ident, Vec<usize>)>,
}

impl Parse for Apply {
    fn parse(input: ParseStream) -> Result<Self> {
        let content;
        braced!(content in input);
        let referrer: Referrer = content.parse()?;
        let content;
        braced!(content in input);
        let contexts = content
            .parse_terminated(ContextId::parse, Token![,])?
            .into_iter()
            .collect();
        let content;
        braced!(content in input);
        let id = content.parse::<LitInt>()?.base10_parse()?;
        let mut items = Vec::new();
        while !content.is_empty() {
            items.push(content.parse()?);
        }
        keyword(input, "path")?;
        input.parse::<Token![=]>()?;
        let path = Path::parse_mod_style(input)?;
        let (mut copies, mut nested) = (Vec::new(), Vec::new());
        while input.parse::<Option<Token![,]>>()?.is_some() {
            let word = input.call(Ident::parse_any)?;
            let content;
            parenthesized!(content in input);
            if word == "nested" {
                let name = content.parse()?;
                let mut numbers = Vec::new();
                while content.parse::<Option<Token![,]>>()?.is_some() {
                    numbers.push(content.parse::<LitInt>()?.base10_parse()?);
                }
                nested.push((name, numbers));
            } else if word == "copy" {
                copies.push(content.parse::<LitInt>()?.base10_parse()?);
            } else {
                return Err(Error::new(word.span(), "expected `copy` or `nested`"));
            }
        }
        Ok(Self {
            referrer,
            contexts,
            id,
            items,
            path,
            copies,
            nested,
        })
    }
}

/// `__shared_apply!`, the Referrer's side.
pub(crate) fn apply(input: TokenStream) -> Result<TokenStream> {
    let Apply {
        referrer,
        contexts,
        id,
        items,
        path,
        copies,
        nested,
    } = parse2(input)?;
    let krate = path
        .segments
        .first()
        .map(|seg| seg.ident.clone())
        .ok_or_else(|| Error::new(Span::call_site(), "expected a path"))?;
    let projection = crate::projection(parse_quote!(::#krate::Repeater), id);
    let mut out = TokenStream::new();
    for n in copies {
        let (mut item, context) = (items[n].clone(), contexts[n]);
        // No entry needs `Self`: the impls are for `()`.
        referrer
            .visitor(context, &projection)
            .visit_item_mut(&mut item);
        match &item {
            Item::Trait(t) => {
                // An implementation for a host type, which rustc compares with the trait.
                let (host, name) = (ident(&format!("Host{}x{}", id, n)), &t.ident);
                let (impl_generics, ty_generics, where_clause) = t.generics.split_for_impl();
                let methods = t.items.iter().filter_map(|member| match member {
                    TraitItem::Fn(f) => {
                        let sig = &f.sig;
                        Some(quote!(#sig { loop {} }))
                    }
                    _ => None,
                });
                out.extend(quote! {
                    pub struct #host;
                    impl #impl_generics #path::#name #ty_generics for #host #where_clause {
                        #(#methods)*
                    }
                });
            }
            Item::Struct(s) => {
                // The fields of the Leaker's struct go into the copy: their types are the same.
                let (name, check) = (&s.ident, ident(&format!("__shared_check_{}_{}", id, n)));
                let (impl_generics, ty_generics, where_clause) = s.generics.split_for_impl();
                let moved = s
                    .fields
                    .members()
                    .map(|member| quote!(#member: original.#member));
                out.extend(quote! {
                    #item
                    #[allow(dead_code)]
                    fn #check #impl_generics (original: #path::#name #ty_generics) -> #name #ty_generics
                    #where_clause
                    {
                        #name { #(#moved),* }
                    }
                });
            }
            other => out.extend(quote!(#other)),
        }
    }
    for (name, numbers) in nested {
        let copied = numbers.iter().map(|&n| &items[n]);
        let mut copy: Item = parse_quote!(pub mod #name { #(#copied)* });
        let context = contexts[*numbers.last().expect("an item to copy")];
        let leaker_type = |requirement: &SelfRequirement| match requirement {
            SelfRequirement::Type(Type::Path(TypePath {
                qself: None,
                path: ty,
            })) => Some(parse_quote!(#path::#ty)),
            _ => None,
        };
        referrer
            .visitor(context, &projection)
            .with_nested_self(leaker_type)
            .visit_item_mut(&mut copy);
        out.extend(quote!(#copy));
    }
    // The errors were checked on the Leaker's side.
    let _ = referrer.finish();
    Ok(out)
}
