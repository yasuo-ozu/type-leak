//! What `TYPE_LEAK_PROP_CUT` does to a copy (`tests/prop_cross_crate`), and the two checks that read
//! a final copy by a scan of their own:
//!
//! - [`cut_item()`]: the cut that crate B's macro makes before it copies an item: the defaults of
//!   the type and const parameters, the default bodies and values of the items of a trait, the
//!   bodies and values of the items of an impl;
//! - [`oracle()`]: every error whose assumption the final copy writes, by a scan of the copy's
//!   tokens, is an error that `finish()` reports (the visitor recorded it), or `ORACLE DIFFERS`;
//! - [`unlisted_paths()`]: the relative paths that a final copy writes as written that no error
//!   lists and no rule vouches for (the class of F125), counted and not failed.
//!
//! The scan of the oracle is not the library's: it reads the copy the way the Leaker reads an item
//! (paths by their names, the trait of a qualified path, the roots of a `use`, the names in a
//! pattern, the tokens of a macro and of an attribute, all tokens for the assumptions that name
//! syntax), so a hook of the visitor that a change leaves out is not found by it alone.
//!
//! One file for two crates: the test macro (`tests/crates/macro/cut.rs`) and the errors tests
//! (`tests/errors/written_errors.rs`) mount it with `#[path]`. The module that mounts it imports
//! `is_entry_path` (`&Type -> bool`: the type is a path through the Repeater) and
//! `written_by_host`.
#![allow(dead_code)] // Each crate uses a part.

use super::{is_entry_path, written_by_host};
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::collections::HashSet;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use template_quote::ToTokens;
use type_leak::*;

/// What crate B's macro often cuts from an item before it copies it: the defaults of the type and
/// const parameters, the default bodies, values and types of the items of a trait, the bodies and
/// values of the items of an impl.
///
/// It leaves what the item cannot lose: the defaults of an item that names itself (`struct S<T =
/// u8>(Box<S>)` needs the default for the `S` inside), and the enum discriminants, which are values
/// of the type.
pub(crate) fn cut_item(item: &Item) -> Item {
    let own = match item {
        Item::Struct(i) => Some(&i.ident),
        Item::Enum(i) => Some(&i.ident),
        Item::Union(i) => Some(&i.ident),
        Item::Trait(i) => Some(&i.ident),
        _ => None,
    };
    let names_itself = match own {
        Some(name) => {
            let mut count = 0;
            count_idents(&item.to_token_stream(), &name.to_string(), &mut count);
            count > 1
        }
        None => false,
    };
    let cut_generics = |generics: &mut Generics| {
        if names_itself {
            return;
        }
        for param in generics.params.iter_mut() {
            match param {
                GenericParam::Type(param) => {
                    param.default = None;
                    param.eq_token = None;
                }
                GenericParam::Const(param) => {
                    param.default = None;
                    param.eq_token = None;
                }
                GenericParam::Lifetime(_) => (),
            }
        }
    };
    let mut item = item.clone();
    match &mut item {
        Item::Struct(i) => cut_generics(&mut i.generics),
        Item::Enum(i) => cut_generics(&mut i.generics),
        Item::Union(i) => cut_generics(&mut i.generics),
        Item::Trait(i) => {
            cut_generics(&mut i.generics);
            for trait_item in i.items.iter_mut() {
                match trait_item {
                    TraitItem::Fn(f) if f.default.is_some() => {
                        f.default = None;
                        f.semi_token = Some(Default::default());
                    }
                    TraitItem::Const(c) => c.default = None,
                    TraitItem::Type(t) => t.default = None,
                    _ => (),
                }
            }
        }
        Item::Impl(i) => {
            for impl_item in i.items.iter_mut() {
                match impl_item {
                    ImplItem::Fn(f) => f.block = parse_quote!({ ::core::todo!() }),
                    ImplItem::Const(c) => c.expr = parse_quote!(::core::todo!()),
                    _ => (),
                }
            }
        }
        _ => (),
    }
    item
}

/// How many times `name` is an identifier of `tokens`.
fn count_idents(tokens: &TokenStream, name: &str, count: &mut usize) {
    for tree in tokens.clone() {
        match tree {
            TokenTree::Ident(ident) if ident == name => *count += 1,
            TokenTree::Group(group) => count_idents(&group.stream(), name, count),
            _ => (),
        }
    }
}

/// The text of each token, with the delimiters of a group, an identifier without `r#`.
fn flatten(tokens: &TokenStream, out: &mut Vec<String>) {
    for tree in tokens.clone() {
        match tree {
            TokenTree::Group(group) => {
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("", ""),
                };
                if !open.is_empty() {
                    out.push(open.to_string());
                }
                flatten(&group.stream(), out);
                if !close.is_empty() {
                    out.push(close.to_string());
                }
            }
            TokenTree::Ident(ident) => out.push(unraw(&ident)),
            TokenTree::Punct(punct) => out.push(punct.as_char().to_string()),
            TokenTree::Literal(literal) => out.push(literal.to_string()),
        }
    }
}

fn unraw(ident: &proc_macro2::Ident) -> String {
    let text = ident.to_string();
    text.strip_prefix("r#").map_or(text.clone(), str::to_string)
}

fn flat(tokens: &impl ToTokens) -> Vec<String> {
    let mut out = Vec::new();
    flatten(&tokens.to_token_stream(), &mut out);
    out
}

/// `needle` occurs in `hay`; for a relative path (`path`), not right after `::` or `$`.
fn occurs(hay: &[String], needle: &[String], path: bool) -> bool {
    if needle.is_empty() || needle.len() > hay.len() {
        return false;
    }
    let relative = path && needle[0] != ":";
    (0..=hay.len() - needle.len()).any(|at| {
        hay[at..at + needle.len()] == *needle
            && !(relative
                && at > 0
                && (hay[at - 1] == "$" || (at > 1 && hay[at - 1] == ":" && hay[at - 2] == ":")))
    })
}

/// The names of a path, `::` first for an absolute one.
fn names(path: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if path.leading_colon.is_some() {
        out.push("::".to_string());
    }
    out.extend(path.segments.iter().map(|seg| unraw(&seg.ident)));
    out
}

/// What a final copy writes, read by a scan of its own (not the visitor's hooks): its paths by
/// their names, the traits of its qualified paths, the roots of its `use` items, the names in its
/// patterns, the tokens of its macros and attributes, and all its tokens. The paths through the
/// Repeater are left out: the visitor wrote them.
pub(crate) struct Written {
    paths: Vec<Vec<String>>,
    macro_tokens: Vec<String>,
    all: Vec<String>,
}

impl Written {
    pub(crate) fn of(copy: &Item) -> Self {
        struct WithoutEntries;
        impl VisitMut for WithoutEntries {
            fn visit_type_mut(&mut self, i: &mut Type) {
                if is_entry_path(i) {
                    *i = parse_quote!(());
                    return;
                }
                syn::visit_mut::visit_type_mut(self, i)
            }
        }
        struct Paths(Vec<Vec<String>>, Vec<String>);
        impl<'ast> Visit<'ast> for Paths {
            fn visit_path(&mut self, i: &'ast Path) {
                self.0.push(names(i));
                syn::visit::visit_path(self, i)
            }
            fn visit_type_path(&mut self, i: &'ast TypePath) {
                if let Some(qself) = &i.qself {
                    self.push_trait(&i.path, qself.position);
                }
                syn::visit::visit_type_path(self, i)
            }
            fn visit_expr_path(&mut self, i: &'ast ExprPath) {
                if let Some(qself) = &i.qself {
                    self.push_trait(&i.path, qself.position);
                }
                syn::visit::visit_expr_path(self, i)
            }
            fn visit_macro(&mut self, i: &'ast Macro) {
                flatten(&i.tokens, &mut self.1);
                self.1.push(";".into());
                syn::visit::visit_macro(self, i)
            }
            fn visit_attribute(&mut self, i: &'ast Attribute) {
                flatten(&i.meta.to_token_stream(), &mut self.1);
                self.1.push(";".into());
            }
            fn visit_use_tree(&mut self, i: &'ast UseTree) {
                match i {
                    UseTree::Path(p) => self.0.push(vec![unraw(&p.ident)]),
                    UseTree::Name(n) => self.0.push(vec![unraw(&n.ident)]),
                    _ => (),
                }
                syn::visit::visit_use_tree(self, i)
            }
            // A name in a pattern that is no binding (a capital, with no `ref`, `mut` or `@`).
            fn visit_pat_ident(&mut self, i: &'ast PatIdent) {
                let name = unraw(&i.ident);
                let capital = matches!(name.chars().next(), Some(c) if c.is_uppercase());
                if capital && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none() {
                    self.0.push(vec![name]);
                }
                syn::visit::visit_pat_ident(self, i)
            }
        }
        impl Paths {
            fn push_trait(&mut self, path: &Path, position: usize) {
                let mut names = names(path);
                names.truncate(usize::from(path.leading_colon.is_some()) + position);
                self.0.push(names);
            }
        }
        let mut copy = copy.clone();
        WithoutEntries.visit_item_mut(&mut copy);
        let mut paths = Paths(Vec::new(), Vec::new());
        paths.visit_item(&copy);
        Written {
            paths: paths.0,
            macro_tokens: paths.1,
            all: flat(&copy),
        }
    }

    /// Whether the copy writes one of the assumptions of `error` as written, or the error has none
    /// (the visitor counts such an error as written always, but F128's: the build of the copy tells
    /// whether the host breaks the lifetime, [`written_by_host()`]).
    pub(crate) fn writes(&self, error: &ErrorItem) -> bool {
        if written_by_host(error) {
            return false;
        }
        error.assumptions.is_empty()
            || error.assumptions.iter().any(|assumption| match assumption {
                Assumption::Resolves(path) | Assumption::IsType(path) => {
                    let want = names(path);
                    self.paths.contains(&want) || occurs(&self.macro_tokens, &flat(path), true)
                }
                Assumption::ProjectionResolves(ty) => occurs(&self.all, &flat(ty), false),
                Assumption::SameTokens(tokens) => occurs(&self.all, &flat(tokens), false),
                _ => true,
            })
    }
}

/// What [`oracle()`] found.
#[derive(Debug, Default)]
pub(crate) struct Oracle {
    /// The errors whose assumption the scan finds in the copy.
    pub(crate) written: usize,
    /// Of those, the errors that `finish()` did not report: the visitor did not record what the
    /// copy writes. The syntax of each, with its reason.
    pub(crate) misses: Vec<String>,
}

/// The oracle: of the `errors` that remain, those that a scan of `copy` finds written must be among
/// the errors that `finish()` `reported` (it is the other way round that is no failure: the same
/// path is written as written elsewhere in the copy, and the visitor records it for the error that
/// was cut).
pub(crate) fn oracle(errors: &[ErrorItem], reported: &[ErrorItem], copy: &Item) -> Oracle {
    let written = Written::of(copy);
    let mut found = Oracle::default();
    for error in errors {
        if !written.writes(error) {
            continue;
        }
        found.written += 1;
        if !reported.contains(error) {
            found.misses.push(format!(
                "{:?} `{}` {}",
                error.reason,
                error.syntax,
                assumption_texts(error)
            ));
        }
    }
    found
}

/// The assumptions of an error, on one line.
pub(crate) fn assumption_texts(error: &ErrorItem) -> String {
    let texts: Vec<String> = (error.assumptions.iter())
        .map(|assumption| assumption.to_token_stream().to_string())
        .collect();
    format!("[{}]", texts.join(", "))
}

/// The relative paths of the types in `copy`, as written: those that no error lists
/// (`Assumption::Resolves` or `IsType` of the same names) and that `rule` does not vouch for,
/// and that are no generic of the copy and no `Self`. The copy writes them as written, and the
/// Leaker neither leaked them nor reported them: the class of F125 (a default `U = Rel<T>` left as
/// written although `Rel<T>` is an entry). Not the paths of values, which name locals, nor the types
/// of the const parameters, which the Leaker asks nothing about, nor the self type of an impl, which
/// it does not read. `fragments_only`: the copy is an impl that the Leaker entered with
/// `enter_impl`, which reads only the arguments of its trait (`scope = "impl"`).
pub(crate) fn unlisted_paths(
    copy: &Item,
    errors: &[ErrorItem],
    rule: &impl Allow,
    fragments_only: bool,
) -> Vec<String> {
    struct Relative {
        generics: HashSet<String>,
        own: HashSet<String>,
        paths: Vec<Path>,
    }
    impl Relative {
        fn collect(&mut self, path: &Path, take: usize) {
            if path.leading_colon.is_some() {
                return;
            }
            let Some(first) = path.segments.first() else {
                return;
            };
            let head = unraw(&first.ident);
            if head == "Self" || self.generics.contains(&head) || self.own.contains(&head) {
                return;
            }
            let mut path = path.clone();
            let segments: Vec<PathSegment> = path.segments.iter().take(take).cloned().collect();
            path.segments = segments.into_iter().collect();
            for segment in path.segments.iter_mut() {
                segment.arguments = PathArguments::None;
            }
            if !path.segments.is_empty() {
                self.paths.push(path);
            }
        }
    }
    impl<'ast> Visit<'ast> for Relative {
        fn visit_type_path(&mut self, i: &'ast TypePath) {
            match &i.qself {
                Some(qself) => self.collect(&i.path, qself.position),
                None => self.collect(&i.path, usize::MAX),
            }
            syn::visit::visit_type_path(self, i)
        }
        fn visit_trait_bound(&mut self, i: &'ast TraitBound) {
            // `?Sized` is no trait of the crate: it names the real `Sized`.
            if matches!(i.modifier, TraitBoundModifier::None) {
                self.collect(&i.path, usize::MAX);
            }
            syn::visit::visit_trait_bound(self, i)
        }
        fn visit_item_impl(&mut self, i: &'ast ItemImpl) {
            self.visit_generics(&i.generics);
            if let Some((_, path, _)) = &i.trait_ {
                self.collect(path, usize::MAX);
                self.visit_path(path);
            }
            for item in &i.items {
                self.visit_impl_item(item);
            }
        }
        // The Leaker asks nothing about the type of a const parameter, or about its default.
        fn visit_const_param(&mut self, _: &'ast ConstParam) {}
        // The paths of the values are not read: they name locals, and the types in them are.
        fn visit_expr_path(&mut self, i: &'ast ExprPath) {
            if let Some(qself) = &i.qself {
                self.visit_type(&qself.ty);
            }
        }
        fn visit_macro(&mut self, _: &'ast Macro) {}
    }
    /// The names that the copy declares: its generics (anywhere) and the items it declares.
    struct Declared(HashSet<String>, HashSet<String>);
    impl<'ast> Visit<'ast> for Declared {
        fn visit_type_param(&mut self, i: &'ast TypeParam) {
            self.0.insert(unraw(&i.ident));
            syn::visit::visit_type_param(self, i)
        }
        fn visit_const_param(&mut self, i: &'ast ConstParam) {
            self.0.insert(unraw(&i.ident));
            syn::visit::visit_const_param(self, i)
        }
        fn visit_item_struct(&mut self, i: &'ast ItemStruct) {
            self.1.insert(unraw(&i.ident));
            syn::visit::visit_item_struct(self, i)
        }
        fn visit_item_enum(&mut self, i: &'ast ItemEnum) {
            self.1.insert(unraw(&i.ident));
            syn::visit::visit_item_enum(self, i)
        }
        fn visit_item_union(&mut self, i: &'ast ItemUnion) {
            self.1.insert(unraw(&i.ident));
            syn::visit::visit_item_union(self, i)
        }
        fn visit_item_trait(&mut self, i: &'ast ItemTrait) {
            self.1.insert(unraw(&i.ident));
            syn::visit::visit_item_trait(self, i)
        }
        fn visit_item_type(&mut self, i: &'ast ItemType) {
            self.1.insert(unraw(&i.ident));
            syn::visit::visit_item_type(self, i)
        }
        fn visit_trait_item_type(&mut self, i: &'ast TraitItemType) {
            self.1.insert(unraw(&i.ident));
            syn::visit::visit_trait_item_type(self, i)
        }
    }
    let mut declared = Declared(HashSet::new(), HashSet::new());
    declared.visit_item(copy);
    // The paths through the Repeater are written by the visitor, and name nothing.
    let mut copy = copy.clone();
    struct WithoutEntries;
    impl VisitMut for WithoutEntries {
        fn visit_type_mut(&mut self, i: &mut Type) {
            if is_entry_path(i) {
                *i = parse_quote!(());
                return;
            }
            syn::visit_mut::visit_type_mut(self, i)
        }
    }
    WithoutEntries.visit_item_mut(&mut copy);
    let mut relative = Relative {
        generics: declared.0,
        own: declared.1,
        paths: Vec::new(),
    };
    match (&copy, fragments_only) {
        (Item::Impl(i), true) => {
            if let Some((_, path, _)) = &i.trait_ {
                for segment in &path.segments {
                    relative.visit_path_arguments(&segment.arguments);
                }
            }
        }
        _ => relative.visit_item(&copy),
    }
    let listed: HashSet<Vec<String>> = errors
        .iter()
        .flat_map(|error| error.assumptions.iter())
        .filter_map(|assumption| match assumption {
            Assumption::Resolves(path) | Assumption::IsType(path) => Some(names(path)),
            _ => None,
        })
        .collect();
    let mut found: Vec<String> = Vec::new();
    for path in relative.paths {
        if listed.contains(&names(&path)) {
            continue;
        }
        if !rule.allow(&Assumption::Resolves(path.clone())) {
            let text = names(&path).join("::");
            if !found.contains(&text) {
                found.push(text);
            }
        }
    }
    found
}
