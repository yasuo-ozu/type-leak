//! `Referrer::finish()` reports the remaining errors that the copy writes: a visitor records the
//! assumptions of the errors that it leaves as written. A copy that crate B cut (the defaults of
//! the parameters, the default bodies and values of a trait, the bodies of an impl) reports only
//! what is still written. The drop guard panics if a visited copy writes an error and nobody calls
//! `finish()`.

use crate::common;

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::ToTokens;
use std::path::Path as FsPath;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;
use syn::*;
use type_leak::*;

/// The items of the kinds of the `intern_*` methods in a file, also those in modules and bodies.
#[derive(Default)]
struct Gather(Vec<Item>);

impl<'ast> Visit<'ast> for Gather {
    fn visit_item(&mut self, i: &'ast Item) {
        let mut item = i.clone();
        // The attributes of the item are not read.
        match &mut item {
            Item::Struct(i) => i.attrs.clear(),
            Item::Enum(i) => i.attrs.clear(),
            Item::Union(i) => i.attrs.clear(),
            Item::Trait(i) => i.attrs.clear(),
            Item::Impl(i) => i.attrs.clear(),
            _ => return syn::visit::visit_item(self, i),
        }
        self.0.push(item);
        syn::visit::visit_item(self, i);
    }
}

/// What crate B's macro often cuts from a copy: the defaults of the parameters, the default bodies
/// and values of a trait, the bodies and values of an impl.
fn cut(item: &Item) -> Item {
    fn cut_generics(generics: &mut Generics) {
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
    }
    let mut item = item.clone();
    match &mut item {
        Item::Struct(i) => cut_generics(&mut i.generics),
        Item::Enum(i) => cut_generics(&mut i.generics),
        Item::Union(i) => cut_generics(&mut i.generics),
        Item::Trait(i) => {
            cut_generics(&mut i.generics);
            for item in i.items.iter_mut() {
                match item {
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
            for item in i.items.iter_mut() {
                match item {
                    ImplItem::Fn(f) => f.block = parse_quote!({ todo!() }),
                    ImplItem::Const(c) => c.expr = parse_quote!(todo!()),
                    _ => (),
                }
            }
        }
        _ => (),
    }
    item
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
            TokenTree::Ident(ident) => out.push(ident.unraw_text()),
            TokenTree::Punct(punct) => out.push(punct.as_char().to_string()),
            TokenTree::Literal(literal) => out.push(literal.to_string()),
        }
    }
}

trait UnrawText {
    fn unraw_text(&self) -> String;
}

impl UnrawText for proc_macro2::Ident {
    fn unraw_text(&self) -> String {
        let text = self.to_string();
        text.strip_prefix("r#").map_or(text.clone(), str::to_string)
    }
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
    out.extend(path.segments.iter().map(|seg| seg.ident.unraw_text()));
    out
}

/// What a final copy writes, read by its own scan (not the visitor's hooks): its paths by their
/// names, the traits of its qualified paths, the roots of its `use` items, the tokens of its macros
/// and attributes, and all its tokens. The calls of the projection macro are left out: the visitor
/// wrote them.
struct Written {
    paths: Vec<Vec<String>>,
    macro_tokens: Vec<String>,
    all: Vec<String>,
}

impl Written {
    fn of(copy: &Item) -> Self {
        struct WithoutCalls;
        impl VisitMut for WithoutCalls {
            fn visit_type_mut(&mut self, i: &mut Type) {
                if common::call_of(i).is_some() {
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
                    UseTree::Path(p) => self.0.push(vec![p.ident.unraw_text()]),
                    UseTree::Name(n) => self.0.push(vec![n.ident.unraw_text()]),
                    _ => (),
                }
                syn::visit::visit_use_tree(self, i)
            }
            // A name in a pattern that is no binding (a capital, with no `ref`, `mut` or `@`).
            fn visit_pat_ident(&mut self, i: &'ast PatIdent) {
                let name = i.ident.unraw_text();
                let capital = name.chars().next().map_or(false, char::is_uppercase);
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
        WithoutCalls.visit_item_mut(&mut copy);
        let mut paths = Paths(Vec::new(), Vec::new());
        paths.visit_item(&copy);
        Written {
            paths: paths.0,
            macro_tokens: paths.1,
            all: flat(&copy),
        }
    }

    /// Returns `true` if the copy writes one of the assumptions of `error` as written, or the error
    /// has none.
    fn writes(&self, error: &ErrorItem) -> bool {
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

/// The Referrer of the analysis of `item`, read back from its tokens each time: each has a record
/// of its own.
struct Analyzed {
    context: ContextId,
    tokens: TokenStream,
    errors: Vec<ErrorItem>,
}

impl Analyzed {
    fn of<A: Allow>(mut leaker: Leaker<A>, item: &Item) -> Self {
        let context = common::intern_item(&mut leaker, item);
        let referrer = leaker.into_referrer();
        Analyzed {
            context,
            tokens: referrer.to_token_stream(),
            errors: referrer.errors().to_vec(),
        }
    }

    fn referrer(&self) -> Referrer {
        parse2(self.tokens.clone()).unwrap()
    }

    /// The copy `copy` as the visitor writes it, and the errors that `finish()` reports for it.
    fn visit(&self, copy: &Item) -> (Item, Vec<ErrorItem>) {
        let referrer = self.referrer();
        let mut copy = copy.clone();
        referrer
            .visitor(self.context, common::test_projection())
            .visit_item_mut(&mut copy);
        let reported = match referrer.finish() {
            Ok(()) => Vec::new(),
            Err(errors) => errors.into_vec(),
        };
        (copy, reported)
    }
}

/// The counts of a sweep, for its message.
#[derive(Debug, Default)]
struct Counts {
    errors: usize,
    without_assumptions: usize,
    cut_reported: usize,
    extra: usize,
}

/// Over the items of the Leaker's crate of the cross-crate tests (the fixtures), with the values
/// and the bodies read: the whole copy reports every error, and a cut copy reports every error whose
/// assumption its final tokens still write (a scan of its own, not the visitor's). An error that
/// the cut copy reports though its final tokens do not write it is an extra report: its path is
/// written as written elsewhere.
#[test]
fn the_cut_copies_of_the_fixtures_report_every_error_that_they_still_write() {
    let path = FsPath::new(env!("CARGO_MANIFEST_DIR")).join("tests/crates/leaker/lib.rs");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{}: {}", path.display(), e),
    };
    let mut gather = Gather::default();
    gather.visit_file(&parse_file(&text).unwrap());
    let mut counts = Counts::default();
    let mut problems = Vec::new();
    let mut extras = Vec::new();
    for values in [false, true] {
        for item in &gather.0 {
            let mut leaker = Leaker::with_rule(Rules::new().primitive());
            leaker.check_values = values;
            leaker.check_bodies = values;
            let analyzed = Analyzed::of(leaker, item);
            if analyzed.errors.is_empty() {
                continue;
            }
            counts.errors += analyzed.errors.len();
            counts.without_assumptions += (analyzed.errors.iter())
                .filter(|error| error.assumptions.is_empty())
                .count();
            let (_, reported) = analyzed.visit(item);
            if reported != analyzed.errors {
                problems.push(format!(
                    "the whole copy reports {} of {} errors: {}",
                    reported.len(),
                    analyzed.errors.len(),
                    common::s(item)
                ));
            }
            let (copy, reported) = analyzed.visit(&cut(item));
            counts.cut_reported += reported.len();
            let written = Written::of(&copy);
            for error in &analyzed.errors {
                let is_reported = reported.contains(error);
                if written.writes(error) && !is_reported {
                    problems.push(format!(
                        "missed: {:?} `{}` {:?} in the cut copy `{}`",
                        error.reason,
                        error.syntax,
                        common::path_texts(error),
                        common::s(&copy)
                    ));
                }
                if is_reported && !written.writes(error) {
                    counts.extra += 1;
                    extras.push(format!("{:?} `{}`", error.reason, error.syntax));
                }
            }
        }
    }
    assert_eq!(problems, Vec::<String>::new(), "{:?}", counts);
    // The check is not empty: errors of every kind are cut.
    assert!(counts.errors > 400, "{:?}", counts);
    assert!(counts.cut_reported < counts.errors, "{:?}", counts);
    // An extra report is rare: the same path written as written elsewhere in the copy.
    assert!(
        counts.extra * 50 <= counts.errors,
        "{:?}: {:?}",
        counts,
        extras
    );
}

/// A row of [`the_cut_copies_report_what_they_still_write`]: an item whose errors come from one
/// producer of the analysis, with `check_values` and `check_bodies` set to `values`.
struct Row {
    name: &'static str,
    item: &'static str,
    values: bool,
    /// The errors, in order: the reason and the syntax.
    errors: &'static [(Reason, &'static str)],
    /// The syntax of the errors that the cut copy still writes.
    cut: &'static [&'static str],
}

/// The rows: one for each producer of errors of the analysis, with an error in a part that the cut
/// takes out where the producer reaches one.
const ROWS: &[Row] = &[
    Row {
        name: "a type that conflicts, in a default of a trait item and in a signature",
        item: "trait Tr { type A = Cut<'_>; fn f(&self) -> Kept<'_>; }",
        values: false,
        errors: &[
            (Reason::ElidedLifetime, "Cut < '_ >"),
            (Reason::ElidedLifetime, "Kept < '_ >"),
        ],
        cut: &["Kept < '_ >"],
    },
    Row {
        name: "a type that conflicts, in the default of a type parameter",
        item: "struct S<T, U = Cut<T, impl ::p::Tr>>(T, U, Kept<impl ::p::Tr>);",
        values: false,
        errors: &[
            (Reason::ImplTrait, "Kept < impl :: p :: Tr >"),
            (Reason::ImplTrait, "Cut < T , impl :: p :: Tr >"),
        ],
        cut: &["Kept < impl :: p :: Tr >"],
    },
    Row {
        name: "a default of a trait that names Self",
        item: "trait Tr<T: Default = Wrap<Self>> { fn f(&self) -> Kept<'_>; }",
        values: false,
        errors: &[
            (Reason::ElidedLifetime, "Kept < '_ >"),
            (Reason::DefaultNeedsItself, "Wrap < Self >"),
        ],
        cut: &["Kept < '_ >"],
    },
    Row {
        name: "a bare name that may be a const, under a hard cause",
        item: "struct S { a: ::p::W<Self::A, LEN> }",
        values: false,
        errors: &[(Reason::UnknownKind, "LEN")],
        cut: &["LEN"],
    },
    Row {
        name: "a type in a bound whose generics name a leaked type",
        item: "struct S<T: Into<Rel>, U: ::p::Tr<Wrap<T>>>(T, U);",
        values: false,
        errors: &[(Reason::BoundCycle, "Wrap < T >")],
        cut: &["Wrap < T >"],
    },
    Row {
        name: "a leaked type in a where predicate that names Self",
        item: "struct S<T>(T) where Rel<Self>: Sized;",
        values: false,
        errors: &[(Reason::BoundCycle, "Rel < Self >")],
        cut: &["Rel < Self >"],
    },
    Row {
        name: "the self type of an impl, cut from a bound that names Self",
        item: "impl<T: Into<R0>> S1<T> { fn m<Y: AsRef<Self>>(y: Y, x: S1<T>) {} }",
        values: false,
        errors: &[(Reason::BoundCycle, "S1 < T >")],
        cut: &["S1 < T >"],
    },
    Row {
        name: "a lifetime of a method that the copy would leave unconstrained",
        item: "trait Tr { fn f<'b>(&self, x: Wrap<'b>) -> &'b u8; }",
        values: false,
        errors: &[(Reason::UnconstrainedLifetime, "Wrap < 'b >")],
        cut: &["Wrap < 'b >"],
    },
    Row {
        name: "a relative trait in a bound",
        item: "struct S<T: MyTrait<Rel>>(T);",
        values: false,
        errors: &[(Reason::NotAType, "MyTrait < Rel >")],
        cut: &["MyTrait < Rel >"],
    },
    Row {
        name: "the relative trait of an impl",
        item: "impl MyTrait for ::p::S { fn f(&self) { rel::f(); } }",
        values: true,
        errors: &[(Reason::NotAType, "MyTrait"), (Reason::NotAType, "rel :: f")],
        cut: &["MyTrait"],
    },
    Row {
        name: "a const parameter whose type has no slot: its declaration, the type it blocks, and \
               the parameter",
        item: "struct S<const N: Size>(Rel<N>);",
        values: false,
        errors: &[
            (Reason::ConstWithoutSlot, "Size"),
            (Reason::ConstWithoutSlot, "Rel < N >"),
            (Reason::ConstWithoutSlot, "Size"),
        ],
        cut: &["Size", "Rel < N >", "Size"],
    },
    Row {
        name: "an attribute in a const argument of a bound, and in a default body",
        item: "trait Tr<T: ::p::Tr<{ #[rel_attr] 3 }>> { fn f(&self) { #[derive(Rel)] struct L; } }",
        values: true,
        errors: &[(Reason::NotAType, "rel_attr"), (Reason::NotAType, "Rel")],
        cut: &["rel_attr"],
    },
    Row {
        name: "an item that syn does not parse, in a const argument of a bound and in a default \
               value",
        item: "trait Tr<T: ::p::Tr<{ use {c::X, ::d::Y}; 3 }>> { const N: usize = { use {a::X, ::b::Y}; 3 }; }",
        values: true,
        errors: &[
            (Reason::Unreadable, "use { c :: X , :: d :: Y } ;"),
            (Reason::Unreadable, "use { a :: X , :: b :: Y } ;"),
        ],
        cut: &["use { c :: X , :: d :: Y } ;"],
    },
    Row {
        name: "the root of a use, in a const argument of a bound and in a default body",
        item: "trait Tr<T: ::p::Tr<{ use kept::X; 3 }>> { fn f(&self) { use cut::Y; } }",
        values: true,
        errors: &[(Reason::NotAType, "kept"), (Reason::NotAType, "cut")],
        cut: &["kept"],
    },
    Row {
        name: "a relative macro in a const argument of a bound",
        item: "struct S<T: ::p::Tr<{ m!() }>>(T);",
        values: false,
        errors: &[(Reason::NotAType, "m !")],
        cut: &["m !"],
    },
    Row {
        name: "a relative path in a const argument of a bound, and in the default of a const",
        item: "struct S<T: ::p::Tr<{ LEN }>, const N: usize = { CUT }>(T);",
        values: false,
        errors: &[(Reason::NotAType, "LEN"), (Reason::NotAType, "CUT")],
        cut: &["LEN"],
    },
    Row {
        name: "paths, names in patterns and macros in a default body",
        item: "trait Tr { fn f(&self, x: u8) { rel::f(); match x { LEN => {} _ => {} } println!(\"{X}\"); } }",
        values: true,
        errors: &[
            (Reason::NotAType, "rel :: f"),
            (Reason::NotAType, "LEN"),
            (Reason::NotAType, "println !"),
            (Reason::NotAType, "X"),
        ],
        cut: &[],
    },
    Row {
        name: "paths in the body of an impl and in a type of the impl",
        item: "impl ::p::Tr for ::p::S { fn f(&self) -> [u8; rel::N] { rel::f(); ::core::todo!() } }",
        values: true,
        errors: &[(Reason::NotAType, "rel :: f")],
        cut: &[],
    },
    Row {
        name: "syntax that the walk of a value cannot read",
        item: "trait Tr { fn f(&self) { ::p::mac!(a b c); use other::*; } fn g(&self) -> Kept<'_>; }",
        values: true,
        errors: &[
            (Reason::Unreadable, ":: p :: mac ! (a b c)"),
            (Reason::Unreadable, "use other :: * ;"),
            (Reason::NotAType, "other"),
            (Reason::ElidedLifetime, "Kept < '_ >"),
        ],
        cut: &["Kept < '_ >"],
    },
    Row {
        name: "a lifetime that no scope declares",
        item: "struct S(::p::W<'x, '_>);",
        values: false,
        errors: &[(Reason::ElidedLifetime, "'x")],
        cut: &["'x"],
    },
    Row {
        name: "a projection of Self in a predicate whose bound names a leaked type",
        item: "trait Tr where Self::A: ::p::Tr<Rel> { type A; fn f(&self) -> Kept<'_>; }",
        values: false,
        errors: &[
            (Reason::ElidedLifetime, "Kept < '_ >"),
            (Reason::BoundCycle, "Self :: A"),
        ],
        cut: &["Kept < '_ >", "Self :: A"],
    },
    Row {
        name: "Self::A in an impl of a trait",
        item: "impl ::p::Tr for u8 { type A = u8; fn f(&self, x: Wrap<Self::A>) {} }",
        values: false,
        errors: &[(Reason::UnknownTrait, "Wrap < Self :: A >")],
        cut: &["Wrap < Self :: A >"],
    },
];

/// The errors of `row`'s item, analyzed as the row says.
fn analyze(row: &Row) -> (Analyzed, Item) {
    let item: Item = parse_str(row.item).unwrap_or_else(|e| panic!("{}: {}", row.name, e));
    // The row about a bare name has the default rule; the others leak bare names as types.
    let rule = match row.name.starts_with("a bare name") {
        true => common::strict_config(),
        false => common::std_config(),
    };
    let mut leaker = Leaker::with_rule(rule);
    leaker.check_values = row.values;
    leaker.check_bodies = row.values;
    (Analyzed::of(leaker, &item), item)
}

fn syntax_texts(errors: &[ErrorItem]) -> Vec<String> {
    errors
        .iter()
        .map(|error| error.syntax.to_string())
        .collect()
}

/// A rule that vouches for each assumption of `errors`.
fn vouching(errors: &[ErrorItem]) -> impl Fn(&Assumption) -> bool {
    let assumptions: Vec<Assumption> = errors
        .iter()
        .flat_map(|error| error.assumptions.clone())
        .collect();
    move |assumption: &Assumption| assumptions.contains(assumption)
}

/// For each producer of errors: the whole copy reports every error; the cut copy reports only what
/// it still writes (`Ok` if everything at fault was cut); `assume()` after visiting drops what it
/// vouches for.
#[test]
fn the_cut_copies_report_what_they_still_write() {
    let mut failures = Vec::new();
    for row in ROWS {
        let (analyzed, item) = analyze(row);
        let found: Vec<(Reason, String)> = (analyzed.errors.iter())
            .map(|error| (error.reason, error.syntax.to_string()))
            .collect();
        let expected: Vec<(Reason, String)> = (row.errors.iter())
            .map(|(reason, syntax)| (*reason, syntax.to_string()))
            .collect();
        if found != expected {
            failures.push(format!("{}: the errors are {:?}", row.name, found));
            continue;
        }
        let (_, reported) = analyzed.visit(&item);
        if reported != analyzed.errors {
            failures.push(format!(
                "{}: the whole copy reports {:?}",
                row.name,
                syntax_texts(&reported)
            ));
        }
        let (_, reported) = analyzed.visit(&cut(&item));
        if syntax_texts(&reported) != row.cut {
            failures.push(format!(
                "{}: the cut copy reports {:?}",
                row.name,
                syntax_texts(&reported)
            ));
        }
        // `assume()` after the visit: the rule that vouches for what the copy writes leaves
        // nothing, and the Referrer drops without a panic.
        let referrer = analyzed.referrer();
        let mut copy = cut(&item);
        referrer
            .visitor(analyzed.context, common::test_projection())
            .visit_item_mut(&mut copy);
        let referrer = referrer.assume(vouching(&reported));
        if !referrer
            .errors()
            .iter()
            .all(|error| !reported.contains(error))
        {
            failures.push(format!("{}: assume() leaves a written error", row.name));
        }
        drop(referrer);
    }
    assert_eq!(failures, Vec::<String>::new());
}

/// `Self::A` is recorded before the host replaces `Self` (`<Host>::A`), and only where the copy
/// writes it.
#[test]
fn a_projection_of_self_is_recorded_before_the_host_replaces_it() {
    let item: ItemTrait = parse_quote!(
        trait Tr
        where
            Self::A: ::p::Tr<Rel>,
        {
            type A;
        }
    );
    let analyzed = Analyzed::of(
        Leaker::with_rule(Rules::new().bare_types()),
        &Item::Trait(item.clone()),
    );
    assert!(matches!(
        analyzed.errors[0].assumptions.as_slice(),
        [Assumption::ProjectionResolves(_)]
    ));
    let visit = |copy: &ItemTrait| -> std::result::Result<(), ReferrerError> {
        let referrer = analyzed.referrer();
        let mut copy = copy.clone();
        referrer
            .visitor(analyzed.context, common::test_projection())
            .with_self(parse_quote!(Host))
            .unwrap()
            .visit_item_trait_mut(&mut copy);
        referrer.finish()
    };
    let errors = visit(&item).unwrap_err();
    assert_eq!(common::s(&errors[0].syntax), "Self :: A");
    // A copy without the predicate.
    let mut copy = item.clone();
    copy.generics.where_clause = None;
    assert!(visit(&copy).is_ok());
}

/// An error without assumptions counts as written by any visit, and no rule drops it: the `Self`
/// of a signature that relies on elision (F128), and a `Self` in a predicate of a scope entered with
/// `Leaker::enter_impl()`.
#[test]
fn an_error_without_assumptions_always_counts_as_written() {
    let item: ItemStruct = parse_quote!(
        struct S<'a, T>(T, &'a u8)
        where
            T: Fn(::core::slice::Iter<u8>, Self) -> &u8;
    );
    let rule = Rules::new().primitive().prelude();
    let analyzed = Analyzed::of(Leaker::with_rule(rule), &Item::Struct(item));
    assert_eq!(common::s(&analyzed.errors[0].syntax), "Self");
    let generics: Generics = parse_quote!(<T: Into<R0>>);
    let self_ty: Type = parse_quote!(S1<T>);
    let method: Item = parse_quote!(
        fn m<Y: AsRef<Self>>(y: Y) {}
    );
    let mut leaker = Leaker::with_rule(Rules::new().primitive().prelude());
    let (context, ()) =
        leaker.enter_impl(&generics, &self_ty, None, |view| view.visit_item(&method));
    let entered = Analyzed {
        context,
        tokens: leaker.into_referrer().to_token_stream(),
        errors: Vec::new(),
    };
    for analyzed in [&analyzed, &entered] {
        let referrer = analyzed.referrer();
        assert!(referrer.errors()[0].assumptions.is_empty());
        // Without a visitor, as with one that writes nothing of the item.
        assert_eq!(referrer.clone().finish().unwrap_err().len(), 1);
        let mut unrelated: Item = parse_quote!(
            fn other() {}
        );
        referrer
            .visitor(analyzed.context, common::test_projection())
            .visit_item_mut(&mut unrelated);
        let referrer = referrer.assume(|_: &Assumption| true);
        assert_eq!(referrer.finish().unwrap_err().len(), 1);
    }
}

/// The analysis of a trait whose default body writes `rel::f`, read back from its tokens.
fn body_error() -> (Analyzed, ItemTrait) {
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self) {
                rel::f();
            }
        }
    );
    let mut leaker = Leaker::new();
    leaker.check_bodies = true;
    (Analyzed::of(leaker, &Item::Trait(item.clone())), item)
}

/// Visits the whole copy of the trait of [`body_error()`] with `referrer`.
fn visit_whole(referrer: &Referrer, analyzed: &Analyzed, item: &ItemTrait) {
    let mut copy = item.clone();
    referrer
        .visitor(analyzed.context, common::test_projection())
        .visit_item_trait_mut(&mut copy);
}

/// The drop guard panics if a visitor recorded a remaining error and no clone called `finish()`;
/// its message names `finish()`.
#[test]
fn a_visited_referrer_that_writes_an_error_panics_if_not_finished() {
    let (analyzed, item) = body_error();
    let message = common::panic_message(|| {
        let referrer = analyzed.referrer();
        visit_whole(&referrer, &analyzed, &item);
    });
    assert!(message.contains("Referrer::finish()"), "{}", message);
    assert!(
        message.contains("rel :: f") || message.contains("rel::f"),
        "{}",
        message
    );
}

/// The drop guard does not fire: without a visitor; after `finish()` on a clone; when `assume()`
/// after the visit vouched for what it recorded; when the copy writes no error; for a clone dropped
/// while another lives; for a Referrer read back from tokens, which records apart.
#[test]
fn the_drop_guard_stays_quiet_when_nothing_is_left_unreported() {
    let (analyzed, item) = body_error();
    // No visitor.
    drop(analyzed.referrer());
    // `finish()` on a clone.
    let referrer = analyzed.referrer();
    visit_whole(&referrer, &analyzed, &item);
    assert_eq!(referrer.clone().finish().unwrap_err().len(), 1);
    drop(referrer);
    // `assume()` after the visit.
    let referrer = analyzed.referrer();
    visit_whole(&referrer, &analyzed, &item);
    drop(referrer.assume(vouching(&analyzed.errors)));
    // A copy without the default body writes no error.
    let referrer = analyzed.referrer();
    let mut copy: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self);
        }
    );
    referrer
        .visitor(analyzed.context, common::test_projection())
        .visit_item_trait_mut(&mut copy);
    drop(referrer);
    // A clone dropped while the visited Referrer lives, which is finished after.
    let referrer = analyzed.referrer();
    let clone = referrer.clone();
    visit_whole(&referrer, &analyzed, &item);
    drop(clone);
    assert!(referrer.finish().is_err());
    // Read back from tokens, a Referrer does not share what another recorded.
    let referrer = analyzed.referrer();
    visit_whole(&referrer, &analyzed, &item);
    let read: Referrer = parse2(referrer.to_token_stream()).unwrap();
    assert!(referrer.finish().is_err());
    drop(read);
}

/// The drop guard does not panic while the thread panics: the panic of the visit is the one that
/// unwinds.
#[test]
fn the_drop_guard_does_not_panic_while_panicking() {
    let (analyzed, item) = body_error();
    let message = common::panic_message(|| {
        let referrer = analyzed.referrer();
        visit_whole(&referrer, &analyzed, &item);
        panic!("the macro fails after the visit");
    });
    assert_eq!(message, "the macro fails after the visit");
}

/// `complete_args()` does not count as a visitor, and records only the defaults that the impl takes,
/// and the bound of `T` where the copy writes `<V as Bound>::A` for `T::A`.
#[test]
fn complete_args_records_only_what_the_impl_takes() {
    let item: ItemTrait = parse_quote!(
        trait Tr<K: Bound, D = Cut<'_, K>> {
            fn get(&self, key: K) -> (D, K::A);
        }
    );
    let analyzed = Analyzed::of(Leaker::new(), &Item::Trait(item));
    assert_eq!(
        syntax_texts(&analyzed.errors),
        ["Bound", "Cut < '_ , K >"],
        "{:?}",
        analyzed.errors
    );
    // `impl Tr<K, D> for Host` with these arguments: what the copy writes.
    let finish = |given: &[&str]| -> Vec<String> {
        let referrer = analyzed.referrer();
        let mut imp: ItemImpl = parse_quote! {
            impl Tr for Host { fn get(&self, key: K) -> (D, K::A) { loop {} } }
        };
        referrer
            .visitor(analyzed.context, common::test_projection())
            .visit_item_impl_mut(&mut imp);
        let given = common::arguments(given);
        let mut substitute = referrer
            .complete_args(analyzed.context, &given, common::test_projection())
            .unwrap();
        substitute.visit_item_impl_mut(&mut imp);
        match referrer.finish() {
            Ok(()) => Vec::new(),
            Err(errors) => syntax_texts(&errors),
        }
    };
    // Both given, `K` one name: neither the default nor the bound is written.
    assert_eq!(finish(&["X", "u16"]), Vec::<String>::new());
    // The default of `D` is written.
    assert_eq!(finish(&["X"]), ["Cut < '_ , K >"]);
    // `K::A` is `<Vec<u8> as Bound>::A`.
    assert_eq!(finish(&["Vec<u8>", "u16"]), ["Bound"]);
    // Without a visitor, `complete_args()` alone: every error.
    let referrer = analyzed.referrer();
    let given = common::arguments(&["X", "u16"]);
    let _ = referrer.complete_args(analyzed.context, &given, common::test_projection());
    assert_eq!(referrer.finish().unwrap_err().len(), 2);
}

/// A `mod` that a scope meets as an item is one error about `mod m`: the copy writes it if it
/// writes the module, and a copy without it reports nothing.
#[test]
fn a_module_in_a_scope_counts_as_written_where_the_copy_writes_it() {
    let module: Item = parse_quote!(
        mod m {
            pub struct Local;
        }
    );
    let mut leaker = Leaker::new();
    let (context, ()) =
        leaker.enter_generics(&Generics::default(), |view| view.visit_item(&module));
    let referrer = leaker.into_referrer();
    assert_eq!(syntax_texts(referrer.errors()), ["mod m"]);
    let analyzed = Analyzed {
        context,
        tokens: referrer.to_token_stream(),
        errors: referrer.errors().to_vec(),
    };
    let (_, reported) = analyzed.visit(&module);
    assert_eq!(syntax_texts(&reported), ["mod m"]);
    let other: Item = parse_quote!(
        struct Other;
    );
    let (_, reported) = analyzed.visit(&other);
    assert_eq!(reported, Vec::<ErrorItem>::new());
}

/// The analysis of a trait whose default body writes `rel::f` and `other::g`, read back from its
/// tokens.
fn two_body_errors() -> (Analyzed, ItemTrait) {
    let item: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self) {
                rel::f();
                other::g();
            }
        }
    );
    let mut leaker = Leaker::new();
    leaker.check_bodies = true;
    let analyzed = Analyzed::of(leaker, &Item::Trait(item.clone()));
    assert_eq!(syntax_texts(&analyzed.errors), ["rel :: f", "other :: g"]);
    (analyzed, item)
}

/// A rule that vouches for `rel::f` only.
fn vouches_rel(assumption: &Assumption) -> bool {
    *assumption == Assumption::Resolves(parse_quote!(rel::f))
}

/// Clones that `assume()` gave other errors share what their visitors recorded, and an error that
/// no visitor looked for counts as written: a clone visited after `assume()` dropped `rel::f`
/// does not look for it, so the clone that kept it reports it.
#[test]
fn an_error_that_no_visitor_looked_for_counts_as_written() {
    let (analyzed, item) = two_body_errors();
    let cut: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self);
        }
    );
    // B, with more assumptions, visits the whole copy; A, which kept `rel::f`, finishes.
    let a = analyzed.referrer();
    let b = a.clone().assume(vouches_rel);
    visit_whole(&b, &analyzed, &item);
    drop(b);
    assert_eq!(
        syntax_texts(&a.finish().unwrap_err()),
        ["rel :: f", "other :: g"]
    );
    // A, with more assumptions, visits a copy without the body; B, which kept `rel::f`, finishes:
    // `other::g` was looked for and not met, `rel::f` was not looked for.
    let b = analyzed.referrer();
    let a = b.clone().assume(vouches_rel);
    visit_whole(&a, &analyzed, &cut);
    drop(a);
    assert_eq!(syntax_texts(&b.finish().unwrap_err()), ["rel :: f"]);
    // The same visit by B itself looks for both, and meets neither.
    let b = analyzed.referrer();
    visit_whole(&b, &analyzed, &cut);
    assert!(b.finish().is_ok());
}

/// A `finish()` covers what the visitors recorded before it, not a later visit: a gate
/// `referrer.clone().finish()` before the visit leaves the drop guard armed for what the visit
/// writes, and a `finish()` after the visit disarms it.
#[test]
fn a_finish_covers_what_was_recorded_before_it() {
    let (analyzed, item) = body_error();
    let cut: ItemTrait = parse_quote!(
        trait Tr {
            fn f(&self);
        }
    );
    // A gate before the visit, then a visit that writes `rel::f`, and no `finish()` after.
    let message = common::panic_message(|| {
        let referrer = analyzed.referrer();
        assert_eq!(referrer.clone().finish().unwrap_err().len(), 1);
        visit_whole(&referrer, &analyzed, &item);
    });
    assert!(message.contains("Referrer::finish()"), "{}", message);
    // The same with a `finish()` after the visit.
    let referrer = analyzed.referrer();
    assert!(referrer.clone().finish().is_err());
    visit_whole(&referrer, &analyzed, &item);
    assert_eq!(referrer.finish().unwrap_err().len(), 1);
    // A visit after the last `finish()` that writes nothing.
    let referrer = analyzed.referrer();
    visit_whole(&referrer, &analyzed, &item);
    assert!(referrer.clone().finish().is_err());
    visit_whole(&referrer, &analyzed, &cut);
    drop(referrer);
    // A visit after the last `finish()` that writes `rel::f` again.
    let message = common::panic_message(|| {
        let referrer = analyzed.referrer();
        visit_whole(&referrer, &analyzed, &item);
        assert!(referrer.clone().finish().is_err());
        visit_whole(&referrer, &analyzed, &item);
    });
    assert!(message.contains("Referrer::finish()"), "{}", message);
}

/// An error without assumptions counts as written by any visit: by one after the last `finish()`
/// too.
#[test]
fn an_error_without_assumptions_is_written_by_a_visit_after_finish() {
    let item: ItemStruct = parse_quote!(
        struct S<'a, T>(T, &'a u8)
        where
            T: Fn(::core::slice::Iter<u8>, Self) -> &u8;
    );
    let rule = Rules::new().primitive().prelude();
    let analyzed = Analyzed::of(Leaker::with_rule(rule), &Item::Struct(item.clone()));
    assert!(analyzed.errors[0].assumptions.is_empty());
    let visit = |referrer: &Referrer| {
        let mut copy = Item::Struct(item.clone());
        referrer
            .visitor(analyzed.context, common::test_projection())
            .visit_item_mut(&mut copy);
    };
    let message = common::panic_message(|| {
        let referrer = analyzed.referrer();
        let _ = referrer.clone().finish();
        visit(&referrer);
    });
    assert!(message.contains("Referrer::finish()"), "{}", message);
    // Finished after the visit, or never visited: quiet.
    let referrer = analyzed.referrer();
    visit(&referrer);
    let _ = referrer.clone().finish();
    drop(referrer);
    drop(analyzed.referrer());
}
