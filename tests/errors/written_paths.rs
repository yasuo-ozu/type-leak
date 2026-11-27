//! The paths of the errors are the relative paths that the copy writes as written: `assume()` of an
//! error promises that they resolve in the Referrer's crate, so no path may be missing, and a path
//! that an error lists must be written (`common::path_problems()`).

use crate::common;

use std::path::Path as FsPath;
use syn::visit::Visit;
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

/// The items of the Leaker's crate of the cross-crate tests (the fixtures), under the rules that
/// leave the most relative paths to the errors: no error lists a path less than the copy writes, and
/// none lists one that it does not write. The published package has no tests/crates/.
#[test]
fn the_errors_of_the_fixtures_list_every_relative_path_that_the_copy_writes() {
    let path = FsPath::new(env!("CARGO_MANIFEST_DIR")).join("tests/crates/leaker/lib.rs");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{}: {}", path.display(), e),
    };
    let mut gather = Gather::default();
    gather.visit_file(&parse_file(&text).unwrap());
    assert!(gather.0.len() > 200, "{} items", gather.0.len());
    let mut with_errors = 0;
    for item in &gather.0 {
        for rule in [
            Rules::new().primitive().prelude(),
            Rules::new().primitive().prelude().external_crates(),
        ] {
            assert_eq!(
                common::path_problems(rule.clone(), item),
                Vec::<String>::new(),
                "{}",
                common::s(item)
            );
            let mut leaker = Leaker::with_rule(rule);
            common::intern_item(&mut leaker, item);
            with_errors += usize::from(!leaker.into_referrer().errors().is_empty());
        }
    }
    // A fifth of the analyses have errors under these rules, so the check is not empty.
    assert!(with_errors > 100, "{} analyses with errors", with_errors);
}
