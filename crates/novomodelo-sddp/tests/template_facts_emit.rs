//! Writes the stage-LP template facts of every committed deck and the parity
//! hashes of the golden cases into the directory `NOVOMODELO_DIFFERENTIAL_OUT`
//! names, so two commits can be compared file by file.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use novomodelo_sddp::test_support::decks::{Deck, committed_decks};
use novomodelo_sddp::test_support::template_fact_groups;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use common::fresh_setup_with;
use common::parity_hash::case_dir;

const OUT_DIR_VAR: &str = "NOVOMODELO_DIFFERENTIAL_OUT";
const FACTS_FORMAT_LINE: &str = "novomodelo-template-facts 1";
const KEY_SEPARATOR_IN_FILE_NAME: &str = "__";
const LP_FACT_GROUPS: [&str; 7] = [
    "lp.dims",
    "lp.sparsity",
    "lp.values",
    "lp.col_bounds",
    "lp.row_bounds",
    "lp.objective",
    "lp.scaling",
];
const GOLDEN_CASES: [&str; 7] = ["D06", "D15", "D30", "D34", "D41", "S01", "S01C"];

#[cfg(feature = "highs")]
mod backend {
    use std::path::Path;

    use novomodelo_solver::highs::HighsSolver;

    use super::common::parity_hash::compute_case_hash_at_dir;

    pub const NAME: &str = "highs";

    pub fn case_hash(dir: &Path) -> String {
        compute_case_hash_at_dir(dir, HighsSolver::new)
    }
}

#[cfg(feature = "clp")]
mod backend {
    use std::path::Path;

    use novomodelo_solver::clp::ClpSolver;

    use super::common::parity_hash::compute_case_hash_at_dir;

    pub const NAME: &str = "clp";

    pub fn case_hash(dir: &Path) -> String {
        compute_case_hash_at_dir(dir, ClpSolver::new)
    }
}

/// The directory `NOVOMODELO_DIFFERENTIAL_OUT` names, or, when it is unset, a
/// scratch directory deleted with the returned guard.
fn output_root() -> (PathBuf, Option<TempDir>) {
    if let Some(dir) = std::env::var_os(OUT_DIR_VAR) {
        let dir = PathBuf::from(dir);
        assert!(
            dir.is_absolute(),
            "{OUT_DIR_VAR} must be an absolute path, got {}: cargo runs this test from \
             the crate directory, inside the repository",
            dir.display()
        );
        (dir, None)
    } else {
        let scratch = TempDir::new().expect("create a scratch output directory");
        (scratch.path().to_path_buf(), Some(scratch))
    }
}

fn create_dir(dir: &Path) {
    fs::create_dir_all(dir).unwrap_or_else(|e| panic!("create {}: {e}", dir.display()));
}

fn write_file(path: &Path, contents: &str) {
    fs::write(path, contents).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn read_file(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn file_names_with_extension(dir: &Path, extension: &str) -> BTreeSet<String> {
    fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|entry| entry.unwrap_or_else(|e| panic!("entry under {}: {e}", dir.display())))
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == extension))
        .map(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_else(|| panic!("non-UTF8 file name {}", path.display()))
                .to_string()
        })
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// One facts file name per deck, in deck order; panics, naming the key, unless
/// every name maps back to its deck's key.
fn facts_file_names(decks: &[Deck]) -> Vec<String> {
    let mut key_of_name: BTreeMap<String, &str> = BTreeMap::new();
    let mut names = Vec::with_capacity(decks.len());
    for deck in decks {
        assert!(
            !deck.key.contains(KEY_SEPARATOR_IN_FILE_NAME),
            "deck key {} contains `{KEY_SEPARATOR_IN_FILE_NAME}`, so its facts file name \
             would not map back to it",
            deck.key
        );
        let name = format!("{}.txt", deck.key.replace('/', KEY_SEPARATOR_IN_FILE_NAME));
        if let Some(other_key) = key_of_name.insert(name.clone(), &deck.key) {
            panic!(
                "decks {other_key} and {} map to the same facts file {name}",
                deck.key
            );
        }
        names.push(name);
    }
    names
}

fn render_facts(deck: &Deck) -> String {
    let setup = catch_unwind(AssertUnwindSafe(|| fresh_setup_with(&deck.dir, |_| {})))
        .unwrap_or_else(|_| panic!("deck {}: the study setup panicked", deck.key));
    template_fact_groups(&setup).iter().fold(
        format!("{FACTS_FORMAT_LINE}\n"),
        |mut text, (group, bytes)| {
            let _ = writeln!(text, "{group}\t{}\t{}", bytes.len(), sha256_hex(bytes));
            text
        },
    )
}

fn assert_one_facts_file_per_deck(facts_dir: &Path, names: &[String]) {
    let expected: BTreeSet<String> = names.iter().cloned().collect();
    assert_eq!(
        file_names_with_extension(facts_dir, "txt"),
        expected,
        "{} does not hold exactly one facts file per committed deck",
        facts_dir.display()
    );
    for name in names {
        let path = facts_dir.join(name);
        let text = read_file(&path);
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some(FACTS_FORMAT_LINE),
            "{}: first line",
            path.display()
        );
        let lp_lines: BTreeSet<&str> = lines
            .filter_map(|line| match line.split('\t').collect::<Vec<_>>()[..] {
                [group, n_bytes, hash]
                    if LP_FACT_GROUPS.contains(&group)
                        && n_bytes.parse::<usize>().is_ok()
                        && is_sha256_hex(hash) =>
                {
                    Some(group)
                }
                _ => None,
            })
            .collect();
        for group in LP_FACT_GROUPS {
            assert!(
                lp_lines.contains(group),
                "{}: no well-formed {group} line",
                path.display()
            );
        }
    }
}

fn assert_one_parity_hash_per_golden_case(parity_dir: &Path) {
    let expected: BTreeSet<String> = GOLDEN_CASES
        .iter()
        .map(|label| format!("{label}.sha256"))
        .collect();
    assert_eq!(
        file_names_with_extension(parity_dir, "sha256"),
        expected,
        "{} does not hold exactly one parity hash per golden case",
        parity_dir.display()
    );
    for name in &expected {
        let path = parity_dir.join(name);
        let text = read_file(&path);
        assert!(
            text.strip_suffix('\n').is_some_and(is_sha256_hex),
            "{}: not 64 lowercase hex digits and a newline: {text:?}",
            path.display()
        );
    }
}

#[test]
#[ignore = "writes under NOVOMODELO_DIFFERENTIAL_OUT (a scratch directory when unset); run by scripts/ci/run-differential.sh"]
fn emit_template_facts_of_every_committed_deck() {
    let (root, _scratch) = output_root();
    let decks = committed_decks();
    let names = facts_file_names(&decks);

    let facts_dir = root.join("facts");
    create_dir(&facts_dir);
    for (deck, name) in decks.iter().zip(&names) {
        write_file(&facts_dir.join(name), &render_facts(deck));
    }

    assert_one_facts_file_per_deck(&facts_dir, &names);
}

#[test]
#[ignore = "writes under NOVOMODELO_DIFFERENTIAL_OUT (a scratch directory when unset); run by scripts/ci/run-differential.sh"]
fn emit_parity_hashes_of_the_golden_cases() {
    let (root, _scratch) = output_root();

    let parity_dir = root.join("parity").join(backend::NAME);
    create_dir(&parity_dir);
    for label in GOLDEN_CASES {
        let hash = backend::case_hash(&case_dir(label));
        write_file(
            &parity_dir.join(format!("{label}.sha256")),
            &format!("{hash}\n"),
        );
    }

    assert_one_parity_hash_per_golden_case(&parity_dir);
}
