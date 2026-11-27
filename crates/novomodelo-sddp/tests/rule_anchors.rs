//! Runs `scripts/ci/check-rule-anchors.sh` against the live rules file, in its
//! `--verify` self-test and in `--write-paths` on a copy of the rules file, and
//! asserts that each exits successfully and that the copy comes back unchanged.

#![allow(clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn workspace_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .expect("novomodelo-sddp has a parent directory")
        .parent()
        .expect("crates/ has a parent directory")
        .to_path_buf()
}

fn run_rule_anchor_gate(args: &[&str]) -> Output {
    let workspace_root = workspace_root();
    let script = workspace_root.join("scripts/ci/check-rule-anchors.sh");
    assert!(
        script.exists(),
        "Gate script not found at {}",
        script.display()
    );

    Command::new("bash")
        .arg(&script)
        .args(args)
        .current_dir(&workspace_root)
        .output()
        .expect("failed to execute check-rule-anchors.sh")
}

fn assert_success(output: &Output, gate: &str) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{gate} FAILED ({}).\n\
         --- stdout ---\n{stdout}\n\
         --- stderr ---\n{stderr}",
        output.status
    );
}

#[test]
fn every_sddp_rule_anchor_resolves() {
    let output = run_rule_anchor_gate(&[]);
    assert_success(&output, "Rule-anchor gate");
}

#[test]
fn rule_anchor_gate_reports_exactly_its_fixture_defects() {
    let output = run_rule_anchor_gate(&["--verify"]);
    assert_success(&output, "Rule-anchor gate self-test");
}

#[test]
fn committed_rule_paths_frontmatter_equals_the_generated_one() {
    let root = workspace_root();
    let committed =
        fs::read(root.join(".claude/rules/sddp.md")).expect("read .claude/rules/sddp.md");
    let scratch = tempfile::tempdir().expect("create a temporary directory");
    let copy = scratch.path().join("sddp.md");
    fs::write(&copy, &committed).expect("copy .claude/rules/sddp.md");

    let output = run_rule_anchor_gate(&[
        "--write-paths",
        "--rules",
        copy.to_str().expect("the temporary path is UTF-8"),
        "--root",
        root.to_str().expect("the workspace path is UTF-8"),
    ]);
    assert_success(&output, "Rule-anchor --write-paths");

    let regenerated = fs::read(&copy).expect("read the regenerated copy");
    assert!(
        regenerated == committed,
        "The paths frontmatter of .claude/rules/sddp.md is not the one its Read clauses \
         generate; run `bash scripts/ci/check-rule-anchors.sh --write-paths`.\n\
         --- stdout ---\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}
