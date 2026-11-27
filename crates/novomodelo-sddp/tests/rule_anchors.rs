//! Runs `scripts/ci/check-rule-anchors.sh` against the live rules file and in its
//! `--verify` self-test, and asserts that both exit successfully.

#![allow(clippy::expect_used)]

use std::path::Path;
use std::process::{Command, Output};

fn run_rule_anchor_gate(args: &[&str]) -> Output {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .expect("novomodelo-sddp has a parent directory")
        .parent()
        .expect("crates/ has a parent directory");

    let script = workspace_root.join("scripts/ci/check-rule-anchors.sh");
    assert!(
        script.exists(),
        "Gate script not found at {}",
        script.display()
    );

    Command::new("bash")
        .arg(&script)
        .args(args)
        .current_dir(workspace_root)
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
