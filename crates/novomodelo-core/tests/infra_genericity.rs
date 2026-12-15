//! Runs `scripts/ci/check-infra-genericity.sh` and its `--verify` self-test.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::process::{Command, Output};

fn run_gate(args: &[&str]) -> Output {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .expect("novomodelo-core has a parent directory")
        .parent()
        .expect("crates/ has a parent directory");

    let script = workspace_root.join("scripts/ci/check-infra-genericity.sh");

    assert!(
        script.exists(),
        "Gate script not found at {}: run from the workspace root or ensure the script exists",
        script.display()
    );

    Command::new("bash")
        .arg(&script)
        .args(args)
        .current_dir(workspace_root)
        .output()
        .expect("failed to execute check-infra-genericity.sh")
}

#[test]
fn infra_genericity_gate() {
    let output = run_gate(&[]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "Infra genericity gate FAILED.\n\
         --- stdout ---\n{stdout}\n\
         --- stderr ---\n{stderr}\n\
         Fix the flagged violations before committing."
    );
}

#[test]
fn infra_genericity_gate_self_test() {
    let output = run_gate(&["--verify"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success() && stdout.contains("OK: --verify passed"),
        "Infra genericity gate self-test FAILED.\n\
         --- stdout ---\n{stdout}\n\
         --- stderr ---\n{stderr}"
    );
}
