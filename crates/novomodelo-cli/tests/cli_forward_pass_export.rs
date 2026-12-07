//! `novomodelo run` writes the forward-pass export under `training/` only when
//! `exports.forward_passes` is set.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::Path;

use assert_cmd::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;

mod common;

use common::{case_dir, copy_dir_recursive, novomodelo};

fn run_one_d_toy(forward_passes: Option<Value>) -> TempDir {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    let config_path = case.path().join("config.json");
    let mut config: Value =
        serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
    if let Some(forward_passes) = forward_passes {
        config["exports"] = json!({ "forward_passes": forward_passes });
    }
    fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

    let out = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            case.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();
    out
}

fn exists(out: &Path, relative: &str) -> bool {
    out.join(relative).exists()
}

#[test]
fn cli_run_writes_the_forward_pass_export() {
    let out = run_one_d_toy(Some(
        json!({"iterations": {"method": "list", "values": [1, 2]}}),
    ));
    let out = out.path();

    assert!(exists(out, "training/_SUCCESS"));
    for relative in [
        "training/forward_passes/costs/iteration=0001/forward_pass=0000/data.parquet",
        "training/forward_passes/paths/iteration=0002/data.parquet",
        "training/forward_passes/summary/iteration=0002/data.parquet",
        "training/forward_passes/metadata.json",
        "training/dictionaries/forward_passes.csv",
    ] {
        assert!(exists(out, relative), "missing {relative}");
    }
    for family in ["costs", "paths", "summary"] {
        assert!(
            !exists(
                out,
                &format!("training/forward_passes/{family}/iteration=0003")
            ),
            "iteration 3 was not selected but {family} holds it"
        );
    }
}

#[test]
fn cli_run_without_the_key_writes_no_export_files() {
    let out = run_one_d_toy(None);
    let out = out.path();

    assert!(!exists(out, "training/forward_passes"));
    assert!(!exists(out, "training/dictionaries/forward_passes.csv"));
}
