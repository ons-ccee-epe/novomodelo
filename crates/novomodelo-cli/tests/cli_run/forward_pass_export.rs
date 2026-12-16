//! `novomodelo run` writes the forward-pass export under `training/` only when
//! `exports.forward_passes` is set.

use std::path::Path;

use assert_cmd::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;

use crate::common::varying_external_deck::edit_json;
use crate::common::{case_dir, copy_dir_recursive, novomodelo};

fn run_one_d_toy(forward_passes: Option<Value>) -> TempDir {
    run_one_d_toy_exporting(forward_passes, None)
}

fn run_one_d_toy_exporting(forward_passes: Option<Value>, duals: Option<Value>) -> TempDir {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    edit_json(&case.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
        if let Some(forward_passes) = forward_passes {
            config["exports"]["forward_passes"] = forward_passes;
        }
        if let Some(duals) = duals {
            config["exports"]["duals"] = duals;
        }
    });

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
fn cli_run_writes_the_forward_pass_duals_only_where_exports_duals_asks() {
    let selected = json!({"iterations": {"method": "list", "values": [2]}});
    let out = run_one_d_toy_exporting(
        Some(selected.clone()),
        Some(json!({"method": "selected", "families": ["cuts"]})),
    );
    let out = out.path();
    for relative in [
        "training/forward_passes/duals/iteration=0002/forward_pass=0000/data.parquet",
        "simulation/duals",
    ] {
        assert!(exists(out, relative), "missing {relative}");
    }
    assert!(
        !exists(out, "training/forward_passes/duals/iteration=0001"),
        "iteration 1 was not selected but duals holds it"
    );

    let out = run_one_d_toy(Some(selected));
    assert!(
        !exists(out.path(), "training/forward_passes/duals"),
        "default exports no family of the duals table"
    );
}

#[test]
fn cli_run_without_the_key_writes_no_export_files() {
    let out = run_one_d_toy(None);
    let out = out.path();

    assert!(!exists(out, "training/forward_passes"));
    assert!(!exists(out, "training/dictionaries/forward_passes.csv"));
}
