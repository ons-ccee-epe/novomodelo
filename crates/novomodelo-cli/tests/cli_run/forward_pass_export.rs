//! `novomodelo run` writes the forward-pass export under `training/` only when
//! `exports.forward_passes` is set.

use std::collections::BTreeSet;
use std::fs::File;
use std::path::Path;

use arrow::record_batch::RecordBatch;
use assert_cmd::prelude::*;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};
use tempfile::TempDir;

use crate::common::varying_external_deck::edit_json;
use crate::common::{case_dir, copy_dir_recursive, novomodelo};

fn run_one_d_toy(forward_passes: Option<Value>) -> TempDir {
    run_one_d_toy_exporting(forward_passes, None)
}

fn run_one_d_toy_exporting(forward_passes: Option<Value>, duals: Option<Value>) -> TempDir {
    run_one_d_toy_with(forward_passes, duals, true)
}

fn run_one_d_toy_with(
    forward_passes: Option<Value>,
    duals: Option<Value>,
    simulation: bool,
) -> TempDir {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    edit_json(&case.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
        config["simulation"]["enabled"] = json!(simulation);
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
        Some(json!({"method": "selected", "families": ["cut_weights"]})),
    );
    let out = out.path();
    for relative in [
        "training/forward_passes/cut_weights/iteration=0002/forward_pass=0000/data.parquet",
        "simulation/cut_weights",
    ] {
        assert!(exists(out, relative), "missing {relative}");
    }
    assert!(
        !exists(out, "training/forward_passes/cut_weights/iteration=0001"),
        "iteration 1 was not selected but cut_weights holds it"
    );
    for relative in [
        "training/forward_passes/fpha_active_planes",
        "simulation/fpha_active_planes",
    ] {
        assert!(!exists(out, relative), "{relative} was not asked for");
    }

    let out = run_one_d_toy(Some(selected));
    assert!(
        !exists(out.path(), "training/forward_passes/cut_weights"),
        "default exports no cut weight"
    );
}

#[test]
fn cli_run_exports_every_family_from_training_alone() {
    let out = run_one_d_toy_with(
        Some(json!({"iterations": {"method": "list", "values": [2]}})),
        Some(json!({"method": "all"})),
        false,
    );
    let out = out.path();

    assert!(exists(
        out,
        "training/forward_passes/hydros/iteration=0002/forward_pass=0000/data.parquet"
    ));
    assert!(!exists(out, "simulation/hydros"));

    let metadata: Value =
        serde_json::from_reader(File::open(out.join("training/metadata.json")).unwrap()).unwrap();
    assert_eq!(
        metadata["duals"],
        json!({
            "method": "all",
            "families": [
                "hydro_outflow",
                "hydro_turbined",
                "hydro_generation",
                "hydro_storage",
                "hydro_evaporation",
                "filling_target",
                "thermal_generation",
                "fpha_active_planes",
                "cut_weights",
            ],
        })
    );
}

fn read_parquet(path: &Path) -> Vec<RecordBatch> {
    let file = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn column_names(batches: &[RecordBatch]) -> Vec<String> {
    batches[0]
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect()
}

/// The marginal-benefit and marginal-cost columns that hold at least one value.
fn written_price_columns(batches: &[RecordBatch]) -> BTreeSet<String> {
    let mut written = BTreeSet::new();
    for batch in batches {
        for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
            let is_price = [
                "_benefit_per_mwh",
                "_marginal_cost_per_mwh",
                "_benefit_per_hm3",
                "_marginal_cost_per_hm3",
                "bound_lower_marginal_cost",
                "bound_upper_benefit",
                "in_transit_water_value_per_hm3",
            ]
            .iter()
            .any(|suffix| field.name().ends_with(suffix));
            if is_price && column.null_count() < column.len() {
                written.insert(field.name().clone());
            }
        }
    }
    written
}

#[test]
fn cli_run_writes_the_dual_columns_in_the_forward_passes_as_in_the_simulation() {
    let out = run_one_d_toy_exporting(
        Some(json!({"iterations": {"method": "list", "values": [2]}})),
        Some(json!({"method": "all"})),
    );
    let out = out.path();
    let mut compared = Vec::new();
    for family in ["hydros", "hydro_bus_generation", "thermals", "exchanges"] {
        let forward_path = out.join(format!(
            "training/forward_passes/{family}/iteration=0002/forward_pass=0000/data.parquet"
        ));
        let simulated_path = out.join(format!("simulation/{family}/scenario_id=0000/data.parquet"));
        assert_eq!(
            forward_path.exists(),
            simulated_path.exists(),
            "{family}: the forward pass and the simulation must write the same families"
        );
        if !simulated_path.exists() {
            continue;
        }
        compared.push(family);
        let forward = read_parquet(&forward_path);
        let simulated = read_parquet(&simulated_path);
        let (forward_names, simulated_names) = (column_names(&forward), column_names(&simulated));
        assert_eq!(
            forward_names[2..],
            simulated_names[1..],
            "{family}: the forward pass must carry the simulation's columns"
        );
        let written = written_price_columns(&forward);
        assert!(
            !written.is_empty(),
            "{family}: no price column holds a value"
        );
        assert_eq!(
            written,
            written_price_columns(&simulated),
            "{family}: the forward pass and the simulation must fill the same price columns"
        );
    }
    assert!(
        compared.contains(&"hydros") && compared.contains(&"thermals"),
        "the 1dtoy must write hydros and thermals, compared {compared:?}"
    );
}

#[test]
fn cli_run_without_the_key_writes_no_export_files() {
    let out = run_one_d_toy(None);
    let out = out.path();

    assert!(!exists(out, "training/forward_passes"));
    assert!(!exists(out, "training/dictionaries/forward_passes.csv"));
}
