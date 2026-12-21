//! Integration tests for the `novomodelo validate` subcommand.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use assert_cmd::prelude::*;
use novomodelo_core::{EntityId, EntityLabel};
use novomodelo_io::output::write_inflow_seasonal_stats;
use novomodelo_io::schema_reason::config::ConfigReason;
use novomodelo_io::validation::diagnostic::{
    Diagnostic, HydroDiagnostic, PostStudyFormatDiagnostic, StructuralDiagnostic,
};
use novomodelo_io::{InflowSeasonalStatsRow, SOFTWARE_NAME, SchemaReason, StateFamily};
use novomodelo_sddp::ValidationReason;
use novomodelo_sddp::cut_selection::CutSelectionConfigError;
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};
use novomodelo_sddp::solver_phase::Phase;
use novomodelo_sddp::test_support::decks::committed_decks;
use novomodelo_sddp::test_support::unmigrated_inputs::{Generation, deck_keys, materialize_twin};
use novomodelo_sddp::validation_reason::{
    InflowResidualWarning, NonpositiveMeanHydro, ParamsReason, PolicyLoadReason, SetupReason,
};
use novomodelo_sddp::{DroppedSourceDetail, DroppedSourceGroup, SddpError, SupersetSummary};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use predicates::prelude::*;
use tempfile::TempDir;

mod common;
use common::golden::{Rule, assert_golden, assert_neutral, normalize};
use common::i18n::{
    Active as T, CommandText, DiagnosticText, ErrorText, PayloadText, ProgressText,
};
use common::{
    PENALTIES_JSON, copy_dir_recursive, snapshot_files, write_supplied_opening_tree_case,
};

// ── fixture helpers ───────────────────────────────────────────────────────────

fn policy_mismatch(software: &str, version: &str) -> String {
    T.sddp_error(&SddpError::PolicySoftwareMismatch {
        policy_software: Some(software.to_string()),
        policy_version: version.to_string(),
    })
}

fn novomodelo() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("novomodelo"))
}

fn write_file(root: &Path, relative: &str, content: &str) {
    let full = root.join(relative);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&full, content).unwrap();
}

const CONFIG_JSON: &str = r#"{
    "training": {
        "selection": { "method": "sampled", "forward_passes": 10 },
        "stopping_rules": [
            { "type": "iteration_limit", "limit": 100 }
        ],
        "scenario_source": { "inflow": { "scheme": "in_sample" }, "seed": 42 }
    }
}"#;

const STAGES_JSON: &str = r#"{
    "policy_graph": {
        "type": "finite_horizon",
        "annual_discount_rate": 0.06,
        "transitions": []
    },
    "stages": [
        {
            "id": 0,
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 744.0 }],
            "num_openings": 50
        },
        {
            "id": 1,
            "start_date": "2024-02-01",
            "end_date": "2024-03-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 696.0 }],
            "num_openings": 50
        }
    ]
}"#;

const INITIAL_CONDITIONS_JSON: &str = r#"{ "storage": [], "filling_storage": [] }"#;
const BUSES_JSON: &str =
    r#"{ "buses": [{ "id": 1, "name": "BUS_1", "operational_start_date": "2024-01-01" }] }"#;
const LINES_JSON: &str = r#"{ "lines": [] }"#;
const HYDROS_JSON: &str = r#"{ "hydros": [] }"#;
const THERMALS_JSON: &str = r#"{ "thermals": [] }"#;

fn make_valid_case(dir: &TempDir) {
    let root = dir.path();
    write_file(root, "config.json", CONFIG_JSON);
    write_file(root, "penalties.json", PENALTIES_JSON);
    write_file(root, "stages.json", STAGES_JSON);
    write_file(root, "initial_conditions.json", INITIAL_CONDITIONS_JSON);
    write_file(root, "system/buses.json", BUSES_JSON);
    write_file(root, "system/lines.json", LINES_JSON);
    write_file(root, "system/hydros.json", HYDROS_JSON);
    write_file(root, "system/thermals.json", THERMALS_JSON);
}

fn make_warning_case(dir: &TempDir) {
    make_valid_case(dir);
    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["cut_selection"] = serde_json::json!({ "max_active_per_stage": 5 });
    write_file(dir.path(), "config.json", &config.to_string());
}

#[test]
fn valid_case_exits_0() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();
}

#[test]
fn valid_case_stdout_contains_buses_count() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success()
        .stdout(predicate::str::contains(T.validate_valid_case(1, 0, 0, 0)));
}

#[test]
fn missing_buses_json_exits_1() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1);
}

#[test]
fn missing_buses_json_stdout_contains_error() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(T::ERROR_LABEL));
}

#[test]
fn missing_buses_json_stdout_mentions_file() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains("buses.json"));
}

/// A case that fails BEFORE boundary reconciliation (here, the six-layer IO
/// pipeline over a missing required file) must still emit a single
/// parseable JSON object under `--json` — never interleaved human report
/// text — carrying the failing phase and message, with stderr empty and a
/// non-zero exit.
#[test]
fn missing_buses_json_json_mode_emits_parseable_error_object() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();

    assert_eq!(
        output.status.code(),
        Some(1),
        "expected the validation exit code"
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let parsed: Result<serde_json::Value, _> = serde_json::from_str(&stdout);
    assert!(
        parsed.is_ok(),
        "stdout must be a single parseable JSON object, got parse error {:?} for: {stdout:?}",
        parsed.as_ref().err()
    );
    let value = parsed.unwrap();
    assert!(
        value["configured"].is_null(),
        "configured must stay absent on an early abort: {value}"
    );
    assert!(
        value["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("buses.json")),
        "the error object must name the offending file: {value}"
    );

    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.trim().is_empty(),
        "stderr must stay empty (already_rendered): got {stderr:?}"
    );
}

fn run_scrubbed(args: &[&str]) -> (Option<i32>, String, String) {
    let output = common::novomodelo_scrubbed().args(args).output().unwrap();
    (
        output.status.code(),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn case_mask(case: &Path) -> [Rule; 1] {
    [Rule::Substitute {
        expected: case.to_str().unwrap().to_owned(),
        placeholder: "<CASE>",
    }]
}

fn make_missing_buses_case(dir: &TempDir) {
    make_valid_case(dir);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();
}

#[test]
fn golden_validate_warnings() {
    let dir = TempDir::new().unwrap();
    make_warning_case(&dir);
    let case = dir.path().to_str().unwrap();
    let (code, stdout, stderr) = run_scrubbed(&["--color", "never", "validate", case]);
    assert_eq!(code, Some(0));
    let rules = case_mask(dir.path());
    assert_golden("e2e/validate-warnings.stdout", &normalize(&stdout, &rules));
    assert_golden("e2e/validate-warnings.stderr", &stderr);
}

#[test]
fn golden_validate_error() {
    let dir = TempDir::new().unwrap();
    make_missing_buses_case(&dir);
    let case = dir.path().to_str().unwrap();
    let (code, stdout, stderr) = run_scrubbed(&["--color", "never", "validate", case]);
    assert_eq!(code, Some(1));
    let rules = case_mask(dir.path());
    assert_golden("e2e/validate-error.stdout", &normalize(&stdout, &rules));
    assert_golden("e2e/validate-error.stderr", &stderr);
}

#[test]
fn golden_validate_error_color() {
    let dir = TempDir::new().unwrap();
    make_missing_buses_case(&dir);
    let case = dir.path().to_str().unwrap();
    let (code, stdout, stderr) = run_scrubbed(&["--color", "always", "validate", case]);
    assert_eq!(code, Some(1));
    let rules = case_mask(dir.path());
    assert_golden(
        "e2e/validate-error-color.stdout",
        &normalize(&stdout, &rules),
    );
    assert_golden("e2e/validate-error-color.stderr", &stderr);
}

#[test]
fn golden_validate_json_warnings() {
    let dir = TempDir::new().unwrap();
    make_warning_case(&dir);
    let case = dir.path().to_str().unwrap();
    let (code, stdout, stderr) = run_scrubbed(&["--color", "never", "validate", "--json", case]);
    assert_eq!(code, Some(0));
    assert_neutral("e2e/validate-json-warnings.stdout", &stdout);
    assert_golden("e2e/validate-json-warnings.stderr", &stderr);
}

#[test]
fn golden_validate_json_missing_case() {
    let (code, stdout, stderr) = run_scrubbed(&[
        "--color",
        "never",
        "validate",
        "--json",
        "/nonexistent/novomodelo-golden-case",
    ]);
    assert_eq!(code, Some(2));
    assert_neutral("e2e/validate-json-missing-case.stdout", &stdout);
    assert_golden("e2e/validate-json-missing-case.stderr", &stderr);
}

#[test]
fn golden_validate_json_error() {
    let dir = TempDir::new().unwrap();
    make_missing_buses_case(&dir);
    let case = dir.path().to_str().unwrap();
    let (code, stdout, stderr) = run_scrubbed(&["--color", "never", "validate", "--json", case]);
    assert_eq!(code, Some(1));
    assert_neutral("e2e/validate-json-error.stdout", &stdout);
    assert_golden("e2e/validate-json-error.stderr", &stderr);
}

/// stderr must NOT carry the "run `novomodelo validate`" hint — that would point the
/// user back at the very command they just ran.
#[test]
fn validate_failure_report_in_stdout_not_stderr() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(T::ERROR_LABEL))
        .stderr(predicate::str::contains("buses.json").not())
        .stderr(predicate::str::contains(T::VALIDATE_HINT).not());
}

/// The offending path must surface exactly once: the relative prefix and the
/// embedded `SchemaError` display both carry it, so the two must be deduped.
#[test]
fn validate_schema_failure_path_appears_once() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    write_file(
        dir.path(),
        "system/buses.json",
        r#"{ "buses": [{ "id": 1, "name": "BUS_1", "operational_start_date": "2024-01-01" }, { "id": 1, "name": "BUS_2", "operational_start_date": "2024-01-01" }] }"#,
    );

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "expected validation failure");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let occurrences = stdout.matches("system/buses.json").count();
    assert_eq!(
        occurrences, 1,
        "offending path must appear exactly once, found {occurrences} in: {stdout:?}"
    );
}

/// A duplicate bus id is collected by the six-layer pipeline into a single
/// `LoadError::ConstraintError`; under `--json` its `phase` must be the shared
/// `novomodelo-io` kind vocabulary, not a CLI-only classifier string.
#[test]
fn duplicate_bus_id_json_mode_reports_constraint_error_kind() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    write_file(
        dir.path(),
        "system/buses.json",
        r#"{ "buses": [{ "id": 1, "name": "BUS_1", "operational_start_date": "2024-01-01" }, { "id": 1, "name": "BUS_2", "operational_start_date": "2024-01-01" }] }"#,
    );

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "expected validation failure");

    let stdout = String::from_utf8(output.stdout).unwrap();
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        value["error"]["phase"],
        serde_json::json!("ConstraintError"),
        "kind must be the shared novomodelo-io vocabulary: {value}"
    );
}

/// A `config.json` parse failure is caught after the six-layer pipeline
/// succeeds; under `--json` it must still emit a single error object.
#[test]
fn config_parse_failure_json_mode_emits_error_object() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    write_file(dir.path(), "config.json", "{ not valid json");

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!output.status.success(), "expected a validation failure");

    let stdout = String::from_utf8(output.stdout).unwrap();
    let parsed: Result<serde_json::Value, _> = serde_json::from_str(&stdout);
    assert!(
        parsed.is_ok(),
        "stdout must be a single parseable JSON object, got parse error {:?} for: {stdout:?}",
        parsed.as_ref().err()
    );
    let value = parsed.unwrap();
    assert!(
        value["error"]["message"].is_string(),
        "expected an error object with a message, got: {value}"
    );
}

#[test]
fn nonexistent_path_exits_2() {
    novomodelo()
        .args(["validate", "/nonexistent/path/that/does/not/exist"])
        .assert()
        .failure()
        .code(2);
}

#[test]
fn nonexistent_path_stderr_mentions_path() {
    novomodelo()
        .args(["validate", "/nonexistent/path/that/does/not/exist"])
        .assert()
        .failure()
        .code(2)
        .stderr(predicate::str::contains("nonexistent"));
}

#[test]
fn valid_case_piped_stdout_has_no_ansi_escapes() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    // `console` strips ANSI codes when stdout is not a terminal, as it is here.
    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        !stdout.contains('\x1b'),
        "stdout should contain no ANSI escape sequences when piped, got: {stdout:?}"
    );
}

/// An unknown `cut_selection` key is a hard schema error under
/// `deny_unknown_fields`, not silently ignored.
#[test]
fn unknown_cut_selection_key_fails_validate() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let unknown_key_config = r#"{
        "training": {
            "selection": { "method": "sampled", "forward_passes": 10 },
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ],
            "scenario_source": { "inflow": { "scheme": "in_sample" }, "seed": 42 },
            "cut_selection": { "basis_activity_window": 100 }
        }
    }"#;
    write_file(dir.path(), "config.json", unknown_key_config);

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure();
}

/// The `cut_selection config error` prefix pins the path every front end shares;
/// the same case with a zero tolerance validates.
#[test]
fn validate_reports_a_negative_row_activity_tolerance() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["cut_selection"] = serde_json::json!({ "row_activity_tolerance": 0.0 });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    config["training"]["cut_selection"]["row_activity_tolerance"] = serde_json::json!(-1.0);
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(T.validation_reason(
            &ValidationReason::Params(ParamsReason::CutSelection(
                CutSelectionConfigError::ToleranceNotNonNegative {
                    name: "row_activity_tolerance",
                    value: -1.0,
                },
            )),
        )))
        .stdout(predicate::str::contains("row_activity_tolerance"));
}

/// A `level1` selection that still sets the removed key fails at load naming
/// it; the same selection without the key validates.
#[test]
fn validate_rejects_the_removed_tie_tolerance_key() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["cut_selection"] = serde_json::json!({
        "selection": { "method": "level1", "check_frequency": 2 }
    });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    config["training"]["cut_selection"]["selection"]["tie_tolerance"] = serde_json::json!(1e6);
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(
            "the key `tie_tolerance` was removed: `level1` compares row values exactly; \
             delete the key (`training.cut_selection.selection`)",
        ));
}

#[test]
fn validate_rejects_refactor_error_tolerance_naming_the_key() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["solver"] =
        serde_json::json!({ "forward": { "refactor_error_tolerance": 1e-6 } });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(
            "unknown field `refactor_error_tolerance`",
        ));
}

/// Writes a `level1` selection with `lookback_iterations` set to `lookback`
/// and returns the result of `novomodelo validate` on the case.
fn validate_level1_lookback(dir: &TempDir, lookback: u32) -> assert_cmd::assert::Assert {
    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["cut_selection"] = serde_json::json!({
        "selection": { "method": "level1", "check_frequency": 2, "lookback_iterations": lookback }
    });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
}

/// A zero window fails at load naming the key; a window equal to
/// `check_frequency` validates.
#[test]
fn validate_rejects_a_zero_lookback_window() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    validate_level1_lookback(&dir, 2).success();
    validate_level1_lookback(&dir, 0)
        .failure()
        .code(1)
        .stdout(predicate::str::contains("lookback_iterations"))
        .stdout(predicate::str::contains(">= 1"));
}

/// A window shorter than `check_frequency` fails at load naming both keys; a
/// window equal to it validates.
#[test]
fn validate_rejects_a_lookback_window_below_the_check_frequency() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    validate_level1_lookback(&dir, 2).success();
    validate_level1_lookback(&dir, 1)
        .failure()
        .code(1)
        .stdout(predicate::str::contains("lookback_iterations"))
        .stdout(predicate::str::contains("check_frequency"));
}

/// A zero count fails at load naming its key; the same selection with `1`
/// validates.
#[test]
fn validate_rejects_a_zero_selection_count() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    for (method, key) in [
        ("level1", "check_frequency"),
        ("dynamic", "start_iteration"),
        ("dynamic", "candidate_recency"),
        ("dynamic", "max_added_per_round"),
    ] {
        let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
        config["training"]["cut_selection"] = serde_json::json!({
            "selection": { "method": method, key: 1 }
        });
        write_file(dir.path(), "config.json", &config.to_string());
        novomodelo()
            .args(["validate", dir.path().to_str().unwrap()])
            .assert()
            .success()
            .code(0);

        config["training"]["cut_selection"]["selection"][key] = serde_json::json!(0);
        write_file(dir.path(), "config.json", &config.to_string());
        novomodelo()
            .args(["validate", dir.path().to_str().unwrap()])
            .assert()
            .failure()
            .code(1)
            .stdout(predicate::str::contains(format!(
                "training.cut_selection.selection.{key}"
            )))
            .stdout(predicate::str::contains(">= 1"));
    }
}

/// The pairing is rejected by the admission gate every front end shares; the
/// same selection without the budget validates.
#[test]
fn validate_rejects_a_budget_with_dynamic_selection() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["cut_selection"] = serde_json::json!({
        "selection": { "method": "dynamic" }
    });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    config["training"]["cut_selection"]["max_active_per_stage"] = serde_json::json!(5);
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains("max_active_per_stage"))
        .stdout(predicate::str::contains("dynamic"));
}

#[test]
fn validate_rejects_an_unknown_simulation_cut_set() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["simulation"]["cut_set"] = serde_json::json!("active");
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    config["simulation"]["cut_set"] = serde_json::json!("every");
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .stdout(predicate::str::contains("cut_set"));
}

/// Enumerated training with a budget is rejected by the admission gate every
/// front end shares; the same enumerated deck without the budget validates.
#[test]
fn validate_rejects_a_budget_with_enumerated_training() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut stages: serde_json::Value = serde_json::from_str(STAGES_JSON).unwrap();
    for stage in stages["stages"].as_array_mut().unwrap() {
        stage["num_openings"] = serde_json::json!(1);
    }
    write_file(dir.path(), "stages.json", &stages.to_string());

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["selection"] = serde_json::json!({ "method": "enumerated" });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    config["training"]["cut_selection"] = serde_json::json!({ "max_active_per_stage": 5 });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains("max_active_per_stage"))
        .stdout(predicate::str::contains(T.validation_reason(
            &ValidationReason::Setup(SetupReason::BudgetUnderEnumerated),
        )));
}

/// A `dynamic` violation tolerance below a phase's primal feasibility tolerance
/// is rejected by the setup every front end builds; the key absent and a value
/// above the default tolerance validate. Per-phase solver overrides are
/// `highs`-only, so the forward-phase leg is too.
#[test]
fn validate_rejects_a_violation_tolerance_below_the_solver_tolerance() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    let validate = || {
        novomodelo()
            .args(["validate", dir.path().to_str().unwrap()])
            .assert()
    };

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["cut_selection"] = serde_json::json!({
        "selection": { "method": "dynamic" }
    });
    write_file(dir.path(), "config.json", &config.to_string());
    validate().success();

    config["training"]["cut_selection"]["selection"]["violation_tolerance"] =
        serde_json::json!(1e-6);
    write_file(dir.path(), "config.json", &config.to_string());
    validate().success();

    config["training"]["cut_selection"]["selection"]["violation_tolerance"] =
        serde_json::json!(1e-10);
    write_file(dir.path(), "config.json", &config.to_string());
    validate()
        .failure()
        .code(1)
        .stdout(predicate::str::contains("violation_tolerance"))
        .stdout(predicate::str::contains(T.validation_reason(
            &ValidationReason::Setup(SetupReason::ViolationToleranceBelowSolverTolerance {
                value: 1e-10,
                phase: Phase::Backward,
                tolerance: Phase::Backward.profile().primal_feasibility_tolerance,
            }),
        )));

    #[cfg(feature = "highs")]
    {
        config["training"]["solver"] = serde_json::json!({
            "forward": { "primal_feasibility_tolerance": 1e-7 }
        });
        config["training"]["cut_selection"]["selection"]["violation_tolerance"] =
            serde_json::json!(1e-7);
        write_file(dir.path(), "config.json", &config.to_string());
        validate().success();

        config["training"]["cut_selection"]["selection"]["violation_tolerance"] =
            serde_json::json!(1e-8);
        write_file(dir.path(), "config.json", &config.to_string());
        validate()
            .failure()
            .code(1)
            .stdout(predicate::str::contains(T.validation_reason(
                &ValidationReason::Setup(SetupReason::ViolationToleranceBelowSolverTolerance {
                    value: 1e-8,
                    phase: Phase::Forward,
                    tolerance: 1e-7,
                }),
            )));
    }
}

/// A removed selection method fails at load naming `level1`; the same case with
/// `level1` validates.
#[test]
fn validate_rejects_a_removed_selection_method() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["training"]["cut_selection"] = serde_json::json!({
        "selection": { "method": "level1" }
    });
    write_file(dir.path(), "config.json", &config.to_string());
    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    for removed in ["lml1", "domination"] {
        config["training"]["cut_selection"]["selection"] = serde_json::json!({ "method": removed });
        write_file(dir.path(), "config.json", &config.to_string());
        novomodelo()
            .args(["validate", dir.path().to_str().unwrap()])
            .assert()
            .failure()
            .code(1)
            .stdout(predicate::str::contains(format!("`{removed}` was removed")))
            .stdout(predicate::str::contains("use `level1`"));
    }
}

/// A warning raised while the study parameters are extracted from `config.json`
/// is printed once, not once per extraction.
#[test]
fn validate_prints_the_budget_below_forward_passes_warning_once() {
    let dir = TempDir::new().unwrap();
    make_warning_case(&dir);
    let output = novomodelo()
        .env_remove("RUST_LOG")
        .args(["validate", dir.path().to_str().unwrap()])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(
        stderr.matches("max_active_per_stage (5)").count(),
        1,
        "{stderr}"
    );
}

/// An invalid `simulation.scenario_source` must be rejected by both `validate`
/// and `run`, carrying the same rule message — the training half of the
/// config stays valid so the failure is unambiguously the simulation source.
#[test]
fn invalid_simulation_scenario_source_fails_validate_and_run() {
    let msg = T.schema_reason(&SchemaReason::Config(
        ConfigReason::HistoricalSchemeNotInflow,
    ));

    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["simulation"] = serde_json::json!({
        "scenario_source": { "seed": 1, "load": { "scheme": "historical" } }
    });
    write_file(dir.path(), "config.json", &config.to_string());

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .stdout(predicate::str::contains(msg.as_str()));

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .stderr(predicate::str::contains(msg.as_str()));
}

#[test]
fn simulation_out_of_sample_with_its_own_seed_passes_validate_and_run() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(
        &common::case_dir("deterministic/d29-weekly-par-noise-sharing"),
        dir.path(),
    );
    let config_path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    config["training"]["scenario_source"] =
        serde_json::json!({ "inflow": { "scheme": "in_sample" } });
    config["training"]["stopping_rules"] =
        serde_json::json!([{ "type": "iteration_limit", "limit": 3 }]);
    config["simulation"] = serde_json::json!({
        "enabled": true,
        "selection": { "method": "sampled", "num_scenarios": 2 },
        "scenario_source": { "seed": 42, "inflow": { "scheme": "out_of_sample" } }
    });
    fs::write(&config_path, config.to_string()).unwrap();

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    let output = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();
}

#[test]
fn lognormal_3p_validate_warns_about_a_fallback_prone_study_and_run_stays_silent() {
    let nonpositive_mean =
        T.inflow_residual_warning(&InflowResidualWarning::NonpositiveSeasonalMeans {
            named: vec![NonpositiveMeanHydro {
                hydro: EntityLabel::hydro("FURNAS", EntityId(0)),
                seasons: vec![],
                stages: vec![(0, 0), (2, 2)],
            }],
            unnamed: 0,
        });
    let negative_inflow = T.inflow_residual_warning(&InflowResidualWarning::NegativeInflowPossible);

    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir("1dtoy"), dir.path());
    let config_path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    config["modeling"]["inflow_residual"] = serde_json::json!({ "distribution": "lognormal_3p" });
    config["modeling"]["inflow_non_negativity"] = serde_json::json!({ "method": "none" });
    config["training"]["stopping_rules"] =
        serde_json::json!([{ "type": "iteration_limit", "limit": 2 }]);
    config["simulation"]["selection"]["num_scenarios"] = serde_json::json!(4);
    fs::write(&config_path, config.to_string()).unwrap();
    let hydros_path = dir.path().join("system/hydros.json");
    let mut hydros: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&hydros_path).unwrap()).unwrap();
    hydros["hydros"][0]["name"] = serde_json::json!("FURNAS");
    fs::write(&hydros_path, hydros.to_string()).unwrap();
    let rows: Vec<_> = (0..4)
        .map(|stage_id| InflowSeasonalStatsRow {
            hydro_id: EntityId(0),
            stage_id,
            mean_m3s: if stage_id % 2 == 0 { 0.0 } else { 40.0 },
            std_m3s: 10.0,
        })
        .collect();
    write_inflow_seasonal_stats(
        &dir.path().join("scenarios/inflow_seasonal_stats.parquet"),
        &rows,
    )
    .unwrap();

    let validate = novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&validate.get_output().stdout).into_owned();
    for message in [&nonpositive_mean, &negative_inflow] {
        assert_eq!(stdout.matches(message).count(), 1, "stdout: {stdout}");
    }

    // The run is infeasible at stage 2 (a negative inflow under "none"); only its output is checked.
    let output = TempDir::new().unwrap();
    let run = novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let run_stdout = String::from_utf8_lossy(&run.stdout);
    let run_stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run_stdout.contains(&T.training_log_starting(2)),
        "run did not reach training: {run_stdout}{run_stderr}"
    );
    for message in [&nonpositive_mean, &negative_inflow] {
        assert!(!run_stdout.contains(message), "stdout: {run_stdout}");
        assert!(!run_stderr.contains(message), "stderr: {run_stderr}");
    }
}

#[test]
fn lognormal_3p_with_a_simulated_inflow_library_validates_and_runs() {
    let studies = [
        ("deterministic/d26-estimated-par2", "historical"),
        ("deterministic/d28-decomp-weekly-monthly", "external"),
    ];
    let selections = [
        serde_json::json!({ "method": "sampled", "num_scenarios": 3 }),
        serde_json::json!({ "method": "replay" }),
    ];

    for (base_case, scheme) in studies {
        for selection in &selections {
            let at = format!("{scheme} simulation inflows, selection {selection}");
            let dir = TempDir::new().unwrap();
            copy_dir_recursive(&common::case_dir(base_case), dir.path());
            let config_path = dir.path().join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
            config["modeling"]["inflow_residual"] =
                serde_json::json!({ "distribution": "lognormal_3p" });
            config["training"]["stopping_rules"] =
                serde_json::json!([{ "type": "iteration_limit", "limit": 2 }]);
            config["training"]["scenario_source"] = serde_json::json!({ "seed": 42 });
            config["simulation"] = serde_json::json!({
                "enabled": true,
                "selection": selection,
                "scenario_source": { "seed": 42, "inflow": { "scheme": scheme } }
            });
            fs::write(&config_path, config.to_string()).unwrap();

            let validate = novomodelo()
                .args(["validate", dir.path().to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                validate.status.success(),
                "{at}: validate refused the case: {}{}",
                String::from_utf8_lossy(&validate.stdout),
                String::from_utf8_lossy(&validate.stderr)
            );

            let output = TempDir::new().unwrap();
            let run = novomodelo()
                .args([
                    "run",
                    dir.path().to_str().unwrap(),
                    "--output",
                    output.path().to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(
                run.status.success(),
                "{at}: the run failed: {}{}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
            assert!(
                output.path().join("simulation/_SUCCESS").is_file(),
                "{at}: the run wrote no simulation"
            );
        }
    }
}

#[test]
fn validate_warns_about_a_minimum_outflow_before_the_hydro_enters_operation() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir("1dtoy"), dir.path());
    let hydros_path = dir.path().join("system/hydros.json");
    let mut hydros: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&hydros_path).unwrap()).unwrap();
    hydros["hydros"][0]["name"] = serde_json::json!("FURNAS");
    hydros["hydros"][0]["entry_stage_id"] = serde_json::json!(2);
    fs::write(&hydros_path, hydros.to_string()).unwrap();
    fs::create_dir_all(dir.path().join("constraints")).unwrap();
    write_parquet(
        &dir.path().join("constraints/hydro_bounds.parquet"),
        vec![
            ("hydro_id", Column::Int32(vec![0, 0])),
            ("stage_id", Column::Int32(vec![0, 2])),
            ("min_outflow_m3s", Column::Float64(vec![20.0, 30.0])),
        ],
    );

    let validate = novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    let stdout = String::from_utf8_lossy(&validate.get_output().stdout).into_owned();
    let finding = T.diagnostic(&Diagnostic::Hydro(
        HydroDiagnostic::PrefillingMinOutflowIgnored {
            ignored: vec![(EntityLabel::hydro("FURNAS", EntityId(0)), 0, 20.0)],
        },
    ));
    let warning = format!(
        "{} constraints/hydro_bounds.parquet: {finding}",
        T::WARNING_LABEL
    );
    assert_eq!(stdout.matches(&warning).count(), 1, "stdout: {stdout}");
}

#[test]
fn historical_scheme_with_a_zero_deviation_season_passes_validate_and_run() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(
        &common::case_dir("deterministic/d26-estimated-par2"),
        dir.path(),
    );
    let config_path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    config["training"]["scenario_source"] =
        serde_json::json!({ "seed": 1, "inflow": { "scheme": "historical" } });
    config["training"]["stopping_rules"] =
        serde_json::json!([{ "type": "iteration_limit", "limit": 3 }]);
    config["estimation"] = serde_json::json!({ "max_order": 0 });
    fs::write(&config_path, config.to_string()).unwrap();
    write_inflow_seasonal_stats_with_zero_deviation_at_stage_3(
        &dir.path().join("scenarios/inflow_seasonal_stats.parquet"),
    );

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    let output = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();
}

fn write_inflow_seasonal_stats_with_zero_deviation_at_stage_3(path: &Path) {
    let stage_ids: Vec<i32> = (-2..=11).collect();
    let rows = stage_ids.len();
    let std_m3s: Vec<f64> = stage_ids
        .iter()
        .map(|&stage| if stage == 3 { 0.0 } else { 50.0 })
        .collect();
    write_parquet(
        path,
        vec![
            ("hydro_id", Column::Int32(vec![0; rows])),
            ("stage_id", Column::Int32(stage_ids)),
            ("mean_m3s", Column::Float64(vec![200.0; rows])),
            ("std_m3s", Column::Float64(std_m3s)),
        ],
    );
}

#[test]
fn external_constant_inflow_column_under_an_ar_model_replays_as_recorded() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(
        &common::case_dir("deterministic/d56-external-authoritative"),
        dir.path(),
    );
    edit_json(&dir.path().join("config.json"), |config| {
        config["simulation"] = serde_json::json!({
            "enabled": true,
            "selection": { "method": "sampled", "num_scenarios": 1 }
        });
    });
    edit_json(&dir.path().join("stages.json"), |stages| {
        for stage in stages["stages"].as_array_mut().unwrap() {
            stage["state_variables"] = serde_json::json!({ "storage": true, "inflow_lags": true });
        }
    });
    let scenarios = dir.path().join("scenarios");
    write_parquet(
        &scenarios.join("external_inflow_scenarios.parquet"),
        vec![
            ("stage_id", Column::Int32(vec![0, 1])),
            ("scenario_id", Column::Int32(vec![0, 0])),
            ("hydro_id", Column::Int32(vec![1, 1])),
            ("value_m3s", Column::Float64(vec![100.0, 100.0])),
        ],
    );
    write_parquet(
        &scenarios.join("inflow_seasonal_stats.parquet"),
        vec![
            ("hydro_id", Column::Int32(vec![1, 1])),
            ("stage_id", Column::Int32(vec![0, 1])),
            ("mean_m3s", Column::Float64(vec![160.0, 160.0])),
            ("std_m3s", Column::Float64(vec![25.0, 25.0])),
        ],
    );
    write_parquet(
        &scenarios.join("inflow_ar_coefficients.parquet"),
        vec![
            ("hydro_id", Column::Int32(vec![1, 1])),
            ("stage_id", Column::Int32(vec![0, 1])),
            ("lag", Column::Int32(vec![1, 1])),
            ("coefficient", Column::Float64(vec![0.5, 0.5])),
        ],
    );

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();

    let output = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    let hydros = fs::File::open(
        output
            .path()
            .join("simulation/hydros/scenario_id=0000/data.parquet"),
    )
    .unwrap();
    let mut inflow_by_stage = Vec::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(hydros)
        .unwrap()
        .build()
        .unwrap()
    {
        let batch = batch.unwrap();
        let column = |name: &str| batch.column_by_name(name).unwrap().clone();
        let stage_ids = column("stage_id");
        let inflows = column("incremental_inflow_m3s");
        let stage_ids = stage_ids.as_any().downcast_ref::<Int32Array>().unwrap();
        let inflows = inflows.as_any().downcast_ref::<Float64Array>().unwrap();
        inflow_by_stage.extend(
            stage_ids
                .values()
                .iter()
                .copied()
                .zip(inflows.values().iter().copied()),
        );
    }
    inflow_by_stage.sort_by_key(|&(stage_id, _)| stage_id);

    assert_eq!(
        inflow_by_stage
            .iter()
            .map(|&(stage_id, _)| stage_id)
            .collect::<Vec<_>>(),
        [0, 1]
    );
    for (stage_id, inflow) in inflow_by_stage {
        assert!(
            (inflow - 100.0).abs() < 1e-9,
            "stage {stage_id} must replay the recorded 100 m3/s, got {inflow}"
        );
    }
}

enum Column {
    Int32(Vec<i32>),
    Float64(Vec<f64>),
}

fn write_parquet(path: &Path, columns: Vec<(&str, Column)>) {
    let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = columns
        .into_iter()
        .map(|(name, column)| match column {
            Column::Int32(values) => (
                Field::new(name, DataType::Int32, false),
                Arc::new(Int32Array::from(values)) as ArrayRef,
            ),
            Column::Float64(values) => (
                Field::new(name, DataType::Float64, false),
                Arc::new(Float64Array::from(values)) as ArrayRef,
            ),
        })
        .unzip();
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

#[test]
fn checkpointing_enabled_without_interval_exits_1() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let mut config: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    config["policy"] = serde_json::json!({ "checkpointing": { "enabled": true } });
    write_file(dir.path(), "config.json", &config.to_string());

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(
            "policy.checkpointing.interval_iterations",
        ));
}

/// An FPHA hydro with no `hydro_production_models.json` entry slips past the
/// IO pipeline (the Layer-4 dimensional check skips FPHA hydros when
/// `fpha_hyperplanes.parquet` is absent) and is rejected only at Phase 10 by
/// `prepare_hydro_models_from_artifacts` → `determine_source`.
fn write_fpha_hydro_without_production_models_case(dir: &TempDir) {
    make_valid_case(dir);

    let fpha_hydros_json = r#"{
        "hydros": [
            {
                "id": 1,
                "name": "UHE_FPHA",
                "operational_start_date": "2024-01-01",
                "downstream_id": null,
                "reservoir": {
                    "min_storage_hm3": 0.0,
                    "max_storage_hm3": 500.0
                },
                "outflow": {
                    "min_outflow_m3s": 0.0,
                    "max_outflow_m3s": null
                },
                "generation": {
                    "model": "fpha",
                    "min_turbined_m3s": 0.0,
                    "max_turbined_m3s": 100.0,
                    "min_generation_mw": 0.0,
                    "max_generation_mw": 300.0
                },
                "unit_groups": [
                    {
                        "id": 0,
                        "name": "UHE_FPHA",
                        "bus_id": 1,
                        "min_generation_mw": 0.0,
                        "max_generation_mw": 300.0,
                        "min_turbined_m3s": 0.0,
                        "max_turbined_m3s": 100.0
                    }
                ]
            }
        ]
    }"#;
    write_file(dir.path(), "system/hydros.json", fpha_hydros_json);
}

#[test]
fn fpha_hydro_without_production_models_json_fails_validate() {
    let dir = TempDir::new().unwrap();
    write_fpha_hydro_without_production_models_case(&dir);

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1);
}

// ── boundary reconciliation (`policy.boundary`, `--json`) ──────────────────────
//
// A minimal 2-stage, single-hydro case with a `constant_productivity`
// production model — the smallest fixture with a nonzero terminal storage
// slot, so `load_boundary_cuts`'s reconciliation has a slot to tally.

fn boundary_hydro_entry_json(hydro_id: i64) -> String {
    format!(
        r#"{{
                        "id": {hydro_id}, "name": "H", "operational_start_date": "2020-01-01",
                        "downstream_id": null,
                        "reservoir": {{ "min_storage_hm3": 0.0, "max_storage_hm3": 200.0 }},
                        "outflow": {{ "min_outflow_m3s": 0.0, "max_outflow_m3s": 50.0 }},
                        "generation": {{
                            "model": "constant_productivity",
                            "min_turbined_m3s": 0.0, "max_turbined_m3s": 50.0,
                            "min_generation_mw": 0.0, "max_generation_mw": 50.0
                        }},
                        "unit_groups": [
                            {{
                                "id": 0, "name": "H", "bus_id": 0,
                                "min_generation_mw": 0.0, "max_generation_mw": 50.0,
                                "min_turbined_m3s": 0.0, "max_turbined_m3s": 50.0
                            }}
                        ]
                    }}"#
    )
}

fn boundary_production_model_entry_json(hydro_id: i64) -> String {
    format!(
        r#"{{
                        "hydro_id": {hydro_id}, "selection_mode": "stage_ranges",
                        "stage_ranges": [
                            {{
                                "start_stage_id": 0, "end_stage_id": null,
                                "model": "constant_productivity", "productivity_mw_per_m3s": 1.0
                            }}
                        ]
                    }}"#
    )
}

/// Writes one entry per id in `hydro_ids` into `system/hydros.json`,
/// `system/hydro_production_models.json` and `boundary_conditions.json`, each
/// hydro on bus 0 with `downstream_id: null`. [`write_boundary_case`] is the
/// one-element form.
fn write_boundary_case_with_hydros(dir: &Path, hydro_ids: &[i64]) {
    write_file(
        dir,
        "config.json",
        r#"{
            "training": {
                "selection": { "method": "sampled", "forward_passes": 1 },
                "stopping_rules": [{ "type": "iteration_limit", "limit": 1 }]
            },
            "simulation": { "enabled": false },
            "modeling": { "inflow_non_negativity": { "method": "none" } }
        }"#,
    );
    write_file(
        dir,
        "stages.json",
        r#"{
            "policy_graph": { "type": "finite_horizon", "annual_discount_rate": 0.0 },
            "stages": [
                {
                    "id": 0, "start_date": "2024-01-01", "end_date": "2024-02-01",
                    "blocks": [{ "id": 0, "name": "SINGLE", "hours": 730 }], "num_openings": 1
                },
                {
                    "id": 1, "start_date": "2024-02-01", "end_date": "2024-03-01",
                    "blocks": [{ "id": 0, "name": "SINGLE", "hours": 730 }], "num_openings": 1
                }
            ]
        }"#,
    );
    let hydro_entries = hydro_ids
        .iter()
        .map(|&id| boundary_hydro_entry_json(id))
        .collect::<Vec<_>>()
        .join(",\n                    ");
    write_file(
        dir,
        "system/hydros.json",
        &format!(
            r#"{{
                "hydros": [
                    {hydro_entries}
                ]
            }}"#
        ),
    );
    let production_model_entries = hydro_ids
        .iter()
        .map(|&id| boundary_production_model_entry_json(id))
        .collect::<Vec<_>>()
        .join(",\n                    ");
    write_file(
        dir,
        "system/hydro_production_models.json",
        &format!(
            r#"{{
                "production_models": [
                    {production_model_entries}
                ]
            }}"#
        ),
    );
    write_file(
        dir,
        "system/buses.json",
        r#"{ "buses": [
            { "id": 0, "name": "B0", "operational_start_date": "2020-01-01",
              "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }] }
        ] }"#,
    );
    write_file(dir, "system/lines.json", LINES_JSON);
    write_file(dir, "system/thermals.json", THERMALS_JSON);
    let storage_entries = hydro_ids
        .iter()
        .map(|&id| format!(r#"{{ "hydro_id": {id}, "storage_hm3": 100.0 }}"#))
        .collect::<Vec<_>>()
        .join(", ");
    write_file(
        dir,
        "boundary_conditions.json",
        &format!(r#"{{ "hydros": [{storage_entries}], "thermals": [] }}"#),
    );
    write_file(
        dir,
        "penalties.json",
        r#"{
            "bus": {
                "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }],
                "excess_cost": 0.01
            },
            "line": { "exchange_cost": 0.01 },
            "hydro": {
                "spillage_cost": 0.01, "turbined_cost": 0.01, "diversion_cost": 0.01,
                "storage_violation_below_cost": 1500.0, "filling_target_violation_cost": 500.0,
                "turbined_violation_below_cost": 500.0, "outflow_violation_below_cost": 500.0,
                "outflow_violation_above_cost": 500.0, "generation_violation_below_cost": 500.0,
                "fpha_violation_cost": 15000.0,
                "evaporation_violation_cost": 500.0, "water_withdrawal_violation_cost": 500.0
            },
            "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#,
    );
}

fn write_boundary_case(dir: &Path, hydro_id: i64) {
    write_boundary_case_with_hydros(dir, &[hydro_id]);
}

/// Materializes the policy checkpoint at `dir/output/policy` that the
/// boundary tests point `policy.boundary.path` at.
fn run_case(dir: &Path) {
    novomodelo()
        .args(["run", dir.to_str().unwrap()])
        .assert()
        .success();
}

fn append_boundary_policy(dir: &Path, boundary_policy_dir: &Path) {
    let boundary_path = boundary_policy_dir.to_str().unwrap();
    let config = format!(
        r#"{{
            "training": {{
                "selection": {{ "method": "sampled", "forward_passes": 1 }},
                "stopping_rules": [{{ "type": "iteration_limit", "limit": 1 }}]
            }},
            "simulation": {{ "enabled": false }},
            "modeling": {{ "inflow_non_negativity": {{ "method": "none" }} }},
            "policy": {{ "boundary": {{ "path": "{boundary_path}" }} }}
        }}"#
    );
    write_file(dir, "config.json", &config);
}

/// [`append_boundary_policy`] with an explicit `strict` key merged in;
/// `append_boundary_policy` itself keeps writing no `strict` key at all.
fn append_boundary_policy_with_strict(dir: &Path, boundary_policy_dir: &Path, strict: bool) {
    let boundary_path = boundary_policy_dir.to_str().unwrap();
    let config = format!(
        r#"{{
            "training": {{
                "selection": {{ "method": "sampled", "forward_passes": 1 }},
                "stopping_rules": [{{ "type": "iteration_limit", "limit": 1 }}]
            }},
            "simulation": {{ "enabled": false }},
            "modeling": {{ "inflow_non_negativity": {{ "method": "none" }} }},
            "policy": {{ "boundary": {{ "path": "{boundary_path}", "strict": {strict} }} }}
        }}"#
    );
    write_file(dir, "config.json", &config);
}

/// Rewrites `config.json` to train with `policy.mode = mode` (`warm_start` or
/// `resume`) from the case's own just-produced checkpoint at the default
/// `output/policy` path.
fn append_policy_mode(dir: &Path, mode: &str) {
    let config = format!(
        r#"{{
            "training": {{
                "selection": {{ "method": "sampled", "forward_passes": 1 }},
                "stopping_rules": [{{ "type": "iteration_limit", "limit": 1 }}]
            }},
            "simulation": {{ "enabled": false }},
            "modeling": {{ "inflow_non_negativity": {{ "method": "none" }} }},
            "policy": {{ "mode": "{mode}" }}
        }}"#
    );
    write_file(dir, "config.json", &config);
}

fn append_warm_start_policy(dir: &Path) {
    append_policy_mode(dir, "warm_start");
}

fn append_resume_policy(dir: &Path) {
    append_policy_mode(dir, "resume");
}

/// Rewrites `config.json` to simulate from the case's own just-produced
/// checkpoint at the default `output/policy` path, without training.
fn append_simulation_only_policy(dir: &Path) {
    write_file(
        dir,
        "config.json",
        r#"{
            "training": {
                "enabled": false,
                "selection": { "method": "sampled", "forward_passes": 1 },
                "stopping_rules": [{ "type": "iteration_limit", "limit": 1 }]
            },
            "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 1 } },
            "modeling": { "inflow_non_negativity": { "method": "none" } }
        }"#,
    );
}

/// The text of the boundary line `novomodelo validate` prints, up to the boundary date.
fn boundary_priced_start() -> String {
    let probe = T.validate_boundary_priced("DATE", 0, 0);
    probe[..probe.find("DATE").unwrap()].to_owned()
}

/// The `(cuts, active)` counts of the boundary line `novomodelo validate` prints.
fn boundary_cut_counts(dir: &Path) -> (usize, usize) {
    let output = novomodelo()
        .args(["validate", dir.to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{stdout}");
    let start = boundary_priced_start();
    let line = stdout
        .lines()
        .find(|line| line.starts_with(&start))
        .unwrap_or_else(|| panic!("no boundary line in: {stdout}"));
    let mut counts = line
        .rsplit(|c: char| !c.is_ascii_digit())
        .filter(|count| !count.is_empty());
    let active = counts.next().unwrap();
    let cuts = counts.next().unwrap();
    (cuts.parse().unwrap(), active.parse().unwrap())
}

fn validate_json(dir: &Path) -> (std::process::Output, serde_json::Value) {
    let output = novomodelo()
        .args(["validate", dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    let value = serde_json::from_slice(&output.stdout).unwrap();
    (output, value)
}

/// A compatible boundary (the case's own just-produced checkpoint) prints the
/// selected boundary date, then the one-line reconciliation summary, and
/// exits 0, without a solve. The per-family breakdown is gated behind
/// `RUST_LOG=debug`, so it is absent from default stdout.
#[test]
fn boundary_report_summary_prints_and_exits_0() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_boundary_policy(dir.path(), &dir.path().join("output/policy"));

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let date_pos = stdout.find(&format!("{}2024-03-01", boundary_priced_start()));
    let summary_pos = stdout.find(&T.validate_boundary_reconciliation(""));
    assert!(
        date_pos.is_some() && summary_pos.is_some() && date_pos < summary_pos,
        "boundary date line must precede the reconciliation summary: {stdout}"
    );
    assert!(!stdout.contains("storage: COPY="));
}

/// A boundary policy reads the manifest and the pool priced at the study's end
/// date only, so the same policy without `states/` and `basis/` validates
/// with the same output.
#[test]
fn boundary_priced_pool_copy_without_states_validates_like_the_full_policy() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    let mut source_config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join("config.json")).unwrap()).unwrap();
    source_config["exports"] = serde_json::json!({ "states": true });
    write_file(dir.path(), "config.json", &source_config.to_string());
    run_case(dir.path());
    let policy = dir.path().join("output/policy");
    assert!(
        fs::read_dir(policy.join("states"))
            .unwrap()
            .next()
            .is_some(),
        "the source run must store trial states"
    );
    append_boundary_policy(dir.path(), &policy);
    let validate = || {
        novomodelo()
            .args(["validate", dir.path().to_str().unwrap()])
            .output()
            .unwrap()
    };

    let full = validate();
    assert!(full.status.success());
    for sub in ["states", "basis"] {
        fs::remove_dir_all(policy.join(sub)).unwrap();
    }
    let copy = validate();

    assert!(
        copy.status.success(),
        "{}",
        String::from_utf8_lossy(&copy.stdout)
    );
    assert_eq!(copy.stdout, full.stdout);
}

/// A RELATIVE `policy.boundary.path` resolves against the CASE (input) directory,
/// not the run's output directory: `"output/policy"` points at
/// `case_dir/output/policy` (the just-produced checkpoint) and validate exits 0.
#[test]
fn boundary_relative_path_resolves_against_case_dir_not_output_dir() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_boundary_policy(dir.path(), Path::new("output/policy"));

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            T.validate_boundary_reconciliation(""),
        ));
}

/// `--json` emits a single, parseable JSON object carrying the per-family
/// tallies, with no human report text interleaved on stdout.
#[test]
fn boundary_json_mode_emits_parseable_object_with_tallies() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_boundary_policy(dir.path(), &dir.path().join("output/policy"));

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["configured"], serde_json::json!(true));
    assert_eq!(value["boundary_date"], serde_json::json!("2024-03-01"));
    assert_eq!(value["report"]["storage"]["copy"], serde_json::json!(1));
    assert!(value["report"]["filled_from_storage_slots"].is_array());
    assert_eq!(
        value["report"]["transit_bucket"]["filled_from_storage"],
        serde_json::json!(0)
    );
}

/// `--json` with no `policy.boundary` configured emits the explicit
/// absent-marker object, never a crash.
#[test]
fn boundary_absent_json_marks_absent_marker() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(value["configured"], serde_json::json!(false));
    assert!(value["boundary_date"].is_null());
    assert!(value["report"].is_null());
}

/// A boundary trained on a different hydro set is a validate failure:
/// non-zero exit, naming the offending hydro.
#[test]
fn boundary_mismatched_hydro_set_exits_nonzero_and_names_hydro() {
    let target_dir = TempDir::new().unwrap();
    write_boundary_case(target_dir.path(), 0);
    run_case(target_dir.path());

    let source_dir = TempDir::new().unwrap();
    write_boundary_case(source_dir.path(), 1);
    run_case(source_dir.path());

    append_boundary_policy(target_dir.path(), &source_dir.path().join("output/policy"));

    novomodelo()
        .args(["validate", target_dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(T.validation_reason(
            &ValidationReason::PolicyLoad(PolicyLoadReason::BoundaryPlantsNotPriced {
                hydros: vec![EntityLabel::hydro("H", EntityId(0))],
            }),
        )));
}

/// A run that does not train never injects its boundary, so `validate` does not
/// reconcile it: the mismatched boundary of the test above is refused only while
/// training is enabled.
#[test]
fn boundary_is_reconciled_only_when_the_run_trains() {
    let target_dir = TempDir::new().unwrap();
    write_boundary_case(target_dir.path(), 0);
    run_case(target_dir.path());

    let source_dir = TempDir::new().unwrap();
    write_boundary_case(source_dir.path(), 1);
    run_case(source_dir.path());

    append_boundary_policy(target_dir.path(), &source_dir.path().join("output/policy"));
    novomodelo()
        .args(["validate", target_dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(T.validation_reason(
            &ValidationReason::PolicyLoad(PolicyLoadReason::BoundaryPlantsNotPriced {
                hydros: vec![EntityLabel::hydro("H", EntityId(0))],
            }),
        )));

    let config_path = target_dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    config["training"]["enabled"] = serde_json::json!(false);
    fs::write(&config_path, config.to_string()).unwrap();

    let (output, value) = validate_json(target_dir.path());
    assert!(output.status.success(), "{value}");
    assert_eq!(value["configured"], serde_json::json!(false));
    assert!(value["boundary_date"].is_null());
}

/// The same mismatched-hydro-set boundary reject under `--json` emits a
/// single parseable error object whose `kind` is the shared
/// `BoundaryReconciliationError` vocabulary.
#[test]
fn boundary_mismatched_hydro_set_json_mode_reports_boundary_reconciliation_error_kind() {
    let target_dir = TempDir::new().unwrap();
    write_boundary_case(target_dir.path(), 0);
    run_case(target_dir.path());

    let source_dir = TempDir::new().unwrap();
    write_boundary_case(source_dir.path(), 1);
    run_case(source_dir.path());

    append_boundary_policy(target_dir.path(), &source_dir.path().join("output/policy"));

    let output = novomodelo()
        .args(["validate", target_dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "expected validation failure");

    let stdout = String::from_utf8(output.stdout).unwrap();
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        value["error"]["phase"],
        serde_json::json!("BoundaryReconciliationError"),
        "kind must be the shared boundary-phase vocabulary: {value}"
    );
    assert!(
        value["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains(r#"does not price Hydro "H" (id=0);"#)),
        "expected the offending hydro named in the message, got: {value}"
    );
}

/// A SOURCE boundary that prices an extra hydro the target does not model is
/// a superset, not a mismatch: `novomodelo validate` still exits 0, and `--json`
/// reports the extra hydro's storage slot under `dropped_source_slots`.
#[test]
fn boundary_superset_source_exits_zero_and_reports_the_drop_in_json() {
    let target_dir = TempDir::new().unwrap();
    write_boundary_case(target_dir.path(), 0);
    run_case(target_dir.path());

    let source_dir = TempDir::new().unwrap();
    write_boundary_case_with_hydros(source_dir.path(), &[0, 1]);
    run_case(source_dir.path());

    append_boundary_policy(target_dir.path(), &source_dir.path().join("output/policy"));

    let output = novomodelo()
        .args(["validate", target_dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        !stdout.contains(T::WARNING_LABEL) && !stderr.contains(T::WARNING_LABEL),
        "boundary path must never warn: stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );

    let json_output = novomodelo()
        .args(["validate", target_dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(json_output.status.success());
    let json_stdout = String::from_utf8(json_output.stdout).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json_stdout).unwrap();
    let dropped = value["report"]["dropped_source_slots"].as_array().unwrap();
    assert!(
        !dropped.is_empty(),
        "dropped_source_slots must be non-empty: {json_stdout}"
    );
    assert_eq!(dropped[0]["family"], serde_json::json!("storage"));
    assert!(value["report"]["straddling_slots"].is_array());
}

/// A target case whose boundary policy is a one-hydro-larger source; the source directory is
/// returned so it outlives the validate run.
fn superset_boundary_case() -> (TempDir, TempDir) {
    let target_dir = TempDir::new().unwrap();
    write_boundary_case(target_dir.path(), 0);
    run_case(target_dir.path());

    let source_dir = TempDir::new().unwrap();
    write_boundary_case_with_hydros(source_dir.path(), &[0, 1]);
    run_case(source_dir.path());

    append_boundary_policy(target_dir.path(), &source_dir.path().join("output/policy"));
    (target_dir, source_dir)
}

/// A superset source's dropped source-study ids are printed on a line of the boundary summary,
/// which is information, not a warning: the exit code stays 0.
#[test]
fn boundary_superset_source_prints_the_dropped_source_ids_and_exits_0() {
    let (target_dir, _source_dir) = superset_boundary_case();

    let output = novomodelo()
        .args(["validate", target_dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        !stdout.contains(T::WARNING_LABEL) && !stderr.contains(T::WARNING_LABEL),
        "the dropped ids are not a warning: stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.lines().any(|line| {
            line.starts_with(&T.validate_boundary_reconciliation(""))
                && line.contains(&T.boundary_dropped_detail(&DroppedSourceDetail {
                    summary: SupersetSummary {
                        total: 1,
                        per_family: vec![(Some(StateFamily::HydroStorage), 1)],
                    },
                    groups: vec![DroppedSourceGroup {
                        family: Some(StateFamily::HydroStorage),
                        ids: vec![1],
                        span: None,
                    }],
                }))
        }),
        "stdout={stdout:?}"
    );
}

#[test]
fn payload_probe_boundary_matches_golden() {
    let (target_dir, source_dir) = superset_boundary_case();
    let target = target_dir.path().to_str().unwrap();

    let (code, stdout, stderr) = run_scrubbed(&["--color", "never", "validate", target]);
    assert_eq!(code, Some(0), "stdout={stdout:?} stderr={stderr:?}");
    for dir in [target_dir.path(), source_dir.path()] {
        assert!(
            !stdout.contains(dir.to_str().unwrap()),
            "the boundary stdout must not carry a case path: stdout={stdout:?}"
        );
    }
    assert_golden("e2e/payload-probe-boundary.stdout", &stdout);
}

/// The same superset under `policy.boundary.strict = true` is a reject:
/// `novomodelo validate` exits 1 and names the dropping family in its message.
#[test]
fn boundary_superset_source_under_strict_exits_nonzero_and_names_the_family() {
    let target_dir = TempDir::new().unwrap();
    write_boundary_case(target_dir.path(), 0);
    run_case(target_dir.path());

    let source_dir = TempDir::new().unwrap();
    write_boundary_case_with_hydros(source_dir.path(), &[0, 1]);
    run_case(source_dir.path());

    append_boundary_policy_with_strict(
        target_dir.path(),
        &source_dir.path().join("output/policy"),
        true,
    );

    let output = novomodelo()
        .args(["validate", target_dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        !stdout.contains(T::WARNING_LABEL) && !stderr.contains(T::WARNING_LABEL),
        "boundary path must never warn: stdout={stdout:?} stderr={stderr:?}"
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.contains(&T.boundary_dropped_detail(&DroppedSourceDetail {
            summary: SupersetSummary {
                total: 1,
                per_family: vec![(Some(StateFamily::HydroStorage), 1)],
            },
            groups: vec![],
        })),
        "stdout={stdout:?}"
    );
    assert!(
        stdout.contains("policy.boundary.strict"),
        "stdout={stdout:?}"
    );
}

#[test]
fn fpha_hydro_without_production_models_json_stdout_mentions_file() {
    let dir = TempDir::new().unwrap();
    write_fpha_hydro_without_production_models_case(&dir);

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains("hydro_production_models.json"));
}

// ── non-boundary scalar-parameter presence guard ───────────────────────────────

/// A non-boundary deck whose scalar-parameter table has a resolution gap (a
/// `seasonal` param with no entry for the resolved season) exits 1, honoring
/// the module contract that a clean `validate` implies a clean pre-solver `run`.
/// The `--json` kind and message are identical to `novomodelo.io.validate`'s.
#[test]
fn non_boundary_scalar_parameter_gap_is_rejected() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir("1dtoy"), dir.path());
    write_file(
        dir.path(),
        "constraints/generic_parameters.json",
        r#"{"scalar_parameters": [{"id": 1, "name": "p_gap", "kind": "seasonal", "values": [[5, 1.0]]}]}"#,
    );

    let output = novomodelo()
        .args(["validate", dir.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "gap deck must exit 1");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        value["error"]["phase"],
        serde_json::json!("GenericConstraintValidationError"),
        "kind must match novomodelo.io.validate: {value}"
    );
    assert_eq!(
        value["error"]["message"],
        serde_json::json!(
            "constraints/: configuration validation error: parameter 'p_gap': no seasonal value for season_id=0 (needed by stage 0)"
        ),
        "message must match novomodelo.io.validate byte-for-byte: {value}"
    );
}

/// The same non-boundary deck with a fully-resolved scalar parameter still
/// validates and exits 0 — the guard raises no false rejection.
#[test]
fn non_boundary_resolved_scalar_parameter_validates() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir("1dtoy"), dir.path());
    write_file(
        dir.path(),
        "constraints/generic_parameters.json",
        r#"{"scalar_parameters": [{"id": 1, "name": "p_ok", "kind": "constant", "value": 1.0}]}"#,
    );

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();
}

/// A checkpoint written by another novomodelo version is refused at warm-start
/// load, naming both versions and ending with the re-run remedy.
#[test]
fn warm_start_refuses_a_policy_written_by_another_version() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_warm_start_policy(dir.path());

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .success();

    common::restamp_policy_version(&dir.path().join("output/policy"), "0.0.1");

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(policy_mismatch(
            SOFTWARE_NAME,
            "0.0.1",
        )))
        .stderr(predicate::str::contains("re-export").not());
}

/// A checkpoint written by another program at this build's exact version is
/// refused at warm-start load, naming that program.
#[test]
fn warm_start_refuses_a_policy_written_by_other_software() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_warm_start_policy(dir.path());

    common::restamp_policy_software(&dir.path().join("output/policy"), "another-program");

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(policy_mismatch(
            "another-program",
            env!("CARGO_PKG_VERSION"),
        )));
}

/// A boundary source written by another novomodelo version is refused at run,
/// naming both versions.
#[test]
fn boundary_policy_written_by_another_version_is_refused_at_run() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    let boundary_policy_dir = dir.path().join("output/policy");
    append_boundary_policy(dir.path(), &boundary_policy_dir);

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            dir.path().join("boundary_ok").to_str().unwrap(),
        ])
        .assert()
        .success();

    common::restamp_policy_version(&boundary_policy_dir, "0.0.1");

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            dir.path().join("boundary_refused").to_str().unwrap(),
        ])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(policy_mismatch(
            SOFTWARE_NAME,
            "0.0.1",
        )));
}

/// A policy stamped by another program is refused by `novomodelo run`, and `novomodelo
/// validate` reproduces the refusal without touching the policy directory.
#[test]
fn validate_refuses_a_warm_start_policy_written_by_other_software() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_warm_start_policy(dir.path());
    common::restamp_policy_software(&dir.path().join("output/policy"), "another-program");

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(policy_mismatch(
            "another-program",
            env!("CARGO_PKG_VERSION"),
        )))
        .stderr(predicate::str::contains(T::VALIDATE_HINT));

    let before = snapshot_files(&dir.path().join("output/policy"));
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(value["error"]["phase"], "WarmStartIncompatible");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("written by another-program"),
        "got: {value}"
    );
    assert_eq!(snapshot_files(&dir.path().join("output/policy")), before);
}

/// A checkpoint written by another novomodelo version is refused by `validate` at
/// resume load, under the resume kind.
#[test]
fn validate_refuses_a_resume_policy_written_by_another_version() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_resume_policy(dir.path());
    common::restamp_policy_version(&dir.path().join("output/policy"), "0.0.1");

    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(value["error"]["phase"], "ResumeIncompatible");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("written by novomodelo 0.0.1"),
        "got: {value}"
    );
}

fn edit_json(path: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let mut value: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    edit(&mut value);
    fs::write(path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
}

/// Asserts that `validate --json` refuses the case in `dir` under the resume
/// phase with a message containing `fragment`.
fn assert_resume_refused(dir: &Path, fragment: &str) {
    let (output, value) = validate_json(dir);
    assert_eq!(output.status.code(), Some(1), "{value}");
    assert_eq!(value["error"]["phase"], "ResumeIncompatible");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains(fragment),
        "got: {value}"
    );
}

/// A `level1` resume of a checkpoint written by a run without `level1` holds no
/// trial-state history to continue from; the same resume without `level1`
/// validates.
#[test]
fn validate_rejects_a_resume_without_the_trial_state_history() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir("1dtoy"), dir.path());
    let config = dir.path().join("config.json");
    edit_json(&config, |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 1 }]);
        config["simulation"]["enabled"] = serde_json::json!(false);
    });
    run_case(dir.path());

    edit_json(&config, |config| {
        config["policy"] = serde_json::json!({ "mode": "resume" });
    });
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(0), "{value}");

    edit_json(&config, |config| {
        config["training"]["cut_selection"] =
            serde_json::json!({ "selection": { "method": "level1", "check_frequency": 1 } });
    });
    assert_resume_refused(
        dir.path(),
        "resume needs the trial-state history of training.cut_selection.selection.method = \
         level1; the checkpoint holds none",
    );
}

/// A `dynamic` simulation of every cut reads only the active cuts of a pool, so it
/// is refused over the policy of a `level1` run that deactivated cuts; the same
/// policy validates under `simulation.cut_set = active`.
#[test]
fn validate_rejects_a_dynamic_simulation_over_deactivated_cuts() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir("1dtoy"), dir.path());
    let config = dir.path().join("config.json");
    edit_json(&config, |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 4 }]);
        config["training"]["cut_selection"] =
            serde_json::json!({ "selection": { "method": "level1", "check_frequency": 1 } });
        config["simulation"]["enabled"] = serde_json::json!(false);
    });
    run_case(dir.path());

    edit_json(&config, |config| {
        config["training"]["enabled"] = serde_json::json!(false);
        config["training"]["cut_selection"] =
            serde_json::json!({ "selection": { "method": "dynamic" } });
        config["simulation"]["enabled"] = serde_json::json!(true);
        config["simulation"]["selection"] =
            serde_json::json!({ "method": "sampled", "num_scenarios": 1 });
        config["simulation"]["cut_set"] = serde_json::json!("active");
    });
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(0), "{value}");

    edit_json(&config, |config| {
        config["simulation"]["cut_set"] = serde_json::json!("all");
    });
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(1), "{value}");
    assert_eq!(value["error"]["phase"], "SimulationPolicyIncompatible");
    let message = value["error"]["message"].as_str().unwrap();
    for fragment in [
        "training.cut_selection.selection.method = dynamic cannot simulate \
         simulation.cut_set = all over this policy: pool",
        "a dynamic lazy solve reads only the active cuts; set simulation.cut_set = active or \
         use the level1 method",
    ] {
        assert!(message.contains(fragment), "got: {value}");
    }
}

/// A `dynamic` simulation of every cut reads only the active cuts of the terminal
/// pool, so it is refused over the `policy.boundary` rows of a `level1` run that
/// deactivated one; the same boundary validates under `simulation.cut_set = active`,
/// and under `policy.boundary.cut_set = all`, which activates every boundary row.
#[test]
fn validate_rejects_a_dynamic_simulation_over_deactivated_boundary_cuts() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir("1dtoy"), dir.path());
    let config = dir.path().join("config.json");
    edit_json(&config, |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 4 }]);
        config["training"]["cut_selection"] =
            serde_json::json!({ "selection": { "method": "level1", "check_frequency": 1 } });
        config["simulation"]["enabled"] = serde_json::json!(false);
    });
    run_case(dir.path());

    edit_json(&dir.path().join("stages.json"), |stages| {
        stages["stages"].as_array_mut().unwrap().truncate(2);
    });
    edit_json(&config, |config| {
        config["training"]["cut_selection"] =
            serde_json::json!({ "selection": { "method": "dynamic" } });
        config["simulation"]["enabled"] = serde_json::json!(true);
        config["simulation"]["selection"] =
            serde_json::json!({ "method": "sampled", "num_scenarios": 1 });
        config["simulation"]["cut_set"] = serde_json::json!("active");
        config["policy"] = serde_json::json!({ "boundary": { "path": "output/policy" } });
    });
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(0), "{value}");
    let (cuts, active) = boundary_cut_counts(dir.path());
    assert!(active < cuts, "power: a boundary row must be inactive");

    edit_json(&config, |config| {
        config["simulation"]["cut_set"] = serde_json::json!("all");
    });
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(1), "{value}");
    assert_eq!(value["error"]["phase"], "BoundaryReconciliationError");
    let message = value["error"]["message"].as_str().unwrap();
    for fragment in [
        "training.cut_selection.selection.method = dynamic cannot simulate \
         simulation.cut_set = all over this policy: the policy.boundary pool holds",
        "a dynamic lazy solve reads only the active cuts; set simulation.cut_set = active or \
         use the level1 method",
    ] {
        assert!(message.contains(fragment), "got: {value}");
    }

    edit_json(&config, |config| {
        config["policy"]["boundary"]["cut_set"] = serde_json::json!("all");
    });
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(0), "{value}");
    assert_eq!(boundary_cut_counts(dir.path()), (cuts, cuts));
}

/// A run that fails in-band writes its policy to `policy.partial`, whose bases
/// are not whole: a resume from it is refused, while a resume from the whole
/// checkpoint beside it validates.
#[test]
fn validate_rejects_a_resume_from_a_partial_policy() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(
        &common::case_dir("deterministic/d13-generic-constraint"),
        dir.path(),
    );
    let healthy = TempDir::new().unwrap();
    copy_dir_recursive(dir.path(), healthy.path());
    let config = dir.path().join("config.json");
    edit_json(&config, |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 1 }]);
    });
    run_case(dir.path());

    edit_json(&config, |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 2 }]);
        config["policy"] = serde_json::json!({ "mode": "resume" });
    });
    make_training_lp_infeasible(dir.path());
    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(3);
    assert!(
        dir.path()
            .join("output/policy.partial/manifest.bin")
            .is_file()
    );
    for file in [
        "system/thermals.json",
        "constraints/generic_constraints.json",
    ] {
        fs::copy(healthy.path().join(file), dir.path().join(file)).unwrap();
    }
    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(0), "{value}");

    edit_json(&config, |config| {
        config["policy"]["path"] = serde_json::json!("policy.partial");
    });
    assert_resume_refused(
        dir.path(),
        "resume needs a whole checkpoint; the checkpoint's per-scenario bases are not whole \
         (it was written when a run failed); resume from the last whole checkpoint or continue \
         with policy.mode = warm_start",
    );
}

/// With the generic constraint's slack disabled and a thermal minimum of 20 MW,
/// every stage-0 training solve of the d13 deck is infeasible.
fn make_training_lp_infeasible(case: &Path) {
    edit_json(
        &case.join("constraints/generic_constraints.json"),
        |constraints| {
            constraints["constraints"][0]["slack"] = serde_json::json!({ "enabled": false });
        },
    );
    edit_json(&case.join("system/thermals.json"), |thermals| {
        thermals["thermals"][0]["generation"]["min_mw"] = serde_json::json!(20.0);
    });
}

/// A simulation-only load has its own kind, apart from a warm start.
#[test]
fn validate_refuses_a_simulation_only_policy_under_the_simulation_kind() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_simulation_only_policy(dir.path());
    common::restamp_policy_version(&dir.path().join("output/policy"), "0.0.1");

    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(value["error"]["phase"], "SimulationPolicyIncompatible");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("written by novomodelo 0.0.1"),
        "got: {value}"
    );
}

#[test]
fn validate_refuses_a_missing_policy_directory_without_creating_it() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    append_warm_start_policy(dir.path());

    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(value["error"]["phase"], "WarmStartIncompatible");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Policy directory not found"),
        "got: {value}"
    );
    assert!(!dir.path().join("output").exists());
}

/// A policy file the process cannot open is an OS failure, not a refusal of the
/// case: exit 2 under the `IoError` phase.
#[cfg(unix)]
#[test]
fn validate_reports_an_unreadable_policy_manifest_as_an_io_error() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());
    append_warm_start_policy(dir.path());
    let manifest = dir.path().join("output/policy/manifest.bin");
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o000)).unwrap();
    if fs::read(&manifest).is_ok() {
        return;
    }

    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(value["error"]["phase"], "IoError");
}

#[test]
fn validate_json_has_no_policy_load_without_a_configured_policy() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(0));
    assert!(!value.as_object().unwrap().contains_key("policy_load"));
}

/// An accepted warm-start or resume policy reports its mode and no unused bases.
#[test]
fn validate_json_reports_the_accepted_policy_load_mode() {
    let dir = TempDir::new().unwrap();
    write_boundary_case(dir.path(), 0);
    run_case(dir.path());

    for mode in ["warm_start", "resume"] {
        append_policy_mode(dir.path(), mode);
        let (output, value) = validate_json(dir.path());
        assert_eq!(output.status.code(), Some(0), "{mode}: {value}");
        assert_eq!(
            value["policy_load"],
            serde_json::json!({ "mode": mode, "unused_stored_bases": 0 }),
            "{mode}"
        );
    }
}

/// A study that supplies its opening tree from a file validates although its
/// `historical_residuals` stages have no inflow history to build a library from.
#[test]
fn validate_accepts_a_supplied_opening_tree_with_historical_residuals_stages() {
    let case = TempDir::new().unwrap();
    write_supplied_opening_tree_case(case.path());

    novomodelo()
        .args(["validate", case.path().to_str().unwrap()])
        .assert()
        .success()
        .stdout(predicate::str::contains("historical windows").not())
        .stdout(predicate::str::contains("V2.").not())
        .stderr(predicate::str::contains("historical windows").not())
        .stderr(predicate::str::contains("V2.").not());
}

/// `novomodelo validate --output <DIR>` checks the policy `novomodelo run --output <DIR>`
/// loads, where the default `<CASE_DIR>/output/` holds none.
#[test]
fn validate_output_flag_checks_the_policy_run_loads_from_that_directory() {
    let dir = TempDir::new().unwrap();
    let case = dir.path().to_str().unwrap();
    let custom = dir.path().join("custom");
    write_boundary_case(dir.path(), 0);
    novomodelo()
        .args(["run", case, "--output", custom.to_str().unwrap()])
        .assert()
        .success();
    append_warm_start_policy(dir.path());
    common::restamp_policy_software(&custom.join("policy"), "another-program");

    novomodelo()
        .args(["run", case, "--output", custom.to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(policy_mismatch(
            "another-program",
            env!("CARGO_PKG_VERSION"),
        )));

    let output = novomodelo()
        .args([
            "validate",
            case,
            "--output",
            custom.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(value["error"]["phase"], "WarmStartIncompatible");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("written by another-program"),
        "got: {value}"
    );

    let (output, value) = validate_json(dir.path());
    assert_eq!(output.status.code(), Some(1));
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Policy directory not found"),
        "got: {value}"
    );
}

/// Validate reads `--output` and never creates it, whether or not a policy load
/// is configured.
#[test]
fn validate_output_flag_never_creates_the_directory() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    let absent = dir.path().join("absent");

    novomodelo()
        .args([
            "validate",
            dir.path().to_str().unwrap(),
            "--output",
            absent.to_str().unwrap(),
        ])
        .assert()
        .success();
    assert!(!absent.exists());

    append_warm_start_policy(dir.path());
    novomodelo()
        .args([
            "validate",
            dir.path().to_str().unwrap(),
            "--output",
            absent.to_str().unwrap(),
        ])
        .assert()
        .failure()
        .code(1)
        .stdout(predicate::str::contains(T.policy_load_error(
            &FullFcfLoadError::MissingPolicyDirectory {
                kind: FullFcfLoadKind::WarmStart,
                path: absent.join("./policy"),
            },
        )));
    assert!(!absent.exists());
}

/// A relative `--output` resolves against the working directory in `validate`,
/// exactly as in `run`.
#[test]
fn validate_output_relative_path_resolves_against_the_working_directory() {
    let case = TempDir::new().unwrap();
    let cwd = TempDir::new().unwrap();
    let case_arg = case.path().to_str().unwrap();
    write_boundary_case(case.path(), 0);
    novomodelo()
        .current_dir(cwd.path())
        .args(["run", case_arg, "--output", "rel_out"])
        .assert()
        .success();
    append_warm_start_policy(case.path());
    common::restamp_policy_software(&cwd.path().join("rel_out/policy"), "another-program");

    let output = novomodelo()
        .current_dir(cwd.path())
        .args(["validate", case_arg, "--output", "rel_out", "--json"])
        .output()
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("written by another-program"),
        "got: {value}"
    );
}

#[test]
fn validate_help_lists_the_output_flag() {
    novomodelo()
        .args(["validate", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--output"))
        .stdout(predicate::str::contains("<DIR>"));
}

const LEGACY_BOUNDARY_FILE_SET_WARNING: &str = "'boundary_conditions.json' replaces them";

fn deprecation_lines(output: &std::process::Output, warning: &str) -> Vec<String> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .chain(String::from_utf8_lossy(&output.stderr).lines())
        .filter(|line| line.contains(warning))
        .map(str::to_owned)
        .collect()
}

#[test]
fn validate_warns_once_on_arc_deck_without_post_study_file() {
    const DECK: &str = "deterministic/d44-travel-time-substage";
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&common::case_dir(DECK), dir.path());
    materialize_twin(
        Generation::PostStudyStagesKey,
        &format!("examples/{DECK}"),
        dir.path(),
    )
    .unwrap();

    let output = novomodelo()
        .env_remove("RUST_LOG")
        .args(["validate", dir.path().to_str().unwrap()])
        .output()
        .unwrap();

    assert!(output.status.success(), "{output:?}");
    let padded_water_calendar_warning = T.diagnostic(&Diagnostic::PostStudyFormat(
        PostStudyFormatDiagnostic::TravelTimeArcWithoutWaterCalendar,
    ));
    let lines = deprecation_lines(&output, &padded_water_calendar_warning);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("post_study_water_stages"), "{lines:?}");
    let file_set_warning = T.diagnostic(&Diagnostic::Structural(
        StructuralDiagnostic::LegacyBoundaryFileSet { post_study: false },
    ));
    let file_set_lines = deprecation_lines(&output, &file_set_warning);
    assert_eq!(file_set_lines.len(), 1, "{file_set_lines:?}");
}

const LEGACY_ONLY_DECKS: &[&str] = &["crates/novomodelo-sddp/tests/fixtures/travel_time_arc"];

const DECKS_OUTSIDE_THE_COMMITTED_SWEEP: &[&str] = &[
    "crates/novomodelo-sddp/tests/unswept_fixtures/dual_calendar_boundary",
    "tests/slurm/1dtoy-fan",
];

fn legacy_boundary_file_set_warnings(deck: &Path) -> usize {
    let (_system, report) = novomodelo_io::validate_case(deck).unwrap();
    report
        .warnings
        .iter()
        .filter(|warning| warning.message.contains(LEGACY_BOUNDARY_FILE_SET_WARNING))
        .count()
}

#[test]
fn only_the_legacy_only_deck_warns_on_its_boundary_file_set() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");

    let mut keys: Vec<String> = committed_decks().into_iter().map(|deck| deck.key).collect();
    keys.extend(
        DECKS_OUTSIDE_THE_COMMITTED_SWEEP
            .iter()
            .map(|key| (*key).to_owned()),
    );
    let warned: Vec<&str> = keys
        .iter()
        .filter(|key| legacy_boundary_file_set_warnings(&root.join(key)) > 0)
        .map(String::as_str)
        .collect();
    assert_eq!(warned, LEGACY_ONLY_DECKS);

    let mut covered = 0;
    for key in deck_keys(Generation::InitialConditions) {
        let twin = TempDir::new().unwrap();
        copy_dir_recursive(&root.join(&key), twin.path());
        materialize_twin(Generation::InitialConditions, &key, twin.path()).unwrap();
        assert_eq!(legacy_boundary_file_set_warnings(twin.path()), 1, "{key}");
        covered += 1;
    }
    let overlay_dirs = fs::read_dir(root.join(
        "crates/novomodelo-sddp/tests/unswept_fixtures/unmigrated_inputs/initial_conditions",
    ))
    .unwrap()
    .filter(|entry| entry.as_ref().unwrap().path().is_dir())
    .count();
    assert!(covered > 0, "no deck has an initial_conditions overlay");
    assert_eq!(covered, overlay_dirs);
}

#[test]
fn validate_accepts_weeks_naming_their_month_across_two_years() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);

    let seasons: Vec<_> = (1..=12_u32)
        .map(|month| {
            serde_json::json!({
                "id": month - 1,
                "month_start": month,
                "label": format!("Month{month}"),
            })
        })
        .collect();
    let date = |year, month, day| chrono::NaiveDate::from_ymd_opt(year, month, day).unwrap();
    let mut specs = vec![
        (date(2026, 5, 30), date(2026, 6, 6), 5),
        (date(2026, 6, 6), date(2026, 6, 13), 5),
        (date(2026, 6, 13), date(2026, 6, 20), 5),
        (date(2026, 6, 20), date(2026, 6, 27), 5),
        (date(2026, 6, 27), date(2026, 7, 4), 5),
        (date(2026, 7, 4), date(2026, 8, 1), 6),
    ];
    for (year, month) in (2026..=2027).flat_map(|y| (1..=12_u32).map(move |m| (y, m))) {
        if ((2026, 8)..=(2027, 11)).contains(&(year, month)) {
            let start = date(year, month, 1);
            let end = start.checked_add_months(chrono::Months::new(1)).unwrap();
            specs.push((start, end, month - 1));
        }
    }
    assert_eq!(specs.len(), 22);
    let stages: Vec<_> = specs
        .iter()
        .enumerate()
        .map(|(id, &(start, end, season_id))| {
            serde_json::json!({
                "id": id,
                "start_date": start.to_string(),
                "end_date": end.to_string(),
                "season_id": season_id,
                "blocks": [{ "id": 0, "name": "FLAT", "hours": (end - start).num_days() * 24 }],
                "num_openings": 50,
            })
        })
        .collect();
    let stages_json = serde_json::json!({
        "season_definitions": { "cycle_type": "monthly", "seasons": seasons },
        "policy_graph": {
            "type": "finite_horizon",
            "annual_discount_rate": 0.06,
            "transitions": []
        },
        "stages": stages,
    });
    write_file(dir.path(), "stages.json", &stages_json.to_string());

    novomodelo()
        .args(["validate", dir.path().to_str().unwrap()])
        .assert()
        .success();
}
