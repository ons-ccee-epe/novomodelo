//! Integration tests for the `novomodelo run` subcommand: fixtures are built
//! programmatically in temp dirs or point at committed example cases.
//! Shared harness helpers live in `common`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use arrow::array::{
    Array, BooleanArray, Date32Array, Float64Array, Int32Array, Int64Array, StringArray,
};
use arrow::record_batch::RecordBatch;
use assert_cmd::prelude::*;
use novomodelo_io::scenarios::parse_inflow_annual_component;
use novomodelo_io::{
    ENTITY_SLOT_DATE_SENTINEL, EntitySlot, OutputError, OwnedPolicyCutRecord, PolicyCutRecord,
    SOFTWARE_NAME, StageCutsPayload, StageCutsReadResult, StateFamily, decode_slot_date,
    deserialize_stage_cuts, serialize_stage_cuts,
};
use novomodelo_sddp::SddpError;
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};
use novomodelo_sddp::test_support::unmigrated_inputs::{Generation, deck_keys, materialize_twin};
use novomodelo_sddp::validation_reason::PolicyLoadWarning;
use novomodelo_stochastic::{HistoricalLibraryReason, InsufficientDataReason, StochasticError};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use predicates::prelude::*;
use tempfile::TempDir;

mod common;
use common::golden::{
    Class, Rule, assert_golden, collapse_progress, erase, erase_count, normalize,
};
use common::i18n::{
    Active as T, CommandText, ErrorText, NumberText, PayloadText, ProgressText, SummaryText,
};
use common::{
    case_dir, copy_dir_recursive, make_valid_case, novomodelo, restamp_policy_version,
    snapshot_files, write_file, write_supplied_correlation_case, write_supplied_opening_tree_case,
};

#[path = "cli_run/forward_pass_export.rs"]
mod forward_pass_export;
#[cfg(feature = "mpi")]
#[path = "cli_run/mpi_exports.rs"]
mod mpi_exports;
#[path = "cli_run/scenario_constraint_case.rs"]
mod scenario_constraint_case;
#[path = "cli_run/statistics.rs"]
mod statistics;

#[test]
fn valid_case_exits_0() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();
}

#[test]
fn valid_case_creates_training_metadata() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    assert!(out.path().join("training/metadata.json").is_file());
}

#[test]
fn valid_case_creates_convergence_parquet() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    assert!(out.path().join("training/convergence.parquet").is_file());
}

#[test]
fn disabled_simulation_does_not_produce_manifest() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    assert!(!out.path().join("simulation/metadata.json").exists());
}

#[test]
fn custom_output_dir_receives_training_artifacts() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let custom_out = TempDir::new().unwrap();
    assert_ne!(dir.path(), custom_out.path());

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            custom_out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    assert!(custom_out.path().join("training/metadata.json").is_file());
    assert!(!dir.path().join("output").exists());
}

#[test]
fn case_without_lines_and_thermals_files_exits_0() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    fs::remove_file(dir.path().join("system/lines.json")).unwrap();
    fs::remove_file(dir.path().join("system/thermals.json")).unwrap();
    let out = TempDir::new().unwrap();

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    assert!(out.path().join("training/metadata.json").is_file());
}

#[test]
fn one_d_toy_without_thermals_file_runs_as_hydro_only_study() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), dir.path());
    fs::remove_file(dir.path().join("system/thermals.json")).unwrap();
    fs::remove_file(dir.path().join("system/lines.json")).unwrap();
    let out = TempDir::new().unwrap();

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    assert!(out.path().join("training/metadata.json").is_file());
}

#[test]
fn missing_required_file_exits_1() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();

    novomodelo()
        .args(["run", dir.path().to_str().unwrap(), "--quiet"])
        .assert()
        .failure()
        .code(1);
}

#[test]
fn missing_required_file_stderr_contains_validation_error() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(T::ERROR_LABEL));
}

/// On the `run` path the "run `novomodelo validate`" hint is non-circular and
/// actionable, so it is kept on stderr — unlike the `validate` path, which
/// suppresses it. Removing it here breaks the run-path UX contract.
#[test]
fn missing_required_file_stderr_contains_report_and_hint() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    fs::remove_file(dir.path().join("system/buses.json")).unwrap();

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains("buses.json"))
        .stderr(predicate::str::contains(T::VALIDATE_HINT));
}

#[test]
fn nonexistent_path_exits_2() {
    novomodelo()
        .args(["run", "/nonexistent/path/that/does/not/exist", "--quiet"])
        .assert()
        .failure()
        .code(2);
}

#[test]
fn nonexistent_path_stderr_contains_io_error() {
    novomodelo()
        .args(["run", "/nonexistent/path/that/does/not/exist"])
        .assert()
        .failure()
        .code(2)
        .stderr(predicate::str::contains(T.io_error(
            "/nonexistent/path/that/does/not/exist",
            T::CASE_DIR_DOES_NOT_EXIST,
        )));
}

#[test]
fn test_run_quiet_suppresses_banner_and_summary() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("NOVOMODELO v").not())
        .stdout(predicate::str::contains(T::TRAINING_COMPLETE_PREFIX).not());
}

#[test]
fn informational_output_goes_to_stdout_not_stderr() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("NOVOMODELO v"))
        .stdout(predicate::str::contains(T::TRAINING_COMPLETE_PREFIX))
        .stderr(predicate::str::contains("NOVOMODELO v").not())
        .stderr(predicate::str::contains(T::TRAINING_COMPLETE_PREFIX).not());
}

const CONFIG_STOCHASTIC_PAR_A_JSON: &str = r#"{
    "training": {
        "selection": { "method": "sampled", "forward_passes": 1 },
        "stopping_rules": [
            { "type": "iteration_limit", "limit": 2 }
        ],
        "scenario_source": { "inflow": { "scheme": "in_sample" }, "seed": 42 }
    },
    "exports": { "stochastic": true },
    "estimation": { "order_selection": "pacf_annual" }
}"#;

/// On a case with no hydros the annual-component file is still written, with zero
/// data rows but a valid Arrow schema.
#[test]
fn cli_run_writes_inflow_annual_component_when_par_a_active() {
    let dir = TempDir::new().unwrap();
    make_valid_case(
        dir.path(),
        Some(CONFIG_STOCHASTIC_PAR_A_JSON),
        None,
        None,
        None,
    );

    let out = TempDir::new().unwrap();

    novomodelo()
        .args([
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    let parquet_path = out
        .path()
        .join("stochastic/inflow_annual_component.parquet");
    assert!(
        parquet_path.is_file(),
        "stochastic/inflow_annual_component.parquet must exist"
    );

    let rows = parse_inflow_annual_component(&parquet_path).unwrap();
    assert_eq!(
        rows.len(),
        0,
        "expected zero annual component rows for a case with no hydros"
    );
}

// ── Anticipated thermal columns (K=1) ─────────────────────────────────────────

const CONFIG_ANTICIPATED_JSON: &str = r#"{
    "training": {
        "selection": { "method": "sampled", "forward_passes": 1 },
        "stopping_rules": [
            { "type": "iteration_limit", "limit": 2 }
        ],
        "scenario_source": { "inflow": { "scheme": "in_sample" }, "seed": 42 }
    },
    "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 1 } }
}"#;

/// Anticipated thermal id=2 has `lead_stages=1`, so its commitment windows
/// must tile exactly one leading delivery stage — the prior commitment before
/// the study start, covering stage 0's `[2024-01-01, 2024-02-01)` span.
const INITIAL_CONDITIONS_ANTICIPATED_JSON: &str = r#"{
    "storage": [],
    "filling_storage": [],
    "past_anticipated_commitments": [
        { "thermal_id": 2, "start_date": "2024-01-01", "end_date": "2024-02-01", "value_mw": 0.0 }
    ]
}"#;

/// Two thermals: id=1 regular, id=2 anticipated with `lead_stages=1`.
/// IDs are ascending (declaration-order invariance rule: anticipated id > regular id).
const THERMALS_ANTICIPATED_JSON: &str = r#"{
    "thermals": [
        {
            "id": 1,
            "name": "REGULAR",
            "operational_start_date": "2024-01-01",
            "bus_id": 1,
            "cost_per_mwh": 30.0,
            "generation": { "min_mw": 0.0, "max_mw": 200.0 }
        },
        {
            "id": 2,
            "name": "ANTICIPATED",
            "operational_start_date": "2024-01-01",
            "bus_id": 1,
            "cost_per_mwh": 25.0,
            "generation": { "min_mw": 0.0, "max_mw": 100.0 },
            "anticipated_config": { "lead_stages": 1 }
        }
    ]
}"#;

struct ThermalRows {
    stage_ids: Vec<i32>,
    block_ids: Vec<Option<i32>>,
    thermal_ids: Vec<i32>,
    is_anticipated: Vec<bool>,
    anticipated_committed_mw: Vec<Option<f64>>,
    anticipated_decision_mw: Vec<Option<f64>>,
}

fn read_thermals_parquet(path: &Path) -> ThermalRows {
    let file = fs::File::open(path)
        .unwrap_or_else(|e| panic!("failed to open thermals parquet at {}: {e}", path.display()));

    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("failed to build ParquetRecordBatchReaderBuilder");
    let reader = builder.build().expect("failed to build reader");

    let mut stage_ids: Vec<i32> = Vec::new();
    let mut block_ids: Vec<Option<i32>> = Vec::new();
    let mut thermal_ids: Vec<i32> = Vec::new();
    let mut is_anticipated: Vec<bool> = Vec::new();
    let mut anticipated_committed_mw: Vec<Option<f64>> = Vec::new();
    let mut anticipated_decision_mw: Vec<Option<f64>> = Vec::new();

    for batch_result in reader {
        let batch = batch_result.expect("failed to read record batch");
        let schema = batch.schema();

        let stage_col_idx = schema
            .index_of("stage_id")
            .expect("thermals schema must have stage_id column");
        let block_col_idx = schema
            .index_of("block_id")
            .expect("thermals schema must have block_id column");
        let thermal_col_idx = schema
            .index_of("thermal_id")
            .expect("thermals schema must have thermal_id column");
        let is_ant_col_idx = schema
            .index_of("is_anticipated")
            .expect("thermals schema must have is_anticipated column");
        let committed_col_idx = schema
            .index_of("anticipated_committed_mw")
            .expect("thermals schema must have anticipated_committed_mw column");
        let decision_col_idx = schema
            .index_of("anticipated_decision_mw")
            .expect("thermals schema must have anticipated_decision_mw column");

        let stage_col = batch
            .column(stage_col_idx)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("stage_id must be Int32Array");
        let block_col = batch
            .column(block_col_idx)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("block_id must be Int32Array");
        let thermal_col = batch
            .column(thermal_col_idx)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("thermal_id must be Int32Array");
        let is_ant_col = batch
            .column(is_ant_col_idx)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("is_anticipated must be BooleanArray");
        let committed_col = batch
            .column(committed_col_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("anticipated_committed_mw must be Float64Array");
        let decision_col = batch
            .column(decision_col_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("anticipated_decision_mw must be Float64Array");

        for i in 0..batch.num_rows() {
            stage_ids.push(stage_col.value(i));
            block_ids.push((!block_col.is_null(i)).then(|| block_col.value(i)));
            thermal_ids.push(thermal_col.value(i));
            is_anticipated.push(is_ant_col.value(i));
            anticipated_committed_mw.push(if committed_col.is_null(i) {
                None
            } else {
                Some(committed_col.value(i))
            });
            anticipated_decision_mw.push(if decision_col.is_null(i) {
                None
            } else {
                Some(decision_col.value(i))
            });
        }
    }

    ThermalRows {
        stage_ids,
        block_ids,
        thermal_ids,
        is_anticipated,
        anticipated_committed_mw,
        anticipated_decision_mw,
    }
}

/// The rows that hold the stage values of a plant in a stage: its rows with a null `block_id`.
///
/// # Panics
///
/// Panics when the plant has no such row in the stage.
fn stage_value_rows(rows: &ThermalRows, thermal_id: i32, stage: i32) -> Vec<usize> {
    let stage_rows: Vec<usize> = (0..rows.thermal_ids.len())
        .filter(|&i| {
            rows.thermal_ids[i] == thermal_id
                && rows.stage_ids[i] == stage
                && rows.block_ids[i].is_none()
        })
        .collect();
    assert!(
        !stage_rows.is_empty(),
        "thermal {thermal_id} has no stage row at stage {stage}"
    );
    stage_rows
}

/// End-to-end run with anticipated thermals on a 2-stage fixture (one regular,
/// one anticipated thermal with `lead_stages=1`).
#[test]
#[allow(clippy::too_many_lines)]
fn cli_run_populates_anticipated_thermal_columns() {
    let regular_id: i32 = 1;
    let anticipated_id: i32 = 2;
    assert!(
        regular_id < anticipated_id,
        "regular_id ({regular_id}) must be less than anticipated_id ({anticipated_id})"
    );

    let tmp = TempDir::new().expect("create tempdir");
    let case = tmp.path().join("case");
    let output = tmp.path().join("output");
    fs::create_dir_all(&case).expect("create case dir");

    make_valid_case(
        &case,
        Some(CONFIG_ANTICIPATED_JSON),
        None,
        Some(INITIAL_CONDITIONS_ANTICIPATED_JSON),
        Some(THERMALS_ANTICIPATED_JSON),
    );

    novomodelo()
        .args([
            "run",
            case.to_str().expect("case path is valid UTF-8"),
            "--output",
            output.to_str().expect("output path is valid UTF-8"),
            "--threads",
            "1",
        ])
        .assert()
        .success();

    // One parquet per scenario; num_scenarios=1 gives the single scenario_id=0000 file.
    let parquet_path = output.join("simulation/thermals/scenario_id=0000/data.parquet");
    assert!(
        parquet_path.exists(),
        "simulation/thermals/scenario_id=0000/data.parquet must exist at {}",
        parquet_path.display()
    );

    let rows = read_thermals_parquet(&parquet_path);

    assert!(
        !rows.stage_ids.is_empty(),
        "thermals.parquet must contain at least one row"
    );

    for (row_idx, &tid) in rows.thermal_ids.iter().enumerate() {
        if tid != regular_id {
            continue;
        }
        let stage = rows.stage_ids[row_idx];
        assert!(
            !rows.is_anticipated[row_idx],
            "row {row_idx}: regular thermal (id={regular_id}, stage={stage}) must have \
             is_anticipated=false"
        );
        assert!(
            rows.anticipated_decision_mw[row_idx].is_none(),
            "row {row_idx}: regular thermal (id={regular_id}, stage={stage}) must have \
             anticipated_decision_mw=null"
        );
        assert!(
            rows.anticipated_committed_mw[row_idx].is_none(),
            "row {row_idx}: regular thermal (id={regular_id}, stage={stage}) must have \
             anticipated_committed_mw=null"
        );
    }

    let regular_row_count = rows
        .thermal_ids
        .iter()
        .filter(|&&id| id == regular_id)
        .count();
    assert!(
        regular_row_count > 0,
        "no rows found for regular thermal id={regular_id} in thermals.parquet"
    );

    for (row_idx, &tid) in rows.thermal_ids.iter().enumerate() {
        if tid != anticipated_id {
            continue;
        }
        let stage = rows.stage_ids[row_idx];
        assert!(
            rows.is_anticipated[row_idx],
            "row {row_idx}: anticipated thermal (id={anticipated_id}, stage={stage}) must have \
             is_anticipated=true"
        );
    }

    let anticipated_row_count = rows
        .thermal_ids
        .iter()
        .filter(|&&id| id == anticipated_id)
        .count();
    assert!(
        anticipated_row_count > 0,
        "no rows found for anticipated thermal id={anticipated_id} in thermals.parquet"
    );

    let stage_0_ant_rows = stage_value_rows(&rows, anticipated_id, 0);

    for &row_idx in &stage_0_ant_rows {
        let decision = rows.anticipated_decision_mw[row_idx];
        assert!(
            decision.is_some(),
            "row {row_idx}: anticipated thermal at stage 0 must have non-null \
             anticipated_decision_mw"
        );
        let v = decision.unwrap();
        assert!(
            v >= 0.0 && v.is_finite(),
            "row {row_idx}: anticipated_decision_mw at stage 0 must be >= 0.0 and finite, \
             got {v}"
        );
        let committed = rows.anticipated_committed_mw[row_idx];
        assert!(
            committed.is_some(),
            "row {row_idx}: anticipated thermal at stage 0 under always-active fishing \
             must have non-null anticipated_committed_mw (reads slot 0)"
        );
        let c = committed.unwrap();
        assert!(
            c >= 0.0 && c.is_finite(),
            "row {row_idx}: anticipated_committed_mw at stage 0 must be >= 0.0 and finite, got {c}"
        );
    }

    let stage_1_ant_rows = stage_value_rows(&rows, anticipated_id, 1);

    for &row_idx in &stage_1_ant_rows {
        let committed = rows.anticipated_committed_mw[row_idx];
        assert!(
            committed.is_some(),
            "row {row_idx}: anticipated thermal at stage 1 must have non-null \
             anticipated_committed_mw (matured delivery for K=1)"
        );
        let v = committed.unwrap();
        assert!(
            v.is_finite() && (0.0..=100.0).contains(&v),
            "row {row_idx}: anticipated_committed_mw at stage 1 must be finite and in \
             [0.0, 100.0] (the plant's generation envelope), got {v}"
        );
    }

    // Ring-buffer transport invariant: the stage-0 decision must equal the
    // stage-1 committed value (single plant/scenario/block — no aggregation).
    // Guards the simulation-shift contract (pipeline must shift the ring buffer).
    assert_eq!(
        stage_0_ant_rows.len(),
        stage_1_ant_rows.len(),
        "stage-0 anticipated rows must pair 1:1 with stage-1 rows in a single-scenario, \
         single-block fixture"
    );
    for (&stage_0_idx, &stage_1_idx) in stage_0_ant_rows.iter().zip(&stage_1_ant_rows) {
        let decision = rows.anticipated_decision_mw[stage_0_idx]
            .expect("stage-0 decision must be Some (asserted above)");
        let committed = rows.anticipated_committed_mw[stage_1_idx]
            .expect("stage-1 committed must be Some (asserted above)");
        // IEEE 754 +0.0/-0.0 are equivalent and either may surface from solver
        // vertex selection at an inactive slot; treat equal at zero, else require
        // bit equality.
        let zero_equiv =
            decision == 0.0 && committed == 0.0 && decision.is_finite() && committed.is_finite();
        assert!(
            zero_equiv || decision.to_bits() == committed.to_bits(),
            "ring-buffer transport: stage-0 decision {decision} must equal stage-1 \
             committed {committed} bit-for-bit (the simulation-shift contract)"
        );
    }
}

// ── Anticipated thermal columns (K=2) ─────────────────────────────────────────

/// 3-stage finite horizon. Anticipated thermal with `lead_stages=2` places
/// a decision at stage 0 that matures at stage 2; at stage 1 (horizon boundary:
/// t + `K_i` = 1 + 2 = 3 = `n_stages`) the decision is still active.
const STAGES_ANTICIPATED_K2_JSON: &str = r#"{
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
            "num_openings": 2
        },
        {
            "id": 1,
            "start_date": "2024-02-01",
            "end_date": "2024-03-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 672.0 }],
            "num_openings": 2
        },
        {
            "id": 2,
            "start_date": "2024-03-01",
            "end_date": "2024-04-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 744.0 }],
            "num_openings": 2
        }
    ]
}"#;

/// Anticipated thermal id=2 has `lead_stages=2`, so its commitment windows
/// must tile exactly two leading delivery stages — the prior commitments
/// before the study start, covering stage 0's `[2024-01-01, 2024-02-01)` and
/// stage 1's `[2024-02-01, 2024-03-01)`. Coverage (`StageCalendar::coverage`)
/// is computed on each stage's own real calendar span, not its declared
/// block-hours, so the windows mirror `STAGES_ANTICIPATED_K2_JSON`'s
/// `start_date`/`end_date` exactly (stage 1's real span is 29 days despite its
/// 672 declared hours).
const INITIAL_CONDITIONS_ANTICIPATED_K2_JSON: &str = r#"{
    "storage": [],
    "filling_storage": [],
    "past_anticipated_commitments": [
        { "thermal_id": 2, "start_date": "2024-01-01", "end_date": "2024-02-01", "value_mw": 0.0 },
        { "thermal_id": 2, "start_date": "2024-02-01", "end_date": "2024-03-01", "value_mw": 0.0 }
    ]
}"#;

/// Two thermals: id=1 regular, id=2 anticipated with `lead_stages=2`.
/// IDs are ascending (declaration-order invariance rule: anticipated id > regular id).
const THERMALS_ANTICIPATED_K2_JSON: &str = r#"{
    "thermals": [
        {
            "id": 1,
            "name": "REGULAR",
            "operational_start_date": "2024-01-01",
            "bus_id": 1,
            "cost_per_mwh": 30.0,
            "generation": { "min_mw": 0.0, "max_mw": 200.0 }
        },
        {
            "id": 2,
            "name": "ANTICIPATED",
            "operational_start_date": "2024-01-01",
            "bus_id": 1,
            "cost_per_mwh": 25.0,
            "generation": { "min_mw": 0.0, "max_mw": 100.0 },
            "anticipated_config": { "lead_stages": 2 }
        }
    ]
}"#;

/// End-to-end run with K=2 anticipated thermals on a 3-stage fixture (one
/// regular, one anticipated thermal with `lead_stages=2`).
#[test]
#[allow(clippy::too_many_lines)]
fn cli_run_k2_populates_anticipated_columns_and_manifest() {
    let regular_id: i32 = 1;
    let anticipated_id: i32 = 2;
    assert!(regular_id < anticipated_id);

    let tmp = TempDir::new().expect("create tempdir");
    let case = tmp.path().join("case");
    let output = tmp.path().join("output");
    fs::create_dir_all(&case).expect("create case dir");

    make_valid_case(
        &case,
        Some(CONFIG_ANTICIPATED_JSON),
        Some(STAGES_ANTICIPATED_K2_JSON),
        Some(INITIAL_CONDITIONS_ANTICIPATED_K2_JSON),
        Some(THERMALS_ANTICIPATED_K2_JSON),
    );

    novomodelo()
        .args([
            "run",
            case.to_str().expect("case path is valid UTF-8"),
            "--output",
            output.to_str().expect("output path is valid UTF-8"),
            "--threads",
            "1",
        ])
        .assert()
        .success();

    // One parquet per scenario; num_scenarios=1 gives the single scenario_id=0000 file.
    let parquet_path = output.join("simulation/thermals/scenario_id=0000/data.parquet");
    assert!(
        parquet_path.exists(),
        "simulation/thermals/scenario_id=0000/data.parquet must exist at {}",
        parquet_path.display()
    );

    let rows = read_thermals_parquet(&parquet_path);

    assert!(
        !rows.stage_ids.is_empty(),
        "thermals.parquet must contain at least one row"
    );

    for (row_idx, &tid) in rows.thermal_ids.iter().enumerate() {
        if tid != regular_id {
            continue;
        }
        let stage = rows.stage_ids[row_idx];
        assert!(
            !rows.is_anticipated[row_idx],
            "row {row_idx}: regular thermal (id={regular_id}, stage={stage}) must have \
             is_anticipated=false"
        );
        assert!(
            rows.anticipated_decision_mw[row_idx].is_none(),
            "row {row_idx}: regular thermal (id={regular_id}, stage={stage}) must have \
             anticipated_decision_mw=null"
        );
        assert!(
            rows.anticipated_committed_mw[row_idx].is_none(),
            "row {row_idx}: regular thermal (id={regular_id}, stage={stage}) must have \
             anticipated_committed_mw=null"
        );
    }

    let regular_row_count = rows
        .thermal_ids
        .iter()
        .filter(|&&id| id == regular_id)
        .count();
    assert!(
        regular_row_count > 0,
        "no rows found for regular thermal id={regular_id} in thermals.parquet"
    );

    for (row_idx, &tid) in rows.thermal_ids.iter().enumerate() {
        if tid != anticipated_id {
            continue;
        }
        let stage = rows.stage_ids[row_idx];
        assert!(
            rows.is_anticipated[row_idx],
            "row {row_idx}: anticipated thermal (id={anticipated_id}, stage={stage}) must have \
             is_anticipated=true"
        );
    }

    let anticipated_row_count = rows
        .thermal_ids
        .iter()
        .filter(|&&id| id == anticipated_id)
        .count();
    assert!(
        anticipated_row_count > 0,
        "no rows found for anticipated thermal id={anticipated_id} in thermals.parquet"
    );

    let stage_0_ant_rows = stage_value_rows(&rows, anticipated_id, 0);

    for &row_idx in &stage_0_ant_rows {
        let decision = rows.anticipated_decision_mw[row_idx];
        assert!(
            decision.is_some(),
            "row {row_idx}: anticipated thermal at stage 0 must have non-null \
             anticipated_decision_mw"
        );
        let v = decision.unwrap();
        assert!(
            v >= 0.0 && v.is_finite(),
            "row {row_idx}: anticipated_decision_mw at stage 0 must be >= 0.0 and finite, \
             got {v}"
        );
        let committed = rows.anticipated_committed_mw[row_idx];
        assert!(
            committed.is_some(),
            "row {row_idx}: anticipated thermal at stage 0 under always-active fishing \
             must have non-null anticipated_committed_mw (reads slot 0 of the ring buffer)"
        );
        let c = committed.unwrap();
        assert!(
            c >= 0.0 && c.is_finite(),
            "row {row_idx}: anticipated_committed_mw at stage 0 must be >= 0.0 and finite, got {c}"
        );
    }

    let stage_1_ant_rows = stage_value_rows(&rows, anticipated_id, 1);

    for &row_idx in &stage_1_ant_rows {
        assert!(
            rows.anticipated_decision_mw[row_idx].is_none(),
            "row {row_idx}: anticipated thermal at stage 1 must have \
             anticipated_decision_mw=null (horizon-boundary inactive: \
             t + K_i = 3 >= n_stages = 3 under the strict predicate)"
        );
        let committed = rows.anticipated_committed_mw[row_idx];
        assert!(
            committed.is_some(),
            "row {row_idx}: anticipated thermal at stage 1 under always-active fishing \
             must have non-null anticipated_committed_mw (reads slot 0 of the ring buffer \
             regardless of K_i vs stage_index)"
        );
        let c = committed.unwrap();
        assert!(
            c >= 0.0 && c.is_finite(),
            "row {row_idx}: anticipated_committed_mw at stage 1 must be >= 0.0 and finite, got {c}"
        );
    }

    let stage_2_ant_rows = stage_value_rows(&rows, anticipated_id, 2);

    for &row_idx in &stage_2_ant_rows {
        assert!(
            rows.anticipated_decision_mw[row_idx].is_none(),
            "row {row_idx}: anticipated thermal at stage 2 must have anticipated_decision_mw=null \
             (t + K_i = 4 > n_stages=3)"
        );
        let committed = rows.anticipated_committed_mw[row_idx];
        assert!(
            committed.is_some(),
            "row {row_idx}: anticipated thermal at stage 2 must have non-null \
             anticipated_committed_mw (delivery: K_i=2 <= stage_index=2)"
        );
        let v = committed.unwrap();
        assert!(
            v >= 0.0 && v.is_finite(),
            "row {row_idx}: anticipated_committed_mw at stage 2 must be >= 0.0 and finite, \
             got {v}"
        );
    }

    let cuts_path = output.join("policy/cuts/000.bin");
    assert!(
        cuts_path.exists(),
        "policy/cuts/000.bin must exist at {}",
        cuts_path.display()
    );

    let cuts_bytes = fs::read(&cuts_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", cuts_path.display()));
    let stage_cuts = deserialize_stage_cuts(&cuts_bytes)
        .unwrap_or_else(|e| panic!("failed to decode {}: {e:?}", cuts_path.display()));

    let anticipated_slots: Vec<&EntitySlot> = stage_cuts
        .entity_manifest
        .iter()
        .filter(|slot| slot.entity_type == StateFamily::AnticipatedThermalState.code())
        .collect();

    assert_eq!(
        anticipated_slots.len(),
        2,
        "stage 0 manifest must contain exactly 2 anticipated ring slots \
         (K_max=2, n_anticipated=1), found {}",
        anticipated_slots.len()
    );

    for slot in &anticipated_slots {
        assert_eq!(
            slot.entity_id, anticipated_id,
            "each anticipated slot must reference entity_id={anticipated_id}, got {}",
            slot.entity_id
        );
    }

    let ring_subindices: std::collections::HashSet<u32> =
        anticipated_slots.iter().map(|slot| slot.subindex).collect();
    assert_eq!(
        ring_subindices,
        [0u32, 1u32]
            .into_iter()
            .collect::<std::collections::HashSet<u32>>(),
        "anticipated slots must cover ring subindex values {{0, 1}}, found {ring_subindices:?}"
    );

    // Plant 2 has no commissioning window and K_i = K_max = 2, so both ring
    // slots are active at stage 0.
    for slot in &anticipated_slots {
        assert!(
            slot.was_active,
            "anticipated slot (subindex {}) must be active at stage 0",
            slot.subindex
        );
    }
}

// ── Evaporation model rows ─────────────────────────────────────────────────────

/// The CLI writes `hydro_models/evaporation_models.parquet` whose coefficient
/// rows equal the resolved evaporation models. Because the CLI and Python write
/// sites both serialize the identical `novomodelo_sddp::build_evaporation_model_rows`
/// output, asserting the written file matches that builder output establishes
/// CLI⇄Python file parity without launching a Python interpreter (the builder is
/// the single source both consume).
#[test]
fn cli_writes_evaporation_models_matching_resolver() {
    let case = case_dir("deterministic/d08-evaporation");
    assert!(
        case.join("config.json").is_file(),
        "D08 fixture must exist at {}",
        case.display()
    );

    // Temp output dir so the committed `output/` tree is untouched.
    let out = TempDir::new().expect("create temp output dir");

    novomodelo()
        .args([
            "run",
            case.to_str().expect("D08 path is valid UTF-8"),
            "--output",
            out.path().to_str().expect("temp path is valid UTF-8"),
            "--quiet",
        ])
        .assert()
        .success();

    let evaporation_path = out
        .path()
        .join("hydro_models")
        .join("evaporation_models.parquet");
    assert!(
        evaporation_path.is_file(),
        "evaporation_models.parquet must exist at {} (D08 models evaporation)",
        evaporation_path.display()
    );

    // The reader returns rows sorted by `(hydro_id, stage_id)`, matching the
    // builder's canonical order — the row-for-row zip below depends on it.
    let written = novomodelo_io::parse_evaporation_models(&evaporation_path)
        .expect("parse evaporation_models");
    assert!(
        !written.is_empty(),
        "D08 must produce at least one evaporation row"
    );

    let system = novomodelo_io::load_case(&case).expect("load D08 system");
    let result = novomodelo_sddp::prepare_hydro_models(&system, &case, false)
        .expect("prepare hydro models for D08");
    let expected = novomodelo_sddp::build_evaporation_model_rows(&result, &system);

    assert_eq!(
        written.len(),
        expected.len(),
        "written row count must equal the resolver row count"
    );

    // One evaporation hydro × two study stages = two per-stage rows.
    assert_eq!(
        written.len(),
        2,
        "D08 (one evaporation hydro, two study stages) must yield two per-stage rows"
    );

    for (got, want) in written.iter().zip(&expected) {
        assert_eq!(got.hydro_id, want.hydro_id, "hydro_id must match");
        assert_eq!(got.stage_id, want.stage_id, "stage_id must match");
        assert_eq!(
            got.intercept_m3s.to_bits(),
            want.intercept_m3s.to_bits(),
            "intercept_m3s must be bit-identical to the resolver output"
        );
        assert_eq!(
            got.volume_slope_m3s_per_hm3.to_bits(),
            want.volume_slope_m3s_per_hm3.to_bits(),
            "volume_slope_m3s_per_hm3 must be bit-identical to the resolver output"
        );
        assert_eq!(
            got.reference_volume_hm3.to_bits(),
            want.reference_volume_hm3.to_bits(),
            "reference_volume_hm3 must be bit-identical to the resolver output"
        );
        assert_eq!(got.source, want.source, "source tag must match");
    }

    assert_eq!(written[0].stage_id, Some(0), "first row tags stage 0");
    assert_eq!(written[1].stage_id, Some(1), "second row tags stage 1");
}

// ── Generic constraint echo ───────────────────────────────────────────────────

fn run_case(case: &Path, out: &Path) {
    novomodelo()
        .args([
            "run",
            case.to_str().expect("case path is valid UTF-8"),
            "--output",
            out.to_str().expect("temp path is valid UTF-8"),
            "--quiet",
        ])
        .assert()
        .success();
}

/// The field count and record batches of the Parquet file at `out/relative`.
fn read_parquet(out: &Path, relative: &str) -> (usize, Vec<RecordBatch>) {
    let path = out.join(relative);
    let file = fs::File::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("build parquet reader");
    let fields = builder.schema().fields().len();
    let batches = builder
        .build()
        .expect("build reader")
        .collect::<Result<Vec<_>, _>>()
        .expect("read record batches");
    (fields, batches)
}

fn column<'a, A: Array + 'static>(batch: &'a RecordBatch, name: &str) -> &'a A {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column `{name}` is missing"))
        .as_any()
        .downcast_ref::<A>()
        .unwrap_or_else(|| panic!("column `{name}` has an unexpected type"))
}

/// `novomodelo run` writes the three generic-constraint echo files for d13, whose
/// `thermal_generation(0) <= 10` resolves to `cap` rows of one unit term on thermal 0
/// each and reads no data.
#[test]
fn cli_writes_generic_constraint_echo_for_d13() {
    let case = case_dir("deterministic/d13-generic-constraint");
    assert!(
        case.join("config.json").is_file(),
        "d13 fixture must exist at {}",
        case.display()
    );

    let out = TempDir::new().expect("create temp output dir");
    run_case(&case, out.path());

    let (row_fields, rows) = read_parquet(out.path(), "generic_constraints/rows.parquet");
    let (term_fields, terms) = read_parquet(out.path(), "generic_constraints/terms.parquet");
    let (read_fields, reads) = read_parquet(out.path(), "generic_constraints/data_reads.parquet");
    assert_eq!(
        (row_fields, term_fields, read_fields),
        (13, 10, 7),
        "the rows, terms and data reads files must carry 13, 10 and 7 columns"
    );
    assert!(
        !out.path()
            .join("generic_constraints/resolved_echo.parquet")
            .exists(),
        "the replaced echo file must not be written"
    );

    let mut saw_cap_at_ten = false;
    let mut n_rows = 0usize;
    for batch in &rows {
        n_rows += batch.num_rows();
        let shape = column::<StringArray>(batch, "derived_shape");
        let upper = column::<Float64Array>(batch, "bound_upper");
        for i in 0..batch.num_rows() {
            saw_cap_at_ten |=
                shape.value(i) == "cap" && upper.is_valid(i) && upper.value(i) == 10.0;
        }
    }
    assert!(n_rows > 0, "d13 echo must contain at least one row");
    assert!(
        saw_cap_at_ten,
        "d13's `thermal_generation(0) <= 10` must echo a `cap` row with bound_upper = 10.0"
    );

    let mut n_terms = 0usize;
    for batch in &terms {
        n_terms += batch.num_rows();
        let kind = column::<StringArray>(batch, "variable_kind");
        let entity = column::<Int32Array>(batch, "variable_entity_id");
        let coefficient = column::<Float64Array>(batch, "coefficient");
        for i in 0..batch.num_rows() {
            assert_eq!(
                (kind.value(i), entity.value(i), coefficient.value(i)),
                ("thermal_generation", 0, 1.0),
                "every d13 term is the unit generation of thermal 0"
            );
        }
    }
    assert_eq!(n_terms, n_rows, "each d13 row holds exactly one term");
    assert_eq!(
        reads.iter().map(RecordBatch::num_rows).sum::<usize>(),
        0,
        "d13 reads no data"
    );
}

#[test]
fn cli_writes_no_echo_without_generic_constraints() {
    let case = case_dir("deterministic/d01-thermal-dispatch");
    assert!(
        case.join("config.json").is_file(),
        "d01 fixture must exist at {}",
        case.display()
    );

    let out = TempDir::new().expect("create temp output dir");
    run_case(&case, out.path());

    assert!(
        !out.path().join("generic_constraints").exists(),
        "a study with no generic constraints must write no generic_constraints/ directory"
    );
}

// ── Deterministic end-to-end golden (examples/1dtoy) ──────────────────────────

fn run_ok(args: &[&str]) -> (String, String) {
    let output = novomodelo()
        .args(args)
        .assert()
        .success()
        .get_output()
        .clone();
    (
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn run_ok_scrubbed(args: &[&str]) -> (String, String) {
    let output = common::novomodelo_scrubbed()
        .args(args)
        .assert()
        .success()
        .get_output()
        .clone();
    (
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn run_scrubbed(args: &[&str]) -> (Option<i32>, String, String) {
    let output = common::novomodelo_scrubbed().args(args).output().unwrap();
    (
        output.status.code(),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

fn assert_ordered(haystack: &str, needle_a: &str, needle_b: &str) {
    let pos_a = haystack
        .find(needle_a)
        .unwrap_or_else(|| panic!("expected to find {needle_a:?} in stderr"));
    let pos_b = haystack
        .find(needle_b)
        .unwrap_or_else(|| panic!("expected to find {needle_b:?} in stderr"));
    assert!(
        pos_a < pos_b,
        "expected {needle_a:?} (at {pos_a}) before {needle_b:?} (at {pos_b})"
    );
}

fn find_line<'a>(haystack: &'a str, label: &str) -> &'a str {
    haystack
        .lines()
        .find(|l| l.contains(label))
        .unwrap_or_else(|| panic!("expected a {label} Time-split line in run stderr"))
}

fn assert_time_split_decomposition(stdout: &str) {
    let forward_line = find_line(stdout, T::TRAINING_TIME_SPLIT_FORWARD_PREFIX);
    let backward_line = find_line(stdout, T::TRAINING_TIME_SPLIT_BACKWARD_PREFIX);
    let serial_line = find_line(stdout, T::TRAINING_TIME_SPLIT_SERIAL_PREFIX);

    for line in [forward_line, backward_line, serial_line] {
        assert!(
            line.contains('%'),
            "Time-split line must carry a wall value with a percentage, got: {line:?}"
        );
    }
    for line in [forward_line, backward_line] {
        assert!(
            line.contains(T::TRAINING_PHASE_SOLVE_LABEL)
                && line.contains(T::TRAINING_PHASE_WAIT_LABEL),
            "Time-split line must show the solve/wait decomposition, got: {line:?}"
        );
    }
    assert_ordered(
        stdout,
        T::TRAINING_TIME_SPLIT_FORWARD_PREFIX,
        T::TRAINING_TIME_SPLIT_BACKWARD_PREFIX,
    );
    assert_ordered(
        stdout,
        T::TRAINING_TIME_SPLIT_BACKWARD_PREFIX,
        T::TRAINING_TIME_SPLIT_SERIAL_PREFIX,
    );
}

const EXPECTED_MEAN_COST: f64 = 12_865_159.706_109_203;

/// Golden LP counts and cost on input-committed `examples/1dtoy` (seed 42, all
/// `in_sample`). Goldens change only when the case, solver or algorithm changes.
#[test]
fn golden_run_1dtoy() {
    let case = case_dir("1dtoy");
    assert!(
        case.is_dir(),
        "committed example case must exist at {}",
        case.display()
    );

    let out = TempDir::new().unwrap();
    let out_path = out.path();

    let (run_stdout, run_stderr) = run_ok_scrubbed(&[
        "--color",
        "never",
        "run",
        case.to_str().unwrap(),
        "--output",
        out_path.to_str().unwrap(),
        "--threads",
        "1",
    ]);

    for rel in [
        "training/metadata.json",
        "simulation/metadata.json",
        "training/hydro_models.json",
        "training/model_provenance.json",
    ] {
        let path = out_path.join(rel);
        assert!(
            path.is_file(),
            "run must write {rel} (at {})",
            path.display()
        );
    }

    for needle in [
        format!("{}{}", T::TRAINING_LOWER_BOUND_LABEL, T.num_sci(2.06161e7)),
        format!("{}{}", T::TRAINING_UPPER_BOUND_LABEL, T.num_sci(5.79592e5)),
        format!("{}5632 (", T::LP_SOLVES_LABEL),
        format!("{}400 (", T::LP_SOLVES_LABEL),
        format!(
            "{}{}",
            T::SIMULATION_EXPECTED_COST_LABEL,
            T.num_sci(1.28652e7)
        ),
        T.hydro_production(1, 0, 0),
        T.hydro_evaporation(0, 1),
        "user_stats_white_noise".to_owned(),
    ] {
        assert!(
            run_stdout.contains(&needle),
            "live run stdout must contain {needle:?}"
        );
    }

    assert_time_split_decomposition(&run_stdout);

    let sim_metadata_content =
        std::fs::read_to_string(out_path.join("simulation/metadata.json")).unwrap();
    let sim_metadata: serde_json::Value = serde_json::from_str(&sim_metadata_content).unwrap();

    let mean_cost = sim_metadata["cost"]["mean_cost"]
        .as_f64()
        .expect(".cost.mean_cost must be present and non-null");
    let rel_err = (mean_cost - EXPECTED_MEAN_COST).abs() / EXPECTED_MEAN_COST;
    assert!(
        rel_err < 1e-3,
        "simulation metadata .cost.mean_cost = {mean_cost} is not within 1e-3 of \
         {EXPECTED_MEAN_COST} (relative error {rel_err})"
    );

    let training_metadata_content =
        std::fs::read_to_string(out_path.join("training/metadata.json")).unwrap();
    let training_metadata: serde_json::Value =
        serde_json::from_str(&training_metadata_content).unwrap();

    assert_eq!(
        training_metadata["solve_stats"]["total_lp_solves"].as_u64(),
        Some(5632),
        "training metadata .solve_stats.total_lp_solves must be 5632"
    );
    assert_eq!(
        sim_metadata["solve_stats"]["total_lp_solves"].as_u64(),
        Some(400),
        "simulation metadata .solve_stats.total_lp_solves must be 400"
    );

    let rules = [
        Rule::Substitute {
            expected: env!("CARGO_PKG_VERSION").to_owned(),
            placeholder: "<VERSION>",
        },
        Rule::Substitute {
            expected: case.to_str().unwrap().to_owned(),
            placeholder: "<CASE>",
        },
        Rule::Substitute {
            expected: out_path.to_str().unwrap().to_owned(),
            placeholder: "<OUT>",
        },
        Rule::Substitute {
            expected: format!(
                "{} {}",
                novomodelo_solver::active_solver_name(),
                novomodelo_solver::active_solver_version()
            ),
            placeholder: "<SOLVER>",
        },
        erase(T::EXECUTION_HOST_LABEL, Class::Eol),
        erase(T::SETUP_LOAD_LABEL, Class::Duration),
        erase(T::SETUP_STOCHASTIC_FIT_LABEL, Class::Duration),
        erase(T::SETUP_PRODUCTION_FIT_LABEL, Class::Duration),
        erase(T::SETUP_EVAPORATION_FIT_LABEL, Class::Duration),
        erase(T::SETUP_BROADCAST_LABEL, Class::Duration),
        collapse_progress(T::TRAINING_LOG_LABEL),
        collapse_progress(T::SIMULATION_LOG_LABEL),
        erase(T::TRAINING_POLICY_ROWS_LABEL, Class::Eol),
        erase(T::LP_SOLVES_LABEL, Class::Eol),
        erase(T::TRAINING_COMPLETE_PREFIX, Class::Duration),
        erase(T::TRAINING_LOWER_BOUND_LABEL, Class::Sci),
        erase(T::TRAINING_UPPER_BOUND_LABEL, Class::Sci),
        erase(" +/- ", Class::Sci),
        erase(T::TRAINING_GAP_LABEL, Class::Fixed),
        erase(T::TRAINING_GAP_STARTED_AT, Class::Fixed),
        erase(T::TRAINING_AVG_ITER_LABEL, Class::Int),
        erase(T::TRAINING_TIME_SPLIT_FORWARD_PREFIX, Class::Eol),
        erase(T::TRAINING_TIME_SPLIT_BACKWARD_PREFIX, Class::Eol),
        erase(T::TRAINING_TIME_SPLIT_SERIAL_PREFIX, Class::Eol),
        erase("/ (", Class::Fixed),
        erase(T::SIMULATION_COMPLETE_PREFIX, Class::Duration),
        erase(T::SIMULATION_EXPECTED_COST_LABEL, Class::Sci),
        erase(T::SIMULATION_EXPECTED_COST_STD, Class::Sci),
        erase(T::SIMULATION_AVG_SCENARIO_LABEL, Class::Fixed),
        erase(T::SIMULATION_TIME_SPLIT_SOLVER_PREFIX, Class::Eol),
        erase(T::SIMULATION_TIME_SPLIT_OTHER_PREFIX, Class::Eol),
        erase_count(&T.training_log_starting(7), 7),
        erase_count(&T.simulation_log_starting(7, 1, 1), 7),
        erase_count(
            &format!(
                "{}<DURATION> {}",
                T::TRAINING_COMPLETE_PREFIX,
                T.training_iterations(7, "")
            ),
            7,
        ),
        erase_count(
            &format!(
                "{}<DURATION> {}",
                T::SIMULATION_COMPLETE_PREFIX,
                T.simulation_scenarios(7)
            ),
            7,
        ),
    ];
    assert_golden("e2e/run-1dtoy.stdout", &normalize(&run_stdout, &rules));
    assert_golden("e2e/run-1dtoy.stderr", &run_stderr);
}

#[test]
fn golden_run_refusal() {
    let dir = TempDir::new().unwrap();
    let case = dir.path().join("case");
    copy_dir_recursive(&case_dir("1dtoy"), &case);
    fs::remove_file(case.join("system/buses.json")).unwrap();
    let out = dir.path().join("out");

    let (code, stdout, stderr) = run_scrubbed(&[
        "--color",
        "never",
        "run",
        case.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
        "--threads",
        "1",
    ]);

    assert_eq!(code, Some(1));
    let rules = [
        Rule::Substitute {
            expected: env!("CARGO_PKG_VERSION").to_owned(),
            placeholder: "<VERSION>",
        },
        Rule::Substitute {
            expected: case.to_str().unwrap().to_owned(),
            placeholder: "<CASE>",
        },
        Rule::Substitute {
            expected: format!(
                "{} {}",
                novomodelo_solver::active_solver_name(),
                novomodelo_solver::active_solver_version()
            ),
            placeholder: "<SOLVER>",
        },
        erase(T::EXECUTION_HOST_LABEL, Class::Eol),
    ];
    assert_golden("e2e/run-refusal.stdout", &normalize(&stdout, &rules));
    assert_golden("e2e/run-refusal.stderr", &stderr);
}

// ── Replay simulation selection ───────────────────────────────────────────────

#[test]
fn replay_selection_simulates_each_external_scenario_once() {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(
        &case_dir("deterministic/d28-decomp-weekly-monthly"),
        case.path(),
    );
    rewrite_json(&case.path().join("config.json"), |config| {
        config["simulation"]["selection"] = serde_json::json!({ "method": "replay" });
    });
    let (_, library) = read_parquet(case.path(), "scenarios/external_inflow_scenarios.parquet");
    let library_size = library
        .iter()
        .flat_map(|batch| {
            column::<Int32Array>(batch, "scenario_id")
                .values()
                .iter()
                .copied()
        })
        .collect::<BTreeSet<i32>>()
        .len();
    let out = TempDir::new().unwrap();

    run_case(case.path(), out.path());

    let metadata: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.path().join("simulation/metadata.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        metadata["scenarios"],
        serde_json::json!({ "total": library_size, "completed": library_size })
    );
    assert_eq!(
        fs::read_dir(out.path().join("simulation/costs"))
            .unwrap()
            .count(),
        library_size
    );
    assert_empty_file(&out.path().join("simulation/_SUCCESS"));
}

// ── Stored basis that does not fit, at simulation-only load ──────────────────

/// `examples/1dtoy`'s two thermals plus a third on the same bus: adds LP
/// columns but no state, so a policy trained on this variant passes every
/// `validate_policy_load` check against the original 1dtoy and reaches the
/// stored-basis fit rule.
const THERMALS_WITH_EXTRA_JSON: &str = r#"{
    "thermals": [
        {
            "id": 0, "name": "UTE1", "operational_start_date": "2020-01-01", "bus_id": 0,
            "generation": { "min_mw": 0.0, "max_mw": 15.0 }, "cost_per_mwh": 5.0
        },
        {
            "id": 1, "name": "UTE2", "operational_start_date": "2020-01-02", "bus_id": 0,
            "generation": { "min_mw": 0.0, "max_mw": 15.0 }, "cost_per_mwh": 10.0
        },
        {
            "id": 2, "name": "UTE3", "operational_start_date": "2020-01-01", "bus_id": 0,
            "generation": { "min_mw": 0.0, "max_mw": 15.0 }, "cost_per_mwh": 20.0
        }
    ]
}"#;

const CONFIG_VARIANT_TRAIN_JSON: &str = r#"{
    "training": {
        "selection": { "method": "sampled", "forward_passes": 1 },
        "stopping_rules": [ { "type": "iteration_limit", "limit": 2 } ],
        "scenario_source": {
            "seed": 42,
            "inflow": { "scheme": "in_sample" },
            "load": { "scheme": "in_sample" },
            "ncs": { "scheme": "in_sample" }
        }
    },
    "simulation": { "enabled": false },
    "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

const CONFIG_SIMULATION_ONLY_JSON: &str = r#"{
    "training": {
        "enabled": false,
        "selection": { "method": "sampled", "forward_passes": 1 },
        "stopping_rules": [ { "type": "iteration_limit", "limit": 2 } ],
        "scenario_source": {
            "seed": 42,
            "inflow": { "scheme": "in_sample" },
            "load": { "scheme": "in_sample" },
            "ncs": { "scheme": "in_sample" }
        }
    },
    "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 1 } },
    "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

fn unused_stored_bases_stem() -> String {
    let (_, warning) = PolicyLoadWarning::samples()
        .into_iter()
        .find(|(name, _)| *name == "UnusedStoredBases::Columns")
        .expect("the Columns sample exists");
    let PolicyLoadWarning::UnusedStoredBases(unused) = &warning else {
        panic!("the Columns sample is an UnusedStoredBases warning");
    };
    let text = T.policy_load_warning(&warning);
    let count = format!("{} ", unused.count);
    let at = text.find(&count).expect("the text carries the count");
    text[..at].to_owned()
}

/// A policy trained on a 1dtoy variant with one extra thermal (wider LP
/// columns, identical state) loads for simulation-only into the original 1dtoy:
/// each stored basis whose column count no longer matches its node's LP is left
/// out, one warning reports them, and the simulation runs. Ends with the
/// ordering assertion: the same policy, restamped to another novomodelo version, is
/// refused by the version check instead, before any basis is examined.
#[test]
fn simulation_only_loads_a_policy_with_a_wider_stored_basis_and_warns() {
    let variant_dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), variant_dir.path());
    write_file(
        variant_dir.path(),
        "system/thermals.json",
        THERMALS_WITH_EXTRA_JSON,
    );
    write_file(variant_dir.path(), "config.json", CONFIG_VARIANT_TRAIN_JSON);

    let output = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            variant_dir.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    let sim_only_dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), sim_only_dir.path());
    write_file(
        sim_only_dir.path(),
        "config.json",
        CONFIG_SIMULATION_ONLY_JSON,
    );

    let run = novomodelo()
        .args([
            "run",
            sim_only_dir.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
        ])
        .assert()
        .success();
    let stderr = String::from_utf8_lossy(&run.get_output().stderr).into_owned();
    assert_eq!(
        stderr.matches(&unused_stored_bases_stem()).count(),
        1,
        "the misfit must be reported exactly once: {stderr}"
    );
    assert_empty_file(&output.path().join("simulation/_SUCCESS"));

    restamp_policy_version(&output.path().join("policy"), "0.0.1");

    novomodelo()
        .args([
            "run",
            sim_only_dir.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(T.sddp_error(
            &SddpError::PolicySoftwareMismatch {
                policy_software: Some(SOFTWARE_NAME.to_string()),
                policy_version: "0.0.1".to_string(),
            },
        )))
        .stderr(predicate::str::contains(unused_stored_bases_stem()).not());
}

/// The policy of the wider-basis variant, validated against the original
/// 1dtoy for simulation-only: stored bases that no longer fit are warnings, and
/// validate still exits 0, with the same count in the human line and in `--json`.
#[test]
fn simulation_only_validate_warns_about_unused_stored_bases_and_exits_0() {
    let variant_dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), variant_dir.path());
    write_file(
        variant_dir.path(),
        "system/thermals.json",
        THERMALS_WITH_EXTRA_JSON,
    );
    write_file(variant_dir.path(), "config.json", CONFIG_VARIANT_TRAIN_JSON);

    let sim_only_dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), sim_only_dir.path());
    write_file(
        sim_only_dir.path(),
        "config.json",
        CONFIG_SIMULATION_ONLY_JSON,
    );
    novomodelo()
        .args([
            "run",
            variant_dir.path().to_str().unwrap(),
            "--output",
            sim_only_dir.path().join("output").to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    let human = novomodelo()
        .args(["validate", sim_only_dir.path().to_str().unwrap()])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&human.get_output().stdout).into_owned();
    let stem = unused_stored_bases_stem();
    let line = stdout
        .lines()
        .find(|line| line.contains(T::WARNING_LABEL) && line.contains(&stem))
        .unwrap_or_else(|| panic!("no unused-basis warning line: {stdout}"));
    let count: usize = line
        .split(&stem)
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("no count in: {line}"));
    assert!(count > 0, "{line}");

    let json = novomodelo()
        .args(["validate", sim_only_dir.path().to_str().unwrap(), "--json"])
        .assert()
        .success();
    let value: serde_json::Value = serde_json::from_slice(&json.get_output().stdout).unwrap();
    assert_eq!(
        value["policy_load"],
        serde_json::json!({ "mode": "simulation_only", "unused_stored_bases": count })
    );
}

fn policy_mode_config(mode: &str) -> String {
    format!(
        r#"{{
    "training": {{
        "selection": {{ "method": "sampled", "forward_passes": 1 }},
        "stopping_rules": [ {{ "type": "iteration_limit", "limit": 2 }} ],
        "scenario_source": {{
            "seed": 42,
            "inflow": {{ "scheme": "in_sample" }},
            "load": {{ "scheme": "in_sample" }},
            "ncs": {{ "scheme": "in_sample" }}
        }}
    }},
    "simulation": {{ "enabled": false }},
    "modeling": {{ "inflow_non_negativity": {{ "method": "none" }} }},
    "policy": {{ "mode": "{mode}" }}
}}"#
    )
}

fn read_failure_prefix() -> String {
    let source = || OutputError::serialization("entity", "message");
    T.policy_load_error(&FullFcfLoadError::Read { source: source() })
        .strip_suffix(&T.output_error(&source()))
        .expect("the read-failure render ends with the render of its source")
        .to_owned()
}

#[test]
fn missing_policy_directory_is_reported_for_each_load_kind() {
    let cases = [
        (policy_mode_config("warm_start"), FullFcfLoadKind::WarmStart),
        (policy_mode_config("resume"), FullFcfLoadKind::Resume),
        (
            CONFIG_SIMULATION_ONLY_JSON.to_string(),
            FullFcfLoadKind::SimulationOnly,
        ),
    ];
    for (config, kind) in cases {
        let case = TempDir::new().unwrap();
        copy_dir_recursive(&case_dir("1dtoy"), case.path());
        write_file(case.path(), "config.json", &config);
        let output = TempDir::new().unwrap();
        novomodelo()
            .args([
                "run",
                case.path().to_str().unwrap(),
                "--output",
                output.path().to_str().unwrap(),
                "--quiet",
            ])
            .assert()
            .failure()
            .code(1)
            .stderr(predicate::str::contains(T.policy_load_error(
                &FullFcfLoadError::MissingPolicyDirectory {
                    kind,
                    path: output.path().join("./policy"),
                },
            )))
            .stderr(predicate::str::contains(T::VALIDATE_HINT))
            .stderr(predicate::str::contains(T::REPORT_HINT).not());
    }
}

#[test]
fn unreadable_policy_checkpoint_is_reported_as_a_read_failure() {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    write_file(case.path(), "config.json", &policy_mode_config("fresh"));
    let output = TempDir::new().unwrap();
    novomodelo()
        .args([
            "run",
            case.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .success();

    fs::write(output.path().join("policy/manifest.bin"), b"garbage").unwrap();

    write_file(
        case.path(),
        "config.json",
        &policy_mode_config("warm_start"),
    );
    novomodelo()
        .args([
            "run",
            case.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(read_failure_prefix()))
        .stderr(predicate::str::contains(T::REPORT_HINT).not());
}

fn warm_start_case_with_output_policy_dir() -> (TempDir, TempDir, PathBuf) {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    rewrite_json(&case.path().join("config.json"), |config| {
        config["policy"]["mode"] = serde_json::json!("warm_start");
    });
    let output = TempDir::new().unwrap();
    let policy = output.path().join("policy");
    fs::create_dir(&policy).unwrap();
    (case, output, policy)
}

#[test]
fn policy_directory_without_manifest_exits_1() {
    let (case, output, _policy) = warm_start_case_with_output_policy_dir();
    novomodelo()
        .args([
            "run",
            case.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(read_failure_prefix()))
        .stderr(predicate::str::contains("manifest.bin"))
        .stderr(predicate::str::contains(T::REPORT_HINT).not());
}

#[cfg(unix)]
#[test]
fn policy_manifest_the_process_cannot_open_exits_2() {
    use std::os::unix::fs::PermissionsExt;

    let (case, output, policy) = warm_start_case_with_output_policy_dir();
    let manifest = policy.join("manifest.bin");
    fs::write(&manifest, b"garbage").unwrap();
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o000)).unwrap();
    let Err(denied) = fs::read(&manifest) else {
        fs::set_permissions(&manifest, fs::Permissions::from_mode(0o644)).unwrap();
        println!("skipped: permission bits are not enforced for this process");
        return;
    };

    let assertion = novomodelo()
        .args([
            "run",
            case.path().to_str().unwrap(),
            "--output",
            output.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert();
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o644)).unwrap();
    assertion
        .failure()
        .code(2)
        .stderr(predicate::str::contains(T.io_error(
            format!("{}/./policy/manifest.bin", output.path().display()),
            denied,
        )))
        .stderr(predicate::str::contains("manifest.bin"));
}

// ── Error classification of refusals and in-loop failures ────────────────────

fn rewrite_json(path: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let mut value: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    edit(&mut value);
    fs::write(path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
}

#[test]
fn stochastic_data_refusal_exits_1_without_a_bug_report_request() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), dir.path());
    rewrite_json(&dir.path().join("config.json"), |config| {
        config["training"]["scenario_source"]["inflow"] =
            serde_json::json!({ "scheme": "historical" });
    });

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(1)
        .stderr(predicate::str::contains(T.sddp_error(
            &SddpError::Stochastic(StochasticError::from(
                InsufficientDataReason::HistoricalLibrary(
                    HistoricalLibraryReason::NoCompleteWindow,
                ),
            )),
        )))
        .stderr(predicate::str::contains(T::VALIDATE_HINT))
        .stderr(predicate::str::contains(T::REPORT_HINT).not());
}

#[test]
fn infeasible_training_lp_exits_3_naming_stage_iteration_and_scenario() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(
        &case_dir("deterministic/d13-generic-constraint"),
        dir.path(),
    );
    rewrite_json(
        &dir.path().join("constraints/generic_constraints.json"),
        |constraints| {
            constraints["constraints"][0]["slack"] = serde_json::json!({ "enabled": false });
        },
    );
    rewrite_json(&dir.path().join("system/thermals.json"), |thermals| {
        thermals["thermals"][0]["generation"]["min_mw"] = serde_json::json!(20.0);
    });

    let output_dir = dir.path().join("output");

    novomodelo()
        .args(["run", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(3)
        .stderr(predicate::str::contains(T.lp_infeasible(0, 1, 0)))
        .stderr(predicate::str::contains(T.training_failed_partial_outputs(
            0,
            output_dir.display(),
            output_dir.join("policy.partial").display(),
        )))
        .stderr(predicate::str::contains(T::REPORT_HINT).not());
}

// ── Phase success markers ─────────────────────────────────────────────────────

fn assert_empty_file(path: &Path) {
    let metadata =
        fs::metadata(path).unwrap_or_else(|e| panic!("{} must exist: {e}", path.display()));
    assert!(metadata.is_file(), "{} must be a file", path.display());
    assert_eq!(metadata.len(), 0, "{} must be empty", path.display());
}

fn run_1dtoy_with_a_directory_at(blocked: &str) -> TempDir {
    let out = TempDir::new().unwrap();
    fs::create_dir_all(out.path().join(blocked)).unwrap();
    novomodelo()
        .args([
            "run",
            case_dir("1dtoy").to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure();
    out
}

#[test]
fn run_writes_a_success_marker_for_each_executed_phase() {
    let out = TempDir::new().unwrap();
    run_case(&case_dir("1dtoy"), out.path());

    assert_empty_file(&out.path().join("training/_SUCCESS"));
    assert_empty_file(&out.path().join("simulation/_SUCCESS"));
}

#[test]
fn training_only_run_writes_no_simulation_success_marker() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();
    run_case(dir.path(), out.path());

    assert_empty_file(&out.path().join("training/_SUCCESS"));
    assert!(!out.path().join("simulation/_SUCCESS").exists());
}

#[test]
fn run_writes_no_training_marker_when_the_last_training_write_fails() {
    let out = run_1dtoy_with_a_directory_at("training/solver/retry_histogram.parquet.tmp");

    assert!(out.path().join("training/metadata.json").is_file());
    assert!(
        !out.path().join("training/_SUCCESS").exists(),
        "training/_SUCCESS must not exist when a training write failed"
    );
    assert!(!out.path().join("simulation/_SUCCESS").exists());
}

#[test]
fn run_writes_no_simulation_marker_when_the_last_simulation_write_fails() {
    let out = run_1dtoy_with_a_directory_at("simulation/scenario_summary.parquet.tmp");

    assert!(out.path().join("simulation/metadata.json").is_file());
    assert!(out.path().join("training/_SUCCESS").is_file());
    assert!(
        !out.path().join("simulation/_SUCCESS").exists(),
        "simulation/_SUCCESS must not exist when a simulation write failed"
    );
}

#[test]
fn run_clears_stale_markers_of_planned_phases_before_writing() {
    let out = TempDir::new().unwrap();
    write_file(out.path(), "training/_SUCCESS", "");
    write_file(out.path(), "simulation/_SUCCESS", "");
    fs::create_dir_all(
        out.path()
            .join("training/solver/retry_histogram.parquet.tmp"),
    )
    .unwrap();

    novomodelo()
        .args([
            "run",
            case_dir("1dtoy").to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("training/solver"));

    assert!(out.path().join("training/metadata.json").is_file());
    assert!(
        !out.path().join("training/_SUCCESS").exists(),
        "the stale training/_SUCCESS must be removed before training writes"
    );
    assert!(
        !out.path().join("simulation/_SUCCESS").exists(),
        "the stale simulation/_SUCCESS must be removed before training when simulation is planned"
    );
}

#[test]
fn run_keeps_the_marker_of_a_phase_it_does_not_run() {
    let dir = TempDir::new().unwrap();
    make_valid_case(dir.path(), None, None, None, None);
    let out = TempDir::new().unwrap();
    write_file(out.path(), "simulation/_SUCCESS", "");
    write_file(out.path(), "simulation/paths.parquet", "");
    write_file(
        out.path(),
        "simulation/costs/scenario_id=0000/data.parquet",
        "",
    );

    run_case(dir.path(), out.path());

    assert_empty_file(&out.path().join("simulation/_SUCCESS"));
    assert_empty_file(&out.path().join("training/_SUCCESS"));
    assert!(out.path().join("simulation/paths.parquet").is_file());
    assert!(
        out.path()
            .join("simulation/costs/scenario_id=0000/data.parquet")
            .is_file()
    );
}

#[test]
fn simulation_only_run_keeps_the_training_marker() {
    let dir = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), dir.path());
    let out = TempDir::new().unwrap();
    run_case(dir.path(), out.path());
    rewrite_json(&dir.path().join("config.json"), |config| {
        config["training"]["enabled"] = serde_json::json!(false);
    });
    write_file(
        out.path(),
        "training/cut_selection/iterations.parquet",
        "stale",
    );
    write_file(out.path(), "hydro_models/fpha_hyperplanes.parquet", "stale");

    run_case(dir.path(), out.path());

    assert_empty_file(&out.path().join("training/_SUCCESS"));
    assert_empty_file(&out.path().join("simulation/_SUCCESS"));
    for kept in [
        "training/cut_selection/iterations.parquet",
        "hydro_models/fpha_hyperplanes.parquet",
        "training/solver/iterations.parquet",
    ] {
        assert!(
            out.path().join(kept).is_file(),
            "{kept} must be kept by a run that does not train"
        );
    }
}

const STALE_SIMULATION_OUTPUTS: [(&str, &str); 6] = [
    ("simulation/costs/scenario_id=9999/data.parquet", ""),
    (
        "simulation/pumping_stations/scenario_id=0000/data.parquet",
        "",
    ),
    ("simulation/solver/iterations.parquet", "stale"),
    ("simulation/paths.parquet", ""),
    ("simulation/scenario_summary.parquet", ""),
    ("simulation/metadata.json", "{}"),
];

const FOREIGN_SIMULATION_FILES: [&str; 2] = ["simulation/solver/stale.txt", "simulation/notes.txt"];

fn seed_stale_simulation_outputs(out: &Path) {
    for (relative, content) in STALE_SIMULATION_OUTPUTS {
        write_file(out, relative, content);
    }
    for relative in FOREIGN_SIMULATION_FILES {
        write_file(out, relative, "");
    }
}

#[test]
fn run_clears_stale_simulation_outputs_before_training() {
    let out = TempDir::new().unwrap();
    seed_stale_simulation_outputs(out.path());
    write_file(out.path(), "training/solver", "");

    novomodelo()
        .args([
            "run",
            case_dir("1dtoy").to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure();

    for (relative, _) in STALE_SIMULATION_OUTPUTS {
        assert!(
            !out.path().join(relative).exists(),
            "the stale {relative} must be removed before training when simulation is planned"
        );
    }
    for relative in FOREIGN_SIMULATION_FILES {
        assert!(
            out.path().join(relative).is_file(),
            "{relative} is not a novomodelo output and must be kept"
        );
    }
}

#[test]
fn run_replaces_stale_simulation_outputs() {
    let out = TempDir::new().unwrap();
    seed_stale_simulation_outputs(out.path());

    run_case(&case_dir("1dtoy"), out.path());

    let sim = out.path().join("simulation");
    assert!(!sim.join("costs/scenario_id=9999").exists());
    assert!(!sim.join("pumping_stations").exists());
    for kept in [
        "costs/scenario_id=0000/data.parquet",
        "solver/iterations.parquet",
        "solver/stale.txt",
        "notes.txt",
        "_SUCCESS",
    ] {
        assert!(sim.join(kept).is_file(), "simulation/{kept} must exist");
    }
}

// ── Conditional training outputs ──────────────────────────────────────────────

/// The conditional training outputs 1dtoy never writes.
const STALE_CONDITIONAL_TRAINING_OUTPUTS: [&str; 10] = [
    "training/cut_selection/iterations.parquet",
    "training/boundary_reconciliation.json",
    "hydro_models/fpha_hyperplanes.parquet",
    "hydro_models/evaporation_models.parquet",
    "hydro_models/fpha_deviation_points.parquet",
    "generic_constraints/rows.parquet",
    "generic_constraints/terms.parquet",
    "generic_constraints/data_reads.parquet",
    "generic_constraints/resolved_echo.parquet",
    "anticipated/fixed_deliveries.parquet",
];

fn seed_stale_conditional_training_outputs(out: &Path) {
    for relative in STALE_CONDITIONAL_TRAINING_OUTPUTS {
        write_file(out, relative, "stale");
    }
    write_file(out, "hydro_models/notes.txt", "");
}

fn assert_stale_conditional_training_outputs_removed(out: &Path) {
    for relative in STALE_CONDITIONAL_TRAINING_OUTPUTS {
        assert!(
            !out.join(relative).exists(),
            "the stale {relative} must be removed before training"
        );
    }
}

fn copy_of_1dtoy_training_six_iterations() -> TempDir {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    rewrite_json(&case.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 6 }]);
        config["simulation"]["enabled"] = serde_json::json!(false);
    });
    case
}

#[test]
fn run_clears_stale_conditional_training_outputs() {
    let out = TempDir::new().unwrap();
    seed_stale_conditional_training_outputs(out.path());

    run_case(&case_dir("1dtoy"), out.path());

    assert_stale_conditional_training_outputs_removed(out.path());
    for emptied in [
        "training/cut_selection",
        "anticipated",
        "generic_constraints",
    ] {
        assert!(
            !out.path().join(emptied).exists(),
            "{emptied} must be removed once its stale output is gone"
        );
    }
    assert!(out.path().join("hydro_models/notes.txt").is_file());
    assert_empty_file(&out.path().join("training/_SUCCESS"));
}

#[test]
fn run_clears_stale_conditional_training_outputs_before_training() {
    let out = TempDir::new().unwrap();
    seed_stale_conditional_training_outputs(out.path());
    fs::create_dir_all(
        out.path()
            .join("training/solver/retry_histogram.parquet.tmp"),
    )
    .unwrap();

    novomodelo()
        .args([
            "run",
            case_dir("1dtoy").to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure();

    assert_stale_conditional_training_outputs_removed(out.path());
    assert!(out.path().join("training/metadata.json").is_file());
    assert!(
        !out.path().join("training/_SUCCESS").exists(),
        "training/_SUCCESS must not exist when a training write failed"
    );
}

#[test]
fn run_clears_cut_selection_output_after_cut_selection_is_disabled() {
    let case = copy_of_1dtoy_training_six_iterations();
    rewrite_json(&case.path().join("config.json"), |config| {
        config["training"]["cut_selection"] = serde_json::json!({
            "selection": { "method": "level1", "check_frequency": 2 }
        });
    });
    let out = TempDir::new().unwrap();
    run_case(case.path(), out.path());
    assert!(
        out.path()
            .join("training/cut_selection/iterations.parquet")
            .is_file()
    );

    rewrite_json(&case.path().join("config.json"), |config| {
        config["training"]
            .as_object_mut()
            .unwrap()
            .remove("cut_selection");
    });
    run_case(case.path(), out.path());

    assert_empty_file(&out.path().join("training/_SUCCESS"));
    assert!(!out.path().join("training/cut_selection").exists());
}

/// derived: the iteration limit `copy_of_1dtoy_training_six_iterations` sets.
const SELECTION_ITERATIONS: i32 = 6;

/// derived: 1dtoy is a chain of four stages with one node each, so pool 0 is the root, pools 1
/// and 2 are interior and pool 3 is the terminal.
const SELECTION_POOLS: i32 = 4;

const SELECTION_CHECK_FREQUENCY: i32 = 2;

#[derive(Debug)]
struct SelectionRow {
    iteration: i32,
    pool_id: i32,
    stage_id: i32,
    node_id: Option<i32>,
    cuts_active_before: i32,
    cuts_deactivated: Option<i32>,
    cuts_reactivated: Option<i32>,
    cuts_active_after: i32,
    has_selection_time: bool,
    budget_evicted: Option<i32>,
    active_after_budget: Option<i32>,
    cuts_in_lp: Option<i32>,
}

impl SelectionRow {
    fn is_interior(&self) -> bool {
        (1..SELECTION_POOLS - 1).contains(&self.pool_id)
    }

    fn is_check_iteration(&self) -> bool {
        self.iteration % SELECTION_CHECK_FREQUENCY == 0
    }

    fn final_active(&self) -> i32 {
        self.active_after_budget.unwrap_or(self.cuts_active_after)
    }
}

fn read_batches(path: &Path) -> Vec<RecordBatch> {
    let file =
        fs::File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("build parquet reader")
        .build()
        .expect("build reader")
        .map(|batch| batch.expect("read record batch"))
        .collect()
}

fn int32_column<'a>(batch: &'a RecordBatch, name: &str) -> &'a Int32Array {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap_or_else(|| panic!("{name} must be Int32Array"))
}

fn date32_column<'a>(batch: &'a RecordBatch, name: &str) -> &'a Date32Array {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Date32Array>()
        .unwrap_or_else(|| panic!("{name} must be Date32Array"))
}

fn nullable(column: &Int32Array, row: usize) -> Option<i32> {
    column.is_valid(row).then(|| column.value(row))
}

fn read_selection_rows(out: &Path) -> Vec<SelectionRow> {
    let mut rows = Vec::new();
    for batch in read_batches(&out.join("training/cut_selection/iterations.parquet")) {
        let time = batch
            .column_by_name("selection_time_ms")
            .expect("missing column selection_time_ms")
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("selection_time_ms must be Float64Array");
        for i in 0..batch.num_rows() {
            let nullable_at = |name: &str| nullable(int32_column(&batch, name), i);
            rows.push(SelectionRow {
                iteration: int32_column(&batch, "iteration").value(i),
                pool_id: int32_column(&batch, "pool_id").value(i),
                stage_id: int32_column(&batch, "stage_id").value(i),
                node_id: nullable_at("node_id"),
                cuts_active_before: int32_column(&batch, "cuts_active_before").value(i),
                cuts_deactivated: nullable_at("cuts_deactivated"),
                cuts_reactivated: nullable_at("cuts_reactivated"),
                cuts_active_after: int32_column(&batch, "cuts_active_after").value(i),
                has_selection_time: time.is_valid(i),
                budget_evicted: nullable_at("budget_evicted"),
                active_after_budget: nullable_at("active_after_budget"),
                cuts_in_lp: nullable_at("cuts_in_lp"),
            });
        }
    }
    rows
}

fn read_convergence_cuts(out: &Path) -> Vec<(i32, i64, i32)> {
    let mut rows = Vec::new();
    for batch in read_batches(&out.join("training/convergence.parquet")) {
        let iteration = int32_column(&batch, "iteration");
        let removed = int32_column(&batch, "cuts_removed");
        let active = batch
            .column_by_name("cuts_active")
            .expect("missing column cuts_active")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("cuts_active must be Int64Array");
        rows.extend(
            (0..batch.num_rows()).map(|i| (iteration.value(i), active.value(i), removed.value(i))),
        );
    }
    rows
}

fn active_cuts_in_pool(out: &Path, pool: i32) -> i32 {
    let path = out.join(format!("policy/cuts/{pool:03}.bin"));
    let bytes =
        fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let stage_cuts = deserialize_stage_cuts(&bytes)
        .unwrap_or_else(|e| panic!("failed to decode {}: {e:?}", path.display()));
    i32::try_from(stage_cuts.cuts.iter().filter(|cut| cut.is_active).count()).unwrap()
}

fn run_selection_case(cut_selection: serde_json::Value) -> TempDir {
    let case = copy_of_1dtoy_training_six_iterations();
    rewrite_json(&case.path().join("config.json"), |config| {
        config["training"]["cut_selection"] = cut_selection;
    });
    let out = TempDir::new().unwrap();
    run_case(case.path(), out.path());
    out
}

fn assert_one_row_per_pool_and_iteration(rows: &[SelectionRow]) {
    let expected: Vec<(i32, i32)> = (1..=SELECTION_ITERATIONS)
        .flat_map(|iteration| (0..SELECTION_POOLS).map(move |pool| (iteration, pool)))
        .collect();
    let written: Vec<(i32, i32)> = rows
        .iter()
        .map(|row| (row.iteration, row.pool_id))
        .collect();
    assert_eq!(
        written, expected,
        "one row per (iteration, pool), ascending"
    );
    for row in rows {
        assert_eq!(row.stage_id, row.pool_id, "{row:?}");
        assert_eq!(row.node_id, Some(row.pool_id), "{row:?}");
    }
}

fn sum_by_pool(rows: &[SelectionRow], value: impl Fn(&SelectionRow) -> Option<i32>) -> Vec<i32> {
    (0..SELECTION_POOLS)
        .map(|pool| {
            rows.iter()
                .filter(|row| row.pool_id == pool)
                .filter_map(&value)
                .sum()
        })
        .collect()
}

#[test]
fn run_writes_one_selection_row_per_pool_and_iteration() {
    let out = run_selection_case(serde_json::json!({
        "selection": { "method": "level1", "check_frequency": SELECTION_CHECK_FREQUENCY },
        "max_active_per_stage": 2
    }));
    let rows = read_selection_rows(out.path());

    assert_one_row_per_pool_and_iteration(&rows);
    for row in &rows {
        let selected = row.is_interior() && row.is_check_iteration();
        assert_eq!(row.cuts_deactivated.is_some(), selected, "{row:?}");
        assert_eq!(row.cuts_reactivated.is_some(), selected, "{row:?}");
        assert_eq!(row.has_selection_time, selected, "{row:?}");
        assert_eq!(row.budget_evicted.is_some(), row.is_interior(), "{row:?}");
        assert_eq!(
            row.active_after_budget.is_some(),
            row.is_interior(),
            "{row:?}"
        );
        assert_eq!(
            row.cuts_active_after,
            row.cuts_active_before - row.cuts_deactivated.unwrap_or(0)
                + row.cuts_reactivated.unwrap_or(0),
            "{row:?}"
        );
        if let (Some(evicted), Some(kept)) = (row.budget_evicted, row.active_after_budget) {
            assert_eq!(kept, row.cuts_active_after - evicted, "{row:?}");
        }
        assert_eq!(row.cuts_in_lp, Some(row.final_active()), "{row:?}");
    }

    let deactivated = sum_by_pool(&rows, |row| row.cuts_deactivated);
    let off_schedule_evicted = sum_by_pool(&rows, |row| {
        row.budget_evicted.filter(|_| !row.is_check_iteration())
    });
    assert!(
        deactivated.iter().any(|&count| count > 0),
        "no selection pass deactivated a cut: deactivations per pool {deactivated:?}"
    );
    assert!(
        off_schedule_evicted.iter().any(|&count| count > 0),
        "the cap evicted nothing outside a selection iteration: evictions per pool \
         {off_schedule_evicted:?}"
    );

    for pool in 0..SELECTION_POOLS {
        let last = rows
            .iter()
            .find(|row| row.iteration == SELECTION_ITERATIONS && row.pool_id == pool)
            .unwrap();
        assert_eq!(
            active_cuts_in_pool(out.path(), pool),
            last.final_active(),
            "pool {pool}: active records of the policy against its row of the last iteration"
        );
    }
    let convergence = read_convergence_cuts(out.path());
    assert_eq!(
        i32::try_from(convergence.len()).unwrap(),
        SELECTION_ITERATIONS
    );
    for (iteration, cuts_active, cuts_removed) in convergence {
        let pools = || rows.iter().filter(|row| row.iteration == iteration);
        assert_eq!(
            cuts_active,
            i64::from(pools().map(SelectionRow::final_active).sum::<i32>()),
            "iteration {iteration}: cuts_active"
        );
        assert_eq!(
            cuts_removed,
            pools()
                .map(|row| row.cuts_deactivated.unwrap_or(0) + row.budget_evicted.unwrap_or(0))
                .sum::<i32>(),
            "iteration {iteration}: cuts_removed"
        );
    }
}

#[test]
fn run_with_only_a_budget_writes_the_selection_output() {
    let out = run_selection_case(serde_json::json!({ "max_active_per_stage": 2 }));
    let rows = read_selection_rows(out.path());

    assert_one_row_per_pool_and_iteration(&rows);
    for row in &rows {
        assert!(row.cuts_deactivated.is_none(), "{row:?}");
        assert!(row.cuts_reactivated.is_none(), "{row:?}");
        assert!(!row.has_selection_time, "{row:?}");
        assert_eq!(row.budget_evicted.is_some(), row.is_interior(), "{row:?}");
        assert_eq!(
            row.active_after_budget.is_some(),
            row.is_interior(),
            "{row:?}"
        );
    }
    let evicted = sum_by_pool(&rows, |row| row.budget_evicted);
    assert!(
        evicted.iter().any(|&count| count > 0),
        "the cap evicted nothing: evictions per pool {evicted:?}"
    );
}

#[test]
fn run_clears_fpha_hyperplanes_after_switching_to_constant_productivity() {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("deterministic/d07-fpha-computed"), case.path());
    let out = TempDir::new().unwrap();
    run_case(case.path(), out.path());
    assert!(
        out.path()
            .join("hydro_models/fpha_hyperplanes.parquet")
            .is_file()
    );

    rewrite_json(
        &case.path().join("system/hydro_production_models.json"),
        |models| {
            let range = &mut models["production_models"][0]["stage_ranges"][0];
            range["model"] = serde_json::json!("constant_productivity");
            range.as_object_mut().unwrap().remove("fpha_config");
        },
    );
    run_case(case.path(), out.path());

    assert_empty_file(&out.path().join("training/_SUCCESS"));
    assert!(!out.path().join("hydro_models").exists());
}

#[test]
fn warm_start_rerun_reads_the_policy_the_training_clear_keeps() {
    let case = copy_of_1dtoy_training_six_iterations();
    let out = TempDir::new().unwrap();
    run_case(case.path(), out.path());
    rewrite_json(&case.path().join("config.json"), |config| {
        config["policy"]["mode"] = serde_json::json!("warm_start");
    });

    run_case(case.path(), out.path());

    assert_empty_file(&out.path().join("training/_SUCCESS"));
}

/// A study that supplies its opening tree from a file runs although its
/// `historical_residuals` stages have no inflow history to build a library from.
#[test]
fn run_accepts_a_supplied_opening_tree_with_historical_residuals_stages() {
    let case = TempDir::new().unwrap();
    write_supplied_opening_tree_case(case.path());
    let out = TempDir::new().unwrap();

    novomodelo()
        .args(["run", case.path().to_str().unwrap()])
        .args(["--output", out.path().to_str().unwrap(), "--quiet"])
        .assert()
        .success()
        .stdout(predicate::str::contains("historical windows").not())
        .stdout(predicate::str::contains("V2.").not())
        .stderr(predicate::str::contains("historical windows").not())
        .stderr(predicate::str::contains("V2.").not());
}

/// Runs `case` with the provenance block printed and returns the run's stdout and
/// the `inflow` object of its `training/model_provenance.json`.
fn run_and_read_inflow_provenance(case: &Path) -> (String, serde_json::Value) {
    let out = TempDir::new().unwrap();
    let (stdout, _) = run_ok(&[
        "run",
        case.to_str().unwrap(),
        "--output",
        out.path().to_str().unwrap(),
    ]);
    let report: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.path().join("training/model_provenance.json")).unwrap(),
    )
    .unwrap();
    (stdout, report["inflow"].clone())
}

#[test]
fn a_supplied_correlation_on_an_estimated_path_is_reported_as_user_file() {
    let case = TempDir::new().unwrap();
    write_supplied_correlation_case(case.path());
    let (stdout, inflow) = run_and_read_inflow_provenance(case.path());
    assert!(
        stdout
            .lines()
            .any(|line| line == T.provenance_correlation("user_file")),
        "stdout must name the supplied correlation, got: {stdout}"
    );
    assert_eq!(inflow["estimation_path"], "full_estimation");
    assert_eq!(inflow["correlation_source"], "user_file");

    let control = TempDir::new().unwrap();
    copy_dir_recursive(
        &case_dir("deterministic/d26-estimated-par2"),
        control.path(),
    );
    rewrite_json(&control.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 1 }]);
    });
    let (stdout, inflow) = run_and_read_inflow_provenance(control.path());
    assert!(
        stdout
            .lines()
            .any(|line| line == T.provenance_correlation("estimated")),
        "stdout must name the estimated correlation, got: {stdout}"
    );
    assert_eq!(inflow["correlation_source"], "estimated");
}

// ── A failed run keeps the last whole checkpoint ──────────────────────────────

/// The deck of `infeasible_training_lp_exits_3_naming_stage_iteration_and_scenario`: with
/// the generic constraint's slack disabled and a thermal minimum of 20 MW, every stage-0
/// solve is infeasible.
fn make_training_lp_infeasible(case: &Path) {
    rewrite_json(
        &case.join("constraints/generic_constraints.json"),
        |constraints| {
            constraints["constraints"][0]["slack"] = serde_json::json!({ "enabled": false });
        },
    );
    rewrite_json(&case.join("system/thermals.json"), |thermals| {
        thermals["thermals"][0]["generation"]["min_mw"] = serde_json::json!(20.0);
    });
}

#[test]
fn a_failed_run_keeps_the_last_whole_checkpoint() {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(
        &case_dir("deterministic/d13-generic-constraint"),
        case.path(),
    );
    let healthy = TempDir::new().unwrap();
    copy_dir_recursive(case.path(), healthy.path());
    rewrite_json(&case.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 3 }]);
        config["policy"] =
            serde_json::json!({ "checkpointing": { "enabled": true, "interval_iterations": 1 } });
    });
    let out = TempDir::new().unwrap();
    run_case(case.path(), out.path());
    let policy_dir = out.path().join("policy");
    let whole = snapshot_files(&policy_dir);
    assert!(whole.contains_key(Path::new("manifest.bin")));

    rewrite_json(&case.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 6 }]);
        config["policy"]["mode"] = serde_json::json!("resume");
    });
    make_training_lp_infeasible(case.path());
    novomodelo()
        .args(["run", case.path().to_str().unwrap()])
        .args(["--output", out.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(3)
        .stderr(predicate::str::contains(T.lp_infeasible(0, 4, 0)))
        .stderr(predicate::str::contains("policy.partial"));

    assert_eq!(
        snapshot_files(&policy_dir),
        whole,
        "the policy directory is byte for byte what the first run wrote"
    );
    assert!(out.path().join("policy.partial/manifest.bin").is_file());

    fs::copy(
        healthy.path().join("system/thermals.json"),
        case.path().join("system/thermals.json"),
    )
    .unwrap();
    fs::copy(
        healthy.path().join("constraints/generic_constraints.json"),
        case.path().join("constraints/generic_constraints.json"),
    )
    .unwrap();
    novomodelo()
        .args(["run", case.path().to_str().unwrap()])
        .args(["--output", out.path().to_str().unwrap()])
        .assert()
        .success()
        .stdout(predicate::str::contains(T.policy_resume_loaded(0, 3)));
}

#[cfg(feature = "mpi")]
mod mpi {
    use std::process::Command;

    use super::common::i18n::{DiagnosticText, WarningValue};
    use super::common::mpiexec;
    use super::common::varying_external_deck::write_varying_external_deck;
    use super::*;

    /// Trains `examples/1dtoy` for three iterations with `forward_passes`
    /// forward passes, on two ranks under `launcher` or as a single process,
    /// and returns the output directory.
    fn train_1dtoy(launcher: Option<&Path>, forward_passes: u32, extra_args: &[&str]) -> TempDir {
        let case = TempDir::new().unwrap();
        copy_dir_recursive(&case_dir("1dtoy"), case.path());
        rewrite_json(&case.path().join("config.json"), |config| {
            config["training"]["selection"]["forward_passes"] = serde_json::json!(forward_passes);
            config["training"]["stopping_rules"] =
                serde_json::json!([{ "type": "iteration_limit", "limit": 3 }]);
            config["simulation"]["enabled"] = serde_json::json!(false);
        });
        let out = TempDir::new().unwrap();
        let binary = novomodelo();
        let mut command = match launcher {
            Some(launcher) => {
                let mut command = Command::new(launcher);
                command.args(["-n", "2"]).arg(binary.get_program());
                command
            }
            None => binary,
        };
        command
            .args(["run", case.path().to_str().unwrap()])
            .args(["--output", out.path().to_str().unwrap(), "--quiet"])
            .args(extra_args)
            .assert()
            .success();
        out
    }

    fn training_solve_counts(out: &Path) -> [u64; 4] {
        let metadata: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("training/metadata.json")).unwrap())
                .unwrap();
        ["total_lp_solves", "first_try", "retried", "failed"].map(|key| {
            metadata["solve_stats"][key]
                .as_u64()
                .unwrap_or_else(|| panic!("solve_stats.{key} must be a count: {metadata}"))
        })
    }

    /// Each iteration's `[lower_bound, upper_bound]` from
    /// `training/convergence.parquet`, as bits.
    fn bound_bits(out: &Path) -> Vec<[u64; 2]> {
        let file = fs::File::open(out.join("training/convergence.parquet")).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        let mut bounds = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            let bits = |name: &str| -> Vec<u64> {
                batch
                    .column_by_name(name)
                    .unwrap_or_else(|| panic!("convergence.parquet must have {name}"))
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap_or_else(|| panic!("{name} must be Float64"))
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            let (lower, upper) = (bits("lower_bound"), bits("upper_bound"));
            bounds.extend(lower.into_iter().zip(upper).map(|(l, u)| [l, u]));
        }
        bounds
    }

    #[test]
    fn training_solve_counts_do_not_scale_with_the_rank_count() {
        let single = training_solve_counts(train_1dtoy(None, 2, &[]).path());
        let two_ranks = training_solve_counts(train_1dtoy(Some(&mpiexec()), 2, &[]).path());

        assert_eq!(two_ranks, single, "[total, first_try, retried, failed]");
        let [total, first_try, retried, failed] = two_ranks;
        assert_eq!(first_try + retried + failed, total);
    }

    /// Five passes split 3 + 2, and the short rank needs two workers for its
    /// basis-store windows to differ from its trajectory windows.
    #[test]
    fn training_bounds_match_a_single_rank_when_ranks_hold_unequal_forward_passes() {
        let threads = ["--threads", "2"];
        let single = bound_bits(train_1dtoy(None, 5, &threads).path());
        let two_ranks = bound_bits(train_1dtoy(Some(&mpiexec()), 5, &threads).path());

        assert_eq!(single.len(), 3);
        assert_eq!(
            two_ranks, single,
            "[lower_bound, upper_bound] bits per iteration"
        );
    }

    #[test]
    fn training_matches_a_single_rank_on_a_moment_matched_tree_clamped_by_external_scenarios() {
        let case = TempDir::new().unwrap();
        copy_dir_recursive(
            &case_dir("deterministic/d56-external-authoritative"),
            case.path(),
        );
        write_varying_external_deck(case.path());
        let case_path = case.path().to_str().unwrap();

        let single = TempDir::new().unwrap();
        run_case(case.path(), single.path());

        let two_ranks = TempDir::new().unwrap();
        Command::new("timeout")
            .args(["-s", "KILL", "300"])
            .arg(mpiexec())
            .args(["-n", "2"])
            .arg(novomodelo().get_program())
            .args(["run", case_path])
            .args(["--output", two_ranks.path().to_str().unwrap(), "--quiet"])
            .assert()
            .success();

        let single_bounds = bound_bits(single.path());
        assert_eq!(
            single_bounds.len(),
            5,
            "one [lower_bound, upper_bound] row per iteration of the deck's iteration_limit"
        );
        assert_eq!(
            bound_bits(two_ranks.path()),
            single_bounds,
            "[lower_bound, upper_bound] bits per iteration"
        );
        assert_eq!(
            training_solve_counts(two_ranks.path()),
            training_solve_counts(single.path()),
            "[total, first_try, retried, failed]"
        );
    }

    #[test]
    fn setup_warnings_print_once_under_two_ranks() {
        let case = TempDir::new().unwrap();
        copy_dir_recursive(
            &case_dir("deterministic/d56-external-authoritative"),
            case.path(),
        );
        write_varying_external_deck(case.path());
        let case_path = case.path().to_str().unwrap();
        let clamp_warning = T
            .library_warning(
                "stochastic.tree.external_scenarios_below_branching_factor",
                &[
                    ("raw_scenarios", WarningValue::UInt(3)),
                    ("branching_factor", WarningValue::UInt(5)),
                    ("stage_id", WarningValue::Int(0)),
                ],
            )
            .unwrap_or_else(|| {
                "External scenarios: 3 raw scenarios < branching_factor 5; \
                 opening tree clamped to 3 openings"
                    .to_string()
            });
        let clamp_warnings = |stderr: &[u8]| {
            String::from_utf8_lossy(stderr)
                .lines()
                .filter(|line| line.contains(&clamp_warning))
                .count()
        };

        let single_out = TempDir::new().unwrap();
        let single = novomodelo()
            .env_remove("RUST_LOG")
            .args(["run", case_path])
            .args(["--output", single_out.path().to_str().unwrap(), "--quiet"])
            .assert()
            .success();

        let two_ranks_out = TempDir::new().unwrap();
        let two_ranks = Command::new("timeout")
            .env_remove("RUST_LOG")
            .args(["-s", "KILL", "300"])
            .arg(mpiexec())
            .args(["-n", "2"])
            .arg(novomodelo().get_program())
            .args(["run", case_path])
            .args([
                "--output",
                two_ranks_out.path().to_str().unwrap(),
                "--quiet",
            ])
            .assert()
            .success();

        let single_count = clamp_warnings(&single.get_output().stderr);
        assert!(
            single_count >= 1,
            "the deck must raise the external-scenario clamp warning"
        );
        assert_eq!(
            clamp_warnings(&two_ranks.get_output().stderr),
            single_count,
            "external-scenario clamp warnings on stderr, two ranks vs one process"
        );
    }

    const PROBE_PREFIX: &str = ".novomodelo-output-probe-";

    /// Launches `run <case> --output <output>` as one single-rank MPMD program per
    /// `(case, output)` pair, in rank order.
    fn run_mpmd(programs: &[(&Path, &Path)]) -> std::process::Output {
        let binary = novomodelo().get_program().to_owned();
        let mut command = Command::new("timeout");
        command.args(["-s", "KILL", "300"]).arg(mpiexec());
        for (rank, (case, output)) in programs.iter().enumerate() {
            if rank > 0 {
                command.arg(":");
            }
            command
                .args(["-n", "1"])
                .arg(&binary)
                .arg("run")
                .arg(case)
                .arg("--output")
                .arg(output)
                .args(["--threads", "1", "--quiet"]);
        }
        command.output().unwrap()
    }

    pub(crate) fn probe_entries(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(PROBE_PREFIX))
            .collect()
    }

    /// Every rank agreed on the refusal, so each leaves without abort and names
    /// its own directory.
    fn assert_refused(launched: &std::process::Output, outputs: [&Path; 2]) {
        let stderr = String::from_utf8_lossy(&launched.stderr);
        assert_eq!(launched.status.code(), Some(2), "launcher code\n{stderr}");
        for rank in 0..outputs.len() {
            let prefix = T.rank_prefix(rank);
            assert!(
                stderr.lines().any(|line| line == prefix),
                "{prefix}\n{stderr}"
            );
        }
        for dir in outputs {
            assert!(
                stderr.contains(&T.output_dir_not_shared(dir.display())),
                "no rank reported {} as unshared\n{stderr}",
                dir.display()
            );
        }
        assert!(!stderr.contains("MPI_Abort("), "{stderr}");
        assert_eq!(probe_entries(outputs[0]), Vec::<String>::new());
        for dir in outputs {
            assert!(
                !dir.join("training").exists(),
                "{} holds training",
                dir.display()
            );
        }
    }

    #[test]
    fn an_output_directory_a_rank_cannot_see_is_refused() {
        let case = TempDir::new().unwrap();
        copy_dir_recursive(&case_dir("1dtoy"), case.path());
        let [rank_0_output, rank_1_output] = [(); 2].map(|()| TempDir::new().unwrap());

        let launched = run_mpmd(&[
            (case.path(), rank_0_output.path()),
            (case.path(), rank_1_output.path()),
        ]);

        assert_refused(&launched, [rank_0_output.path(), rank_1_output.path()]);
    }

    #[test]
    fn only_runs_that_write_on_every_rank_check_the_output_directory() {
        let case = TempDir::new().unwrap();
        copy_dir_recursive(&case_dir("1dtoy"), case.path());
        rewrite_json(&case.path().join("config.json"), |config| {
            config["training"]["selection"]["forward_passes"] = serde_json::json!(2);
            config["training"]["stopping_rules"] =
                serde_json::json!([{ "type": "iteration_limit", "limit": 3 }]);
            config["simulation"]["enabled"] = serde_json::json!(false);
            config["exports"]["forward_passes"] = serde_json::json!(
                { "iterations": { "method": "every", "interval_iterations": 1 } }
            );
        });
        let [rank_0_output, rank_1_output] = [(); 2].map(|()| TempDir::new().unwrap());
        let exporting = run_mpmd(&[
            (case.path(), rank_0_output.path()),
            (case.path(), rank_1_output.path()),
        ]);
        assert_refused(&exporting, [rank_0_output.path(), rank_1_output.path()]);

        rewrite_json(&case.path().join("config.json"), |config| {
            config["exports"]
                .as_object_mut()
                .unwrap()
                .remove("forward_passes");
        });
        let [rank_0_output, rank_1_output] = [(); 2].map(|()| TempDir::new().unwrap());
        let training_only = run_mpmd(&[
            (case.path(), rank_0_output.path()),
            (case.path(), rank_1_output.path()),
        ]);
        assert!(
            training_only.status.success(),
            "{}",
            String::from_utf8_lossy(&training_only.stderr)
        );
        assert!(rank_0_output.path().join("training/_SUCCESS").is_file());
        for dir in [rank_0_output.path(), rank_1_output.path()] {
            assert_eq!(
                probe_entries(dir),
                Vec::<String>::new(),
                "{}",
                dir.display()
            );
        }
    }

    /// Every failure these tests cause is agreed on every rank, so the launcher
    /// returns that code with no `MPI_Abort` line and every rank's message reaches
    /// stderr. A failure one rank meets while its peers wait in a collective still
    /// aborts the job.
    mod exit_codes {
        use std::collections::BTreeMap;
        use std::fmt;
        use std::fs;
        use std::path::Path;
        use std::process::{Command, ExitStatus};

        use novomodelo_sddp::SimulationError;
        use novomodelo_sddp::simulation::assign_scenarios;
        use tempfile::TempDir;

        use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};

        use crate::common::i18n::{Active as T, ErrorText};
        use crate::common::{
            case_dir, copy_dir_recursive, make_valid_case, mpiexec, novomodelo, write_file,
        };
        use crate::{
            CONFIG_SIMULATION_ONLY_JSON, boundary_case, make_training_lp_infeasible,
            policy_mode_config, rewrite_json, run_case,
        };

        /// `timeout -s KILL` exits with 128 + SIGKILL when it kills the launcher.
        const KILLED_BY_TIMEOUT: i32 = 137;

        struct LauncherRun {
            ranks: u32,
            status: ExitStatus,
            requested: BTreeMap<usize, i32>,
            stderr: String,
            mpiexec_version: String,
        }

        impl fmt::Display for LauncherRun {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "{}\nlauncher under {} ranks: {}\nMPI_Abort code requested by each rank: {:?}\nstderr:\n{}",
                    self.mpiexec_version, self.ranks, self.status, self.requested, self.stderr
                )
            }
        }

        fn run_under_mpiexec(ranks: u32, case: &Path, out: &Path) -> LauncherRun {
            let output = Command::new("timeout")
                .args(["-s", "KILL", "300"])
                .arg(mpiexec())
                .args(["-n", &ranks.to_string()])
                .arg(novomodelo().get_program())
                .arg("run")
                .arg(case)
                .arg("--output")
                .arg(out)
                .args(["--threads", "1", "--quiet"])
                .output()
                .unwrap();
            launcher_run(ranks, &output, &case.display().to_string())
        }

        fn run_mpmd_under_mpiexec(programs: &[(&Path, &Path)]) -> LauncherRun {
            let output = super::run_mpmd(programs);
            let cases: Vec<String> = programs
                .iter()
                .map(|(case, _)| case.display().to_string())
                .collect();
            let ranks = u32::try_from(programs.len()).unwrap();
            launcher_run(ranks, &output, &cases.join(" : "))
        }

        fn launcher_run(ranks: u32, output: &std::process::Output, launched: &str) -> LauncherRun {
            let version = Command::new(mpiexec()).arg("--version").output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            let run = LauncherRun {
                ranks,
                status: output.status,
                requested: requested_abort_codes(&stderr),
                stderr,
                mpiexec_version: String::from_utf8_lossy(&version.stdout).into_owned(),
            };
            assert_ne!(
                run.status.code(),
                Some(KILLED_BY_TIMEOUT),
                "{launched} under {ranks} ranks ran past 300 s and was killed: a rank is stuck on the error\n{run}"
            );
            run
        }

        fn assert_rank_prefixes(run: &LauncherRun) {
            for rank in 0..run.ranks as usize {
                let prefix = T.rank_prefix(rank);
                assert!(
                    run.stderr.lines().any(|line| line == prefix),
                    "{prefix}\n{run}"
                );
            }
        }

        fn lines_containing(run: &LauncherRun, needle: &str) -> usize {
            run.stderr
                .lines()
                .filter(|line| line.contains(needle))
                .count()
        }

        /// The launcher returns `code`, no rank aborts, every rank prints its prefix,
        /// rank 0's own error names `marker`, and every other rank prints `peer`.
        fn assert_agreed(run: &LauncherRun, code: i32, marker: &str, peer: &str) {
            assert_eq!(run.status.code(), Some(code), "launcher code\n{run}");
            assert!(run.requested.is_empty(), "no rank aborts\n{run}");
            assert_rank_prefixes(run);
            assert!(
                run.stderr
                    .lines()
                    .any(|line| line.contains(marker) && !line.contains(peer)),
                "rank 0's own error naming {marker}\n{run}"
            );
            assert_eq!(
                lines_containing(run, peer),
                run.ranks as usize - 1,
                "one peer message per other rank\n{run}"
            );
        }

        /// Rank to code, from MPICH's `MPI_Abort(MPI_COMM_WORLD, N) - process R` lines.
        fn requested_abort_codes(stderr: &str) -> BTreeMap<usize, i32> {
            const CALL: &str = "MPI_Abort(MPI_COMM_WORLD, ";
            stderr
                .match_indices(CALL)
                .filter_map(|(at, _)| {
                    let (code, rest) = stderr[at + CALL.len()..].split_once(") - process ")?;
                    let rank: String = rest.chars().take_while(char::is_ascii_digit).collect();
                    Some((rank.parse().ok()?, code.parse().ok()?))
                })
                .collect()
        }

        #[test]
        fn exit_code_of_a_missing_required_file_under_two_and_four_ranks() {
            let case = TempDir::new().unwrap();
            make_valid_case(case.path(), None, None, None, None);
            fs::remove_file(case.path().join("system/buses.json")).unwrap();

            for ranks in [2, 4] {
                let out = TempDir::new().unwrap();
                let run = run_under_mpiexec(ranks, case.path(), out.path());
                assert_agreed(&run, 1, "buses.json", T::SETUP_PEER_FAILED);
            }
        }

        #[test]
        fn exit_code_of_a_case_file_one_rank_lacks_under_two_and_four_ranks() {
            let complete = TempDir::new().unwrap();
            make_valid_case(complete.path(), None, None, None, None);
            let lacking = TempDir::new().unwrap();
            copy_dir_recursive(complete.path(), lacking.path());
            fs::remove_file(lacking.path().join("system/buses.json")).unwrap();

            for cases in [
                vec![complete.path(), lacking.path()],
                vec![
                    complete.path(),
                    lacking.path(),
                    complete.path(),
                    complete.path(),
                ],
            ] {
                let out = TempDir::new().unwrap();
                let programs: Vec<(&Path, &Path)> =
                    cases.into_iter().map(|case| (case, out.path())).collect();
                let run = run_mpmd_under_mpiexec(&programs);
                assert_eq!(run.status.code(), Some(1), "launcher code\n{run}");
                assert!(run.requested.is_empty(), "no rank aborts\n{run}");
                assert_rank_prefixes(&run);
                assert!(
                    lines_containing(&run, "buses.json") >= 1,
                    "rank 1's own error naming buses.json\n{run}"
                );
                assert_eq!(
                    lines_containing(&run, T::SETUP_PEER_FAILED),
                    run.ranks as usize - 1,
                    "one peer message per other rank\n{run}"
                );
            }
        }

        #[test]
        fn exit_code_of_a_setup_refusal_every_rank_meets_under_two_and_four_ranks() {
            const FRAGMENT: &str = "training.selection.method = \"enumerated\"";

            let case = TempDir::new().unwrap();
            copy_dir_recursive(&case_dir("1dtoy"), case.path());
            rewrite_json(&case.path().join("config.json"), |config| {
                config["modeling"]["inflow_residual"] =
                    serde_json::json!({"distribution": "lognormal_3p"});
                config["training"]["selection"] = serde_json::json!({"method": "enumerated"});
            });
            rewrite_json(&case.path().join("stages.json"), |stages| {
                for stage in stages["stages"].as_array_mut().unwrap() {
                    stage["num_openings"] = serde_json::json!(1);
                }
            });

            let out = TempDir::new().unwrap();
            let single = novomodelo()
                .arg("run")
                .arg(case.path())
                .arg("--output")
                .arg(out.path())
                .arg("--quiet")
                .output()
                .unwrap();
            let single_stderr = String::from_utf8_lossy(&single.stderr);
            assert_eq!(single.status.code(), Some(1), "{single_stderr}");
            let per_rank = single_stderr
                .lines()
                .filter(|line| line.contains(FRAGMENT))
                .count();
            assert!(per_rank >= 1, "{single_stderr}");

            for ranks in [2, 4] {
                let out = TempDir::new().unwrap();
                let run = run_under_mpiexec(ranks, case.path(), out.path());
                assert_eq!(run.status.code(), Some(1), "launcher code\n{run}");
                assert!(run.requested.is_empty(), "no rank aborts\n{run}");
                assert_rank_prefixes(&run);
                assert_eq!(
                    lines_containing(&run, FRAGMENT),
                    ranks as usize * per_rank,
                    "every rank prints its own refusal\n{run}"
                );
                assert_eq!(lines_containing(&run, T::SETUP_PEER_FAILED), 0, "{run}");
            }
        }

        #[test]
        fn exit_code_of_a_nonexistent_case_path_under_two_and_four_ranks() {
            let case = Path::new("/nonexistent/path/that/does/not/exist");

            for ranks in [2, 4] {
                let out = TempDir::new().unwrap();
                let run = run_under_mpiexec(ranks, case, out.path());
                assert_agreed(&run, 2, &case.display().to_string(), T::SETUP_PEER_FAILED);
            }
        }

        #[test]
        fn exit_code_of_a_failed_pre_training_export_under_two_and_four_ranks() {
            let case = TempDir::new().unwrap();
            copy_dir_recursive(&case_dir("1dtoy"), case.path());

            for ranks in [2, 4] {
                let out = TempDir::new().unwrap();
                fs::create_dir_all(out.path().join("simulation/paths.parquet")).unwrap();
                let run = run_under_mpiexec(ranks, case.path(), out.path());
                assert_agreed(&run, 2, "paths.parquet", T::PRE_TRAINING_EXPORT_FAILED);
            }
        }

        #[test]
        fn exit_code_of_a_missing_policy_under_two_and_four_ranks() {
            let cases = [
                (
                    CONFIG_SIMULATION_ONLY_JSON.to_string(),
                    FullFcfLoadKind::SimulationOnly,
                ),
                (policy_mode_config("warm_start"), FullFcfLoadKind::WarmStart),
            ];
            for (config, kind) in cases {
                let case = TempDir::new().unwrap();
                copy_dir_recursive(&case_dir("1dtoy"), case.path());
                write_file(case.path(), "config.json", &config);
                for ranks in [2, 4] {
                    let out = TempDir::new().unwrap();
                    let run = run_under_mpiexec(ranks, case.path(), out.path());
                    assert_eq!(run.status.code(), Some(1), "launcher code\n{run}");
                    assert!(run.requested.is_empty(), "no rank aborts\n{run}");
                    assert_rank_prefixes(&run);
                    let missing = T.policy_load_error(&FullFcfLoadError::MissingPolicyDirectory {
                        kind,
                        path: out.path().join("./policy"),
                    });
                    assert_eq!(
                        lines_containing(&run, &missing),
                        ranks as usize,
                        "every rank reports its own missing policy\n{run}"
                    );
                    assert_eq!(lines_containing(&run, T::SETUP_PEER_FAILED), 0, "{run}");
                }
            }
        }

        #[test]
        fn exit_code_of_a_missing_boundary_policy_under_two_and_four_ranks() {
            let parent = TempDir::new().unwrap();
            let absent = parent.path().join("absent");
            let case = boundary_case(Some(&absent));

            for ranks in [2, 4] {
                let out = TempDir::new().unwrap();
                let run = run_under_mpiexec(ranks, case.path(), out.path());
                assert_agreed(&run, 1, &absent.display().to_string(), T::SETUP_PEER_FAILED);
            }
        }

        #[test]
        fn exit_code_of_a_failed_final_simulation_write_under_two_and_four_ranks() {
            let case = TempDir::new().unwrap();
            copy_dir_recursive(&case_dir("1dtoy"), case.path());
            rewrite_json(&case.path().join("config.json"), |config| {
                config["training"]["stopping_rules"] =
                    serde_json::json!([{ "type": "iteration_limit", "limit": 2 }]);
                config["simulation"]["selection"]["num_scenarios"] = serde_json::json!(4);
            });

            for ranks in [2, 4] {
                let out = TempDir::new().unwrap();
                fs::create_dir_all(out.path().join("simulation/scenario_summary.parquet.tmp"))
                    .unwrap();
                let run = run_under_mpiexec(ranks, case.path(), out.path());
                assert_agreed(&run, 2, "scenario_summary", T::PEER_FAILURE_MESSAGE);
                assert!(!out.path().join("simulation/_SUCCESS").exists(), "{run}");
            }
        }

        #[test]
        fn exit_code_of_an_infeasible_training_lp_under_two_and_four_ranks() {
            let case = TempDir::new().unwrap();
            copy_dir_recursive(
                &case_dir("deterministic/d13-generic-constraint"),
                case.path(),
            );
            make_training_lp_infeasible(case.path());

            for ranks in [2, 4] {
                let out = TempDir::new().unwrap();
                let run = run_under_mpiexec(ranks, case.path(), out.path());
                assert_eq!(run.status.code(), Some(3), "launcher code\n{run}");
                assert!(run.requested.is_empty(), "no rank aborts\n{run}");
                assert_rank_prefixes(&run);
                assert!(
                    run.stderr.contains(&T.lp_infeasible(0, 1, 0)),
                    "rank 0 left without its infeasibility diagnostic\n{run}"
                );
            }
        }

        #[test]
        fn exit_code_of_an_infeasible_simulation_lp_under_two_and_four_ranks() {
            const NUM_SCENARIOS: u32 = 2000;

            let case = TempDir::new().unwrap();
            copy_dir_recursive(
                &case_dir("deterministic/d13-generic-constraint"),
                case.path(),
            );
            let out = TempDir::new().unwrap();
            run_case(case.path(), out.path());
            make_training_lp_infeasible(case.path());
            rewrite_json(&case.path().join("config.json"), |config| {
                config["training"]["enabled"] = serde_json::json!(false);
                config["simulation"]["enabled"] = serde_json::json!(true);
                config["simulation"]["selection"] =
                    serde_json::json!({"method": "sampled", "num_scenarios": NUM_SCENARIOS});
            });

            for ranks in [2, 4] {
                let run = run_under_mpiexec(ranks, case.path(), out.path());
                assert_eq!(run.status.code(), Some(3), "launcher code\n{run}");
                assert!(run.requested.is_empty(), "no rank aborts\n{run}");
                assert_rank_prefixes(&run);
                for rank in 0..ranks as usize {
                    let first_scenario =
                        assign_scenarios(NUM_SCENARIOS, rank, ranks as usize).start;
                    assert!(
                        run.stderr
                            .contains(&T.simulation_error(&SimulationError::LpInfeasible {
                                scenario_id: first_scenario,
                                stage_id: 0,
                                solver_message: "LP infeasible".to_string(),
                            })),
                        "rank {rank} left without the infeasibility diagnostic of its first \
                         scenario {first_scenario}\n{run}"
                    );
                }
            }
        }
    }
}

/// Outputs that hold the run's wall-clock time or solver timings, so two runs of
/// the same inputs never write them identically.
const RUN_IDENTITY_OUTPUTS: [&str; 9] = [
    "policy/manifest.bin",
    "simulation/metadata.json",
    "simulation/solver/",
    "simulation/statistics/metadata.json",
    "training/convergence.parquet",
    "training/dictionaries/codes.json",
    "training/metadata.json",
    "training/solver/",
    "training/timing/",
];

fn result_outputs(output: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    snapshot_files(output)
        .into_iter()
        .filter(|(path, _)| {
            let path = path.to_str().unwrap();
            !RUN_IDENTITY_OUTPUTS
                .iter()
                .any(|identity| path.starts_with(identity))
        })
        .collect()
}

const LEGACY_TWIN_DECKS: [(&str, Generation); 13] = [
    (
        "crates/novomodelo-sddp/tests/fixtures/exited_plant_transit",
        Generation::PostStudyStagesKey,
    ),
    (
        "crates/novomodelo-sddp/tests/fixtures/travel_time_arc",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d44-travel-time-substage",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d45-travel-time-mixed-calendar",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d46-travel-time-chronological",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d47-travel-time-confluence",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d48-travel-time-ic-seed",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d49-travel-time-chronological-arrival",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d50-travel-time-plain-tributary-confluence",
        Generation::PostStudyStagesKey,
    ),
    (
        "examples/deterministic/d12-par-annual",
        Generation::InitialConditions,
    ),
    (
        "examples/deterministic/d37-anticipated-commissioning",
        Generation::InitialConditions,
    ),
    (
        "examples/deterministic/d38-dead-volume-filling",
        Generation::InitialConditions,
    ),
    (
        "examples/deterministic/d48-travel-time-ic-seed",
        Generation::InitialConditions,
    ),
];

/// Decks whose `post_study_stages_key` twin writes the `stages` key, which the
/// reader refuses, so the twin cannot run.
const REFUSED_KEY_TWINS: [&str; 2] = [
    "crates/novomodelo-sddp/tests/unswept_fixtures/dual_calendar_boundary",
    "examples/deterministic/d55-post-study-anticipated-lanes",
];

/// A legacy twin pads the water calendar rather than declaring it, so its
/// transit-bucket slots carry the date sentinel where the migrated deck carries
/// arrival dates. That difference, in those two fields of those slots only, is
/// accepted; every other field of every cut pool is compared exactly.
fn cut_pool_ignoring_transit_dates(pool: &mut StageCutsReadResult, what: &str) -> String {
    for slot in pool
        .entity_manifest
        .iter_mut()
        .filter(|slot| slot.entity_type == StateFamily::HydroTransitBucket.code())
    {
        for date in [&mut slot.interval_start, &mut slot.interval_end] {
            assert!(
                *date == ENTITY_SLOT_DATE_SENTINEL || decode_slot_date(*date).is_some(),
                "{what}: transit-bucket interval {date} is neither a date nor the sentinel"
            );
            *date = ENTITY_SLOT_DATE_SENTINEL;
        }
    }
    format!("{pool:?}")
}

const PROVENANCE_PATH: &str = "training/model_provenance.json";

fn post_study_water(outputs: &BTreeMap<PathBuf, Vec<u8>>) -> serde_json::Value {
    let provenance: serde_json::Value =
        serde_json::from_slice(&outputs[Path::new(PROVENANCE_PATH)]).unwrap();
    provenance["post_study"]["water"].clone()
}

/// A legacy twin without a declared water calendar takes the thermal one, which
/// the run pads to the deepest travel-time arc, where its migrated deck declares
/// the padded calendar. Returns the legacy calendar's own stage count when that
/// happens, `None` when both decks take their water calendar from one place.
fn legacy_water_from_thermal(
    migrated: &serde_json::Value,
    legacy: &serde_json::Value,
) -> Option<usize> {
    (legacy["origin"] == "thermal" && migrated["origin"] == "declared")
        .then(|| legacy["stages"].as_array().unwrap().len())
}

fn declares_padded_calendar(migrated: &serde_json::Value, legacy: &serde_json::Value) -> bool {
    let declared = migrated["stages"].as_array().unwrap();
    let own = legacy["stages"].as_array().unwrap();
    let padding = &legacy["padding"];
    let appended = if padding.is_null() {
        0
    } else {
        usize::try_from(padding["padded_stage_count"].as_u64().unwrap()).unwrap()
    };
    declared.len() == own.len() + appended
        && declared[..own.len()] == own[..]
        && declared[own.len()..]
            .iter()
            .all(|stage| stage["hours"] == padding["trailing_stage_hours"])
}

/// Where the legacy water calendar is the thermal one, the migrated calendar
/// must be it plus the stages its padding appends; with that checked, the two
/// water sections are equated and the rest of the file compared exactly.
fn provenance_agree(migrated: &[u8], legacy: &[u8]) -> bool {
    let [mut migrated, legacy]: [serde_json::Value; 2] =
        [migrated, legacy].map(|bytes| serde_json::from_slice(bytes).unwrap());
    let legacy_water = &legacy["post_study"]["water"];
    if legacy_water_from_thermal(&migrated["post_study"]["water"], legacy_water).is_some() {
        if !declares_padded_calendar(&migrated["post_study"]["water"], legacy_water) {
            return false;
        }
        migrated["post_study"]["water"] = legacy_water.clone();
    }
    migrated == legacy
}

fn in_transit_batch(bytes: &[u8]) -> RecordBatch {
    let mut file = tempfile::tempfile().unwrap();
    std::io::Write::write_all(&mut file, bytes).unwrap();
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("build parquet reader")
        .build()
        .expect("build reader")
        .map(|batch| batch.expect("read record batch"))
        .collect();
    arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
}

/// The legacy run dates only the arrivals inside the study and its own water
/// calendar, so a null legacy arrival date is accepted only on a row whose
/// `stage_id + lag` falls past both; every other cell is compared exactly.
fn in_transit_agree(migrated: &[u8], legacy: &[u8], legacy_water_stages: usize) -> bool {
    let [migrated, legacy] = [migrated, legacy].map(in_transit_batch);
    if migrated.schema() != legacy.schema() || migrated.num_rows() != legacy.num_rows() {
        return false;
    }
    let (stage_ids, lags) = (
        int32_column(&legacy, "stage_id"),
        int32_column(&legacy, "lag"),
    );
    let study_stages = stage_ids.iter().flatten().max().unwrap() + 1;
    let dated_stages = study_stages + i32::try_from(legacy_water_stages).unwrap();
    migrated.schema().fields().iter().all(|field| {
        let name = field.name();
        if name != "arrival_start_date" && name != "arrival_end_date" {
            return migrated.column_by_name(name) == legacy.column_by_name(name);
        }
        let (migrated_dates, legacy_dates) =
            (date32_column(&migrated, name), date32_column(&legacy, name));
        (0..legacy_dates.len()).all(|row| {
            let same = match (migrated_dates.is_valid(row), legacy_dates.is_valid(row)) {
                (true, true) => migrated_dates.value(row) == legacy_dates.value(row),
                (migrated_valid, legacy_valid) => migrated_valid == legacy_valid,
            };
            same || (legacy_dates.is_null(row)
                && stage_ids.value(row) + lags.value(row) >= dated_stages)
        })
    })
}

fn twin_outputs_agree(
    path: &Path,
    migrated: &[u8],
    legacy: &[u8],
    legacy_water_stages: Option<usize>,
) -> bool {
    let path_str = path.to_str().unwrap();
    if path == Path::new(PROVENANCE_PATH) {
        return provenance_agree(migrated, legacy);
    }
    if let Some(stages) = legacy_water_stages
        && (path.starts_with("simulation/in_transit")
            || path == Path::new("simulation/statistics/in_transit.parquet"))
    {
        return in_transit_agree(migrated, legacy, stages);
    }
    if !path.starts_with("policy/cuts") || path.extension().is_none_or(|ext| ext != "bin") {
        return migrated == legacy;
    }
    let [migrated, legacy] = [migrated, legacy].map(|bytes| {
        let mut pool = deserialize_stage_cuts(bytes)
            .unwrap_or_else(|e| panic!("failed to decode {path_str}: {e:?}"));
        cut_pool_ignoring_transit_dates(&mut pool, path_str)
    });
    migrated == legacy
}

fn deck_copy(deck_key: &str) -> TempDir {
    let case = TempDir::new().unwrap();
    let repository_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    copy_dir_recursive(&repository_root.join(deck_key), case.path());
    case
}

fn run_twin_side(
    deck_key: &str,
    generation: Generation,
    legacy: bool,
) -> BTreeMap<PathBuf, Vec<u8>> {
    let case = deck_copy(deck_key);
    if legacy {
        materialize_twin(generation, deck_key, case.path())
            .unwrap_or_else(|e| panic!("{deck_key} {generation:?}: {e}"));
    }
    rewrite_json(&case.path().join("config.json"), |config| {
        config["simulation"] = serde_json::json!({
            "enabled": true,
            "selection": { "method": "sampled", "num_scenarios": 1 }
        });
    });
    let output = TempDir::new().unwrap();
    let run = novomodelo()
        .args(["run", case.path().to_str().unwrap()])
        .args(["--output", output.path().to_str().unwrap(), "--quiet"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{deck_key} {generation:?} (legacy twin: {legacy}): {}",
        String::from_utf8_lossy(&run.stderr)
    );
    result_outputs(output.path())
}

#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "runs the CLI twice for each legacy-twin deck; pass --features slow-tests"
)]
fn legacy_twin_writes_the_outputs_of_its_migrated_deck() {
    let mut first_generation: Vec<&str> = LEGACY_TWIN_DECKS
        .iter()
        .filter(|(_, generation)| *generation == Generation::PostStudyStagesKey)
        .map(|(deck_key, _)| *deck_key)
        .chain(REFUSED_KEY_TWINS)
        .collect();
    first_generation.sort_unstable();
    assert_eq!(
        first_generation,
        deck_keys(Generation::PostStudyStagesKey),
        "every first-generation overlay must have a row or be in REFUSED_KEY_TWINS"
    );
    for deck_key in REFUSED_KEY_TWINS {
        let case = deck_copy(deck_key);
        materialize_twin(Generation::PostStudyStagesKey, deck_key, case.path())
            .unwrap_or_else(|e| panic!("{deck_key}: {e}"));
        let post_study: serde_json::Value =
            serde_json::from_slice(&fs::read(case.path().join("post_study_stages.json")).unwrap())
                .unwrap();
        assert!(
            post_study.get("stages").is_some(),
            "{deck_key}: its twin no longer writes the `stages` key, so drop it from REFUSED_KEY_TWINS"
        );
    }

    for (deck_key, generation) in LEGACY_TWIN_DECKS {
        let [migrated, legacy] =
            [false, true].map(|legacy| run_twin_side(deck_key, generation, legacy));

        for compared in ["policy/cuts/", "simulation/"] {
            assert!(
                migrated
                    .keys()
                    .any(|path| path.to_str().unwrap().starts_with(compared)),
                "{deck_key} {generation:?}: the comparison has no power unless it covers {compared}"
            );
        }
        assert!(
            migrated.keys().eq(legacy.keys()),
            "{deck_key} {generation:?}: output files: migrated {:?}, legacy {:?}",
            migrated.keys().collect::<Vec<_>>(),
            legacy.keys().collect::<Vec<_>>()
        );
        let legacy_water_stages =
            legacy_water_from_thermal(&post_study_water(&migrated), &post_study_water(&legacy));
        let differing: Vec<_> = migrated
            .iter()
            .filter(|(path, bytes)| {
                !twin_outputs_agree(path, bytes, &legacy[*path], legacy_water_stages)
            })
            .map(|(path, _)| path)
            .collect();
        assert!(
            differing.is_empty(),
            "{deck_key} {generation:?}: outputs differ: {differing:?}"
        );
        eprintln!("compared {deck_key} {generation:?}");
    }
}

const BOUNDARY_DECK: &str = "crates/novomodelo-sddp/tests/unswept_fixtures/dual_calendar_boundary";
const BOUNDARY_RECONCILIATION_PATH: &str = "training/boundary_reconciliation.json";

fn boundary_case(boundary_policy: Option<&Path>) -> TempDir {
    let case = deck_copy(BOUNDARY_DECK);
    rewrite_json(&case.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{ "type": "iteration_limit", "limit": 1 }]);
        config["simulation"] = serde_json::json!({ "enabled": false });
        match boundary_policy {
            Some(policy) => {
                config["policy"]["boundary"]["path"] = serde_json::json!(policy.to_str().unwrap());
            }
            None => {
                config["policy"].as_object_mut().unwrap().remove("boundary");
            }
        }
    });
    case
}

fn boundary_source_policy(case: &Path) -> PathBuf {
    let output = case.join("output");
    run_case(case, &output);
    output.join("policy")
}

fn reconciliation_file(output: &Path) -> Vec<u8> {
    fs::read(output.join(BOUNDARY_RECONCILIATION_PATH)).unwrap()
}

#[test]
fn boundary_reconciliation_file_matches_validate_json() {
    let source = boundary_case(None);
    let target = boundary_case(Some(&boundary_source_policy(source.path())));
    let output = TempDir::new().unwrap();
    run_case(target.path(), output.path());

    let written: serde_json::Value =
        serde_json::from_slice(&reconciliation_file(output.path())).unwrap();
    assert_eq!(written["boundary_date"], "2024-07-01");
    assert_eq!(written["report"]["reconciled"], true);
    assert!(
        !written["report"]["transit_bucket_mapping"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let validated = novomodelo()
        .args(["validate", target.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(validated.status.success());
    let validated: serde_json::Value = serde_json::from_slice(&validated.stdout).unwrap();
    assert_eq!(
        written,
        serde_json::json!({
            "boundary_date": validated["boundary_date"],
            "report": validated["report"],
        })
    );
}

#[test]
fn boundary_reconciliation_file_is_absent_without_a_boundary() {
    let case = boundary_case(None);
    let output = TempDir::new().unwrap();
    run_case(case.path(), output.path());

    assert!(output.path().join("training/_SUCCESS").is_file());
    assert!(!output.path().join(BOUNDARY_RECONCILIATION_PATH).exists());
}

#[test]
fn boundary_reconciliation_file_ignores_hydro_declaration_order() {
    let source = boundary_case(None);
    let policy = boundary_source_policy(source.path());
    let declared = boundary_case(Some(&policy));
    let reversed = boundary_case(Some(&policy));
    rewrite_json(&reversed.path().join("system/hydros.json"), |hydros| {
        hydros["hydros"].as_array_mut().unwrap().reverse();
    });

    let [declared_file, reversed_file] = [&declared, &reversed].map(|case| {
        let output = TempDir::new().unwrap();
        run_case(case.path(), output.path());
        reconciliation_file(output.path())
    });

    assert!(!declared_file.is_empty());
    assert_eq!(declared_file, reversed_file);
}

fn strip_entity_manifests(policy: &Path) {
    for entry in fs::read_dir(policy.join("cuts")).unwrap() {
        let path = entry.unwrap().path();
        let pool = deserialize_stage_cuts(&fs::read(&path).unwrap()).unwrap();
        let cuts: Vec<PolicyCutRecord<'_>> = pool
            .cuts
            .iter()
            .map(|cut| PolicyCutRecord {
                slot_index: cut.slot_index,
                iteration: cut.iteration,
                forward_pass_index: cut.forward_pass_index,
                intercept: cut.intercept,
                coefficients: &cut.coefficients,
                is_active: cut.is_active,
                scored: cut.scored,
                active_count: cut.active_count,
                last_active_iteration: cut.last_active_iteration,
            })
            .collect();
        let payload = StageCutsPayload {
            stage_id: pool.stage_id,
            state_dimension: pool.state_dimension,
            capacity: pool.capacity,
            warm_start_count: pool.warm_start_count,
            cuts: &cuts,
            populated_count: pool.populated_count,
            entity_manifest: &[],
            cost_scale_factor: pool.cost_scale_factor.unwrap(),
            node_id: pool.node_id,
            graph_stage_id: pool.graph_stage_id,
            priced_state_date: pool.priced_state_date,
        };
        fs::write(&path, serialize_stage_cuts(&payload)).unwrap();
    }
}

#[test]
fn boundary_reconciliation_file_reports_a_dimension_only_load_without_an_entity_manifest() {
    let source = boundary_case(None);
    let policy = boundary_source_policy(source.path());
    strip_entity_manifests(&policy);
    let target = boundary_case(Some(&policy));
    let output = TempDir::new().unwrap();
    run_case(target.path(), output.path());

    let written: serde_json::Value =
        serde_json::from_slice(&reconciliation_file(output.path())).unwrap();
    assert_eq!(written["boundary_date"], "2024-07-01");
    assert_eq!(written["report"]["reconciled"], false);
    assert_eq!(
        written["report"]["transit_bucket_mapping"],
        serde_json::json!([])
    );

    let validated = novomodelo()
        .args(["validate", target.path().to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(validated.status.success());
    let validated: serde_json::Value = serde_json::from_slice(&validated.stdout).unwrap();
    assert_eq!(written["report"], validated["report"]);
}

fn sample_cut_pool() -> StageCutsReadResult {
    StageCutsReadResult {
        stage_id: 1,
        state_dimension: 3,
        capacity: 4,
        warm_start_count: 0,
        populated_count: 1,
        cuts: vec![OwnedPolicyCutRecord {
            slot_index: 0,
            iteration: 1,
            forward_pass_index: 0,
            intercept: 10.0,
            coefficients: vec![1.0, 2.0, 3.0],
            is_active: true,
            scored: false,
            active_count: None,
            last_active_iteration: None,
        }],
        entity_manifest: vec![
            EntitySlot::storage(12, true),
            EntitySlot::transit_bucket(3, 1, true).with_interval(20_240_301, 20_240_331),
            EntitySlot::anticipated(7, 1, true).with_interval(20_240_501, 20_240_601),
        ],
        cost_scale_factor: Some(1.0),
        node_id: 0,
        graph_stage_id: 1,
        priced_state_date: 20_240_331,
    }
}

#[test]
fn twin_cut_comparison_ignores_only_transit_bucket_dates() {
    type Mutation = fn(&mut StageCutsReadResult);
    let normalized =
        |mut pool: StageCutsReadResult| cut_pool_ignoring_transit_dates(&mut pool, "pool");
    let reference = normalized(sample_cut_pool());

    let mut padded = sample_cut_pool();
    padded.entity_manifest[1] = EntitySlot::transit_bucket(3, 1, true);
    assert_eq!(normalized(padded), reference);

    let mutations: [(&str, Mutation); 4] = [
        ("coefficient", |pool| pool.cuts[0].coefficients[1] += 1e-9),
        ("intercept", |pool| pool.cuts[0].intercept += 1e-9),
        ("anticipated interval", |pool| {
            pool.entity_manifest[2].interval_start = ENTITY_SLOT_DATE_SENTINEL;
        }),
        ("transit subindex", |pool| {
            pool.entity_manifest[1].subindex = 2;
        }),
    ];
    for (name, mutate) in mutations {
        let mut pool = sample_cut_pool();
        mutate(&mut pool);
        assert_ne!(
            normalized(pool),
            reference,
            "the {name} mutation must be detected"
        );
    }
}

#[test]
#[should_panic(expected = "neither a date nor the sentinel")]
fn twin_cut_comparison_rejects_a_malformed_transit_date() {
    let mut pool = sample_cut_pool();
    pool.entity_manifest[1].interval_end = 13;
    cut_pool_ignoring_transit_dates(&mut pool, "pool");
}
