//! Crate-internal test fixture builders shared across this crate's unit tests
//! and reachable from `tests/` integration binaries and downstream crates'
//! tests via the `test-support` feature. Compiles only under `cfg(test)` or
//! that feature; must never be enabled in a production build.
//!
//! Entity builders, `ParsedData` skeletons, `Config` variants, input-file
//! writers, the minimal-case corpus, output fixtures, stats-parser templates
//! and the policy checkpoint record defaults. Single-use helpers stay in their
//! own module's `mod tests` block to keep the blast radius small.
//!
//! Builders returning the crate-private `ParsedData` (`base_parsed_data`,
//! `make_data`, `make_data_5b`, `make_data_estimation`) are additionally
//! gated `#[cfg(test)]`, since no `test-support`-feature-only caller outside
//! this crate's own `#[cfg(test)]` modules can name that type.

#![allow(
    clippy::doc_markdown,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
#[cfg(test)]
use novomodelo_core::initial_conditions::InitialConditions;
use novomodelo_core::{
    CorrelationGroup, CorrelationModel, EntityId, HorizonGraph, SeasonMap, TailraceFlow,
    entities::{
        Bus, ContractType, DeficitSegment, EnergyContract, Hydro, HydroGenerationModel,
        HydroPenalties, HydroUnitGroup, Line, NonControllableSource, PumpingStation, Thermal,
    },
    penalty::GlobalPenaltyDefaults,
    temporal::{
        Block, BlockMode, NoiseMethod, PolicyGraphType, ScenarioSourceConfig, Stage,
        StageRiskConfig, StageStateConfig,
    },
};

use crate::{
    CaseArtifacts, CheckpointManifest, FORMAT_VERSION, GraphManifest, InflowArCoefficientRow,
    InflowHistoryRow, LoadError, OwnedPolicyCutRecord, PolicyCutRecord, ProducerBlock,
    SOFTWARE_NAME, SOFTWARE_VERSION, STAGE_CUTS_GRAPH_STAGE_ID_SENTINEL,
    STAGE_CUTS_NODE_ID_SENTINEL, STAGE_CUTS_PRICED_STATE_DATE_SENTINEL, SeasonManifest,
    StageCutsPayload, StateHistory, ValidationContext,
    config::Config,
    extensions::{FphaHyperplaneRow, HydroGeometryRow},
    parse_config, parse_inflow_ar_coefficients,
    scenarios::EstimationPath,
    stages::{PostStudyCalendars, StagesData, parse_stages},
    validate_structure,
};
#[cfg(test)]
use crate::{
    InflowSeasonalStatsRow,
    legacy::post_study_stages::PostStudyFormat,
    validation::schema::{BoundaryFormat, ParsedData},
};
use parquet::arrow::ArrowWriter;
use std::fmt::Debug;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use tempfile::{NamedTempFile, TempDir};

/// The `NaiveDate` for a calendar-valid `(year, month, day)` triple.
///
/// # Panics
///
/// Never for the literal triples the builders below pass.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: every call site below passes a calendar-valid literal triple, so
// `from_ymd_opt` cannot return `None`.
pub fn date(year: i32, month: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(year, month, day).expect("caller passes a calendar-valid triple")
}

// ── Parquet fixture writers ───────────────────────────────────────────────────

/// A temporary parquet file holding `batch`.
///
/// # Panics
///
/// If the test host cannot create, reopen, or write to a temporary file.
#[must_use]
pub fn write_parquet(batch: &RecordBatch) -> NamedTempFile {
    write_parquet_batches(std::slice::from_ref(batch))
}

/// A temporary parquet file holding `batches` as consecutive row groups.
///
/// # Panics
///
/// If `batches` is empty, or if the test host cannot create, reopen, or write
/// to a temporary file.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: a failure here means the test host cannot create a temporary
// file — an environment fault, not a fixture condition.
pub fn write_parquet_batches(batches: &[RecordBatch]) -> NamedTempFile {
    assert!(!batches.is_empty(), "must provide at least one batch");
    let tmp = NamedTempFile::new().expect("tempfile");
    let mut writer = ArrowWriter::try_new(tmp.reopen().expect("reopen"), batches[0].schema(), None)
        .expect("ArrowWriter");
    for batch in batches {
        writer.write(batch).expect("write batch");
    }
    writer.close().expect("close writer");
    tmp
}

// ── Stats-parser fixtures ─────────────────────────────────────────────────────

/// A four-column seasonal-stats record batch: an id column, `stage_id`, a
/// mean column and a std column, with the id/mean/std column names supplied
/// by the caller so one builder serves the inflow, load and NCS parsers.
///
/// # Panics
///
/// If `ids`, `stage_ids`, `means` and `stds` do not share one length — a
/// defect in the calling test.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: the arrays are built from the caller's own slices and the
// schema from the caller's own names, so a `try_new` failure means the
// slices have mismatched lengths — a defect in the calling test.
pub fn make_stats_batch(
    id_column: &str,
    mean_column: &str,
    std_column: &str,
    ids: &[i32],
    stage_ids: &[i32],
    means: &[f64],
    stds: &[f64],
) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new(id_column, DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new(mean_column, DataType::Float64, false),
        Field::new(std_column, DataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(Int32Array::from(stage_ids.to_vec())),
            Arc::new(Float64Array::from(means.to_vec())),
            Arc::new(Float64Array::from(stds.to_vec())),
        ],
    )
    .expect("caller's slices share one length")
}

/// Assert that `err` is a [`LoadError::SchemaError`] whose `field` contains
/// `field_substr`, and — when given — whose reason text contains
/// `message_substr`.
fn assert_schema_error_shape(err: &LoadError, field_substr: &str, message_substr: Option<&str>) {
    assert!(
        matches!(err, LoadError::SchemaError { .. }),
        "expected SchemaError, got: {err:?}"
    );
    if let LoadError::SchemaError { field, .. } = err {
        assert!(
            field.contains(field_substr),
            "field should contain '{field_substr}', got: {field}"
        );
        if let Some(expected) = message_substr {
            let message = err.schema_message();
            assert!(
                message.as_deref().is_some_and(|m| m.contains(expected)),
                "message should mention '{expected}', got: {message:?}"
            );
        }
    }
}

/// Assert that `parse` accepts a valid four-row batch built from
/// `id_column`/`mean_column`/`std_column` and sorts it by `(id, stage)`,
/// extracting `(id, stage_id, mean, std)` from each parsed row via
/// `extract`.
///
/// # Panics
///
/// If `parse` rejects the batch, or the parsed rows do not match the
/// expected sort order or the first row's mean/std.
#[allow(clippy::expect_used)]
// Rationale: `parse` is handed a batch this helper just built and wrote
// itself, so a rejection means the parser under test is broken, not a
// fixture condition the caller can supply differently.
pub fn assert_stats_happy_path<T>(
    parse: impl Fn(&Path) -> Result<Vec<T>, LoadError>,
    id_column: &str,
    mean_column: &str,
    std_column: &str,
    extract: impl Fn(&T) -> (i32, i32, f64, f64),
) {
    let batch = make_stats_batch(
        id_column,
        mean_column,
        std_column,
        &[3, 1, 3, 1],
        &[1, 0, 0, 1],
        &[0.5, 0.3, 0.45, 0.35],
        &[0.05, 0.03, 0.045, 0.035],
    );
    let tmp = write_parquet(&batch);
    let rows = parse(tmp.path()).expect("fixture batch built above must parse");

    assert_eq!(rows.len(), 4);
    let keys: Vec<(i32, i32)> = rows
        .iter()
        .map(|row| {
            let (id, stage, ..) = extract(row);
            (id, stage)
        })
        .collect();
    assert_eq!(keys, vec![(1, 0), (1, 1), (3, 0), (3, 1)]);

    let (_, _, mean, std) = extract(&rows[0]);
    assert!((mean - 0.3).abs() < 1e-10);
    assert!((std - 0.03).abs() < 1e-10);
}

/// Assert that `parse` rejects a batch missing `mean_column`: a
/// [`LoadError::SchemaError`] whose `field` names it and whose reason text
/// says the column is missing.
///
/// # Panics
///
/// If `parse` accepts the batch, or the rejection is not the expected
/// [`LoadError::SchemaError`] shape.
#[allow(clippy::expect_used)]
// Rationale: the batch this helper builds always omits `mean_column`, so a
// non-error result means the parser under test is broken, not a fixture
// condition the caller can supply differently.
pub fn assert_stats_missing_column<T: Debug>(
    parse: impl Fn(&Path) -> Result<Vec<T>, LoadError>,
    id_column: &str,
    mean_column: &str,
    std_column: &str,
) {
    let schema = Arc::new(Schema::new(vec![
        Field::new(id_column, DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new(std_column, DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1_i32])),
            Arc::new(Int32Array::from(vec![0_i32])),
            Arc::new(Float64Array::from(vec![0.5])),
        ],
    )
    .expect("literal single-row arrays share one length");
    let tmp = write_parquet(&batch);
    let err = parse(tmp.path()).expect_err("batch omitting the mean column must be rejected");
    assert_schema_error_shape(&err, mean_column, Some("missing required column"));
}

/// Assert that `parse` rejects a single row whose std is negative: a
/// [`LoadError::SchemaError`] whose `field` names `std_column`.
///
/// # Panics
///
/// If `parse` accepts the batch, or the rejection is not the expected
/// [`LoadError::SchemaError`] shape.
#[allow(clippy::expect_used)]
// Rationale: the batch this helper builds always carries a negative std, so
// a non-error result means the parser under test is broken, not a fixture
// condition the caller can supply differently.
pub fn assert_stats_negative_std<T: Debug>(
    parse: impl Fn(&Path) -> Result<Vec<T>, LoadError>,
    id_column: &str,
    mean_column: &str,
    std_column: &str,
) {
    let batch = make_stats_batch(
        id_column,
        mean_column,
        std_column,
        &[1],
        &[0],
        &[0.5],
        &[-0.5],
    );
    let tmp = write_parquet(&batch);
    let err = parse(tmp.path()).expect_err("negative std must be rejected");
    assert_schema_error_shape(&err, std_column, None);
}

/// Assert that `parse` rejects a single row whose mean is NaN: a
/// [`LoadError::SchemaError`] whose `field` names `mean_column`.
///
/// # Panics
///
/// If `parse` accepts the batch, or the rejection is not the expected
/// [`LoadError::SchemaError`] shape.
#[allow(clippy::expect_used)]
// Rationale: the batch this helper builds always carries a NaN mean, so a
// non-error result means the parser under test is broken, not a fixture
// condition the caller can supply differently.
pub fn assert_stats_nan_mean<T: Debug>(
    parse: impl Fn(&Path) -> Result<Vec<T>, LoadError>,
    id_column: &str,
    mean_column: &str,
    std_column: &str,
) {
    let batch = make_stats_batch(
        id_column,
        mean_column,
        std_column,
        &[1],
        &[0],
        &[f64::NAN],
        &[0.5],
    );
    let tmp = write_parquet(&batch);
    let err = parse(tmp.path()).expect_err("NaN mean must be rejected");
    assert_schema_error_shape(&err, mean_column, None);
}

/// Assert that `parse` accepts an empty batch and returns an empty vector.
///
/// # Panics
///
/// If `parse` rejects the empty batch, or returns a non-empty vector.
#[allow(clippy::expect_used)]
// Rationale: the batch this helper builds carries zero rows over a valid
// schema, so a rejection means the parser under test is broken, not a
// fixture condition the caller can supply differently.
pub fn assert_stats_empty_file<T>(
    parse: impl Fn(&Path) -> Result<Vec<T>, LoadError>,
    id_column: &str,
    mean_column: &str,
    std_column: &str,
) {
    let batch = make_stats_batch(id_column, mean_column, std_column, &[], &[], &[], &[]);
    let tmp = write_parquet(&batch);
    let rows = parse(tmp.path()).expect("empty batch must parse");
    assert!(rows.is_empty());
}

// ── JSON fixture writer ───────────────────────────────────────────────────────

/// A temporary file holding `content`.
///
/// # Panics
///
/// If the test host cannot create or write to a temporary file.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: a failure here means the test host cannot write a temporary
// file — an environment fault, not a fixture condition.
pub fn write_json(content: &str) -> NamedTempFile {
    let mut tmp = NamedTempFile::new().expect("tempfile");
    tmp.write_all(content.as_bytes()).expect("write JSON");
    tmp
}

// ── Minimal case corpus ───────────────────────────────────────────────────────

/// config.json: `training.stopping_rules[].type` = "iteration_limit",
/// field name is "limit" (not "max_iterations").
pub const VALID_CONFIG_JSON: &str = r#"{
        "training": {
            "selection": {"method": "sampled", "forward_passes": 10},
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ]
        }
    }"#;

/// penalties.json: top-level keys are "bus", "line", "hydro",
/// "non_controllable_source". Under "bus": "deficit_segments" (not
/// "segments") and "excess_cost". Under each segment: "cost" (not
/// "cost_per_mwh"). Under "line": "exchange_cost". Under "hydro": plain
/// field names without unit suffixes. Under "non_controllable_source":
/// "curtailment_cost". See src/penalties.rs for the raw serde types.
pub const VALID_PENALTIES_JSON: &str = r#"{
        "bus": {
            "deficit_segments": [
                { "depth_mw": 500.0, "cost": 1000.0 },
                { "depth_mw": null,  "cost": 5000.0 }
            ],
            "excess_cost": 100.0
        },
        "line": { "exchange_cost": 2.0 },
        "hydro": {
            "spillage_cost": 0.01,
            "turbined_cost": 0.05,
            "diversion_cost": 0.1,
            "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
        },
        "non_controllable_source": { "curtailment_cost": 0.005 }
    }"#;

/// Every penalty cost key with whether 0 is in its range, written by hand so
/// tests never derive the expected range from the code under test.
pub const PENALTY_RANGE_ORACLE: [(&str, bool); 20] = [
    ("excess_cost", false),
    ("exchange_cost", false),
    ("curtailment_cost", true),
    ("spillage_cost", true),
    ("turbined_cost", true),
    ("diversion_cost", true),
    ("storage_violation_below_cost", false),
    ("filling_target_violation_cost", false),
    ("turbined_violation_below_cost", false),
    ("outflow_violation_below_cost", false),
    ("outflow_violation_above_cost", false),
    ("generation_violation_below_cost", false),
    ("fpha_violation_cost", false),
    ("evaporation_violation_cost", false),
    ("water_withdrawal_violation_cost", false),
    ("water_withdrawal_violation_pos_cost", false),
    ("water_withdrawal_violation_neg_cost", false),
    ("evaporation_violation_pos_cost", false),
    ("evaporation_violation_neg_cost", false),
    ("inflow_nonnegativity_cost", false),
];

/// stages.json: `target_id` in transitions must be an integer (not null).
/// For a single-stage finite horizon we omit transitions entirely.
/// Only mandatory per-stage fields: id, start_date, end_date, blocks,
/// num_openings. season_id, block_mode, state_variables, risk_measure,
/// sampling_method all have serde defaults and are optional.
pub const VALID_STAGES_JSON: &str = r#"{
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
            }
        ]
    }"#;

/// Minimal valid `initial_conditions.json`.
pub const VALID_INITIAL_CONDITIONS_JSON: &str = r#"{
        "storage": [],
        "filling_storage": []
    }"#;

/// buses.json: mandatory fields are "id" and "name" only.
/// "base_kv" does not exist in the actual Bus raw type.
pub const VALID_BUSES_JSON: &str =
    r#"{ "buses": [{ "id": 1, "name": "BUS_1", "operational_start_date": "2024-01-01" }] }"#;

/// Empty lines array.
pub const VALID_LINES_JSON: &str = r#"{ "lines": [] }"#;

/// Empty hydros array.
pub const VALID_HYDROS_JSON: &str = r#"{ "hydros": [] }"#;

/// Empty thermals array.
pub const VALID_THERMALS_JSON: &str = r#"{ "thermals": [] }"#;

/// Write `content` to `root.join(relative)`, creating all parent directories.
///
/// # Panics
///
/// If the filesystem refuses to create the parent directories or write the
/// file.
#[allow(clippy::expect_used)]
// Rationale: a failure here means the filesystem refused a create/write —
// an environment fault, not a fixture condition.
pub fn write_file(root: &Path, relative: &str, content: &str) {
    let full = root.join(relative);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent directories");
    }
    fs::write(&full, content).expect("write fixture file");
}

/// Assert that `ctx` holds an error or a warning whose message is exactly
/// `expected` and that cites its entity when that is a plant or a bus, so
/// its line names the entity once.
///
/// # Panics
///
/// If no diagnostic of `ctx` reads `expected`, the panic lists the messages
/// `ctx` holds; if the one that does is about a plant or a bus `expected`
/// does not cite.
pub fn assert_message(ctx: &ValidationContext, expected: &str) {
    let held: Vec<_> = ctx.errors().into_iter().chain(ctx.warnings()).collect();
    let entry = held.iter().find(|entry| entry.message() == expected);
    assert!(
        entry.is_some(),
        "no diagnostic reads {expected:?}; held: {:#?}",
        held.iter().map(|entry| entry.message()).collect::<Vec<_>>()
    );
    if let Some(entity) = entry.and_then(|entry| entry.entity.as_deref())
        && crate::validation::is_plant_or_bus(entity)
    {
        assert!(
            crate::validation::cites(expected, entity),
            "{expected:?} does not cite its entity {entity:?}"
        );
    }
}

/// Populate `dir` with a minimal valid case: 1 bus, 0 lines/hydros/thermals,
/// 1 finite-horizon stage with no transitions.
///
/// # Panics
///
/// Propagates any panic from [`write_file`].
pub fn make_minimal_case(dir: &TempDir) {
    let root = dir.path();
    write_file(root, "config.json", VALID_CONFIG_JSON);
    write_file(root, "penalties.json", VALID_PENALTIES_JSON);
    write_file(root, "stages.json", VALID_STAGES_JSON);
    write_file(
        root,
        "initial_conditions.json",
        VALID_INITIAL_CONDITIONS_JSON,
    );
    write_file(root, "system/buses.json", VALID_BUSES_JSON);
    write_file(root, "system/lines.json", VALID_LINES_JSON);
    write_file(root, "system/hydros.json", VALID_HYDROS_JSON);
    write_file(root, "system/thermals.json", VALID_THERMALS_JSON);
}

/// The `id`s of `stages.json`'s `post_study_thermal_stages` under `case_dir`,
/// empty when the deck declares none.
///
/// # Panics
///
/// If `stages.json` does not parse; the message names its path.
#[must_use]
#[allow(clippy::panic)]
// Rationale: an unparsable committed deck is a broken checkout, not a runtime condition.
pub fn declared_post_study_thermal_ids(case_dir: &Path) -> Vec<i32> {
    let path = case_dir.join("stages.json");
    parse_stages(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .post_study
        .thermal
        .map_or_else(Vec::new, |stages| stages.iter().map(|s| s.id).collect())
}

/// Whether `case_dir/system/thermals.json` holds a thermal with a non-null
/// `anticipated_config`; `false` when the deck has no `system/thermals.json`.
///
/// # Panics
///
/// If `system/thermals.json` exists but cannot be read or parsed; the message
/// names its path.
#[must_use]
#[allow(clippy::panic)]
// Rationale: an unreadable committed deck is a broken checkout, not a runtime condition.
pub fn declares_anticipated_thermal(case_dir: &Path) -> bool {
    let path = case_dir.join("system/thermals.json");
    if !path.is_file() {
        return false;
    }
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let json: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    json["thermals"]
        .as_array()
        .is_some_and(|thermals| thermals.iter().any(|t| !t["anticipated_config"].is_null()))
}

// ── Penalty helpers ───────────────────────────────────────────────────────────

/// Build `HydroPenalties` with every field set to `v` except
/// `inflow_nonnegativity_cost`.
#[must_use]
pub fn penalties_all(v: f64) -> HydroPenalties {
    HydroPenalties {
        spillage_cost: v,
        diversion_cost: v,
        turbined_cost: v,
        storage_violation_below_cost: v,
        filling_target_violation_cost: v,
        turbined_violation_below_cost: v,
        outflow_violation_below_cost: v,
        outflow_violation_above_cost: v,
        generation_violation_below_cost: v,
        fpha_violation_cost: v,
        evaporation_violation_cost: v,
        water_withdrawal_violation_cost: v,
        water_withdrawal_violation_pos_cost: v,
        water_withdrawal_violation_neg_cost: v,
        evaporation_violation_pos_cost: v,
        evaporation_violation_neg_cost: v,
        inflow_nonnegativity_cost: 1000.0,
    }
}

/// A `GlobalPenaltyDefaults` with a two-segment deficit curve and a
/// non-uniform hydro penalty set.
#[must_use]
pub fn make_global() -> GlobalPenaltyDefaults {
    GlobalPenaltyDefaults {
        bus_deficit_segments: vec![
            DeficitSegment {
                depth_mw: Some(500.0),
                cost_per_mwh: 1000.0,
            },
            DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 5000.0,
            },
        ],
        bus_excess_cost: 100.0,
        line_exchange_cost: 2.0,
        hydro: HydroPenalties {
            spillage_cost: 0.01,
            turbined_cost: 0.05,
            diversion_cost: 0.1,
            storage_violation_below_cost: 10_000.0,
            filling_target_violation_cost: 50_000.0,
            turbined_violation_below_cost: 500.0,
            outflow_violation_below_cost: 500.0,
            outflow_violation_above_cost: 500.0,
            generation_violation_below_cost: 1_000.0,
            fpha_violation_cost: 60_000.0,
            evaporation_violation_cost: 5_000.0,
            water_withdrawal_violation_cost: 1_000.0,
            water_withdrawal_violation_pos_cost: 1_000.0,
            water_withdrawal_violation_neg_cost: 1_000.0,
            evaporation_violation_pos_cost: 5_000.0,
            evaporation_violation_neg_cost: 5_000.0,
            inflow_nonnegativity_cost: 1000.0,
        },
        ncs_curtailment_cost: 0.005,
    }
}

// ── Entity builders ───────────────────────────────────────────────────────────

/// Build a minimal valid `Hydro` using default sensible values, with an empty
/// `unit_groups` — callers that need groups declare them directly, or route
/// through `make_data` / `make_data_5b` / `make_data_estimation`, which
/// sort at the same boundary `convert_hydros` and `SystemBuilder::build` do
/// (after the hydros' own field values are final).
#[must_use]
pub fn make_hydro(id: i32, downstream_id: Option<i32>) -> Hydro {
    Hydro {
        unit_groups: Vec::new(),
        id: EntityId::from(id),
        name: format!("Hydro {id}"),
        operational_start_date: date(2024, 1, 1),
        downstream_id: downstream_id.map(EntityId::from),
        travel_time_hours: None,
        entry_stage_id: None,
        exit_stage_id: None,
        min_storage_hm3: 0.0,
        max_storage_hm3: 1000.0,
        min_outflow_m3s: 0.0,
        max_outflow_m3s: None,
        min_spillage_m3s: None,
        max_spillage_m3s: None,
        generation_model: HydroGenerationModel::ConstantProductivity,
        min_turbined_m3s: 0.0,
        max_turbined_m3s: 1000.0,
        specific_productivity_mw_per_m3s_per_m: None,
        min_generation_mw: 0.0,
        max_generation_mw: 1000.0,
        tailrace: None,
        hydraulic_losses: None,
        efficiency: None,
        evaporation_coefficients_mm: None,
        evaporation_reference_volumes_hm3: None,
        diversion: None,
        filling: None,
        penalties: penalties_all(1.0),
        tailrace_flow: TailraceFlow::default(),
    }
}

/// Build a `HydroUnitGroup` with the given id, bus, and four bounds.
#[must_use]
pub fn make_unit_group(
    id: i32,
    bus_id: i32,
    min_generation_mw: f64,
    max_generation_mw: f64,
    min_turbined_m3s: f64,
    max_turbined_m3s: f64,
) -> HydroUnitGroup {
    HydroUnitGroup {
        id: EntityId::from(id),
        name: format!("Group {id}"),
        bus_id: EntityId::from(bus_id),
        min_generation_mw,
        max_generation_mw,
        min_turbined_m3s,
        max_turbined_m3s,
    }
}

/// Build a minimal valid `Thermal`.
#[must_use]
pub fn make_thermal(id: i32, min_mw: f64, max_mw: f64) -> Thermal {
    Thermal {
        id: EntityId::from(id),
        name: format!("Thermal {id}"),
        operational_start_date: date(2024, 1, 1),
        bus_id: EntityId::from(1),
        entry_stage_id: None,
        exit_stage_id: None,
        cost_per_mwh: 100.0,
        min_generation_mw: min_mw,
        max_generation_mw: max_mw,
        anticipated_config: None,
    }
}

/// Build a minimal valid `Line` between the given buses.
#[must_use]
pub fn make_line(id: i32, source_bus_id: i32, target_bus_id: i32) -> Line {
    Line {
        id: EntityId::from(id),
        name: format!("Line {id}"),
        operational_start_date: date(2024, 1, 1),
        source_bus_id: EntityId::from(source_bus_id),
        target_bus_id: EntityId::from(target_bus_id),
        entry_stage_id: None,
        exit_stage_id: None,
        direct_capacity_mw: 100.0,
        reverse_capacity_mw: 100.0,
        losses_percent: 0.0,
        exchange_cost: 0.0,
    }
}

/// Build a minimal valid `NonControllableSource` on the given bus.
#[must_use]
pub fn make_ncs(id: i32, bus_id: i32) -> NonControllableSource {
    NonControllableSource {
        id: EntityId::from(id),
        name: format!("NCS {id}"),
        operational_start_date: date(2024, 1, 1),
        bus_id: EntityId::from(bus_id),
        entry_stage_id: None,
        exit_stage_id: None,
        max_generation_mw: 100.0,
        allow_curtailment: true,
        curtailment_cost: 5.0,
    }
}

/// Build a minimal valid import `EnergyContract` on the given bus.
#[must_use]
pub fn make_contract(id: i32, bus_id: i32) -> EnergyContract {
    EnergyContract {
        id: EntityId::from(id),
        name: format!("Contract {id}"),
        operational_start_date: date(2024, 1, 1),
        bus_id: EntityId::from(bus_id),
        contract_type: ContractType::Import,
        entry_stage_id: None,
        exit_stage_id: None,
        price_per_mwh: 50.0,
        min_mw: 0.0,
        max_mw: 200.0,
    }
}

/// Build a minimal valid `PumpingStation` between the given hydros.
#[must_use]
pub fn make_pumping_station(
    id: i32,
    bus_id: i32,
    source_hydro_id: i32,
    destination_hydro_id: i32,
) -> PumpingStation {
    PumpingStation {
        id: EntityId::from(id),
        name: format!("Pumping {id}"),
        operational_start_date: date(2024, 1, 1),
        bus_id: EntityId::from(bus_id),
        source_hydro_id: EntityId::from(source_hydro_id),
        destination_hydro_id: EntityId::from(destination_hydro_id),
        entry_stage_id: None,
        exit_stage_id: None,
        consumption_mw_per_m3s: 0.5,
        min_flow_m3s: 0.0,
        max_flow_m3s: 100.0,
    }
}

/// `n` equal-duration blocks spanning a 720-hour stage, shared by
/// [`make_stage`] (`n = 1`) and [`make_stage_with_blocks`] so the two
/// builders cannot drift apart.
fn stage_blocks(n: usize) -> Vec<Block> {
    (0..n)
        .map(|index| Block {
            index,
            name: format!("B{index}"),
            duration_hours: 720.0 / n as f64,
        })
        .collect()
}

/// Build one study stage with the given `id`, carrying a single block
/// spanning the full stage.
#[must_use]
pub fn make_stage(id: i32) -> Stage {
    Stage {
        id,
        index: 0,
        start_date: date(2024, 1, 1),
        end_date: date(2024, 2, 1),
        season_id: None,
        blocks: stage_blocks(1),
        block_mode: BlockMode::Parallel,
        state_config: StageStateConfig {
            storage: true,
            inflow_lags: false,
        },
        risk_config: StageRiskConfig::Expectation,
        scenario_config: ScenarioSourceConfig {
            branching_factor: 1,
            noise_method: NoiseMethod::Saa,
        },
    }
}

/// Build a stage with `id` and `n` equal-duration blocks; every other field
/// comes from [`make_stage`].
#[must_use]
pub fn make_stage_with_blocks(id: i32, n: usize) -> Stage {
    let mut stage = make_stage(id);
    stage.blocks = stage_blocks(n);
    stage
}

/// `HorizonGraph` shared by [`make_stages`] and [`make_stages_with_seasons`]:
/// a finite-horizon graph with no discount-rate overrides or transitions.
fn make_horizon_graph(season_map: Option<SeasonMap>) -> HorizonGraph {
    HorizonGraph {
        stage_discount_rate_overrides: std::collections::BTreeMap::new(),
        graph_type: PolicyGraphType::FiniteHorizon,
        annual_discount_rate: 0.06,
        transitions: vec![],
        nodes: Vec::new(),
        season_map,
    }
}

/// Build a minimal valid `StagesData` with the given stage IDs.
#[must_use]
pub fn make_stages(ids: Vec<i32>) -> StagesData {
    StagesData {
        openings_declared: std::collections::HashSet::new(),
        post_study: PostStudyCalendars::default(),
        stages: ids.into_iter().map(make_stage).collect(),
        policy_graph: make_horizon_graph(None),
    }
}

// ── Layer 5a data builder (hydro + thermal) ───────────────────────────────────

/// `ParsedData` skeleton with the caller-supplied stages and buses; every
/// other field empty or `None`.
#[cfg(test)]
pub(crate) fn base_parsed_data(stages: StagesData, buses: Vec<Bus>) -> ParsedData {
    ParsedData {
        config: minimal_config(),
        stages,
        initial_conditions: InitialConditions {
            storage: vec![],
            filling_storage: vec![],
            past_anticipated_commitments: vec![],
            recent_observations: vec![],
            past_defluences: vec![],
        },
        post_study_stages: None,
        boundary_format: BoundaryFormat::Legacy(PostStudyFormat::Absent),
        buses,
        thermals: vec![],
        hydros: vec![],
        lines: vec![],
        non_controllable_sources: vec![],
        pumping_stations: vec![],
        energy_contracts: vec![],
        hydro_geometry: vec![],
        production_models: vec![],
        plane_reduction: None,
        hydro_energy_productivity_rows: vec![],
        fpha_hyperplanes: vec![],
        scalar_parameters: vec![],
        inflow_history: vec![],
        inflow_seasonal_stats: vec![],
        inflow_ar_coefficients: vec![],
        inflow_annual_components: vec![],
        external_scenarios: vec![],
        external_load_scenarios: vec![],
        external_ncs_scenarios: vec![],
        load_seasonal_stats: vec![],
        load_factors: vec![],
        correlation: None,
        non_controllable_factors: vec![],
        ncs_models: vec![],
        thermal_bounds: vec![],
        hydro_bounds: vec![],
        line_bounds: vec![],
        pumping_bounds: vec![],
        contract_bounds: vec![],
        generic_constraints: vec![],
        generic_constraint_named_sources: std::collections::BTreeMap::new(),
        generic_scenario: crate::constraints::ScenarioLayer::default(),
        generic_constraint_bounds: vec![],
        penalty_overrides_bus: vec![],
        penalty_overrides_line: vec![],
        penalty_overrides_hydro: vec![],
        penalty_overrides_ncs: vec![],
        ncs_bounds: vec![],
        hydro_unit_group_bounds: vec![],
        penalty_overrides_bus_deficit: vec![],
    }
}

/// The one-`BUS_1` vector `base_parsed_data`'s in-module callers pass when
/// they have no bus fixture of their own to supply.
#[cfg(test)]
fn base_bus() -> Vec<Bus> {
    let mut bus = make_bus_with_deficit(1, 0.0);
    bus.name = "BUS_1".to_string();
    bus.deficit_segments = Vec::new();
    vec![bus]
}

/// Sort every hydro's `unit_groups`, at the boundary each `make_data*` builder
/// below sorts at (see `make_data`'s doc for why not inside `make_hydro`).
#[cfg(test)]
fn sort_hydros(hydros: &mut [Hydro]) {
    for hydro in hydros {
        hydro.sort_unit_groups();
    }
}

/// Build a minimal `ParsedData` with the provided hydros, thermals, stages,
/// geometry, and FPHA rows.  All other fields are empty/minimal.
///
/// Sorts each hydro's `unit_groups` here, at the boundary — mirroring where
/// `convert_hydros` and `SystemBuilder::build` sort in production, after the
/// hydros' own field values are final. Sorting inside `make_hydro` instead
/// would snapshot a stale group order for any caller that mutates
/// `unit_groups` afterward.
#[cfg(test)]
pub(crate) fn make_data(
    mut hydros: Vec<Hydro>,
    thermals: Vec<Thermal>,
    lines: Vec<Line>,
    stages: StagesData,
    hydro_geometry: Vec<HydroGeometryRow>,
    fpha_hyperplanes: Vec<FphaHyperplaneRow>,
) -> ParsedData {
    sort_hydros(&mut hydros);
    ParsedData {
        thermals,
        hydros,
        lines,
        hydro_geometry,
        fpha_hyperplanes,
        ..base_parsed_data(stages, base_bus())
    }
}

// ── Layer 5b data builders (stages + penalties + scenarios) ──────────────────

/// Build a minimal valid `ParsedData` for Layer 5b tests.
/// All hydro penalties satisfy the ordering hierarchy by default.
///
/// Sorts `hydros` here, at the boundary — see `make_data`'s doc for why
/// this must not happen inside `make_hydro`.
#[cfg(test)]
pub(crate) fn make_data_5b(
    mut hydros: Vec<Hydro>,
    stages: StagesData,
    buses: Vec<Bus>,
    inflow_stats: Vec<InflowSeasonalStatsRow>,
    inflow_ar: Vec<InflowArCoefficientRow>,
    correlation: Option<CorrelationModel>,
) -> ParsedData {
    sort_hydros(&mut hydros);
    ParsedData {
        buses,
        hydros,
        inflow_seasonal_stats: inflow_stats,
        inflow_ar_coefficients: inflow_ar,
        correlation,
        ..base_parsed_data(stages, base_bus())
    }
}

/// Build a hydro with penalties satisfying the ordering hierarchy.
#[must_use]
pub fn make_hydro_ordered_penalties(id: i32) -> Hydro {
    let mut h = make_hydro(id, None);
    h.penalties = HydroPenalties {
        filling_target_violation_cost: 1000.0,
        storage_violation_below_cost: 500.0,
        turbined_violation_below_cost: 50.0,
        outflow_violation_below_cost: 50.0,
        outflow_violation_above_cost: 50.0,
        generation_violation_below_cost: 50.0,
        fpha_violation_cost: 500.0,
        evaporation_violation_cost: 50.0,
        water_withdrawal_violation_cost: 50.0,
        water_withdrawal_violation_pos_cost: 50.0,
        water_withdrawal_violation_neg_cost: 50.0,
        evaporation_violation_pos_cost: 50.0,
        evaporation_violation_neg_cost: 50.0,
        spillage_cost: 1.0,
        diversion_cost: 1.0,
        turbined_cost: 2.0,
        inflow_nonnegativity_cost: 1000.0,
    };
    h
}

/// Build a minimal valid `StagesData` for Layer 5b tests, delegating to
/// [`make_stages`].
#[must_use]
pub fn make_stages_5b(ids: Vec<i32>) -> StagesData {
    make_stages(ids)
}

/// Build a bus with a single deficit segment at the given cost.
#[must_use]
pub fn make_bus_with_deficit(id: i32, cost_per_mwh: f64) -> Bus {
    Bus {
        id: EntityId::from(id),
        name: format!("Bus {id}"),
        operational_start_date: date(2024, 1, 1),
        deficit_segments: vec![DeficitSegment {
            depth_mw: None,
            cost_per_mwh,
        }],
        excess_cost: 100.0,
    }
}

/// Build a bus with `n` deficit segments: depth 100 MW except the last
/// (uncapped), cost `500 * j` for segment `j` counted from 1.
#[must_use]
pub fn make_bus_with_segments(id: i32, n: u8) -> Bus {
    let mut bus = make_bus_with_deficit(id, 500.0);
    bus.deficit_segments = (1..=n)
        .map(|j| DeficitSegment {
            depth_mw: (j < n).then_some(100.0),
            cost_per_mwh: 500.0 * f64::from(j),
        })
        .collect();
    bus
}

// ── Geometry and FPHA row builders ────────────────────────────────────────────

/// Build a minimal `FphaHyperplaneRow` with the given parameters.
#[must_use]
pub fn make_fpha_row(hydro_id: i32, stage_id: Option<i32>, plane_id: i32) -> FphaHyperplaneRow {
    FphaHyperplaneRow {
        hydro_id: EntityId::from(hydro_id),
        stage_id,
        plane_id,
        gamma_0: 100.0,
        gamma_v: 0.5, // valid: > 0
        gamma_q: 0.8,
        gamma_s: -0.02, // valid: <= 0
        kappa: 1.0,
        valid_v_min_hm3: None,
        valid_v_max_hm3: None,
        valid_q_max_m3s: None,
    }
}

/// Build a minimal `HydroGeometryRow`.
#[must_use]
pub fn make_geom_row(
    hydro_id: i32,
    volume_hm3: f64,
    height_m: f64,
    area_km2: f64,
) -> HydroGeometryRow {
    HydroGeometryRow {
        hydro_id: EntityId::from(hydro_id),
        volume_hm3,
        height_m,
        area_km2,
    }
}

// ── Correlation helpers ───────────────────────────────────────────────────────

/// Build a valid 2x2 symmetric correlation group.
#[must_use]
pub fn make_corr_group(name: &str, matrix: Vec<Vec<f64>>) -> CorrelationGroup {
    use novomodelo_core::scenario::CorrelationEntity;
    CorrelationGroup {
        name: name.to_string(),
        entities: vec![
            CorrelationEntity {
                entity_type: "inflow".to_string(),
                id: EntityId::from(1),
            },
            CorrelationEntity {
                entity_type: "inflow".to_string(),
                id: EntityId::from(2),
            },
        ],
        matrix,
    }
}

/// Build a `CorrelationModel` with a single "default" profile containing the
/// given group.
#[must_use]
pub fn make_correlation(group: CorrelationGroup) -> CorrelationModel {
    use novomodelo_core::scenario::CorrelationProfile;
    use std::collections::BTreeMap;
    let mut profiles = BTreeMap::new();
    profiles.insert(
        "default".to_string(),
        CorrelationProfile {
            groups: vec![group],
        },
    );
    CorrelationModel {
        method: "spectral".to_string(),
        profiles,
        schedule: vec![],
    }
}

// ── Config helpers ────────────────────────────────────────────────────────────

/// Parse `json` into a `Config` via a scratch temp file — the shared
/// write-then-parse path every fixture builder below uses.
#[allow(clippy::expect_used)]
// Rationale: the JSON literals are the fixtures' own, parsed by the production
// `parse_config` the crate ships, so a failure here is a fixture defect, not a
// runtime condition.
pub(crate) fn config_from_json(json: &str) -> Config {
    let tmp = NamedTempFile::new().expect("scratch temp file creation cannot fail");
    fs::write(tmp.path(), json).expect("write to a fresh scratch temp file cannot fail");
    parse_config(tmp.path()).expect("fixture JSON literal is valid Config input")
}

/// Minimal `Config` required to fill `ParsedData`.
#[must_use]
pub fn minimal_config() -> Config {
    config_from_json(VALID_CONFIG_JSON)
}

/// Build a `Config` with `training.scenario_source.inflow.scheme = "external"`.
#[must_use]
pub fn config_with_training_external_inflow() -> Config {
    let json = r#"{
        "training": {
            "selection": {"method": "sampled", "forward_passes": 10},
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ],
            "scenario_source": {
                "seed": 42,
                "inflow": { "scheme": "external" }
            }
        }
    }"#;
    config_from_json(json)
}

/// Build a `Config` with `training.selection = enumerated` and
/// `training.scenario_source.inflow.scheme = "external"` — the enumerated
/// external-openings case `SEMANTIC_NODE_SCENARIO_ID_DECLARATION` and
/// `SEMANTIC_NODE_SCENARIO_ID_RANGE` govern.
#[must_use]
pub fn config_enumerated_external_inflow() -> Config {
    let json = r#"{
        "training": {
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ],
            "selection": { "method": "enumerated" },
            "scenario_source": {
                "seed": 42,
                "inflow": { "scheme": "external" }
            }
        }
    }"#;
    config_from_json(json)
}

/// Build a `Config` with `training.selection = enumerated` and every class at
/// its default (in-sample) scheme — an enumerated study carrying no external
/// class, where a node `scenario_id` is meaningless.
#[must_use]
pub fn config_enumerated() -> Config {
    let json = r#"{
        "training": {
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ],
            "selection": { "method": "enumerated" }
        }
    }"#;
    config_from_json(json)
}

/// Build a `Config` whose training scenario source sets the `external` scheme for
/// each requested class, leaving the rest at their default (in-sample) scheme.
#[must_use]
pub fn config_with_training_external(inflow: bool, load: bool, ncs: bool) -> Config {
    let mut classes: Vec<&str> = Vec::new();
    if inflow {
        classes.push(r#""inflow": { "scheme": "external" }"#);
    }
    if load {
        classes.push(r#""load": { "scheme": "external" }"#);
    }
    if ncs {
        classes.push(r#""ncs": { "scheme": "external" }"#);
    }
    let json = format!(
        r#"{{
            "training": {{
                "selection": {{"method": "sampled", "forward_passes": 10}},
                "stopping_rules": [{{ "type": "iteration_limit", "limit": 100 }}],
                "scenario_source": {{ "seed": 42, {} }}
            }}
        }}"#,
        classes.join(", ")
    );
    config_from_json(&json)
}

/// Build a sampled `Config` declaring `training.scenario_source.openings =
/// {source: file}` — the user-supplied opening-tree file arm.
#[must_use]
pub fn config_sampled_file_openings() -> Config {
    let json = r#"{
        "training": {
            "selection": {"method": "sampled", "forward_passes": 10},
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ],
            "scenario_source": {
                "openings": { "source": "file" }
            }
        }
    }"#;
    config_from_json(json)
}

/// Build an enumerated `Config` declaring `training.scenario_source.openings =
/// {source: file}` — the file arm is rejected under enumerated selection.
#[must_use]
pub fn config_enumerated_file_openings() -> Config {
    let json = r#"{
        "training": {
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ],
            "selection": { "method": "enumerated" },
            "scenario_source": {
                "openings": { "source": "file" }
            }
        }
    }"#;
    config_from_json(json)
}

/// Build a `Config` with `simulation.scenario_source.load.scheme = "external"`.
#[must_use]
pub fn config_with_simulation_external_load() -> Config {
    let json = r#"{
        "training": {
            "selection": {"method": "sampled", "forward_passes": 10},
            "stopping_rules": [
                { "type": "iteration_limit", "limit": 100 }
            ]
        },
        "simulation": {
            "scenario_source": {
                "seed": 7,
                "load": { "scheme": "external" }
            }
        }
    }"#;
    config_from_json(json)
}

// ── Season / estimation data builders ────────────────────────────────────────

/// Build `n_obs` `InflowHistoryRow` records for `hydro_id`, one per calendar
/// month starting from January 2000.
#[must_use]
pub fn make_history_rows(hydro_id: i32, n_obs: usize) -> Vec<InflowHistoryRow> {
    let mut rows = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let year = 2000 + (i / 12) as i32;
        let month = (i % 12) as u32 + 1;
        rows.push(InflowHistoryRow {
            hydro_id: EntityId::from(hydro_id),
            start_date: date(year, month, 15),
            end_date: date(year, month, 16),
            value_m3s: 100.0,
        });
    }
    rows
}

/// Build a `StagesData` whose stages cover `n_months` monthly periods
/// starting from January 2000, each with `season_id = month_index % 12`.
/// The policy graph includes a `SeasonMap` when `with_season_map` is `true`.
#[must_use]
pub fn make_stages_with_seasons(n_months: usize, with_season_map: bool) -> StagesData {
    let mut stages = Vec::with_capacity(n_months);
    for i in 0..n_months {
        let year = 2000 + (i / 12) as i32;
        let month = (i % 12) as u32 + 1;
        let (end_year, end_month) = if month == 12 {
            (year + 1, 1u32)
        } else {
            (year, month + 1)
        };
        let mut stage = make_stage(i as i32);
        stage.index = i;
        stage.start_date = date(year, month, 1);
        stage.end_date = date(end_year, end_month, 1);
        stage.season_id = Some(i % 12);
        stages.push(stage);
    }
    StagesData {
        openings_declared: std::collections::HashSet::new(),
        post_study: PostStudyCalendars::default(),
        stages,
        policy_graph: make_horizon_graph(with_season_map.then(|| {
            novomodelo_core::test_support::monthly_season_map(
                novomodelo_core::test_support::MonthlyLabels::ZeroBased,
            )
        })),
    }
}

/// Build `ParsedData` for estimation prerequisite tests.
///
/// `inflow_history` rows are provided directly; `inflow_seasonal_stats` is
/// empty (triggering the estimation path when history is non-empty).
/// Sorts `hydros` here, at the boundary — see `make_data`'s doc for why
/// this must not happen inside `make_hydro`.
#[cfg(test)]
pub(crate) fn make_data_estimation(
    mut hydros: Vec<Hydro>,
    stages: StagesData,
    inflow_history: Vec<InflowHistoryRow>,
) -> ParsedData {
    sort_hydros(&mut hydros);
    ParsedData {
        hydros,
        inflow_history,
        ..base_parsed_data(stages, base_bus())
    }
}

/// Build an `InflowArCoefficientRow` with the given hydro_id, stage_id, and lag.
#[must_use]
pub fn make_ar_row(hydro_id: i32, stage_id: i32, lag: i32) -> InflowArCoefficientRow {
    InflowArCoefficientRow {
        hydro_id: EntityId::from(hydro_id),
        stage_id,
        lag,
        coefficient: 0.5,
    }
}

/// The artifacts of a fixture case dir, with AR rows parsed only on `UserArHistoryStats`, the
/// one path that reads them, since fixtures write a `b""` AR placeholder on paths that do not.
///
/// # Panics
///
/// If `case_dir` is not structurally valid or its AR file does not parse.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: the case dir is the fixture's own, so a failure here is a fixture
// defect, not a runtime condition.
pub fn case_artifacts_for_partial_case(case_dir: &Path) -> CaseArtifacts {
    let mut ctx = ValidationContext::new();
    let file_manifest = validate_structure(case_dir, &mut ctx);
    ctx.into_result()
        .expect("fixture case dir is structurally valid");
    let inflow_ar_coefficients =
        if EstimationPath::resolve(&file_manifest) == EstimationPath::UserArHistoryStats {
            parse_inflow_ar_coefficients(&case_dir.join("scenarios/inflow_ar_coefficients.parquet"))
                .expect("fixture AR coefficients parse")
        } else {
            Vec::new()
        };
    CaseArtifacts {
        file_manifest,
        inflow_ar_coefficients,
        ..Default::default()
    }
}

// ── Policy checkpoint record defaults ─────────────────────────────────────────

/// An [`OwnedPolicyCutRecord`] with zero ids, no coefficients, `is_active` set, unscored and
/// without activity counters.
#[must_use]
pub fn owned_piece_defaults() -> OwnedPolicyCutRecord {
    OwnedPolicyCutRecord {
        slot_index: 0,
        iteration: 0,
        forward_pass_index: 0,
        intercept: 0.0,
        coefficients: Vec::new(),
        is_active: true,
        scored: false,
        active_count: None,
        last_active_iteration: None,
    }
}

/// A [`PolicyCutRecord`] with zero ids, no coefficients, `is_active` set, unscored and without
/// activity counters.
#[must_use]
pub fn piece_defaults<'a>() -> PolicyCutRecord<'a> {
    PolicyCutRecord {
        slot_index: 0,
        iteration: 0,
        forward_pass_index: 0,
        intercept: 0.0,
        coefficients: &[],
        is_active: true,
        scored: false,
        active_count: None,
        last_active_iteration: None,
    }
}

/// A [`StageCutsPayload`] with zero counts, cost scale `1.0` and the sentinel node, stage and date.
#[must_use]
pub fn stage_cuts_payload_defaults<'a>() -> StageCutsPayload<'a> {
    StageCutsPayload {
        stage_id: 0,
        state_dimension: 0,
        capacity: 0,
        warm_start_count: 0,
        cuts: &[],
        populated_count: 0,
        entity_manifest: &[],
        cost_scale_factor: 1.0,
        node_id: STAGE_CUTS_NODE_ID_SENTINEL,
        graph_stage_id: STAGE_CUTS_GRAPH_STAGE_ID_SENTINEL,
        priced_state_date: STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
    }
}

/// A [`ProducerBlock`] with zero counts, the `parallel` block mode, no cost-scale marker, no
/// state history, no activity counters and an incomplete basis store.
#[must_use]
pub fn producer_block_defaults() -> ProducerBlock {
    ProducerBlock {
        completed_iterations: 0,
        final_lower_bound: 0.0,
        best_upper_bound: None,
        max_iterations: 0,
        forward_passes: 0,
        warm_start_cuts: 0,
        warm_start_counts: Vec::new(),
        rng_seed: 0,
        total_visited_states: 0,
        training_block_mode: "parallel".to_string(),
        training_block_mode_per_stage: Vec::new(),
        cost_scale_factor: None,
        lower_bound_history: Vec::new(),
        state_history: StateHistory::None,
        activity_counters: false,
        basis_store_complete: false,
    }
}

/// A [`CheckpointManifest`] stamped by this build, with no stages and the default producer.
#[must_use]
pub fn checkpoint_manifest_defaults() -> CheckpointManifest {
    CheckpointManifest {
        format_version: FORMAT_VERSION,
        software: Some(SOFTWARE_NAME.to_string()),
        software_version: SOFTWARE_VERSION.to_string(),
        created_at: String::new(),
        num_stages: 0,
        graph_manifest: GraphManifest::default(),
        producer: producer_block_defaults(),
        season_manifest: SeasonManifest::default(),
    }
}

// ── Output fixtures ───────────────────────────────────────────────────────────

pub mod column_classes;

/// Fixtures for the output writers and readers.
pub mod output {
    use arrow::record_batch::RecordBatch;
    use novomodelo_core::{System, SystemBuilder};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::path::Path;

    use crate::Config;
    use crate::output::{DistributionInfo, OutputContext};

    /// An empty but valid `System`.
    ///
    /// # Panics
    ///
    /// Never for an empty system.
    #[must_use]
    #[allow(clippy::expect_used)]
    // Rationale: `SystemBuilder::new().build()` cannot fail on an empty
    // builder; a panic here means the invariant broke, not a fixture condition.
    pub fn make_system() -> System {
        SystemBuilder::new()
            .build()
            .expect("empty system must be valid")
    }

    /// The `Config` the output writers' tests run against.
    #[must_use]
    pub fn make_config() -> Config {
        use crate::config::{
            CheckpointingConfig, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
            InflowResidualConfig, ModelingConfig, ParallelismConfig, PolicyConfig, PolicyMode,
            RowSelectionConfig, SimulationConfig, SimulationRowSet, StoppingMode,
            StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
            UpperBoundEvaluationConfig,
        };
        Config {
            schema: None,
            modeling: ModelingConfig {
                inflow_non_negativity: InflowNonNegativityConfig::default(),
                inflow_residual: InflowResidualConfig::default(),
                cost_scale_factor: None,
            },
            training: TrainingConfig {
                enabled: true,
                tree_seed: None,
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit { limit: 10 }]),
                stopping_mode: StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(4)),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig {
                path: "./policy".to_string(),
                mode: PolicyMode::Fresh,
                checkpointing: CheckpointingConfig::default(),
                boundary: None,
            },
            simulation: SimulationConfig {
                enabled: false,
                io_channel_capacity: 64,
                scenario_source: None,
                solver: None,
                selection: None,
                cut_set: SimulationRowSet::All,
            },
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    /// The `OutputContext` the output writers' tests run against.
    #[must_use]
    pub fn make_output_context() -> OutputContext {
        OutputContext {
            hostname: "test-host".to_string(),
            solver: "highs".to_string(),
            solver_version: None,
            started_at: "2026-01-17T08:00:00Z".to_string(),
            completed_at: "2026-01-17T12:30:00Z".to_string(),
            distribution: DistributionInfo {
                backend: "local".to_string(),
                world_size: 1,
                ranks_participated: 1,
                num_hosts: 1,
                threads_per_rank: 1,
                mpi_library: None,
                mpi_standard: None,
                thread_level: None,
                slurm_job_id: None,
                hosts: Vec::new(),
            },
            setup: None,
            production_fit_deviation: None,
        }
    }

    /// The first record batch of the parquet file at `path`.
    ///
    /// # Panics
    ///
    /// If the file cannot be opened, its parquet reader cannot be built or
    /// run, or the file carries no record batch.
    #[must_use]
    #[allow(clippy::expect_used)]
    // Rationale: each caller supplies a parquet file it just wrote itself, so
    // a failure here means the test host or the writer under test is broken,
    // not a fixture condition.
    pub fn read_first_batch(path: &Path) -> RecordBatch {
        let file = std::fs::File::open(path).expect("open parquet");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet reader");
        let mut reader = builder.build().expect("build reader");
        reader.next().expect("first batch").expect("first batch")
    }

    /// Fixtures for the simulation writer and the writers that share its records.
    pub mod simulation {
        use novomodelo_core::{EntityId, Hydro, Stage, System, SystemBuilder};

        use crate::output::simulation_writer::{
            CostWriteRecord, HydroWriteRecord, ScenarioWritePayload, StageWritePayload,
        };
        use crate::test_support::{make_bus_with_deficit, make_line, make_thermal, penalties_all};

        /// Hydro `id` named `H<id>`, 900 MW, unpenalised, with one mirror unit group.
        #[must_use]
        pub fn make_hydro(id: i32) -> Hydro {
            let mut hydro = crate::test_support::make_hydro(id, None);
            hydro.name = format!("H{id}");
            hydro.max_generation_mw = 900.0;
            hydro.penalties = penalties_all(0.0);
            hydro.declare_mirror_unit_group(EntityId(1));
            hydro
        }

        /// Single-block stage `id` of `duration_hours`, season 0, branching factor 10.
        #[must_use]
        pub fn make_stage(id: i32, duration_hours: f64) -> Stage {
            let mut stage = crate::test_support::make_stage(id);
            stage.index = id.max(0) as usize;
            stage.season_id = Some(0);
            stage.blocks[0].name = "SINGLE".to_string();
            stage.blocks[0].duration_hours = duration_hours;
            stage.scenario_config.branching_factor = 10;
            stage
        }

        /// A minimal two-stage, one-block-per-stage system with 2 hydros,
        /// 1 thermal, 1 bus, and 1 line (2.5% losses).
        ///
        /// # Panics
        ///
        /// Never: the system is valid by construction.
        #[must_use]
        #[allow(clippy::expect_used)]
        pub fn make_test_system() -> System {
            let mut bus = make_bus_with_deficit(1, 1000.0);
            bus.name = "B1".to_string();
            bus.excess_cost = 0.0;

            let mut line = make_line(1, 1, 1);
            line.name = "L1".to_string();
            line.direct_capacity_mw = 500.0;
            line.reverse_capacity_mw = 500.0;
            line.losses_percent = 2.5;

            let hydro1 = make_hydro(1);
            let hydro2 = make_hydro(2);

            let mut thermal = make_thermal(1, 0.0, 100.0);
            thermal.name = "T1".to_string();
            thermal.cost_per_mwh = 50.0;

            let stage0 = make_stage(0, 720.0);
            let stage1 = make_stage(1, 744.0);

            SystemBuilder::new()
                .buses(vec![bus])
                .lines(vec![line])
                .hydros(vec![hydro1, hydro2])
                .thermals(vec![thermal])
                .stages(vec![stage0, stage1])
                .build()
                .expect("test system must be valid")
        }

        /// A cost row of fixed values at `stage_id`.
        #[must_use]
        pub fn make_cost_record(stage_id: u32, block_id: Option<u32>) -> CostWriteRecord {
            CostWriteRecord {
                stage_id,
                node_id: stage_id as i32,
                block_id,
                total_cost: 1000.0,
                immediate_cost: 800.0,
                future_cost: 200.0,
                discount_factor: 0.95,
                thermal_cost: 400.0,
                anticipated_thermal_cost: 0.0,
                contract_cost: 0.0,
                deficit_cost: 100.0,
                excess_cost: 0.0,
                storage_violation_cost: 0.0,
                filling_target_cost: 0.0,
                hydro_violation_cost: 0.0,
                outflow_violation_below_cost: 0.0,
                outflow_violation_above_cost: 0.0,
                turbined_violation_cost: 0.0,
                generation_violation_cost: 0.0,
                evaporation_violation_cost: 0.0,
                withdrawal_violation_cost: 0.0,
                fpha_violation_cost: 0.0,
                inflow_penalty_cost: 0.0,
                generic_violation_cost: 0.0,
                spillage_cost: 5.0,
                turbined_cost: 3.0,
                curtailment_cost: 0.0,
                exchange_cost: 2.0,
                pumping_cost: 0.0,
            }
        }

        /// A hydro row of fixed values for `hydro_id` at `stage_id`.
        #[must_use]
        pub fn make_hydro_record(
            stage_id: u32,
            block_id: Option<u32>,
            hydro_id: i32,
        ) -> HydroWriteRecord {
            HydroWriteRecord {
                stage_id,
                node_id: stage_id as i32,
                block_id,
                hydro_id,
                turbined_m3s: Some(80.0),
                spillage_m3s: Some(10.0),
                evaporation_m3s: None,
                diverted_inflow_m3s: None,
                diverted_outflow_m3s: None,
                incremental_inflow_m3s: Some(100.0),
                total_inflow_m3s: Some(100.0),
                storage_initial_hm3: Some(500.0),
                storage_final_hm3: Some(495.0),
                generation_mw: Some(50.0),
                equivalent_productivity_mw_per_m3s: Some(0.9),
                accumulated_productivity_mw_per_m3s: Some(2.7),
                incremental_inflow_energy_mw: Some(135.0),
                stored_energy_initial_mwh: Some(1234.5),
                stored_energy_final_mwh: Some(1240.0),
                spillage_cost: Some(10.0),
                water_value_per_hm3: Some(5.0),
                storage_binding_code: Some(0),
                operative_state_code: Some(1),
                turbined_slack_m3s: Some(0.0),
                outflow_slack_below_m3s: Some(0.0),
                outflow_slack_above_m3s: Some(0.0),
                generation_slack_mw: Some(0.0),
                fpha_violation_mw: Some(0.0),
                storage_violation_below_hm3: Some(0.0),
                filling_target_violation_hm3: Some(0.0),
                evaporation_violation_pos_m3s: Some(0.0),
                evaporation_violation_neg_m3s: Some(0.0),
                inflow_nonnegativity_slack_m3s: Some(0.0),
                water_withdrawal_violation_pos_m3s: Some(0.0),
                water_withdrawal_violation_neg_m3s: Some(0.0),
                integrated_equivalent_productivity_mw_per_m3s: Some(1.5),
                integrated_accumulated_productivity_mw_per_m3s: Some(6.0),
                stored_energy_initial_mw: Some(1.7145),
                stored_energy_final_mw: Some(1.7222),
                tailrace_flow_m3s: None,
                tailrace_level_m: None,
                net_head_m: None,
                limit_prices: crate::output::simulation_writer::HydroLimitPrices::default(),
                spillage_split: crate::output::simulation_writer::HydroSpillageSplit::default(),
            }
        }

        /// Scenario `scenario_id` over `n_stages` stages of [`make_test_system`], one cost
        /// row and one row per hydro at each stage.
        #[must_use]
        pub fn make_scenario_payload(scenario_id: u32, n_stages: usize) -> ScenarioWritePayload {
            let stages = (0..n_stages as u32)
                .map(|s| StageWritePayload {
                    stage_id: s,
                    node_id: s as i32,
                    costs: vec![make_cost_record(s, Some(0))],
                    hydros: vec![
                        make_hydro_record(s, Some(0), 1),
                        make_hydro_record(s, Some(0), 2),
                    ],
                    hydro_bus_generation: vec![],
                    thermals: vec![],
                    exchanges: vec![],
                    buses: vec![],
                    pumping_stations: vec![],
                    contracts: vec![],
                    non_controllables: vec![],
                    inflow_lags: vec![],
                    transit_buckets: vec![],
                    generic_violations: vec![],
                    generic_activation: vec![],
                    fpha_active_planes: vec![],
                    cut_weights: vec![],
                    anticipated_lanes: vec![],
                    anticipated_in_transit: vec![],
                })
                .collect();
            ScenarioWritePayload {
                scenario_id,
                stages,
                transit_seed: vec![],
            }
        }
    }
}

/// Writes a raw output tree at the paths the simulation and forward-pass writers use.
pub mod raw_tree {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Array, Int32Array, new_null_array};
    use arrow::compute::cast;
    use arrow::datatypes::{DataType, Schema};
    use arrow::record_batch::RecordBatch;

    use crate::output::atomic::write_batch_atomic;
    use crate::output::forward_pass_writer::{
        forward_pass_family_file, iteration_table_path, project,
    };
    use crate::output::schemas::{forward_pass_summary_schema, scenario_summary_schema};
    use crate::output::simulation_writer::simulation_family_file;
    use crate::output::statistics::STATISTICS_FAMILIES;

    /// Which raw tree a [`RawTreeBuilder`] lays out.
    #[derive(Clone, Copy, Debug)]
    pub enum SyntheticTree {
        /// `simulation/`.
        Simulation,
        /// `training/forward_passes/` for one iteration.
        ForwardIteration(u64),
    }

    /// Writes batches and summaries at their constructed paths, panicking on a failed write.
    #[derive(Debug)]
    pub struct RawTreeBuilder {
        output_dir: PathBuf,
        tree: SyntheticTree,
    }

    #[allow(clippy::panic)]
    // Rationale: a failed write means the test host or the writer under test is broken.
    fn write_at(path: &Path, batch: &RecordBatch) {
        write_batch_atomic(path, batch).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }

    impl RawTreeBuilder {
        /// A builder rooted at `output_dir`.
        #[must_use]
        pub fn new(output_dir: &Path, tree: SyntheticTree) -> Self {
            Self {
                output_dir: output_dir.to_path_buf(),
                tree,
            }
        }

        /// Writes the summary table from `(id, probability, discounted immediate cost)` rows.
        /// In the forward tree the id is the `forward_pass`.
        ///
        /// # Panics
        ///
        /// On a failed write.
        pub fn write_summary(&self, rows: &[(i32, Option<f64>, f64)]) {
            let ids: Vec<i32> = rows.iter().map(|row| row.0).collect();
            let probability: Float64Array = rows.iter().map(|row| row.1).collect();
            let cost: Float64Array = rows.iter().map(|row| Some(row.2)).collect();
            let id_column: ArrayRef = Arc::new(Int32Array::from(ids));
            let (path, schema, mut columns): (PathBuf, Schema, Vec<ArrayRef>) = match self.tree {
                SyntheticTree::Simulation => (
                    self.output_dir.join("simulation/scenario_summary.parquet"),
                    scenario_summary_schema(),
                    vec![id_column],
                ),
                SyntheticTree::ForwardIteration(iteration) => (
                    iteration_table_path(&self.output_dir, "summary", iteration),
                    forward_pass_summary_schema(),
                    vec![
                        Arc::new(Int32Array::from_value(iteration as i32, rows.len())),
                        id_column,
                    ],
                ),
            };
            columns.extend([Arc::new(probability) as ArrayRef, Arc::new(cost)]);
            #[allow(clippy::expect_used)]
            // Rationale: the columns are built above to match the registry schema.
            let batch = RecordBatch::try_new(Arc::new(schema), columns)
                .expect("summary columns match the registry schema");
            write_at(&path, &batch);
        }

        /// Writes `batch`, in the simulation schema of family `subpath`, for `scenario_id`.
        /// The forward tree writes it as forward pass `scenario_id` of its iteration.
        ///
        /// # Panics
        ///
        /// On a failed write.
        pub fn write_family(&self, subpath: &str, scenario_id: i32, batch: &RecordBatch) {
            match self.tree {
                SyntheticTree::Simulation => {
                    let path =
                        simulation_family_file(&self.output_dir, subpath, scenario_id as u32);
                    write_at(&path, batch);
                }
                SyntheticTree::ForwardIteration(iteration) => {
                    let path = forward_pass_family_file(
                        &self.output_dir,
                        subpath,
                        iteration,
                        scenario_id as u32,
                    );
                    #[allow(clippy::expect_used)]
                    // Rationale: `batch` is a simulation-schema batch, which `project` accepts.
                    let projected = project(iteration as i32, scenario_id, batch)
                        .expect("a simulation-schema batch projects");
                    write_at(&path, &projected);
                }
            }
        }
    }

    /// A batch in the simulation schema of family `subpath`, for one scenario.
    ///
    /// Rows run over stages `0..stages`, then over `entities` in the given order, then the
    /// stage row (`block_id` null) and blocks `0..blocks`. `stage_id`, `block_id` and
    /// `entity_key` carry the row's identity. Every `Float64` column holds
    /// `scenario * 3.5 + row + column`, with `row` the row index and `column` the column's
    /// position in the schema, except a NaN in row 0 of the column named `nan_in`. Other
    /// non-nullable columns hold zero and the rest are null.
    ///
    /// # Panics
    ///
    /// When `subpath` is not a registered statistics family or a row index exceeds `u32`.
    #[must_use]
    #[allow(clippy::expect_used)]
    // Rationale: the subpath and the columns are fixed by the registry the batch is built from.
    pub fn family_batch(
        subpath: &str,
        entity_key: &str,
        entities: &[i32],
        stages: i32,
        blocks: i32,
        scenario: i32,
        nan_in: Option<&str>,
    ) -> RecordBatch {
        let rows: Vec<(i32, Option<i32>, i32)> = (0..stages)
            .flat_map(|stage| {
                entities.iter().flat_map(move |&entity| {
                    std::iter::once(None)
                        .chain((0..blocks).map(Some))
                        .map(move |block| (stage, block, entity))
                })
            })
            .collect();
        let family = STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered");
        let schema = Arc::new((family.schema)());
        let keys: [(&str, ArrayRef); 3] = [
            (
                "stage_id",
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
            ),
            (
                "block_id",
                Arc::new(rows.iter().map(|r| r.1).collect::<Int32Array>()),
            ),
            (
                entity_key,
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
            ),
        ];
        let columns = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(column, field)| {
                if let Some((_, key)) = keys.iter().find(|(name, _)| name == field.name()) {
                    return Arc::clone(key);
                }
                match field.data_type() {
                    DataType::Float64 => Arc::new(
                        (0..rows.len())
                            .map(|row| {
                                let value = f64::from(scenario) * 3.5
                                    + f64::from(
                                        u32::try_from(row + column).expect("a small index"),
                                    );
                                Some(if nan_in == Some(field.name().as_str()) && row == 0 {
                                    f64::NAN
                                } else {
                                    value
                                })
                            })
                            .collect::<Float64Array>(),
                    ) as ArrayRef,
                    other if !field.is_nullable() => {
                        cast(&Int32Array::from(vec![0; rows.len()]), other)
                            .expect("a zero casts to every non-nullable column type")
                    }
                    other => new_null_array(other, rows.len()),
                }
            })
            .collect();
        RecordBatch::try_new(schema, columns).expect("the columns match the registry schema")
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    mod tests {
        use std::sync::Arc;

        use arrow::array::{Array, ArrayRef, AsArray, Int32Array, new_null_array};
        use arrow::datatypes::{DataType, Float64Type, Int32Type};
        use arrow::record_batch::RecordBatch;
        use tempfile::TempDir;

        use super::{RawTreeBuilder, SyntheticTree};
        use crate::output::forward_pass_writer::{forward_pass_family_file, iteration_table_path};
        use crate::output::schemas::{
            build_hydros_schema, forward_pass_summary_schema, scenario_summary_schema,
            with_forward_pass_identity,
        };
        use crate::output::simulation_writer::simulation_family_file;
        use crate::test_support::output::read_first_batch;

        fn hydros_batch(scenario_id: i32) -> RecordBatch {
            let schema = Arc::new(build_hydros_schema());
            let columns = schema
                .fields()
                .iter()
                .map(|field| match field.data_type() {
                    DataType::Int32 if !field.is_nullable() => {
                        Arc::new(Int32Array::from(vec![scenario_id])) as ArrayRef
                    }
                    other => new_null_array(other, 1),
                })
                .collect();
            RecordBatch::try_new(schema, columns).unwrap()
        }

        #[test]
        fn a_simulation_tree_puts_each_file_at_its_writer_path() {
            let dir = TempDir::new().unwrap();
            let batch = hydros_batch(3);
            RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation)
                .write_family("hydros", 3, &batch);
            let read = read_first_batch(&simulation_family_file(dir.path(), "hydros", 3));
            assert_eq!(read, batch);
        }

        #[test]
        fn a_forward_tree_carries_the_forward_identity_columns() {
            let dir = TempDir::new().unwrap();
            RawTreeBuilder::new(dir.path(), SyntheticTree::ForwardIteration(2)).write_family(
                "hydros",
                1,
                &hydros_batch(1),
            );
            let read = read_first_batch(&forward_pass_family_file(dir.path(), "hydros", 2, 1));
            assert_eq!(
                read.schema().as_ref(),
                &with_forward_pass_identity(&build_hydros_schema())
            );
            assert_eq!(
                read.column_by_name("iteration")
                    .unwrap()
                    .as_primitive::<Int32Type>()
                    .value(0),
                2
            );
            assert_eq!(
                read.column_by_name("forward_pass")
                    .unwrap()
                    .as_primitive::<Int32Type>()
                    .value(0),
                1
            );
        }

        #[test]
        fn a_summary_holds_the_given_ids_weights_and_costs() {
            let rows = [(0, None, 10.0), (1, None, 12.5)];
            let dir = TempDir::new().unwrap();
            RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation).write_summary(&rows);
            let simulation =
                read_first_batch(&dir.path().join("simulation/scenario_summary.parquet"));
            assert_eq!(simulation.schema().as_ref(), &scenario_summary_schema());
            assert_eq!(
                simulation.column(0).as_primitive::<Int32Type>().values(),
                &[0, 1]
            );
            assert_eq!(simulation.column(1).null_count(), 2);
            assert_eq!(
                simulation.column(2).as_primitive::<Float64Type>().values(),
                &[10.0, 12.5]
            );

            RawTreeBuilder::new(dir.path(), SyntheticTree::ForwardIteration(4))
                .write_summary(&rows);
            let forward = read_first_batch(&iteration_table_path(dir.path(), "summary", 4));
            assert_eq!(forward.schema().as_ref(), &forward_pass_summary_schema());
            assert_eq!(
                forward.column(0).as_primitive::<Int32Type>().values(),
                &[4, 4]
            );
            assert_eq!(
                forward.column(1).as_primitive::<Int32Type>().values(),
                &[0, 1]
            );
            assert_eq!(forward.column(2).null_count(), 2);
            assert_eq!(
                forward.column(3).as_primitive::<Float64Type>().values(),
                &[10.0, 12.5]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        EstimationConfig, ExportsConfig, ModelingConfig, ParallelismConfig, PolicyConfig,
        RowSelectionConfig, SimulationConfig, StoppingMode, StoppingRuleConfig, TrainingConfig,
        TrainingSelection, TrainingSolverConfig, UpperBoundEvaluationConfig,
    };

    #[test]
    fn test_minimal_config_equals_validation_phase_struct_literal() -> serde_json::Result<()> {
        let literal = Config {
            schema: None,
            modeling: ModelingConfig::default(),
            training: TrainingConfig {
                enabled: true,
                tree_seed: None,
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit { limit: 100 }]),
                stopping_mode: StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(10)),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: SimulationConfig::default(),
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        };

        assert_eq!(
            serde_json::to_value(&literal)?,
            serde_json::to_value(minimal_config())?,
        );
        Ok(())
    }
}
