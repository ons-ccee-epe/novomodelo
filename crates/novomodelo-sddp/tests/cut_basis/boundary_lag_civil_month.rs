//! The terminal stage of an rv0-shaped calendar (four November weeks, the week 29/11–06/12
//! straddling the turn of the month, and the rest of December) prices its boundary cut at the
//! civil-month means of the inflow, day-weighted, for both lag-state sources a short-term study
//! can have: its own PAR(2) lags and an order-0 external study whose lag state only the boundary
//! requirement widens.
//!
//! derived: with `Q_0..Q_3` the November weeks, `Q_4` the straddling week and `Q_5` the rest of
//! December, the cut `θ ≥ α + β_0·lag_0 + β_1·lag_1` is evaluated at
//! `lag_0 = (5·Q_4 + 26·Q_5)/31` (December) and `lag_1 = (7·(Q_0 + … + Q_3) + 2·Q_4)/30`
//! (November), so the terminal stage's simulated future cost is `(α + β·Φ)·cost_scale`.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;

use novomodelo_sddp::indexer::LagPointMode;
use novomodelo_sddp::test_support::template_structure::state_lag_dims;
use novomodelo_sddp::{
    BoundaryStateRequirements, DEFAULT_COST_SCALE_FACTOR, SimulationScenarioResult, StudySetup,
};

use crate::common::parquet_fixtures::write_seasonal_stats;
use crate::common::{
    copy_toy_case, edit_json, fresh_system_and_setup_with_boundary, inject_synthetic_boundary_cut,
    run_simulation,
};

const BASE_DECK: &str = "../../examples/deterministic/d28-decomp-weekly-monthly";
const BOUNDARY_LAG_DEPTH: u32 = 2;
const INTERCEPT: f64 = 10_000.0;
const SLOPES: [f64; BOUNDARY_LAG_DEPTH as usize] = [-3.0, -1.0];
const SIMULATED_SCENARIOS: u32 = 6;
const TOLERANCE: f64 = 1e-7;

/// `(start, end, season_id, openings)` of the rv0 stages; the last is the partial December.
const STAGES: [(&str, &str, i32, u32); 6] = [
    ("2024-11-01", "2024-11-08", 10, 1),
    ("2024-11-08", "2024-11-15", 10, 1),
    ("2024-11-15", "2024-11-22", 10, 1),
    ("2024-11-22", "2024-11-29", 10, 1),
    ("2024-11-29", "2024-12-06", 10, 1),
    ("2024-12-06", "2025-01-01", 11, 3),
];
const TERMINAL: usize = STAGES.len() - 1;
/// Days of the straddling week in November and in December.
const STRADDLE_NOVEMBER_DAYS: f64 = 2.0;
const STRADDLE_DECEMBER_DAYS: f64 = 5.0;
const WEEK_DAYS: f64 = 7.0;
const NOVEMBER_DAYS: f64 = 30.0;
const DECEMBER_DAYS: f64 = 31.0;
const PARTIAL_DECEMBER_DAYS: f64 = 26.0;

/// Values of the external scenarios: one per week, three for the partial December.
const EXTERNAL_WEEKS_M3S: [f64; 5] = [45.0, 55.0, 60.0, 50.0, 65.0];
const EXTERNAL_DECEMBER_M3S: [f64; 3] = [20.0, 130.0, 160.0];

/// Monthly observations before the study: September and October 2024.
const OBSERVATIONS: [(&str, &str, f64); 2] = [
    ("2024-09-01", "2024-10-01", 80.0),
    ("2024-10-01", "2024-11-01", 90.0),
];

#[derive(Clone, Copy, Debug)]
enum LagSource {
    /// The study's own PAR(2), `ψ = (0.5, 0.2)` in every season: lags in the state.
    OwnPar2,
    /// External scenarios, PAR order 0, `inflow_lags: false`: only the boundary widens the
    /// lag state, as in a DECOMP-derived short-term study under a NEWAVE-derived policy.
    ExternalOrderZero,
}

fn int32(values: impl IntoIterator<Item = i32>) -> Arc<Int32Array> {
    Arc::new(Int32Array::from(values.into_iter().collect::<Vec<_>>()))
}

fn float64(values: impl IntoIterator<Item = f64>) -> Arc<Float64Array> {
    Arc::new(Float64Array::from(values.into_iter().collect::<Vec<_>>()))
}

fn write_parquet(dest: &Path, fields: Vec<Field>, columns: Vec<arrow::array::ArrayRef>) {
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("valid RecordBatch");
    let file = std::fs::File::create(dest).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");
}

fn write_external_scenarios(dest: &Path) {
    let mut rows: Vec<(i32, i32, f64)> = EXTERNAL_WEEKS_M3S
        .iter()
        .enumerate()
        .map(|(t, &q)| (i32::try_from(t).unwrap(), 0, q))
        .collect();
    rows.extend(EXTERNAL_DECEMBER_M3S.iter().enumerate().map(|(s, &q)| {
        (
            i32::try_from(TERMINAL).unwrap(),
            i32::try_from(s).unwrap(),
            q,
        )
    }));
    write_parquet(
        dest,
        vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("value_m3s", DataType::Float64, false),
        ],
        vec![
            int32(rows.iter().map(|r| r.0)),
            int32(rows.iter().map(|r| r.1)),
            int32(rows.iter().map(|_| 0)),
            float64(rows.iter().map(|r| r.2)),
        ],
    );
}

fn write_ar_coefficients(dest: &Path, stage_ids: &[i32]) {
    let rows: Vec<(i32, i32, f64)> = stage_ids
        .iter()
        .flat_map(|&s| [(s, 1, 0.5), (s, 2, 0.2)])
        .collect();
    write_parquet(
        dest,
        vec![
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("lag", DataType::Int32, false),
            Field::new("coefficient", DataType::Float64, false),
        ],
        vec![
            int32(rows.iter().map(|_| 0)),
            int32(rows.iter().map(|r| r.0)),
            int32(rows.iter().map(|r| r.1)),
            float64(rows.iter().map(|r| r.2)),
        ],
    );
}

/// The d28 system on the rv0 calendar, its inflow from `source`.
fn rv0_deck(source: LagSource, dir: &Path) {
    copy_toy_case(&Path::new(env!("CARGO_MANIFEST_DIR")).join(BASE_DECK), dir);
    let own_lags = matches!(source, LagSource::OwnPar2);

    let stages: Vec<serde_json::Value> = STAGES
        .iter()
        .enumerate()
        .map(|(id, &(start, end, season, openings))| {
            let days = (chrono::NaiveDate::parse_from_str(end, "%Y-%m-%d").unwrap()
                - chrono::NaiveDate::parse_from_str(start, "%Y-%m-%d").unwrap())
            .num_days();
            serde_json::json!({
                "id": id,
                "start_date": start,
                "end_date": end,
                "season_id": season,
                "blocks": [{"id": 0, "name": "SINGLE", "hours": (days * 24) as f64}],
                "state_variables": {"storage": true, "inflow_lags": own_lags},
                "num_openings": openings,
                "sampling_method": "saa",
            })
        })
        .collect();
    edit_json(&dir.join("stages.json"), |deck| {
        deck["stages"] = serde_json::Value::Array(stages);
        if own_lags {
            deck["pre_study_stages"] = serde_json::json!([
                {"id": -2, "start_date": "2024-09-01", "end_date": "2024-10-01", "season_id": 8},
                {"id": -1, "start_date": "2024-10-01", "end_date": "2024-11-01", "season_id": 9},
            ]);
        }
    });
    edit_json(&dir.join("initial_conditions.json"), |ic| {
        ic["recent_observations"] = OBSERVATIONS
            .iter()
            .map(|&(start, end, q)| {
                serde_json::json!({
                    "hydro_id": 0, "start_date": start, "end_date": end, "value_m3s": q
                })
            })
            .collect();
    });
    edit_json(&dir.join("config.json"), |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{"type": "iteration_limit", "limit": 2}]);
        config["simulation"]["selection"]["num_scenarios"] = SIMULATED_SCENARIOS.into();
        if own_lags {
            config["training"]["scenario_source"]
                .as_object_mut()
                .unwrap()
                .remove("inflow");
        }
    });

    let scenarios = dir.join("scenarios");
    let study_ids: Vec<i32> = (0..STAGES.len())
        .map(|t| i32::try_from(t).unwrap())
        .collect();
    if own_lags {
        std::fs::remove_file(scenarios.join("external_inflow_scenarios.parquet"))
            .expect("drop the external scenarios");
        let ids: Vec<i32> = [-2, -1].into_iter().chain(study_ids).collect();
        write_seasonal_stats(
            &scenarios.join("inflow_seasonal_stats.parquet"),
            "hydro_id",
            "mean_m3s",
            "std_m3s",
            &ids.iter().map(|&s| (0, s, 60.0, 15.0)).collect::<Vec<_>>(),
        );
        write_ar_coefficients(&scenarios.join("inflow_ar_coefficients.parquet"), &ids);
    } else {
        write_seasonal_stats(
            &scenarios.join("inflow_seasonal_stats.parquet"),
            "hydro_id",
            "mean_m3s",
            "std_m3s",
            &study_ids
                .iter()
                .map(|&s| (0, s, 60.0, 15.0))
                .collect::<Vec<_>>(),
        );
        write_external_scenarios(&scenarios.join("external_inflow_scenarios.parquet"));
    }
}

/// The rv0 study with its lag state at [`BOUNDARY_LAG_DEPTH`] and one boundary cut whose
/// slopes are [`SLOPES`] on hydro 0's lags.
fn rv0_study_with_boundary(source: LagSource, case: &Path, boundary: &Path) -> StudySetup {
    rv0_deck(source, case);
    let (_, mut setup) = fresh_system_and_setup_with_boundary(
        case,
        BoundaryStateRequirements::present(BOUNDARY_LAG_DEPTH),
        |_| {},
    );
    let state = setup.stage_state();
    assert_eq!(state.hydro_count, 1, "{source:?}: one hydro");
    assert_eq!(
        state.max_par_order, BOUNDARY_LAG_DEPTH as usize,
        "{source:?}: the lag state holds the boundary's depth"
    );
    let lags = state_lag_dims(state);
    let mut coefficients = vec![0.0; setup.fcf.state_dimension];
    for (l, &slope) in SLOPES.iter().enumerate() {
        coefficients[lags.start + l * state.hydro_count] = slope;
    }
    inject_synthetic_boundary_cut(&mut setup, boundary, INTERCEPT, &coefficients);
    setup
}

/// The stage's realized incremental inflow of hydro 0.
fn inflow(scenario: &SimulationScenarioResult, stage: usize) -> f64 {
    scenario.stages[stage]
        .hydros
        .iter()
        .find(|h| h.hydro_id == 0)
        .expect("hydro 0 is reported")
        .incremental_inflow_m3s
}

fn terminal_future_cost(scenario: &SimulationScenarioResult) -> f64 {
    let costs = &scenario.stages[TERMINAL].costs;
    costs
        .iter()
        .find(|c| c.block_id.is_none())
        .or_else(|| costs.first())
        .expect("the terminal stage reports its costs")
        .future_cost
}

fn assert_terminal_cut_at_civil_month_means(source: LagSource) {
    let case = tempfile::tempdir().expect("tempdir");
    let boundary = tempfile::tempdir().expect("tempdir");
    let mut setup = rv0_study_with_boundary(source, case.path(), boundary.path());

    let par_order = setup.training_ctx().stochastic.par().max_order();
    match source {
        LagSource::OwnPar2 => assert_eq!(par_order, 2, "{source:?}: PAR order"),
        LagSource::ExternalOrderZero => assert_eq!(par_order, 0, "{source:?}: PAR order"),
    }
    let terminal_point = setup.training_ctx().cut_state_layouts[TERMINAL].lag_point();
    assert_eq!(
        terminal_point.mode(),
        LagPointMode::Closing,
        "{source:?}: the partial December closes December"
    );

    let scenarios = run_simulation(&mut setup, 1);
    assert_eq!(scenarios.len(), SIMULATED_SCENARIOS as usize);

    let mut december_draws = Vec::new();
    for scenario in &scenarios {
        let q: Vec<f64> = (0..STAGES.len()).map(|t| inflow(scenario, t)).collect();
        let november = (WEEK_DAYS * q[..4].iter().sum::<f64>() + STRADDLE_NOVEMBER_DAYS * q[4])
            / NOVEMBER_DAYS;
        let december =
            (STRADDLE_DECEMBER_DAYS * q[4] + PARTIAL_DECEMBER_DAYS * q[TERMINAL]) / DECEMBER_DAYS;
        let civil = INTERCEPT + SLOPES[0] * december + SLOPES[1] * november;
        let got = terminal_future_cost(scenario) / DEFAULT_COST_SCALE_FACTOR;

        // Alternative readings of the December lag the test must tell apart.
        let partial_only = INTERCEPT + SLOPES[0] * q[TERMINAL] + SLOPES[1] * november;
        let whole_straddle_in_december = INTERCEPT
            + SLOPES[0] * (WEEK_DAYS * q[4] + PARTIAL_DECEMBER_DAYS * q[TERMINAL])
                / (WEEK_DAYS + PARTIAL_DECEMBER_DAYS)
            + SLOPES[1] * november;

        eprintln!(
            "{source:?} scenario {}: Q = {q:?}; nov = {november:.6}, dec = {december:.6}; \
             θ = {got:.9}, civil = {civil:.9}, partial-only = {partial_only:.9}, \
             whole-straddle = {whole_straddle_in_december:.9}",
            scenario.scenario_id
        );
        assert!(
            (got - civil).abs() <= TOLERANCE * civil.abs(),
            "{source:?} scenario {}: terminal θ = {got}, the civil-month closed form is {civil} \
             (partial-only {partial_only}, whole straddle in December \
             {whole_straddle_in_december})",
            scenario.scenario_id
        );
        for (name, alias) in [
            ("partial-only", partial_only),
            ("whole-straddle", whole_straddle_in_december),
        ] {
            assert!(
                (alias - civil).abs() > 1e2 * TOLERANCE * civil.abs(),
                "{source:?} scenario {}: the {name} reading {alias} is within tolerance of the \
                 civil form {civil}, so the check could hold vacuously",
                scenario.scenario_id
            );
        }
        december_draws.push(q[TERMINAL]);
    }
    december_draws.sort_by(f64::total_cmp);
    december_draws.dedup();
    assert!(
        december_draws.len() >= 2,
        "{source:?}: every scenario drew the same December inflow, so Φ never varied"
    );
}

#[test]
fn rv0_terminal_cut_reads_civil_month_lags_from_its_own_par2() {
    assert_terminal_cut_at_civil_month_means(LagSource::OwnPar2);
}

#[test]
fn rv0_terminal_cut_reads_civil_month_lags_widened_by_the_boundary_on_external_scenarios() {
    assert_terminal_cut_at_civil_month_means(LagSource::ExternalOrderZero);
}
