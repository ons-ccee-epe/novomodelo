//! Deterministic test suite for the SDDP pipeline.
//!
//! Each case is fully deterministic — constant load (zero variance), no
//! stochastic inflows — so the optimal cost is hand-computable, which is what
//! licenses the exact cost asserts and tight convergence bounds below.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::too_many_lines
)]

use novomodelo_io::config::{
    BackwardScheduler, Config, InflowResidualDistribution, SelectionMethod, SimulationSelection,
    StoppingRuleConfig,
};
use novomodelo_io::constraints::ScenarioLayer;
use novomodelo_io::output::simulation_writer::HydroSpillageSplit;
use novomodelo_io::test_support::column_classes::ColumnClass;
use novomodelo_io::test_support::{producer_block_defaults, stage_cuts_payload_defaults};
use novomodelo_sddp::scenario_result_channel;
use std::num::NonZeroU32;
use std::path::Path;

use novomodelo_core::scenario::ScenarioSource;
use novomodelo_core::{BlockMode, EntityId};
use novomodelo_io::{
    FphaHyperplaneRow, HydroBoundsRow, PolicyCutRecord, STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
    StageCutsPayload, parse_fpha_hyperplanes, parse_hydro_bounds, write_fpha_hyperplanes,
    write_policy_checkpoint,
};
use novomodelo_sddp::{
    FrozenTurbiningHydro, SimulationHydroResult, SimulationWeighting, StudySetup,
    aggregate_simulation,
    hydro_models::prepare_hydro_models,
    indexer::{BlockIdx, HydroSys},
    lead_time::resolve_spread,
    setup::prepare_stochastic,
    simulation::SimulationThermalResult,
};
use novomodelo_solver::{ActiveSolver, SolverInterface};
use novomodelo_stochastic::par::HydroEstimationEntry;

mod common;
use common::constraint_oracle_cases::{cells, write_generic};
use common::row_layout::{
    held, hydro_block_row, hydro_block_rows, hydro_stage_value, thermal_block_rows,
};
use common::selection_fingerprint::SelectionFingerprint;
use common::{
    D03_EXPECTED_COST, StubComm, build_setup_for_case, d51_with_dead_bus1_group, edit_json,
    fresh_setup_with, fresh_system_and_setup_with,
};

fn all_hydro_block_rows(
    rows: &[SimulationHydroResult],
) -> impl Iterator<Item = &SimulationHydroResult> {
    rows.iter().filter(|row| row.block_id.is_some())
}

fn all_thermal_block_rows(
    rows: &[SimulationThermalResult],
) -> impl Iterator<Item = &SimulationThermalResult> {
    rows.iter().filter(|row| row.block_id.is_some())
}

/// Train a case (`StubComm`, `ActiveSolver`, seed 42, 1 thread) and return the
/// setup, the canonicalized system, the training result, and the live solver.
fn train_deterministic_case(
    case_dir: &Path,
) -> (
    StudySetup,
    novomodelo_core::System,
    novomodelo_sddp::TrainingResult,
    ActiveSolver,
) {
    train_case_with(case_dir, |_| {}, |_| {})
}

/// [`train_deterministic_case`] with `edit_config` applied to the parsed config
/// before the setup is built and `configure` applied to the setup before training.
fn train_case_with(
    case_dir: &Path,
    edit_config: impl FnOnce(&mut Config),
    configure: impl FnOnce(&mut StudySetup),
) -> (
    StudySetup,
    novomodelo_core::System,
    novomodelo_sddp::TrainingResult,
    ActiveSolver,
) {
    let config_path = case_dir.join("config.json");
    let mut config = novomodelo_io::parse_config(&config_path).expect("config must parse");
    edit_config(&mut config);

    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let training_source = config
        .training_scenario_source(&config_path)
        .expect("training_scenario_source must parse");
    let prepare_result = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &training_source,
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = prepare_result.system;
    let stochastic = prepare_result.stochastic;

    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");

    let mut setup = build_setup_for_case(case_dir, &config, &system, stochastic, hydro_models);
    configure(&mut setup);

    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");

    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(outcome.error.is_none(), "expected no training error");
    (setup, system, outcome.result, solver)
}

/// Train a case and return the result plus the live solver, so callers can
/// inspect `solver.statistics()` after training.
fn run_deterministic_with_solver(
    case_dir: &Path,
) -> (novomodelo_sddp::TrainingResult, ActiveSolver) {
    let (_setup, _system, result, solver) = train_deterministic_case(case_dir);
    (result, solver)
}

/// Train a case and return the setup (for post-train state introspection via
/// `stage_state()`, or driving a subsequent simulation), the canonicalized
/// system, and the training result.
fn run_deterministic_with_setup(
    case_dir: &Path,
) -> (
    StudySetup,
    novomodelo_core::System,
    novomodelo_sddp::TrainingResult,
) {
    let (setup, system, result, _solver) = train_deterministic_case(case_dir);
    (setup, system, result)
}

/// Train a case (`StubComm`, `ActiveSolver`, seed 42, 1 thread) and return the result.
fn run_deterministic(case_dir: &Path) -> novomodelo_sddp::TrainingResult {
    run_deterministic_with_solver(case_dir).0
}

/// Train with 1-scenario simulation enabled, then simulate, returning the
/// training result, per-scenario results, and the aggregate summary.
fn run_with_simulation(
    case_dir: &Path,
) -> (
    novomodelo_sddp::TrainingResult,
    Vec<novomodelo_sddp::SimulationScenarioResult>,
    novomodelo_sddp::SimulationSummary,
) {
    let config_path = case_dir.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).expect("config must parse");

    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let pr = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = pr.system;
    let stochastic = pr.stochastic;

    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");

    let mut config_with_sim = config.clone();
    config_with_sim.simulation.enabled = true;
    config_with_sim.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 1 });

    let mut setup = build_setup_for_case(
        case_dir,
        &config_with_sim,
        &system,
        stochastic,
        hydro_models,
    );

    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");

    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(outcome.error.is_none(), "expected no training error");
    let result = outcome.result;

    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("simulation workspace pool must build");

    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);

    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

    let local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("simulate must return Ok");

    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    let sim_config = setup.simulation_config();
    let (summary, _gathered) = aggregate_simulation(
        &local_costs.costs,
        sim_config,
        &comm,
        SimulationWeighting::Uniform,
    )
    .expect("aggregate_simulation must succeed");

    (result, scenario_results, summary)
}

fn assert_cost(actual: f64, expected: f64, tolerance: f64, case_name: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{case_name}: expected cost {expected}, got {actual} (diff={} > tolerance={tolerance})",
        (actual - expected).abs()
    );
}

/// Write a single-row `hydro_energy_productivity.parquet` supplying a per-hydro
/// `ρ_eq` override (`stage_id = NULL`, applies to all stages). Lets FPHA cases
/// without VHA geometry pass the FPHA correctness gate without changing LP economics.
fn write_energy_productivity_override(
    dest: &std::path::Path,
    hydro_id: i32,
    equivalent_productivity_mw_per_m3s: f64,
) {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, true),
        Field::new(
            "equivalent_productivity_mw_per_m3s",
            DataType::Float64,
            true,
        ),
        Field::new("reference_outflow_m3s", DataType::Float64, true),
        Field::new(
            "specific_productivity_mw_per_m3s_per_m",
            DataType::Float64,
            true,
        ),
        Field::new(
            "integrated_equivalent_productivity_mw_per_m3s",
            DataType::Float64,
            true,
        ),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![hydro_id])),
            Arc::new(Int32Array::from(vec![None::<i32>])),
            Arc::new(Float64Array::from(vec![equivalent_productivity_mw_per_m3s])),
            Arc::new(Float64Array::from(vec![None::<f64>])),
            Arc::new(Float64Array::from(vec![None::<f64>])),
            Arc::new(Float64Array::from(vec![None::<f64>])),
        ],
    )
    .expect("valid RecordBatch for hydro_energy_productivity override");

    let file = std::fs::File::create(dest).expect("create hydro_energy_productivity.parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter for override");
    writer.write(&batch).expect("write override batch");
    writer.close().expect("close override writer");
}

/// Recursively copies `src` into a fresh [`tempfile::TempDir`], skipping the
/// gitignored `output/` subtree. Materializes an alternate bound-file
/// configuration of a committed case without mutating the tracked fixture.
fn copy_case_dir(src: &Path) -> tempfile::TempDir {
    fn copy_recursive(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).expect("create_dir_all for case copy");
        for entry in std::fs::read_dir(src).expect("read_dir for case copy") {
            let entry = entry.expect("dir entry for case copy");
            let file_type = entry.file_type().expect("file_type for case copy");
            let src_path = entry.path();
            if file_type.is_dir() {
                if entry.file_name() == "output" {
                    continue;
                }
                copy_recursive(&src_path, &dst.join(entry.file_name()));
            } else {
                std::fs::copy(&src_path, dst.join(entry.file_name()))
                    .expect("copy file for case copy");
            }
        }
    }
    let tmp = tempfile::tempdir().expect("tempdir must succeed");
    copy_recursive(src, tmp.path());
    tmp
}

/// One `constraints/thermal_bounds.parquet` row; `block_id = None` is a
/// stage-wide row.
struct ThermalBoundRow {
    thermal_id: i32,
    stage_id: i32,
    block_id: Option<i32>,
    max_generation_mw: Option<f64>,
    cost_per_mwh: Option<f64>,
}

/// Writes `constraints/thermal_bounds.parquet` at `dest` holding exactly `rows`.
fn write_thermal_bound_rows(dest: &Path, rows: &[ThermalBoundRow]) {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![
        Field::new("thermal_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("max_generation_mw", DataType::Float64, true),
        Field::new("cost_per_mwh", DataType::Float64, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(
                rows.iter().map(|r| r.thermal_id),
            )),
            Arc::new(Int32Array::from_iter_values(
                rows.iter().map(|r| r.stage_id),
            )),
            Arc::new(rows.iter().map(|r| r.block_id).collect::<Int32Array>()),
            Arc::new(
                rows.iter()
                    .map(|r| r.max_generation_mw)
                    .collect::<Float64Array>(),
            ),
            Arc::new(
                rows.iter()
                    .map(|r| r.cost_per_mwh)
                    .collect::<Float64Array>(),
            ),
        ],
    )
    .expect("valid RecordBatch for thermal bound rows");

    let file = std::fs::File::create(dest).expect("create thermal_bounds.parquet override");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter for override");
    writer.write(&batch).expect("write override batch");
    writer.close().expect("close override writer");
}

/// Expected total cost for D02 (single hydro, 2 stages, deterministic inflows).
/// Derivation: κ=2.628, S₀=100hm³, inflows=[40,10]m³/s, demand=80MW.
/// Terminal stage turbines at 50m³/s capacity. Backward pass shows optimal
/// storage at stage boundary = 105.12 hm³.
///
/// Analytical thermal cost is `23_635_000 / 9 ≈ 2_626_111.11 $`. With
/// `turbined_cost = 0.01 $/(m³/s·h)` applied to every hydro's turbine column
/// (see `fill_turbine_columns` in `lp::builder::columns`), the
/// deterministic LB adds a fixed regularization contribution of
/// `5_785 / 9 ≈ 642.78 $` (= 0.01 · 730 · (25_000/657 + 50) summed across the
/// two stages' turbined flows). Total = `23_640_785 / 9 ≈ 2_626_753.89 $`.
///
/// derived: thermal cost `23_635_000 / 9` plus the turbined-cost term `5_785 / 9`.
pub const D02_EXPECTED_COST: f64 = 23_640_785.0 / 9.0;

/// Expected total cost for D05 (FPHA constant-head, same physical setup as D02).
///
/// D05's `penalties.json` sets `turbined_cost = 0.0`, so the universal
/// turbined-cost regularization (which lifts D02 by `5_785 / 9 ≈ 642.78 $`)
/// contributes nothing here. The LB collapses to the pre-regularization
/// analytical value `23_635_000 / 9 ≈ 2_626_111.11 $` used to validate the
/// FPHA constant-head encoding against D02's hand-computed cost.
///
/// derived: D02's thermal cost `23_635_000 / 9`, with no turbined-cost term.
pub const D05_EXPECTED_COST: f64 = 23_635_000.0 / 9.0;

/// Two-stage pure thermal dispatch. Optimal cost is hand-computable.
///
/// ## Case setup
///
/// - 1 bus, 2 thermal plants (merit order), deterministic load 20 MW,
///   2 stages each with 730 hours, no hydro.
///
/// ## Expected cost derivation
///
/// - T0: capacity 15 MW at $5/MWh → dispatched at full capacity
/// - T1: capacity 15 MW at $10/MWh → dispatched at 5 MW to cover residual load
/// - Cost per stage = (15 × 5.0 + 5 × 10.0) × 730 = 125.0 × 730 = 91,250 $
/// - Total (2 stages) = 2 × 91,250 = **182,500 $**
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d01_thermal_dispatch() {
    let case_dir = Path::new("../../examples/deterministic/d01-thermal-dispatch");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, 182_500.0, 1e-6, "D01");
    assert!(
        result.iterations <= 10,
        "D01: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D01: gap={:.2e}",
        result.final_gap
    );
}

/// Two-stage hydrothermal dispatch. Optimal cost is hand-computed via LP.
///
/// ## Case setup
///
/// - 1 bus, 1 thermal (T0: 100 MW at $50/MWh), 1 hydro (H0: constant
///   productivity 1.0 MW/(m3/s), max 50 m3/s / 50 MW, storage 0–200 hm3)
/// - Deterministic inflows: 40.0 m3/s (stage 0) and 10.0 m3/s (stage 1)
/// - Deterministic load: 80.0 MW per stage
/// - Initial storage: 100.0 hm3
/// - 2 stages, 730 h each, no discounting
///
/// ## Expected cost
///
/// See [`D02_EXPECTED_COST`] for the full derivation. The optimal cost is
/// 23 635 000 / 9 ≈ 2 626 111.111... $, achieved by:
/// - Stage 0: turb₀ = 100/2.628 ≈ 38.05 m3/s, gen_th₀ ≈ 41.95 MW
/// - Stage 1: turb₁ = 50 m3/s (full capacity), gen_th₁ = 30 MW
/// - Storage at end of stage 0: exactly 40·2.628 = 105.12 hm3
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d02_single_hydro() {
    let case_dir = Path::new("../../examples/deterministic/d02-single-hydro");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, D02_EXPECTED_COST, 1e-4, "D02");
    assert!(
        result.iterations <= 10,
        "D02: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D02: gap={:.2e}",
        result.final_gap
    );
}

/// Behavioral: `modeling.cost_scale_factor` is objective conditioning only —
/// D02 trained at a non-default factor converges to the SAME cost as the
/// default-factor run (scale-invariance of the model — the real correctness
/// claim; the LP builder divides
/// by the resolved factor at template build and every reporting boundary
/// multiplies back, so the argmin — and its cost — does not depend on which
/// factor was configured).
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d02_single_hydro_cost_scale_invariant() {
    let case_dir = Path::new("../../examples/deterministic/d02-single-hydro");

    let default_result = run_deterministic(case_dir);
    assert_cost(
        default_result.final_lb,
        D02_EXPECTED_COST,
        1e-4,
        "D02-default-factor",
    );

    for non_default_factor in [10_000.0, 5_000_000.0] {
        let mut setup = fresh_setup_with(case_dir, |config| {
            config.modeling.cost_scale_factor = Some(non_default_factor);
        });
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "cost_scale_factor={non_default_factor}: expected no training error"
        );
        assert_cost(
            outcome.result.final_lb,
            D02_EXPECTED_COST,
            1e-4,
            &format!("D02-factor-{non_default_factor}"),
        );
        assert!(
            (outcome.result.final_lb - default_result.final_lb).abs() < 1e-3,
            "cost_scale_factor={non_default_factor}: final_lb {} must match the \
             default-factor run's final_lb {} to behavioral tolerance",
            outcome.result.final_lb,
            default_result.final_lb
        );
    }
}

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d03_two_hydro_cascade() {
    let case_dir = Path::new("../../examples/deterministic/d03-two-hydro-cascade");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, D03_EXPECTED_COST, 1e-4, "D03");
    assert!(
        result.iterations <= 10,
        "D03: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D03: gap={:.2e}",
        result.final_gap
    );
}

/// Two-stage 2-bus transmission dispatch with line export limit.
/// B0 has excess hydro capacity and exports via 15 MW line to B1 (deficit region).
/// H0 covers B0 demand + export (thermal = 0). B1 has 5 MW unmet deficit/stage.
/// H1 depleted to minimize loss. Analytical thermal+deficit cost is
/// `5_263_443_883 / 657 ≈ 8_011_330.11 $`. With the universal `turbined_cost`
/// regularization applied to both hydros' turbine columns, the LB lifts to
/// `5_264_062_704 / 657 ≈ 8_012_272.00 $` (delta `≈ 941.89 $`).
///
/// derived: thermal and deficit cost `5_263_443_883 / 657` plus the turbined-cost term.
pub const D04_EXPECTED_COST: f64 = 5_264_062_704.0 / 657.0;

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d04_transmission() {
    let case_dir = Path::new("../../examples/deterministic/d04-transmission");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, D04_EXPECTED_COST, 1e-4, "D04");
    assert!(
        result.iterations <= 10,
        "D04: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D04: gap={:.2e}",
        result.final_gap
    );
}

/// Two-stage FPHA hydrothermal dispatch with single hyperplane (constant-productivity equivalent).
/// Identical to D02 except H0 uses FPHA model with one hyperplane per stage encoding
/// `gen = 1.0 × turbined_flow` (γ₀=0, γᵥ=0, γ_q=1.0, γ_s=0.0).
/// LP must match D02 exactly; cost tolerance 1e-6.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d05_fpha_constant_head() {
    let case_dir = Path::new("../../examples/deterministic/d05-fpha-constant-head");

    // ρ_eq = 1.0 is LP-neutral here: D05's FPHA hyperplane encodes
    // gen_h = 1.0 × turbined_m3s, matching the override scalar.
    let case = copy_case_dir(case_dir);
    write_energy_productivity_override(
        &case.path().join("system/hydro_energy_productivity.parquet"),
        0,
        1.0,
    );

    let result = run_deterministic(case.path());
    assert_cost(result.final_lb, D05_EXPECTED_COST, 1e-6, "D05");
    assert!(
        result.iterations <= 10,
        "D05: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D05: gap={:.2e}",
        result.final_gap
    );
}

/// Expected total cost for D06 (variable-head FPHA, 2 planes per stage).
///
/// ## Case setup
///
/// Same physical system as D02/D05: 1 bus, 1 thermal (T0: 100 MW at $50/MWh),
/// 1 hydro (H0: max 50 m3/s, storage 0–200 hm3), demand 80 MW, 2 stages × 730 h,
/// initial storage 100 hm3, deterministic inflows 40/10 m3/s.
///
/// H0 uses 2 precomputed FPHA hyperplanes (stage_id = null, valid for all stages):
/// - Plane 0: γ₀=0.0, γᵥ=0.002, γ_q=0.8, γ_s=0.0, κ_scale=1.0
/// - Plane 1: γ₀=0.0, γᵥ=0.001, γ_q=0.95, γ_s=0.0, κ_scale=1.0
///
/// ## FPHA constraint formulation in novomodelo-sddp
///
/// The LP builder implements the FPHA constraint using the **average** of
/// incoming and outgoing storage, not solely outgoing storage:
///
/// ```text
/// gen_h ≤ γ₀ + γᵥ/2·V_in + γᵥ/2·V_out + γ_q·q + γ_s·s
/// ```
///
/// This encodes the average forebay head over the stage interval.
/// V_in is pinned by the `storage_in` column bounds at the reference point
/// (previous iteration's trial value or the initial condition).
///
/// ## Analytical derivation (κ = 730·3600/10⁶ = 657/250 = 2.628 hm3 per m3/s)
///
/// ### Stage 1 (terminal, no future value)
///
/// With V_in1 = V_out0, inflow = 10 m3/s, and the turbine cap at 50 m3/s:
///
/// Setting q₁ = 50 m3/s (max) requires V_out0 ≥ 40·κ = 105.12 hm3 so that
/// V_out1 = V_out0 + (10 − 50)·κ ≥ 0.
///
/// At V_out0 = 105.12 hm3 = 40·κ, V_out1 = 0, V_in1 = 40·κ:
/// - Plane 0 bound: 0.002/2·(40·κ + 0) + 0.8·50 = 657/6250 + 40 = 250657/6250 ≈ 40.105 MW
/// - Plane 1 bound: 0.001/2·(40·κ + 0) + 0.95·50 ≈ 47.553 MW
/// - Binding plane: 0 → gen_h1 = 250657/6250 ≈ 40.105 MW
/// - gen_th1 = 80 − 250657/6250 = 249343/6250 ≈ 39.895 MW
/// - Stage 1 cost = (249343/6250) × 730 × 50 = 36404078/25 = 1,456,163.12 $
///
/// ### Stage 0
///
/// The SDDP backward pass places a Benders cut on V_out0. The shadow price
/// of the water-balance constraint drives the optimiser to raise storage
/// from 100 to exactly 40·κ = 105.12 hm3, the minimum needed for q₁ = 50.
///
/// At optimum: q₀ = 25000/657 ≈ 38.0518 m3/s, sp₀ = 0,
/// V_out0 = 2628/25 hm3, V_in0 = 100 hm3.
///
/// Plane 0 binds (with average-storage FPHA):
/// - gen_h0 = 0.002/2·(100 + 2628/25) + 0.8·(25000/657) = 62921137/2053125 ≈ 30.6465 MW
/// - gen_th0 = 80 − gen_h0 = 101328863/2053125 ≈ 49.3535 MW
/// - Stage 0 cost = (101328863/2053125) × 730 × 50 = 405315452/225 ≈ 1,801,402.01 $
///
/// ### Total cost
///
/// Total = 405315452/225 + 36404078/25
///       = 405315452/225 + 327636702/225
///       = **732952154/225 ≈ 3,257,565.1289 $**
///
/// This differs from D02_EXPECTED_COST (≈ 2,626,111.11 $) and D05_EXPECTED_COST
/// because the variable-head FPHA constraints reduce per-unit generation:
/// at q₀ ≈ 38.05 m3/s and mean storage ≈ (100+105.12)/2 hm3, plane 0 gives
/// only ≈ 30.65 MW, and in stage 1 the partial head (from V_in1=105.12, V_out1=0)
/// raises gen_h1 slightly above 40 MW, lowering thermal cost slightly vs D02.
///
/// derived: the two stage costs above, `405_315_452 / 225 + 36_404_078 / 25`.
pub const D06_EXPECTED_COST: f64 = 732_952_154.0 / 225.0;

/// Two-stage FPHA hydrothermal dispatch with 2 variable-head hyperplanes.
///
/// H0 uses 2 precomputed hyperplanes encoding storage-dependent generation
/// (γᵥ > 0). Plane 0 (γᵥ=0.002, γ_q=0.8) and plane 1 (γᵥ=0.001, γ_q=0.95)
/// together approximate the concave production function. Cost differs from D02/D05
/// because head variation reduces per-m3/s generation at typical storage levels.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d06_fpha_variable_head() {
    let case_dir = Path::new("../../examples/deterministic/d06-fpha-variable-head");

    // ρ_eq value is irrelevant to D06 economics — assertions depend only on
    // FPHA hyperplane evaluation, not on ρ_eq.
    let case = copy_case_dir(case_dir);
    write_energy_productivity_override(
        &case.path().join("system/hydro_energy_productivity.parquet"),
        0,
        1.0,
    );

    let result = run_deterministic(case.path());
    assert_cost(result.final_lb, D06_EXPECTED_COST, 1e-4, "D06");
    assert!(
        result.iterations <= 10,
        "D06: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D06: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - D02_EXPECTED_COST).abs() > 1.0,
        "D06: cost must differ from D02 (variable head changes economics)"
    );
}

/// Two-stage FPHA hydrothermal dispatch with computed hyperplanes from VHA geometry.
///
/// ## Case setup
///
/// Same physical system as D02/D05/D06: 1 bus, 1 thermal (T0: 100 MW at $50/MWh),
/// 1 hydro (H0: max 50 m3/s, storage 0–200 hm3), demand 80 MW, 2 stages × 730 h,
/// initial storage 100 hm3, deterministic inflows 40/10 m3/s.
///
/// H0 uses `"source": "computed"` in `hydro_production_models.json`. The fitting
/// pipeline reads the VHA curve from `system/hydro_geometry.parquet`, evaluates
/// the production function φ(V, q) using the tailrace, hydraulic losses, and
/// efficiency fields in `hydros.json`, and fits FPHA hyperplanes automatically.
///
/// ## Geometry
///
/// VHA curve: 5 breakpoints over 0–200 hm3. Forebay heights 350–400 m (well above
/// the constant tailrace at 300 m), giving a net head of ~50–100 m. Factor losses
/// of 3% and constant efficiency of 92% are applied.
///
/// The asserted cost is the converged optimum (LB == UB), distinct from D06's
/// value because the computed fitting uses a different discretization grid and
/// plane count than D06's precomputed planes. Backend-agnostic to tolerance.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d07_fpha_computed() {
    let case_dir = Path::new("../../examples/deterministic/d07-fpha-computed");
    let result = run_deterministic(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D07: gap={:.2e}",
        result.final_gap
    );
    assert!(
        result.iterations <= 10,
        "D07: iterations={}",
        result.iterations
    );
    assert!(
        result.final_lb > 0.0,
        "D07: final_lb={} must be positive",
        result.final_lb
    );
    assert_cost(result.final_lb, 3_657_537.696_594_757, 1.0, "D07");
}

// ---------------------------------------------------------------------------
// D-case energy-output correctness sweep (d02, d03)
// ---------------------------------------------------------------------------

/// Conversion factor from hm³·MW/(m³/s) to MWh (= 10⁶ / 3600).
///
/// `stored_energy_mwh = (volume_hm3 − V_min) × ρ_acum_integrated × ENERGY_FACTOR`
const ENERGY_FACTOR: f64 = 1.0e6 / 3600.0;

/// Expected `ρ_eq` and `ρ_acum` for D02 (single hydro, `constant_productivity = 1.0`,
/// no downstream).
///
/// `ρ_eq = 1.0` MW/(m³/s) — read directly from `hydros.json`.
/// `ρ_acum = 1.0` — H0 has no downstream, so accumulated = own `ρ_eq`.
const D02_RHO_EQ: f64 = 1.0;
const D02_RHO_ACUM: f64 = 1.0;

/// Stage-0 initial storage for D02 H0 \[hm³\] from `boundary_conditions.json`.
const D02_H0_V_INIT: f64 = 100.0;

/// Deterministic stage-0 inflow for D02 H0 \[m³/s\].
///
/// From the D02 scenario parquet (std = 0): mean = 40.0 m³/s.
const D02_H0_STAGE0_INFLOW: f64 = 40.0;

/// Deterministic stage-1 inflow for D02 H0 \[m³/s\].
///
/// From the D02 scenario parquet (std = 0): mean = 10.0 m³/s.
const D02_H0_STAGE1_INFLOW: f64 = 10.0;

/// Expected `ρ_eq` and `ρ_acum` for D03 H0.
///
/// `ρ_eq(H0) = 1.0` — from `hydros.json`, `constant_productivity`.
/// `ρ_acum(H0) = 2.0` — H0 is upstream of H1; accumulated = ρ_eq(H0) + ρ_eq(H1).
const D03_H0_RHO_EQ: f64 = 1.0;
const D03_H0_RHO_ACUM: f64 = 2.0;

/// Expected `ρ_eq` and `ρ_acum` for D03 H1.
///
/// `ρ_eq(H1) = 1.0` — from `hydros.json`, `constant_productivity`.
/// `ρ_acum(H1) = 1.0` — H1 has no downstream.
const D03_H1_RHO_EQ: f64 = 1.0;
const D03_H1_RHO_ACUM: f64 = 1.0;

/// Stage-0 initial storage for D03 H0 \[hm³\] from `boundary_conditions.json`.
const D03_H0_V_INIT: f64 = 80.0;

/// Stage-0 initial storage for D03 H1 \[hm³\] from `boundary_conditions.json`.
const D03_H1_V_INIT: f64 = 50.0;

/// Verify the natural-inflow-energy and stored-energy columns in
/// `simulation/hydros` for D02 and D03. Both use `ConstantProductivity` hydros
/// (bypassing the FPHA gate), so `ρ_eq` and `ρ_acum` are directly computable
/// from `hydros.json` without running the LP. Neither deck declares VHA geometry,
/// so the integrated cascade grid `stored_energy_*_mwh` reads is bit-identical to
/// `ρ_acum` and the `*_RHO_ACUM` constants serve both.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d_case_energy_outputs() {
    const TOL: f64 = 1e-6;
    const V_MIN: f64 = 0.0; // both cases have min_storage_hm3 = 0

    // ── D02: single hydro, 2 stages ──────────────────────────────────────────
    {
        let case_dir = Path::new("../../examples/deterministic/d02-single-hydro");
        let (_result, scenario_results, _summary) = run_with_simulation(case_dir);

        assert_eq!(scenario_results.len(), 1, "D02: expected 1 scenario");
        let scenario = &scenario_results[0];
        assert_eq!(scenario.stages.len(), 2, "D02: expected 2 stages");

        for stage_result in &scenario.stages {
            let stage = stage_result.stage_id as usize;
            assert_eq!(
                all_hydro_block_rows(&stage_result.hydros).count(),
                1,
                "D02 stage {stage}: expected 1 hydro result"
            );
            let equivalent_productivity_mw_per_m3s =
                hydro_stage_value(&stage_result.hydros, 0, |h| {
                    h.equivalent_productivity_mw_per_m3s
                });
            let accumulated_productivity_mw_per_m3s =
                hydro_stage_value(&stage_result.hydros, 0, |h| {
                    h.accumulated_productivity_mw_per_m3s
                });
            let incremental_inflow_m3s =
                hydro_stage_value(&stage_result.hydros, 0, |h| h.incremental_inflow_m3s);
            let incremental_inflow_energy_mw =
                hydro_stage_value(&stage_result.hydros, 0, |h| h.incremental_inflow_energy_mw);
            let storage_initial_hm3 =
                hydro_stage_value(&stage_result.hydros, 0, |h| h.storage_initial_hm3);
            let integrated_accumulated_productivity_mw_per_m3s =
                hydro_stage_value(&stage_result.hydros, 0, |h| {
                    h.integrated_accumulated_productivity_mw_per_m3s
                });
            let stored_energy_initial_mwh =
                hydro_stage_value(&stage_result.hydros, 0, |h| h.stored_energy_initial_mwh);

            let diff_rho_eq = (equivalent_productivity_mw_per_m3s - D02_RHO_EQ).abs();
            assert!(
                diff_rho_eq <= TOL,
                "D02 stage {stage} H0: equivalent_productivity_mw_per_m3s = {equivalent_productivity_mw_per_m3s} (expected {D02_RHO_EQ}, diff = {diff_rho_eq})",
            );

            let diff_rho_acum = (accumulated_productivity_mw_per_m3s - D02_RHO_ACUM).abs();
            assert!(
                diff_rho_acum <= TOL,
                "D02 stage {stage} H0: accumulated_productivity_mw_per_m3s = {accumulated_productivity_mw_per_m3s} (expected {D02_RHO_ACUM}, diff = {diff_rho_acum})",
            );

            let expected_energy = accumulated_productivity_mw_per_m3s * incremental_inflow_m3s;
            let diff_energy = (incremental_inflow_energy_mw - expected_energy).abs();
            assert!(
                diff_energy <= TOL,
                "D02 stage {stage} H0: incremental_inflow_energy_mw = {incremental_inflow_energy_mw} (ρ_acum × inflow = {expected_energy}, diff = {diff_energy})",
            );

            let expected_earm = (storage_initial_hm3 - V_MIN)
                * integrated_accumulated_productivity_mw_per_m3s
                * ENERGY_FACTOR;
            let diff_earm = (stored_energy_initial_mwh - expected_earm).abs();
            assert!(
                diff_earm <= TOL,
                "D02 stage {stage} H0: stored_energy_initial_mwh = {stored_energy_initial_mwh} (expected {expected_earm}, diff = {diff_earm})",
            );
        }

        // Stage 0 against hand-fixed constants (deterministic from inputs),
        // not just field-consistency.
        let hydros_stage0 = &scenario.stages[0].hydros;

        let diff_inflow0 =
            (hydro_stage_value(hydros_stage0, 0, |h| h.incremental_inflow_energy_mw)
                - D02_RHO_ACUM * D02_H0_STAGE0_INFLOW)
                .abs();
        assert!(
            diff_inflow0 <= TOL,
            "D02 stage 0 H0: incremental_inflow_energy_mw = {} (expected {}, diff = {diff_inflow0})",
            hydro_stage_value(hydros_stage0, 0, |h| h.incremental_inflow_energy_mw),
            D02_RHO_ACUM * D02_H0_STAGE0_INFLOW,
        );

        let expected_earm0 = (D02_H0_V_INIT - V_MIN) * D02_RHO_ACUM * ENERGY_FACTOR;
        let diff_earm0 = (hydro_stage_value(hydros_stage0, 0, |h| h.stored_energy_initial_mwh)
            - expected_earm0)
            .abs();
        assert!(
            diff_earm0 <= TOL,
            "D02 stage 0 H0: stored_energy_initial_mwh = {} (expected {expected_earm0}, diff = {diff_earm0})",
            hydro_stage_value(hydros_stage0, 0, |h| h.stored_energy_initial_mwh),
        );

        let hydros_stage1 = &scenario.stages[1].hydros;

        let diff_inflow1 =
            (hydro_stage_value(hydros_stage1, 0, |h| h.incremental_inflow_energy_mw)
                - D02_RHO_ACUM * D02_H0_STAGE1_INFLOW)
                .abs();
        assert!(
            diff_inflow1 <= TOL,
            "D02 stage 1 H0: incremental_inflow_energy_mw = {} (expected {}, diff = {diff_inflow1})",
            hydro_stage_value(hydros_stage1, 0, |h| h.incremental_inflow_energy_mw),
            D02_RHO_ACUM * D02_H0_STAGE1_INFLOW,
        );
    }

    // ── D03: two-hydro cascade, 3 stages ─────────────────────────────────────
    {
        let case_dir = Path::new("../../examples/deterministic/d03-two-hydro-cascade");
        let (_result, scenario_results, _summary) = run_with_simulation(case_dir);

        assert_eq!(scenario_results.len(), 1, "D03: expected 1 scenario");
        let scenario = &scenario_results[0];
        assert_eq!(scenario.stages.len(), 3, "D03: expected 3 stages");

        for stage_result in &scenario.stages {
            let stage = stage_result.stage_id as usize;
            assert_eq!(
                all_hydro_block_rows(&stage_result.hydros).count(),
                2,
                "D03 stage {stage}: expected 2 hydro results"
            );

            for hydro_id in [0, 1] {
                let equivalent_productivity_mw_per_m3s =
                    hydro_stage_value(&stage_result.hydros, hydro_id, |h| {
                        h.equivalent_productivity_mw_per_m3s
                    });
                let accumulated_productivity_mw_per_m3s =
                    hydro_stage_value(&stage_result.hydros, hydro_id, |h| {
                        h.accumulated_productivity_mw_per_m3s
                    });
                let incremental_inflow_m3s =
                    hydro_stage_value(&stage_result.hydros, hydro_id, |h| h.incremental_inflow_m3s);
                let incremental_inflow_energy_mw =
                    hydro_stage_value(&stage_result.hydros, hydro_id, |h| {
                        h.incremental_inflow_energy_mw
                    });
                let storage_initial_hm3 =
                    hydro_stage_value(&stage_result.hydros, hydro_id, |h| h.storage_initial_hm3);
                let integrated_accumulated_productivity_mw_per_m3s =
                    hydro_stage_value(&stage_result.hydros, hydro_id, |h| {
                        h.integrated_accumulated_productivity_mw_per_m3s
                    });
                let stored_energy_initial_mwh =
                    hydro_stage_value(&stage_result.hydros, hydro_id, |h| {
                        h.stored_energy_initial_mwh
                    });
                let (expected_rho_eq, expected_rho_acum) = if hydro_id == 0 {
                    (D03_H0_RHO_EQ, D03_H0_RHO_ACUM)
                } else {
                    (D03_H1_RHO_EQ, D03_H1_RHO_ACUM)
                };

                let diff_rho_eq = (equivalent_productivity_mw_per_m3s - expected_rho_eq).abs();
                assert!(
                    diff_rho_eq <= TOL,
                    "D03 stage {stage} H{hydro_id}: equivalent_productivity_mw_per_m3s = {equivalent_productivity_mw_per_m3s} (expected {expected_rho_eq}, diff = {diff_rho_eq})",
                );

                let diff_rho_acum = (accumulated_productivity_mw_per_m3s - expected_rho_acum).abs();
                assert!(
                    diff_rho_acum <= TOL,
                    "D03 stage {stage} H{hydro_id}: accumulated_productivity_mw_per_m3s = {accumulated_productivity_mw_per_m3s} (expected {expected_rho_acum}, diff = {diff_rho_acum})",
                );

                let expected_energy = accumulated_productivity_mw_per_m3s * incremental_inflow_m3s;
                let diff_energy = (incremental_inflow_energy_mw - expected_energy).abs();
                assert!(
                    diff_energy <= TOL,
                    "D03 stage {stage} H{hydro_id}: incremental_inflow_energy_mw = {incremental_inflow_energy_mw} (ρ_acum × inflow = {expected_energy}, diff = {diff_energy})",
                );

                let expected_earm = (storage_initial_hm3 - V_MIN)
                    * integrated_accumulated_productivity_mw_per_m3s
                    * ENERGY_FACTOR;
                let diff_earm = (stored_energy_initial_mwh - expected_earm).abs();
                assert!(
                    diff_earm <= TOL,
                    "D03 stage {stage} H{hydro_id}: stored_energy_initial_mwh = {stored_energy_initial_mwh} (expected {expected_earm}, diff = {diff_earm})",
                );
            }
        }

        // Stage 0 against hand-fixed constants (deterministic from initial conditions).
        let hydros_stage0 = &scenario.stages[0].hydros;

        let expected_earm_h0 = (D03_H0_V_INIT - V_MIN) * D03_H0_RHO_ACUM * ENERGY_FACTOR;
        let diff_earm_h0 = (hydro_stage_value(hydros_stage0, 0, |h| h.stored_energy_initial_mwh)
            - expected_earm_h0)
            .abs();
        assert!(
            diff_earm_h0 <= TOL,
            "D03 stage 0 H0: stored_energy_initial_mwh = {} (expected {expected_earm_h0}, diff = {diff_earm_h0})",
            hydro_stage_value(hydros_stage0, 0, |h| h.stored_energy_initial_mwh),
        );

        let expected_earm_h1 = (D03_H1_V_INIT - V_MIN) * D03_H1_RHO_ACUM * ENERGY_FACTOR;
        let diff_earm_h1 = (hydro_stage_value(hydros_stage0, 1, |h| h.stored_energy_initial_mwh)
            - expected_earm_h1)
            .abs();
        assert!(
            diff_earm_h1 <= TOL,
            "D03 stage 0 H1: stored_energy_initial_mwh = {} (expected {expected_earm_h1}, diff = {diff_earm_h1})",
            hydro_stage_value(hydros_stage0, 1, |h| h.stored_energy_initial_mwh),
        );
    }
}

/// Expected total cost for D08 (single hydro with linearized evaporation, 2 stages).
///
/// ## Case setup
///
/// Same physical system as D02: 1 bus, 1 thermal (T0: 100 MW at $50/MWh),
/// 1 hydro (H0: constant productivity 1.0 MW/(m3/s), max 50 m3/s / 50 MW,
/// storage 0–200 hm3), demand 80 MW, 2 stages × 730 h, initial storage
/// 100 hm3, deterministic inflows 40/10 m3/s.
///
/// H0 has evaporation enabled: `coefficients_mm = [100.0; 12]` (uniform
/// across all 12 calendar months). No `reference_volumes_hm3` — default
/// midpoint (100 hm3) is used.
///
/// ## Geometry (hydro_geometry.parquet)
///
/// Linear VHA: (0 hm3 → 0.5 km²), (100 hm3 → 1.0 km²), (200 hm3 → 1.5 km²).
/// Uniform slope da/dv = 0.005 km²/hm3.
///
/// ## Evaporation coefficient derivation (calendar-month rate)
///
/// Midpoint reference_volume = (0 + 200) / 2 = 100 hm3; a_ref = 1.0 km²,
/// da/dv = 0.005 km²/hm3; monthly_evaporation_mm = 100.
///
/// The flow is a monthly-average rate: `mm_km2_to_m3s = 1 / (3.6 × month_hours)`,
/// dividing by the stage's CALENDAR month, not its nominal 730 h. The two stages
/// therefore carry DIFFERENT coefficients — stage 0 is January (744 h →
/// `1/2678.4`) and stage 1 is February 2024 (696 h leap → `1/2505.6`) — and each
/// deposits only its `stage_hours / month_hours` share of the month's
/// evaporation, the property this case pins. (A `stage_hours` divisor would
/// cancel against the water-balance coupling and deposit a whole month on any
/// stage; see `resolve_evaporation_models`.)
///
/// ## Expected cost
///
/// characterization: the converged lower bound; the calendar-month divisors leave
/// no closed form. D02 is this case without evaporation and must cost less, and
/// the gap must close.
pub const D08_EXPECTED_COST: f64 = 2_628_380.531_119_177;

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d08_evaporation() {
    let case_dir = Path::new("../../examples/deterministic/d08-evaporation");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, D08_EXPECTED_COST, 1e-4, "D08");
    assert!(
        result.iterations <= 10,
        "D08: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D08: gap={:.2e}",
        result.final_gap
    );
    assert!(
        result.final_lb > D02_EXPECTED_COST,
        "D08: cost {:.6} must exceed D02 cost {:.6}",
        result.final_lb,
        D02_EXPECTED_COST
    );
}

/// Expected total cost for D09 (multi-segment deficit, 2 stages).
///
/// ## Case setup
///
/// - 1 bus (B0) with 2 deficit segments:
///   - Segment 0: depth_mw=10.0, cost=$500/MWh (first 10 MW of deficit)
///   - Segment 1: depth_mw=null (unlimited), cost=$5000/MWh (remaining deficit)
/// - 1 thermal (T0): capacity 30 MW at $10/MWh
/// - Deterministic load: 50 MW per stage
/// - 2 stages, 730 hours each, no hydro
///
/// ## Expected cost derivation
///
/// With supply = 30 MW (thermal at full capacity) and demand = 50 MW:
///   deficit = 20 MW per stage
///   - First 10 MW of deficit → segment 0: 10 × $500/MWh
///   - Next 10 MW of deficit → segment 1: 10 × $5000/MWh
///
/// Cost per stage = (30 × 10 + 10 × 500 + 10 × 5000) × 730
///                = (300 + 5000 + 50000) × 730
///                = 55300 × 730
///                = 40,369,000 $
/// Total (2 stages) = 2 × 40,369,000 = **80,738,000 $**
///
/// derived: `2 × (300 + 5000 + 50000) × 730`, the derivation above.
pub const D09_EXPECTED_COST: f64 = 80_738_000.0;

/// Two-stage pure thermal dispatch with 2-segment tiered deficit pricing.
///
/// ## Case setup
///
/// - 1 bus with 2 deficit segments: [10 MW @ $500/MWh, unlimited @ $5000/MWh]
/// - 1 thermal (T0): 30 MW at $10/MWh, deterministic load 50 MW
/// - 2 stages × 730 h, no hydro
///
/// ## Expected cost
///
/// See [`D09_EXPECTED_COST`] for the derivation. With 20 MW deficit per stage
/// split across both segments, total cost is 80,738,000 $.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d09_multi_deficit() {
    let case_dir = Path::new("../../examples/deterministic/d09-multi-deficit");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, D09_EXPECTED_COST, 1e-6, "D09");
    assert!(
        result.iterations <= 10,
        "D09: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D09: gap={:.2e}",
        result.final_gap
    );
}

/// Expected total cost for D10 (inflow non-negativity penalty, 2 stages).
///
/// ## Case setup
///
/// Same physical system as D02: 1 bus (B0), 1 thermal (T0: 100 MW at $50/MWh),
/// 1 hydro (H0: constant productivity 1.0 MW/(m3/s), max 50 m3/s, storage
/// 0–200 hm3), demand 80 MW, 2 stages × 730 h, initial storage 100 hm3.
///
/// Inflows: stage 0 = 40 m3/s (positive), stage 1 = -5 m3/s (negative).
/// Config: `inflow_non_negativity: {method: "penalty", penalty_cost: 500.0}`.
///
/// ## Penalty cost unit (verified from `build_stage_templates`)
///
/// From `build_stage_templates_resolving_layout`, which delegates to it:
/// ```text
/// let obj_coeff = penalty_cost * total_stage_hours;
/// objective[col] = obj_coeff;
/// ```
/// The inflow slack column `sigma_inf_h` has objective coefficient
/// `penalty_cost × total_stage_hours = 500 × 730 = 365,000 $/m3/s`.
///
/// The LP column for sigma has lower bound 0 (not max(0, -inflow)).  The LP
/// freely chooses sigma = 0 when it is cheaper to reduce turbining instead.
///
/// ## Cost derivation (κ = 730·3600/10⁶ = 657/250 hm³/(m³/s))
///
/// ### Stage 1 optimal sigma
///
/// Stage 1 water balance:
///   V_out1 = V_in1 + (sigma − 5 − q1) × κ ≥ 0.
///
/// KKT: increasing sigma by 1 m3/s costs 365,000 $ but adds κ hm3 of water
/// (which at most saves 50 × 730/κ = 36,500 $/m3/s via turbining).
/// Since 365,000 >> 36,500, the optimizer always sets sigma = 0.
///
/// ### Stage 1 dispatch (sigma = 0, effective inflow = −5 m3/s)
///
/// With sigma = 0 the balance is:
///   V_out1 = V_in1 + (−5 − q1) × κ ≥ 0  →  q1 ≤ V_in1/κ − 5.
///
/// Breakpoints:
///   If V_in1 ≥ 55·κ (= 144.54 hm3): q1 = 50, gen_th1 = 30, cost1 = 1,095,000.
///   If 5·κ ≤ V_in1 < 55·κ:           q1 = V_in1/κ − 5.
///
/// Since q0 ≤ 50 and inflow0 = 40: V_out0 ≥ 100 − 10·κ ≈ 73.7 hm3 > 5·κ = 13.1 hm3.
/// So sigma = 0 is always feasible (no infeasibility risk for any q0 ≤ 50).
///
/// ### Stage 0 optimal policy
///
/// Water balance: V_out0 = 100 + (40 − q0) × κ.
///
/// Case A (q0 ≤ 15145/657, V_out0 ≥ 55·κ):
///   Total thermal = 36500 × (110 − q0). Decreases with q0; optimal at boundary.
///
/// Case B (q0 > 15145/657, V_out0 < 55·κ):
///   q1 = V_out0/κ − 5 = 35 + 25000/657 − q0.
///   Total thermal = 36500 × [(80 − q0) + (45 − 25000/657 + q0)]
///                 = 36500 × (125 − 25000/657) — constant in q0.
///
/// At the boundary (Case A → B): total thermal is continuous.
/// The optimizer is indifferent in Case B and the SDDP converges to the
/// same constant total thermal cost for any q0 in that range.
///
/// ### Total cost (no penalty)
///
/// Total = 36500 × (125 − 25000/657)
///       = 36500 × (82125 − 25000)/657
///       = 36500 × 57125/657
///       = **2,085,062,500/657 = 28,562,500/9 ≈ 3,173,611.11 $**
///
/// D10 cost > D02 cost (≈ 2,626,111.11 $): the negative inflow in stage 1
/// effectively reduces available water (turbining is limited to V_in1/κ − 5
/// instead of V_in1/κ + 10), requiring more thermal dispatch in stage 1.
///
/// derived: `28_562_500 / 9`, the derivation above.
pub const D10_EXPECTED_COST: f64 = 28_562_500.0 / 9.0;

/// Two-stage hydrothermal dispatch with inflow non-negativity penalty.
///
/// ## Case setup
///
/// - 1 bus (B0), 1 thermal (T0: 100 MW at $50/MWh), 1 hydro (H0: constant
///   productivity 1.0 MW/(m3/s), max 50 m3/s, storage 0–200 hm3)
/// - Deterministic inflows: 40.0 m3/s (stage 0), -5.0 m3/s (stage 1)
/// - Deterministic load: 80.0 MW per stage
/// - Initial storage: 100.0 hm3
/// - 2 stages × 730 h, `inflow_non_negativity: {method: "penalty", penalty_cost: 500.0}`
///
/// ## Expected cost
///
/// See [`D10_EXPECTED_COST`] for the full derivation.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d10_inflow_nonnegativity() {
    let case_dir = Path::new("../../examples/deterministic/d10-inflow-nonnegativity");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, D10_EXPECTED_COST, 1e-4, "D10");
    assert!(
        result.iterations <= 10,
        "D10: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D10: gap={:.2e}",
        result.final_gap
    );
    assert!(
        result.final_lb > D02_EXPECTED_COST,
        "D10: cost {:.6} must exceed D02 cost {:.6}",
        result.final_lb,
        D02_EXPECTED_COST
    );
}

/// Expected total cost for D11 (single hydro with water withdrawal, 2 stages).
///
/// ## Case setup
///
/// - 1 bus (B0), 1 thermal (T0: 100 MW at $100/MWh), 1 hydro (H0: constant
///   productivity 1.0 MW/(m3/s), max 50 m3/s / 50 MW, storage 0–200 hm3)
/// - Deterministic inflows: 30.0 m3/s per stage
/// - Water withdrawal: 10 m3/s per stage (via `constraints/hydro_bounds.parquet`)
/// - Deterministic load: 80.0 MW per stage
/// - Initial storage: 100.0 hm3
/// - 2 stages × 730 h, `inflow_non_negativity: {method: "none"}`
///
/// ## How withdrawal enters the water balance
///
/// The LP water balance for each stage is:
///   V_out = V_in + κ × (inflow − withdrawal − turbine − spill)
///         = V_in + κ × (30 − 10 − turbine − spill)
///         = V_in + κ × (20 − turbine − spill)
///
/// This is equivalent to a case with 20 m3/s net inflow and no withdrawal.
///
/// ## Expected cost derivation (κ = 730 × 3600 / 10⁶ = 657/250 hm³/(m³/s))
///
/// Let q0 = turbined flow in stage 0.
///
/// Stage 1 water balance: V_out1 = V_in1 + κ × (20 − q1) ≥ 0
///   → q1 ≤ V_in1/κ + 20
///
/// Stage 0 storage: V_out0 = 100 + κ × (20 − q0)
///
/// ### Case A: q0 ≤ 18430/657 (so V_out0 ≥ 30κ, stage 1 can run at full capacity)
///
/// When V_out0 ≥ 30κ, q1 = 50 and gen_th1 = 30 MW.
/// Total thermal = (80 − q0) + 30 = 110 − q0, which decreases with q0.
/// Optimal at q0 = 18430/657 ≈ 28.054 m3/s (boundary).
///
/// ### Case B: q0 > 18430/657 (V_out0 < 30κ, stage 1 is storage-limited)
///
/// q1 = V_out0/κ + 20 = (100 + κ×(20−q0))/κ + 20 = 100/κ + 40 − q0
/// gen_th1 = 80 − q1 = 40 − 100/κ + q0
///
/// Total thermal = (80 − q0) + (40 − 100/κ + q0) = 120 − 100/κ
///   = 120 − 25000/657 = 53840/657 MW (constant — independent of q0)
///
/// The objective is constant in Case B, so SDDP converges to:
///   Total cost = (53840/657) × 100 × 730
///              = 53840 × 73000 / 657
///              = **3,930,320,000 / 657 ≈ 5,982,222.22 $**
///
/// D11 cost > D02 cost (≈ 2,626,111.11 $) because the withdrawal reduces net
/// inflow from 30 to 20 m3/s, leaving less water for generation across both
/// stages and requiring significantly more thermal dispatch.
///
/// The pinned value adds the universal `turbined_cost` regularization
/// (`≈ 569.78 $`) to the analytical thermal+deficit cost
/// `3_930_320_000 / 657 ≈ 5_982_222.22 $`, yielding `3_930_694_344 / 657`.
///
/// derived: thermal and deficit cost `3_930_320_000 / 657` plus the turbined-cost term.
pub const D11_WATER_WITHDRAWAL_EXPECTED_COST: f64 = 3_930_694_344.0 / 657.0;

/// Two-stage hydrothermal dispatch with water withdrawal applied via hydro bounds.
///
/// ## Case setup
///
/// - 1 bus (B0), 1 thermal (T0: 100 MW at $100/MWh), 1 hydro (H0: constant
///   productivity 1.0 MW/(m3/s), max 50 m3/s / 50 MW, storage 0–200 hm3)
/// - Deterministic inflows: 30.0 m3/s per stage
/// - Water withdrawal: 10 m3/s per stage (from `constraints/hydro_bounds.parquet`)
/// - Deterministic load: 80.0 MW per stage
/// - Initial storage: 100.0 hm3
/// - 2 stages × 730 h
///
/// ## Expected cost
///
/// See [`D11_WATER_WITHDRAWAL_EXPECTED_COST`] for the full derivation. The 10 m3/s
/// withdrawal reduces effective net inflow from 30 to 20 m3/s, increasing thermal dispatch.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d11_water_withdrawal() {
    let case_dir = Path::new("../../examples/deterministic/d11-water-withdrawal");
    let result = run_deterministic(case_dir);
    assert_cost(
        result.final_lb,
        D11_WATER_WITHDRAWAL_EXPECTED_COST,
        1e-4,
        "D11",
    );
    assert!(
        result.iterations <= 10,
        "D11: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D11: gap={:.2e}",
        result.final_gap
    );
    assert!(
        result.final_lb > D02_EXPECTED_COST,
        "D11: cost {:.6} must exceed D02 cost {:.6} (withdrawal increases thermal dispatch)",
        result.final_lb,
        D02_EXPECTED_COST
    );
}

/// Warm-start verification for the D02 system: after training,
/// `SolverStatistics.basis_consistency_failures` must be zero. A non-zero count
/// means silent cold-start fallbacks that degrade performance without an error.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d11_warm_start_verification() {
    let case_dir = Path::new("../../examples/deterministic/d02-single-hydro");
    let (result, solver) = run_deterministic_with_solver(case_dir);

    assert_cost(result.final_lb, D02_EXPECTED_COST, 1e-4, "D11");
    assert!(
        result.final_gap.abs() < 1e-6,
        "D11: gap={:.2e}",
        result.final_gap
    );

    let stats = solver.statistics();
    assert_eq!(
        stats.basis_consistency_failures, 0,
        "D11: expected 0 basis rejections, got {}",
        stats.basis_consistency_failures
    );
}

/// Checkpoint round-trip for the D02 system: exercises the full `FlatBuffers`
/// persistence pipeline (train → write → read → simulate from the loaded FCF).
///
/// ## Why the simulation cost should equal the training LB
///
/// D02 has deterministic (zero-variance) inflows and load. With
/// `num_scenarios = 1`, the single simulation scenario uses the same inflow
/// realization as the training forward pass, and the converged FCF is the true
/// value function — so the simulation cost equals the training LB.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d12_checkpoint_round_trip() {
    let case_dir = Path::new("../../examples/deterministic/d02-single-hydro");

    let config_path = case_dir.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).expect("config must parse");

    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let pr = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = pr.system;
    let stochastic = pr.stochastic;

    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");

    let mut config_with_sim = config.clone();
    config_with_sim.simulation.enabled = true;
    config_with_sim.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 1 });

    let mut setup = StudySetup::new(
        &system,
        &config_with_sim,
        stochastic,
        hydro_models,
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("StudySetup must build");

    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");

    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(outcome.error.is_none(), "expected no training error");
    let result = outcome.result;

    assert_cost(result.final_lb, D02_EXPECTED_COST, 1e-4, "D12-train");
    assert!(
        result.final_gap.abs() < 1e-6,
        "D12: gap={:.2e}",
        result.final_gap
    );

    // Required side effect before StageCutsPayload extraction below.
    let _training_output = setup.build_training_output(&result, &[]);

    let tmp = tempfile::tempdir().expect("tempdir must succeed");
    let policy_dir = tmp.path().join("policy");

    let fcf = &setup.fcf;

    let cut_records_per_stage: Vec<Vec<PolicyCutRecord<'_>>> = fcf
        .pools
        .iter()
        .map(|pool| {
            (0..pool.populated())
                .map(|slot| {
                    let meta = pool.metadata(slot);
                    PolicyCutRecord {
                        slot_index: slot as u32,
                        iteration: meta.iteration_generated as u32,
                        forward_pass_index: meta.forward_pass_index,
                        intercept: pool.intercept(slot),
                        coefficients: pool.coefficient_row(slot),
                        is_active: pool.is_active(slot),
                        scored: pool.role(slot).scored,
                        active_count: None,
                        last_active_iteration: None,
                    }
                })
                .collect()
        })
        .collect();

    let stage_cuts_payloads: Vec<StageCutsPayload<'_>> = fcf
        .pools
        .iter()
        .enumerate()
        .map(|(stage_idx, pool)| StageCutsPayload {
            stage_id: stage_idx as u32,
            state_dimension: pool.state_dimension as u32,
            capacity: pool.capacity as u32,
            warm_start_count: pool.prefix_len() as u32,
            cuts: &cut_records_per_stage[stage_idx],
            populated_count: pool.populated() as u32,
            entity_manifest: &[],
            cost_scale_factor: 1_000_000.0,
            node_id: i32::try_from(stage_idx).unwrap_or(-1),
            priced_state_date: STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
            ..stage_cuts_payload_defaults()
        })
        .collect();

    let n_stages = fcf.pools.len();
    let warm_start_counts: Vec<u32> = fcf.pools.iter().map(|p| p.prefix_len() as u32).collect();
    let policy_metadata = novomodelo_sddp::test_support::checkpoint_metadata(
        n_stages as u32,
        novomodelo_io::GraphManifest::default(),
        novomodelo_io::ProducerBlock {
            completed_iterations: result.iterations as u32,
            final_lower_bound: result.final_lb,
            best_upper_bound: Some(result.final_ub),
            max_iterations: 100,
            forward_passes: 1,
            warm_start_cuts: warm_start_counts.iter().copied().max().unwrap_or(0),
            warm_start_counts,
            rng_seed: 42,
            cost_scale_factor: None,
            ..producer_block_defaults()
        },
    );

    write_policy_checkpoint(
        &policy_dir,
        &stage_cuts_payloads,
        &[],
        &policy_metadata,
        &[],
    )
    .expect("write_policy_checkpoint must succeed");

    let checkpoint = novomodelo_io::read_policy_checkpoint(&policy_dir)
        .expect("read_policy_checkpoint must succeed");

    assert_eq!(
        checkpoint.metadata.num_stages, 2,
        "D12: checkpoint must have 2 stages"
    );
    assert_eq!(
        checkpoint.stage_cuts[0].state_dimension, 1,
        "D12: checkpoint must have per-pool state_dimension == 1 (one hydro = one storage state)"
    );
    assert!(
        !checkpoint.stage_cuts.is_empty(),
        "D12: checkpoint must contain at least one stage_cuts entry"
    );

    let manifest_path = policy_dir.join("manifest.bin");
    assert!(manifest_path.is_file(), "D12: manifest.bin must exist");

    let stage_bin_path = policy_dir.join("cuts/000.bin");
    assert!(stage_bin_path.is_file(), "D12: cuts/000.bin must exist");

    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("simulation workspace pool must build");

    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);

    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

    let local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("simulate must return Ok");

    drop(result_tx);
    let _scenario_results = drain_handle.join().expect("drain thread must not panic");

    let sim_config = setup.simulation_config();
    let (summary, _gathered) = aggregate_simulation(
        &local_costs.costs,
        sim_config,
        &comm,
        SimulationWeighting::Uniform,
    )
    .expect("aggregate_simulation must succeed");

    assert_eq!(
        summary.n_scenarios, 1,
        "D12: simulation must produce exactly 1 scenario"
    );

    assert_cost(summary.mean_cost, D02_EXPECTED_COST, 1e-2, "D12-sim");
}

/// Generic constraint capping thermal dispatch, forcing deficit.
///
/// ## Case setup
///
/// - 1 bus, 1 thermal T0: capacity 30 MW at $50/MWh, deterministic load 20 MW,
///   2 stages each with 730 hours, no hydro.
/// - 1 generic constraint: `thermal_generation(0) <= 10 MW`
///   with slack penalty $5000/MWh (slack is more expensive than deficit at $1000/MWh).
/// - Deficit cost: $1000/MWh (from buses.json).
///
/// ## Expected cost derivation
///
/// The optimizer will dispatch T0 = 10 MW (at the constraint cap) and leave
/// 10 MW of deficit, since deficit ($1000/MWh) is cheaper than violating
/// the generic constraint ($5000/MWh).
///
/// Cost per stage:
///   thermal: 10 MW × $50/MWh × 730 h = $365,000
///   deficit: 10 MW × $1000/MWh × 730 h = $7,300,000
///   total:   $7,665,000
///
/// Total (2 stages) = 2 × $7,665,000 = **$15,330,000**
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d13_generic_constraint() {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let case_dir = Path::new("../../examples/deterministic/d13-generic-constraint");

    let constraints_dir = case_dir.join("constraints");
    std::fs::create_dir_all(&constraints_dir).expect("create constraints dir");

    let schema = Arc::new(Schema::new(vec![
        Field::new("constraint_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("bound_lower", DataType::Float64, true),
        Field::new("bound_upper", DataType::Float64, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1])),
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(Int32Array::new_null(2)), // block_id null = all blocks
            Arc::new(Float64Array::new_null(2)), // upper-only: no bound_lower
            Arc::new(Float64Array::from(vec![10.0, 10.0])),
        ],
    )
    .expect("RecordBatch");

    let bounds_path = constraints_dir.join("generic_constraint_bounds.parquet");
    let file = std::fs::File::create(&bounds_path).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");

    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, 15_330_000.0, 1e-2, "D13");
    assert!(
        result.iterations <= 10,
        "D13: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-4,
        "D13: gap={:.2e}",
        result.final_gap
    );
}

/// Range constraint whose LOWER bound binds, forcing thermal dispatch above
/// its own physical cap and into a genuine, reported band violation. The
/// range sibling of `d13`: same system, differing only in the constraint.
///
/// ## Case setup
///
/// - 1 bus, 1 thermal T0: capacity 30 MW at $50/MWh, deterministic load 20 MW,
///   2 stages each with 730 hours, no hydro (identical to `d13`'s system).
/// - 1 generic constraint: `35 <= thermal_generation(0) <= 100`
///   with slack penalty $5000/MWh (`d13`'s slack config, unchanged).
/// - Deficit cost: $1000/MWh, excess cost: $0.01/MWh (from `penalties.json`).
///
/// ## Expected cost derivation
///
/// Unconstrained merit-order dispatch sets T0 = 20 MW (matching load; thermal
/// is far cheaper than deficit, and any MW above load only adds excess cost).
/// The band's lower bound of 35 MW exceeds T0's own physical cap of 30 MW, so
/// full compliance is impossible: the LP is forced to trade off dispatch `t`
/// against deficit/excess/violation cost. For `t` in `[20, 30]`:
///
/// ```text
/// cost(t) = 50t + 0.01(t - 20) + 5000(35 - t)   [thermal + excess + violation]
///         = -4949.99 t + 174_999.8
/// ```
///
/// strictly decreasing in `t`, so the minimum sits at the right end of the
/// feasible interval: T0's own 30 MW column cap (never at an interior point,
/// and the `[0, 20]` branch is strictly higher — same shape as `d13`'s
/// deficit-vs-violation trade-off, confirmed by direct substitution below).
///
/// Cost per stage at T0 = 30 MW (excess is generation above the 20 MW load,
/// i.e. 10 MW, not above the band):
///   thermal:    30 MW x $50/MWh x 730 h    = $1,095,000
///   excess:     10 MW x $0.01/MWh x 730 h  = $73
///   violation:  5 MW x $5000/MWh x 730 h   = $18,250,000
///   total:      $19,345,073
///
/// Total (2 stages) = 2 x $19,345,073 = **$38,690,146**
///
/// ## Discriminating power
///
/// A hypothetical implementation that applies only `bound_upper` and silently
/// drops `bound_lower` (the lower half of the band) would build a row with
/// `row_lower = -inf`, `row_upper = 100` — never binding, since T0's own cap
/// (30) is already below 100. Dispatch would then settle back at the
/// unconstrained merit-order level, T0 = 20 MW (no excess, no deficit, no
/// violation): cost per stage = 20 MW x $50/MWh x 730 h = $730,000, total (2
/// stages) = **$1,460,000** — two orders of magnitude below the correct
/// $38,690,146, so the broken implementation fails this case's cost assertion.
///
/// ## Violation record
///
/// The band cannot be fully satisfied (35 MW > T0's 30 MW cap), so the
/// optimum leaves a genuine 5 MW shortfall below the lower bound: each
/// stage's simulation output reports exactly ONE `generic_violations` record
/// for constraint 1, with `slack_value` (the net `s_plus - s_minus`) equal to
/// `5.0` — the fixture is in the VIOLATION-PRESENT case, not the feasible one.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d54_range_constraint() {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let case_dir = Path::new("../../examples/deterministic/d54-range-constraint");

    let constraints_dir = case_dir.join("constraints");
    std::fs::create_dir_all(&constraints_dir).expect("create constraints dir");

    let schema = Arc::new(Schema::new(vec![
        Field::new("constraint_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("bound_lower", DataType::Float64, true),
        Field::new("bound_upper", DataType::Float64, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1])),
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(Int32Array::new_null(2)), // block_id null = all blocks
            Arc::new(Float64Array::from(vec![35.0, 35.0])),
            Arc::new(Float64Array::from(vec![100.0, 100.0])),
        ],
    )
    .expect("RecordBatch");

    let bounds_path = constraints_dir.join("generic_constraint_bounds.parquet");
    let file = std::fs::File::create(&bounds_path).expect("create parquet file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");

    let (result, scenario_results, summary) = run_with_simulation(case_dir);

    assert_cost(result.final_lb, 38_690_146.0, 1e-2, "D54");
    assert!(
        result.iterations <= 10,
        "D54: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-4,
        "D54: gap={:.2e}",
        result.final_gap
    );
    assert_cost(summary.mean_cost, 38_690_146.0, 1e-2, "D54-sim");

    assert_eq!(
        scenario_results.len(),
        1,
        "D54: simulation must produce exactly 1 scenario"
    );
    let stages = &scenario_results[0].stages;
    assert_eq!(stages.len(), 2, "D54: expected 2 stages");
    for stage in stages {
        assert_eq!(
            stage.generic_violations.len(),
            1,
            "D54 stage {}: expected exactly one generic constraint violation record",
            stage.stage_id
        );
        let violation = &stage.generic_violations[0];
        assert_eq!(violation.constraint_id, 1, "D54: violation constraint id");
        assert!(
            (violation.slack_value - 5.0).abs() < 1e-2,
            "D54 stage {}: expected a 5 MW band shortfall, got {}",
            stage.stage_id,
            violation.slack_value
        );
    }
}

/// Two-stage thermal dispatch with per-block load factors.
///
/// ## Case setup
///
/// - 1 bus, 2 thermal plants (merit order: T0 at $5/MWh cap 15 MW, T1 at
///   $10/MWh cap 15 MW), deterministic load 20 MW mean, 2 stages each with
///   2 blocks (block 0: 400 hours, block 1: 330 hours), load factors [0.8, 1.2]
///
/// ## Expected cost derivation
///
/// - Block 0: load = 20 * 0.8 = 16 MW.  T0=15 MW, T1=1 MW.
///   cost = (15*5 + 1*10) * 400 = 85 * 400 = 34,000
/// - Block 1: load = 20 * 1.2 = 24 MW.  T0=15 MW, T1=9 MW.
///   cost = (15*5 + 9*10) * 330 = 165 * 330 = 54,450
/// - Cost per stage = 34,000 + 54,450 = 88,450
/// - Total (2 stages) = 2 * 88,450 = **176,900**
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d14_block_factors() {
    use crate::common::parquet_fixtures::write_seasonal_stats;

    let case_dir = Path::new("../../examples/deterministic/d14-block-factors");

    let scenarios_dir = case_dir.join("scenarios");
    std::fs::create_dir_all(&scenarios_dir).expect("create scenarios dir");

    write_seasonal_stats(
        &scenarios_dir.join("load_seasonal_stats.parquet"),
        "bus_id",
        "mean_mw",
        "std_mw",
        &[(0, 0, 20.0, 0.0), (0, 1, 20.0, 0.0)],
    );

    // Empty inflow stats: D14 has no hydros.
    write_seasonal_stats(
        &scenarios_dir.join("inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[],
    );

    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, 176_900.0, 1e-4, "D14");
    assert!(
        result.iterations <= 10,
        "D14: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D14: gap={:.2e}",
        result.final_gap
    );
}

fn d14_with_t0_cap(active_when: Option<&str>) -> tempfile::TempDir {
    let case = copy_case_dir(Path::new("../../examples/deterministic/d14-block-factors"));
    let mut constraint = serde_json::json!({
        "id": 1, "name": "t0_cap", "expression": "thermal_generation(0)",
        "slack": { "enabled": false },
    });
    if let Some(condition) = active_when {
        constraint["active_when"] = condition.into();
    }
    write_generic(
        &case,
        &serde_json::json!({ "constraints": [constraint] }),
        &cells(case.path(), 1, .., None, Some(10.0)),
    );
    case
}

/// derived: on d14 (T0 at $5/MWh and T1 at $10/MWh, 15 MW each; 16 MW for 400 h, then 24 MW for
/// 330 h) the 16 MW block opens the `bus_load_value(0) <= 20` gate, so T0 = 10 and T1 = 6 at
/// (10·5 + 6·10)·400 = 44,000; the 24 MW block closes it, so T0 = 15 and T1 = 9 at
/// (15·5 + 9·10)·330 = 54,450. Ungated, the cap also binds in the 24 MW block: T0 = 10 and
/// T1 = 14 at (10·5 + 14·10)·330 = 62,700. Both stages repeat the dispatch.
#[test]
fn an_active_when_gate_caps_only_the_block_it_opens() {
    for (active_when, dispatch, stage_cost) in [
        (
            Some("bus_load_value(0) <= 20"),
            [(10.0, 6.0), (15.0, 9.0)],
            44_000.0 + 54_450.0,
        ),
        (None, [(10.0, 6.0), (10.0, 14.0)], 44_000.0 + 62_700.0),
    ] {
        let label = format!("active_when {active_when:?}");
        let case = d14_with_t0_cap(active_when);
        let (result, scenarios, _) = run_with_simulation(case.path());

        assert_cost(result.final_lb, 2.0 * stage_cost, 1e-4, &label);
        let [scenario] = scenarios.as_slice() else {
            panic!(
                "{label}: expected one simulated scenario, got {}",
                scenarios.len()
            );
        };
        assert_eq!(scenario.stages.len(), 2, "{label}");
        for stage in &scenario.stages {
            for (block, expected) in dispatch.into_iter().enumerate() {
                let generation = |thermal_id| {
                    held(
                        thermal_block_rows(&stage.thermals, thermal_id)
                            .find(|t| t.block_id == Some(block as u32))
                            .unwrap_or_else(|| {
                                panic!(
                                    "{label}: no T{thermal_id} result at stage {} block {block}",
                                    stage.stage_id
                                )
                            })
                            .generation_mw,
                    )
                };
                let actual = (generation(0), generation(1));
                assert!(
                    (actual.0 - expected.0).abs() < 1e-6 && (actual.1 - expected.1).abs() < 1e-6,
                    "{label}: stage {} block {block}: (T0, T1) = {actual:?}, expected {expected:?}",
                    stage.stage_id
                );
            }
            let mut gate: Vec<_> = stage
                .generic_activation
                .iter()
                .map(|row| (row.block_id, row.active))
                .collect();
            gate.sort_unstable();
            let expected_gate: &[_] = if active_when.is_some() {
                &[(Some(0), true), (Some(1), false)]
            } else {
                &[]
            };
            assert_eq!(gate, expected_gate, "{label}: stage {}", stage.stage_id);
        }
    }
}

/// Two-stage thermal + NCS dispatch.
///
/// ## Case setup
///
/// - 1 bus, 1 thermal (T0 at $10/MWh, cap 100 MW), 1 NCS (curtailment_cost
///   $0.001/MWh, bus 0, max_generation_mw 100 MW), deterministic load 80 MW,
///   2 stages each with 1 block of 730 hours.
/// - NCS available generation = 50 MW per stage (from non_controllable_stats.parquet,
///   mean=0.5, std=0.0 — availability factor 0.5 * 100 MW = 50 MW, deterministic,
///   exercises the stochastic NCS pipeline).
///
/// ## Expected cost derivation
///
/// - NCS generates at full 50 MW (incentivized by negative objective coeff).
/// - Thermal covers remaining 30 MW.
/// - Thermal cost per stage: 30 * 10 * 730 = 219,000
/// - NCS curtailment cost per stage: 0.001 * 50 * 730 = 36.5 (regularization,
///   the LP objective adds -0.001 * block_hours * g_ncs).
///   The NCS contribution to objective = -0.001 * 730 * 50 = -36.5
/// - Total objective per stage = 219,000 + (-36.5) = 218,963.5
/// - Total (2 stages) = 2 * 218,963.5 = **437,927.0**
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d15_non_controllable_source() {
    use crate::common::parquet_fixtures::write_seasonal_stats;

    let case_dir = Path::new("../../examples/deterministic/d15-non-controllable-source");

    let scenarios_dir = case_dir.join("scenarios");
    std::fs::create_dir_all(&scenarios_dir).expect("create scenarios dir");

    write_seasonal_stats(
        &scenarios_dir.join("load_seasonal_stats.parquet"),
        "bus_id",
        "mean_mw",
        "std_mw",
        &[(0, 0, 80.0, 0.0), (0, 1, 80.0, 0.0)],
    );

    // Empty inflow stats: D15 has no hydros.
    write_seasonal_stats(
        &scenarios_dir.join("inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[],
    );

    // NCS availability is a factor: mean 0.5 × max 100 MW = 50 MW. std 0 drives
    // the stochastic NCS pipeline with zero noise (deterministic).
    write_seasonal_stats(
        &scenarios_dir.join("non_controllable_stats.parquet"),
        "ncs_id",
        "mean",
        "std",
        &[(0, 0, 0.5, 0.0), (0, 1, 0.5, 0.0)],
    );

    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, 437_927.0, 1e-2, "D15");
    assert!(
        result.iterations <= 10,
        "D15: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-4,
        "D15: gap={:.2e}",
        result.final_gap
    );
}

/// Builds a D15 variant with two NCS sources priced at zero curtailment cost at
/// all three levels: `penalties.json` (NCS1 falls back to it), the entity-level
/// `curtailment_cost` (NCS0), and a `penalty_overrides_ncs.parquet` row (NCS1,
/// stage 1). Load is 40 MW against 100 MW of availability, so 60 MW must be
/// curtailed and the thermal never dispatches. `reverse_declaration` lists the
/// sources in descending `id` order.
fn d15_zero_curtailment_case(reverse_declaration: bool) -> tempfile::TempDir {
    use crate::common::parquet_fixtures::write_seasonal_stats;
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let tmp = copy_case_dir(Path::new(
        "../../examples/deterministic/d15-non-controllable-source",
    ));
    let case = tmp.path();

    edit_json(&case.join("penalties.json"), |v| {
        v["non_controllable_source"]["curtailment_cost"] = serde_json::json!(0.0);
    });
    let ncs = |id: i32, curtailment_cost: Option<f64>| {
        let mut source = serde_json::json!({
            "id": id,
            "name": format!("NCS{id}"),
            "operational_start_date": "2020-01-01",
            "bus_id": 0,
            "max_generation_mw": 100.0,
        });
        if let Some(cost) = curtailment_cost {
            source["curtailment_cost"] = serde_json::json!(cost);
        }
        source
    };
    let mut sources = vec![ncs(0, Some(0.0)), ncs(1, None)];
    if reverse_declaration {
        sources.reverse();
    }
    edit_json(&case.join("system/non_controllable_sources.json"), |v| {
        v["non_controllable_sources"] = serde_json::Value::Array(sources);
    });

    let scenarios = case.join("scenarios");
    write_seasonal_stats(
        &scenarios.join("load_seasonal_stats.parquet"),
        "bus_id",
        "mean_mw",
        "std_mw",
        &[(0, 0, 40.0, 0.0), (0, 1, 40.0, 0.0)],
    );
    write_seasonal_stats(
        &scenarios.join("inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[],
    );
    write_seasonal_stats(
        &scenarios.join("non_controllable_stats.parquet"),
        "ncs_id",
        "mean",
        "std",
        &[
            (0, 0, 0.5, 0.0),
            (0, 1, 0.5, 0.0),
            (1, 0, 0.5, 0.0),
            (1, 1, 0.5, 0.0),
        ],
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("ncs_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("curtailment_cost", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Float64Array::from(vec![Some(0.0)])),
        ],
    )
    .expect("valid RecordBatch for penalty_overrides_ncs");
    std::fs::create_dir_all(case.join("constraints")).expect("create constraints dir");
    let file = std::fs::File::create(case.join("constraints/penalty_overrides_ncs.parquet"))
        .expect("create penalty_overrides_ncs.parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter for override");
    writer.write(&batch).expect("write override batch");
    writer.close().expect("close override writer");

    tmp
}

/// Per-NCS `(stage_id, ncs_id, generation bits, curtailment bits)`, sorted.
fn ncs_dispatch_bits(
    scenario: &novomodelo_sddp::SimulationScenarioResult,
) -> Vec<(u32, i32, u64, u64)> {
    let mut rows: Vec<_> = scenario
        .stages
        .iter()
        .flat_map(|stage| &stage.non_controllables)
        .map(|n| {
            (
                n.stage_id,
                n.non_controllable_id,
                n.generation_mw.to_bits(),
                n.curtailment_mw.to_bits(),
            )
        })
        .collect();
    rows.sort_unstable();
    rows
}

/// Zero curtailment cost at the global, entity and per-stage-override levels.
///
/// ## Expected behaviour
///
/// Every cost term is zero at the optimum: the 40 MW load is met by NCS
/// generation, the 60 MW surplus is curtailed for free (excess costs
/// $0.01/MWh), and the $10/MWh thermal stays off. Lower bound = **0**.
///
/// Generation and curtailment tie between the two sources, so the split is not
/// unique; it must still be bit-for-bit identical across runs and across
/// declaration orders.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d15_zero_curtailment_cost() {
    const TOL: f64 = 1e-6;

    let case = d15_zero_curtailment_case(false);
    let (result, scenarios, _summary) = run_with_simulation(case.path());
    assert_cost(result.final_lb, 0.0, TOL, "D15-zero");
    assert_eq!(scenarios.len(), 1);
    let scenario = &scenarios[0];
    assert_eq!(scenario.stages.len(), 2);

    for stage in &scenario.stages {
        let s = stage.stage_id;
        let generation: f64 = stage
            .non_controllables
            .iter()
            .map(|n| n.generation_mw)
            .sum();
        let curtailment: f64 = stage
            .non_controllables
            .iter()
            .map(|n| n.curtailment_mw)
            .sum();
        let thermal: f64 = all_thermal_block_rows(&stage.thermals)
            .map(|t| held(t.generation_mw))
            .sum();
        let excess: f64 = stage.buses.iter().map(|b| b.excess_mw).sum();
        assert!(
            (generation - 40.0).abs() < TOL,
            "stage {s}: NCS generation {generation}"
        );
        assert!(
            (curtailment - 60.0).abs() < TOL,
            "stage {s}: curtailment {curtailment}"
        );
        assert!(thermal.abs() < TOL, "stage {s}: thermal {thermal}");
        assert!(excess.abs() < TOL, "stage {s}: excess {excess}");
        for n in &stage.non_controllables {
            assert_eq!(
                n.curtailment_cost, 0.0,
                "stage {s} NCS{}",
                n.non_controllable_id
            );
        }
    }

    let baseline = ncs_dispatch_bits(scenario);

    let rerun = d15_zero_curtailment_case(false);
    let (_, rerun_scenarios, _) = run_with_simulation(rerun.path());
    assert_eq!(
        ncs_dispatch_bits(&rerun_scenarios[0]),
        baseline,
        "run-to-run reproducibility"
    );

    let reversed = d15_zero_curtailment_case(true);
    let (_, reversed_scenarios, _) = run_with_simulation(reversed.path());
    assert_eq!(
        ncs_dispatch_bits(&reversed_scenarios[0]),
        baseline,
        "declaration-order invariance"
    );
}

/// D18 per-stage NCS commissioning dormancy varies across the window.
///
/// The fixture declares two NCS sources on a 3-stage horizon: NCS0 with
/// `entry_stage_id = 1` (commissions at stage 1) and NCS1 with
/// `exit_stage_id = 2` (decommissions at stage 2). Under the dense layout both
/// NCS keep a column at every stage; the per-stage dormancy mask computed by
/// `StudySetup::ncs_stochastic_dormant_for_test` (applying the commissioning
/// predicate to the stored windows, keyed by stochastic slot) marks which is
/// commissioning-dormant:
///
/// - stage 0 → exactly one slot dormant (NCS0 not yet commissioned)
/// - stage 1 → no slot dormant (both active)
/// - stage 2 → exactly one slot dormant (NCS1 decommissioned)
///
/// and the dormant slot at stage 0 differs from the dormant slot at stage 2.
/// This guards the per-stage NCS patch path: a uniform-NCS case (no dormancy at
/// any stage, as in D15) cannot detect an availability bound zeroed onto the
/// wrong stage's columns. Asserting the dormancy genuinely varies across stages
/// confirms the fixture exercises that path rather than collapsing to a uniform
/// (no-dormancy) mask.
///
/// This assertion only builds the stage templates — it does not train — so it
/// runs under the default `cargo test` profile, unconditionally.
#[test]
fn d18_ncs_commissioning_active_set_varies() {
    let case_dir = Path::new("../../examples/deterministic/d18-ncs-commissioning-window");
    let config =
        novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");
    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");
    let prepare_result = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = prepare_result.system;
    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");
    let setup = build_setup_for_case(
        case_dir,
        &config,
        &system,
        prepare_result.stochastic,
        hydro_models,
    );

    let dormant = setup.ncs_stochastic_dormant_for_test();
    assert_eq!(dormant.len(), 3, "D18: expected 3 study stages");

    // The dense column count is the full NCS count (2) at every stage; the
    // dormancy mask, not an active-subset list, carries the per-stage variance.
    let dormant_count = |s: usize| dormant[s].iter().filter(|&&d| d).count();
    assert_eq!(dormant_count(0), 1, "D18 stage 0: exactly one NCS dormant");
    assert_eq!(dormant_count(1), 0, "D18 stage 1: both NCS active");
    assert_eq!(dormant_count(2), 1, "D18 stage 2: exactly one NCS dormant");

    // The load-bearing per-stage property: the dormant set is not uniform across
    // the horizon — stage 0 differs from the fully-commissioned stage, and the
    // dormant slot at stage 0 (NCS0 pre-entry) differs from stage 2 (NCS1 exit).
    assert_ne!(
        dormant[0], dormant[1],
        "D18: dormancy must differ between stage 0 and the commissioned stage"
    );
    assert_ne!(
        dormant[0], dormant[2],
        "D18: the dormant NCS at stage 0 (pre-entry) must differ from stage 2 (post-exit)"
    );
}

/// D33 per-stage block count varies across the horizon.
///
/// The fixture declares three study stages whose `blocks` arrays have different
/// length — 1 / 3 / 2 — so each stage's per-block equipment column stride
/// (turbine/spillage/thermal/bus) diverges from stage 0's. `block_hours_per_stage[t]`
/// carries one entry per block of stage `t`, so its length equals that stage's
/// `blocks.len()` — the per-stage block count threaded through the pipeline.
///
/// This guards the per-stage block-count path: a uniform-block case (every stage
/// shares one block count, as in D14) cannot detect equipment columns read off
/// the wrong stage's block width, because all stages share the same stride.
/// Asserting the block count genuinely differs across stages confirms the
/// fixture exercises that path rather than collapsing to a uniform width.
///
/// This assertion only builds the stage templates — it does not train — so it
/// runs under the default `cargo test` profile, unconditionally.
#[test]
fn d33_per_stage_block_count_varies() {
    let case_dir = Path::new("../../examples/deterministic/d33-per-stage-block-counts");
    let config =
        novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");
    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");
    let prepare_result = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = prepare_result.system;
    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");
    let setup = build_setup_for_case(
        case_dir,
        &config,
        &system,
        prepare_result.stochastic,
        hydro_models,
    );

    // `block_hours_per_stage[t].len()` is the block count of stage `t`
    // (`compute_stage_hours` collects one `duration_hours` per block of the
    // stage), which equals `StageGeometry::n_blks` threaded through the
    // pipeline.
    let block_counts: Vec<usize> = setup
        .inputs
        .stage_data
        .stage_templates
        .block_hours_per_stage
        .iter()
        .map(Vec::len)
        .collect();
    assert_eq!(block_counts, vec![1, 3, 2], "D33: per-stage block counts");

    // The load-bearing per-stage property: the block count is not uniform across
    // the horizon, so the per-block equipment stride genuinely differs per stage.
    let distinct: std::collections::BTreeSet<usize> = block_counts.iter().copied().collect();
    assert!(
        distinct.len() >= 2,
        "D33: per-stage block count must take at least two distinct values, got {block_counts:?}"
    );
    assert_ne!(
        block_counts[0], block_counts[1],
        "D33: block count must differ between stage 0 and stage 1"
    );
}

/// D18: NCS commissioning window — three-stage thermal + NCS dispatch.
///
/// ## Case setup
///
/// - 1 bus, 1 thermal (T0 at $10/MWh, cap 100 MW), deterministic load 80 MW,
///   3 stages each with 1 block of 730 hours, finite horizon, no discount.
/// - Two NCS sources (bus 0, max 100 MW, curtailment_cost $0.001/MWh),
///   availability factor 0.5 (= 50 MW each, std 0 deterministic). NCS0
///   `entry_stage_id = 1`, NCS1 `exit_stage_id = 2`.
///
/// ## Expected cost derivation
///
/// Stages are fully decoupled (no storage, no discount, finite horizon), so the
/// converged lower bound is the sum of per-stage optima. The NCS objective term
/// is `-curtailment_cost × block_hours × g_ncs = -0.73 × g_ncs` (per MW
/// dispatched); thermal is `+7300 × g_thermal`; excess is `+7.3 × g_excess`.
///
/// - Stage 0 (NCS1 active, 50 MW): NCS 50 + thermal 30.
///   `50 × (-0.73) + 30 × 7300 = -36.5 + 219_000 = 218_963.5`.
/// - Stage 1 (NCS0 + NCS1, 100 MW available, load 80): dispatching NCS beyond
///   the 80 MW load would force excess (`+7.3/MW`) against only `-0.73/MW` of
///   NCS incentive, so the optimum dispatches exactly 80 MW of NCS and zero
///   thermal: `80 × (-0.73) = -58.4`.
/// - Stage 2 (NCS0 active, 50 MW): NCS 50 + thermal 30 = `218_963.5`.
///
/// Total = `218_963.5 - 58.4 + 218_963.5 = 437_868.6`.
///
/// The case must stay feasible at stage 0, where NCS0 is not yet commissioned —
/// the unlimited deficit segment plus the 100 MW thermal cap guarantee it.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d18_ncs_commissioning_window() {
    let case_dir = Path::new("../../examples/deterministic/d18-ncs-commissioning-window");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, 437_868.6, 1e-2, "D18");
    assert!(
        result.iterations <= 10,
        "D18: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-4,
        "D18: gap={:.2e}",
        result.final_gap
    );
}

/// derived: no storage, so thermal at 50 $/MWh covers `200 − Z_t` MW at each 730 h
/// stage, with the lag-shifted inflows `Z = 150, 125, 112.5` m³/s, plus the turbined
/// cost 0.01 on those inflows.
const D16_EXPECTED_COST: f64 =
    730.0 * (50.0 * (50.0 + 75.0 + 87.5) + 0.01 * (150.0 + 125.0 + 112.5));

/// D16: PAR(1) lag-shift deterministic test.
///
/// ## System
///
/// 1 bus, 1 hydro (H0), 3 stages, constant productivity = 1.0 MW/(m3/s).
/// No storage (min=max=0). Max turbined = 200 m3/s, max generation = 200 MW.
/// Load = 200 MW constant, covered by thermal T0 at 50 $/MWh. Block = 730 hours.
///
/// ## PAR(1) model
///
/// psi = 0.5 at all stages, mean = 100 m3/s, std ~ 0 (deterministic).
/// Initial lag seed = 200 m3/s.
///
/// ## Expected inflows with correct lag shift
///
/// Z_0 = 100 + 0.5 * (200 - 100) = 150 m3/s
/// Z_1 = 100 + 0.5 * (150 - 100) = 125 m3/s
/// Z_2 = 100 + 0.5 * (125 - 100) = 112.5 m3/s
///
/// ## Expected cost
///
/// [`D16_EXPECTED_COST`]. Without the lag shift every stage sees `Z = 150`, and the
/// cost is `730 × (50 × 3 × 50 + 0.01 × 450) = 5_478_285`.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d16_par1_lag_shift() {
    let case_dir = Path::new("../../examples/deterministic/d16-par1-lag-shift");
    let result = run_deterministic(case_dir);
    assert!(
        result.final_lb > 0.0,
        "D16: lower bound must be positive, got {}",
        result.final_lb
    );
    assert_cost(result.final_lb, D16_EXPECTED_COST, 1.0, "D16");
}

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d16_par1_lag_shift_by_node() {
    let case_dir = Path::new("../../examples/deterministic/d16-par1-lag-shift");
    let (_, _, result, _) = train_case_with(
        case_dir,
        |_| {},
        |setup| {
            setup.set_scheduler(BackwardScheduler::ByNode { block_size: None });
        },
    );
    assert_cost(result.final_lb, D16_EXPECTED_COST, 1.0, "D16 by_node");
}

/// Regression guard for the model-persistence optimization.
///
/// Runs D01 (2 stages, 2 thermals, deterministic) and verifies that the
/// solver's `load_model_count` is consistent with per-stage loading, NOT
/// per-scenario loading. With model persistence, `load_model` is called
/// once per stage per iteration (forward + backward + lower bound), not
/// once per (scenario, stage) pair.
///
/// Numerical equivalence is verified by the `d01_thermal_dispatch` test;
/// this test additionally checks the call count invariant.
#[test]
fn model_persistence_regression_d01() {
    let case_dir = Path::new("../../examples/deterministic/d01-thermal-dispatch");
    let (result, solver) = run_deterministic_with_solver(case_dir);

    assert_cost(result.final_lb, 182_500.0, 1e-6, "D01-persistence");

    let stats = solver.statistics();
    let n_stages = 2_u64;
    let forward_passes = 2_u64;
    let iterations = result.iterations;

    let without_persistence_forward = n_stages * forward_passes * iterations;
    let with_persistence_forward = n_stages * iterations;

    // load_model_count (forward + backward + LB) must stay below the
    // per-scenario forward-only count, confirming per-stage persistence is active.
    assert!(
        stats.load_model_count < without_persistence_forward,
        "model persistence regression: load_model_count ({}) should be < {} (per-scenario forward-only count), \
         expected ~{} for persisted forward",
        stats.load_model_count,
        without_persistence_forward,
        with_persistence_forward
    );
}

// ---------------------------------------------------------------------------
// Incremental cut management integration tests
// ---------------------------------------------------------------------------

/// Verify the LB solver's incremental cut management reduces `load_model_count`
/// compared to the full-rebuild baseline.
///
/// Runs D03 (3-stage, 2-hydro cascade) which runs for 10 iterations. The LB
/// solver uses a dedicated CutRowMap and only calls `load_model` once (first
/// iteration). Forward + backward still call `load_model` per stage per
/// iteration.
///
/// Expected load_model breakdown with incremental LB:
/// - Forward: n_stages * iterations = 3 * 10 = 30
/// - Backward: (n_stages - 1) * iterations = 2 * 10 = 20
/// - LB: 1 (first iteration only, incremental thereafter)
/// - Total ~51
///
/// Without incremental LB, the total would be 30 + 20 + 10 = 60.
/// We verify that load_model_count is strictly less than the non-incremental total.
#[test]
fn incremental_lb_reduces_load_model_count() {
    let case_dir = Path::new("../../examples/deterministic/d03-two-hydro-cascade");
    let (result, solver) = run_deterministic_with_solver(case_dir);

    assert_cost(result.final_lb, D03_EXPECTED_COST, 1e-4, "D03-incremental");

    let stats = solver.statistics();
    let n_stages = 3_u64;
    let iterations = result.iterations;

    // Non-incremental LB would call load_model once per iteration; incremental
    // calls it only on the first. Total budget = forward + backward + LB.
    let non_incremental_lb = iterations;
    let forward_count = n_stages * iterations;
    let backward_count = (n_stages - 1) * iterations;
    let total_without_incremental = forward_count + backward_count + non_incremental_lb;

    assert!(
        stats.load_model_count < total_without_incremental,
        "incremental LB should reduce load_model_count: got {} >= {} (non-incremental total), \
         iterations={}, n_stages={}",
        stats.load_model_count,
        total_without_incremental,
        iterations,
        n_stages
    );

    // The LB solver does 1 load_model instead of `iterations`, so the reduction
    // is at least (iterations - 1).
    let expected_savings = iterations.saturating_sub(1);
    let actual_savings = total_without_incremental - stats.load_model_count;
    assert!(
        actual_savings >= expected_savings,
        "LB incremental savings should be >= {} (iterations - 1), got {} savings \
         (total_without={}, actual={})",
        expected_savings,
        actual_savings,
        total_without_incremental,
        stats.load_model_count
    );
}

/// Multi-hydro PAR(2) regression test with inflow truncation.
///
/// ## Case setup
///
/// - 1 bus (B0), 1 thermal (T0: 200 MW at $50/MWh), 2 hydros:
///   - H0: constant productivity 1.0 MW/(m3/s), max turbined 100 m3/s,
///     storage 0–200 hm3, PAR(2) with psi = [0.5, 0.3], mean = 40 m3/s
///   - H1: constant productivity 0.8 MW/(m3/s), max turbined 80 m3/s,
///     storage 0–150 hm3, PAR(2) with psi = [0.4, 0.2], mean = 25 m3/s
/// - Deterministic load: 100 MW per stage
/// - Initial storage: H0 = 100 hm3, H1 = 75 hm3
/// - Pre-study lag seed (Nov/Dec 2023 `recent_inflows`): H0 = [50, 45] m3/s,
///   H1 = [30, 28] m3/s
/// - 3 stages × 730 h, `inflow_non_negativity: {method: "truncation"}`
///
/// ## What this tests
///
/// The inflow-lag seed reaches the bound through the lag-major lag-state layout
/// (`StateSpace::lag_state_dim`). Four runs, each trained to `bound_stalling`, are
/// contrasted: the deck as committed (`real`), an all-zero seed (`zero`), the
/// committed lag-major seed read hydro-major (`wrong-major`), and the two hydros'
/// `operational_start_date` swapped (`permuted`), which flips the canonical order
/// and also hands each hydro the other's opening noise. Both twins must move the
/// bound; `permuted` must reproduce it to within the noise reassignment, and the
/// `wrong-major` move must exceed ten times that anchor tolerance.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d19_multi_hydro_par_truncation() {
    let real = train_d19_variant(|_| {});
    let zero = train_d19_variant(|dir| {
        edit_json(&dir.join("boundary_conditions.json"), |v| {
            for hydro in v["hydros"].as_array_mut().unwrap() {
                for obs in hydro["recent_inflows"].as_array_mut().unwrap() {
                    obs["value_m3s"] = serde_json::json!(0.0);
                }
            }
        });
    });
    let wrong_major = train_d19_variant(|dir| {
        edit_json(&dir.join("boundary_conditions.json"), |v| {
            for hydro in v["hydros"].as_array_mut().unwrap() {
                let hydro_id = hydro["hydro_id"].as_i64().unwrap();
                for obs in hydro["recent_inflows"].as_array_mut().unwrap() {
                    let december = obs["start_date"].as_str().unwrap() == "2023-12-01";
                    let value = match (hydro_id, december) {
                        (0, true) => 50.0,
                        (0, false) => 30.0,
                        (1, true) => 45.0,
                        (_, _) => 28.0,
                    };
                    obs["value_m3s"] = serde_json::json!(value);
                }
            }
        });
    });
    let permuted = train_d19_variant(|dir| {
        edit_json(&dir.join("system/hydros.json"), |v| {
            for hydro in v["hydros"].as_array_mut().unwrap() {
                let swapped = match hydro["operational_start_date"].as_str().unwrap() {
                    "2020-01-01" => "2020-01-02",
                    "2020-01-02" => "2020-01-01",
                    other => panic!("D19: unexpected operational_start_date {other}"),
                };
                hydro["operational_start_date"] = serde_json::json!(swapped);
            }
        });
    });

    for (name, run) in [
        ("real", &real),
        ("zero", &zero),
        ("wrong-major", &wrong_major),
        ("permuted", &permuted),
    ] {
        assert_eq!(run.reason, "bound_stalling", "D19 {name}: must converge");
    }
    let lb_real = real.final_lb;
    assert!(
        lb_real > 0.0,
        "D19: lower bound must be positive, got {lb_real}"
    );

    let twin_threshold = 100.0_f64.max(10.0 * (real.final_gap * lb_real).abs());
    for (name, twin) in [("zero", &zero), ("wrong-major", &wrong_major)] {
        let diff = (lb_real - twin.final_lb).abs();
        assert!(
            diff > twin_threshold,
            "D19 {name} twin must move the bound: real {lb_real}, {name} {}, diff {diff}",
            twin.final_lb
        );
    }

    let anchor_tolerance = 1e-3 * lb_real.abs();
    let anchor_diff = (lb_real - permuted.final_lb).abs();
    assert!(
        anchor_diff <= anchor_tolerance,
        "D19 permuted run must reproduce the bound: real {lb_real}, permuted {}, diff {anchor_diff}",
        permuted.final_lb
    );
    let wrong_major_diff = (lb_real - wrong_major.final_lb).abs();
    assert!(
        wrong_major_diff > 10.0 * anchor_tolerance,
        "D19 power guard: wrong-major diff {wrong_major_diff} must exceed ten times the anchor \
         tolerance {anchor_tolerance}"
    );

    for pair in real.lower_bound_history.windows(2) {
        assert!(
            pair[1] >= pair[0] - 1e-9 * pair[0].abs(),
            "D19: the lower-bound history must never decrease: {} -> {}",
            pair[0],
            pair[1]
        );
    }
}

/// Train a TempDir copy of D19 after `edit` rewrites its input files, under the
/// converged rule pair (`iteration_limit` 500 plus `bound_stalling` 5 / `1e-9`).
fn train_d19_variant(edit: impl FnOnce(&Path)) -> novomodelo_sddp::TrainingResult {
    train_d19_copy(
        edit,
        vec![
            StoppingRuleConfig::IterationLimit { limit: 500 },
            StoppingRuleConfig::BoundStalling {
                iterations: 5,
                tolerance: 1e-9,
            },
        ],
    )
    .1
}

/// Train a TempDir copy of D19 after `edit` rewrites its input files, under
/// `stopping_rules`, and return the trained setup with its result.
fn train_d19_copy(
    edit: impl FnOnce(&Path),
    stopping_rules: Vec<StoppingRuleConfig>,
) -> (StudySetup, novomodelo_sddp::TrainingResult) {
    let tmp = copy_case_dir(Path::new(
        "../../examples/deterministic/d19-multi-hydro-par",
    ));
    edit(tmp.path());
    let mut setup = fresh_setup_with(tmp.path(), |config| {
        config.training.stopping_rules = Some(stopping_rules);
    });
    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(outcome.error.is_none(), "expected no training error");
    (setup, outcome.result)
}

/// An explicit `"normal"` `modeling.inflow_residual.distribution` trains to the bits of an
/// absent key, so the key changes nothing for an existing study; `"lognormal_3p"` moves the
/// bounds, so the comparison has power.
#[test]
fn d19_an_explicit_normal_residual_trains_to_the_bits_of_an_absent_key() {
    let train = |distribution: Option<&str>| {
        let (setup, result) = train_d19_copy(
            |dir| {
                if let Some(distribution) = distribution {
                    edit_json(&dir.join("config.json"), |config| {
                        config["modeling"]["inflow_residual"] =
                            serde_json::json!({ "distribution": distribution });
                    });
                }
            },
            vec![StoppingRuleConfig::IterationLimit { limit: 10 }],
        );
        (
            setup.training_ctx().inflow_residual,
            SelectionFingerprint::capture(&setup, &result),
        )
    };
    let (absent_read, absent) = train(None);
    let (normal_read, normal) = train(Some("normal"));
    let (lognormal_read, lognormal) = train(Some("lognormal_3p"));

    assert_eq!(
        [absent_read, normal_read, lognormal_read],
        [
            InflowResidualDistribution::Normal,
            InflowResidualDistribution::Normal,
            InflowResidualDistribution::Lognormal3p,
        ],
        "D19: the residual distribution the absent, normal and lognormal runs read"
    );
    absent.assert_matches(&normal, "D19: absent key vs explicit normal residual");
    assert_ne!(
        normal.bounds, lognormal.bounds,
        "D19 power: the lognormal run must move the bounds of the normal run"
    );
}

/// Operational violation slacks: 1 hydro with active min_outflow, max_outflow,
/// min_turbined, and min_generation bounds.
///
/// ## Case setup (D20)
///
/// - 1 bus, 1 hydro, 0 thermals, 1 block (730h), 2 stages, deterministic.
/// - Hydro: min_outflow=40, max_outflow=50, min_turbined=30, min_generation=20,
///   max_turbined=50, productivity=1.0, max_storage=200, initial_storage=10.
/// - Inflows: stage 0 = 40 m3/s, stage 1 = 10 m3/s (zero std_dev).
/// - Penalty costs: all 4 operational violations = 5000 ($/(m³/s·h) for the
///   three flow bounds, $/MWh for min_generation), deficit = 1000 $/MWh.
///
/// ## Expected behaviour
///
/// With low initial storage (10 hm3), the hydro cannot sustain 40 m3/s
/// min_outflow at either stage. At stage 0, total available water is
/// 10 + 40*2.628 = 115.12 hm3, but the optimizer splits water across
/// stages, leading to outflow below 40 m3/s. At stage 1, even less water
/// is available, forcing min_outflow and min_turbined violation slacks.
///
/// Simulation is also run to verify non-zero operational violation slacks.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d20_operational_violations() {
    let case_dir = Path::new("../../examples/deterministic/d20-operational-violations");
    let (result, scenario_results, summary) = run_with_simulation(case_dir);

    assert!(
        result.iterations <= 20,
        "D20: iterations={} (expected <= 20)",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D20: gap={:.2e} (expected < 1e-6)",
        result.final_gap
    );
    assert_cost(result.final_lb, D20_EXPECTED_COST, 1e-2, "D20");
    assert_eq!(summary.n_scenarios, 1);
    assert_cost(summary.mean_cost, D20_EXPECTED_COST, 1e-2, "D20-sim");

    assert_eq!(scenario_results.len(), 1);
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), 2);

    let found_outflow_below = scenario
        .stages
        .iter()
        .flat_map(|s| all_hydro_block_rows(&s.hydros))
        .any(|h| held(h.outflow_slack_below_m3s) > 1e-10);
    let found_turbine_below = scenario
        .stages
        .iter()
        .flat_map(|s| all_hydro_block_rows(&s.hydros))
        .any(|h| held(h.turbined_slack_m3s) > 1e-10);
    assert!(
        found_outflow_below,
        "D20: expected non-zero outflow_slack_below_m3s"
    );
    assert!(
        found_turbine_below,
        "D20: expected non-zero turbined_slack_m3s"
    );
}

/// derived: with no thermal, all the water, `Q = S₀/κ + Z₀ + Z₁` m³/s summed over the
/// two 730 h stages (κ = 2.628 hm³ per m³/s), is turbined below every floor, so the
/// cost is linear in `Q`: the min-outflow (40) and min-turbined (30) shortfalls at
/// 5000, the deficit against the 80 MW load at 1000 and the turbined cost 0.01.
pub const D20_EXPECTED_COST: f64 = {
    let kappa = 730.0 * 3600.0 / 1e6;
    let q = 10.0 / kappa + 40.0 + 10.0;
    730.0
        * (5000.0 * (2.0 * 40.0 - q)
            + 5000.0 * (2.0 * 30.0 - q)
            + 1000.0 * (2.0 * 80.0 - q)
            + 0.01 * q)
};

/// LP consistency test: cost consistency between outflow violation slacks
/// and `hydro_violation_cost`. 1 hydro (min_outflow=50 m3/s), 1 thermal,
/// inflow=10 m3/s (insufficient), initial_storage=5 hm3, penalty=5000.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d21_min_outflow_regression() {
    use crate::common::parquet_fixtures::write_seasonal_stats;

    let case_dir = Path::new("../../examples/deterministic/d21-min-outflow-regression");

    let scenarios_dir = case_dir.join("scenarios");
    std::fs::create_dir_all(&scenarios_dir).expect("create scenarios dir");

    write_seasonal_stats(
        &scenarios_dir.join("load_seasonal_stats.parquet"),
        "bus_id",
        "mean_mw",
        "std_mw",
        &[(0, 0, 20.0, 0.0), (0, 1, 20.0, 0.0)],
    );

    write_seasonal_stats(
        &scenarios_dir.join("inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[(0, 0, 10.0, 0.0), (0, 1, 10.0, 0.0)],
    );

    let (result, scenario_results, summary) = run_with_simulation(case_dir);

    assert!(
        result.iterations <= 20,
        "D21: iterations={} (expected <= 20)",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D21: gap={:.2e} (expected < 1e-6)",
        result.final_gap
    );
    assert_cost(result.final_lb, D21_EXPECTED_COST, 1e-2, "D21");
    assert_eq!(summary.n_scenarios, 1);
    assert_cost(
        summary.mean_cost,
        result.final_lb,
        1e-2,
        "D21-sim-vs-training",
    );

    assert_eq!(scenario_results.len(), 1);
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), 2);

    let found_outflow_below = scenario
        .stages
        .iter()
        .flat_map(|s| all_hydro_block_rows(&s.hydros))
        .any(|h| held(h.outflow_slack_below_m3s) > 1e-10);
    assert!(
        found_outflow_below,
        "D21: expected non-zero outflow_slack_below_m3s"
    );

    // Per-block formulation: slack is in m3/s, objective = penalty * block_hours.
    let penalty = 5000.0_f64;
    let hours = 730.0_f64;

    let mut total_hydro_violation_cost = 0.0;
    for (s, stage_result) in scenario.stages.iter().enumerate() {
        assert_eq!(all_hydro_block_rows(&stage_result.hydros).count(), 1);
        assert_eq!(stage_result.costs.len(), 1);
        let slack_m3s = held(hydro_block_row(&stage_result.hydros, 0, 0).outflow_slack_below_m3s);
        let stage_violation_cost = stage_result.costs[0].hydro_violation_cost;
        total_hydro_violation_cost += stage_violation_cost;

        if slack_m3s > 1e-10 {
            let expected_cost = slack_m3s * penalty * hours;
            let cost_diff = (stage_violation_cost - expected_cost).abs();
            assert!(
                cost_diff < 1e-2,
                "D21 stage {s}: hydro_violation_cost={stage_violation_cost}, \
                 expected={expected_cost}, diff={cost_diff}"
            );
        }
    }
    assert!(
        total_hydro_violation_cost > 0.0,
        "D21: hydro_violation_cost must be positive"
    );

    // Decomposed cost fields. D21 has only min-outflow violations, so every
    // other violation component must be zero and the below-cost must carry the
    // whole hydro_violation_cost.
    for (s, stage_result) in scenario.stages.iter().enumerate() {
        let cost = &stage_result.costs[0];

        let component_sum = cost.outflow_violation_below_cost
            + cost.outflow_violation_above_cost
            + cost.turbined_violation_cost
            + cost.generation_violation_cost
            + cost.evaporation_violation_cost
            + cost.withdrawal_violation_cost
            + cost.fpha_violation_cost;
        assert!(
            (cost.hydro_violation_cost - component_sum).abs() < 1e-6,
            "D21 stage {s}: sum invariant failed: hydro_violation_cost={}, component_sum={}",
            cost.hydro_violation_cost,
            component_sum
        );

        assert!(
            cost.outflow_violation_above_cost.abs() < 1e-10,
            "D21 stage {s}: outflow_above should be 0, got {}",
            cost.outflow_violation_above_cost
        );
        assert!(
            cost.turbined_violation_cost.abs() < 1e-10,
            "D21 stage {s}: turbined should be 0, got {}",
            cost.turbined_violation_cost
        );
        assert!(
            cost.generation_violation_cost.abs() < 1e-10,
            "D21 stage {s}: generation should be 0, got {}",
            cost.generation_violation_cost
        );
        assert!(
            cost.evaporation_violation_cost.abs() < 1e-10,
            "D21 stage {s}: evaporation should be 0, got {}",
            cost.evaporation_violation_cost
        );
        assert!(
            cost.withdrawal_violation_cost.abs() < 1e-10,
            "D21 stage {s}: withdrawal should be 0, got {}",
            cost.withdrawal_violation_cost
        );
        assert!(
            cost.fpha_violation_cost == 0.0,
            "D21 stage {s}: fpha should be 0, got {}",
            cost.fpha_violation_cost
        );

        let slack_m3s = held(hydro_block_row(&stage_result.hydros, 0, 0).outflow_slack_below_m3s);
        if slack_m3s > 1e-10 {
            let expected_below_cost = slack_m3s * penalty * hours;
            assert!(
                (cost.outflow_violation_below_cost - expected_below_cost).abs() < 1e-2,
                "D21 stage {s}: outflow_violation_below_cost={}, expected={}",
                cost.outflow_violation_below_cost,
                expected_below_cost
            );
        }
    }

    let found_below_cost = scenario
        .stages
        .iter()
        .flat_map(|s| &s.costs)
        .any(|c| c.outflow_violation_below_cost > 1e-10);
    assert!(
        found_below_cost,
        "D21: expected non-zero outflow_violation_below_cost in at least one stage"
    );
}

/// derived: all the water, `Q = S₀/κ + 2·Z` m³/s summed over the two 730 h stages,
/// is below both the 50 m³/s min outflow and the 20 MW load, so all of it is
/// turbined and the cost is linear in `Q`: the outflow shortfall at 5000, the
/// thermal at 50 $/MWh and the turbined cost 0.01.
pub const D21_EXPECTED_COST: f64 = {
    let kappa = 730.0 * 3600.0 / 1e6;
    let q = 5.0 / kappa + 2.0 * 10.0;
    730.0 * (5000.0 * (2.0 * 50.0 - q) + 50.0 * (2.0 * 20.0 - q) + 0.01 * q)
};

/// D22: Multi-block per-block min outflow regression test.
///
/// 1 hydro (min_outflow=30 m3/s), 1 thermal, 3 blocks per stage (200h, 300h, 230h),
/// inflow=10 m3/s. Violation of 20 m3/s in every block at penalty 5000 $/m3/s.
/// Validates that per-block constraints prevent the optimizer from concentrating
/// flow into one block while starving others.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d22_per_block_min_outflow() {
    use crate::common::parquet_fixtures::write_seasonal_stats;

    let case_dir = Path::new("../../examples/deterministic/d22-per-block-min-outflow");

    let scenarios_dir = case_dir.join("scenarios");
    std::fs::create_dir_all(&scenarios_dir).expect("create scenarios dir");

    write_seasonal_stats(
        &scenarios_dir.join("load_seasonal_stats.parquet"),
        "bus_id",
        "mean_mw",
        "std_mw",
        &[(0, 0, 20.0, 0.0), (0, 1, 20.0, 0.0)],
    );

    write_seasonal_stats(
        &scenarios_dir.join("inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[(0, 0, 10.0, 0.0), (0, 1, 10.0, 0.0)],
    );

    let (result, scenario_results, summary) = run_with_simulation(case_dir);

    assert!(
        result.iterations <= 20,
        "D22: iterations={} (expected <= 20)",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D22: gap={:.2e} (expected < 1e-6)",
        result.final_gap
    );
    assert_cost(result.final_lb, D22_EXPECTED_COST, 1e-2, "D22");
    assert_eq!(summary.n_scenarios, 1);
    assert_cost(
        summary.mean_cost,
        result.final_lb,
        1e-2,
        "D22-sim-vs-training",
    );

    let scenario = &scenario_results[0];
    let block_hours = [200.0_f64, 300.0, 230.0];
    let penalty = 5000.0_f64;

    for (s, stage_result) in scenario.stages.iter().enumerate() {
        // 1 hydro × 3 blocks = 3 rows.
        assert_eq!(
            all_hydro_block_rows(&stage_result.hydros).count(),
            3,
            "D22 stage {s}: expected 3 per-block hydro rows"
        );

        for (b, hr) in hydro_block_rows(&stage_result.hydros, 0).enumerate() {
            // inflow=10 < min_outflow=30, so every block violates.
            assert!(
                held(hr.outflow_slack_below_m3s) > 1e-6,
                "D22 stage {s} block {b}: outflow_slack_below_m3s should be > 0, got {}",
                held(hr.outflow_slack_below_m3s)
            );
        }

        // Slack differs per block: penalty ∝ block_hours, so the optimizer
        // concentrates outflow into the longer (more expensive) blocks.
        assert_eq!(stage_result.costs.len(), 1);
        let total_violation_cost = stage_result.costs[0].hydro_violation_cost;
        let expected_total: f64 = hydro_block_rows(&stage_result.hydros, 0)
            .enumerate()
            .map(|(b, hr)| held(hr.outflow_slack_below_m3s) * penalty * block_hours[b])
            .sum();
        assert!(
            (total_violation_cost - expected_total).abs() < 1e-2,
            "D22 stage {s}: hydro_violation_cost={total_violation_cost}, expected={expected_total}"
        );
    }
}

/// derived: in m³/s·h over the 1460 h of the two stages, all the water,
/// `W = S₀/0.0036 + Z·1460`, is below both the 30 m³/s min outflow and the 20 MW
/// load, so all of it is turbined and the cost is linear in `W`: the outflow
/// shortfall at 5000, the thermal at 100 $/MWh and the turbined cost 0.01.
pub const D22_EXPECTED_COST: f64 = {
    let hours = 2.0 * 730.0;
    let w = 5.0 / 0.0036 + 10.0 * hours;
    5000.0 * (30.0 * hours - w) + 100.0 * (20.0 * hours - w) + 0.01 * w
};

/// D23: Bidirectional withdrawal -- over-withdrawal activation.
///
/// ## Case setup
///
/// - 1 bus (B0), 1 thermal (T0: 200 MW at $100/MWh), 1 hydro (H0: constant
///   productivity 1.0 MW/(m³/s), max turbine 20 m³/s, reservoir 0-10 hm³)
/// - Deterministic inflows: 50.0 m³/s per stage (high, to create water excess)
/// - Water withdrawal target: 5 m³/s per stage
/// - Deterministic load: 80.0 MW per stage
/// - Initial storage: 5.0 hm³
/// - 2 stages x 730 h, `inflow_non_negativity: none`
///
/// ## Penalty structure (asymmetric)
///
/// - `water_withdrawal_violation_pos_cost`: 1.0 (cheap over-withdrawal)
/// - `water_withdrawal_violation_neg_cost`: 10,000.0 (expensive under-withdrawal)
/// - `spillage_cost`: 1,000.0 (expensive spillage)
///
/// ## Why over-withdrawal activates
///
/// kappa = 730 * 3600 / 1e6 = 2.628 hm³/(m³/s)
///
/// Water excess per stage: inflow (50) - withdrawal_target (5) - max_turbine (20) = 25 m³/s
/// Storage fill from excess: 25 * 2.628 = 65.7 hm³ >> max_storage (10 hm³)
///
/// The solver must shed excess water. Two options:
/// 1. Spill: cost = 1,000 * 730 = 730,000 per m³/s
/// 2. Over-withdraw: cost = 1.0 * 730 = 730 per m³/s
///
/// Over-withdrawal is ~1000x cheaper, so the solver strongly prefers `ww_pos > 0`.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d23_bidirectional_withdrawal() {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    use crate::common::parquet_fixtures::write_seasonal_stats;

    let case_dir = Path::new("../../examples/deterministic/d23-bidirectional-withdrawal");

    let scenarios_dir = case_dir.join("scenarios");
    std::fs::create_dir_all(&scenarios_dir).expect("create scenarios dir");

    write_seasonal_stats(
        &scenarios_dir.join("load_seasonal_stats.parquet"),
        "bus_id",
        "mean_mw",
        "std_mw",
        &[(0, 0, 80.0, 0.0), (0, 1, 80.0, 0.0)],
    );

    write_seasonal_stats(
        &scenarios_dir.join("inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[(0, 0, 50.0, 0.0), (0, 1, 50.0, 0.0)],
    );

    let constraints_dir = case_dir.join("constraints");
    std::fs::create_dir_all(&constraints_dir).expect("create constraints dir");

    let bounds_schema = Arc::new(Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("water_withdrawal_m3s", DataType::Float64, false),
    ]));
    let bounds_batch = RecordBatch::try_new(
        Arc::clone(&bounds_schema),
        vec![
            Arc::new(Int32Array::from(vec![0, 0])),
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(Float64Array::from(vec![5.0, 5.0])),
        ],
    )
    .expect("bounds RecordBatch");
    let file = std::fs::File::create(constraints_dir.join("hydro_bounds.parquet"))
        .expect("create bounds parquet");
    let mut writer = ArrowWriter::try_new(file, bounds_schema, None).expect("ArrowWriter");
    writer.write(&bounds_batch).expect("write bounds batch");
    writer.close().expect("close bounds writer");

    let (result, scenario_results, _summary) = run_with_simulation(case_dir);

    assert!(
        result.iterations <= 20,
        "D23: iterations={} (expected <= 20)",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D23: gap={:.2e} (expected < 1e-6)",
        result.final_gap
    );

    assert_eq!(scenario_results.len(), 1);
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), 2);

    let mut found_ww_pos = false;
    for stage_result in &scenario.stages {
        let withdrawal_pos = hydro_stage_value(&stage_result.hydros, 0, |h| {
            h.water_withdrawal_violation_pos_m3s
        });
        let withdrawal_neg = hydro_stage_value(&stage_result.hydros, 0, |h| {
            h.water_withdrawal_violation_neg_m3s
        });
        if withdrawal_pos > 1e-10 {
            found_ww_pos = true;
        }
        // Under-withdrawal must not activate: its neg cost is high.
        assert!(
            withdrawal_neg < 1e-10,
            "D23: unexpected under-withdrawal violation: {withdrawal_neg}"
        );
    }
    assert!(
        found_ww_pos,
        "D23: expected non-zero water_withdrawal_violation_pos_m3s (over-withdrawal)"
    );

    // Water balance identity, per stage:
    // V_out = V_in + kappa * (inflow - ww_target + ww_neg - ww_pos - turbined - spillage)
    let kappa = 730.0 * 3600.0 / 1e6; // hm3 per (m3/s)
    let ww_target = 5.0;
    let inflow = 50.0;

    for (s, stage_result) in scenario.stages.iter().enumerate() {
        assert_eq!(all_hydro_block_rows(&stage_result.hydros).count(), 1);
        let h = hydro_block_row(&stage_result.hydros, 0, 0);
        let withdrawal_neg = hydro_stage_value(&stage_result.hydros, 0, |h| {
            h.water_withdrawal_violation_neg_m3s
        });
        let withdrawal_pos = hydro_stage_value(&stage_result.hydros, 0, |h| {
            h.water_withdrawal_violation_pos_m3s
        });
        let storage_initial = hydro_stage_value(&stage_result.hydros, 0, |h| h.storage_initial_hm3);
        let storage_final = hydro_stage_value(&stage_result.hydros, 0, |h| h.storage_final_hm3);

        let net_flow = inflow - ww_target + withdrawal_neg
            - withdrawal_pos
            - held(h.turbined_m3s)
            - held(h.spillage_m3s);
        let expected_v_out = storage_initial + kappa * net_flow;
        let diff = (storage_final - expected_v_out).abs();
        assert!(
            diff < 1e-6,
            "D23 stage {s}: water balance mismatch: V_out={storage_final}, expected={expected_v_out}, diff={diff}"
        );
    }
}

/// Verify per-block bus balance: generation + deficit - excess + net_exchange =
/// load. Catches LP-extraction mismatches where a bus-balance coefficient
/// (e.g. productivity) diverges between the LP builder and the extraction pipeline.
///
/// # Limitations
///
/// Entity result structs carry no `bus_id`, so this sums generation across all
/// buses — accurate only for single-bus systems. Multi-bus systems with exchange
/// lines would need a bus-entity mapping for per-bus balance.
fn assert_bus_balance(stage: &novomodelo_sddp::SimulationStageResult, tolerance: f64, label: &str) {
    let mut block_ids: Vec<u32> = stage.buses.iter().filter_map(|b| b.block_id).collect();
    block_ids.sort_unstable();
    block_ids.dedup();

    for &block_id in &block_ids {
        let hydro_gen: f64 = stage
            .hydros
            .iter()
            .filter(|h| h.block_id == Some(block_id))
            .map(|h| held(h.generation_mw))
            .sum();
        let thermal_gen: f64 = stage
            .thermals
            .iter()
            .filter(|t| t.block_id == Some(block_id))
            .map(|t| held(t.generation_mw))
            .sum();
        let ncs_gen: f64 = stage
            .non_controllables
            .iter()
            .filter(|n| n.block_id == Some(block_id))
            .map(|n| n.generation_mw)
            .sum();
        let deficit: f64 = stage
            .buses
            .iter()
            .filter(|b| b.block_id == Some(block_id))
            .map(|b| b.deficit_mw)
            .sum();
        let excess: f64 = stage
            .buses
            .iter()
            .filter(|b| b.block_id == Some(block_id))
            .map(|b| b.excess_mw)
            .sum();
        // Net exchange sign: direct flow enters the bus, reverse flow leaves.
        let net_exchange: f64 = stage
            .exchanges
            .iter()
            .filter(|e| e.block_id == Some(block_id))
            .map(|e| e.direct_flow_mw - e.reverse_flow_mw)
            .sum();
        let load: f64 = stage
            .buses
            .iter()
            .filter(|b| b.block_id == Some(block_id))
            .map(|b| b.load_mw)
            .sum();

        let supply = hydro_gen + thermal_gen + ncs_gen + deficit - excess + net_exchange;
        let mismatch = (supply - load).abs();
        assert!(
            mismatch < tolerance,
            "{label} stage {} block {block_id}: bus balance mismatch: \
             supply={supply:.6} (hydro={hydro_gen:.6} + thermal={thermal_gen:.6} \
             + ncs={ncs_gen:.6} + deficit={deficit:.6} - excess={excess:.6} \
             + exchange={net_exchange:.6}) vs load={load:.6}, diff={mismatch:.2e}",
            stage.stage_id
        );
    }
}

/// Expected cost for D24: per-stage productivity override (rho_0=0.8, rho_1=1.2).
///
/// ## Case setup
///
/// Same physical system as D02: 1 bus, 1 thermal (T0: 100 MW at $50/MWh),
/// 1 hydro (H0: max 50 m3/s, storage 0-200 hm3, max_generation 50 MW),
/// demand 80 MW, 2 stages x 730 h, initial storage 100 hm3, deterministic
/// inflows 40/10 m3/s.
///
/// Unlike D02, H0 uses per-stage productivity overrides via
/// `hydro_production_models.json`: stage 0 rho=0.8, stage 1 rho=1.2.
/// The entity-level `productivity_mw_per_m3s = 1.0` must NOT be used.
///
/// ## Expected cost derivation
///
/// kappa = 730 * 3600 / 1e6 = 657/250 = 2.628 hm3/(m3/s * stage).
///
/// Key constraint interaction: with rho_1=1.2, the generation cap (50 MW)
/// limits effective turbining: gen_h1 = 1.2 * q1 <= 50 => q1 <= 125/3 m3/s.
/// In stage 0, rho_0=0.8 leaves q0 <= 50 (gen_h0 = 0.8*50 = 40 < 50 MW).
///
/// Since rho_1 > rho_0, water is more valuable in stage 1. The optimizer
/// stores water in stage 0 to use it at higher productivity in stage 1.
/// The optimal V1 = (125/3 - 10) * kappa = 4161/50 = 83.22 hm3, making
/// V2 = 0 with q1 = 125/3 m3/s (generation cap binding).
///
/// Stage 0: q0 = 30475/657 m3/s, gen_h0 = 0.8 * q0 = 24380/657 MW,
///   g_th0 = 80 - 24380/657 = 28180/657 MW.
///   Cost_0 = 50 * 730 * 28180/657 = 14090000/9.
///
/// Stage 1: q1 = 125/3 m3/s, gen_h1 = 1.2 * 125/3 = 50 MW (cap),
///   g_th1 = 80 - 50 = 30 MW, V2 = 0 hm3.
///   Cost_1 = 50 * 730 * 30 = 1095000.
///
/// Total = 14090000/9 + 1095000 = 23945000/9 ~ 2660555.56 $.
///
/// ## Bug detection
///
/// If the bug were present (using entity rho=1.0 instead of the overrides),
/// the cost would equal D02: 23635000/9 ~ 2626111.11 $. The difference
/// (~ $34444) is well above the 1e-4 tolerance, so the test catches the bug.
///
/// The pinned value adds D02's universal `turbined_cost` regularization
/// (`5_785 / 9 ≈ 642.78 $`, same single-hydro turbined flows) to the analytical
/// thermal cost `23_945_000 / 9`, yielding `23_950_785 / 9`.
///
/// derived: thermal cost `23_945_000 / 9` plus D02's turbined-cost term `5_785 / 9`.
pub const D24_EXPECTED_COST: f64 = 23_950_785.0 / 9.0;

/// D24: Productivity override — per-stage productivity from `hydro_production_models.json`.
///
/// Same physical system as D02 except H0 has per-stage productivity overrides:
/// stage 0 -> rho = 0.8, stage 1 -> rho = 1.2 (entity model says 1.0).
///
/// This test catches the bus balance productivity mismatch bug: if the LP uses
/// the entity-level productivity (1.0) instead of the per-stage override, the
/// optimal cost would differ.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d24_productivity_override() {
    use crate::common::parquet_fixtures::write_seasonal_stats;

    let case_dir = Path::new("../../examples/deterministic/d24-productivity-override");

    let scenarios_dir = case_dir.join("scenarios");
    std::fs::create_dir_all(&scenarios_dir).expect("create scenarios dir");

    write_seasonal_stats(
        &scenarios_dir.join("inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[(0, 0, 40.0, 0.0), (0, 1, 10.0, 0.0)],
    );

    write_seasonal_stats(
        &scenarios_dir.join("load_seasonal_stats.parquet"),
        "bus_id",
        "mean_mw",
        "std_mw",
        &[(0, 0, 80.0, 0.0), (0, 1, 80.0, 0.0)],
    );

    let (result, scenario_results, _summary) = run_with_simulation(case_dir);
    assert_cost(result.final_lb, D24_EXPECTED_COST, 1e-4, "D24");
    assert!(
        result.iterations <= 10,
        "D24: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D24: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - D02_EXPECTED_COST).abs() > 1.0,
        "D24: cost must differ from D02 (per-stage overrides change economics)"
    );

    assert_eq!(
        scenario_results.len(),
        1,
        "D24: expected 1 simulation scenario"
    );
    for stage in &scenario_results[0].stages {
        assert_bus_balance(stage, 1e-3, "D24");
    }
}

// ---------------------------------------------------------------------------
// D25: Discount rate
// ---------------------------------------------------------------------------

/// derived: D02's system with stage 1 discounted by `d₀ = 1 / 1.12^(31/365.25)`
/// (stage 0 is a 31-day January), so stage 0 turbines at its 50 m³/s cap and
/// stage 1 turbines the rest, `q₁ = S₀/κ + Z₀ + Z₁ − 50`; thermal at 50 $/MWh
/// covers `80 − q_t`, and the turbined cost is 0.01.
fn d25_expected_cost() -> f64 {
    let kappa = 730.0 * 3600.0 / 1e6;
    let d0 = 1.0 / 1.12_f64.powf(31.0 / 365.25);
    let (q0, q1) = (50.0, 100.0 / kappa + 40.0 + 10.0 - 50.0);
    730.0 * (50.0 * (80.0 - q0) + d0 * 50.0 * (80.0 - q1) + 0.01 * (q0 + d0 * q1))
}

/// D25: Two-stage single-hydro with 12% annual discount rate.
///
/// Verifies that the discounted SDDP lower bound converges to the correct
/// present-value cost, and that it is strictly less than D02's undiscounted LB.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d25_discount_rate() {
    let case_dir = Path::new("../../examples/deterministic/d25-discount-rate");
    let result = run_deterministic(case_dir);
    assert_cost(result.final_lb, d25_expected_cost(), 1e-4, "D25");
    assert!(
        result.iterations <= 10,
        "D25: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D25: gap={:.2e}",
        result.final_gap
    );
    assert!(
        result.final_lb < D02_EXPECTED_COST,
        "D25: discounted LB ({}) must be < undiscounted D02 LB ({})",
        result.final_lb,
        D02_EXPECTED_COST,
    );
}

/// D25: Verify simulation discount factors match expected cumulative factors.
///
/// Runs training + simulation on the D25 case and asserts that:
/// - Stage 0 cumulative discount factor = 1.0 (always)
/// - Stage 1 cumulative discount factor = d_0 = 1/(1.12)^(31/365.25)
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d25_simulation_discount_factors() {
    let case_dir = Path::new("../../examples/deterministic/d25-discount-rate");
    let (result, scenarios, _summary) = run_with_simulation(case_dir);

    assert_cost(result.final_lb, d25_expected_cost(), 1e-4, "D25-sim");

    assert_eq!(scenarios.len(), 1, "D25: expected 1 simulation scenario");
    let stages = &scenarios[0].stages;
    assert_eq!(stages.len(), 2, "D25: expected 2 stages");

    // Stage 0 cumulative discount factor is always 1.0.
    let df0 = stages[0].costs[0].discount_factor;
    assert!(
        (df0 - 1.0).abs() < 1e-12,
        "D25: stage 0 discount_factor expected 1.0, got {df0}"
    );

    let d0 = 1.0_f64 / 1.12_f64.powf(31.0 / 365.25);
    let df1 = stages[1].costs[0].discount_factor;
    assert!(
        (df1 - d0).abs() < 1e-10,
        "D25: stage 1 discount_factor expected {d0}, got {df1}"
    );
}

// ---------------------------------------------------------------------------
// D26: Estimated PAR(2) — regression guard for the forward-prediction fix
// ---------------------------------------------------------------------------

/// characterization: the converged lower bound; the PAR(2) is estimated from the
/// case's history, so no closed form. Its twin
/// `d26_lag_seeds_in_reverse_order_train_to_another_bound` must train to another
/// bound, and the gap must close.
pub const D26_EXPECTED_COST: f64 = 46_884_263.302_141_73;

/// D26: PAR(2) estimation from inflow history (regression guard for forward-prediction fix).
/// Exercises full PAR(p) pipeline with PACF order selection and Yule-Walker fitting.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d26_estimated_par2() {
    let case_dir = Path::new("../../examples/deterministic/d26-estimated-par2");
    let result = run_deterministic(case_dir);

    assert!(
        result.final_lb > 0.0,
        "D26: lower bound must be positive, got {}",
        result.final_lb
    );
    assert_cost(result.final_lb, D26_EXPECTED_COST, 1.0, "D26");
    assert!(
        result.iterations <= 100,
        "D26: must converge within 100 iterations, got {}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D26: gap={:.2e}",
        result.final_gap
    );
}

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d26_lag_seeds_in_reverse_order_train_to_another_bound() {
    let case = copy_case_dir(Path::new("../../examples/deterministic/d26-estimated-par2"));
    edit_json(&case.path().join("boundary_conditions.json"), |bc| {
        let observations = bc["hydros"][0]["recent_inflows"]
            .as_array_mut()
            .expect("D26 lists its recent inflows");
        let (latest, earlier) = (
            observations[0]["value_m3s"].clone(),
            observations[1]["value_m3s"].clone(),
        );
        observations[0]["value_m3s"] = earlier;
        observations[1]["value_m3s"] = latest;
    });
    let result = run_deterministic(case.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D26 reversed seeds: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - D26_EXPECTED_COST).abs() > 1.0,
        "D26 reversed seeds: lower bound {} must differ from D26's {}",
        result.final_lb,
        D26_EXPECTED_COST
    );
}

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d26_estimated_par2_by_node() {
    let case_dir = Path::new("../../examples/deterministic/d26-estimated-par2");
    let (_, _, result, _) = train_case_with(
        case_dir,
        |_| {},
        |setup| {
            setup.set_scheduler(BackwardScheduler::ByNode { block_size: None });
        },
    );
    assert_cost(result.final_lb, D26_EXPECTED_COST, 1.0, "D26 by_node");
    assert!(
        result.iterations <= 100,
        "D26 by_node: must converge within 100 iterations, got {}",
        result.iterations
    );
}

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d26_estimated_par2_under_dynamic_selection() {
    let case_dir = Path::new("../../examples/deterministic/d26-estimated-par2");
    let positive = |n| NonZeroU32::new(n).expect("a positive count");
    let (_, _, result, _) = train_case_with(
        case_dir,
        |config| {
            config.training.cut_selection.selection = Some(SelectionMethod::Dynamic {
                start_iteration: positive(2),
                seed_window: 5,
                candidate_recency: None,
                max_added_per_round: positive(10),
                violation_tolerance: None,
            });
        },
        |_| {},
    );
    assert_cost(result.final_lb, D26_EXPECTED_COST, 1.0, "D26 dynamic");
    assert!(
        result.iterations <= 100,
        "D26 dynamic: must converge within 100 iterations, got {}",
        result.iterations
    );
}

fn d26_estimation_entry() -> HydroEstimationEntry {
    let case_dir = Path::new("../../examples/deterministic/d26-estimated-par2");
    let config_path = case_dir.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).expect("config must parse");
    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let prepare_result = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");

    let report = prepare_result
        .estimation_report
        .expect("estimation report must be Some");

    assert_eq!(report.entries.len(), 1, "expected 1 hydro entry");
    report.entries.into_values().next().expect("entry exists")
}

#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d26_estimated_par2_order_selection() {
    let entry = d26_estimation_entry();
    assert_eq!(
        entry.selected_order, 2,
        "expected AR order 2, got {}",
        entry.selected_order
    );
}

/// D26: season 1's lag 2 crosses the year boundary, one pair short of its
/// bucket; dividing by the bucket size, not the pair count, fits it at order 1.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d26_cross_year_lag_divided_by_the_bucket_size_fits_season_1_at_order_1() {
    let entry = d26_estimation_entry();
    let orders: Vec<usize> = entry.coefficients.iter().map(Vec::len).collect();
    assert_eq!(orders[1], 1, "per-season orders {orders:?}");
}

// ---------------------------------------------------------------------------
// D27: Per-stage thermal cost override
// ---------------------------------------------------------------------------

/// Expected cost for D27 (2-thermal system, stage-varying costs).
///
/// ## Case setup
///
/// - 1 bus (B0), 2 thermals, no hydro, deterministic load 100 MW.
/// - T1 (id=0): base cost 50 $/MWh, capacity 0-60 MW.
/// - T2 (id=1): base cost 80 $/MWh, capacity 0-80 MW.
/// - `thermal_bounds.parquet` overrides T1 cost at stage 1 to 120 $/MWh.
/// - 2 stages × 730 h each.
///
/// ## Expected cost derivation
///
/// Stage 0 (T1 at 50 $/MWh, T2 at 80 $/MWh — T1 dispatched first):
/// - T1 at full capacity: 60 MW × 50 $/MWh × 730 h = 2 190 000 $
/// - T2 covers residual: 40 MW × 80 $/MWh × 730 h = 2 336 000 $
/// - Stage 0 cost = 4 526 000 $
///
/// Stage 1 (T1 at 120 $/MWh via override, T2 at 80 $/MWh — T2 dispatched first):
/// - T2 at full capacity: 80 MW × 80 $/MWh × 730 h = 4 672 000 $
/// - T1 covers residual: 20 MW × 120 $/MWh × 730 h = 1 752 000 $
/// - Stage 1 cost = 6 424 000 $
///
/// Total = 4 526 000 + 6 424 000 = **10 950 000 $**
///
/// Compared to the uniform-cost baseline (T1 at 50 $/MWh in both stages):
/// - Uniform total = 2 × 4 526 000 = 9 052 000 $
/// - D27 total must be strictly greater, confirming the override is applied.
///
/// derived: the two stage costs above, `4_526_000 + 6_424_000`.
pub const D27_EXPECTED_COST: f64 = 10_950_000.0;

/// D27: Per-stage thermal cost override via `constraints/thermal_bounds.parquet`.
///
/// Uses pre-committed parquet fixtures (scenarios + constraints) to verify that
/// the LP objective coefficients use the resolved per-stage cost rather than the
/// entity base cost.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d27_per_stage_thermal_cost() {
    let case_dir = Path::new("../../examples/deterministic/d27-per-stage-thermal-cost");

    let result = run_deterministic(case_dir);

    assert_cost(result.final_lb, D27_EXPECTED_COST, 1e-4, "D27");
    assert!(
        result.iterations <= 10,
        "D27: iterations={}",
        result.iterations
    );
    assert!(
        result.final_gap.abs() < 1e-6,
        "D27: gap={:.2e}",
        result.final_gap
    );

    // Exceeding the uniform-cost baseline confirms the override is applied and
    // reorders stage-1 dispatch (see D27_EXPECTED_COST for the baseline).
    let uniform_baseline = 9_052_000.0_f64;
    assert!(
        result.final_lb > uniform_baseline,
        "D27: per-stage cost override must increase total cost vs uniform baseline \
         ({} > {})",
        result.final_lb,
        uniform_baseline
    );
}

/// D28: Mixed-resolution case (5 weekly + 1 monthly stages).
///
/// Smoke test that verifies the full pipeline loads and trains without error
/// on a case with:
/// - Non-uniform `num_scenarios` (1 per weekly stage, 5 for the monthly stage)
/// - `season_definitions` with monthly cycle (12 seasons)
/// - External inflow scenario source
/// - `recent_inflows` in boundary conditions
///
/// The test only checks that training completes at least 1 iteration; no
/// expected cost is asserted here
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d28_decomp_weekly_monthly_loads_and_trains() {
    let case_dir = Path::new("../../examples/deterministic/d28-decomp-weekly-monthly");

    let result = run_deterministic(case_dir);

    assert!(
        result.iterations > 0,
        "D28: must complete at least 1 iteration"
    );
}

/// D56: a sigma=0 External LOAD deck with no `load_seasonal_stats.parquet`
/// twin realizes its own external value at stage 0, not a seasonal mean —
/// the deck-level proof of
/// `external_load_sigma_zero_reconstructs_external_value_not_seasonal_mean`
/// (`crates/novomodelo-sddp/src/setup/scenario_libraries.rs`). Also confirms the
/// deck as-authored validates with no `BusinessRuleViolation` (the
/// seasonal-stats-optional-under-External path).
#[test]
fn d56_external_load_reconstructs_external_value_not_seasonal_mean() {
    let case_dir = Path::new("../../examples/deterministic/d56-external-authoritative");

    novomodelo_io::validate_case(case_dir)
        .expect("d56 as-authored must validate with no BusinessRuleViolation");

    let (setup, _system, _result) = run_deterministic_with_setup(case_dir);

    let mean = setup.inputs.stochastic.normal().mean(0, 0);
    let std = setup.inputs.stochastic.normal().std(0, 0);
    let eta = setup
        .inputs
        .scenario_libraries
        .training
        .external_load
        .as_ref()
        .expect("d56's load scheme is External; a training library must exist")
        .eta_slice(0, 0)[0];
    let realized = (mean + std * eta).max(0.0);

    assert!(
        (realized - 123.0).abs() < 1e-9,
        "D56: stage-0 realized load must equal the external value (123.0), not a \
         seasonal mean; got {realized}"
    );
}

/// D56: a sigma=0 AR(0) External INFLOW deck with no
/// `inflow_seasonal_stats.parquet` twin loads and converges (LB == UB), proving
/// the seasonal-stats-optional-under-External path for inflow end to end.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d56_external_authoritative_loads_and_converges() {
    let case_dir = Path::new("../../examples/deterministic/d56-external-authoritative");

    let result = run_deterministic(case_dir);

    assert!(
        result.iterations >= 1,
        "D56: must complete at least 1 iteration"
    );
    assert!(
        (result.final_lb - result.final_ub).abs() < 1e-6,
        "D56: a sigma=0 deck must converge LB == UB; lb={} ub={}",
        result.final_lb,
        result.final_ub
    );
}

/// D29: weekly stages with PAR(1) noise-group sharing.
///
/// ## System
///
/// 1 bus, 1 hydro (H0), 4 weekly stages in January 2024 (all season_id=0),
/// PAR(1) with psi=0.5, OutOfSample noise, inflow_lags=true.
///
/// ## What this tests
///
/// - All 4 weekly stages share the same noise group ID (group 0).
/// - Training with noise sharing completes without error.
/// - Simulation completes with sensible costs.
///
/// This is the end-to-end verification that noise group precomputation,
/// ForwardSampler integration, opening tree integration, and setup wiring
/// compose correctly for the noise-group-sharing workflow.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d29_weekly_par_noise_sharing() {
    let case_dir = Path::new("../../examples/deterministic/d29-weekly-par-noise-sharing");

    let config_path = case_dir.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).expect("config must parse");

    // Build the training scenario source from the config so the seed and
    // OutOfSample scheme are propagated to the forward-pass noise generator.
    let training_source = config
        .training_scenario_source(&config_path)
        .expect("training_scenario_source must parse");

    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let pr = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &training_source,
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = pr.system;
    let stochastic = pr.stochastic;

    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");

    let mut setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        hydro_models,
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("StudySetup must build");

    let groups = &setup.inputs.stage_data.noise_group_ids;
    assert_eq!(groups.len(), 4, "expected 4 study stages");
    assert!(
        groups.iter().all(|&g| g == groups[0]),
        "all weekly stages in the same month must share the same group ID, got {groups:?}"
    );

    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");

    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(
        outcome.error.is_none(),
        "D29: expected no training error, got: {:?}",
        outcome.error
    );
    let result = outcome.result;

    assert!(
        result.iterations > 0,
        "D29: must complete at least 1 iteration"
    );
    assert!(
        result.final_lb > 0.0,
        "D29: lower bound must be positive, got {}",
        result.final_lb
    );

    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("simulation workspace pool must build");

    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);

    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

    let _local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("simulation must succeed");

    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    assert_eq!(
        scenario_results.len(),
        1,
        "D29: expected 1 simulation scenario result"
    );
}

/// D30: monthly-to-quarterly multi-resolution stage transition.
///
/// ## System
///
/// 1 bus, 1 hydro (H0), 6 monthly stages (Jan-Jun 2024, season_id 0-5) followed
/// by 4 quarterly stages (Q3 2024 – Q2 2025, season_id 12-15). Custom SeasonMap
/// with 12 monthly + 4 quarterly season definitions. PAR(1) with psi=0.5,
/// OutOfSample noise, inflow_lags=true for all stages.
///
/// ## What this tests
///
/// - Case loads and trains without error on a Custom-cycle multi-resolution study.
/// - Training completes at least 1 iteration with a positive lower bound.
///
/// Full structural and downstream-lag-transition assertions are in the dedicated
/// `hydro_sim.rs` test file (the `multi_resolution_integration` module), which
/// verifies composition correctness including noise group IDs,
/// accumulate_downstream flags, rebuild_from_downstream, and simulation.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d30_multi_resolution_loads_and_trains() {
    let case_dir = Path::new("../../examples/deterministic/d30-multi-resolution-monthly-quarterly");

    let config_path = case_dir.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).expect("config must parse");

    // Use the config's OutOfSample training source so PAR noise is correctly seeded.
    let training_source = config
        .training_scenario_source(&config_path)
        .expect("training_scenario_source must parse");

    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let pr = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &training_source,
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = pr.system;
    let stochastic = pr.stochastic;

    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");

    let mut setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        hydro_models,
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("StudySetup must build");

    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");

    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(
        outcome.error.is_none(),
        "D30: expected no training error, got: {:?}",
        outcome.error
    );
    let result = outcome.result;

    assert!(
        result.iterations > 0,
        "D30: must complete at least 1 iteration"
    );
    assert!(
        result.final_lb > 0.0,
        "D30: lower bound must be positive, got {}",
        result.final_lb
    );
}

/// The frozen-template simulation path must produce bit-for-bit identical
/// per-scenario costs to the fallback path (rel error == 0.0, within
/// 1e-12), confirming `freeze_rows_into_template` builds a mathematically
/// equivalent LP to `load_model + add_rows`. Trained on D01, which runs >= 2
/// iterations so `frozen_templates` is `Some`.
#[test]
fn frozen_vs_fallback_simulation_costs_are_identical() {
    let case_dir = Path::new("../../examples/deterministic/d01-thermal-dispatch");
    let config_path = case_dir.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).expect("config must parse");

    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let pr = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = pr.system;
    let stochastic = pr.stochastic;

    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");

    let mut config_with_sim = config.clone();
    config_with_sim.simulation.enabled = true;
    config_with_sim.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 4 });

    let mut setup = StudySetup::new(
        &system,
        &config_with_sim,
        stochastic,
        hydro_models,
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("StudySetup must build");

    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");

    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(outcome.error.is_none(), "expected no training error");
    let training_result = outcome.result;

    assert!(
        training_result.frozen_templates.is_some(),
        "D01 training must produce frozen templates (requires >= 2 iterations)"
    );

    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("simulation workspace pool must build");

    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (tx_frozen, rx_frozen) = scenario_result_channel(io_capacity);
    let drain_frozen = std::thread::spawn(move || rx_frozen.into_iter().collect::<Vec<_>>());

    let frozen_run = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &tx_frozen,
            None,
            training_result.frozen_templates.as_deref(),
            &training_result.basis_cache,
        )
        .expect("frozen-path simulate must return Ok");
    drop(tx_frozen);
    drop(drain_frozen.join().expect("drain thread must not panic"));

    let (tx_fallback, rx_fallback) = scenario_result_channel(io_capacity);
    let drain_fallback = std::thread::spawn(move || rx_fallback.into_iter().collect::<Vec<_>>());

    let fallback_run = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &tx_fallback,
            None,
            None, // no frozen templates: the fallback path
            &training_result.basis_cache,
        )
        .expect("fallback-path simulate must return Ok");
    drop(tx_fallback);
    drop(drain_fallback.join().expect("drain thread must not panic"));

    assert_eq!(
        frozen_run.costs.len(),
        fallback_run.costs.len(),
        "both runs must return the same number of scenarios"
    );

    for ((b_id, b_cost, _), (f_id, f_cost, _)) in
        frozen_run.costs.iter().zip(fallback_run.costs.iter())
    {
        assert_eq!(b_id, f_id, "scenario IDs must match between runs");
        let rel_err = if b_cost.abs() > 1e-10 {
            (b_cost - f_cost).abs() / b_cost.abs()
        } else {
            (b_cost - f_cost).abs()
        };
        assert!(
            rel_err < 1e-12,
            "scenario {b_id}: frozen cost {b_cost} != fallback cost {f_cost} (rel_err={rel_err})"
        );
    }
}

/// D43: storage-only (lag-dropped) cut convergence.
///
/// ## System
///
/// 1 bus, 1 hydro (H0, constant productivity 0.8 MW/(m3/s), 0–500 hm3 storage),
/// 1 thermal (300 MW @ 100 $/MWh), 4 monthly stages, load 220 MW constant.
/// PACF with `max_order=2` fits a PAR(2) model (global `n_state = N*(1+L) = 3`).
///
/// ## Storage-only stage
///
/// Stage 2 sets `state_variables.inflow_lags = false`. Pool `t` is sized by stage
/// `t+1`'s config, so stage 2's storage-only config sizes **pool 1** at cut
/// dimension `N = 1` (the AR lags are dropped from that pool's cuts) while the
/// lag-enabled pools stay at `N*(1+L) = 3`. The reduced cut, rendered through the
/// per-pool outgoing projection, touches only the storage column.
///
/// ## Convergence
///
/// The lag-dropped cut is an approximation change; this case proves it still
/// closes the LB/UB gap. The run terminates on `bound_stalling` (the LB
/// stabilizes — it does not plateau below the UB), with LB == UB to machine
/// precision.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d43_storage_only_cut_converges() {
    let case_dir = Path::new("../../examples/deterministic/d43-storage-only-cut");

    // Pool dimensions: stage 2's storage-only config sizes pool 1 down to N,
    // while the lag-enabled pools carry storage + lags.
    let config =
        novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");
    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");
    let pr = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = pr.system;
    let stochastic = pr.stochastic;
    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");
    let mut setup = build_setup_for_case(case_dir, &config, &system, stochastic, hydro_models);
    let n_hydros = setup.stage_state().hydro_count;
    let global_n_state = setup.stage_state().n_state;
    assert!(
        global_n_state > n_hydros,
        "D43: PACF must fit PAR(p>0) so the lag drop is non-trivial (n_state={global_n_state}, N={n_hydros})",
    );
    // ONLY pool 1 is reduced (sized by stage 2's storage-only config); every
    // sibling stays at the full global dimension. Pinning all four catches both an
    // under-reduction (pool 1 not dropped) and an over-eager reduction (a sibling
    // wrongly dropped).
    assert_eq!(
        setup.fcf.pools[1].state_dimension, n_hydros,
        "D43: storage-only pool 1 must have cut dimension N (lags dropped)",
    );
    for t in [0usize, 2, 3] {
        assert_eq!(
            setup.fcf.pools[t].state_dimension, global_n_state,
            "D43: lag-enabled pool {t} must stay at the full global dimension",
        );
    }

    // Convergence: the storage-only cut closes the LB/UB gap and the run stops on
    // bound stalling (not the iteration cap), proving the LB does not plateau.
    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(outcome.error.is_none(), "D43: expected no training error");
    let result = outcome.result;
    assert_eq!(
        result.reason, "bound_stalling",
        "D43: must converge via bound_stalling, not exhaust the iteration cap (reason={})",
        result.reason,
    );
    assert!(
        result.final_gap < 1e-6,
        "D43: LB/UB gap must close (gap={})",
        result.final_gap,
    );
    assert_cost(result.final_lb, 9_874_224.966_726_104, 1.0, "D43");

    // The cut(s) stored in the reduced pool carry the reduced length: a cut on a
    // storage-only pool has exactly N coefficients, not the global n_state. This is
    // what discriminates the per-stage-dimension-aware storage from a revert to
    // full-dimension (the bound alone is neutral — an exact reduction stores
    // numerically the same cut a full pool would).
    let reduced_pool = &setup.fcf.pools[1];
    assert!(
        reduced_pool.active_count() > 0,
        "D43: the reduced pool must hold at least one trained cut to inspect",
    );
    for (slot, _intercept, coefficients) in reduced_pool.active_cuts() {
        assert_eq!(
            coefficients.len(),
            n_hydros,
            "D43: stored cut at pool-1 slot {slot} must have reduced length N={n_hydros}",
        );
    }
}

/// D44: sub-stage-delay bucket dual and per-stage thermal split.
///
/// ## System
///
/// Cascade `U -> J`, 2 stages of 720 h each, one block, parallel mode. `U` (100
/// hm3 initial storage) declares `travel_time_hours = 360` on its arc to `J`
/// (run-of-river, 0 hm3 storage); both carry toy productivity 1 MWh/hm3 (`U`'s
/// `productivity_mw_per_m3s = 0.0036 = M3S_TO_HM3`, so `generation_mw * hours`
/// equals the turbined volume in hm3 regardless of stage length). One thermal at
/// 10 $/MWh serves 200 MWh/stage demand.
///
/// `k_0 = k_1 = 1/2` (360 h travel time over a 720 h stage), so `L = 1`: one
/// bucket dimension for `J`.
///
/// ## Hand-derived optimum
///
/// Release everything at stage 0 (`x = 100` hm3): the same-stage share (`k_0 =
/// 50` hm3) reaches `J` immediately, and the delayed share (`k_1 = 50` hm3)
/// matures onto `J`'s balance row at stage 1 via the bucket. Any water held back
/// to stage 1 would lose its own `k_1` half past the horizon (no terminal
/// credit) with no compensating gain, so releasing everything at stage 0 weakly
/// dominates every other split.
///
/// Hydro generation: `U` 100 MWh + `J` 50 MWh = 150 MWh at stage 0 (thermal
/// covers the remaining 50 MWh of 200 MWh demand); `J` 50 MWh only at stage 1
/// (thermal covers the remaining 150 MWh). Total cost = (50 + 150) MWh x 10
/// $/MWh = **2000 $**.
///
/// ## Why total cost alone cannot discriminate
///
/// A fold implementation (no bucket at all, the crossing `k_1` half absorbed
/// same-stage instead of delayed) also reaches total cost 2000 — releasing 100
/// hm3 at stage 0 generates 100 MWh at `J` immediately either way, just shifted
/// one stage earlier. The bucket subgradient (a fold has no bucket column to
/// read; a wrong-sign coefficient flips its sign) and the per-stage thermal
/// split (50/150 vs. a folded 100/100) are what a fold gets wrong, so they are
/// asserted explicitly below instead of relying on the fold-blind total.
#[test]
fn d44_travel_time_substage_transit_bucket_dual() {
    // The LP builder divides every non-theta objective coefficient by this
    // factor; `duals_extraction`'s `rc / col_scale` unscaling leaves it in, so
    // a stored cut coefficient must be multiplied back to read real dollars
    // (mirrors `extraction.rs`'s `water_value = dual * COST_SCALE_FACTOR`).
    const COST_SCALE_FACTOR: f64 = 1_000_000.0;
    const HOURS_PER_STAGE: f64 = 720.0;
    const M3S_TO_HM3: f64 = 3_600.0 / 1_000_000.0;
    const TOL: f64 = 1e-6;

    let case_dir = Path::new("../../examples/deterministic/d44-travel-time-substage");

    let config_path = case_dir.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).expect("config must parse");
    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");
    let pr = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &ScenarioSource::default(),
        None,
    )
    .expect("prepare_stochastic must succeed");
    let system = pr.system;
    let stochastic = pr.stochastic;
    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");
    let mut setup = build_setup_for_case(case_dir, &config, &system, stochastic, hydro_models);

    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(outcome.error.is_none(), "D44: expected no training error");
    let result = outcome.result;

    assert!(
        result.final_gap.abs() < 1e-6,
        "D44: gap={:.2e}",
        result.final_gap
    );
    assert_cost(result.final_lb, 2000.0, TOL, "D44");

    // Bucket subgradient: rc/col_scale on the incoming bucket column, stored
    // (undivided by COST_SCALE_FACTOR) as pool-0's cut coefficient
    // (StateSpace::state_to_lp_incoming_column's explicit bucket arm resolves
    // the pin; the cut coefficient index is the STATE index, identity to the
    // outgoing column per `transit_buckets_out`).
    //
    // J's own storage entering stage 1 (a non-degenerate corroborating check:
    // both it and the bucket deliver into J's same stage-1 balance row, so
    // both must price at the same -10 $/hm3 marginal value). U's own storage
    // entering stage 1 is NOT asserted here — U fully drains at stage 0, so
    // every term on its stage-1 balance row is forced to exactly zero and its
    // reduced cost is basis-dependent, not a robust, backend-agnostic pin.
    let state = setup.stage_state();
    assert_eq!(
        state.n_buckets, 1,
        "D44: exactly one bucket dimension (single arc, L=1)"
    );
    let transit_bucket_idx = state.transit_buckets_out.start;
    let j_canonical_idx = system
        .hydros()
        .iter()
        .position(|h| h.id == EntityId::from(1))
        .expect("D44: J (hydro id 1) must exist in the canonical hydro order");
    let storage_j_idx = state.storage.start + j_canonical_idx;

    let pool0 = &setup.fcf.pools[0];
    assert!(
        pool0.active_count() > 0,
        "D44: pool 0 must hold at least one trained cut to inspect"
    );
    for (slot, _intercept, coefficients) in pool0.active_cuts() {
        let transit_bucket_dual = coefficients[transit_bucket_idx] * COST_SCALE_FACTOR;
        assert!(
            (transit_bucket_dual - (-10.0)).abs() < TOL,
            "D44: bucket subgradient at pool-0 slot {slot} must be exactly -10 $/hm3 \
             (a wrong-sign coefficient would give +10); got {transit_bucket_dual}"
        );
        let storage_j_dual = coefficients[storage_j_idx] * COST_SCALE_FACTOR;
        assert!(
            (storage_j_dual - (-10.0)).abs() < TOL,
            "D44: J's own storage water value at pool-0 slot {slot} must also be -10 $/hm3 \
             (same stage-1 balance row as the bucket delivery); got {storage_j_dual}"
        );
    }

    // Per-stage thermal split + delivery split: simulate the trained policy
    // (config.json already enables simulation with num_scenarios = 1).
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("D44: simulation workspace pool must build");
    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
    let _local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("D44: simulate must return Ok");
    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    assert_eq!(scenario_results.len(), 1, "D44: exactly one scenario");
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), 2, "D44: exactly two stages");

    let thermal_mwh = |stage_id: usize| -> f64 {
        held(
            thermal_block_rows(&scenario.stages[stage_id].thermals, 0)
                .next()
                .unwrap_or_else(|| panic!("D44: T0 missing from stage {stage_id}"))
                .generation_mw,
        ) * HOURS_PER_STAGE
    };
    assert!(
        (thermal_mwh(0) - 50.0).abs() < TOL,
        "D44: stage 0 thermal generation must be 50 MWh, got {}",
        thermal_mwh(0)
    );
    assert!(
        (thermal_mwh(1) - 150.0).abs() < TOL,
        "D44: stage 1 thermal generation must be 150 MWh, got {}",
        thermal_mwh(1)
    );

    // Delivery split: stage 0's same-stage k_0 share arrives as J's own
    // turbined volume (no bucket record for a same-stage deposit); stage 1's
    // k_1 share is the bucket's maturing delivery (`delayed_arrival_hm3`).
    let j_stage0 = hydro_block_row(&scenario.stages[0].hydros, 1, 0);
    let j_stage0_volume_hm3 = held(j_stage0.turbined_m3s) * M3S_TO_HM3 * HOURS_PER_STAGE;
    assert!(
        (j_stage0_volume_hm3 - 50.0).abs() < TOL,
        "D44: J must receive 50 hm3 at stage 0 (same-stage k_0), got {j_stage0_volume_hm3}"
    );

    let transit_bucket_stage1 = scenario.stages[1]
        .transit_buckets
        .iter()
        .find(|b| b.hydro_id == 1)
        .expect("D44: J's bucket record missing from stage 1");
    assert!(
        (transit_bucket_stage1.delayed_arrival_hm3 - 50.0).abs() < TOL,
        "D44: J must receive 50 hm3 at stage 1 via the bucket, got {}",
        transit_bucket_stage1.delayed_arrival_hm3
    );
}

/// Pads `stage_hours` with copies of its trailing duration until the total
/// covers `travel_time_hours` — mirrors the production padding
/// (`bucket_topology::extend_for_resolution`) that lets
/// `resolve_spread` resolve an anchor whose own remaining calendar runs out
/// before its arrival window closes; without it `resolve_spread`'s own
/// `Σ_d k_d = 1` debug_assert panics instead of resolving a real depth.
fn pad_calendar_for_resolution(stage_hours: &[f64], travel_time_hours: f64) -> Vec<f64> {
    let last = *stage_hours
        .last()
        .expect("D45: calendar must have at least one stage");
    let mut padded = stage_hours.to_vec();
    let mut padded_hours = 0.0;
    while padded_hours < travel_time_hours {
        padded.push(last);
        padded_hours += last;
    }
    padded
}

/// D45: mixed-calendar depth-3 counterexample and end-to-end water
/// conservation.
///
/// ## Calendar
///
/// One 720 h monthly stage (0) then three 168 h weekly stages (1, 2, 3). The
/// `U -> J` arc declares `travel_time_hours = 360`. At the monthly anchor the
/// arrival window `[360, 1080)` overlaps four periods — `k_0 = 1/2`
/// (same-stage), `k_1 = k_2 = 7/30`, `k_3 = 1/30` — so `L = 3`, not the
/// closed-form ceiling `ceil(360/720) = 1`, which would drop `8/30` of the
/// release (the k-factor conservation contract). Four stages is
/// exactly deep enough for the monthly anchor's depth-3 delivery to land
/// fully within the horizon (target stage `0 + 3 = 3`, the last one), so this
/// case's release delivers in full with zero horizon drop — the depth-3
/// mechanics are directly observable rather than swallowed by the terminal
/// drop.
///
/// ## What each assertion pins
///
/// 1. `resolve_spread` at the monthly anchor reproduces the hand-derived
///    `stage_weights` and `stage_reach == 3` directly (a ceiling-form
///    regression would report 1).
/// 2. End-to-end conservation: summed over every stage, `U`'s released
///    volume (turbined + spilled) equals `J`'s received volume (turbined +
///    spilled — `J` has zero storage, so its own release equals whatever it
///    receives that stage, same-stage share plus any bucket maturity) plus
///    the horizon drop (whatever is still in transit, unconsumed, at the
///    terminal stage — a bucket slot there targets a stage past the
///    horizon).
/// 3. Global-max sizing with per-stage masking: the bucket block's global
///    depth (`state.n_buckets`) is the deepest per-anchor reach; the
///    documented per-stage cap (the "terminal credit deferred" contract:
///    `active.min(n_stages - 1 - stage)`) shrinks that reach stage by stage
///    down to zero at the terminal stage.
#[test]
fn d45_travel_time_mixed_calendar_conservation() {
    const K_TOL: f64 = 1e-9;
    const CONSERVATION_TOL: f64 = 1e-6;
    const M3S_TO_HM3: f64 = 3_600.0 / 1_000_000.0;
    const TRAVEL_TIME_HOURS: f64 = 360.0;
    const N_STAGES: usize = 4;

    let stage_hours = [720.0, 168.0, 168.0, 168.0];

    let monthly = resolve_spread(TRAVEL_TIME_HOURS, 0, &stage_hours, None);
    assert_eq!(
        monthly.stage_reach, 3,
        "D45: the monthly anchor must resolve to depth 3, not the closed-form \
         ceiling ceil(360/720) = 1 (which would drop 8/30 of the release)"
    );
    let expected_k = [0.5, 7.0 / 30.0, 7.0 / 30.0, 1.0 / 30.0];
    assert_eq!(
        monthly.stage_weights.len(),
        expected_k.len(),
        "D45: stage_weights must have 4 entries"
    );
    for (lag, (&actual, &expected)) in monthly
        .stage_weights
        .iter()
        .zip(expected_k.iter())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() < K_TOL,
            "D45: stage_weights[{lag}] = {actual}, expected {expected}"
        );
    }

    let case_dir = Path::new("../../examples/deterministic/d45-travel-time-mixed-calendar");
    let (setup, _system, result) = run_deterministic_with_setup(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D45: gap={:.2e}",
        result.final_gap
    );

    let state = setup.stage_state();
    assert_eq!(
        state.n_buckets, 3,
        "D45: the global bucket depth must be the deepest per-anchor reach (3)"
    );
    let padded = pad_calendar_for_resolution(&stage_hours, TRAVEL_TIME_HOURS);
    let own_depths: Vec<usize> = (0..N_STAGES)
        .map(|stage| resolve_spread(TRAVEL_TIME_HOURS, stage, &padded, None).stage_reach)
        .collect();
    let capped: Vec<usize> = own_depths
        .iter()
        .enumerate()
        .map(|(stage, &depth)| depth.min(N_STAGES - 1 - stage))
        .collect();
    assert_eq!(
        capped,
        vec![3, 2, 1, 0],
        "D45: per-stage active range must shrink toward the horizon end \
         (active.min(n_stages - 1 - stage)), got {own_depths:?} capped to {capped:?}"
    );
    assert_eq!(
        capped[0], state.n_buckets,
        "D45: stage 0 must reach the full global depth"
    );
    assert!(
        capped[N_STAGES - 1] < state.n_buckets,
        "D45: the terminal stage's active range must be strictly shorter than \
         the global depth (masked), got {}",
        capped[N_STAGES - 1]
    );

    let comm = StubComm;
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("D45: simulation workspace pool must build");
    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
    let _local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("D45: simulate must return Ok");
    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    assert_eq!(scenario_results.len(), 1, "D45: exactly one scenario");
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), N_STAGES, "D45: exactly four stages");

    let mut released_hm3 = 0.0_f64;
    let mut delivered_hm3 = 0.0_f64;
    for stage_result in &scenario.stages {
        let hours = stage_hours[stage_result.stage_id as usize];
        let u = hydro_block_row(&stage_result.hydros, 0, 0);
        let j = hydro_block_row(&stage_result.hydros, 1, 0);
        released_hm3 += (held(u.turbined_m3s) + held(u.spillage_m3s)) * M3S_TO_HM3 * hours;
        // J has zero storage, so its own release equals its total inflow that
        // stage: the same-stage k_0 share plus any bucket maturity (both
        // enter J's water-balance row; there is no separate output field for
        // the same-stage share alone).
        delivered_hm3 += (held(j.turbined_m3s) + held(j.spillage_m3s)) * M3S_TO_HM3 * hours;
    }

    let terminal_stage = scenario.stages.last().expect("D45: at least one stage");
    let terminal_transit_buckets: Vec<_> = terminal_stage
        .transit_buckets
        .iter()
        .filter(|b| b.hydro_id == 1)
        .collect();
    assert_eq!(
        terminal_transit_buckets.len(),
        3,
        "D45: J must carry all 3 globally-sized bucket lag slots even at the terminal stage"
    );
    let horizon_drop_hm3: f64 = terminal_transit_buckets
        .iter()
        .map(|b| b.in_transit_volume_hm3)
        .sum();

    let residual = released_hm3 - (delivered_hm3 + horizon_drop_hm3);
    assert!(
        residual.abs() < CONSERVATION_TOL,
        "D45: conservation violated: released={released_hm3}, delivered={delivered_hm3}, \
         horizon_drop={horizon_drop_hm3}, residual={residual}"
    );
}

/// D46: chronological block-resolved attribution. Cascade `U -> J`,
/// `travel_time_hours = 250` on `U`'s arc; stage 0 is 720 h resolved into 3
/// chronological blocks of 240 h each, stage 1 a single 720 h receiving
/// stage. The block-table / K=1-parity / state-dimension pins live in
/// [`chronological_attribution`]; this proves the same cascade also trains
/// and converges as a real file-based case.
#[test]
fn d46_travel_time_chronological_converges() {
    let case_dir = Path::new("../../examples/deterministic/d46-travel-time-chronological");
    let result = run_deterministic(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D46: gap={:.2e}",
        result.final_gap
    );
}

/// D47: confluence aggregation. Two upstreams `U1`
/// (`travel_time_hours = 360`) and `U2` (`travel_time_hours = 1080`) both feed
/// downstream `J` (run-of-river), 3 uniform 720 h stages, parallel mode.
///
/// ## Hand-derived per-arc schedules
///
/// `U1`'s arrival window `[360, 1080)` over 720 h stages gives `k = [1/2, 1/2]`
/// (depth 1): half same-stage, half maturing one stage later. `U2`'s window
/// `[1080, 1800)` gives `k = [0, 1/2, 1/2]` (depth 2): nothing same-stage, half
/// maturing one stage later, half two stages later. `L_j = max(1, 2) = 2`, so
/// `J`'s bucket block must aggregate BOTH arcs into ONE depth-2 block, not one
/// block per arc (a per-arc block would give `n_buckets = 1 + 2 = 3`).
///
/// Releasing everything at stage 0 (weakly optimal — deferring any release
/// risks losing its own deepest share past the horizon, same argument as the
/// two-hydro case) puts every arc's full 100 hm3 through its own `k`-schedule:
/// `J` receives `U1`'s 50 hm3 same-stage share at stage 0; `U1`'s 50 hm3
/// lag-1 share AND `U2`'s 50 hm3 lag-1 share both mature at stage 1 (100 hm3
/// total — the confluence sum); `U2`'s 50 hm3 lag-2 share matures at stage 2.
/// A single-term transition (`Σ_i k_{d,i} D_i^{t−d}`) would mis-time `U2`'s
/// deeper mass instead of this schedule.
#[test]
fn d47_travel_time_confluence_aggregation() {
    const TOL: f64 = 1e-6;
    const M3S_TO_HM3: f64 = 3_600.0 / 1_000_000.0;
    const HOURS_PER_STAGE: f64 = 720.0;

    let stage_hours = [720.0, 720.0, 720.0];

    let u1 = resolve_spread(360.0, 0, &stage_hours, None);
    assert_eq!(u1.stage_reach, 1, "U1: depth must be 1");
    for (lag, (&actual, &expected)) in u1.stage_weights.iter().zip([0.5, 0.5].iter()).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-9,
            "U1: stage_weights[{lag}] = {actual}, expected {expected}"
        );
    }

    let u2 = resolve_spread(1080.0, 0, &stage_hours, None);
    assert_eq!(
        u2.stage_reach, 2,
        "U2: depth must be 2 (arrives at lags 1 and 2)"
    );
    for (lag, (&actual, &expected)) in u2
        .stage_weights
        .iter()
        .zip([0.0, 0.5, 0.5].iter())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() < 1e-9,
            "U2: stage_weights[{lag}] = {actual}, expected {expected}"
        );
    }

    let case_dir = Path::new("../../examples/deterministic/d47-travel-time-confluence");
    let (setup, system, result) = run_deterministic_with_setup(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D47: gap={:.2e}",
        result.final_gap
    );

    let state = setup.stage_state();
    assert_eq!(
        state.n_buckets, 2,
        "D47: n_buckets must be 2 (one merged block of depth max(1,2)); a \
         one-block-per-arc regression would give 1 + 2 = 3"
    );
    let j_canonical_idx = system
        .hydros()
        .iter()
        .position(|h| h.id == EntityId::from(2))
        .expect("D47: J (hydro id 2) must exist in the canonical hydro order");
    assert_eq!(
        state.transit_bucket_column_order,
        vec![
            (HydroSys::new(j_canonical_idx), 1),
            (HydroSys::new(j_canonical_idx), 2)
        ],
        "D47: both bucket slots must belong to J's single block (same plant \
         index, lags 1 and 2), never a separate block per upstream arc"
    );

    let comm = StubComm;
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("D47: simulation workspace pool must build");
    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
    let _local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("D47: simulate must return Ok");
    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    assert_eq!(scenario_results.len(), 1, "D47: exactly one scenario");
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), 3, "D47: exactly three stages");

    let expected_arrivals_hm3 = [50.0, 100.0, 50.0];
    let mut released_hm3 = 0.0_f64;
    let mut delivered_hm3 = 0.0_f64;
    for stage_result in &scenario.stages {
        let stage_id = stage_result.stage_id as usize;
        let u1_hydro = hydro_block_row(&stage_result.hydros, 0, 0);
        let u2_hydro = hydro_block_row(&stage_result.hydros, 1, 0);
        let j_hydro = hydro_block_row(&stage_result.hydros, 2, 0);

        released_hm3 += (held(u1_hydro.turbined_m3s) + held(u1_hydro.spillage_m3s))
            * M3S_TO_HM3
            * HOURS_PER_STAGE;
        released_hm3 += (held(u2_hydro.turbined_m3s) + held(u2_hydro.spillage_m3s))
            * M3S_TO_HM3
            * HOURS_PER_STAGE;

        // J has zero storage, so its own release equals its total arrival that
        // stage: the summed same-stage shares plus the summed bucket maturities
        // from BOTH arcs (there is no separate output field splitting them).
        let j_arrival_hm3 = (held(j_hydro.turbined_m3s) + held(j_hydro.spillage_m3s))
            * M3S_TO_HM3
            * HOURS_PER_STAGE;
        delivered_hm3 += j_arrival_hm3;
        assert!(
            (j_arrival_hm3 - expected_arrivals_hm3[stage_id]).abs() < TOL,
            "D47: stage {stage_id} arrival at J must be {} hm3 (the confluence \
             sum of both arcs' hand-derived shares), got {j_arrival_hm3}",
            expected_arrivals_hm3[stage_id]
        );
    }

    let terminal_stage = scenario.stages.last().expect("D47: at least one stage");
    let horizon_drop_hm3: f64 = terminal_stage
        .transit_buckets
        .iter()
        .filter(|b| b.hydro_id == 2)
        .map(|b| b.in_transit_volume_hm3)
        .sum();
    let residual = released_hm3 - (delivered_hm3 + horizon_drop_hm3);
    assert!(
        residual.abs() < TOL,
        "D47: conservation violated over both arcs: released={released_hm3}, \
         delivered={delivered_hm3}, horizon_drop={horizon_drop_hm3}, residual={residual}"
    );
}

/// D48: a non-zero windowed IC-defluence seed drives the stage-0/1 in-transit
/// buckets and measurably lowers the training cost — the coverage capstone for
/// the windowed-seed derivation.
///
/// ## System
///
/// Cascade `U -> J`, 3 weekly (168 h) stages, one block, parallel mode. `U`
/// (id 0) declares `travel_time_hours = 336` on its arc to `J` (id 1,
/// run-of-river). BOTH hydros carry zero reservoir capacity and zero natural
/// inflow, so `U` releases nothing in-study: the ONLY water in the system is
/// the pre-study defluence already in transit, seeded into `J`'s stage-0
/// buckets from `U`'s `past_defluences`. Both carry toy productivity 1 MWh/hm3
/// (`productivity = 0.0036 = M3S_TO_HM3`, so a turbined hm3 generates 1 MWh
/// regardless of stage length). One thermal at 10 $/MWh serves 200 MWh/stage.
///
/// ## Windowed seed derivation (window -> k -> volume -> cost)
///
/// `U`'s single `past_defluences` window `[2023-12-18, 2024-01-01) = [start_0 -
/// 336h, start_0)` at 100 m3/s covers exactly the arc's in-transit span
/// `[start_0 - t_v, start_0)` (so it passes the io coverage gate). The seed
/// (`build_initial_transit_bucket_state`) unrolls it through
/// `StageCalendar::hour_window_shares`:
///   - `e_off = start_0 - end_date = 0`, `width = end_date - start_date = 336`.
///   - `hour_window_shares` sets `window_start = t_v - e_off - width = 0` and overlaps
///     `[0, 336)` against the weekly stage clock `[168, 168, 168]` -> `[168,
///     168]` -> `k = [1/2, 1/2]`.
///   - `volume = width * M3S_TO_HM3 * value = 336 * 0.0036 * 100 = 120.96 hm3`.
///   - `seed = k * volume = [60.48, 60.48]` hm3. Bucket lag 1 (`b_1^in`)
///     delivers 60.48 hm3 at stage 0; lag 2 shifts to lag 1 across the stage-0
///     ring and delivers 60.48 hm3 at stage 1. Both land inside the horizon
///     (stage 2 is terminal, receives nothing), so no share is dropped.
///
/// ## Hand-derived optimum
///
/// `J` turbines each maturing arrival (1 hm3 -> 1 MWh), displacing thermal:
///   - Stage 0: J 60.48 MWh -> thermal 200 - 60.48 = 139.52 MWh -> 1395.20 $.
///   - Stage 1: J 60.48 MWh -> thermal 139.52 MWh -> 1395.20 $.
///   - Stage 2: no arrival -> thermal 200 MWh -> 2000.00 $.
///   - Total = **4790.40 $**.
///
/// ## Zero-seed contrast (the non-zero seed is load-bearing)
///
/// With the window value set to 0.0 the seed is all-zero, no water reaches J,
/// and every stage is full thermal: `3 * 200 * 10 = 6000.00 $ != 4790.40`. The
/// two costs differ by exactly the delivered energy valued at the thermal price
/// (`120.96 MWh * 10 $/MWh = 1209.60 $`), so the `final_lb == 4790.40`
/// assertion fails the instant the seed is dropped or mis-derived — this is the
/// computed-two-ways check that keeps the case from being a zero-seed tautology.
#[test]
fn d48_travel_time_ic_seed_windowed_defluence_cost() {
    const HOURS_PER_STAGE: f64 = 168.0;
    const M3S_TO_HM3: f64 = 3_600.0 / 1_000_000.0;
    const T_V: f64 = 336.0;
    const WINDOW_WIDTH: f64 = 336.0;
    const VALUE_M3S: f64 = 100.0;
    const DEMAND_MWH: f64 = 200.0;
    const THERMAL_COST: f64 = 10.0;
    const N_STAGES: usize = 3;
    const TOL: f64 = 1e-6;

    // window -> k: recompute the IC-anchor split through the same overlap
    // primitive the seed uses, so the derivation is machine-checked, not a
    // hand-copied constant. e_off = 0 (the window ends at start_0), so
    // window_start = t_v - e_off - width = 0.
    let e_off = 0.0_f64;
    let window_start = T_V - e_off - WINDOW_WIDTH;
    let overlaps =
        novomodelo_core::window_period_overlaps(window_start, WINDOW_WIDTH, &[168.0, 168.0, 168.0]);
    let k: Vec<f64> = overlaps.iter().map(|o| o / WINDOW_WIDTH).collect();
    assert_eq!(
        k.len(),
        2,
        "D48: the window must split across two study stages"
    );
    for (lag, &kd) in k.iter().enumerate() {
        assert!(
            (kd - 0.5).abs() < TOL,
            "D48: k[{lag}] must be 1/2 (even split over two 168 h weeks), got {kd}"
        );
    }

    // window -> volume -> seed.
    let volume_hm3 = WINDOW_WIDTH * M3S_TO_HM3 * VALUE_M3S;
    assert!(
        (volume_hm3 - 120.96).abs() < TOL,
        "D48: volume={volume_hm3}"
    );
    let seed_hm3: Vec<f64> = k.iter().map(|kd| kd * volume_hm3).collect(); // [60.48, 60.48]

    // seed -> delivered MWh -> cost (1 hm3 turbined at J -> 1 MWh; the seed
    // delivers seed[d] hm3 at study stage d, and nothing at the terminal stage).
    let mut delivered_mwh = vec![0.0_f64; N_STAGES];
    delivered_mwh[0] = seed_hm3[0];
    delivered_mwh[1] = seed_hm3[1];
    let mut expected_lb = 0.0_f64;
    for &delivered in &delivered_mwh {
        expected_lb += (DEMAND_MWH - delivered) * THERMAL_COST;
    }
    assert!(
        (expected_lb - 4790.4).abs() < TOL,
        "D48: hand-derived optimum must be 4790.40, got {expected_lb}"
    );

    // Zero-seed contrast (computed two ways): the all-thermal baseline minus the
    // seed savings must equal the seeded optimum, and the two must differ.
    let expected_zero_seed_lb = (N_STAGES as f64) * DEMAND_MWH * THERMAL_COST; // 6000.0
    let seed_savings = (seed_hm3[0] + seed_hm3[1]) * THERMAL_COST; // 1209.6
    assert!(
        (expected_zero_seed_lb - seed_savings - expected_lb).abs() < TOL,
        "D48: seeded optimum must be the all-thermal baseline less the delivered \
         energy's thermal value: {expected_zero_seed_lb} - {seed_savings} != {expected_lb}"
    );
    assert!(
        (expected_zero_seed_lb - expected_lb).abs() > 1.0,
        "D48: the non-zero seed must MOVE the cost (load-bearing, not a tautology): \
         zero-seed {expected_zero_seed_lb} vs seeded {expected_lb}"
    );

    let case_dir = Path::new("../../examples/deterministic/d48-travel-time-ic-seed");
    let (setup, system, result) = run_deterministic_with_setup(case_dir);

    assert!(
        result.final_gap.abs() < 1e-6,
        "D48: gap={:.2e}",
        result.final_gap
    );
    assert_cost(result.final_lb, expected_lb, TOL, "D48");

    let state = setup.stage_state();
    assert_eq!(
        state.n_buckets, 2,
        "D48: exactly two bucket dimensions (single arc, IC-anchor depth 2)"
    );
    let j_canonical_idx = system
        .hydros()
        .iter()
        .position(|h| h.id == EntityId::from(1))
        .expect("D48: J (hydro id 1) must exist in the canonical hydro order");
    assert_eq!(
        state.transit_bucket_column_order,
        vec![
            (HydroSys::new(j_canonical_idx), 1),
            (HydroSys::new(j_canonical_idx), 2)
        ],
        "D48: both bucket slots must belong to J's single block, lags 1 and 2"
    );

    // End-to-end delivery split: simulate the trained policy and pin the seeded
    // arrivals, the per-stage thermal split, and seed conservation.
    let comm = StubComm;
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("D48: simulation workspace pool must build");
    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
    let _local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("D48: simulate must return Ok");
    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    assert_eq!(scenario_results.len(), 1, "D48: exactly one scenario");
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), N_STAGES, "D48: exactly three stages");

    let j_id = 1;
    let expected_arrivals_hm3 = [seed_hm3[0], seed_hm3[1], 0.0]; // [60.48, 60.48, 0.0]
    let expected_thermal_mwh = [
        DEMAND_MWH - delivered_mwh[0],
        DEMAND_MWH - delivered_mwh[1],
        DEMAND_MWH - delivered_mwh[2],
    ]; // [139.52, 139.52, 200.0]

    let mut delivered_hm3 = 0.0_f64;
    for stage_result in &scenario.stages {
        let stage_id = stage_result.stage_id as usize;

        // The seed's maturing arrival at J this stage (lag-1 bucket b_1^in).
        let j_arrival_hm3 = stage_result
            .transit_buckets
            .iter()
            .find(|b| b.hydro_id == j_id && b.lag == 1)
            .map_or(0.0, |b| b.delayed_arrival_hm3);
        delivered_hm3 += j_arrival_hm3;
        assert!(
            (j_arrival_hm3 - expected_arrivals_hm3[stage_id]).abs() < TOL,
            "D48: stage {stage_id} seeded arrival at J must be {} hm3, got {j_arrival_hm3}",
            expected_arrivals_hm3[stage_id]
        );

        // J turbines every hm3 it receives (zero storage), and 1 hm3 -> 1 MWh,
        // so its generation MUST equal the arrival — the water actually offsets
        // thermal, not merely arrives on paper.
        let j_hydro = hydro_block_row(&stage_result.hydros, j_id, 0);
        let j_turbined_hm3 = held(j_hydro.turbined_m3s) * M3S_TO_HM3 * HOURS_PER_STAGE;
        assert!(
            (j_turbined_hm3 - expected_arrivals_hm3[stage_id]).abs() < TOL,
            "D48: stage {stage_id} J must turbine the {} hm3 it receives, got {j_turbined_hm3}",
            expected_arrivals_hm3[stage_id]
        );

        let thermal_mwh = held(
            thermal_block_rows(&stage_result.thermals, 0)
                .next()
                .unwrap_or_else(|| panic!("D48: T0 missing from stage {stage_id}"))
                .generation_mw,
        ) * HOURS_PER_STAGE;
        assert!(
            (thermal_mwh - expected_thermal_mwh[stage_id]).abs() < TOL,
            "D48: stage {stage_id} thermal must be {} MWh, got {thermal_mwh}",
            expected_thermal_mwh[stage_id]
        );
    }

    // Seed conservation: the entire seeded volume is delivered within the
    // horizon (U releases nothing in-study), leaving no residual in transit at
    // the terminal stage.
    let horizon_drop_hm3: f64 = scenario
        .stages
        .last()
        .expect("D48: at least one stage")
        .transit_buckets
        .iter()
        .filter(|b| b.hydro_id == j_id)
        .map(|b| b.in_transit_volume_hm3)
        .sum();
    let residual = volume_hm3 - (delivered_hm3 + horizon_drop_hm3);
    assert!(
        residual.abs() < TOL,
        "D48: seed conservation violated: seeded={volume_hm3}, delivered={delivered_hm3}, \
         horizon_drop={horizon_drop_hm3}, residual={residual}"
    );
}

/// D49: arrival-frame chronological delivery density. Cascade `U -> J`,
/// `travel_time_hours = 200` on `U`'s arc. Stages 0 and 1 are single 168 h
/// weekly PARALLEL senders; stage 2 is a monthly 720 h CHRONOLOGICAL arrival
/// stage split into blocks `[20, 100, 600]`. This is the first deterministic
/// case whose maturing bucket delivers into a chronological stage at a non-zero
/// index — the branch that resolves the delivery density in the arrival stage's
/// own frame rather than collapsing to the same-stage (first-stage) uniform
/// fallback, and rather than the parallel single-row arrival every prior water
/// case used.
///
/// ## What is exercised
///
/// Two PARALLEL source stages both mature into the ONE chronological arrival
/// stage: source stage 1 at lag 1 and source stage 0 at lag 2 — a genuine
/// multi-lag blend (`>= 2` contributing source lags), and the
/// parallel-sender -> chronological-arrival cell that used to resolve to a
/// duration-uniform density.
///
/// ## Hand-derived delivery density (`arrival_density`)
///
/// The delivered per-block split is the fixed, release-independent blend
/// `arrival_density_b = (sum_d source_weight_d * source_density_{d,b})
/// / (sum_d source_weight_d)`, with `source_weight_d` the stage-clock weight of
/// source stage `A - d` (from `resolve_spread`) and `source_density_d` that
/// source's lag-`d` delivery density resolved against the arrival stage's OWN
/// blocks `[20, 100, 600]`:
///
/// - source stage 1, lag 1: `source_weight = 1`,
///   `source_density = [0, 88/168, 80/168]`;
/// - source stage 0, lag 2: `source_weight = 32/168`,
///   `source_density = [20/32, 12/32, 0]`.
///
/// Total source weight `1 + 32/168 = 200/168`; the blend is `[0.1, 0.5, 0.4]`,
/// which conserves to 1. This test recomputes both parts from the public
/// resolvers (`resolve_spread` for the weights, `window_period_overlaps` for
/// each source density) and cross-checks the closed-form `[0.1, 0.5, 0.4]`, so
/// the expected split pins the setup precompute, never the solver output.
///
/// ## What the LP delivers
///
/// `U` starts with 100 hm3 of storage and zero natural inflow; draining it
/// within the horizon pushes water into transit that matures at stage 2. Any
/// stage-2 release from `U` would arrive same-stage (contaminating the split),
/// so releasing early is strictly better (it double-generates — once at `U`,
/// once at `J` inside the horizon) and `U` empties by stage 1, leaving nothing
/// to release at stage 2. `J` is run-of-river (zero storage), so its per-block
/// output equals its per-block arrival, which — since the same-stage release is
/// zero — is exactly `arrival_density_b` times the maturing bucket. The split
/// is a fixed LP coefficient, so it holds regardless of how much water matures,
/// making this backend-agnostic across HiGHS and CLP.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d49_travel_time_chronological_arrival_density() {
    const T_V: f64 = 200.0;
    const M3S_TO_HM3: f64 = 3_600.0 / 1_000_000.0;
    const N_STAGES: usize = 3;
    const ARRIVAL_STAGE_IDX: usize = 2;
    // Exact-rational precompute cross-check vs the closed-form blend.
    const DERIV_TOL: f64 = 1e-9;
    // Delivered split vs the precompute (an LP solve stands between them).
    const SPLIT_TOL: f64 = 1e-6;

    let stage_hours = [168.0, 168.0, 720.0];
    let arrival_blocks = [20.0, 100.0, 600.0];

    // Stage-clock weights (the source weights) via the public spread resolver.
    // Two source stages reach the chronological arrival stage: stage 1 at lag 1
    // and stage 0 at lag 2 — a multi-lag blend.
    let padded = pad_calendar_for_resolution(&stage_hours, T_V);
    let stage_weights_0 = resolve_spread(T_V, 0, &padded, None).stage_weights;
    let stage_weights_1 = resolve_spread(T_V, 1, &padded, None).stage_weights;
    let source_weight_lag1 = stage_weights_1[1];
    let source_weight_lag2 = stage_weights_0[2];
    assert!(
        source_weight_lag1 > 0.0 && source_weight_lag2 > 0.0,
        "D49: the blend must have >= 2 contributing source lags (lag-1 weight \
         {source_weight_lag1}, lag-2 weight {source_weight_lag2})"
    );

    // Lag-`lag` delivery density of `source_stage` resolved against the arrival
    // stage's OWN blocks — the arrival-frame counterpart of `resolve_spread`,
    // recomputed here from `window_period_overlaps` exactly as the setup
    // precompute does, so nothing is read from the solver.
    let arrival_frame_density = |source_stage: usize, lag: usize| -> Vec<f64> {
        let h_source = stage_hours[source_stage];
        let window_start = T_V;
        let window_end = T_V + h_source;
        let arrival_start: f64 = stage_hours[source_stage..source_stage + lag].iter().sum();
        let arrival_end = arrival_start + arrival_blocks.iter().sum::<f64>();
        let overlap_start = window_start.max(arrival_start);
        let overlap_end = window_end.min(arrival_end);
        let width = overlap_end - overlap_start;
        assert!(
            width > 0.0,
            "D49: source stage {source_stage} lag {lag} must reach the arrival stage"
        );
        let local_start = overlap_start - arrival_start;
        let mut row: Vec<f64> =
            novomodelo_core::window_period_overlaps(local_start, width, &arrival_blocks)
                .iter()
                .map(|overlap| overlap / width)
                .collect();
        row.resize(arrival_blocks.len(), 0.0);
        row
    };
    let source_density_lag1 = arrival_frame_density(1, 1);
    let source_density_lag2 = arrival_frame_density(0, 2);

    let total_source_weight = source_weight_lag1 + source_weight_lag2;
    let expected_density: Vec<f64> = (0..arrival_blocks.len())
        .map(|b| {
            (source_weight_lag1 * source_density_lag1[b]
                + source_weight_lag2 * source_density_lag2[b])
                / total_source_weight
        })
        .collect();

    // Closed-form cross-check: the hand-derived blend is [0.1, 0.5, 0.4],
    // conserving to 1.
    let closed_form = [0.1, 0.5, 0.4];
    for (b, (&got, &want)) in expected_density.iter().zip(&closed_form).enumerate() {
        assert!(
            (got - want).abs() < DERIV_TOL,
            "D49: hand-derived arrival_density[{b}] = {got}, closed-form {want}"
        );
    }
    let derived_sum: f64 = expected_density.iter().sum();
    assert!(
        (derived_sum - 1.0).abs() < DERIV_TOL,
        "D49: hand-derived arrival_density must conserve to 1.0, got {derived_sum}"
    );

    let case_dir = Path::new("../../examples/deterministic/d49-travel-time-chronological-arrival");
    let (setup, system, result) = run_deterministic_with_setup(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D49: gap={:.2e}",
        result.final_gap
    );

    // The arrival stage must be chronological at a non-zero index (the branch
    // under test); its senders must be parallel (the parallel-sender cell).
    let study_stages: Vec<_> = system.stages().iter().filter(|s| s.id >= 0).collect();
    assert_eq!(
        study_stages.len(),
        N_STAGES,
        "D49: exactly three study stages"
    );
    // ARRIVAL_STAGE_IDX == 2 > 0: a non-first, chronological arrival stage is the
    // only construction that drives the arrival-frame branch rather than the
    // uniform first-stage fallback.
    assert_eq!(
        study_stages[ARRIVAL_STAGE_IDX].block_mode,
        BlockMode::Chronological,
        "D49: the arrival stage must be chronological to drive the arrival-frame branch"
    );
    assert_eq!(
        study_stages[0].block_mode,
        BlockMode::Parallel,
        "D49: source stage 0 must be parallel"
    );
    assert_eq!(
        study_stages[1].block_mode,
        BlockMode::Parallel,
        "D49: source stage 1 must be parallel"
    );

    let comm = StubComm;
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("D49: simulation workspace pool must build");
    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
    let _local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("D49: simulate must return Ok");
    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    assert_eq!(scenario_results.len(), 1, "D49: exactly one scenario");
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), N_STAGES, "D49: exactly three stages");

    let arrival_stage = scenario
        .stages
        .iter()
        .find(|s| s.stage_id as usize == ARRIVAL_STAGE_IDX)
        .expect("D49: the arrival stage must be simulated");

    // U must release nothing same-stage at the arrival stage: only then is J's
    // per-block arrival purely the maturing bucket, so the split reads the
    // arrival density and not a fresh same-stage deposit.
    let u_release_hm3: f64 = hydro_block_rows(&arrival_stage.hydros, 0)
        .map(|h| {
            let b = h
                .block_id
                .expect("D49: chronological records carry a block id") as usize;
            (held(h.turbined_m3s) + held(h.spillage_m3s)) * M3S_TO_HM3 * arrival_blocks[b]
        })
        .sum();
    assert!(
        u_release_hm3.abs() < SPLIT_TOL,
        "D49: U must release nothing at the arrival stage so the per-block split \
         reads the maturing bucket alone, got {u_release_hm3} hm3"
    );

    // J is run-of-river, so its per-block output (turbined + spilled) equals its
    // per-block arrival — here the maturing bucket split by arrival_density.
    let mut delivered_by_block = [0.0_f64; 3];
    for h in hydro_block_rows(&arrival_stage.hydros, 1) {
        let b = h
            .block_id
            .expect("D49: chronological records carry a block id") as usize;
        delivered_by_block[b] +=
            (held(h.turbined_m3s) + held(h.spillage_m3s)) * M3S_TO_HM3 * arrival_blocks[b];
    }
    let delivered_total: f64 = delivered_by_block.iter().sum();
    assert!(
        delivered_total > 1.0,
        "D49: the maturing bucket must deliver a positive volume at the arrival \
         stage (else the split is unobservable), got {delivered_total} hm3"
    );

    // Cross-check the total against the reported incoming lag-1 bucket.
    let reported_arrival_hm3 = arrival_stage
        .transit_buckets
        .iter()
        .find(|b| b.hydro_id == 1 && b.lag == 1)
        .map_or(0.0, |b| b.delayed_arrival_hm3);
    assert!(
        (delivered_total - reported_arrival_hm3).abs() < SPLIT_TOL,
        "D49: J's summed per-block release ({delivered_total}) must equal the \
         reported maturing arrival ({reported_arrival_hm3})"
    );

    // The delivered per-block split must equal the hand-derived arrival density.
    let mut delivered_split_sum = 0.0_f64;
    for (b, (&delivered, &want)) in delivered_by_block.iter().zip(&expected_density).enumerate() {
        let split = delivered / delivered_total;
        delivered_split_sum += split;
        assert!(
            (split - want).abs() < SPLIT_TOL,
            "D49: delivered arrival split[{b}] = {split}, hand-derived arrival_density {want}"
        );
    }
    assert!(
        (delivered_split_sum - 1.0).abs() < SPLIT_TOL,
        "D49: the delivered arrival split must conserve to 1.0, got {delivered_split_sum}"
    );

    // The parallel-sender -> chronological-arrival cell must deliver the
    // arrival-frame blend, NOT the duration-weighted uniform density the old
    // sender-frame lookup collapsed a parallel sender to.
    let arrival_total: f64 = arrival_blocks.iter().sum();
    let duration_uniform: Vec<f64> = arrival_blocks.iter().map(|&h| h / arrival_total).collect();
    let split_vs_uniform: f64 = delivered_by_block
        .iter()
        .zip(&duration_uniform)
        .map(|(&delivered, &uniform)| (delivered / delivered_total - uniform).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        split_vs_uniform > 1e-3,
        "D49: the delivered split must be the arrival-frame blend, not the \
         duration-weighted uniform density {duration_uniform:?} (max deviation \
         {split_vs_uniform})"
    );
}

/// D50: a PLAIN tributary into a bucketed chronological confluence must not
/// perturb the maturing bucket's arrival-density split. Confluence `J` (id 2)
/// is fed by TWO upstreams: `U` (id 1) carries `travel_time_hours = 200` (a
/// declared travel-time arc, so `J` holds a maturing transit bucket) and `V`
/// (id 0) is a plain tributary with no `travel_time_hours` (a same-stage arc,
/// no maturing bucket). `V` sorts before `U` in the id-ordered cascade upstream
/// list, so the arrival-density resolver visits the plain tributary first.
///
/// `novomodelo-io`'s `check_chronological_confluence_heterogeneous_travel_time`
/// counts travel-time arcs only, so one travel-time arc plus one plain tributary
/// is `< 2` and passes config validation — the resolver is the only guard, and
/// it must skip `V` (which has no `arc_arrival_density` entry) rather than fold
/// its duration-uniform density into the confluence. The pre-fix resolver
/// derived a uniform density for the plain tributary and then compared it to
/// `U`'s non-uniform arrival density: a false heterogeneous-confluence panic in
/// debug/test, a silent wrong (uniform) split in release. Because `V` sorts
/// first, the pre-fix release path would seed the split with the uniform density
/// and keep it, so the delivered-split assertion below catches the release-mode
/// regression too.
///
/// Same calendar and arc as D49 (`T_V = 200`, senders `[168, 168]` parallel,
/// arrival stage `[20, 100, 600]` chronological), so the hand-derived
/// `arrival_density` is the same `[0.1, 0.5, 0.4]` blend, recomputed here from
/// the public resolvers. `V` carries zero water (zero storage, zero inflow, zero
/// turbine/generation capacity), so `J`'s stage-2 arrival is the maturing bucket
/// alone and its per-block split reads `U`'s arrival density. The split is a
/// fixed LP coefficient, so the assertion is backend-agnostic across HiGHS and
/// CLP.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d50_travel_time_plain_tributary_confluence_arrival_density() {
    const T_V: f64 = 200.0;
    const M3S_TO_HM3: f64 = 3_600.0 / 1_000_000.0;
    const N_STAGES: usize = 3;
    const ARRIVAL_STAGE_IDX: usize = 2;
    const DERIV_TOL: f64 = 1e-9;
    const SPLIT_TOL: f64 = 1e-6;
    // Entity ids: V is the plain tributary, U the travel-time arc, J the
    // bucketed confluence downstream.
    const V_ID: i32 = 0;
    const U_ID: i32 = 1;
    const J_ID: i32 = 2;

    let stage_hours = [168.0, 168.0, 720.0];
    let arrival_blocks = [20.0, 100.0, 600.0];

    // Hand-derived arrival_density = [0.1, 0.5, 0.4] (identical to D49: same arc,
    // same calendar), recomputed from the public resolvers so nothing is read
    // from the solver.
    let padded = pad_calendar_for_resolution(&stage_hours, T_V);
    let stage_weights_0 = resolve_spread(T_V, 0, &padded, None).stage_weights;
    let stage_weights_1 = resolve_spread(T_V, 1, &padded, None).stage_weights;
    let source_weight_lag1 = stage_weights_1[1];
    let source_weight_lag2 = stage_weights_0[2];
    assert!(
        source_weight_lag1 > 0.0 && source_weight_lag2 > 0.0,
        "D50: the blend must have >= 2 contributing source lags (lag-1 weight \
         {source_weight_lag1}, lag-2 weight {source_weight_lag2})"
    );

    let arrival_frame_density = |source_stage: usize, lag: usize| -> Vec<f64> {
        let h_source = stage_hours[source_stage];
        let window_start = T_V;
        let window_end = T_V + h_source;
        let arrival_start: f64 = stage_hours[source_stage..source_stage + lag].iter().sum();
        let arrival_end = arrival_start + arrival_blocks.iter().sum::<f64>();
        let overlap_start = window_start.max(arrival_start);
        let overlap_end = window_end.min(arrival_end);
        let width = overlap_end - overlap_start;
        assert!(
            width > 0.0,
            "D50: source stage {source_stage} lag {lag} must reach the arrival stage"
        );
        let local_start = overlap_start - arrival_start;
        let mut row: Vec<f64> =
            novomodelo_core::window_period_overlaps(local_start, width, &arrival_blocks)
                .iter()
                .map(|overlap| overlap / width)
                .collect();
        row.resize(arrival_blocks.len(), 0.0);
        row
    };
    let source_density_lag1 = arrival_frame_density(1, 1);
    let source_density_lag2 = arrival_frame_density(0, 2);

    let total_source_weight = source_weight_lag1 + source_weight_lag2;
    let expected_density: Vec<f64> = (0..arrival_blocks.len())
        .map(|b| {
            (source_weight_lag1 * source_density_lag1[b]
                + source_weight_lag2 * source_density_lag2[b])
                / total_source_weight
        })
        .collect();

    let closed_form = [0.1, 0.5, 0.4];
    for (b, (&got, &want)) in expected_density.iter().zip(&closed_form).enumerate() {
        assert!(
            (got - want).abs() < DERIV_TOL,
            "D50: hand-derived arrival_density[{b}] = {got}, closed-form {want}"
        );
    }
    let derived_sum: f64 = expected_density.iter().sum();
    assert!(
        (derived_sum - 1.0).abs() < DERIV_TOL,
        "D50: hand-derived arrival_density must conserve to 1.0, got {derived_sum}"
    );

    let case_dir =
        Path::new("../../examples/deterministic/d50-travel-time-plain-tributary-confluence");
    let (setup, system, result) = run_deterministic_with_setup(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D50: gap={:.2e}",
        result.final_gap
    );

    // The triggering topology: J is fed by V (plain, id 0) then U (travel-time,
    // id 1) in id-order, and only U carries a travel-time arc. This is exactly
    // the confluence the pre-fix resolver mishandled.
    let upstream_of_j = system.cascade().upstream(novomodelo_core::EntityId(J_ID));
    assert_eq!(
        upstream_of_j,
        &[
            novomodelo_core::EntityId(V_ID),
            novomodelo_core::EntityId(U_ID)
        ],
        "D50: J must be fed by V (id 0, plain) then U (id 1, travel-time)"
    );
    let travel_time_of = |id: i32| {
        system
            .hydros()
            .iter()
            .find(|h| h.id == novomodelo_core::EntityId(id))
            .unwrap_or_else(|| panic!("D50: hydro {id} must be present"))
            .travel_time_hours
    };
    assert!(
        travel_time_of(V_ID).is_none(),
        "D50: V (id 0) must be a plain tributary with no travel_time_hours"
    );
    assert_eq!(
        travel_time_of(U_ID),
        Some(T_V),
        "D50: U (id 1) must carry the declared travel-time arc"
    );

    let study_stages: Vec<_> = system.stages().iter().filter(|s| s.id >= 0).collect();
    assert_eq!(
        study_stages.len(),
        N_STAGES,
        "D50: exactly three study stages"
    );
    assert_eq!(
        study_stages[ARRIVAL_STAGE_IDX].block_mode,
        BlockMode::Chronological,
        "D50: the arrival stage must be chronological to drive the arrival-frame branch"
    );
    assert_eq!(
        study_stages[0].block_mode,
        BlockMode::Parallel,
        "D50: source stage 0 must be parallel"
    );
    assert_eq!(
        study_stages[1].block_mode,
        BlockMode::Parallel,
        "D50: source stage 1 must be parallel"
    );

    let comm = StubComm;
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("D50: simulation workspace pool must build");
    let io_capacity = setup.simulation_config.io_channel_capacity;
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
    let _local_costs = setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            result.frozen_templates.as_deref(),
            &result.basis_cache,
        )
        .expect("D50: simulate must return Ok");
    drop(result_tx);
    let scenario_results = drain_handle.join().expect("drain thread must not panic");

    assert_eq!(scenario_results.len(), 1, "D50: exactly one scenario");
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), N_STAGES, "D50: exactly three stages");

    let arrival_stage = scenario
        .stages
        .iter()
        .find(|s| s.stage_id as usize == ARRIVAL_STAGE_IDX)
        .expect("D50: the arrival stage must be simulated");

    // The plain tributary V carries zero water, so it releases nothing at the
    // arrival stage — its presence in the confluence is purely topological and
    // must not add a same-stage deposit onto J's arrival split.
    let v_release_hm3: f64 = hydro_block_rows(&arrival_stage.hydros, V_ID)
        .map(|h| {
            let b = h
                .block_id
                .expect("D50: chronological records carry a block id") as usize;
            (held(h.turbined_m3s) + held(h.spillage_m3s)) * M3S_TO_HM3 * arrival_blocks[b]
        })
        .sum();
    assert!(
        v_release_hm3.abs() < SPLIT_TOL,
        "D50: the plain tributary V must release nothing at the arrival stage, got {v_release_hm3} hm3"
    );

    // U must release nothing same-stage at the arrival stage: only then is J's
    // per-block arrival purely the maturing bucket, so the split reads the
    // arrival density and not a fresh same-stage deposit.
    let u_release_hm3: f64 = hydro_block_rows(&arrival_stage.hydros, U_ID)
        .map(|h| {
            let b = h
                .block_id
                .expect("D50: chronological records carry a block id") as usize;
            (held(h.turbined_m3s) + held(h.spillage_m3s)) * M3S_TO_HM3 * arrival_blocks[b]
        })
        .sum();
    assert!(
        u_release_hm3.abs() < SPLIT_TOL,
        "D50: U must release nothing at the arrival stage so the per-block split \
         reads the maturing bucket alone, got {u_release_hm3} hm3"
    );

    // J is run-of-river, so its per-block output (turbined + spilled) equals its
    // per-block arrival — here the maturing bucket split by arrival_density.
    let mut delivered_by_block = [0.0_f64; 3];
    for h in hydro_block_rows(&arrival_stage.hydros, J_ID) {
        let b = h
            .block_id
            .expect("D50: chronological records carry a block id") as usize;
        delivered_by_block[b] +=
            (held(h.turbined_m3s) + held(h.spillage_m3s)) * M3S_TO_HM3 * arrival_blocks[b];
    }
    let delivered_total: f64 = delivered_by_block.iter().sum();
    assert!(
        delivered_total > 1.0,
        "D50: the maturing bucket must deliver a positive volume at the arrival \
         stage (else the split is unobservable), got {delivered_total} hm3"
    );

    let reported_arrival_hm3 = arrival_stage
        .transit_buckets
        .iter()
        .find(|b| b.hydro_id == J_ID && b.lag == 1)
        .map_or(0.0, |b| b.delayed_arrival_hm3);
    assert!(
        (delivered_total - reported_arrival_hm3).abs() < SPLIT_TOL,
        "D50: J's summed per-block release ({delivered_total}) must equal the \
         reported maturing arrival ({reported_arrival_hm3})"
    );

    // The delivered per-block split must equal U's hand-derived arrival density —
    // NOT the duration-uniform density the plain tributary would have injected.
    let mut delivered_split_sum = 0.0_f64;
    for (b, (&delivered, &want)) in delivered_by_block.iter().zip(&expected_density).enumerate() {
        let split = delivered / delivered_total;
        delivered_split_sum += split;
        assert!(
            (split - want).abs() < SPLIT_TOL,
            "D50: delivered arrival split[{b}] = {split}, hand-derived arrival_density {want}"
        );
    }
    assert!(
        (delivered_split_sum - 1.0).abs() < SPLIT_TOL,
        "D50: the delivered arrival split must conserve to 1.0, got {delivered_split_sum}"
    );

    let arrival_total: f64 = arrival_blocks.iter().sum();
    let duration_uniform: Vec<f64> = arrival_blocks.iter().map(|&h| h / arrival_total).collect();
    let split_vs_uniform: f64 = delivered_by_block
        .iter()
        .zip(&duration_uniform)
        .map(|(&delivered, &uniform)| (delivered / delivered_total - uniform).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        split_vs_uniform > 1e-3,
        "D50: the delivered split must be U's arrival-frame blend, not the \
         duration-weighted uniform density {duration_uniform:?} the plain \
         tributary would have injected (max deviation {split_vs_uniform})"
    );
}

// ---------------------------------------------------------------------------
// Behavioral convergence coverage for the non-golden (demoted) hashed cases
//
// Each demoted case is single-scenario deterministic, so it converges to a
// hand-stable optimum with LB == UB. The asserted cost is that converged optimum
// and is backend-agnostic — HiGHS and CLP agree to the absolute tolerance below.
// This is the behavioral safety net (tier 2) that lets the bit-exact golden tier
// shrink to a small feature-combined set without losing regression coverage.
// ---------------------------------------------------------------------------

/// Generate a deterministic "converges to a known optimum" regression test: train
/// the case, assert the LB/UB gap closes (`< 1e-6`), and assert the final LB
/// equals the known optimum within `tolerance`. Used only for cases whose body is
/// exactly this gap + cost check; cases with extra setup or assertions stay explicit.
macro_rules! converges_case {
    ($(#[$meta:meta])* $name:ident, $dir:literal, $label:literal, $expected:expr, $tolerance:expr) => {
        $(#[$meta])*
        #[cfg_attr(
            not(feature = "slow-tests"),
            ignore = "slow: run with --features slow-tests"
        )]
        #[test]
        fn $name() {
            let case_dir = Path::new(concat!("../../examples/deterministic/", $dir));
            let result = run_deterministic(case_dir);
            assert!(
                result.final_gap.abs() < 1e-6,
                concat!($label, ": gap={:.2e}"),
                result.final_gap
            );
            assert_cost(result.final_lb, $expected, $tolerance, $label);
        }
    };
}

converges_case!(
    /// D17: mixed-sign (per-month) evaporation.
    d17_converges_to_known_optimum,
    "d17-evaporation-mixed-sign",
    "D17",
    4_380_000.0,
    1.0
);

converges_case!(
    /// D31: backwater reference volume — upstream computed-FPHA plane shift.
    d31_converges_to_known_optimum,
    "d31-backwater-reference-volume",
    "D31",
    1_475_795.556_870_993_5,
    1.0
);

converges_case!(
    /// D32: reversible (pumping) plant.
    d32_converges_to_known_optimum,
    "d32-reversible-plant",
    "D32",
    1_126_109.6,
    1.0
);

converges_case!(
    /// D35: pumping-station commissioning window.
    d35_converges_to_known_optimum,
    "d35-pumping-commissioning",
    "D35",
    1_245_756.166_666_667,
    1.0
);

converges_case!(
    /// D36: thermal + line commissioning window.
    d36_converges_to_known_optimum,
    "d36-thermal-line-commissioning",
    "D36",
    30_713_514.888_888_91,
    1.0
);

converges_case!(
    /// D37: anticipated thermal under a commissioning window.
    d37_converges_to_known_optimum,
    "d37-anticipated-commissioning",
    "D37",
    15_444_634.222_222_22,
    1.0
);

converges_case!(
    /// D38: dead-volume filling hydro.
    ///
    /// hybrid: 21_821_186.4, the optimum with targets anchored at the dead volume, plus
    /// 500 × 2.208 = 1_104: H2's stage-2 target rises from 28.896 to ζ·12 = 31.104 hm³
    /// and its σ_fill binds there (pinned in `filling_commissioning.rs`), at 500 $/hm³.
    d38_converges_to_known_optimum,
    "d38-dead-volume-filling",
    "D38",
    21_822_290.4,
    1.0
);

converges_case!(
    /// D39: PreFilling hydro upstream of a Filling hydro.
    d39_converges_to_known_optimum,
    "d39-prefilling-upstream-of-filling",
    "D39",
    D39_EXPECTED_COST,
    1.0
);

converges_case!(
    /// D40: filling cascade.
    ///
    /// hybrid: 27_503_012.0, the optimum with targets anchored at the dead volume, plus
    /// 500 $/hm³ on 103.68 hm³ of raised targets = 51_840. H_sink's 20 m³/s turbine is
    /// saturated by its own inflow, so both filling plants hold their inflow-only
    /// storages (pinned in `filling_commissioning.rs`): both stage-2 targets rise from
    /// 28.896 to 60 (2 × 31.104 hm³), and both stage-1 targets to 31.104 over 12.96 and
    /// 7.776 (18.144 + 23.328 hm³).
    d40_converges_to_known_optimum,
    "d40-filling-cascade",
    "D40",
    27_554_852.0,
    1.0
);

converges_case!(
    /// D42: non-filling hydro commissioning.
    d42_converges_to_known_optimum,
    "d42-nonfilling-hydro-commissioning",
    "D42",
    10_185_524.0,
    1.0
);

/// D39's optimum, shared by its convergence test and its minimum-outflow copies.
///
/// hybrid: 4_882_544.0, the optimum with targets anchored at the dead volume, plus
/// 500 × 11.84 = 5_920. Stage 3 is short of water (at the anchored optimum, total
/// storage is at most 12.89 hm³), so U_up's σ_fill binds (pinned in
/// `filling_commissioning.rs`) and its target's rise from 14.08 to ζ·10 = 25.92 hm³
/// costs 500 $/hm³. D_down's raised stage-1 and stage-2 targets cost nothing: it
/// holds the water and releases it at stage 3, H3 has room for the delay, and thermal
/// costs the same at every stage with no discount.
const D39_EXPECTED_COST: f64 = 4_888_464.0;
const D39_DIR: &str = "../../examples/deterministic/d39-prefilling-upstream-of-filling";
/// U_up: `PreFilling` at stages 0-2, `Filling` at 3-4, `Operating` at 5.
const D39_UPSTREAM_ID: i32 = 1;
const D39_UPSTREAM_FILLING_STAGES: [u32; 2] = [3, 4];
const D39_BLOCKS_PER_STAGE: [usize; 6] = [1, 1, 3, 2, 3, 1];
const D39_STAGE_HOURS: f64 = 720.0;
/// `penalties.json`'s `outflow_violation_below_cost`, in $/(m³/s·h).
const D39_OUTFLOW_BELOW_COST: f64 = 5000.0;
const D39_UPSTREAM_MIN_OUTFLOW_M3S: f64 = 20.0;
const D39_UPSTREAM_MAX_SPILLAGE_M3S: f64 = 15.0;

fn d39_with_an_upstream_min_outflow(max_spillage_m3s: Option<f64>) -> tempfile::TempDir {
    let case = copy_case_dir(Path::new(D39_DIR));
    edit_hydros_json(case.path(), |json| {
        let upstream = json["hydros"]
            .as_array_mut()
            .expect("hydros.json holds a hydros array")
            .iter_mut()
            .find(|hydro| hydro["id"] == D39_UPSTREAM_ID)
            .expect("D39 declares U_up");
        upstream["outflow"]["min_outflow_m3s"] = D39_UPSTREAM_MIN_OUTFLOW_M3S.into();
        if let Some(cap) = max_spillage_m3s {
            upstream["spillage"] = serde_json::json!({ "max_spillage_m3s": cap });
        }
    });
    case
}

/// U_up's per-block `outflow_slack_below_m3s` by stage id; asserts one row per block.
fn d39_upstream_outflow_slack_below(
    scenario: &novomodelo_sddp::SimulationScenarioResult,
) -> Vec<(u32, Vec<f64>)> {
    assert_eq!(scenario.stages.len(), D39_BLOCKS_PER_STAGE.len());
    scenario
        .stages
        .iter()
        .zip(D39_BLOCKS_PER_STAGE)
        .map(|(stage, n_blocks)| {
            let slacks: Vec<f64> = hydro_block_rows(&stage.hydros, D39_UPSTREAM_ID)
                .map(|row| held(row.outflow_slack_below_m3s))
                .collect();
            assert_eq!(slacks.len(), n_blocks, "stage {}", stage.stage_id);
            (stage.stage_id, slacks)
        })
        .collect()
}

/// derived: U_up releases nothing while `PreFilling`, where its outflow rows are
/// free, and D39's optimum already releases the minimum at its later stages, so
/// the bound stays at [`D39_EXPECTED_COST`].
#[test]
fn d39_prefilling_min_outflow_adds_no_penalty() {
    let case = d39_with_an_upstream_min_outflow(None);
    let (result, scenarios, _) = run_with_simulation(case.path());

    assert!(
        result.final_gap.abs() < 1e-6,
        "gap={:.2e}",
        result.final_gap
    );
    assert_cost(
        result.final_lb,
        D39_EXPECTED_COST,
        1.0,
        "D39 with an upstream minimum outflow",
    );
    for (stage_id, slacks) in d39_upstream_outflow_slack_below(&scenarios[0]) {
        assert!(
            slacks.iter().all(|&slack| slack.abs() < 1e-6),
            "stage {stage_id}: U_up outflow slack {slacks:?}"
        );
    }
}

/// derived: in `Filling` U_up's turbining is pinned at 0 and its spillage capped,
/// so the minimum leaves `min − cap` of slack at every block, priced over the
/// stage's hours; its free rows while `PreFilling` and its turbines while
/// `Operating` leave none.
///
/// derived: with the turbines pinned at 0 the turbinable room is 0, so the whole spillage, the
/// cap, is non-turbinable and its energy is the stage row's equivalent productivity times it. At
/// every block `0 <= q_t <= max(S, 0)`, the non-turbinable part is `S - q_t` and the two
/// energies add to the total within rounding. The stage rows hold none of the five values, and
/// the serialized rows hold their names at the top level, non-null on block rows only.
#[test]
fn d39_filling_min_outflow_binds_through_the_spillage_cap() {
    let case = d39_with_an_upstream_min_outflow(Some(D39_UPSTREAM_MAX_SPILLAGE_M3S));
    let (result, scenarios, _) = run_with_simulation(case.path());

    assert!(
        result.final_gap.abs() < 1e-6,
        "gap={:.2e}",
        result.final_gap
    );
    let scenario = &scenarios[0];
    let filling_slack_m3s = D39_UPSTREAM_MIN_OUTFLOW_M3S - D39_UPSTREAM_MAX_SPILLAGE_M3S;
    for ((stage_id, slacks), stage) in d39_upstream_outflow_slack_below(scenario)
        .into_iter()
        .zip(&scenario.stages)
    {
        let expected_slack = if D39_UPSTREAM_FILLING_STAGES.contains(&stage_id) {
            filling_slack_m3s
        } else {
            0.0
        };
        assert!(
            slacks
                .iter()
                .all(|&slack| (slack - expected_slack).abs() < 1e-6),
            "stage {stage_id}: U_up outflow slack {slacks:?}, expected {expected_slack}"
        );
        let stage_cost: f64 = stage
            .costs
            .iter()
            .map(|cost| cost.outflow_violation_below_cost)
            .sum();
        let expected_cost = expected_slack * D39_OUTFLOW_BELOW_COST * D39_STAGE_HOURS;
        assert!(
            (stage_cost - expected_cost).abs() < 1e-2,
            "stage {stage_id}: outflow_violation_below_cost {stage_cost}, expected {expected_cost}"
        );
    }
    assert_spillage_split_of_every_hydro_row(scenario);
}

const SPILLAGE_SPLIT_COLUMNS: [&str; 5] = [
    "turbinable_spillage_m3s",
    "non_turbinable_spillage_m3s",
    "spillage_energy_mw",
    "turbinable_spillage_energy_mw",
    "non_turbinable_spillage_energy_mw",
];

fn assert_spillage_split_of_every_hydro_row(scenario: &novomodelo_sddp::SimulationScenarioResult) {
    for stage in &scenario.stages {
        let stage_id = stage.stage_id;
        for row in &stage.hydros {
            let split = row.spillage_split;
            if row.block_id.is_none() {
                assert_eq!(
                    split,
                    HydroSpillageSplit::default(),
                    "stage {stage_id} hydro {}: the stage row holds a split value",
                    row.hydro_id
                );
                continue;
            }
            let spillage = held(row.spillage_m3s);
            let turbinable = held(split.turbinable_spillage_m3s);
            let non_turbinable = held(split.non_turbinable_spillage_m3s);
            let energy = held(split.spillage_energy_mw);
            let energy_sum = held(split.turbinable_spillage_energy_mw)
                + held(split.non_turbinable_spillage_energy_mw);
            assert!(
                (0.0..=spillage.max(0.0)).contains(&turbinable),
                "stage {stage_id} hydro {}: q_t {turbinable}, S {spillage}",
                row.hydro_id
            );
            assert_eq!(
                non_turbinable.to_bits(),
                (spillage - turbinable).to_bits(),
                "stage {stage_id} hydro {}",
                row.hydro_id
            );
            assert!(
                (energy_sum - energy).abs() <= 1e-12 * energy.abs().max(1.0),
                "stage {stage_id} hydro {}: {energy_sum} against {energy}",
                row.hydro_id
            );
        }
        let stage_rho = hydro_stage_value(&stage.hydros, D39_UPSTREAM_ID, |row| {
            row.equivalent_productivity_mw_per_m3s
        });
        let filling = D39_UPSTREAM_FILLING_STAGES.contains(&stage_id);
        for row in hydro_block_rows(&stage.hydros, D39_UPSTREAM_ID).filter(|_| filling) {
            let split = row.spillage_split;
            assert_eq!(
                held(split.turbinable_spillage_m3s),
                0.0,
                "stage {stage_id}: U_up turbines nothing while Filling"
            );
            assert!(
                (held(split.non_turbinable_spillage_m3s) - D39_UPSTREAM_MAX_SPILLAGE_M3S).abs()
                    < 1e-6,
                "stage {stage_id}: non-turbinable {:?}",
                split.non_turbinable_spillage_m3s
            );
            assert_eq!(
                held(split.spillage_energy_mw).to_bits(),
                (stage_rho * held(row.spillage_m3s)).to_bits(),
                "stage {stage_id}"
            );
        }
        for row in stage
            .hydros
            .iter()
            .filter(|row| row.hydro_id == D39_UPSTREAM_ID)
        {
            let value = serde_json::to_value(row).expect("a hydro row serializes");
            let object = value.as_object().expect("a row serializes as an object");
            assert!(
                !object.contains_key("spillage_split"),
                "stage {stage_id}: the split is flattened"
            );
            let on_block_rows = ColumnClass::Block.held(row.block_id.is_none(), false);
            for name in SPILLAGE_SPLIT_COLUMNS {
                let field = object
                    .get(name)
                    .unwrap_or_else(|| panic!("stage {stage_id}: no top-level key {name}"));
                assert_eq!(
                    !field.is_null(),
                    on_block_rows,
                    "stage {stage_id} block {:?}: {name}",
                    row.block_id
                );
            }
        }
    }
}

/// D33: per-stage varying block counts (convergence companion to
/// [`d33_per_stage_block_count_varies`], which only checks the structural strides).
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: run with --features slow-tests"
)]
#[test]
fn d33_converges_to_known_optimum() {
    let case_dir = Path::new("../../examples/deterministic/d33-per-stage-block-counts");
    let result = run_deterministic(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D33: gap={:.2e}",
        result.final_gap
    );
    assert_cost(result.final_lb, 553.333_333_333_3, 1e-2, "D33");
}

/// D51: split-plant two-bus fixture — the repo's first multi-cell hydro plant.
///
/// One FPHA hydro (H0) declares two unit groups on two different buses (B0,
/// B1), so `HydroCellIndex` partitions it into two cells (one per bus). Both
/// groups keep their own declared envelope at every stage (H0-B0: 30.0 MW /
/// 42.0 m3/s; H0-B1: 20.0 MW / 28.0 m3/s — declared sum 50.0 MW / 70.0 m3/s,
/// strictly below the plant's own declared 60.0 MW / 80.0 m3/s, satisfying
/// `UNIT_GROUP_MAXIMA_EXCEED_PLANT` with slack). A single plant-axis
/// `hydro_bounds.parquet` row LOWERS the plant's resolved envelope at stage 0 to
/// 28.0 MW / 32.0 m3/s — strictly between the two groups' declared values —
/// so each cell's closing `min`
/// binds on the PLANT term for H0-B0's cell and on the GROUP term for H0-B1's
/// cell, and the plant cap row holds the two cells' total at 28.0 MW /
/// 32.0 m3/s. A connecting line carries B1's hydro surplus to B0, which cannot
/// meet its own 45 MW load from its local cell alone; a thermal at B0 has a
/// per-block override in `thermal_bounds.parquet` (stage 0's PEAK block caps
/// at 8.0 MW, OFFPEAK at 25.0 MW).
///
/// characterization: the FPHA plane's storage term couples the two stages, so
/// the optimum is recorded from a run. Twin: a stage-0 plant envelope at the
/// cells' own declared sum, where no cap row binds, costs less. Invariant: the
/// simulated stage-0 plant totals stay within the lowered envelope and reach
/// it at some block. Deliberately NOT gated behind `slow-tests` — the 2-stage
/// horizon converges in a fraction of a second.
#[test]
fn d51_split_plant_two_bus_converges_to_known_optimum() {
    let case_dir = Path::new("../../examples/deterministic/d51-split-plant-two-bus");
    let (result, scenario_results, _summary) = run_with_simulation(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D51: gap={:.2e}",
        result.final_gap
    );
    assert!(
        result.iterations <= 10,
        "D51: iterations={}",
        result.iterations
    );
    assert_cost(result.final_lb, D51_CAPPED_OPTIMUM, 1.0, "D51");

    let stage_0 = scenario_results[0]
        .stages
        .iter()
        .find(|stage| stage.stage_id == 0)
        .expect("D51: stage 0 is simulated");
    let mut reaches_the_envelope = false;
    for plant_row in all_hydro_block_rows(&stage_0.hydros) {
        assert!(
            held(plant_row.turbined_m3s) <= 32.0 + 1e-6
                && held(plant_row.generation_mw) <= 28.0 + 1e-6,
            "D51 block {:?}: plant total {} m3/s / {} MW exceeds the lowered envelope",
            plant_row.block_id,
            held(plant_row.turbined_m3s),
            held(plant_row.generation_mw)
        );
        reaches_the_envelope |= held(plant_row.turbined_m3s) >= 32.0 - 1e-6
            || held(plant_row.generation_mw) >= 28.0 - 1e-6;
    }
    assert!(
        reaches_the_envelope,
        "D51: the plant cap never binds at stage 0"
    );

    let twin = copy_case_dir(case_dir);
    write_plant_bounds(
        &twin.path().join("constraints/hydro_bounds.parquet"),
        &[PlantBoundsRow {
            stage_id: 0,
            block_id: None,
            max_generation_mw: Some(50.0),
            max_turbined_m3s: Some(70.0),
        }],
    );
    let twin_lb = run_deterministic(twin.path()).final_lb;
    assert!(
        twin_lb < D51_CAPPED_OPTIMUM - 1.0,
        "D51 twin: an envelope the cells fit under must cost less than {D51_CAPPED_OPTIMUM}, got {twin_lb}"
    );
}

/// characterization: D51's converged cost (see its test).
const D51_CAPPED_OPTIMUM: f64 = 10_064_658.525_299_307;

/// One plant-axis `constraints/hydro_bounds.parquet` row for hydro 0;
/// `block_id = None` is a stage-wide row.
struct PlantBoundsRow {
    stage_id: i32,
    block_id: Option<i32>,
    max_generation_mw: Option<f64>,
    max_turbined_m3s: Option<f64>,
}

/// Writes `constraints/hydro_bounds.parquet` at `dest` holding one hydro-0 row
/// per element of `rows`.
fn write_plant_bounds(dest: &Path, rows: &[PlantBoundsRow]) {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("max_generation_mw", DataType::Float64, true),
        Field::new("max_turbined_m3s", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![0; rows.len()])),
            Arc::new(Int32Array::from_iter_values(
                rows.iter().map(|r| r.stage_id),
            )),
            Arc::new(rows.iter().map(|r| r.block_id).collect::<Int32Array>()),
            Arc::new(
                rows.iter()
                    .map(|r| r.max_generation_mw)
                    .collect::<Float64Array>(),
            ),
            Arc::new(
                rows.iter()
                    .map(|r| r.max_turbined_m3s)
                    .collect::<Float64Array>(),
            ),
        ],
    )
    .expect("hydro_bounds RecordBatch");
    let file = std::fs::File::create(dest).expect("create hydro_bounds.parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write hydro_bounds batch");
    writer.close().expect("close hydro_bounds writer");
}

/// Applies `edit` to `system/hydros.json` of a case copy.
fn edit_hydros_json(case: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    edit_json(&case.join("system/hydros.json"), edit);
}

/// Writes a one-row `hydro_bounds.parquet` that sets `max_spillage_m3s` for one (hydro, stage).
fn write_spillage_max_bound(dest: &Path, hydro_id: i32, stage_id: i32, max_spillage_m3s: f64) {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("max_spillage_m3s", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![hydro_id])),
            Arc::new(Int32Array::from(vec![stage_id])),
            Arc::new(Float64Array::from(vec![max_spillage_m3s])),
        ],
    )
    .expect("hydro_bounds RecordBatch");
    std::fs::create_dir_all(dest.parent().expect("dest has a parent")).expect("create constraints");
    let file = std::fs::File::create(dest).expect("create hydro_bounds.parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write hydro_bounds batch");
    writer.close().expect("close hydro_bounds writer");
}

/// Copies d03 into a tempdir, removes H0's outflow cap, lowers H0's turbine limit so turbining
/// no longer absorbs all its water, and gives H1 turbine headroom, so water H0 spills can be
/// turbined at H1; `ceiling` adds H0's `spillage.max_spillage_m3s`.
fn spill_cascade_twin(d03: &Path, ceiling: Option<f64>) -> tempfile::TempDir {
    let twin = copy_case_dir(d03);
    edit_hydros_json(twin.path(), |json| {
        let h0 = &mut json["hydros"][0];
        h0["outflow"]["max_outflow_m3s"] = serde_json::Value::Null;
        h0["generation"]["max_turbined_m3s"] = 15.0.into();
        h0["generation"]["max_generation_mw"] = 15.0.into();
        h0["unit_groups"][0]["max_turbined_m3s"] = 15.0.into();
        h0["unit_groups"][0]["max_generation_mw"] = 15.0.into();
        let h1 = &mut json["hydros"][1];
        h1["outflow"]["max_outflow_m3s"] = 100.0.into();
        h1["generation"]["max_turbined_m3s"] = 100.0.into();
        h1["generation"]["max_generation_mw"] = 100.0.into();
        h1["unit_groups"][0]["max_turbined_m3s"] = 100.0.into();
        h1["unit_groups"][0]["max_generation_mw"] = 100.0.into();
        if let Some(ceiling) = ceiling {
            json["hydros"][0]["spillage"] = serde_json::json!({ "max_spillage_m3s": ceiling });
        }
    });
    twin
}

fn h0_rows(
    results: &[novomodelo_sddp::SimulationScenarioResult],
) -> Vec<&novomodelo_sddp::SimulationHydroResult> {
    results
        .iter()
        .flat_map(|scenario| &scenario.stages)
        .flat_map(|stage| hydro_block_rows(&stage.hydros, 0))
        .collect()
}

/// H0's spillage column upper bound, unscaled to m³/s, for every (stage id, block) of the
/// case's stage LPs.
fn h0_spillage_uppers(case: &Path) -> Vec<(i32, f64)> {
    let (system, setup) = fresh_system_and_setup_with(case, |_| {});
    let stage_templates = &setup.inputs.stage_data.stage_templates;
    assert_eq!(
        stage_templates.templates.len(),
        system.stages().len(),
        "one stage LP per stage"
    );
    system
        .stages()
        .iter()
        .zip(&stage_templates.templates)
        .zip(&stage_templates.geometry_per_stage)
        .flat_map(|((stage, template), geometry)| {
            (0..geometry.n_blks).map(move |blk| {
                let col = geometry.spillage_col(HydroSys::new(0), BlockIdx::new(blk));
                (stage.id, template.col_upper[col] * template.col_scale[col])
            })
        })
        .collect()
}

/// An entity `spillage.max_spillage_m3s` sets H0's spillage upper bound in every stage LP
/// and caps the solved spillage, and a `hydro_bounds.parquet` row replaces it for its own
/// stage.
///
/// Spilling has value here: H0's outflow is uncapped and H1 can turbine whatever H0 spills,
/// displacing thermal generation. The ceiling sits strictly between the forced-spill floor
/// (H0 inflow above its turbine limit) and the baseline's peak H0 spill, so it cuts off the
/// baseline's policy. A finite ceiling can leave excess water no outlet, so the baseline's own
/// simulation must show a spill that was a choice (P1, P2) from a reservoir that started
/// within its box (P3); with the ceiling at or above the floor in every stage and identical
/// inflows in every pass, turbining `min(inflow, limit)` and spilling the rest then keeps
/// storage at or below its start, so the ceiling and override twins are feasible. Solved rows
/// are held to bound invariants only: the edited case has no hand-derived optimum, and
/// solvers may report different optimal vertices.
#[test]
fn entity_spillage_ceiling_caps_spillage_and_hydro_bounds_row_replaces_it() {
    let d03 = Path::new("../../examples/deterministic/d03-two-hydro-cascade");
    let read_json = |path: std::path::PathBuf| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(&path).expect("read json")).expect("parse json")
    };

    let baseline = spill_cascade_twin(d03, None);
    assert_eq!(
        std::fs::read(baseline.path().join("boundary_conditions.json")).expect("read baseline"),
        std::fs::read(d03.join("boundary_conditions.json")).expect("read committed"),
        "the baseline twin must not edit boundary_conditions.json"
    );
    let hydros = read_json(baseline.path().join("system/hydros.json"));
    let h0_turbine_limit = hydros["hydros"][0]["generation"]["max_turbined_m3s"]
        .as_f64()
        .expect("H0 max_turbined_m3s");
    let h0_max_storage = hydros["hydros"][0]["reservoir"]["max_storage_hm3"]
        .as_f64()
        .expect("H0 max_storage_hm3");
    let h0_initial_storage = read_json(baseline.path().join("boundary_conditions.json"))["hydros"]
        .as_array()
        .expect("hydros array")
        .iter()
        .find(|entry| entry["hydro_id"] == 0)
        .and_then(|entry| entry["storage_hm3"].as_f64())
        .expect("H0 initial storage");

    let (_result, baseline_results, _summary) = run_with_simulation(baseline.path());
    let baseline_rows = h0_rows(&baseline_results);
    let floor = baseline_rows
        .iter()
        .map(|row| (held(row.total_inflow_m3s) - h0_turbine_limit).max(0.0))
        .fold(0.0, f64::max);
    let peak_row = baseline_rows
        .iter()
        .max_by(|a, b| held(a.spillage_m3s).total_cmp(&held(b.spillage_m3s)))
        .expect("baseline simulates H0");
    let peak = held(peak_row.spillage_m3s);
    let s_star = peak_row.stage_id;
    let s_star_storage_final_hm3 = hydro_stage_value(
        &baseline_results
            .iter()
            .flat_map(|scenario| &scenario.stages)
            .find(|stage| stage.stage_id == s_star)
            .expect("baseline simulates stage s_star")
            .hydros,
        0,
        |row| row.storage_final_hm3,
    );

    assert!(
        peak > floor + 1e-3,
        "ceiling-twin precondition violated: P1 no economic H0 spillage above the forced floor \
         (peak {peak}, floor {floor}, s_star {s_star})"
    );
    assert!(
        s_star_storage_final_hm3 < h0_max_storage - 1e-6,
        "ceiling-twin precondition violated: P2 H0 reservoir full at s_star \
         (storage_final_hm3 {s_star_storage_final_hm3}, max {h0_max_storage}, s_star {s_star}, peak {peak})"
    );
    assert!(
        h0_initial_storage <= h0_max_storage,
        "ceiling-twin precondition violated: P3 H0 initial storage above max \
         (initial {h0_initial_storage}, max {h0_max_storage})"
    );

    let c = floor + (peak - floor) / 2.0;
    let close = |value: f64, expected: f64| (value - expected).abs() <= 1e-12 * expected.abs();

    let ceiling_twin = spill_cascade_twin(d03, Some(c));
    for (stage_id, upper) in h0_spillage_uppers(ceiling_twin.path()) {
        assert!(
            close(upper, c),
            "ceiling twin stage {stage_id}: H0 spillage upper bound {upper}, expected the entity \
             ceiling {c}"
        );
    }
    let (_result, ceiling_results, _summary) = run_with_simulation(ceiling_twin.path());
    for row in h0_rows(&ceiling_results) {
        assert!(
            held(row.spillage_m3s) <= c + 1e-6,
            "ceiling twin stage {}: H0 spillage {} exceeds the entity ceiling {c}",
            row.stage_id,
            held(row.spillage_m3s)
        );
    }

    let s_star_id = i32::try_from(s_star).expect("stage id fits i32");
    let override_twin = spill_cascade_twin(d03, Some(c));
    write_spillage_max_bound(
        &override_twin
            .path()
            .join("constraints/hydro_bounds.parquet"),
        0,
        s_star_id,
        peak,
    );
    let override_uppers = h0_spillage_uppers(override_twin.path());
    assert!(
        override_uppers
            .iter()
            .any(|&(stage_id, _)| stage_id == s_star_id),
        "override twin: no stage LP for stage {s_star}"
    );
    for (stage_id, upper) in override_uppers {
        let expected = if stage_id == s_star_id { peak } else { c };
        assert!(
            close(upper, expected),
            "override twin stage {stage_id}: H0 spillage upper bound {upper}, expected {expected}"
        );
    }
    let (_result, override_results, _summary) = run_with_simulation(override_twin.path());
    for row in h0_rows(&override_results) {
        let ceiling = if row.stage_id == s_star { peak } else { c };
        assert!(
            held(row.spillage_m3s) <= ceiling + 1e-6,
            "override twin stage {}: H0 spillage {} exceeds its ceiling {ceiling}",
            row.stage_id,
            held(row.spillage_m3s)
        );
    }
}

/// The `PreFilling` spillage freeze outranks an entity `spillage.min_spillage_m3s`: H_new
/// (hydro 0, entry stage 2) spills nothing while dormant and at least the floor from its entry
/// stage on. A floor the freeze failed to override would make the dormant plant spill.
#[test]
fn prefilling_pin_outranks_entity_spillage_floor() {
    const ENTRY_STAGE_ID: u32 = 2;
    const FLOOR_M3S: f64 = 1.0;

    let case = copy_case_dir(Path::new(
        "../../examples/deterministic/d42-nonfilling-hydro-commissioning",
    ));
    edit_hydros_json(case.path(), |json| {
        json["hydros"][0]["spillage"] = serde_json::json!({ "min_spillage_m3s": FLOOR_M3S });
    });

    let (_result, results, _summary) = run_with_simulation(case.path());
    let (dormant, active): (Vec<_>, Vec<_>) = h0_rows(&results)
        .into_iter()
        .partition(|row| row.stage_id < ENTRY_STAGE_ID);
    assert!(
        !dormant.is_empty() && !active.is_empty(),
        "H_new must report rows both before and from its entry stage"
    );
    for row in dormant {
        assert!(
            held(row.spillage_m3s).abs() <= 1e-9,
            "stage {}: dormant H_new spillage {} is not frozen at zero",
            row.stage_id,
            held(row.spillage_m3s)
        );
    }
    for row in active {
        assert!(
            held(row.spillage_m3s) >= FLOOR_M3S - 1e-6,
            "stage {}: H_new spillage {} is below the entity floor {FLOOR_M3S}",
            row.stage_id,
            held(row.spillage_m3s)
        );
    }
}

/// D51: per-`(stage, block)` bit-exact sum of the split plant's
/// `hydro_bus_generation` rows against its own `hydros` row.
///
/// `extract_hydro_bus_generation` sums each cell's LP column in the SAME
/// ascending-cell order `extract_hydro_per_block`'s own `.sum()` consumes, so
/// summing the per-bus rows in the writer's own row order reproduces the
/// plant row bit-for-bit for both `turbined_m3s` and `generation_mw`. The
/// `generation_mw` equality is an FPHA/single-cell property — each cell reads
/// its OWN independent LP column, with no multiply-then-sum reordering — and
/// is deliberately NOT claimed for a `ConstantProductivity` multi-cell plant,
/// where `generation_mw` is `turbined_m3s * productivity` per cell and
/// `(Σq)·ρ != Σ(q·ρ)` in floating point (spec section 7.10).
#[test]
fn d51_hydro_bus_generation_sums_bit_exactly_to_plant_rows() {
    let case_dir = Path::new("../../examples/deterministic/d51-split-plant-two-bus");
    let (_result, scenario_results, _summary) = run_with_simulation(case_dir);

    assert_eq!(
        scenario_results.len(),
        1,
        "D51: exactly 1 simulated scenario"
    );
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), 2, "D51: exactly 2 stages");

    let mut checked_blocks = 0_usize;
    for stage in &scenario.stages {
        assert_eq!(
            stage.hydro_bus_generation.len(),
            2 * all_hydro_block_rows(&stage.hydros).count(),
            "D51 stage {}: 2 bus rows per plant row (one per cell)",
            stage.stage_id
        );
        for plant_row in all_hydro_block_rows(&stage.hydros) {
            let bus_sum_turbined: f64 = stage
                .hydro_bus_generation
                .iter()
                .filter(|r| r.hydro_id == plant_row.hydro_id && r.block_id == plant_row.block_id)
                .map(|r| r.turbined_m3s)
                .sum();
            let bus_sum_generation: f64 = stage
                .hydro_bus_generation
                .iter()
                .filter(|r| r.hydro_id == plant_row.hydro_id && r.block_id == plant_row.block_id)
                .map(|r| r.generation_mw)
                .sum();

            assert_eq!(
                bus_sum_turbined.to_bits(),
                held(plant_row.turbined_m3s).to_bits(),
                "D51 stage {} block {:?}: bus-row turbined_m3s sum ({bus_sum_turbined}) must \
                 equal the plant row's turbined_m3s ({}) bit-for-bit",
                stage.stage_id,
                plant_row.block_id,
                held(plant_row.turbined_m3s)
            );
            assert_eq!(
                bus_sum_generation.to_bits(),
                held(plant_row.generation_mw).to_bits(),
                "D51 stage {} block {:?}: bus-row generation_mw sum ({bus_sum_generation}) must \
                 equal the plant row's generation_mw ({}) bit-for-bit (FPHA/single-cell \
                 property, see this test's doc comment)",
                stage.stage_id,
                plant_row.block_id,
                held(plant_row.generation_mw)
            );
            checked_blocks += 1;
        }
    }
    assert_eq!(
        checked_blocks, 3,
        "D51: 2 blocks at stage 0 + 1 at stage 1 = 3 (stage, block) pairs"
    );
}

/// Asserts that the dead bus-1 cell of a D51 copy turbines and generates nothing
/// at each of its 3 simulated (stage, block)s.
fn assert_bus1_cell_idle(scenario: &novomodelo_sddp::SimulationScenarioResult) {
    let mut checked = 0_usize;
    for stage in &scenario.stages {
        for row in stage.hydro_bus_generation.iter().filter(|r| r.bus_id == 1) {
            assert!(
                row.turbined_m3s.abs() <= 1e-9 && row.generation_mw.abs() <= 1e-9,
                "stage {} block {:?}: the dead bus-1 cell turbines {} m3/s and generates {} MW",
                stage.stage_id,
                row.block_id,
                row.turbined_m3s,
                row.generation_mw
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 3, "one bus-1 row per simulated (stage, block)");
}

/// derived: the copy's LP is the shipped LP restricted to `q₁ = g₁ = σ₁ = 0`:
/// cell 1's columns and slack are pinned, and freeing its rows removes nothing,
/// because the shipped planes are `>= 0` at `q = 0` over storage `[0, 300]`. So
/// the copy costs at least the shipped optimum (recorded within 1.0), and no
/// plane slack is paid.
#[test]
fn d51_dead_cell_turbines_nothing_and_pays_no_plane_slack() {
    const V_MAX_HM3: f64 = 300.0;

    let case = d51_with_dead_bus1_group();
    let planes = parse_fpha_hyperplanes(&case.path().join("system/fpha_hyperplanes.parquet"))
        .expect("parse fpha_hyperplanes.parquet");
    assert!(!planes.is_empty(), "D51 ships no plane to guard");
    for row in &planes {
        for storage_hm3 in [0.0, V_MAX_HM3] {
            let power_at_zero_turbining = row.kappa * row.gamma_0 + row.gamma_v * storage_hm3;
            assert!(
                power_at_zero_turbining >= 0.0,
                "plane {} at storage {storage_hm3}: {power_at_zero_turbining} MW at q = 0 is \
                 negative",
                row.plane_id
            );
        }
        assert!(
            row.gamma_s >= 0.0,
            "plane {}: gamma_s {} < 0 lowers the plane with spillage",
            row.plane_id,
            row.gamma_s
        );
    }

    let (result, scenario_results, _summary) = run_with_simulation(case.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D51 dead cell: gap={:.2e}",
        result.final_gap
    );
    assert!(
        result.final_lb >= D51_CAPPED_OPTIMUM - 1.0,
        "D51 dead cell: a restriction of D51 must cost at least {D51_CAPPED_OPTIMUM}, got {}",
        result.final_lb
    );

    let scenario = &scenario_results[0];
    assert_bus1_cell_idle(scenario);
    let plant_rows: Vec<_> = scenario
        .stages
        .iter()
        .flat_map(|s| all_hydro_block_rows(&s.hydros))
        .collect();
    assert_eq!(plant_rows.len(), 3, "one plant row per (stage, block)");
    for row in plant_rows {
        assert!(
            held(row.fpha_violation_mw).abs() <= 1e-9,
            "stage {} block {:?}: the plant pays {} MW of plane slack",
            row.stage_id,
            row.block_id,
            held(row.fpha_violation_mw)
        );
    }
}

/// The dead-bus-1 copy with its planes shifted below zero at zero turbining
/// and its plant lowered to 0 MW at (stage 0, block 0), where both cells are dead.
///
/// derived: a dead (cell, block)'s columns and slack are pinned at 0, so the
/// plant reports nothing at (stage 0, block 0) and cell 1 nothing anywhere. Cell
/// 0 keeps its rows at `λ₀ = 42 / (42 + 28)` elsewhere, so
/// `g₀ <= λ₀·(−margin) + γ_q·q₀ + σ₀` with `γ_q <= 0.95`.
///
/// hybrid: cell 0's `σ₀ = 0` at the live blocks is the optimizer's choice, as σ
/// costs 110000 per MW·h and clearing it takes about 8 of the cell's 32 m3/s.
#[test]
fn d51_dead_cell_pays_no_plane_slack_below_zero_planes() {
    const V_MAX_HM3: f64 = 300.0;
    const MARGIN_MW: f64 = 10.0;
    const MAX_GAMMA_Q: f64 = 0.95;
    const LIVE_CELL_SHARE: f64 = 42.0 / (42.0 + 28.0);

    let case = d51_with_dead_bus1_group();
    let planes_path = case.path().join("system/fpha_hyperplanes.parquet");
    let mut planes = parse_fpha_hyperplanes(&planes_path).expect("parse fpha_hyperplanes.parquet");
    assert!(!planes.is_empty(), "D51 ships no plane to shift");
    shift_planes_below_zero_at_zero_turbining(&mut planes, V_MAX_HM3, MARGIN_MW);
    write_fpha_hyperplanes(&planes_path, &planes).expect("write fpha_hyperplanes.parquet");
    let written = parse_fpha_hyperplanes(&planes_path).expect("parse fpha_hyperplanes.parquet");
    assert_eq!(
        written.len(),
        planes.len(),
        "fpha_hyperplanes.parquet row count"
    );
    for row in &written {
        let power_at_max_storage = row.kappa * row.gamma_0 + row.gamma_v * V_MAX_HM3;
        assert!(
            power_at_max_storage <= -MARGIN_MW
                && row.gamma_v >= 0.0
                && row.gamma_s <= 0.0
                && row.gamma_q <= MAX_GAMMA_Q,
            "plane {}: {power_at_max_storage} MW at q = 0 and storage {V_MAX_HM3}, gamma_v {}, \
             gamma_s {}, gamma_q {} do not keep it below -{MARGIN_MW} MW at zero turbining",
            row.plane_id,
            row.gamma_v,
            row.gamma_s,
            row.gamma_q
        );
    }

    let bounds_path = case.path().join("constraints/hydro_bounds.parquet");
    assert_eq!(
        parse_hydro_bounds(&bounds_path).expect("parse hydro_bounds.parquet"),
        [HydroBoundsRow {
            hydro_id: EntityId::from(0),
            stage_id: 0,
            max_generation_mw: Some(28.0),
            max_turbined_m3s: Some(32.0),
            ..HydroBoundsRow::default()
        }],
        "the rewrite must keep every field D51 ships in hydro_bounds.parquet"
    );
    write_plant_bounds(
        &bounds_path,
        &[
            PlantBoundsRow {
                stage_id: 0,
                block_id: None,
                max_generation_mw: Some(28.0),
                max_turbined_m3s: Some(32.0),
            },
            PlantBoundsRow {
                stage_id: 0,
                block_id: Some(0),
                max_generation_mw: Some(0.0),
                max_turbined_m3s: None,
            },
        ],
    );

    let (result, scenario_results, _summary) = run_with_simulation(case.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D51 dead cell below zero: gap={:.2e}",
        result.final_gap
    );

    let scenario = &scenario_results[0];
    let plant_rows: Vec<_> = scenario
        .stages
        .iter()
        .flat_map(|s| all_hydro_block_rows(&s.hydros))
        .collect();
    assert_eq!(plant_rows.len(), 3, "one plant row per (stage, block)");
    let (both_dead, live): (Vec<_>, Vec<_>) = plant_rows
        .into_iter()
        .partition(|row| (row.stage_id, row.block_id) == (0, Some(0)));
    for row in both_dead {
        assert!(
            held(row.fpha_violation_mw).abs() <= 1e-9
                && held(row.turbined_m3s).abs() <= 1e-9
                && held(row.generation_mw).abs() <= 1e-9,
            "stage 0 block 0, both cells dead: the plant pays {} MW of plane slack, turbines {} \
             m3/s and generates {} MW",
            held(row.fpha_violation_mw),
            held(row.turbined_m3s),
            held(row.generation_mw)
        );
    }
    assert_bus1_cell_idle(scenario);
    assert_eq!(live.len(), 2, "two (stage, block)s keep cell 0 live");
    for row in live {
        assert!(
            held(row.generation_mw) + LIVE_CELL_SHARE * MARGIN_MW
                <= MAX_GAMMA_Q * held(row.turbined_m3s) + held(row.fpha_violation_mw) + 1e-6,
            "stage {} block {:?}: {} MW from {} m3/s with {} MW of slack escapes the live cell's \
             rows at its share",
            row.stage_id,
            row.block_id,
            held(row.generation_mw),
            held(row.turbined_m3s),
            held(row.fpha_violation_mw)
        );
        assert!(
            held(row.fpha_violation_mw) <= 1e-9,
            "stage {} block {:?}: the live cell pays {} MW of plane slack",
            row.stage_id,
            row.block_id,
            held(row.fpha_violation_mw)
        );
    }
}

/// D52: per-block `max_generation_mw` cap binds in the block it targets, not
/// a neighbouring one.
///
/// T-CHEAP (thermal 0, cost 0.0 $/MWh) carries a per-block override at stage 0:
/// PEAK (block 0) caps it at 100.0 MW, OFFPEAK (block 1) at 500.0 MW. The
/// deterministic bus load is 150.0 MW in every block. In PEAK the cap sits
/// strictly below load, so T-CHEAP dispatches at exactly its own cap and the
/// substitute source T-SUB (cost 300.0 $/MWh) covers the 50.0 MW shortfall;
/// in OFFPEAK (cap 500.0 MW, above load) T-CHEAP alone covers the full
/// 150.0 MW and T-SUB stays at zero. A resolver reading a single stage-level
/// bound, or OFFPEAK's override instead of PEAK's, would let T-CHEAP
/// dispatch at 150.0 MW (load) or 500.0 MW (the other block's cap) in PEAK.
#[test]
fn d52_per_block_cap_binds_in_peak_block() {
    let case_dir = Path::new("../../examples/deterministic/d52-per-block-thermal-fold");
    let (_result, scenario_results, _summary) = run_with_simulation(case_dir);

    assert_eq!(
        scenario_results.len(),
        1,
        "D52: exactly 1 simulated scenario"
    );
    let stage0 = &scenario_results[0].stages[0];
    assert_eq!(stage0.stage_id, 0, "D52: first stage result is stage 0");

    let peak_cheap = all_thermal_block_rows(&stage0.thermals)
        .find(|t| t.thermal_id == 0 && t.block_id == Some(0))
        .expect("D52: T-CHEAP row at (stage 0, block 0 = PEAK) must exist");
    assert!(
        (held(peak_cheap.generation_mw) - 100.0).abs() < 1e-6,
        "D52: PEAK-block T-CHEAP generation must equal its own block's cap \
         (100.0 MW), got {} — a stage-level or off-peak bound would read \
         150.0 (load) or 500.0 (the other block's cap)",
        held(peak_cheap.generation_mw)
    );

    let offpeak_cheap = all_thermal_block_rows(&stage0.thermals)
        .find(|t| t.thermal_id == 0 && t.block_id == Some(1))
        .expect("D52: T-CHEAP row at (stage 0, block 1 = OFFPEAK) must exist");
    assert!(
        (held(offpeak_cheap.generation_mw) - 150.0).abs() < 1e-6,
        "D52: OFFPEAK-block T-CHEAP generation must equal full load \
         (150.0 MW, under its own 500.0 MW cap), got {}",
        held(offpeak_cheap.generation_mw)
    );

    let peak_sub = all_thermal_block_rows(&stage0.thermals)
        .find(|t| t.thermal_id == 1 && t.block_id == Some(0))
        .expect("D52: T-SUB row at (stage 0, block 0 = PEAK) must exist");
    assert!(
        (held(peak_sub.generation_mw) - 50.0).abs() < 1e-6,
        "D52: T-SUB must cover the 50.0 MW PEAK-block shortfall \
         (load 150.0 - cap 100.0), got {}",
        held(peak_sub.generation_mw)
    );
}

/// D52's own deck inputs, named once so the fold-delta derivation below is a
/// pure function of them rather than a re-typed literal.
const D52_LOAD_MW: f64 = 150.0;
const D52_PEAK_CAP_MW: f64 = 100.0;
const D52_OFFPEAK_CAP_MW: f64 = 500.0;
const D52_PEAK_HOURS: f64 = 100.0;
const D52_OFFPEAK_HOURS: f64 = 300.0;
const D52_CHEAP_COST_PER_MWH: f64 = 0.0;
const D52_SUBSTITUTE_COST_PER_MWH: f64 = 300.0;

/// D52: the objective difference between the committed per-block bound
/// configuration and its hours-weighted fold to one stage value equals a
/// closed-form expression of the deck's own inputs — never a value read off
/// either run.
///
/// ## Derivation
///
/// The fold collapses stage 0's two per-block caps into one stage-wide value
/// (the same average this suite's helper writes into the folded copy):
/// `fold = (PEAK_HOURS·PEAK_CAP + OFFPEAK_HOURS·OFFPEAK_CAP) /
/// (PEAK_HOURS + OFFPEAK_HOURS) = (100·100 + 300·500) / 400 = 400.0 MW`.
/// Because `fold (400.0) >= LOAD_MW (150.0)`, the folded configuration lets
/// T-CHEAP alone cover the full load in every block of stage 0 — including
/// the former PEAK block — so T-SUB never dispatches there. The per-block
/// configuration instead caps T-CHEAP at `PEAK_CAP_MW` in the PEAK block
/// alone, forcing T-SUB to cover the `shortfall = LOAD_MW - PEAK_CAP_MW =
/// 50.0` MW residual at `SUBSTITUTE_COST_PER_MWH`. OFFPEAK and stage 1 are
/// unaffected by the fold (both configurations' caps there stay >= load), so
/// the entire objective delta is confined to the PEAK block:
///
/// `delta = shortfall_MW × (SUBSTITUTE_COST_PER_MWH − CHEAP_COST_PER_MWH) ×
/// PEAK_HOURS`
///
/// `CHEAP_COST_PER_MWH` is 0.0 by construction (T-CHEAP is the deck's
/// zero-cost source), so this collapses to `shortfall_MW × substitute_cost ×
/// peak_hours` — kept here in the general cost-difference form so the
/// derivation stays correct if T-CHEAP's cost is ever changed off zero.
#[test]
fn d52_hours_weighted_fold_delta_matches_hand_derivation() {
    let case_dir = Path::new("../../examples/deterministic/d52-per-block-thermal-fold");

    let per_block_result = run_deterministic(case_dir);
    assert!(
        per_block_result.final_gap.abs() < 1e-6,
        "D52 per-block: gap={:.2e}",
        per_block_result.final_gap
    );
    assert!(
        (per_block_result.final_lb - per_block_result.final_ub).abs() < 1e-6,
        "D52 per-block: LB ({}) must equal UB ({}) to tolerance",
        per_block_result.final_lb,
        per_block_result.final_ub
    );

    let fold_cap_mw = (D52_PEAK_HOURS * D52_PEAK_CAP_MW + D52_OFFPEAK_HOURS * D52_OFFPEAK_CAP_MW)
        / (D52_PEAK_HOURS + D52_OFFPEAK_HOURS);
    assert!(
        fold_cap_mw >= D52_LOAD_MW,
        "D52: the fold ({fold_cap_mw} MW) must sit at or above load \
         ({D52_LOAD_MW} MW), or the folded configuration would ALSO need \
         T-SUB in the PEAK block, invalidating the single-term delta \
         derivation below"
    );

    let folded_case = copy_case_dir(case_dir);
    write_thermal_bound_rows(
        &folded_case
            .path()
            .join("constraints/thermal_bounds.parquet"),
        &[ThermalBoundRow {
            thermal_id: 0,
            stage_id: 0,
            block_id: None,
            max_generation_mw: Some(fold_cap_mw),
            cost_per_mwh: None,
        }],
    );
    let folded_result = run_deterministic(folded_case.path());
    assert!(
        folded_result.final_gap.abs() < 1e-6,
        "D52 folded: gap={:.2e}",
        folded_result.final_gap
    );
    assert!(
        (folded_result.final_lb - folded_result.final_ub).abs() < 1e-6,
        "D52 folded: LB ({}) must equal UB ({}) to tolerance",
        folded_result.final_lb,
        folded_result.final_ub
    );

    let shortfall_mw = D52_LOAD_MW - D52_PEAK_CAP_MW;
    let expected_delta =
        shortfall_mw * (D52_SUBSTITUTE_COST_PER_MWH - D52_CHEAP_COST_PER_MWH) * D52_PEAK_HOURS;

    let actual_delta = per_block_result.final_lb - folded_result.final_lb;
    assert!(
        (actual_delta - expected_delta).abs() < 1e-6,
        "D52: per-block cost ({}) minus folded cost ({}) = {actual_delta}, \
         expected the hand-derived delta {expected_delta} (shortfall \
         {shortfall_mw} MW x cost delta {} $/MWh x {} peak hours)",
        per_block_result.final_lb,
        folded_result.final_lb,
        D52_SUBSTITUTE_COST_PER_MWH - D52_CHEAP_COST_PER_MWH,
        D52_PEAK_HOURS
    );
}

// Costs are $/MWh and equal the committed d61 deck's values.
const D61_CASE: &str = "../../examples/deterministic/d61-per-block-thermal-cost";
const D61_STAGES: f64 = 2.0;
const D61_LOAD_MW: f64 = 100.0;
const D61_PEAK_HOURS: f64 = 100.0;
const D61_OFFPEAK_HOURS: f64 = 300.0;
const D61_A_STAGE_COST: f64 = 200.0;
const D61_A_PEAK_COST: f64 = 500.0;
const D61_A_OFFPEAK_COST: f64 = 100.0;
const D61_A_REGISTRY_COST: f64 = 400.0;
const D61_B_COST: f64 = 300.0;
const D61_UNCAPPED_MW: f64 = 1000.0;
const D61_INTERACTION_PEAK_COST: f64 = 250.0;
const D61_INTERACTION_PEAK_CAP_MW: f64 = 60.0;
const D61_CAP_MW: f64 = 60.0;
const D61_PRODUCTIVITY_MW_PER_M3S: f64 = 0.36;
const D61_INFLOW_M3S: f64 = 5.0;
const D61_INITIAL_STORAGE_HM3: f64 = 12.0;
const D61_MAX_STORAGE_HM3: f64 = 100.0;
const D61_MAX_TURBINED_M3S: f64 = 200.0;
const D61_DEFICIT_COST: f64 = 1000.0;
/// hm³ moved by 1 m³/s over 1 hour.
const D61_M3S_TO_HM3: f64 = 3_600.0 / 1_000_000.0;

/// A copy of the d61 deck with both thermals uncapped above load and the
/// reservoir drained, so thermal generation alone serves the load.
/// `block_rows` are T-A block rows `(block_id, max_generation_mw,
/// cost_per_mwh)`, each written in both stages after T-A's stage-wide cost row.
fn d61_thermal_only_case(block_rows: &[(i32, Option<f64>, Option<f64>)]) -> tempfile::TempDir {
    use crate::common::parquet_fixtures::write_seasonal_stats;

    let case = copy_case_dir(Path::new(D61_CASE));
    edit_json(&case.path().join("system/thermals.json"), |thermals| {
        for thermal in thermals["thermals"].as_array_mut().expect("thermals array") {
            thermal["generation"]["max_mw"] = serde_json::json!(D61_UNCAPPED_MW);
        }
    });
    edit_json(
        &case.path().join("boundary_conditions.json"),
        |conditions| {
            conditions["hydros"][0]["storage_hm3"] = serde_json::json!(0.0);
        },
    );
    write_seasonal_stats(
        &case.path().join("scenarios/inflow_seasonal_stats.parquet"),
        "hydro_id",
        "mean_m3s",
        "std_m3s",
        &[(0, 0, 0.0, 0.0), (0, 1, 0.0, 0.0)],
    );

    let mut rows = Vec::new();
    for stage_id in 0..D61_STAGES as i32 {
        rows.push(ThermalBoundRow {
            thermal_id: 0,
            stage_id,
            block_id: None,
            max_generation_mw: None,
            cost_per_mwh: Some(D61_A_STAGE_COST),
        });
        for &(block_id, max_generation_mw, cost_per_mwh) in block_rows {
            rows.push(ThermalBoundRow {
                thermal_id: 0,
                stage_id,
                block_id: Some(block_id),
                max_generation_mw,
                cost_per_mwh,
            });
        }
    }
    write_thermal_bound_rows(
        &case.path().join("constraints/thermal_bounds.parquet"),
        &rows,
    );
    case
}

/// derived: D61_STAGES · L · (h_P · min(c_A^P, c_B) + h_O · min(c_A^O, c_B))
///
/// With the reservoir drained and both caps above load, each block is served
/// entirely by its cheaper thermal.
fn d61_uncapped_objective(a_peak_cost: f64, a_offpeak_cost: f64) -> f64 {
    D61_STAGES
        * D61_LOAD_MW
        * (D61_PEAK_HOURS * a_peak_cost.min(D61_B_COST)
            + D61_OFFPEAK_HOURS * a_offpeak_cost.min(D61_B_COST))
}

/// D61: a block-row `cost_per_mwh` prices its own block's thermal generation:
/// the dispatch follows the per-block merit order and the objective differs
/// from the stage-cost fold of the same costs by a closed-form amount.
///
/// Per-block, PEAK is served by T-B (`c_B < c_A^P`) and OFFPEAK by T-A
/// (`c_A^O < c_B`); the total is `d61_uncapped_objective(c_A^P, c_A^O)`. The
/// fold configuration keeps only T-A's stage cost `c_A^S`, which equals the
/// hours-weighted mean of the block costs (asserted below), and its total is
/// `d61_uncapped_objective(c_A^S, c_A^S)`.
///
/// derived: `z_fold − z_per_block = D61_STAGES · L · h_P · (c_A^P − c_B)`.
/// Per stage `z_fold − z = L·h_P·(c_A^S − c_B) + L·h_O·(c_A^S − c_A^O)`, and
/// `L·(h_P + h_O)·c_A^S = L·(h_P·c_A^P + h_O·c_A^O)` reduces it to
/// `L·h_P·(c_A^P − c_B)`.
#[test]
fn d61_per_block_cost_dispatch_and_fold_delta_match_hand_derivation() {
    let per_block_case = d61_thermal_only_case(&[
        (0, None, Some(D61_A_PEAK_COST)),
        (1, None, Some(D61_A_OFFPEAK_COST)),
    ]);
    let (per_block, scenario_results, _summary) = run_with_simulation(per_block_case.path());
    assert!(
        per_block.final_gap.abs() < 1e-6,
        "D61 per-block: gap={:.2e}",
        per_block.final_gap
    );
    assert!(
        (per_block.final_lb - per_block.final_ub).abs() < 1e-6,
        "D61 per-block: LB ({}) must equal UB ({}) to tolerance",
        per_block.final_lb,
        per_block.final_ub
    );
    let per_block_expected = d61_uncapped_objective(D61_A_PEAK_COST, D61_A_OFFPEAK_COST);
    assert!(
        (per_block.final_lb - per_block_expected).abs() < 1e-6,
        "D61 per-block: LB {} must equal the derived {per_block_expected}",
        per_block.final_lb
    );

    let stages = &scenario_results[0].stages;
    assert_eq!(
        stages.len() as f64,
        D61_STAGES,
        "D61: both stages simulated"
    );
    for stage in stages {
        let generation_mw = |thermal_id: i32, block_id: u32| {
            held(all_thermal_block_rows(&stage.thermals)
                .find(|t| t.thermal_id == thermal_id && t.block_id == Some(block_id))
                .unwrap_or_else(|| {
                    panic!(
                        "D61: thermal {thermal_id} row at (stage {}, block {block_id}) must exist",
                        stage.stage_id
                    )
                })
                .generation_mw)
        };
        for (label, thermal_id, block_id, expected_mw) in [
            ("PEAK T-A", 0, 0, 0.0),
            ("PEAK T-B", 1, 0, D61_LOAD_MW),
            ("OFFPEAK T-A", 0, 1, D61_LOAD_MW),
            ("OFFPEAK T-B", 1, 1, 0.0),
        ] {
            let actual_mw = generation_mw(thermal_id, block_id);
            assert!(
                (actual_mw - expected_mw).abs() < 1e-6,
                "D61 stage {}: {label} generation must be {expected_mw} MW, got {actual_mw}",
                stage.stage_id
            );
        }
    }

    let weighted_mean_cost = (D61_PEAK_HOURS * D61_A_PEAK_COST
        + D61_OFFPEAK_HOURS * D61_A_OFFPEAK_COST)
        / (D61_PEAK_HOURS + D61_OFFPEAK_HOURS);
    assert_eq!(
        weighted_mean_cost, D61_A_STAGE_COST,
        "D61: the stage cost must equal the hours-weighted mean of the block costs; the fold \
         delta below assumes it"
    );

    let fold_case = d61_thermal_only_case(&[]);
    let fold = run_deterministic(fold_case.path());
    assert!(
        fold.final_gap.abs() < 1e-6,
        "D61 fold: gap={:.2e}",
        fold.final_gap
    );
    assert!(
        (fold.final_lb - fold.final_ub).abs() < 1e-6,
        "D61 fold: LB ({}) must equal UB ({}) to tolerance",
        fold.final_lb,
        fold.final_ub
    );
    let fold_expected = d61_uncapped_objective(D61_A_STAGE_COST, D61_A_STAGE_COST);
    assert!(
        (fold.final_lb - fold_expected).abs() < 1e-6,
        "D61 fold: LB {} must equal the derived {fold_expected}",
        fold.final_lb
    );

    let expected_delta = D61_STAGES * D61_LOAD_MW * D61_PEAK_HOURS * (D61_A_PEAK_COST - D61_B_COST);
    let actual_delta = fold.final_lb - per_block.final_lb;
    assert!(
        (actual_delta - expected_delta).abs() < 1e-6,
        "D61: fold LB ({}) minus per-block LB ({}) = {actual_delta}, expected the derived \
         {expected_delta}",
        fold.final_lb,
        per_block.final_lb
    );
}

/// D61: block rows that repeat the stage cost build the same stage LPs as the
/// stage cost alone, and the per-block costs do not (the comparison has power).
///
/// The twin trains to the derived total of the stage-cost-only deck, which
/// differs from the per-block total of the other test.
///
/// derived: `d61_uncapped_objective(c_A^S, c_A^S)`
#[test]
fn d61_equal_cost_block_rows_build_the_stage_cost_only_template() {
    use novomodelo_sddp::test_support::{
        assert_all_templates_byte_identical, template_fact_groups,
    };

    let twin_case = d61_thermal_only_case(&[
        (0, None, Some(D61_A_STAGE_COST)),
        (1, None, Some(D61_A_STAGE_COST)),
    ]);
    let fold_case = d61_thermal_only_case(&[]);
    let per_block_case = d61_thermal_only_case(&[
        (0, None, Some(D61_A_PEAK_COST)),
        (1, None, Some(D61_A_OFFPEAK_COST)),
    ]);
    let twin = fresh_setup_with(twin_case.path(), |_| {});
    let fold = fresh_setup_with(fold_case.path(), |_| {});
    let per_block = fresh_setup_with(per_block_case.path(), |_| {});

    assert_all_templates_byte_identical(
        &twin.inputs.stage_data.stage_templates.templates,
        &fold.inputs.stage_data.stage_templates.templates,
        "D61 equal-cost block rows vs stage cost only",
    );
    assert!(
        template_fact_groups(&per_block) != template_fact_groups(&fold),
        "D61: per-block costs must build different stage LPs than the stage cost only"
    );

    let twin_result = run_deterministic(twin_case.path());
    assert!(
        twin_result.final_gap.abs() < 1e-6,
        "D61 twin: gap={:.2e}",
        twin_result.final_gap
    );
    assert!(
        (twin_result.final_lb - twin_result.final_ub).abs() < 1e-6,
        "D61 twin: LB ({}) must equal UB ({}) to tolerance",
        twin_result.final_lb,
        twin_result.final_ub
    );
    let twin_expected = d61_uncapped_objective(D61_A_STAGE_COST, D61_A_STAGE_COST);
    assert!(
        (twin_result.final_lb - twin_expected).abs() < 1e-6,
        "D61 twin: LB {} must equal the derived {twin_expected}",
        twin_result.final_lb
    );
    let per_block_expected = d61_uncapped_objective(D61_A_PEAK_COST, D61_A_OFFPEAK_COST);
    assert!(
        (twin_expected - per_block_expected).abs() > 1.0,
        "D61: the twin's derived value ({twin_expected}) must differ from the per-block one \
         ({per_block_expected})"
    );
}

/// D61: a null block-row cost falls through to the stage cost, per column,
/// inside a row that is present.
///
/// OFFPEAK carries a row that sets `max_generation_mw` to the registry cap
/// and leaves the cost null, so T-A's OFFPEAK cost is the stage cost
/// (`c_A^S < c_B`) and T-A serves OFFPEAK; PEAK keeps its block cost.
///
/// derived: `d61_uncapped_objective(c_A^P, c_A^S)`; a fall-through to the
/// registry cost would give `d61_uncapped_objective(c_A^P, c_A^R)`.
#[test]
fn d61_null_block_cost_falls_through_to_the_stage_cost() {
    let case = d61_thermal_only_case(&[
        (0, None, Some(D61_A_PEAK_COST)),
        (1, Some(D61_UNCAPPED_MW), None),
    ]);
    let (result, scenario_results, _summary) = run_with_simulation(case.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D61 null cost: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - result.final_ub).abs() < 1e-6,
        "D61 null cost: LB ({}) must equal UB ({}) to tolerance",
        result.final_lb,
        result.final_ub
    );
    let expected = d61_uncapped_objective(D61_A_PEAK_COST, D61_A_STAGE_COST);
    assert!(
        (result.final_lb - expected).abs() < 1e-6,
        "D61 null cost: LB {} must equal the derived {expected}",
        result.final_lb
    );

    let registry_fall_through = d61_uncapped_objective(D61_A_PEAK_COST, D61_A_REGISTRY_COST);
    assert!(
        (registry_fall_through - expected).abs() > 1.0,
        "D61: a registry fall-through ({registry_fall_through}) must differ from the stage \
         fall-through ({expected})"
    );

    let stages = &scenario_results[0].stages;
    assert_eq!(
        stages.len() as f64,
        D61_STAGES,
        "D61: both stages simulated"
    );
    for stage in stages {
        for (label, thermal_id, expected_mw) in [("T-A", 0, D61_LOAD_MW), ("T-B", 1, 0.0)] {
            let actual_mw = held(
                all_thermal_block_rows(&stage.thermals)
                    .find(|t| t.thermal_id == thermal_id && t.block_id == Some(1))
                    .unwrap_or_else(|| {
                        panic!(
                            "D61: thermal {thermal_id} row at (stage {}, block 1) must exist",
                            stage.stage_id
                        )
                    })
                    .generation_mw,
            );
            assert!(
                (actual_mw - expected_mw).abs() < 1e-6,
                "D61 stage {}: OFFPEAK {label} generation must be {expected_mw} MW, got \
                 {actual_mw}",
                stage.stage_id
            );
        }
    }
}

/// D61: a block-row cost and a block-row cap on the same row act together in
/// the PEAK block.
///
/// T-A's PEAK row prices it at `c_int < c_B` and caps it at `cap < L`, so T-A
/// runs at its cap and T-B covers the rest. OFFPEAK keeps the cheaper T-A.
///
/// derived: `z_P = cap·h_P·c_int + (L − cap)·h_P·c_B` per stage, and the total
/// is `D61_STAGES · (z_P + L·h_O·min(c_A^O, c_B))`.
#[test]
fn d61_block_cost_and_block_cap_interact_in_peak() {
    let case = d61_thermal_only_case(&[
        (
            0,
            Some(D61_INTERACTION_PEAK_CAP_MW),
            Some(D61_INTERACTION_PEAK_COST),
        ),
        (1, None, Some(D61_A_OFFPEAK_COST)),
    ]);
    let (result, scenario_results, _summary) = run_with_simulation(case.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D61 interaction: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - result.final_ub).abs() < 1e-6,
        "D61 interaction: LB ({}) must equal UB ({}) to tolerance",
        result.final_lb,
        result.final_ub
    );

    let peak_cost = D61_INTERACTION_PEAK_CAP_MW * D61_PEAK_HOURS * D61_INTERACTION_PEAK_COST
        + (D61_LOAD_MW - D61_INTERACTION_PEAK_CAP_MW) * D61_PEAK_HOURS * D61_B_COST;
    let total = D61_STAGES
        * (peak_cost + D61_LOAD_MW * D61_OFFPEAK_HOURS * D61_A_OFFPEAK_COST.min(D61_B_COST));
    assert!(
        (result.final_lb - total).abs() < 1e-6,
        "D61 interaction: LB {} must equal the derived {total}",
        result.final_lb
    );

    let cap_only_cost = D61_LOAD_MW * D61_PEAK_HOURS * D61_A_PEAK_COST.min(D61_B_COST);
    let cost_only_cost = D61_LOAD_MW * D61_PEAK_HOURS * D61_INTERACTION_PEAK_COST.min(D61_B_COST);
    assert!(
        (peak_cost - cap_only_cost).abs() > 1.0 && (peak_cost - cost_only_cost).abs() > 1.0,
        "D61: the PEAK cost ({peak_cost}) must differ from the cap-only ({cap_only_cost}) and \
         cost-only ({cost_only_cost}) values"
    );

    let stages = &scenario_results[0].stages;
    assert_eq!(
        stages.len() as f64,
        D61_STAGES,
        "D61: both stages simulated"
    );
    for stage in stages {
        let peak_row = |thermal_id: i32| {
            all_thermal_block_rows(&stage.thermals)
                .find(|t| t.thermal_id == thermal_id && t.block_id == Some(0))
                .unwrap_or_else(|| {
                    panic!(
                        "D61: thermal {thermal_id} row at (stage {}, block 0) must exist",
                        stage.stage_id
                    )
                })
        };
        let (peak_a, peak_b) = (peak_row(0), peak_row(1));
        assert!(
            (held(peak_a.generation_mw) - D61_INTERACTION_PEAK_CAP_MW).abs() < 1e-6,
            "D61 stage {}: PEAK T-A must run at its cap ({} MW), got {}",
            stage.stage_id,
            D61_INTERACTION_PEAK_CAP_MW,
            held(peak_a.generation_mw)
        );
        assert!(
            (held(peak_b.generation_mw) - (D61_LOAD_MW - D61_INTERACTION_PEAK_CAP_MW)).abs() < 1e-6,
            "D61 stage {}: PEAK T-B must cover the {} MW remainder, got {}",
            stage.stage_id,
            D61_LOAD_MW - D61_INTERACTION_PEAK_CAP_MW,
            held(peak_b.generation_mw)
        );
        let reported_peak_cost = held(peak_a.generation_cost) + held(peak_b.generation_cost);
        assert!(
            (reported_peak_cost - peak_cost).abs() < 1e-6,
            "D61 stage {}: reported PEAK generation cost {reported_peak_cost} must equal the \
             derived {peak_cost}",
            stage.stage_id
        );
    }
}

/// `(slot, slope)` in $/hm³ of every active cut of the pool stage 0 reads, on
/// the study's single storage state. The stored coefficient is the raw `∂Q/∂v`
/// divided by the cost scale factor, so it is multiplied back here; more stored
/// water lowers future cost, so the slope is negative.
fn d61_storage_cut_slopes(setup: &StudySetup) -> Vec<(usize, f64)> {
    let state = setup.stage_state();
    assert_eq!(
        state.storage.len(),
        1,
        "D61: exactly one storage state (H0)"
    );
    let pool0 = &setup.fcf.pools[0];
    assert!(
        pool0.active_count() > 0,
        "D61: pool 0 must hold at least one trained cut to inspect"
    );
    let cost_scale_factor = setup.inputs.stage_data.stage_templates.cost_scale_factor;
    pool0
        .active_cuts()
        .map(|(slot, _intercept, coefficients)| {
            (slot, coefficients[state.storage.start] * cost_scale_factor)
        })
        .collect()
}

/// D61: with the PEAK plant priced per block, the stored-water slope equals
/// that plant's block cost, and the lower bound credits the scarce water at it.
///
/// derived: water-to-energy `ρ / M3S_TO_HM3` MWh per hm³. One hm³ turbined in
/// block `k` is `1/τ_k` m³/s for `h_k` hours, i.e. `ρ·h_k/τ_k = ρ/M3S_TO_HM3`
/// MWh, independent of the block.
///
/// derived: stored slope `−c_A^P · ρ / M3S_TO_HM3` $/hm³. The water displaces
/// T-A's PEAK generation, the marginal plant, whose block cost is `c_A^P`.
///
/// derived: total water energy
/// `E = (V0 + D61_STAGES · I · ζ) · ρ / M3S_TO_HM3` MWh, with
/// `ζ = (h_P + h_O) · M3S_TO_HM3`.
///
/// derived: per-block LB
/// `D61_STAGES · [h_P·(cap·c_B + (L − cap)·c_A^P) + h_O·(cap·c_A^O + (L − cap)·c_B)] − E · c_A^P`.
///
/// Not asserted: the hydro dispatch, the storage trajectory, or any dual other
/// than the cut slope. Water has the same value in both stages, so the stage-0
/// end storage is a tie; the slope is unique at every storage the run visits,
/// because stage 1's value is linear on `[0, V0 + I·ζ]`.
#[test]
#[allow(clippy::assertions_on_constants)]
fn d61_stored_water_value_is_the_peak_block_cost() {
    let zeta = (D61_PEAK_HOURS + D61_OFFPEAK_HOURS) * D61_M3S_TO_HM3;
    let mwh_per_hm3 = D61_PRODUCTIVITY_MW_PER_M3S / D61_M3S_TO_HM3;
    let total_water_hm3 = D61_INITIAL_STORAGE_HM3 + D61_STAGES * D61_INFLOW_M3S * zeta;
    let water_mwh = total_water_hm3 * mwh_per_hm3;

    assert!(
        D61_CAP_MW < D61_LOAD_MW,
        "D61: a cap at or above the load lets one thermal serve every block alone, so the \
         slope and both lower-bound oracles lose the cap split"
    );
    assert!(
        2.0 * D61_CAP_MW >= D61_LOAD_MW,
        "D61: two caps below the load force deficit, so the slope would be the deficit cost"
    );
    assert!(
        D61_DEFICIT_COST > D61_A_PEAK_COST
            && D61_A_PEAK_COST > D61_B_COST
            && D61_B_COST > D61_A_STAGE_COST
            && D61_A_STAGE_COST > D61_A_OFFPEAK_COST,
        "D61: the strict cost order deficit > A-peak > B > A-stage > A-offpeak fixes the \
         merit order every slope and lower-bound oracle assumes"
    );
    assert!(
        water_mwh < (D61_LOAD_MW - D61_CAP_MW) * D61_PEAK_HOURS,
        "D61: water ({water_mwh} MWh) must stay below the PEAK shortfall so the displaced \
         PEAK plant is interior in every stage, else the slope drops below its block cost"
    );
    assert!(
        total_water_hm3 / (D61_PEAK_HOURS * D61_M3S_TO_HM3) < D61_MAX_TURBINED_M3S,
        "D61: a binding turbine cap would put the water value off the PEAK cost"
    );
    assert!(
        D61_INITIAL_STORAGE_HM3 + D61_INFLOW_M3S * zeta < D61_MAX_STORAGE_HM3,
        "D61: a full reservoir would make the stored-water value zero"
    );
    assert!(
        ((D61_PEAK_HOURS * D61_A_PEAK_COST + D61_OFFPEAK_HOURS * D61_A_OFFPEAK_COST)
            / (D61_PEAK_HOURS + D61_OFFPEAK_HOURS)
            - D61_A_STAGE_COST)
            .abs()
            < 1e-9,
        "D61: the fold cost must be the hours-weighted mean of the block costs, so the \
         per-block and fold lower bounds differ only through the merit order"
    );

    let expected_slope = -D61_A_PEAK_COST * mwh_per_hm3;
    let per_block_lb = D61_STAGES
        * (D61_PEAK_HOURS
            * (D61_CAP_MW * D61_B_COST + (D61_LOAD_MW - D61_CAP_MW) * D61_A_PEAK_COST)
            + D61_OFFPEAK_HOURS
                * (D61_CAP_MW * D61_A_OFFPEAK_COST + (D61_LOAD_MW - D61_CAP_MW) * D61_B_COST))
        - water_mwh * D61_A_PEAK_COST;

    let (setup, _system, result) = run_deterministic_with_setup(Path::new(D61_CASE));
    assert!(
        result.final_gap.abs() < 1e-6,
        "D61 per-block: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - result.final_ub).abs() < 1e-6,
        "D61 per-block: LB ({}) must equal UB ({}) to tolerance",
        result.final_lb,
        result.final_ub
    );
    assert!(
        (result.final_lb - per_block_lb).abs() < 1e-6,
        "D61 per-block: LB {} must equal the derived {per_block_lb}",
        result.final_lb
    );

    for (slot, slope) in d61_storage_cut_slopes(&setup) {
        assert!(
            slope < 0.0,
            "D61 per-block: more stored water must lower future cost; pool-0 slot {slot} \
             slope {slope}"
        );
        assert!(
            (slope - expected_slope).abs() < 1e-6,
            "D61 per-block: pool-0 slot {slot} slope {slope} must equal the PEAK block cost \
             value {expected_slope} $/hm3"
        );
    }
}

/// D61: the non-degeneracy twin of the stored-water oracle. With only T-A's
/// stage cost, the same water displaces the substitute plant T-B, so the slope
/// takes a different, separately derived value.
///
/// derived: stored slope `−c_B · ρ / M3S_TO_HM3` $/hm³, with `ρ / M3S_TO_HM3`
/// and `E` as in `d61_stored_water_value_is_the_peak_block_cost`. Under the
/// fold T-A costs `c_A^S < c_B` in every block, so T-A covers its cap and T-B
/// the remainder; the water displaces T-B.
///
/// derived: fold LB
/// `D61_STAGES · (h_P + h_O) · (cap·c_A^S + (L − cap)·c_B) − E · c_B`.
///
/// Not asserted: the PEAK/OFFPEAK split of the water, a tie under the fold.
#[test]
fn d61_stored_water_value_under_the_stage_cost_fold_is_the_substitute_cost() {
    let zeta = (D61_PEAK_HOURS + D61_OFFPEAK_HOURS) * D61_M3S_TO_HM3;
    let mwh_per_hm3 = D61_PRODUCTIVITY_MW_PER_M3S / D61_M3S_TO_HM3;
    let water_mwh = (D61_INITIAL_STORAGE_HM3 + D61_STAGES * D61_INFLOW_M3S * zeta) * mwh_per_hm3;
    let expected_slope = -D61_B_COST * mwh_per_hm3;
    let per_block_slope = -D61_A_PEAK_COST * mwh_per_hm3;
    let fold_lb = D61_STAGES
        * (D61_PEAK_HOURS + D61_OFFPEAK_HOURS)
        * (D61_CAP_MW * D61_A_STAGE_COST + (D61_LOAD_MW - D61_CAP_MW) * D61_B_COST)
        - water_mwh * D61_B_COST;
    assert!(
        (expected_slope - per_block_slope).abs() > 1.0,
        "D61: the fold slope ({expected_slope}) must differ from the per-block slope \
         ({per_block_slope}) for the twin to discriminate"
    );

    let case = copy_case_dir(Path::new(D61_CASE));
    let rows: Vec<ThermalBoundRow> = (0..D61_STAGES as i32)
        .map(|stage_id| ThermalBoundRow {
            thermal_id: 0,
            stage_id,
            block_id: None,
            max_generation_mw: None,
            cost_per_mwh: Some(D61_A_STAGE_COST),
        })
        .collect();
    write_thermal_bound_rows(
        &case.path().join("constraints/thermal_bounds.parquet"),
        &rows,
    );

    let (setup, _system, result) = run_deterministic_with_setup(case.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D61 fold: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - result.final_ub).abs() < 1e-6,
        "D61 fold: LB ({}) must equal UB ({}) to tolerance",
        result.final_lb,
        result.final_ub
    );
    assert!(
        (result.final_lb - fold_lb).abs() < 1e-6,
        "D61 fold: LB {} must equal the derived {fold_lb}",
        result.final_lb
    );

    for (slot, slope) in d61_storage_cut_slopes(&setup) {
        assert!(
            slope < 0.0,
            "D61 fold: more stored water must lower future cost; pool-0 slot {slot} slope {slope}"
        );
        assert!(
            (slope - expected_slope).abs() < 1e-6,
            "D61 fold: pool-0 slot {slot} slope {slope} must equal the substitute cost value \
             {expected_slope} $/hm3"
        );
    }
}

// Costs are $/MWh and equal the committed d63 deck's values.
const D63_CASE: &str = "../../examples/deterministic/d63-stage-varying-deficit";
const D63_THERMAL_MW: f64 = 30.0;
const D63_THERMAL_COST: f64 = 10.0;
const D63_LOAD_MW: f64 = 50.0;
const D63_ENTITY_DEPTH_MW: f64 = 10.0;
const D63_STAGE_KEY_DEPTH_MW: f64 = 0.0;
const D63_BLOCK_KEY_DEPTH_MW: f64 = 18.0;
const D63_SEG0_COST: f64 = 500.0;
const D63_SEG1_COST: f64 = 5000.0;
const D63_STAGE0_HOURS: f64 = 730.0;
const D63_PEAK_HOURS: f64 = 240.0;
const D63_OFFPEAK_HOURS: f64 = 490.0;
const D63_REL_TOL: f64 = 1e-9;
/// derived: stage 1 holds the PEAK and OFFPEAK blocks.
const D63_STAGE1_HOURS: f64 = D63_PEAK_HOURS + D63_OFFPEAK_HOURS;

/// derived: `g(d) = 500·d + 5000·(20 − d)`, the deficit part of `f(d)`; the thermal serves its
/// full 30 MW, so the deficit is `load − thermal = 20` MW and `d` MW of it sit in segment 0.
const fn d63_deficit_per_hour(depth_mw: f64) -> f64 {
    D63_SEG0_COST * depth_mw + D63_SEG1_COST * (D63_LOAD_MW - D63_THERMAL_MW - depth_mw)
}

/// derived: `f(d) = 30·10 + 500·d + 5000·(20 − d)`.
const fn d63_cost_per_hour(depth_mw: f64) -> f64 {
    D63_THERMAL_MW * D63_THERMAL_COST + d63_deficit_per_hour(depth_mw)
}

/// derived: stage 0 prices every hour at the entity curve, `730·g(10)`.
const D63_STAGE0_DEFICIT_COST: f64 = D63_STAGE0_HOURS * d63_deficit_per_hour(D63_ENTITY_DEPTH_MW);
/// derived: stage 1 prices PEAK at the block key and OFFPEAK at the stage key,
/// `240·g(18) + 490·g(0)`.
const D63_STAGE1_DEFICIT_COST: f64 = D63_PEAK_HOURS * d63_deficit_per_hour(D63_BLOCK_KEY_DEPTH_MW)
    + D63_OFFPEAK_HOURS * d63_deficit_per_hour(D63_STAGE_KEY_DEPTH_MW);
/// derived: `730·f(10) + 240·f(18) + 490·f(0)`.
const D63_EXPECTED_COST: f64 = D63_STAGE0_HOURS * d63_cost_per_hour(D63_ENTITY_DEPTH_MW)
    + D63_PEAK_HOURS * d63_cost_per_hour(D63_BLOCK_KEY_DEPTH_MW)
    + D63_OFFPEAK_HOURS * d63_cost_per_hour(D63_STAGE_KEY_DEPTH_MW);

fn d63_stage_deficit_costs(
    scenario_results: &[novomodelo_sddp::SimulationScenarioResult],
) -> [f64; 2] {
    [0, 1].map(|stage| {
        scenario_results[0].stages[stage]
            .costs
            .iter()
            .find(|cost| cost.block_id.is_none())
            .unwrap_or_else(|| panic!("D63: stage {stage} cost row must exist"))
            .deficit_cost
    })
}

/// A bus deficit curve overridden per stage and per block prices each hour at the curve of its
/// own key: the trained bound and each stage's simulated deficit cost equal the closed form,
/// and none of the listed mistakes would reproduce it.
#[test]
fn d63_override_deck_matches_closed_form_oracle() {
    let (result, scenario_results, _summary) = run_with_simulation(Path::new(D63_CASE));

    assert_cost(
        result.final_lb,
        D63_EXPECTED_COST,
        D63_REL_TOL * D63_EXPECTED_COST.abs(),
        "D63 LB",
    );
    assert_cost(
        result.final_lb,
        result.final_ub,
        D63_REL_TOL * result.final_ub.abs(),
        "D63 LB vs UB",
    );
    let [stage0, stage1] = d63_stage_deficit_costs(&scenario_results);
    assert_cost(
        stage0,
        D63_STAGE0_DEFICIT_COST,
        D63_REL_TOL * D63_STAGE0_DEFICIT_COST.abs(),
        "D63 stage 0 deficit cost",
    );
    assert_cost(
        stage1,
        D63_STAGE1_DEFICIT_COST,
        D63_REL_TOL * D63_STAGE1_DEFICIT_COST.abs(),
        "D63 stage 1 deficit cost",
    );

    let entity = d63_cost_per_hour(D63_ENTITY_DEPTH_MW);
    let stage_key = d63_cost_per_hour(D63_STAGE_KEY_DEPTH_MW);
    let block_key = d63_cost_per_hour(D63_BLOCK_KEY_DEPTH_MW);
    let (h0, h1) = (D63_STAGE0_HOURS, D63_STAGE1_HOURS);
    let (peak, offpeak) = (D63_PEAK_HOURS, D63_OFFPEAK_HOURS);
    let vectors: [(&str, f64, f64); 8] = [
        (
            "the correct costs",
            h0 * entity,
            peak * block_key + offpeak * stage_key,
        ),
        ("override ignored", h0 * entity, h1 * entity),
        ("block rows ignored", h0 * entity, h1 * stage_key),
        (
            "stage row ignored",
            h0 * entity,
            peak * block_key + offpeak * entity,
        ),
        (
            "block row applied to every block",
            h0 * entity,
            h1 * block_key,
        ),
        (
            "block row on the wrong block",
            h0 * entity,
            peak * stage_key + offpeak * block_key,
        ),
        (
            "stage row leaks into stage 0",
            h0 * stage_key,
            peak * block_key + offpeak * stage_key,
        ),
        ("stage index shifted", h0 * block_key, h1 * entity),
    ];
    for (i, &(name, stage0_cost, stage1_cost)) in vectors.iter().enumerate() {
        for &(other, other_stage0_cost, other_stage1_cost) in &vectors[i + 1..] {
            assert!(
                (stage0_cost - other_stage0_cost).abs() > 1.0
                    || (stage1_cost - other_stage1_cost).abs() > 1.0,
                "D63: the oracle cannot tell \"{name}\" ({stage0_cost}, {stage1_cost}) from \
                 \"{other}\" ({other_stage0_cost}, {other_stage1_cost})"
            );
        }
    }
}

/// The same deck without its override file prices every hour at the entity curve, so it trains
/// to the single-block total of d09 and each stage's deficit cost is that of its own hours.
#[test]
fn d63_twin_without_override_reproduces_d09() {
    let case = copy_case_dir(Path::new(D63_CASE));
    std::fs::remove_file(
        case.path()
            .join("constraints/penalty_overrides_bus_deficit.parquet"),
    )
    .expect("D63 twin: the deck must carry the override file this test removes");

    let (result, scenario_results, _summary) = run_with_simulation(case.path());

    assert_cost(
        result.final_lb,
        D09_EXPECTED_COST,
        D63_REL_TOL * D09_EXPECTED_COST.abs(),
        "D63 twin LB",
    );
    let entity_deficit_per_hour = d63_deficit_per_hour(D63_ENTITY_DEPTH_MW);
    let stage_hours = [D63_STAGE0_HOURS, D63_STAGE1_HOURS];
    let costs = d63_stage_deficit_costs(&scenario_results);
    for (stage, (cost, hours)) in costs.into_iter().zip(stage_hours).enumerate() {
        let expected = hours * entity_deficit_per_hour;
        assert_cost(
            cost,
            expected,
            D63_REL_TOL * expected.abs(),
            &format!("D63 twin stage {stage} deficit cost"),
        );
    }
}

/// D53: a per-cell min-turbine floor genuinely BINDS under water starvation —
/// the behavioral fixture for the per-cell min-floor reversal (spec §7.9,
/// `.claude/rules/sddp.md`'s min-floor contract).
///
/// Same split-plant topology as D51 (one FPHA hydro, unit group 0 on bus 0 /
/// cell A with no floor, unit group 1 on bus 1 / cell B with
/// `min_turbined_m3s = 27.0`), but WITHOUT D51's max-side group-bounds
/// overrides, and with deliberately low inflow (`3.0`/`2.0 m3/s` at stages
/// 0/1) so the reservoir cannot sustain cell B's floor: total available
/// water is `120.0 hm3` (initial storage) `+ (3.0 + 2.0) * 730 * 0.0036 hm3`
/// (inflow) `= 133.14 hm3`, while cell B's floor alone demands
/// `27.0 * 730 * 0.0036 * 2 = 141.9 hm3` over the two stages — a shortfall
/// that cannot be closed even with cell A turbining nothing (cell A has no
/// floor and is economically free to do so). This is genuine water
/// starvation, not a structural cap: cell B's own `max_turbined_m3s` stays
/// `28.0` at every stage, strictly above the `27.0` floor, so the shortfall
/// below can only come from insufficient water, never an unreachable column
/// bound.
///
/// `final_lb == final_ub` to within `1e-6` (both backends observed
/// bit-identical); pinned at the observed converged value, matching the
/// established pattern for structurally complex FPHA fixtures (D31, D40,
/// D42, D51) — the FPHA plane's storage term couples the two stages, so this
/// case is not hand-derived symbolically. What IS hand-derived and asserted
/// directly is the min-floor contract itself: cell B's actual turbined flow
/// plus its slack reaches EXACTLY the declared floor every block, storage is
/// fully drained to `0.0` by the terminal stage (proving water scarcity, not
/// a capacity artifact), and each stage's `turbined_violation_cost` equals
/// `shortfall * turbined_violation_below_cost * block_hours` — "penalty =
/// shortfall × plant price" — computed from the SAME observed slack the
/// floor assertion above uses, read straight off `SimulationCostResult`
/// rather than re-derived.
#[test]
fn d53_hydro_cell_min_floor_binds_under_water_starvation() {
    const FLOOR_M3S: f64 = 27.0;
    const TURBINED_VIOLATION_BELOW_COST: f64 = 10_000.0;
    const PEAK_HOURS: f64 = 200.0;
    const OFFPEAK_HOURS: f64 = 530.0;
    const STAGE1_HOURS: f64 = 730.0;

    let case_dir = Path::new("../../examples/deterministic/d53-hydro-cell-min-floor");
    let (result, scenario_results, _summary) = run_with_simulation(case_dir);

    assert!(
        result.final_gap.abs() < 1e-6,
        "D53: gap={:.2e}",
        result.final_gap
    );
    assert!(
        (result.final_lb - result.final_ub).abs() < 1e-6,
        "D53: LB ({}) must equal UB ({}) to tolerance",
        result.final_lb,
        result.final_ub
    );
    assert!(
        result.iterations <= 10,
        "D53: iterations={}",
        result.iterations
    );
    assert_cost(result.final_lb, 40_373_560.917_320_274, 1.0, "D53");

    assert_eq!(
        scenario_results.len(),
        1,
        "D53: exactly 1 simulated scenario"
    );
    let scenario = &scenario_results[0];
    assert_eq!(scenario.stages.len(), 2, "D53: exactly 2 stages");

    let mut checked_blocks = 0_usize;
    for stage in &scenario.stages {
        assert_eq!(
            stage.costs.len(),
            1,
            "D53 stage {}: one stage-level cost aggregate",
            stage.stage_id
        );
        let mut expected_turbined_violation_cost = 0.0_f64;

        for h in all_hydro_block_rows(&stage.hydros) {
            assert_eq!(h.hydro_id, 0, "D53: the only hydro is H0");
            let hours = match (stage.stage_id, h.block_id) {
                (0, Some(0)) => PEAK_HOURS,
                (0, Some(1)) => OFFPEAK_HOURS,
                (1, Some(0)) => STAGE1_HOURS,
                other => panic!("D53: unexpected (stage, block) {other:?}"),
            };

            // The floor genuinely binds: actual turbined flow is strictly
            // below the declared floor, and the slack picks up exactly the
            // difference (the soft row's `q_c + slack_c >= floor` holds as an
            // equality at the cost-minimizing optimum).
            assert!(
                held(h.turbined_m3s) < FLOOR_M3S - 1e-6,
                "D53 stage {} block {:?}: turbined ({}) must fall strictly below the \
                 {FLOOR_M3S} m3/s floor — the fixture's whole point is that it starves",
                stage.stage_id,
                h.block_id,
                held(h.turbined_m3s)
            );
            assert!(
                held(h.turbined_slack_m3s) > 1e-6,
                "D53 stage {} block {:?}: turbined_slack ({}) must be strictly positive \
                 — the floor must be active, not merely declared",
                stage.stage_id,
                h.block_id,
                held(h.turbined_slack_m3s)
            );
            assert!(
                (held(h.turbined_m3s) + held(h.turbined_slack_m3s) - FLOOR_M3S).abs() < 1e-6,
                "D53 stage {} block {:?}: turbined ({}) + slack ({}) must reach the \
                 {FLOOR_M3S} m3/s floor exactly",
                stage.stage_id,
                h.block_id,
                held(h.turbined_m3s),
                held(h.turbined_slack_m3s)
            );
            assert_eq!(
                held(h.generation_slack_mw),
                0.0,
                "D53 stage {} block {:?}: the generation floor is declared 0.0 and must \
                 stay inert — only the turbined floor is exercised by this fixture",
                stage.stage_id,
                h.block_id
            );

            expected_turbined_violation_cost +=
                held(h.turbined_slack_m3s) * TURBINED_VIOLATION_BELOW_COST * hours;
            checked_blocks += 1;
        }

        // "Penalty = shortfall × plant price": the stage's reported
        // turbined-violation cost equals the SAME slack values asserted
        // above, priced at the plant's declared `turbined_violation_below_cost`
        // (10000.0, `penalties.json`) for each block's own hours — never
        // divided by the plant's cell count (there is only one floor-bearing
        // cell here, so a `1/|cells|` apportionment bug would still show up
        // as a factor-of-2 understatement against cell A's own zero floor
        // contributing nothing).
        assert!(
            (stage.costs[0].turbined_violation_cost - expected_turbined_violation_cost).abs()
                < 1e-3,
            "D53 stage {}: reported turbined_violation_cost ({}) must equal shortfall * \
             price * hours ({expected_turbined_violation_cost})",
            stage.stage_id,
            stage.costs[0].turbined_violation_cost
        );
        assert_eq!(
            stage.costs[0].generation_violation_cost, 0.0,
            "D53 stage {}: the generation floor is inert, so its violation cost must be 0.0",
            stage.stage_id
        );

        // Storage is fully drained by the terminal stage: the shortfall above
        // is genuine water starvation, not a structural cap set below the
        // floor (cell B's own max_turbined_m3s stays 28.0 > 27.0 throughout).
        if stage.stage_id == 1 {
            assert_eq!(
                hydro_stage_value(&stage.hydros, 0, |h| h.storage_final_hm3),
                0.0,
                "D53: storage must be fully drained by the terminal stage, proving the \
                 floor's shortfall comes from water scarcity, not an unreachable cap"
            );
        }

        // Cell A (bus 0) carries no floor and is economically free to turbine
        // nothing, ceding all available water to cell B (bus 1) — confirming
        // the plant-level slack summed above is entirely cell B's own, never
        // apportioned across the plant's two cells.
        for hb in &stage.hydro_bus_generation {
            if hb.bus_id == 0 {
                assert!(
                    hb.turbined_m3s.abs() < 1e-6,
                    "D53 stage {} block {:?}: cell A (bus 0) must turbine ~0.0, got {}",
                    stage.stage_id,
                    hb.block_id,
                    hb.turbined_m3s
                );
            }
        }
    }
    assert_eq!(
        checked_blocks, 3,
        "D53: 2 blocks at stage 0 + 1 at stage 1 = 3 (stage, block) pairs"
    );
}

/// derived: Σ_t (c_th·L + c_s·spill_t)·H, where stage 0 spills the inflow
/// above the free volume (V_max − V_0)/(H·k) and the full stage 1 spills all of it.
fn d57_closed_form_total_cost() -> f64 {
    const HOURS: f64 = 730.0;
    const HM3_PER_M3S_HOUR: f64 = 0.0036;
    const LOAD_MW: f64 = 80.0;
    const THERMAL_COST: f64 = 50.0;
    const SPILLAGE_COST: f64 = 0.01;
    const V_INIT_HM3: f64 = 100.0;
    const V_MAX_HM3: f64 = 200.0;
    const INFLOW_M3S: [f64; 2] = [40.0, 10.0];

    let spill_m3s = [
        INFLOW_M3S[0] - (V_MAX_HM3 - V_INIT_HM3) / (HOURS * HM3_PER_M3S_HOUR),
        INFLOW_M3S[1],
    ];
    spill_m3s
        .iter()
        .map(|spill| (THERMAL_COST * LOAD_MW + SPILLAGE_COST * spill) * HOURS)
        .sum()
}

/// D57: a computed-FPHA hydro with no turbine capacity resolves to zero
/// productivity instead of aborting the fit, and is reported as a constant
/// plant. The thermal serves the whole load; the reservoir fills to its cap and
/// spills only the inflow it cannot hold.
#[test]
fn d57_computed_fpha_without_turbine_capacity_trains_at_zero_generation() {
    let case_dir = Path::new("../../examples/deterministic/d57-fpha-zero-turbine-capacity");
    let system = novomodelo_io::load_case(case_dir).expect("load_case must succeed");
    let hydro_models = prepare_hydro_models(&system, case_dir, false)
        .expect("a hydro with no turbine capacity must not abort the fit");
    let summary = novomodelo_sddp::build_hydro_model_summary(&hydro_models, &system);
    assert_eq!(
        (summary.n_constant, summary.n_fpha),
        (1, 0),
        "D57: the plant must be reported as constant, not FPHA"
    );
    // derived: max_turbined_m3s and max_generation_mw are 0 at both stages, and no
    // minimum is declared.
    assert_eq!(
        summary.frozen_turbining,
        vec![FrozenTurbiningHydro {
            hydro_id: EntityId(0),
            name: "H0-Degenerate".to_string(),
            no_capacity_stage_ids: vec![0, 1],
            partial_capacity_stage_ids: Vec::new(),
            dropped_floors: Vec::new(),
        }],
        "D57: the plant must be frozen at both stages with no floor dropped"
    );

    let result = run_deterministic(case_dir);
    assert!(
        result.final_gap.abs() < 1e-6,
        "D57: gap={:.2e}",
        result.final_gap
    );
    assert_cost(result.final_lb, d57_closed_form_total_cost(), 1e-2, "D57");
}

/// D57 with `max_turbined_m3s` 50 and `max_generation_mw` 0 on the plant and its
/// group: the plant has no generation capacity, so it spills at the D57 closed
/// form instead of turbining at 0 MW. Its `max_generation_mw` 50 twin turbines
/// the thermal's load off, which the closed form does not allow.
#[test]
fn d57_capacity_without_generation_spills_at_the_closed_form() {
    let tmp = copy_case_dir(Path::new(
        "../../examples/deterministic/d57-fpha-zero-turbine-capacity",
    ));
    let set_limits = |max_turbined_m3s: f64, max_generation_mw: f64| {
        edit_json(&tmp.path().join("system/hydros.json"), |v| {
            let hydro = &mut v["hydros"][0];
            let limits = [
                ("max_turbined_m3s", max_turbined_m3s),
                ("max_generation_mw", max_generation_mw),
            ];
            for (key, value) in limits {
                hydro["generation"][key] = serde_json::json!(value);
                hydro["unit_groups"][0][key] = serde_json::json!(value);
            }
        });
    };

    set_limits(50.0, 0.0);
    let system = novomodelo_io::load_case(tmp.path()).expect("load_case must succeed");
    let hydro_models = prepare_hydro_models(&system, tmp.path(), false)
        .expect("a hydro with no generation capacity must not abort the fit");
    let summary = novomodelo_sddp::build_hydro_model_summary(&hydro_models, &system);
    assert_eq!(
        (summary.n_constant, summary.n_fpha),
        (1, 0),
        "D57 spill: the plant must be reported as constant, not FPHA"
    );
    let result = run_deterministic(tmp.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D57 spill: gap={:.2e}",
        result.final_gap
    );
    assert_cost(
        result.final_lb,
        d57_closed_form_total_cost(),
        1e-2,
        "D57 spill",
    );

    set_limits(50.0, 50.0);
    let twin = run_deterministic(tmp.path());
    assert!(
        twin.final_lb <= d57_closed_form_total_cost() - 1.0,
        "D57 spill twin: a plant with generation capacity must undercut the closed form \
         of the spilling plant, got {} against {}",
        twin.final_lb,
        d57_closed_form_total_cost()
    );
}

/// D57 switched to `source: "precomputed"` with the hyperplanes its computed run
/// exports — none, so no `fpha_hyperplanes.parquet` — trains at the computed cost.
#[test]
fn d57_precomputed_round_trip_trains_at_the_computed_cost() {
    let computed_dir = Path::new("../../examples/deterministic/d57-fpha-zero-turbine-capacity");
    let computed_system = novomodelo_io::load_case(computed_dir).expect("load_case must succeed");
    let computed_models = prepare_hydro_models(&computed_system, computed_dir, false)
        .expect("prepare_hydro_models must succeed");
    assert!(
        computed_models.fpha_export_rows.is_empty(),
        "D57: a plant with no turbine capacity exports no hyperplanes"
    );
    let computed = run_deterministic(computed_dir);

    let tmp = copy_case_dir(computed_dir);
    switch_fpha_source_to_precomputed(tmp.path());
    assert!(!tmp.path().join("system/fpha_hyperplanes.parquet").exists());

    let system =
        novomodelo_io::load_case(tmp.path()).expect("load_case must accept the precomputed copy");
    let hydro_models = prepare_hydro_models(&system, tmp.path(), false)
        .expect("a precomputed plant with no turbine capacity needs no hyperplanes");
    let summary = novomodelo_sddp::build_hydro_model_summary(&hydro_models, &system);
    assert_eq!(
        (summary.n_constant, summary.n_fpha),
        (1, 0),
        "D57 precomputed: the plant must be reported as constant, not FPHA"
    );
    assert_eq!(
        hydro_models.provenance.production_sources,
        vec![(
            EntityId::from(0),
            novomodelo_sddp::ProductionModelSource::NoTurbineCapacity
        )]
    );

    let result = run_deterministic(tmp.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "D57 precomputed: gap={:.2e}",
        result.final_gap
    );
    assert_cost(result.final_lb, computed.final_lb, 1e-2, "D57 precomputed");
}

/// Sets hydro 0's FPHA source to `precomputed` in the case's
/// `system/hydro_production_models.json`.
fn switch_fpha_source_to_precomputed(case_dir: &Path) {
    edit_json(
        &case_dir.join("system/hydro_production_models.json"),
        |models| {
            models["production_models"][0]["stage_ranges"][0]["fpha_config"]["source"] =
                serde_json::Value::from("precomputed");
        },
    );
}

/// Lowers every plane's LP intercept `kappa * gamma_0` by one shared δ, so that
/// a plane with `gamma_v >= 0` is at most `-margin_mw` at `q = 0`, `s = 0` and any
/// storage in `[0, v_max_hm3]`.
fn shift_planes_below_zero_at_zero_turbining(
    rows: &mut [FphaHyperplaneRow],
    v_max_hm3: f64,
    margin_mw: f64,
) {
    let delta = margin_mw
        + rows
            .iter()
            .map(|row| row.kappa * row.gamma_0 + row.gamma_v * v_max_hm3)
            .fold(f64::NEG_INFINITY, f64::max);
    for row in rows {
        row.gamma_0 -= delta / row.kappa;
    }
}

/// D07 with its computed planes shifted below zero at zero turbining, read back
/// as `precomputed`, and its plant lowered to 0 MW at both stages by
/// `hydro_bounds`: the declared limits keep the fit FPHA, and the stage gate
/// leaves the plant Dormant.
///
/// derived: a Dormant plant produces nothing, so the thermal serves the load and
/// the reservoir takes the D57 spill path ([`d57_closed_form_total_cost`]).
///
/// characterization: the same shifted copy without `hydro_bounds` trains away
/// from that closed form; its direction depends on the shifted planes.
#[test]
fn dormant_fpha_plant_trains_at_the_d57_closed_form() {
    const V_MAX_HM3: f64 = 200.0;
    const MARGIN_MW: f64 = 10.0;

    let d07_dir = Path::new("../../examples/deterministic/d07-fpha-computed");
    let d07_system = novomodelo_io::load_case(d07_dir).expect("load_case must accept D07");
    let mut planes = prepare_hydro_models(&d07_system, d07_dir, false)
        .expect("prepare_hydro_models must fit D07")
        .fpha_export_rows;
    assert!(
        !planes.is_empty(),
        "D07: the computed fit exports no hyperplane, so the power guard has nothing to check"
    );
    shift_planes_below_zero_at_zero_turbining(&mut planes, V_MAX_HM3, MARGIN_MW);

    let shifted_precomputed_copy = || {
        let tmp = copy_case_dir(d07_dir);
        write_fpha_hyperplanes(&tmp.path().join("system/fpha_hyperplanes.parquet"), &planes)
            .expect("write fpha_hyperplanes.parquet");
        switch_fpha_source_to_precomputed(tmp.path());
        tmp
    };

    let dormant = shifted_precomputed_copy();
    let written = parse_fpha_hyperplanes(&dormant.path().join("system/fpha_hyperplanes.parquet"))
        .expect("parse fpha_hyperplanes.parquet");
    assert_eq!(
        written.len(),
        planes.len(),
        "fpha_hyperplanes.parquet row count"
    );
    for row in &written {
        for storage_hm3 in [0.0, V_MAX_HM3] {
            let power_at_zero_turbining = row.kappa * row.gamma_0 + row.gamma_v * storage_hm3;
            assert!(
                power_at_zero_turbining <= -MARGIN_MW,
                "plane {} at storage {storage_hm3}: {power_at_zero_turbining} MW at q = 0 is not \
                 below -{MARGIN_MW}",
                row.plane_id
            );
        }
        assert!(
            row.gamma_s <= 0.0,
            "plane {}: gamma_s {} > 0 lifts the plane with spillage",
            row.plane_id,
            row.gamma_s
        );
    }

    let constraints_dir = dormant.path().join("constraints");
    std::fs::create_dir(&constraints_dir).expect("create constraints/");
    write_plant_bounds(
        &constraints_dir.join("hydro_bounds.parquet"),
        &[0, 1].map(|stage_id| PlantBoundsRow {
            stage_id,
            block_id: None,
            max_generation_mw: Some(0.0),
            max_turbined_m3s: Some(50.0),
        }),
    );

    let system = novomodelo_io::load_case(dormant.path())
        .expect("load_case must accept the 0 MW hydro_bounds rows");
    let hydro_models = prepare_hydro_models(&system, dormant.path(), false)
        .expect("prepare_hydro_models must read the shifted fpha_hyperplanes.parquet");
    let summary = novomodelo_sddp::build_hydro_model_summary(&hydro_models, &system);
    assert_eq!(
        (summary.n_constant, summary.n_fpha),
        (0, 1),
        "Dormant D07: the declared limits keep the plant FPHA"
    );

    let result = run_deterministic(dormant.path());
    assert!(
        result.final_gap.abs() < 1e-6,
        "Dormant D07: gap={:.2e}",
        result.final_gap
    );
    assert_cost(
        result.final_lb,
        d57_closed_form_total_cost(),
        1e-2,
        "Dormant D07",
    );

    let twin_lb = run_deterministic(shifted_precomputed_copy().path()).final_lb;
    assert!(
        (twin_lb - d57_closed_form_total_cost()).abs() > 1.0,
        "Dormant D07 twin: a plant with capacity must not train at the closed form {}, got {twin_lb}",
        d57_closed_form_total_cost()
    );
}

/// D07's computed planes, read back as `precomputed` under the same `fpha_config`,
/// raise no zero-turbining warning although some fall below 0 MW once the plant
/// spills; the twin shifts them below zero at zero flow and proves the check live.
/// The sloped tailrace makes spillage matter, and the fitting window from 50 hm³
/// puts the storage the check reads above `min_storage_hm3`.
#[test]
fn computed_fpha_planes_round_trip_without_a_zero_turbining_warning() {
    /// derived: D07's `min_storage_hm3`.
    const MIN_STORAGE_HM3: f64 = 0.0;
    /// derived: the edited fitting window's `volume_min_hm3`.
    const V_MIN_HM3: f64 = 50.0;
    /// derived: twice `max_turbined_m3s` 50, with no inflow history and no
    /// `spillage_fit_max_m3s`.
    const S_MAX_M3S: f64 = 100.0;
    const ZERO_TURBINING_PREFIX: &str = "FPHA plane below zero at zero turbining:";
    /// derived: after the shift every plane is <= -10 MW at q = s = 0 for storage in
    /// [0, 200], so all 22 pairs fall below 0 at the window's v_min.
    const SHIFTED_PAIRS: &str = "Hydro \"H0\" (id=0) -- 22 (stage, plane) pair(s) at stages 0-1";
    const SHIFTED_STORAGE: &str = "storage 50 hm³)";

    let d07_dir = Path::new("../../examples/deterministic/d07-fpha-computed");
    let fit_sloped_tailrace_copy = || {
        let copy = copy_case_dir(d07_dir);
        edit_json(&copy.path().join("system/hydros.json"), |hydros| {
            hydros["hydros"][0]["tailrace"] =
                serde_json::json!({"type": "polynomial", "coefficients": [300.0, 0.1]});
        });
        edit_json(
            &copy.path().join("system/hydro_production_models.json"),
            |models| {
                let fpha_config =
                    &mut models["production_models"][0]["stage_ranges"][0]["fpha_config"];
                fpha_config["fitting_window"] = serde_json::json!({"volume_min_hm3": V_MIN_HM3});
            },
        );
        let system = novomodelo_io::load_case(copy.path())
            .expect("load_case must accept the edited D07 copy");
        let rows = prepare_hydro_models(&system, copy.path(), false)
            .expect("prepare_hydro_models must fit the edited D07 copy")
            .fpha_export_rows;
        (copy, rows)
    };
    let write_as_precomputed = |case_dir: &Path, rows: &[FphaHyperplaneRow]| {
        write_fpha_hyperplanes(&case_dir.join("system/fpha_hyperplanes.parquet"), rows)
            .expect("write fpha_hyperplanes.parquet");
        switch_fpha_source_to_precomputed(case_dir);
    };
    let zero_turbining_warnings = |case_dir: &Path| -> Vec<String> {
        let (_, report) = novomodelo_io::validate_case(case_dir)
            .expect("validate_case must accept the precomputed D07 copy");
        report
            .warnings
            .into_iter()
            .map(|warning| warning.message)
            .filter(|message| message.starts_with(ZERO_TURBINING_PREFIX))
            .collect()
    };
    let below_zero_at = |row: &FphaHyperplaneRow, storage_hm3: f64, spillage_m3s: f64| {
        let terms = [
            row.kappa * row.gamma_0,
            row.gamma_v * storage_hm3,
            row.gamma_s * spillage_m3s,
        ];
        let magnitude = terms.iter().map(|term| term.abs()).fold(0.0, f64::max);
        terms.iter().sum::<f64>()
            < -novomodelo_io::validation::semantic::envelope_tolerance(magnitude)
    };

    let (round_trip, rows) = fit_sloped_tailrace_copy();
    let summary: Vec<String> = rows
        .iter()
        .map(|row| {
            format!(
                "(stage {:?}, plane {}, gamma_0 {}, gamma_v {}, gamma_s {})",
                row.stage_id, row.plane_id, row.gamma_0, row.gamma_v, row.gamma_s
            )
        })
        .collect();
    assert!(
        rows.iter()
            .any(|row| below_zero_at(row, V_MIN_HM3, S_MAX_M3S)),
        "some plane must fall below 0 at (v_min {V_MIN_HM3}, 0, S_max {S_MAX_M3S}), \
         where a check at the spillage end would warn: {summary:?}"
    );
    assert!(
        rows.iter()
            .any(|row| below_zero_at(row, MIN_STORAGE_HM3, 0.0)),
        "some plane must fall below 0 at (min_storage_hm3 {MIN_STORAGE_HM3}, 0, 0), where a \
         check below the window would warn: {summary:?}"
    );
    assert!(
        rows.iter().all(|row| row.kappa == 1.0),
        "computed planes must export kappa = 1: {:?}",
        rows.iter().map(|row| row.kappa).collect::<Vec<_>>()
    );

    write_as_precomputed(round_trip.path(), &rows);
    let raised = zero_turbining_warnings(round_trip.path());
    assert!(
        raised.is_empty(),
        "computed planes read back as precomputed must not warn: {raised:?}"
    );

    let (shifted, mut shifted_rows) = fit_sloped_tailrace_copy();
    shift_planes_below_zero_at_zero_turbining(&mut shifted_rows, 200.0, 10.0);
    write_as_precomputed(shifted.path(), &shifted_rows);
    let raised = zero_turbining_warnings(shifted.path());
    assert_eq!(
        raised.len(),
        1,
        "shifted planes must raise one zero-turbining warning: {raised:?}"
    );
    assert!(
        raised[0].contains(SHIFTED_PAIRS) && raised[0].contains(SHIFTED_STORAGE),
        "shifted planes' warning must name {SHIFTED_PAIRS:?} and {SHIFTED_STORAGE:?}: {}",
        raised[0]
    );
}

const D64_CASE: &str = "../../examples/deterministic/d64-fpha-run-of-river";

/// derived: `K·η·(H − T − L)` of D64's plant, with the forebay pinned at 335 m.
const D64_PRODUCTIVITY: f64 = 9.81e-3 * 0.9 * (335.0 - 300.0 - 2.0);
/// D64's `max_generation_mw`.
const D64_CAP_MW: f64 = 20.0;
/// derived: the grid flows `q_j = 25·j` on either side of the cap, the last
/// uncapped one and the first capped one, which the bridge plane joins.
const D64_BRIDGE_M3S: [f64; 2] = [50.0, 75.0];

/// derived: the slope and intercept of the plane joining the grid points at
/// [`D64_BRIDGE_M3S`], `(ρ·50, 50)` and `(cap, 75)`.
fn d64_bridge_plane() -> (f64, f64) {
    let [q_a, q_b] = D64_BRIDGE_M3S;
    let g_a = D64_PRODUCTIVITY * q_a;
    let gamma_q = (D64_CAP_MW - g_a) / (q_b - q_a);
    (g_a - gamma_q * q_a, gamma_q)
}

/// D64's run-of-river plant fits on the volume-independent path at every stage:
/// three planes in ascending flow, each with `gamma_v` and `gamma_s` at +0.0, the
/// first through the origin at slope ρ, the second the bridge across the cap, the
/// third flat at the cap.
#[test]
fn d64_run_of_river_fit_gives_the_three_planes_of_its_flow_chain() {
    let case_dir = Path::new(D64_CASE);
    let system = novomodelo_io::load_case(case_dir).expect("load_case must accept D64");
    let models = prepare_hydro_models(&system, case_dir, false).expect("D64 must fit");
    let (bridge_gamma_0, bridge_gamma_q) = d64_bridge_plane();
    let expected = [
        (0.0, D64_PRODUCTIVITY),
        (bridge_gamma_0, bridge_gamma_q),
        (D64_CAP_MW, 0.0),
    ];
    let close = |actual: f64, expected: f64| (actual - expected).abs() <= 1e-12 * expected.abs();
    for stage in 0..2 {
        let novomodelo_sddp::hydro_models::ResolvedProductionModel::Fpha { planes } =
            models.production.model(0, stage)
        else {
            panic!("D64 stage {stage}: the plant must resolve to FPHA");
        };
        assert_eq!(planes.len(), 3, "D64 stage {stage}: {planes:?}");
        for (k, (plane, (gamma_0, gamma_q))) in planes.iter().zip(expected).enumerate() {
            assert_eq!(
                (plane.gamma_v.to_bits(), plane.gamma_s.to_bits()),
                (0.0_f64.to_bits(), 0.0_f64.to_bits()),
                "D64 stage {stage} plane {k}: gamma_v and gamma_s must be +0.0, got {plane:?}"
            );
            assert!(
                close(plane.intercept, gamma_0) && close(plane.gamma_q, gamma_q),
                "D64 stage {stage} plane {k}: expected gamma_0={gamma_0}, gamma_q={gamma_q}, got {plane:?}"
            );
        }
        assert_eq!(
            (planes[0].intercept.to_bits(), planes[2].gamma_q.to_bits()),
            (0.0_f64.to_bits(), 0.0_f64.to_bits()),
            "D64 stage {stage}: the origin plane's gamma_0 and the cap plane's gamma_q must be +0.0"
        );
    }
}

/// D64 trains to the closed form of its planes: stage 0 turbines its 40 m³/s on
/// the origin plane, and stage 1 its 60 m³/s on the bridge plane, which sits
/// below the production function between the grid flows 50 and 75.
#[test]
fn d64_run_of_river_trains_at_the_closed_form_of_its_planes() {
    /// D64's per-stage load (MW), thermal cost ($/MWh) and stage hours.
    const LOAD_MW: f64 = 50.0;
    const THERMAL_COST: f64 = 50.0;
    const STAGE_HOURS: f64 = 730.0;
    let (bridge_gamma_0, bridge_gamma_q) = d64_bridge_plane();
    let stage0_mw = D64_PRODUCTIVITY * 40.0;
    let stage1_mw = bridge_gamma_0 + bridge_gamma_q * 60.0;
    let production_function_at_60 = (D64_PRODUCTIVITY * 60.0).min(D64_CAP_MW);
    assert!(
        production_function_at_60 - stage1_mw > 0.5,
        "D64: stage 1's flow must sit inside the bridge segment, where the plane \
         ({stage1_mw} MW) is below the production function ({production_function_at_60} MW)"
    );
    // derived: `730 h · 50 $/MWh · ((50 − 40ρ) + (50 − P_bridge(60)))`.
    let expected = STAGE_HOURS * THERMAL_COST * ((LOAD_MW - stage0_mw) + (LOAD_MW - stage1_mw));

    let result = run_deterministic(Path::new(D64_CASE));
    assert!(
        result.final_gap.abs() < 1e-6,
        "D64: gap={:.2e}",
        result.final_gap
    );
    assert_cost(result.final_lb, expected, 1e-2, "D64");
}

/// Chronological-blocks telescoping ⇒ parallel bound-agreement anchor.
///
/// Pins the "telescoping ⇒ parallel agreement when interiors are inert" contract
/// at the solved-bound level: with `γᵥ = 0` (constant productivity), no
/// storage-dependent evaporation, and non-binding interior storage bounds, a
/// chronological (`K = 2`) run's converged lower bound equals the matched parallel
/// run's. The water rows telescope unconditionally (`Sᵏ` cancels to `Sᴷ − S⁰`,
/// `Σ τ_k = ζ`); the bound agreement holds only because nothing makes the interior
/// storage path bind.
mod chronological_telescoping {
    use novomodelo_core::scenario::{InflowModel, LoadModel};
    use novomodelo_core::temporal::{
        Block, BlockMode, NoiseMethod, ScenarioSourceConfig, Stage, StageRiskConfig,
        StageStateConfig,
    };
    use novomodelo_core::{
        DeficitSegment, EntityId, HydroGenerationModel, HydroPenalties, HydroStorage,
        InitialConditions, SystemBuilder,
    };
    use novomodelo_io::config::{
        Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
        InflowNonNegativityMethod as CfgInflowMethod, InflowResidualConfig, ModelingConfig,
        PolicyConfig, RowSelectionConfig, SimulationConfig as IoSimulationConfig,
        StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
        UpperBoundEvaluationConfig,
    };
    use novomodelo_solver::ActiveSolver;

    use novomodelo_io::{PolicyCheckpoint, read_policy_checkpoint};
    use novomodelo_sddp::FutureCostFunction;
    use novomodelo_sddp::policy::orchestration::{CheckpointParams, write_checkpoint};
    use novomodelo_sddp::policy_export::{BindingCounters, build_stage_cut_records};
    use novomodelo_sddp::scenario_result_channel;
    use tempfile::TempDir;

    use super::common::builders::{
        BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage,
    };
    use super::common::{StubComm, build_setup_in_code, try_build_setup_in_code};

    const N_STAGES: usize = 3;
    const N_ITERATIONS: u32 = 12;
    const HYDRO_ID: i32 = 1;

    fn zero_hydro_stage_penalties() -> HydroPenalties {
        HydroPenalties {
            spillage_cost: 0.0,
            diversion_cost: 0.0,
            turbined_cost: 0.0,
            storage_violation_below_cost: 0.0,
            filling_target_violation_cost: 0.0,
            turbined_violation_below_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            generation_violation_below_cost: 0.0,
            fpha_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            water_withdrawal_violation_cost: 0.0,
            water_withdrawal_violation_pos_cost: 0.0,
            water_withdrawal_violation_neg_cost: 0.0,
            evaporation_violation_pos_cost: 0.0,
            evaporation_violation_neg_cost: 0.0,
            inflow_nonnegativity_cost: 0.0,
        }
    }

    /// Two-block, constant-productivity hydro + backup thermal on one bus, built under
    /// `block_mode`. Constant productivity means `γᵥ = 0`; no evaporation coefficients
    /// means no storage-dependent loss; the wide `[0, 500]` storage bounds never bind —
    /// the three conditions the inert-interior contract requires.
    fn build_system(block_mode: BlockMode) -> novomodelo_core::System {
        use chrono::NaiveDate;

        let bus = make_bus(
            EntityId(2),
            BusSpec {
                name: "B1".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                excess_cost: 0.0,
            },
        );

        let hydro = make_hydro(
            EntityId(HYDRO_ID),
            HydroSpec {
                name: "H1".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                bus_id: EntityId(2),
                min_storage_hm3: 0.0,
                max_storage_hm3: 500.0,
                max_turbined_m3s: 100.0,
                generation_model: HydroGenerationModel::ConstantProductivity,
                specific_productivity_mw_per_m3s_per_m: Some(0.5),
                max_generation_mw: 250.0,
                penalties: zero_hydro_stage_penalties(),
                ..Default::default()
            },
        );

        // Two blocks with distinct durations so the chronological chain is a genuine
        // K = 2 chain (τ_0 ≠ τ_1) whose telescoped total still recovers the parallel ζ.
        let blocks = vec![
            Block {
                index: 0,
                name: "B0".to_string(),
                duration_hours: 300.0,
            },
            Block {
                index: 1,
                name: "B1".to_string(),
                duration_hours: 444.0,
            },
        ];

        let stages: Vec<Stage> = (0..N_STAGES)
            .map(|i| {
                make_stage(
                    i,
                    StageSpec {
                        start_date: NaiveDate::from_ymd_opt(2024, (i % 12 + 1) as u32, 1).unwrap(),
                        end_date: NaiveDate::from_ymd_opt(2024, ((i % 12 + 1) % 12 + 1) as u32, 1)
                            .unwrap(),
                        season_id: Some(0),
                        blocks: blocks.clone(),
                        block_mode,
                        state_config: StageStateConfig {
                            storage: true,
                            inflow_lags: false,
                        },
                        risk_config: StageRiskConfig::Expectation,
                        scenario_config: ScenarioSourceConfig {
                            branching_factor: 1,
                            noise_method: NoiseMethod::Saa,
                        },
                    },
                )
            })
            .collect();

        // Deterministic: zero-variance inflow and load so the optimum is a single
        // scenario and both modes converge to the same bound.
        let inflow_models: Vec<InflowModel> = (0..N_STAGES)
            .map(|i| InflowModel {
                hydro_id: EntityId(HYDRO_ID),
                stage_id: i32::try_from(i).expect("stage index fits i32"),
                mean_m3s: 60.0,
                std_m3s: 0.0,
                ar_coefficients: vec![],
                residual_std_ratio: 1.0,
                annual: None,
            })
            .collect();

        let load_models: Vec<LoadModel> = (0..N_STAGES)
            .map(|i| LoadModel {
                bus_id: EntityId(2),
                stage_id: i32::try_from(i).expect("stage index fits i32"),
                mean_mw: 120.0,
                std_mw: 0.0,
            })
            .collect();

        let initial_conditions = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(HYDRO_ID),
                value_hm3: 200.0,
            }],
            filling_storage: vec![],
            past_anticipated_commitments: vec![],
            recent_observations: vec![],
            past_defluences: vec![],
        };

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .thermals(vec![super::common::builders::make_thermal(
                        EntityId(3),
                        super::common::builders::ThermalSpec {
                            name: "T_backup".to_string(),
                            operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                            bus_id: EntityId(2),
                            cost_per_mwh: 100.0,
                            min_generation_mw: 0.0,
                            max_generation_mw: 400.0,
                            anticipated_config: None,
                            ..Default::default()
                        },
                    )])
                    .hydros(vec![hydro.clone()])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
                    .initial_conditions(initial_conditions.clone())
            },
            |_, _, _| {},
        )
    }

    fn build_config() -> Config {
        Config {
            schema: None,
            modeling: ModelingConfig {
                inflow_non_negativity: InflowNonNegativityConfig {
                    method: CfgInflowMethod::None,
                },
                inflow_residual: InflowResidualConfig::default(),
                cost_scale_factor: None,
            },
            training: TrainingConfig {
                enabled: true,
                tree_seed: Some(42),
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit {
                    limit: N_ITERATIONS,
                }]),
                stopping_mode: novomodelo_io::config::StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: novomodelo_io::config::ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(1)),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: IoSimulationConfig::default(),
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    fn train_final_lb(block_mode: BlockMode) -> f64 {
        let system = build_system(block_mode);
        let config = build_config();
        let mut setup = build_setup_in_code(system, &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        outcome.result.final_lb
    }

    #[test]
    fn chronological_telescopes_to_parallel_when_interiors_inert() {
        let parallel_lb = train_final_lb(BlockMode::Parallel);
        let chronological_lb = train_final_lb(BlockMode::Chronological);
        // LP-tolerance agreement: the two are different LPs (chronological adds inert
        // interior columns and chained rows), so compare to an absolute-relative
        // tolerance that absorbs HiGHS/CLP FP noise while catching a genuine
        // divergence (a binding interior path would shift the bound far more).
        let tol = 1e-6 * parallel_lb.abs().max(1.0);
        assert!(
            (chronological_lb - parallel_lb).abs() <= tol,
            "chronological bound {chronological_lb} must equal parallel bound \
             {parallel_lb} within LP tolerance {tol} (inert interiors); a divergence \
             signals the interior storage path bound"
        );
    }

    /// A `count == 1` enumerated study (a chain graph, no stochastic branching)
    /// is admitted, trains to `LB == UB`, and the exact probability-weighted
    /// bound over its single path (`w = 1`) equals that path's cost with a zero
    /// CI half-width — the only enumerated case reachable until the all-paths
    /// forward engine lands.
    #[test]
    fn enumerated_count_one_study_reports_exact_bound_with_zero_ci() {
        use novomodelo_io::config::TrainingSelection;
        use novomodelo_sddp::forward::{
            ForwardBound, ForwardGatherScratch, ForwardResult, sync_forward,
        };

        let system = build_system(BlockMode::Parallel);
        let mut config = build_config();
        config.training.selection = Some(TrainingSelection::Enumerated {});

        let mut setup = build_setup_in_code(system, &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("enumerated count==1 training must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        let result = outcome.result;

        let tol = 1e-6 * result.final_ub.abs().max(1.0);
        assert!(
            (result.final_lb - result.final_ub).abs() <= tol,
            "enumerated count==1 must converge LB {} to the exact UB {} within {tol}",
            result.final_lb,
            result.final_ub,
        );

        // The exact reduction over the single trained path reproduces that path's
        // cost as the upper bound, with the CI half-width zeroed under enumeration.
        let local = ForwardResult {
            scenario_costs: vec![result.final_ub],
            elapsed_ms: 0,
            lp_solves: 0,
            setup_time_ms: 0,
            load_imbalance_ms: 0,
            scheduling_overhead_ms: 0,
            stage_stats: Vec::new(),
        };
        let sync = sync_forward(
            &local,
            &comm,
            1,
            ForwardBound::Exact {
                path_weights: &[1.0],
                scratch: &mut ForwardGatherScratch::default(),
            },
        )
        .unwrap();
        assert_eq!(sync.global_ub_mean, result.final_ub);
        assert_eq!(sync.ci_95_half_width, 0.0);
    }

    /// Train the parallel-block system under `config` (built deterministically),
    /// panicking on any training error, and return the trained setup with the
    /// result.
    fn train_setup(
        config: &Config,
    ) -> (novomodelo_sddp::StudySetup, novomodelo_sddp::TrainingResult) {
        let mut setup = build_setup_in_code(build_system(BlockMode::Parallel), config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("training must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        (setup, outcome.result)
    }

    fn train_result(config: &Config) -> novomodelo_sddp::TrainingResult {
        train_setup(config).1
    }

    fn enumerated_config_with_rules(rules: Vec<StoppingRuleConfig>) -> Config {
        use novomodelo_io::config::TrainingSelection;
        let mut config = build_config();
        config.training.selection = Some(TrainingSelection::Enumerated {});
        config.training.stopping_rules = Some(rules);
        config
    }

    /// The enumerated `[IterationLimit{20}, Gap{tolerance}]` config and its
    /// absolute tolerance, scaled from an iteration-limit-only reference run.
    fn gap_stop_config() -> (Config, f64) {
        let ref_result = train_result(&enumerated_config_with_rules(vec![
            StoppingRuleConfig::IterationLimit { limit: 20 },
        ]));
        assert!(ref_result.final_ub.is_finite() && ref_result.final_lb.is_finite());

        // 0.1% of the converged bound: above the LP-tolerance floor (so the gap
        // reaches it) yet a real threshold the exact gap must cross.
        let tolerance = 1e-3 * ref_result.final_ub.abs().max(1.0);
        let config = enumerated_config_with_rules(vec![
            StoppingRuleConfig::IterationLimit { limit: 20 },
            StoppingRuleConfig::Gap {
                tolerance: Some(tolerance),
                relative_tolerance: None,
            },
        ]);
        (config, tolerance)
    }

    /// An enumerated + expectation study with a `Gap { tolerance }` rule stops via
    /// the gap rule — before the iteration cap — once the clamped canonical-R$
    /// `UB_exact − LB` first drops to within the tolerance.
    #[test]
    fn enumerated_gap_rule_stops_when_exact_gap_within_tolerance() {
        let (config, tolerance) = gap_stop_config();
        let result = train_result(&config);

        assert_eq!(
            result.reason, "gap",
            "training must stop via the gap rule, not the iteration cap"
        );
        assert!(
            result.iterations < 20,
            "the gap rule must stop before the iteration cap (ran {})",
            result.iterations
        );
        let gap = (result.final_ub - result.final_lb).max(0.0);
        assert!(
            gap <= tolerance,
            "the clamped canonical-R$ gap {gap} must be within tolerance {tolerance}"
        );
    }

    #[test]
    fn gap_stopped_training_reports_convergence_achieved() {
        let (config, _) = gap_stop_config();
        let (setup, result) = train_setup(&config);

        assert_eq!(result.reason, "gap");
        assert!(
            setup.build_training_output(&result, &[]).converged,
            "a run stopped by the gap rule must report convergence"
        );
    }

    /// Under `All` the 50-iteration stalling window cannot fill within the
    /// 3-iteration cap, so the run exhausts its budget with no configured stop.
    #[test]
    fn exhausted_iteration_budget_reports_iteration_limit_without_convergence() {
        let mut config = enumerated_config_with_rules(vec![
            StoppingRuleConfig::IterationLimit { limit: 3 },
            StoppingRuleConfig::BoundStalling {
                tolerance: 1e-12,
                iterations: 50,
            },
        ]);
        config.training.stopping_mode = novomodelo_io::config::StoppingMode::All;
        let (setup, result) = train_setup(&config);

        assert_eq!(
            (result.iterations, result.reason.as_str()),
            (3, "iteration_limit")
        );
        assert!(
            !setup.build_training_output(&result, &[]).converged,
            "an exhausted iteration budget must not report convergence"
        );
    }

    /// Under `All`, the iteration limit caps the run instead of joining the
    /// conjunction: the other rules end it as soon as they hold, and the cap
    /// ends it, recorded as `iteration_limit`, when they never do.
    #[test]
    fn all_mode_stops_on_its_other_rules_and_runs_to_the_iteration_limit_otherwise() {
        let train_all = |stalling_tolerance: f64, stalling_iterations: u32| {
            let mut config = enumerated_config_with_rules(vec![
                StoppingRuleConfig::IterationLimit { limit: 10 },
                StoppingRuleConfig::BoundStalling {
                    tolerance: stalling_tolerance,
                    iterations: stalling_iterations,
                },
            ]);
            config.training.stopping_mode = novomodelo_io::config::StoppingMode::All;
            train_result(&config)
        };

        // No relative LB change reaches a 1e12 tolerance, so the rule triggers
        // exactly when its 4-entry window fills.
        let stalled = train_all(1e12, 4);
        assert_eq!(
            (stalled.iterations, stalled.reason.as_str()),
            (4, "bound_stalling")
        );

        let capped = train_all(1e-12, 50);
        assert_eq!(
            (capped.iterations, capped.reason.as_str()),
            (10, "iteration_limit")
        );
    }

    /// A `Gap` rule under sampled forward selection is rejected at setup by the
    /// admission gate — the exact upper bound the gap needs is produced only by
    /// the enumerated engine.
    #[test]
    fn sampled_gap_rule_rejected_at_setup() {
        let mut config = build_config();
        config.training.stopping_rules = Some(vec![
            StoppingRuleConfig::IterationLimit { limit: 5 },
            StoppingRuleConfig::Gap {
                tolerance: Some(1000.0),
                relative_tolerance: None,
            },
        ]);
        let err = try_build_setup_in_code(build_system(BlockMode::Parallel), &config)
            .expect_err("a Gap rule under sampled selection must be rejected");
        match err {
            novomodelo_sddp::SddpError::Validation(msg) => {
                let msg = msg.to_string();
                assert!(msg.contains("gap"), "names the rule: {msg}");
                assert!(msg.contains("sampled"), "names the selection: {msg}");
            }
            other => panic!("expected SddpError::Validation, got {other:?}"),
        }
    }

    /// Train a policy under `train_mode`, write it to a fresh `TempDir` via the
    /// shared `write_checkpoint` writer, and read it back.
    ///
    /// Returns the trained `StudySetup` (its `fcf` is the source of the written
    /// cut records), the read-back checkpoint, and the `TempDir` whose drop
    /// deletes the on-disk policy — kept alive by returning it. Also asserts the
    /// season descriptor round-trips as the absent default: `build_system`
    /// declares no `season_map`.
    fn train_and_checkpoint(
        train_mode: BlockMode,
    ) -> (novomodelo_sddp::StudySetup, PolicyCheckpoint, TempDir) {
        let config = build_config();
        let mut setup = build_setup_in_code(build_system(train_mode), &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        let result = outcome.result;

        // System is not `Clone`; rebuild the identical train-mode system for the
        // checkpoint writer (`build_system` is deterministic).
        let system = build_system(train_mode);
        let policy_dir = TempDir::new().expect("TempDir::new");
        let params = CheckpointParams {
            max_iterations: setup.loop_params.max_iterations,
            forward_passes: setup.loop_params.forward_passes,
            seed: setup.loop_params.seed,
        };
        write_checkpoint(policy_dir.path(), &setup, &system, &result, &params)
            .expect("write_checkpoint must succeed");
        let checkpoint =
            read_policy_checkpoint(policy_dir.path()).expect("read_policy_checkpoint must succeed");

        assert_eq!(
            checkpoint.metadata.season_manifest.cycle_code,
            novomodelo_io::SEASON_CYCLE_CODE_ABSENT,
            "build_system declares no season map; the written descriptor must round-trip absent"
        );
        assert_eq!(checkpoint.metadata.season_manifest.n_seasons, 0);
        assert!(checkpoint.metadata.season_manifest.hydro_orders.is_empty());

        (setup, checkpoint, policy_dir)
    }

    /// Assert every checkpoint cut's coefficients and intercept are bit-for-bit
    /// identical to the records written from `fcf` (`f64::to_bits`, never
    /// `==`): [`write_checkpoint`] writes the values as held in memory.
    fn assert_cuts_bit_identical(fcf: &FutureCostFunction, checkpoint: &PolicyCheckpoint) {
        let written = build_stage_cut_records(fcf, BindingCounters::Omitted).expect("export");
        assert_eq!(
            written.len(),
            checkpoint.stage_cuts.len(),
            "stage count must match between written FCF and read checkpoint"
        );
        for (stage, (stage_written, stage_read)) in
            written.iter().zip(checkpoint.stage_cuts.iter()).enumerate()
        {
            assert_eq!(
                stage_written.len(),
                stage_read.cuts.len(),
                "stage {stage}: cut count must match between written and read"
            );
            for (cut_idx, (w, r)) in stage_written.iter().zip(stage_read.cuts.iter()).enumerate() {
                assert_eq!(
                    w.intercept.to_bits(),
                    r.intercept.to_bits(),
                    "stage {stage} cut {cut_idx}: intercept bits differ ({} vs {})",
                    w.intercept,
                    r.intercept
                );
                assert_eq!(
                    w.coefficients.len(),
                    r.coefficients.len(),
                    "stage {stage} cut {cut_idx}: coefficient length differs"
                );
                for (k, (wc, rc)) in w.coefficients.iter().zip(r.coefficients.iter()).enumerate() {
                    assert_eq!(
                        wc.to_bits(),
                        rc.to_bits(),
                        "stage {stage} cut {cut_idx} coeff {k}: bits differ ({wc} vs {rc})"
                    );
                }
            }
        }
    }

    /// Train in `train_mode`, checkpoint, then load into a `load_mode` study and
    /// evaluate `theta` against the load-mode LP.
    ///
    /// Asserts (1) the written checkpoint holds the trained FCF's cuts as held
    /// in memory, bit for bit, (2) the cross-mode
    /// warm-start load succeeds, (3) `FutureCostFunction::new_with_warm_start`
    /// (constructor fidelity only, bypassing the load-side rescale this
    /// narrow test does not exercise) copies the checkpoint's raw bytes
    /// unchanged, and (4) a load-mode simulation runs the cross-mode FCF
    /// without error. Only cut bytes are asserted portable; the persisted
    /// basis is column-count-dependent (hence mode-dependent) and is
    /// intentionally not asserted.
    fn assert_cross_mode_load_preserves_cut_bytes(train_mode: BlockMode, load_mode: BlockMode) {
        let (trained_setup, checkpoint, _policy_dir) = train_and_checkpoint(train_mode);
        assert_cuts_bit_identical(&trained_setup.fcf, &checkpoint);

        let config = build_config();
        let mut setup2 = build_setup_in_code(build_system(load_mode), &config);

        let proof = novomodelo_sddp::test_support::trivial_full_fcf_proof(
            checkpoint.stage_cuts[0].state_dimension,
            checkpoint.metadata.num_stages,
        );
        let pool_state_dimensions: Vec<usize> =
            setup2.fcf.pools.iter().map(|p| p.state_dimension).collect();
        let visit_bounds: Vec<u64> = setup2
            .fcf
            .pools
            .iter()
            .map(|p| u64::from(p.visit_stride))
            .collect();
        let warm_fcf = FutureCostFunction::new_with_warm_start(
            &proof,
            &checkpoint.stage_cuts,
            &pool_state_dimensions,
            &visit_bounds,
            setup2.loop_params.forward_passes,
            setup2.loop_params.max_iterations.saturating_add(1),
        )
        .expect("cross-mode warm-start load must succeed (cuts are n_blks-independent)");

        assert_cuts_bit_identical(&warm_fcf, &checkpoint);

        setup2.replace_fcf(warm_fcf);
        setup2.simulation_config.n_scenarios = 1;

        let comm = StubComm;
        let mut pool = setup2
            .create_workspace_pool(&comm, 1, ActiveSolver::new)
            .expect("simulation workspace pool must build");
        let io_capacity = setup2.simulation_config.io_channel_capacity;
        let (result_tx, result_rx) = scenario_result_channel(io_capacity);
        let drain = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

        let run = setup2
            .simulate(&mut pool.workspaces, &comm, &result_tx, None, None, &[])
            .expect("cross-mode simulate must succeed (theta evaluates against the load-mode LP)");

        drop(result_tx);
        drop(drain.join().expect("drain thread must not panic"));

        assert_eq!(
            run.costs.len(),
            1,
            "cross-mode simulate must produce one scenario cost, confirming theta evaluated"
        );
    }

    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn cross_mode_policy_load_preserves_cut_bytes_parallel_to_chronological() {
        assert_cross_mode_load_preserves_cut_bytes(BlockMode::Parallel, BlockMode::Chronological);
    }

    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn cross_mode_policy_load_preserves_cut_bytes_chronological_to_parallel() {
        assert_cross_mode_load_preserves_cut_bytes(BlockMode::Chronological, BlockMode::Parallel);
    }
}

/// A study whose `SeasonMap` and per-season-fitted `InflowModel`s are actually
/// populated, checkpointed through the real producer path
/// ([`orchestration::write_checkpoint`], never `write_policy_checkpoint`
/// directly) and read back — the round trip `chronological_telescoping`'s
/// `train_and_checkpoint` deliberately does not cover, since its fixture
/// declares no season map and always round-trips the absent descriptor.
mod season_descriptor_checkpoint_round_trip {
    use novomodelo_core::scenario::{InflowModel, LoadModel};
    use novomodelo_core::temporal::{
        Block, BlockMode, NoiseMethod, ScenarioSourceConfig, SeasonCycleType, SeasonDefinition,
        SeasonMap, Stage, StageRiskConfig, StageStateConfig,
    };
    use novomodelo_core::{
        DeficitSegment, EntityId, HorizonGraph, HydroGenerationModel, HydroPenalties, HydroStorage,
        InitialConditions, SystemBuilder,
    };
    use novomodelo_io::config::{
        Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
        InflowNonNegativityMethod as CfgInflowMethod, InflowResidualConfig, ModelingConfig,
        PolicyConfig, RowSelectionConfig, SimulationConfig as IoSimulationConfig,
        StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
        UpperBoundEvaluationConfig,
    };
    use novomodelo_solver::ActiveSolver;

    use novomodelo_io::{SEASON_CYCLE_CODE_MONTHLY, read_policy_checkpoint};
    use novomodelo_sddp::policy::orchestration::{CheckpointParams, write_checkpoint};
    use tempfile::TempDir;

    use super::common::builders::{
        BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage,
    };
    use super::common::{StubComm, build_setup_in_code};

    const N_STAGES: usize = 3;
    const N_ITERATIONS: u32 = 2;
    const N_SEASONS: usize = 12;
    const BUS_ID: i32 = 1;
    const HYDRO_A_ID: i32 = 1;
    const HYDRO_B_ID: i32 = 2;

    // Dense season ordinals the three stages carry (sparse across the 12-month
    // cycle, so most `orders` slots must round-trip as the missing-pair zero).
    const STAGE_SEASON_IDS: [usize; N_STAGES] = [0, 5, 11];

    fn hydro_penalties() -> HydroPenalties {
        HydroPenalties {
            spillage_cost: 0.01,
            diversion_cost: 0.0,
            turbined_cost: 0.0,
            storage_violation_below_cost: 500.0,
            filling_target_violation_cost: 0.0,
            turbined_violation_below_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            generation_violation_below_cost: 0.0,
            fpha_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            water_withdrawal_violation_cost: 0.0,
            water_withdrawal_violation_pos_cost: 0.0,
            water_withdrawal_violation_neg_cost: 0.0,
            evaporation_violation_pos_cost: 0.0,
            evaporation_violation_neg_cost: 0.0,
            inflow_nonnegativity_cost: 1000.0,
        }
    }

    fn monthly_season_map() -> SeasonMap {
        let seasons = (0..N_SEASONS)
            .map(|id| SeasonDefinition {
                id,
                label: format!("Month{}", id + 1),
                month_start: u32::try_from(id + 1).expect("month fits u32"),
                day_start: None,
                month_end: None,
                day_end: None,
            })
            .collect();
        SeasonMap {
            cycle_type: SeasonCycleType::Monthly,
            seasons,
        }
    }

    /// Per-`(hydro, stage)` AR-coefficient vectors whose lengths are the
    /// per-season orders the round trip must recover: H1 is `[1, 1, 2]` and H2
    /// is `[2, 1, 1]` at dense ordinals `[0, 5, 11]` (`STAGE_SEASON_IDS`), `0`
    /// everywhere else.
    fn ar_coefficients(hydro_id: i32, stage: usize) -> Vec<f64> {
        match (hydro_id, stage) {
            (HYDRO_A_ID, 0) => vec![0.3],
            (HYDRO_A_ID, 1) => vec![0.25],
            (HYDRO_A_ID, 2) => vec![0.2, 0.1],
            (HYDRO_B_ID, 0) => vec![0.4, 0.05],
            (HYDRO_B_ID, 1) => vec![0.35],
            (HYDRO_B_ID, 2) => vec![0.15],
            _ => unreachable!("only two hydros and three stages are fitted"),
        }
    }

    fn build_system() -> novomodelo_core::System {
        use chrono::NaiveDate;

        let bus = make_bus(
            EntityId(BUS_ID),
            BusSpec {
                name: "B1".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                excess_cost: 0.0,
            },
        );

        let make_fitted_hydro = |id: i32, name: &str| {
            make_hydro(
                EntityId(id),
                HydroSpec {
                    name: name.to_string(),
                    operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                    bus_id: EntityId(BUS_ID),
                    min_storage_hm3: 0.0,
                    max_storage_hm3: 300.0,
                    max_turbined_m3s: 100.0,
                    generation_model: HydroGenerationModel::ConstantProductivity,
                    specific_productivity_mw_per_m3s_per_m: Some(0.5),
                    max_generation_mw: 250.0,
                    penalties: hydro_penalties(),
                    ..Default::default()
                },
            )
        };

        let stages: Vec<Stage> = (0..N_STAGES)
            .map(|i| {
                make_stage(
                    i,
                    StageSpec {
                        start_date: NaiveDate::from_ymd_opt(2024, (i % 12 + 1) as u32, 1).unwrap(),
                        end_date: NaiveDate::from_ymd_opt(2024, ((i % 12 + 1) % 12 + 1) as u32, 1)
                            .unwrap(),
                        season_id: Some(STAGE_SEASON_IDS[i]),
                        blocks: vec![Block {
                            index: 0,
                            name: "S".to_string(),
                            duration_hours: 744.0,
                        }],
                        block_mode: BlockMode::Parallel,
                        state_config: StageStateConfig {
                            storage: true,
                            inflow_lags: true,
                        },
                        risk_config: StageRiskConfig::Expectation,
                        scenario_config: ScenarioSourceConfig {
                            branching_factor: 1,
                            noise_method: NoiseMethod::Saa,
                        },
                    },
                )
            })
            .collect();

        let inflow_models: Vec<InflowModel> = [HYDRO_A_ID, HYDRO_B_ID]
            .into_iter()
            .flat_map(|hid| {
                (0..N_STAGES).map(move |i| InflowModel {
                    hydro_id: EntityId(hid),
                    stage_id: i32::try_from(i).expect("stage index fits i32"),
                    mean_m3s: 80.0,
                    std_m3s: 20.0,
                    ar_coefficients: ar_coefficients(hid, i),
                    residual_std_ratio: 0.8,
                    annual: None,
                })
            })
            .collect();

        let load_models: Vec<LoadModel> = (0..N_STAGES)
            .map(|i| LoadModel {
                bus_id: EntityId(BUS_ID),
                stage_id: i32::try_from(i).expect("stage index fits i32"),
                mean_mw: 50.0,
                std_mw: 0.0,
            })
            .collect();

        let initial_conditions = InitialConditions {
            storage: vec![
                HydroStorage {
                    hydro_id: EntityId(HYDRO_A_ID),
                    value_hm3: 100.0,
                },
                HydroStorage {
                    hydro_id: EntityId(HYDRO_B_ID),
                    value_hm3: 100.0,
                },
            ],
            filling_storage: vec![],
            past_anticipated_commitments: vec![],
            recent_observations: vec![],
            past_defluences: vec![],
        };

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .hydros(vec![
                        make_fitted_hydro(HYDRO_A_ID, "H1"),
                        make_fitted_hydro(HYDRO_B_ID, "H2"),
                    ])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
                    .initial_conditions(initial_conditions.clone())
                    .policy_graph(HorizonGraph {
                        season_map: Some(monthly_season_map()),
                        ..HorizonGraph::default()
                    })
            },
            |_, _, _| {},
        )
    }

    fn build_config() -> Config {
        Config {
            schema: None,
            modeling: ModelingConfig {
                inflow_non_negativity: InflowNonNegativityConfig {
                    method: CfgInflowMethod::None,
                },
                inflow_residual: InflowResidualConfig::default(),
                cost_scale_factor: None,
            },
            training: TrainingConfig {
                enabled: true,
                tree_seed: Some(42),
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit {
                    limit: N_ITERATIONS,
                }]),
                stopping_mode: novomodelo_io::config::StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: novomodelo_io::config::ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(1)),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: IoSimulationConfig::default(),
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    /// A study with a monthly `SeasonMap` and hydros fitted at per-season
    /// orders, checkpointed through the real producer path and read back,
    /// carries `n_seasons == 12` and each hydro's `orders` vector at the
    /// study's dense season ordinals.
    #[test]
    fn checkpoint_round_trip_carries_the_studys_populated_season_descriptor() {
        let config = build_config();
        let mut setup = build_setup_in_code(build_system(), &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        let result = outcome.result;

        // System is not `Clone`; rebuild the identical study for the checkpoint
        // writer (`build_system` is deterministic).
        let system = build_system();
        let policy_dir = TempDir::new().expect("TempDir::new");
        let params = CheckpointParams {
            max_iterations: setup.loop_params.max_iterations,
            forward_passes: setup.loop_params.forward_passes,
            seed: setup.loop_params.seed,
        };
        write_checkpoint(policy_dir.path(), &setup, &system, &result, &params)
            .expect("write_checkpoint must succeed");
        let checkpoint =
            read_policy_checkpoint(policy_dir.path()).expect("read_policy_checkpoint must succeed");

        let manifest = &checkpoint.metadata.season_manifest;
        assert_eq!(
            manifest.cycle_code, SEASON_CYCLE_CODE_MONTHLY,
            "the study declares a monthly SeasonMap"
        );
        assert_eq!(manifest.n_seasons, N_SEASONS as u32);
        assert_eq!(
            manifest.hydro_orders.len(),
            2,
            "both fitted hydros must carry an orders vector"
        );

        assert_eq!(manifest.hydro_orders[0].hydro_id, HYDRO_A_ID);
        assert_eq!(manifest.hydro_orders[1].hydro_id, HYDRO_B_ID);

        let mut expected_a = vec![0_u32; N_SEASONS];
        expected_a[STAGE_SEASON_IDS[0]] = 1;
        expected_a[STAGE_SEASON_IDS[1]] = 1;
        expected_a[STAGE_SEASON_IDS[2]] = 2;
        assert_eq!(
            manifest.hydro_orders[0].orders, expected_a,
            "H1's orders must equal its ar_coefficients length at each dense season ordinal, 0 elsewhere"
        );

        let mut expected_b = vec![0_u32; N_SEASONS];
        expected_b[STAGE_SEASON_IDS[0]] = 2;
        expected_b[STAGE_SEASON_IDS[1]] = 1;
        expected_b[STAGE_SEASON_IDS[2]] = 1;
        assert_eq!(
            manifest.hydro_orders[1].orders, expected_b,
            "H2's orders must equal its ar_coefficients length at each dense season ordinal, 0 elsewhere"
        );
    }
}

/// A study with a monthly `SeasonMap` and inflow-lag state, checkpointed
/// through the real producer path (`orchestration::write_checkpoint`) and
/// read back through the real consumer path (`load_boundary_cuts` with
/// `with_study_seasons`): the producer's own descriptor and the consumer's
/// own gate must agree end to end, never merely on an in-memory
/// `SeasonManifest` the test builds itself.
mod boundary_season_gate_round_trip {
    use novomodelo_core::scenario::{InflowModel, LoadModel};
    use novomodelo_core::temporal::{
        Block, BlockMode, NoiseMethod, ScenarioSourceConfig, SeasonCycleType, SeasonDefinition,
        SeasonMap, Stage, StageRiskConfig, StageStateConfig,
    };
    use novomodelo_core::{
        DeficitSegment, EntityId, HorizonGraph, HydroGenerationModel, HydroPenalties, HydroStorage,
        InitialConditions, SystemBuilder,
    };
    use novomodelo_io::config::{
        Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
        InflowNonNegativityMethod as CfgInflowMethod, InflowResidualConfig, ModelingConfig,
        PolicyConfig, RowSelectionConfig, SimulationConfig as IoSimulationConfig,
        StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
        UpperBoundEvaluationConfig,
    };
    use novomodelo_solver::ActiveSolver;

    use novomodelo_sddp::policy::orchestration::{
        CheckpointParams, build_season_manifest, write_checkpoint,
    };
    use novomodelo_sddp::{BoundaryLoadRequest, load_boundary_cuts, study_horizon_end};
    use tempfile::TempDir;

    use super::common::builders::{
        BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage,
    };
    use super::common::{StubComm, build_setup_in_code};

    const N_STAGES: usize = 3;
    const N_ITERATIONS: u32 = 2;
    const N_SEASONS: usize = 12;
    const BUS_ID: i32 = 1;
    const HYDRO_ID: i32 = 1;

    // Dense season ordinals the three stages carry; the terminal stage (index
    // 2) lands on season 11 and carries a fitted 2-lag AR model, so the
    // terminal manifest's inflow-lag family is non-empty.
    const STAGE_SEASON_IDS: [usize; N_STAGES] = [0, 5, 11];

    fn hydro_penalties() -> HydroPenalties {
        HydroPenalties {
            spillage_cost: 0.01,
            diversion_cost: 0.0,
            turbined_cost: 0.0,
            storage_violation_below_cost: 500.0,
            filling_target_violation_cost: 0.0,
            turbined_violation_below_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            generation_violation_below_cost: 0.0,
            fpha_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            water_withdrawal_violation_cost: 0.0,
            water_withdrawal_violation_pos_cost: 0.0,
            water_withdrawal_violation_neg_cost: 0.0,
            evaporation_violation_pos_cost: 0.0,
            evaporation_violation_neg_cost: 0.0,
            inflow_nonnegativity_cost: 1000.0,
        }
    }

    fn monthly_season_map() -> SeasonMap {
        let seasons = (0..N_SEASONS)
            .map(|id| SeasonDefinition {
                id,
                label: format!("Month{}", id + 1),
                month_start: u32::try_from(id + 1).expect("month fits u32"),
                day_start: None,
                month_end: None,
                day_end: None,
            })
            .collect();
        SeasonMap {
            cycle_type: SeasonCycleType::Monthly,
            seasons,
        }
    }

    /// The fitted AR-coefficient vector at each stage: order 1 at the first
    /// two stages, order 2 at the terminal stage (index 2, season 11).
    fn ar_coefficients(stage: usize) -> Vec<f64> {
        match stage {
            0 => vec![0.3],
            1 => vec![0.25],
            2 => vec![0.2, 0.1],
            _ => unreachable!("only three stages are fitted"),
        }
    }

    fn build_system() -> novomodelo_core::System {
        use chrono::NaiveDate;

        let bus = make_bus(
            EntityId(BUS_ID),
            BusSpec {
                name: "B1".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                excess_cost: 0.0,
            },
        );

        let hydro = make_hydro(
            EntityId(HYDRO_ID),
            HydroSpec {
                name: "H1".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                bus_id: EntityId(BUS_ID),
                min_storage_hm3: 0.0,
                max_storage_hm3: 300.0,
                max_turbined_m3s: 100.0,
                generation_model: HydroGenerationModel::ConstantProductivity,
                specific_productivity_mw_per_m3s_per_m: Some(0.5),
                max_generation_mw: 250.0,
                penalties: hydro_penalties(),
                ..Default::default()
            },
        );

        let stages: Vec<Stage> = (0..N_STAGES)
            .map(|i| {
                make_stage(
                    i,
                    StageSpec {
                        start_date: NaiveDate::from_ymd_opt(2024, (i % 12 + 1) as u32, 1).unwrap(),
                        end_date: NaiveDate::from_ymd_opt(2024, ((i % 12 + 1) % 12 + 1) as u32, 1)
                            .unwrap(),
                        season_id: Some(STAGE_SEASON_IDS[i]),
                        blocks: vec![Block {
                            index: 0,
                            name: "S".to_string(),
                            duration_hours: 744.0,
                        }],
                        block_mode: BlockMode::Parallel,
                        state_config: StageStateConfig {
                            storage: true,
                            inflow_lags: true,
                        },
                        risk_config: StageRiskConfig::Expectation,
                        scenario_config: ScenarioSourceConfig {
                            branching_factor: 1,
                            noise_method: NoiseMethod::Saa,
                        },
                    },
                )
            })
            .collect();

        let inflow_models: Vec<InflowModel> = (0..N_STAGES)
            .map(|i| InflowModel {
                hydro_id: EntityId(HYDRO_ID),
                stage_id: i32::try_from(i).expect("stage index fits i32"),
                mean_m3s: 80.0,
                std_m3s: 20.0,
                ar_coefficients: ar_coefficients(i),
                residual_std_ratio: 0.8,
                annual: None,
            })
            .collect();

        let load_models: Vec<LoadModel> = (0..N_STAGES)
            .map(|i| LoadModel {
                bus_id: EntityId(BUS_ID),
                stage_id: i32::try_from(i).expect("stage index fits i32"),
                mean_mw: 50.0,
                std_mw: 0.0,
            })
            .collect();

        let initial_conditions = InitialConditions {
            storage: vec![HydroStorage {
                hydro_id: EntityId(HYDRO_ID),
                value_hm3: 100.0,
            }],
            filling_storage: vec![],
            past_anticipated_commitments: vec![],
            recent_observations: vec![],
            past_defluences: vec![],
        };

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .hydros(vec![hydro.clone()])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
                    .initial_conditions(initial_conditions.clone())
                    .policy_graph(HorizonGraph {
                        season_map: Some(monthly_season_map()),
                        ..HorizonGraph::default()
                    })
            },
            |_, _, _| {},
        )
    }

    fn build_config() -> Config {
        Config {
            schema: None,
            modeling: ModelingConfig {
                inflow_non_negativity: InflowNonNegativityConfig {
                    method: CfgInflowMethod::None,
                },
                inflow_residual: InflowResidualConfig::default(),
                cost_scale_factor: None,
            },
            training: TrainingConfig {
                enabled: true,
                tree_seed: Some(42),
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit {
                    limit: N_ITERATIONS,
                }]),
                stopping_mode: novomodelo_io::config::StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: novomodelo_io::config::ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(1)),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: IoSimulationConfig::default(),
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    /// Trains one study, writes its checkpoint through the real producer
    /// (`orchestration::write_checkpoint`), then loads it back through the
    /// real consumer (`load_boundary_cuts`) gated on
    /// `with_study_seasons(&build_season_manifest(&system))`: the load
    /// succeeds and the report's `inflow_lag.copy` tally is non-zero — the
    /// producer's own descriptor and the consumer's own gate agree.
    #[test]
    fn boundary_load_accepts_the_studys_own_checkpoint_under_its_own_season_gate() {
        let config = build_config();
        let mut setup = build_setup_in_code(build_system(), &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        let result = outcome.result;

        // System is not `Clone`; rebuild the identical study for the checkpoint
        // writer and the boundary-load accessors below (`build_system` is
        // deterministic).
        let system = build_system();
        let policy_dir = TempDir::new().expect("TempDir::new");
        let params = CheckpointParams {
            max_iterations: setup.loop_params.max_iterations,
            forward_passes: setup.loop_params.forward_passes,
            seed: setup.loop_params.seed,
        };
        write_checkpoint(policy_dir.path(), &setup, &system, &result, &params)
            .expect("write_checkpoint must succeed");

        let state_dim = setup.fcf.state_dimension as u32;
        let current_manifest = setup.build_terminal_entity_manifest(&system);
        let boundary_date =
            study_horizon_end(&system).expect("a non-negative stage exists in this study");
        let study_seasons = build_season_manifest(&system);

        let validated = load_boundary_cuts(
            &BoundaryLoadRequest::new(
                policy_dir.path(),
                boundary_date,
                state_dim,
                &current_manifest,
                setup.inputs.stage_data.stage_templates.cost_scale_factor,
            )
            .with_study_seasons(&study_seasons),
        )
        .expect(
            "the study's own checkpoint must reconcile against its own season descriptor and \
             terminal manifest",
        );

        assert!(
            validated.report().inflow_lag.copy > 0,
            "the terminal inflow-lag slot must reconcile by identity Copy: {:?}",
            validated.report()
        );
    }
}

/// A cascade whose upstream hydro declares a travel-time arc into its
/// downstream hydro, checkpointed through the real producer path
/// ([`orchestration::write_checkpoint`], never `write_policy_checkpoint`
/// directly) and read back: the transit-bucket manifest slot's arrival
/// interval must match on the checkpoint [`novomodelo_io::read_policy_checkpoint`]
/// actually parses, not merely on the in-memory manifest
/// `build_stage_entity_manifest` produces.
mod transit_arrival_interval_checkpoint_round_trip {
    use novomodelo_core::scenario::{InflowModel, LoadModel};
    use novomodelo_core::temporal::{
        Block, BlockMode, NoiseMethod, ScenarioSourceConfig, Stage, StageRiskConfig,
        StageStateConfig,
    };
    use novomodelo_core::{
        DeficitSegment, EntityId, HydroGenerationModel, HydroPenalties, HydroStorage,
        InitialConditions, PostStudyStage, PostStudyStages, SystemBuilder, WaterBucketStages,
    };
    use novomodelo_io::config::{
        Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
        InflowNonNegativityMethod as CfgInflowMethod, InflowResidualConfig, ModelingConfig,
        PolicyConfig, RowSelectionConfig, SimulationConfig as IoSimulationConfig,
        StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
        UpperBoundEvaluationConfig,
    };
    use novomodelo_solver::ActiveSolver;

    use novomodelo_io::{StageCutsReadResult, StateFamily, read_policy_checkpoint};
    use novomodelo_sddp::policy::orchestration::{CheckpointParams, write_checkpoint};
    use tempfile::TempDir;

    use super::common::builders::{
        BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage,
    };
    use super::common::{StubComm, build_setup_in_code};

    const N_STAGES: usize = 3;
    const N_ITERATIONS: u32 = 1;
    const BUS_ID: i32 = 1;
    const HYDRO_A_ID: i32 = 1;
    const HYDRO_B_ID: i32 = 2;
    const TRAVEL_TIME_HOURS: f64 = 744.0;

    fn hydro_penalties() -> HydroPenalties {
        HydroPenalties {
            spillage_cost: 0.01,
            diversion_cost: 0.0,
            turbined_cost: 0.0,
            storage_violation_below_cost: 500.0,
            filling_target_violation_cost: 0.0,
            turbined_violation_below_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            generation_violation_below_cost: 0.0,
            fpha_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            water_withdrawal_violation_cost: 0.0,
            water_withdrawal_violation_pos_cost: 0.0,
            water_withdrawal_violation_neg_cost: 0.0,
            evaporation_violation_pos_cost: 0.0,
            evaporation_violation_neg_cost: 0.0,
            inflow_nonnegativity_cost: 1000.0,
        }
    }

    fn build_system() -> novomodelo_core::System {
        use chrono::NaiveDate;

        let bus = make_bus(
            EntityId(BUS_ID),
            BusSpec {
                name: "B1".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                excess_cost: 0.0,
            },
        );

        let make_cascade_hydro = |id: i32, name: &str, downstream_id: Option<EntityId>| {
            make_hydro(
                EntityId(id),
                HydroSpec {
                    name: name.to_string(),
                    operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                    bus_id: EntityId(BUS_ID),
                    downstream_id,
                    travel_time_hours: downstream_id.map(|_| TRAVEL_TIME_HOURS),
                    min_storage_hm3: 0.0,
                    max_storage_hm3: 300.0,
                    max_turbined_m3s: 100.0,
                    generation_model: HydroGenerationModel::ConstantProductivity,
                    specific_productivity_mw_per_m3s_per_m: Some(0.5),
                    max_generation_mw: 250.0,
                    penalties: hydro_penalties(),
                    ..Default::default()
                },
            )
        };

        let stages: Vec<Stage> = (0..N_STAGES)
            .map(|i| {
                make_stage(
                    i,
                    StageSpec {
                        start_date: NaiveDate::from_ymd_opt(2024, (i % 12 + 1) as u32, 1).unwrap(),
                        end_date: NaiveDate::from_ymd_opt(2024, ((i % 12 + 1) % 12 + 1) as u32, 1)
                            .unwrap(),
                        season_id: Some(0),
                        blocks: vec![Block {
                            index: 0,
                            name: "S".to_string(),
                            duration_hours: TRAVEL_TIME_HOURS,
                        }],
                        block_mode: BlockMode::Parallel,
                        state_config: StageStateConfig {
                            storage: true,
                            inflow_lags: true,
                        },
                        risk_config: StageRiskConfig::Expectation,
                        scenario_config: ScenarioSourceConfig {
                            branching_factor: 1,
                            noise_method: NoiseMethod::Saa,
                        },
                    },
                )
            })
            .collect();

        let inflow_models: Vec<InflowModel> = [HYDRO_A_ID, HYDRO_B_ID]
            .into_iter()
            .flat_map(|hid| {
                (0..N_STAGES).map(move |i| InflowModel {
                    hydro_id: EntityId(hid),
                    stage_id: i32::try_from(i).expect("stage index fits i32"),
                    mean_m3s: 80.0,
                    std_m3s: 20.0,
                    ar_coefficients: vec![0.2],
                    residual_std_ratio: 0.8,
                    annual: None,
                })
            })
            .collect();

        let load_models: Vec<LoadModel> = (0..N_STAGES)
            .map(|i| LoadModel {
                bus_id: EntityId(BUS_ID),
                stage_id: i32::try_from(i).expect("stage index fits i32"),
                mean_mw: 50.0,
                std_mw: 0.0,
            })
            .collect();

        let initial_conditions = InitialConditions {
            storage: vec![
                HydroStorage {
                    hydro_id: EntityId(HYDRO_A_ID),
                    value_hm3: 100.0,
                },
                HydroStorage {
                    hydro_id: EntityId(HYDRO_B_ID),
                    value_hm3: 100.0,
                },
            ],
            filling_storage: vec![],
            past_anticipated_commitments: vec![],
            recent_observations: vec![],
            past_defluences: vec![],
        };

        let post_study_stages = PostStudyStages {
            thermal_stages: vec![PostStudyStage {
                start_date: NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                duration_hours: 720.0,
            }],
            thermal_bounds: Vec::new(),
            water_bucket_stages: WaterBucketStages::Declared(vec![
                PostStudyStage {
                    start_date: NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                    duration_hours: 720.0,
                },
                PostStudyStage {
                    start_date: NaiveDate::from_ymd_opt(2024, 5, 1).unwrap(),
                    duration_hours: 720.0,
                },
            ]),
        };

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .hydros(vec![
                        make_cascade_hydro(HYDRO_A_ID, "H1", Some(EntityId(HYDRO_B_ID))),
                        make_cascade_hydro(HYDRO_B_ID, "H2", None),
                    ])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
                    .initial_conditions(initial_conditions.clone())
                    .post_study_stages(Some(post_study_stages.clone()))
            },
            |_, _, _| {},
        )
    }

    fn build_config() -> Config {
        Config {
            schema: None,
            modeling: ModelingConfig {
                inflow_non_negativity: InflowNonNegativityConfig {
                    method: CfgInflowMethod::None,
                },
                inflow_residual: InflowResidualConfig::default(),
                cost_scale_factor: None,
            },
            training: TrainingConfig {
                enabled: true,
                tree_seed: Some(42),
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit {
                    limit: N_ITERATIONS,
                }]),
                stopping_mode: novomodelo_io::config::StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: novomodelo_io::config::ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(1)),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: IoSimulationConfig::default(),
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    /// The lag-1 transit-bucket slot on the pool named by `stage_id`, read
    /// back from the checkpoint the real reader parses.
    fn lag1_bucket_slot(pool: &StageCutsReadResult) -> &novomodelo_io::EntitySlot {
        pool.entity_manifest
            .iter()
            .find(|slot| {
                slot.entity_type == StateFamily::HydroTransitBucket.code() && slot.subindex == 1
            })
            .unwrap_or_else(|| {
                panic!(
                    "pool {} must carry a lag-1 transit-bucket slot",
                    pool.stage_id
                )
            })
    }

    /// End-to-end: the arrival-stage resolver (`delivery_stages[current_stage_idx
    /// + lag]`) survives training, [`orchestration::write_checkpoint`], and
    /// [`novomodelo_io::read_policy_checkpoint`] byte-for-byte. At the last study
    /// stage (`t == 2`), lag 1 resolves to the declared post-study stage
    /// (`2024-04-01`, `720.0` hours -> `[2024-04-01, 2024-05-01)`); at stage 0,
    /// the same slot resolves to study stage 1's own `[2024-02-01, 2024-03-01)`.
    #[test]
    fn transit_arrival_interval_checkpoint_round_trip() {
        let config = build_config();
        let mut setup = build_setup_in_code(build_system(), &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        let result = outcome.result;

        // System is not `Clone`; rebuild the identical study for the checkpoint
        // writer (`build_system` is deterministic).
        let system = build_system();
        let policy_dir = TempDir::new().expect("TempDir::new");
        let params = CheckpointParams {
            max_iterations: setup.loop_params.max_iterations,
            forward_passes: setup.loop_params.forward_passes,
            seed: setup.loop_params.seed,
        };
        write_checkpoint(policy_dir.path(), &setup, &system, &result, &params)
            .expect("write_checkpoint must succeed");
        let checkpoint =
            read_policy_checkpoint(policy_dir.path()).expect("read_policy_checkpoint must succeed");

        assert_eq!(
            checkpoint.stage_cuts.len(),
            N_STAGES,
            "one pool per stage on this non-branching chain"
        );

        let last_stage_pool = checkpoint
            .stage_cuts
            .iter()
            .find(|pool| pool.stage_id == (N_STAGES - 1) as u32)
            .expect("the last study stage must own a pool");
        let last_stage_slot = lag1_bucket_slot(last_stage_pool);
        assert_eq!(
            last_stage_slot.interval_start, 20_240_401,
            "lag 1 from the last study stage resolves to the declared post-study stage"
        );
        assert_eq!(last_stage_slot.interval_end, 20_240_501);

        let stage0_pool = checkpoint
            .stage_cuts
            .iter()
            .find(|pool| pool.stage_id == 0)
            .expect("stage 0 must own a pool");
        let stage0_slot = lag1_bucket_slot(stage0_pool);
        assert_eq!(
            stage0_slot.interval_start, 20_240_201,
            "lag 1 from stage 0 resolves to study stage 1's own interval"
        );
        assert_eq!(stage0_slot.interval_end, 20_240_301);
    }
}

/// Chronological block-resolved attribution for a declared travel-time arc: the
/// resolver's block tables, the `K = 1` chronological-vs-parallel byte-identity
/// anchor, and the parallel-vs-chronological state-dimension equality
/// (mode-independent sizing, the shared-density aggregation identity, and the
/// fixed-delivery-density contract).
mod chronological_attribution {
    use novomodelo_core::scenario::{InflowModel, LoadModel};
    use novomodelo_core::temporal::{Block, BlockMode, Stage};
    use novomodelo_core::{
        DeficitSegment, EntityId, HydroGenerationModel, HydroPenalties, HydroStorage,
        InitialConditions, SystemBuilder,
    };
    use novomodelo_io::config::TrainingSelection;
    use novomodelo_io::config::{
        Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
        InflowNonNegativityMethod as CfgInflowMethod, InflowResidualConfig, ModelingConfig,
        PolicyConfig, RowSelectionConfig, SimulationConfig as IoSimulationConfig,
        StoppingRuleConfig, TrainingConfig, TrainingSolverConfig, UpperBoundEvaluationConfig,
    };
    use novomodelo_sddp::lead_time::resolve_spread;
    use novomodelo_sddp::test_support::assert_all_templates_byte_identical;

    use super::common::build_setup_in_code;
    use super::common::builders::{
        BusSpec, HydroSpec, StageSpec, ThermalSpec, make_bus, make_hydro, make_stage, make_thermal,
    };

    const U_ID: i32 = 1;
    const J_ID: i32 = 2;
    const BUS_ID: i32 = 3;
    const THERMAL_ID: i32 = 4;
    const TRAVEL_TIME_HOURS: f64 = 250.0;
    const N_STAGES: usize = 2;
    const TOL: f64 = 1e-9;

    fn assert_close(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: length mismatch, got {actual:?}, expected {expected:?}"
        );
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() < TOL,
                "{label}: value mismatch, got {actual:?}, expected {expected:?}"
            );
        }
    }

    fn zero_hydro_penalties() -> HydroPenalties {
        HydroPenalties {
            spillage_cost: 0.0,
            diversion_cost: 0.0,
            turbined_cost: 0.0,
            storage_violation_below_cost: 0.0,
            filling_target_violation_cost: 0.0,
            turbined_violation_below_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            generation_violation_below_cost: 0.0,
            fpha_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            water_withdrawal_violation_cost: 0.0,
            water_withdrawal_violation_pos_cost: 0.0,
            water_withdrawal_violation_neg_cost: 0.0,
            evaporation_violation_pos_cost: 0.0,
            evaporation_violation_neg_cost: 0.0,
            inflow_nonnegativity_cost: 0.0,
        }
    }

    /// Cascade `U -> J` (`U` declares `travel_time_hours`) on one bus with a
    /// backup thermal, `N_STAGES` stages: stage 0 carries `stage0_blocks` under
    /// `block_mode` (the anchor under test); stage 1 is a single default-length
    /// receiving stage for whatever lag the anchor's arrival window reaches.
    fn build_system(block_mode: BlockMode, stage0_blocks: Vec<Block>) -> novomodelo_core::System {
        use chrono::NaiveDate;

        let bus = make_bus(
            EntityId(BUS_ID),
            BusSpec {
                name: "B0".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 1000.0,
                }],
                excess_cost: 0.0,
            },
        );

        let u = make_hydro(
            EntityId(U_ID),
            HydroSpec {
                name: "U".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(),
                bus_id: EntityId(BUS_ID),
                downstream_id: Some(EntityId(J_ID)),
                travel_time_hours: Some(TRAVEL_TIME_HOURS),
                min_storage_hm3: 0.0,
                max_storage_hm3: 150.0,
                max_turbined_m3s: 100.0,
                generation_model: HydroGenerationModel::ConstantProductivity,
                max_generation_mw: 10.0,
                penalties: zero_hydro_penalties(),
                ..Default::default()
            },
        );

        let j = make_hydro(
            EntityId(J_ID),
            HydroSpec {
                name: "J".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2020, 1, 2).unwrap(),
                bus_id: EntityId(BUS_ID),
                downstream_id: None,
                min_storage_hm3: 0.0,
                max_storage_hm3: 0.0,
                max_turbined_m3s: 100.0,
                generation_model: HydroGenerationModel::ConstantProductivity,
                max_generation_mw: 10.0,
                penalties: zero_hydro_penalties(),
                ..Default::default()
            },
        );

        let receiving_stage_blocks = vec![Block {
            index: 0,
            name: "SINGLE".to_string(),
            duration_hours: 720.0,
        }];
        let stages: Vec<Stage> = vec![
            make_stage(
                0,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                    blocks: stage0_blocks,
                    block_mode,
                    ..StageSpec::default()
                },
            ),
            make_stage(
                1,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
                    blocks: receiving_stage_blocks,
                    block_mode: BlockMode::Parallel,
                    ..StageSpec::default()
                },
            ),
        ];

        let inflow_models: Vec<InflowModel> = [U_ID, J_ID]
            .into_iter()
            .flat_map(|hydro_id| {
                (0..N_STAGES).map(move |stage_id| InflowModel {
                    hydro_id: EntityId(hydro_id),
                    stage_id: i32::try_from(stage_id).expect("stage index fits i32"),
                    mean_m3s: 0.0,
                    std_m3s: 0.0,
                    ar_coefficients: vec![],
                    residual_std_ratio: 1.0,
                    annual: None,
                })
            })
            .collect();

        let load_models: Vec<LoadModel> = (0..N_STAGES)
            .map(|stage_id| LoadModel {
                bus_id: EntityId(BUS_ID),
                stage_id: i32::try_from(stage_id).expect("stage index fits i32"),
                mean_mw: 1.0,
                std_mw: 0.0,
            })
            .collect();

        let initial_conditions = InitialConditions {
            storage: vec![
                HydroStorage {
                    hydro_id: EntityId(U_ID),
                    value_hm3: 100.0,
                },
                HydroStorage {
                    hydro_id: EntityId(J_ID),
                    value_hm3: 0.0,
                },
            ],
            filling_storage: vec![],
            past_anticipated_commitments: vec![],
            recent_observations: vec![],
            // Empty is safe: `build_initial_transit_bucket_state`'s history selection
            // falls back to an empty slice (seed 0.0) rather than panicking —
            // these tests inspect LP structure and state dimension, never a
            // seeded value.
            past_defluences: vec![],
        };

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .thermals(vec![make_thermal(
                        EntityId(THERMAL_ID),
                        ThermalSpec {
                            name: "T0".to_string(),
                            operational_start_date: NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(),
                            bus_id: EntityId(BUS_ID),
                            cost_per_mwh: 10.0,
                            min_generation_mw: 0.0,
                            max_generation_mw: 100.0,
                            anticipated_config: None,
                            ..Default::default()
                        },
                    )])
                    .hydros(vec![u.clone(), j.clone()])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
                    .initial_conditions(initial_conditions.clone())
            },
            |_, bounds, _| {
                for s in 0..N_STAGES {
                    bounds.hydro_bounds_mut(1, s).max_storage_hm3 = 150.0;
                }
            },
        )
    }

    fn build_config() -> Config {
        Config {
            schema: None,
            modeling: ModelingConfig {
                inflow_non_negativity: InflowNonNegativityConfig {
                    method: CfgInflowMethod::None,
                },
                inflow_residual: InflowResidualConfig::default(),
                cost_scale_factor: None,
            },
            training: TrainingConfig {
                enabled: true,
                tree_seed: Some(42),
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit { limit: 1 }]),
                stopping_mode: novomodelo_io::config::StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: novomodelo_io::config::ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(1)),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: IoSimulationConfig::default(),
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    fn build_setup(
        block_mode: BlockMode,
        stage0_blocks: Vec<Block>,
    ) -> novomodelo_sddp::StudySetup {
        let system = build_system(block_mode, stage0_blocks);
        let config = build_config();
        build_setup_in_code(system, &config)
    }

    fn single_block(name: &str, duration_hours: f64) -> Vec<Block> {
        vec![Block {
            index: 0,
            name: name.to_string(),
            duration_hours,
        }]
    }

    fn three_chronological_blocks() -> Vec<Block> {
        vec![
            Block {
                index: 0,
                name: "B0".to_string(),
                duration_hours: 240.0,
            },
            Block {
                index: 1,
                name: "B1".to_string(),
                duration_hours: 240.0,
            },
            Block {
                index: 2,
                name: "B2".to_string(),
                duration_hours: 240.0,
            },
        ]
    }

    /// The monthly (720 h) anchor's block-resolved attribution over 3x240 h
    /// chronological blocks with `travel_time_hours = 250`, reproducing the
    /// resolver's own pinned reference values (`lead_time::tests::
    /// test_example_iii_block_factors`) directly — this test's only job is to
    /// confirm the same reference numbers hold for the exact stage lengths
    /// `d46-travel-time-chronological` declares.
    #[test]
    fn resolve_spread_matches_reference_block_tables() {
        let stage_lengths_hours = [720.0, 720.0];
        let block_lengths_hours = [240.0, 240.0, 240.0];
        let resolution = resolve_spread(
            TRAVEL_TIME_HOURS,
            0,
            &stage_lengths_hours,
            Some(&block_lengths_hours),
        );

        assert_eq!(resolution.stage_reach, 1, "depth must be 1 (k_0, k_1 only)");
        assert_close(
            &resolution.stage_weights,
            &[470.0 / 720.0, 250.0 / 720.0],
            "stage_weights",
        );

        assert_close(
            &resolution.block_deposits[0],
            &[1.0, 0.0],
            "block_deposits[0] (B0)",
        );
        assert_close(
            &resolution.block_deposits[1],
            &[230.0 / 240.0, 10.0 / 240.0],
            "block_deposits[1] (B1)",
        );
        assert_close(
            &resolution.block_deposits[2],
            &[0.0, 1.0],
            "block_deposits[2] (B2)",
        );

        // within_stage_routing[b] is self-inclusive (index 0 = block b
        // routing to itself), so within_stage_routing_{B0->B1} =
        // within_stage_routing[0][1], within_stage_routing_{B0->B2} =
        // within_stage_routing[0][2], within_stage_routing_{B1->B2} =
        // within_stage_routing[1][1].
        assert_close(
            &resolution.within_stage_routing[0],
            &[0.0, 230.0 / 240.0, 10.0 / 240.0],
            "within_stage_routing[0] (B0 self-inclusive)",
        );
        assert_close(
            &resolution.within_stage_routing[1],
            &[0.0, 230.0 / 240.0],
            "within_stage_routing[1] (B1 self-inclusive)",
        );
        assert_close(
            &resolution.within_stage_routing[2],
            &[0.0],
            "within_stage_routing[2] (B2 self-inclusive)",
        );

        assert_eq!(resolution.arrival_density.len(), 1);
        assert_close(
            &resolution.arrival_density[0],
            &[240.0 / 250.0, 10.0 / 250.0],
            "arrival_density (96%/4% split)",
        );
    }

    /// `K = 1` chronological (single 720 h block) must be byte-identical to
    /// the parallel build, WITH the travel-time arc declared (`χ_{0,d} = k_d`
    /// — the fixed-delivery-density contract). A single chronological block
    /// has no interior routing to diverge on, so every stage template must
    /// match the parallel LP exactly, bit for bit.
    #[test]
    fn k1_chronological_byte_identical_to_parallel_with_travel_time_on() {
        let parallel = build_setup(BlockMode::Parallel, single_block("B0", 720.0));
        let chronological = build_setup(BlockMode::Chronological, single_block("B0", 720.0));

        let parallel_templates = &parallel.inputs.stage_data.stage_templates.templates;
        let chrono_templates = &chronological.inputs.stage_data.stage_templates.templates;
        assert_all_templates_byte_identical(
            parallel_templates,
            chrono_templates,
            "parallel vs chronological (travel time on)",
        );
    }

    /// Mode-independent sizing: the bucket state is a pure function of stage
    /// lengths, never of `n_blks`/`block_mode`. Builds the
    /// SAME cascade in parallel (`K = 1`) and chronological (`K = 3`) mode and
    /// asserts `state.n_state`/`state.n_buckets` are equal — a state dimension
    /// that instead tracked `n_blks` would silently misalign the trial-state
    /// broadcast and the cut coefficients between the two modes.
    #[test]
    fn state_dimension_equal_across_parallel_and_chronological_with_travel_time_on() {
        let parallel = build_setup(BlockMode::Parallel, single_block("B0", 720.0));
        let chronological = build_setup(BlockMode::Chronological, three_chronological_blocks());

        let parallel_state = parallel.stage_state();
        let chronological_state = chronological.stage_state();

        assert!(
            parallel_state.n_buckets > 0,
            "the declared arc must actually size a bucket dimension"
        );
        assert_eq!(
            parallel_state.n_buckets, chronological_state.n_buckets,
            "n_buckets must not depend on block_mode/n_blks"
        );
        assert_eq!(
            parallel_state.n_state, chronological_state.n_state,
            "n_state must not depend on block_mode/n_blks"
        );
    }
}

/// End-to-end regression: an FPHA hydro's stage-specific `equivalent_productivity`
/// (`rho_eq`) override must resolve by the study's DOMAIN `Stage::id`, never by the
/// 0-based study position. The two coincide on every other deterministic fixture (all
/// declare 0-based, contiguous-from-zero stage ids), so only a fixture whose domain
/// ids are offset from position — here: 10, 11, 12 at positions 0, 1, 2 — can surface
/// a position-keyed read. The fixture also carries VHA geometry + `rho_esp` for the
/// FPHA hydro, so a mis-keyed lookup falls through to a silently WRONG derived
/// coefficient rather than the loud `FphaMissingEquivalentProductivity` error — the
/// hazard this module pins.
mod nonzero_stage_fpha_override_regression {
    use super::common::row_layout::hydro_stage_value;
    use novomodelo_io::config::SimulationSelection;
    use std::path::{Path, PathBuf};

    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_core::{EntityId, StageId};
    use novomodelo_io::HydroEnergyProductivityRow;
    use novomodelo_sddp::energy_conversion::build_hydro_energy_productivity_override;
    use novomodelo_sddp::hydro_models::prepare_hydro_models;
    use novomodelo_sddp::setup::prepare_stochastic;
    use novomodelo_sddp::{SimulationScenarioResult, StudySetup};

    use super::common::parity_hash::compute_parity_hash;
    use super::common::permute::permute_case;
    use super::common::{build_setup_for_case, run_simulation};

    /// Fixed seed for this fixture's fast, non-golden default-CI declaration-
    /// order-invariance probe; the full seeded-shuffle matrix lives in
    /// `tests/parity.rs`'s `shuffle_matrix_<case>` tests.
    const PERMUTATION_SEED: u64 = 20_260_711;

    /// Domain stage id (`Stage::id`) carrying the override row, and the corresponding
    /// 0-based study position — see `stages.json` / `hydro_energy_productivity.parquet`
    /// under [`case_dir`]. Position 1 is deliberately NOT equal to domain id 11: that
    /// gap is what a position-keyed lookup would miss.
    const OVERRIDE_DOMAIN_STAGE_ID: i32 = 11;
    const OVERRIDE_STAGE_POSITION: u32 = 1;
    const OVERRIDE_RHO_EQ: f64 = 4.2;
    const FPHA_HYDRO_ID: i32 = 0;

    fn case_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nonzero_stage_fpha_override")
    }

    /// Return hydro `hydro_id`'s equivalent productivity at study `position`. The stage
    /// results are emitted in ascending study order, so the position is the ordinal
    /// index, NOT the `stage_id` column value, which carries the (non-0-based) domain
    /// id after the output-axis re-key. The fixture trains and simulates exactly
    /// one scenario, so the flattened stage list is that single scenario's ordered
    /// stages.
    fn equivalent_productivity_at(
        scenario_results: &[SimulationScenarioResult],
        position: u32,
        hydro_id: i32,
    ) -> f64 {
        let stage = scenario_results
            .iter()
            .flat_map(|s| &s.stages)
            .nth(position as usize)
            .unwrap_or_else(|| panic!("no stage at position {position}"));
        hydro_stage_value(&stage.hydros, hydro_id, |h| {
            h.equivalent_productivity_mw_per_m3s
        })
    }

    /// The override's domain stage resolves the override value; its un-overridden
    /// neighbors resolve the SAME VHA+`rho_esp`-derived value, which differs from the
    /// override — the distinguishing-value pattern the fixture is built to produce
    /// (`[derived, OVERRIDE_RHO_EQ, derived]` across positions 0, 1, 2).
    ///
    /// Negative control (documented here per the discrimination requirement, not
    /// executed): reverting the domain-`StageId`-keyed accessors to a position-keyed
    /// `usize` makes `equivalent_productivity(hydro, stage)` search the override table
    /// for `stage_id == Some(1)` (the study position) instead of `Some(11)` (the domain
    /// id). No row matches position 1, so the lookup would fall through to the
    /// VHA+`rho_esp` derivation exactly like positions 0 and 2 — the `assert_ne`-style
    /// distinctness check below would then compare two equal `derived` values and fail.
    /// [`position_keyed_lookup_misses_the_domain_keyed_override_row`] demonstrates that
    /// exact miss directly, through the same public accessor, without reverting any
    /// production code.
    #[test]
    fn fpha_override_resolves_by_domain_stage_id_end_to_end() {
        let dir = case_dir();
        let (_result, scenario_results, _summary) = super::run_with_simulation(&dir);

        // The output re-key stamps the DOMAIN stage id (not the 0-based position)
        // into every result row: the stage at study position 1 carries stage_id 11.
        let stage_at_override = scenario_results
            .iter()
            .flat_map(|s| &s.stages)
            .nth(OVERRIDE_STAGE_POSITION as usize)
            .expect("override stage present");
        #[allow(clippy::cast_possible_wrap)]
        {
            assert_eq!(
                stage_at_override.stage_id as i32, OVERRIDE_DOMAIN_STAGE_ID,
                "output stage_id must carry the declared domain id, not the study position"
            );
        }

        let at_override =
            equivalent_productivity_at(&scenario_results, OVERRIDE_STAGE_POSITION, FPHA_HYDRO_ID);
        assert_eq!(
            at_override.to_bits(),
            OVERRIDE_RHO_EQ.to_bits(),
            "domain stage_id={OVERRIDE_DOMAIN_STAGE_ID} (position {OVERRIDE_STAGE_POSITION}) \
             must read the override value exactly"
        );

        let before = equivalent_productivity_at(&scenario_results, 0, FPHA_HYDRO_ID);
        let after = equivalent_productivity_at(&scenario_results, 2, FPHA_HYDRO_ID);
        assert_eq!(
            before.to_bits(),
            after.to_bits(),
            "both un-overridden neighbors must read the SAME VHA+rho_esp-derived value"
        );
        assert!(
            (before - OVERRIDE_RHO_EQ).abs() > 0.5,
            "the derived neighbor value ({before}) must be clearly distinct from the \
             override ({OVERRIDE_RHO_EQ}) — otherwise a position-keyed miss would be \
             indistinguishable from a correct domain-keyed hit"
        );
    }

    /// Direct discrimination through the public accessor
    /// `HydroEnergyProductivityOverride::equivalent_productivity` (never reverting the
    /// production fix): the SAME override row resolves when keyed by its domain
    /// `StageId(11)` and misses when keyed by the study POSITION `StageId(1)` — the read
    /// a position-keyed accessor would have performed pre-fix. This is the negative
    /// control: a `StageId(1)` key returning `Some(_)` here would mean the accessor no
    /// longer discriminates domain id from position, and
    /// [`fpha_override_resolves_by_domain_stage_id_end_to_end`] would then be unable to
    /// fail under a position-keyed regression.
    #[test]
    fn position_keyed_lookup_misses_the_domain_keyed_override_row() {
        let row = HydroEnergyProductivityRow {
            hydro_id: EntityId(FPHA_HYDRO_ID),
            stage_id: Some(OVERRIDE_DOMAIN_STAGE_ID),
            equivalent_productivity_mw_per_m3s: Some(OVERRIDE_RHO_EQ),
            reference_outflow_m3s: None,
            specific_productivity_mw_per_m3s_per_m: None,
            integrated_equivalent_productivity_mw_per_m3s: None,
        };
        let table = build_hydro_energy_productivity_override(&[row]).expect("override builds");

        let position_as_stage_id =
            StageId(i32::try_from(OVERRIDE_STAGE_POSITION).expect("position fits i32"));
        assert_eq!(
            table.equivalent_productivity(EntityId(FPHA_HYDRO_ID), position_as_stage_id),
            None,
            "a position-keyed lookup (StageId(1)) must miss the row declared at domain id 11"
        );
        assert_eq!(
            table.equivalent_productivity(
                EntityId(FPHA_HYDRO_ID),
                StageId(OVERRIDE_DOMAIN_STAGE_ID)
            ),
            Some(OVERRIDE_RHO_EQ),
            "a domain-id-keyed lookup (StageId(11)) must hit the declared row"
        );
    }

    /// Declaration-order invariance: a seeded permutation of every
    /// [`permute_case`]-classified registry (hydros, production models,
    /// stages, storage/filling entries) must not change the parity hash — the
    /// override fix must not depend on how the study's entities were
    /// declared. The full seeded-shuffle matrix (more registries, more
    /// permutations) lives in `tests/parity.rs`'s `shuffle_matrix_<case>`
    /// tests; this is the fast, non-golden default-CI probe for this fixture.
    #[test]
    fn declaration_order_permutation_parity_hash_is_identical() {
        let base_dir = case_dir();
        let permuted_dir = permute_case(&base_dir, PERMUTATION_SEED);

        let (setup_a, results_a) = train_and_simulate_setup(&base_dir);
        let (setup_b, results_b) = train_and_simulate_setup(permuted_dir.path());

        let hash_a = compute_parity_hash(&setup_a, results_a);
        let hash_b = compute_parity_hash(&setup_b, results_b);

        assert_eq!(
            hash_a, hash_b,
            "declaration-order invariance violated: base hash={hash_a}, permuted hash={hash_b}"
        );
    }

    /// Train + one-scenario-simulate `dir` and return the finished [`StudySetup`]
    /// alongside the drained per-scenario results, so [`compute_parity_hash`] (which
    /// needs both the FCF and the simulation trajectory) has both in scope.
    fn train_and_simulate_setup(dir: &Path) -> (StudySetup, Vec<SimulationScenarioResult>) {
        let config_path = dir.join("config.json");
        let config = novomodelo_io::parse_config(&config_path).expect("config must parse");
        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(dir).expect("load_case must succeed");

        let pr = prepare_stochastic(
            system,
            dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = pr.system;
        let stochastic = pr.stochastic;

        let hydro_models =
            prepare_hydro_models(&system, dir, false).expect("prepare_hydro_models must succeed");

        let mut config_with_sim = config.clone();
        config_with_sim.simulation.enabled = true;
        config_with_sim.simulation.selection =
            Some(SimulationSelection::Sampled { num_scenarios: 1 });

        let mut setup =
            build_setup_for_case(dir, &config_with_sim, &system, stochastic, hydro_models);
        let scenario_results = run_simulation(&mut setup, 1);
        (setup, scenario_results)
    }
}

/// End-to-end regression for the `CalendarMonth` evaporation-month fix: a
/// `Custom`-cycle stage whose `season_id` deliberately differs from its calendar
/// month must still resolve evaporation by the TRUE calendar month derived from
/// `start_date`, and a `Weekly`-cycle evaporating stage (`season_id >= 12`) must
/// not hard-error at setup. Both fixtures route through the full
/// `novomodelo_io::load_case_with_artifacts` -> `prepare_stochastic` ->
/// `prepare_hydro_models` pipeline every other deterministic case uses — the
/// season-parsing path the fix's own unit tests (`model/temporal/stage_key.rs`
/// in `novomodelo-core`, `hydro_models/evaporation.rs`) construct `Stage` values
/// directly and never exercise.
mod custom_weekly_evaporation_regression {
    use std::path::{Path, PathBuf};

    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_sddp::hydro_models::{
        EvaporationModel, EvaporationModelSet, prepare_hydro_models,
    };
    use novomodelo_sddp::setup::prepare_stochastic;

    fn custom_case_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/custom_cycle_evaporation_month_mismatch")
    }

    fn weekly_case_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/weekly_cycle_evaporation")
    }

    /// Run `dir` through the same `load_case_with_artifacts` -> `prepare_stochastic` ->
    /// `prepare_hydro_models` pipeline `run_deterministic` uses internally, and
    /// return the resolved evaporation models. Without the calendar-month
    /// derivation, the Weekly fixture panics here (`season_id >= 12` ->
    /// `SddpError::Validation` surfaces through the `.expect` below).
    fn resolve_evaporation(dir: &Path) -> EvaporationModelSet {
        let config =
            novomodelo_io::parse_config(&dir.join("config.json")).expect("config must parse");
        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(dir).expect("load_case must succeed");
        let pr = prepare_stochastic(
            system,
            dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let hydro_models = prepare_hydro_models(&pr.system, dir, false)
            .expect("prepare_hydro_models must succeed (season_id >= 12 must resolve)");
        hydro_models.evaporation
    }

    /// Both fixtures' hydro shares the VHA curve
    /// `resolve_evaporation_known_geometry_produces_correct_coefficients`
    /// (`hydro_models/evaporation.rs`) already pins: volumes `[100, 200, 300, 400,
    /// 500]` hm3, areas `[1.0, 1.5, 2.0, 2.5, 3.0]` km2, giving an already-verified
    /// constant slope — so the reference-volume area (`A_REF`) and its derivative
    /// (`DA_DV`) at the reservoir's midpoint volume (`REFERENCE_VOLUME_HM3`) are
    /// known constants here rather than recomputed from geometry.
    const A_REF: f64 = 2.0;
    const DA_DV: f64 = 0.005;
    const REFERENCE_VOLUME_HM3: f64 = 300.0;
    /// Evaporation divides by the CALENDAR month, not the stage's nominal 730 h:
    /// both fixture stages sit in 30-day months (June, November) = 720 h.
    const MONTH_HOURS: f64 = 720.0;

    /// Independent replication (not a call into production code) of the Taylor
    /// linearization `resolve_evaporation_core` computes for a given
    /// `monthly_evaporation_mm`, at this fixture's known geometry constants — the
    /// Tier-4 analytical-derivation pattern.
    fn expected_coefficients(monthly_evaporation_mm: f64) -> (f64, f64) {
        let mm_km2_to_m3s = 1.0 / (3.6 * MONTH_HOURS);
        let slope = mm_km2_to_m3s * monthly_evaporation_mm * DA_DV;
        let intercept =
            mm_km2_to_m3s * monthly_evaporation_mm * A_REF - slope * REFERENCE_VOLUME_HM3;
        (slope, intercept)
    }

    fn linearized_at(models: &EvaporationModelSet, stage_position: usize) -> (f64, f64) {
        match models.model(0) {
            EvaporationModel::Linearized { coefficients, .. } => {
                let c = &coefficients[stage_position];
                (c.volume_slope_m3s_per_hm3, c.intercept_m3s)
            }
            none @ EvaporationModel::None => {
                panic!("expected Linearized evaporation, got {none:?}")
            }
        }
    }

    /// `custom_cycle_evaporation_month_mismatch/system/hydros.json`'s
    /// `evaporation.coefficients_mm`, duplicated here so the expected values
    /// below are self-contained.
    const COEFFICIENTS_MM: [f64; 12] = [
        10.0, 20.0, 1.0, 40.0, 50.0, 60.0, 70.0, 1.0, 90.0, 100.0, 110.0, 120.0,
    ];

    /// Positive assertion plus analytic negative control (the fix is never
    /// reverted; the wrong lookup's value is asserted against instead): stage
    /// 0 (`start_date` 2024-06-01, `season_id = 2`) and stage 1 (`start_date`
    /// 2024-11-01, `season_id = 7`) each resolve evaporation from
    /// `coefficients_mm[month_of(stage)]` (index 5 = June = 60.0, index 10 =
    /// November = 110.0), never `coefficients_mm[season_id]` (index 2 = 1.0,
    /// index 7 = 1.0 — the value a `season_id`-keyed lookup would read instead).
    /// A checkout with `month_of` reverted to `stage.season_id` directly would
    /// make the first two assertions below fail: the resolved intercepts would
    /// equal `wrong_intercept0`/`wrong_intercept1` instead of
    /// `expected_intercept0`/`expected_intercept1`.
    #[test]
    fn custom_cycle_evaporation_indexes_by_calendar_month_not_season_id() {
        let dir = custom_case_dir();
        let models = resolve_evaporation(&dir);

        let (slope0, intercept0) = linearized_at(&models, 0);
        let (slope1, intercept1) = linearized_at(&models, 1);

        let (expected_slope0, expected_intercept0) = expected_coefficients(COEFFICIENTS_MM[5]);
        let (expected_slope1, expected_intercept1) = expected_coefficients(COEFFICIENTS_MM[10]);
        let (_, wrong_intercept0) = expected_coefficients(COEFFICIENTS_MM[2]);
        let (_, wrong_intercept1) = expected_coefficients(COEFFICIENTS_MM[7]);

        assert!(
            (slope0 - expected_slope0).abs() < 1e-12
                && (intercept0 - expected_intercept0).abs() < 1e-9,
            "stage 0 (June, season_id=2) must use coefficients_mm[5]=60.0: expected \
             (slope={expected_slope0}, intercept={expected_intercept0}), got \
             (slope={slope0}, intercept={intercept0})"
        );
        assert!(
            (slope1 - expected_slope1).abs() < 1e-12
                && (intercept1 - expected_intercept1).abs() < 1e-9,
            "stage 1 (November, season_id=7) must use coefficients_mm[10]=110.0: expected \
             (slope={expected_slope1}, intercept={expected_intercept1}), got \
             (slope={slope1}, intercept={intercept1})"
        );

        assert!(
            (intercept0 - wrong_intercept0).abs() > 0.005,
            "stage 0's resolved intercept ({intercept0}) must be far from the season_id=2-keyed \
             value ({wrong_intercept0}) — otherwise a season_id-keyed regression would be \
             indistinguishable from the fix"
        );
        assert!(
            (intercept1 - wrong_intercept1).abs() > 0.005,
            "stage 1's resolved intercept ({intercept1}) must be far from the season_id=7-keyed \
             value ({wrong_intercept1}) — otherwise a season_id-keyed regression would be \
             indistinguishable from the fix"
        );
    }

    /// A Weekly-cycle evaporating study (`season_id` 21 and 26, both `>= 12`)
    /// does not return `SddpError::Validation` at setup, and training
    /// completes and converges. Without the calendar-month derivation,
    /// [`super::run_deterministic`] panics on this fixture inside
    /// `prepare_hydro_models`'s `.expect("prepare_hydro_models must succeed")`.
    #[test]
    fn weekly_cycle_evaporation_sets_up_and_converges() {
        let dir = weekly_case_dir();

        let models = resolve_evaporation(&dir);
        assert!(
            matches!(models.model(0), EvaporationModel::Linearized { .. }),
            "hydro 0 must resolve a Linearized evaporation model, got {:?}",
            models.model(0)
        );

        let result = super::run_deterministic(&dir);
        assert!(
            result.iterations <= 10,
            "weekly evaporation case must converge quickly: iterations={}",
            result.iterations
        );
        assert!(
            result.final_gap.abs() < 1e-6,
            "weekly evaporation case must converge: gap={:.2e}",
            result.final_gap
        );
    }
}

#[cfg(feature = "test-support")]
mod k_fan_branching_sampled_coverage {
    //! Branching-graph end-to-end sampled coverage on the DECOMP K-fan fixture
    //! (`novomodelo_sddp::test_support::k_fan_setup`): a declared root fanning into
    //! `K` distinct nodes, each with its own leaf, `num_nodes > n_pools` via
    //! leaf sharing — a shape a chain-only suite cannot reach, where a
    //! canonical-node-position-as-pool-id conflation bug would misroute or
    //! overflow a pool instead of hiding behind `node_index == pool_id`.
    //! Exercises the per-node forward frontier, the reverse-topological
    //! backward sweep, and the per-pool trial-state routing end-to-end.

    use novomodelo_sddp::scenario_result_channel;
    use std::collections::HashSet;

    use novomodelo_sddp::SimulationWeighting;
    use novomodelo_sddp::TrainingOutcome;
    use novomodelo_sddp::aggregate_simulation;
    use novomodelo_sddp::setup::{NodePos, StageIdx};
    use novomodelo_sddp::test_support::k_fan_setup;
    use novomodelo_solver::ActiveSolver;

    use super::common::StubComm;

    const K: usize = 12;
    const FORWARD_PASSES: u32 = 3;
    const MAX_ITERATIONS: u32 = 5;

    /// Train the K-fan fixture single-rank single-thread `sampled`, panicking
    /// on any training error (a stored-cut slot out-of-bounds panics INSIDE
    /// `train` via `CutPool::add_cut`'s own `debug_assert`, before this
    /// function returns).
    fn train_k_fan() -> (novomodelo_sddp::test_support::KFanFixture, TrainingOutcome) {
        let mut fixture = k_fan_setup(K, FORWARD_PASSES, MAX_ITERATIONS);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = fixture
            .setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("k_fan training must return Ok");
        assert!(
            outcome.error.is_none(),
            "k_fan training must not error: {:?}",
            outcome.error
        );
        (fixture, outcome)
    }

    /// Cuts appended to `pool_id` during `iteration`, read from the trained
    /// [`novomodelo_sddp::CutPool`]'s own per-slot metadata — never a hard-coded
    /// count. Every appended cut is 1:1 with a trial point routed to this
    /// node this iteration (`compute_one_backward_node`'s
    /// `debug_assert_eq!(staged_cuts_buf.len(), trial_points.len())`), so
    /// this count IS the seed-deterministic sampled visit count.
    fn cuts_in_iteration(
        fixture: &novomodelo_sddp::test_support::KFanFixture,
        pool_id: usize,
        iteration: u64,
    ) -> u64 {
        let pool = &fixture.setup.fcf.pools[pool_id];
        let mut count = 0u64;
        for slot in 0..pool.populated() {
            if pool.is_active(slot) && pool.metadata(slot).iteration_generated == iteration {
                count += 1;
            }
        }
        count
    }

    /// Load-bearing coverage gate: trains without panic (proving no
    /// out-of-bounds cut slot — `CutPool::add_cut`'s
    /// `debug_assert!(slot < capacity)` would panic first), then cross-checks
    /// the routing structurally: the root (the sole stage-0 node) gets
    /// exactly `forward_passes` cuts every iteration; the K fan nodes'
    /// per-iteration cut counts sum to exactly `forward_passes` (every trial
    /// point routes to exactly one fan node — neither dropped nor
    /// double-routed); and the shared leaf pool never receives a cut (a leaf
    /// has no successor to generate one for).
    #[test]
    fn k_fan_sampled_routing_sums_to_forward_passes_with_no_oob() {
        let (fixture, _outcome) = train_k_fan();
        let node_graph = &fixture.setup.inputs.node_graph;

        let cut_generating: Vec<NodePos> = (0..node_graph.nodes.len())
            .map(NodePos)
            .filter(|&pos| !node_graph.successors[pos].is_empty())
            .collect();
        assert_eq!(
            cut_generating.len(),
            1 + K,
            "K-fan power precondition: exactly 1 root + K fan nodes must be cut-generating"
        );
        let root_pos = *cut_generating
            .iter()
            .find(|&&pos| node_graph.nodes[pos].stage == StageIdx(0))
            .expect("the root is cut-generating and is the fixture's sole stage-0 node");
        let fan_positions: Vec<NodePos> = cut_generating
            .iter()
            .copied()
            .filter(|&pos| pos != root_pos)
            .collect();
        assert_eq!(
            fan_positions.len(),
            K,
            "K distinct fan nodes must be cut-generating"
        );

        let leaf_positions: Vec<NodePos> = (0..node_graph.nodes.len())
            .map(NodePos)
            .filter(|&pos| node_graph.successors[pos].is_empty())
            .collect();
        assert_eq!(leaf_positions.len(), K, "K leaves, one per fan branch");
        let leaf_pool = node_graph.nodes[leaf_positions[0]].pool_id;
        for &pos in &leaf_positions {
            assert_eq!(
                node_graph.nodes[pos].pool_id, leaf_pool,
                "every leaf must share the one leaf-sharing pool"
            );
        }
        assert_eq!(
            fixture.setup.fcf.pools[leaf_pool].populated(),
            0,
            "a leaf has no successor, so it must never generate a cut"
        );

        let mut touched_fan_nodes = HashSet::new();
        let root_pool = node_graph.nodes[root_pos].pool_id;
        for iteration in 1..=u64::from(MAX_ITERATIONS) {
            assert_eq!(
                cuts_in_iteration(&fixture, root_pool, iteration),
                u64::from(FORWARD_PASSES),
                "iteration {iteration}: the root is the sole stage-0 node, so every forward \
                 trial point reaches it — its per-iteration cut count must always equal \
                 forward_passes"
            );

            let mut fan_total = 0u64;
            for &pos in &fan_positions {
                let pool_id = node_graph.nodes[pos].pool_id;
                let count = cuts_in_iteration(&fixture, pool_id, iteration);
                assert!(
                    count <= u64::from(FORWARD_PASSES),
                    "iteration {iteration}: fan node at position {pos} (pool {pool_id}) got \
                     {count} cuts, exceeding forward_passes ({FORWARD_PASSES}) — over-routed"
                );
                if count > 0 {
                    touched_fan_nodes.insert(pos);
                }
                fan_total += count;
            }
            assert_eq!(
                fan_total,
                u64::from(FORWARD_PASSES),
                "iteration {iteration}: the K fan nodes' per-iteration cut counts must sum to \
                 forward_passes — every forward trial point routes to EXACTLY one fan node, \
                 never zero (dropped) and never more than one (double-routed)"
            );
        }

        assert!(
            touched_fan_nodes.len() >= 2,
            "power precondition: the run must genuinely touch >= 2 distinct fan nodes over \
             {MAX_ITERATIONS} iterations (touched {}), or cross-node misrouting has nothing \
             to be caught against",
            touched_fan_nodes.len()
        );
    }

    /// Sampled scale gate: sampled solves-per-iteration equals the sampled
    /// node-visit work — every one of `forward_passes` trial points visits
    /// exactly `path_length` nodes (root, its sampled fan node, that fan
    /// node's leaf), so the forward-phase LP-solve count is
    /// `forward_passes * path_length` every iteration, strictly below the
    /// per-path enumeration `enumerated_scenario_count` — never the exact
    /// per-node enumerated visit count (unwired: enumerated execution beyond
    /// a derived count of 1 is not yet admitted).
    #[test]
    fn k_fan_sampled_forward_solves_equal_visit_work_below_enumerated() {
        let (fixture, outcome) = train_k_fan();

        let path_length = 1 + fixture
            .setup
            .inputs
            .node_graph
            .nodes
            .iter()
            .map(|n| n.stage.0)
            .max()
            .expect("the K-fan graph has at least one node") as u64;
        assert_eq!(
            path_length, 3,
            "the K-fan is root -> fan -> leaf, 3 stages deep"
        );

        let expected = u64::from(fixture.forward_passes) * path_length;
        assert!(
            expected < fixture.enumerated_scenario_count,
            "power precondition: forward_passes * path_length ({expected}) must be strictly \
             below enumerated_scenario_count ({}) — otherwise sampled and enumerated scale \
             are indistinguishable on this fixture",
            fixture.enumerated_scenario_count
        );

        for iteration in 1..=u64::from(MAX_ITERATIONS) {
            let forward_solves: u64 = outcome
                .result
                .solver_stats_log
                .iter()
                .filter(|e| e.iteration == iteration && e.phase == "forward")
                .map(|e| e.delta.lp_solves)
                .sum();
            assert_eq!(
                forward_solves, expected,
                "iteration {iteration}: forward-phase LP solves must equal forward_passes * \
                 path_length — a regression toward per-path enumeration would instead scale \
                 with K"
            );
            assert!(
                forward_solves < fixture.enumerated_scenario_count,
                "iteration {iteration}: sampled forward work ({forward_solves}) must stay \
                 strictly below the per-path enumeration ({})",
                fixture.enumerated_scenario_count
            );
        }
    }

    /// A declared branching graph went infeasible past ~2 iterations before the
    /// per-pool frozen overlay landed (a leaf stage's frozen template embedded a
    /// fan node's cut, and the terminal leaf's pinned theta then made the LP
    /// infeasible). This asserts the K-fan trains the full run without an
    /// `Infeasible { .. }`, that the frozen overlay is per POOL (not per stage),
    /// and that each node genuinely warm-starts from its OWN node basis — the
    /// offered bases are reused and every one is accepted (no slot-identity
    /// reconstruction failure), not silently all-cold.
    #[test]
    fn k_fan_trains_per_pool_frozen_with_reused_node_bases() {
        let (fixture, outcome) = train_k_fan();
        let result = outcome.result;

        assert!(
            result.iterations >= 3,
            "the K-fan must train at least 3 iterations (ran {})",
            result.iterations
        );
        assert!(result.final_lb.is_finite(), "final_lb must be finite");

        // The frozen overlay is one template per POOL, and this fixture has
        // strictly more pools than stages (leaf sharing gives n_pools = K+2 over
        // 3 stages) — so a per-stage overlay could not have produced this length.
        let node_graph = &fixture.setup.inputs.node_graph;
        let n_pools = node_graph.n_pools;
        let n_stages: usize = node_graph
            .nodes
            .iter()
            .map(|n| n.stage)
            .collect::<HashSet<_>>()
            .len();
        assert!(
            n_pools > n_stages,
            "the K-fan must have more pools ({n_pools}) than stages ({n_stages}) via leaf sharing"
        );
        let frozen = result
            .frozen_templates
            .as_ref()
            .expect("training always returns frozen templates");
        assert_eq!(
            frozen.len(),
            n_pools,
            "frozen overlay must carry one template per pool, not per stage"
        );

        // Warm-start reuse: forward+backward solves offer stored node bases, and
        // every offer is accepted. A broken (m, stage) key would alias sibling
        // nodes, the node_id guard would turn each into a cold solve (no offer),
        // and `basis_offered` would collapse; a broken slot-identity
        // reconstruction would instead raise `basis_consistency_failures`.
        let (offered, rejected) = result
            .solver_stats_log
            .iter()
            .filter(|e| e.phase == "forward" || e.phase == "backward")
            .fold((0u64, 0u64), |(o, r), e| {
                (
                    o + e.delta.basis_offered,
                    r + e.delta.basis_consistency_failures,
                )
            });
        assert!(
            offered > 0,
            "branching warm-start must reuse node bases (basis_offered > 0), not solve all-cold"
        );
        assert_eq!(
            rejected, 0,
            "every offered node basis must reconstruct by slot and be accepted \
             (basis_consistency_failures must be 0), got {rejected}"
        );
    }

    /// Branching SIMULATION: each scenario's sampled walk visits a fan node and
    /// its leaf, and each stage solve must load the VISITED node's own pool
    /// frozen template (the per-pool overlay), not a per-stage mix. Pre-fix this
    /// went infeasible the same way training did. Asserts every scenario
    /// simulates to a finite cost.
    #[test]
    fn k_fan_simulation_loads_visited_node_pool_cuts() {
        let (mut fixture, outcome) = train_k_fan();
        let result = outcome.result;

        // Simulate one scenario per enumerated fan path so several distinct
        // visited nodes (hence distinct pools) are exercised.
        let n_scenarios = u32::try_from(K).expect("K fits u32");
        fixture.setup.simulation_config.n_scenarios = n_scenarios;

        let comm = StubComm;
        let mut pool = fixture
            .setup
            .create_workspace_pool(&comm, 1, ActiveSolver::new)
            .expect("simulation workspace pool must build");

        let io_capacity = fixture.setup.simulation_config.io_channel_capacity;
        let (result_tx, result_rx) = scenario_result_channel(io_capacity);
        let drain = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

        let local_costs = fixture
            .setup
            .simulate(
                &mut pool.workspaces,
                &comm,
                &result_tx,
                None,
                result.frozen_templates.as_deref(),
                &result.basis_cache,
            )
            .expect("branching simulation must not go infeasible");
        drop(result_tx);
        let scenario_results = drain.join().expect("drain thread must not panic");

        assert_eq!(
            scenario_results.len(),
            n_scenarios as usize,
            "every simulated scenario must produce a result"
        );
        for r in &scenario_results {
            assert!(
                r.total_cost.is_finite(),
                "scenario {} cost must be finite (a per-stage frozen mix would infeasible)",
                r.scenario_id
            );
        }
        assert_eq!(
            local_costs.costs.len(),
            n_scenarios as usize,
            "compact cost buffer must carry one entry per scenario"
        );
        let (summary, _gathered) = aggregate_simulation(
            &local_costs.costs,
            fixture.setup.simulation_config(),
            &comm,
            SimulationWeighting::Uniform,
        )
        .expect("aggregate_simulation must succeed");
        assert!(
            summary.mean_cost.is_finite(),
            "aggregate mean simulation cost must be finite"
        );
    }
}

mod k_fan_enumerated_exact_bound {
    //! Enumerated all-paths forward on the DECOMP K-fan (`K >= 2`): the exhaustive
    //! engine visits every distinct node once, reconstructs each root->leaf path's
    //! cost, and reduces the exact bound `Σ_ℓ P(ℓ)·C(ℓ)`. The lower bound (an
    //! independent root Bellman evaluation) is the reference the exact upper bound
    //! must close to; the forward LP-solve total pins the dedup scale gate.

    use novomodelo_sddp::TrainingOutcome;
    use novomodelo_sddp::test_support::{k_fan_setup_enumerated, try_k_fan_simulation_enumerated};
    use novomodelo_solver::ActiveSolver;

    use super::common::StubComm;

    const K: usize = 4;
    const MAX_ITERATIONS: u32 = 15;

    fn train() -> (novomodelo_sddp::test_support::KFanFixture, TrainingOutcome) {
        let mut fixture = k_fan_setup_enumerated(K, MAX_ITERATIONS);
        assert_eq!(
            u64::from(fixture.forward_passes),
            fixture.enumerated_scenario_count,
            "enumerated forward_passes must resolve to the graph's path count"
        );
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = fixture
            .setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("enumerated K-fan training must return Ok");
        assert!(
            outcome.error.is_none(),
            "enumerated K-fan training must not error: {:?}",
            outcome.error
        );
        (fixture, outcome)
    }

    /// The exact upper bound `Σ_ℓ P(ℓ)·C(ℓ)` closes to the independent lower-bound
    /// root evaluation (the reference), with a zero CI half-width (a deduplicated
    /// enumeration carries no sampling distribution). Trains `>= 3` iterations
    /// without an `Infeasible`.
    #[test]
    fn enumerated_k_fan_closes_lb_to_exact_ub_with_zero_ci() {
        let (_fixture, outcome) = train();
        let result = outcome.result;

        assert!(
            result.iterations >= 3,
            "must train >= 3 iterations (ran {})",
            result.iterations
        );
        assert!(result.final_lb.is_finite() && result.final_ub.is_finite());

        let tol = 1e-6 * result.final_ub.abs().max(1.0);
        assert!(
            (result.final_ub - result.final_lb).abs() <= tol,
            "the exact UB {} must close to the independent LB {} within {tol}",
            result.final_ub,
            result.final_lb,
        );
        assert_eq!(
            result.final_ub_std, 0.0,
            "an enumerated bound has no sampling distribution: std must be 0"
        );
    }

    /// Dedup scale gate: the enumerated forward solves each distinct node
    /// exactly once, so the per-iteration forward LP-solve total equals
    /// `Σ forward_solve_counts` (the node count on a `|Ω|=1` tree), strictly
    /// below the naive per-path total `enumerated_scenario_count * path_length`.
    #[test]
    fn enumerated_k_fan_forward_solves_equal_dedup_total_below_naive() {
        let (fixture, outcome) = train();
        let node_graph = &fixture.setup.inputs.node_graph;

        // Σ forward_solve_counts on a |Ω|=1 tree == the node count (π(n) = 1).
        let dedup_total = node_graph.nodes.len() as u64;
        let path_length = 1 + node_graph
            .nodes
            .iter()
            .map(|n| n.stage.0)
            .max()
            .expect("the K-fan has nodes") as u64;
        assert_eq!(path_length, 3, "root -> fan -> leaf");
        let naive_total = fixture.enumerated_scenario_count * path_length;
        assert!(
            dedup_total < naive_total,
            "dedup total ({dedup_total}) must be strictly below naive per-path re-solving \
             ({naive_total})"
        );

        for iteration in 1..=u64::from(MAX_ITERATIONS).min(outcome.result.iterations) {
            let forward_solves: u64 = outcome
                .result
                .solver_stats_log
                .iter()
                .filter(|e| e.iteration == iteration && e.phase == "forward")
                .map(|e| e.delta.lp_solves)
                .sum();
            assert_eq!(
                forward_solves, dedup_total,
                "iteration {iteration}: enumerated forward must solve each node once \
                 (total {dedup_total}), not re-solve shared prefixes per path"
            );
        }
    }

    /// The simulation-enumerated admissibility guard admits any derived leaf-path
    /// count on a single-predecessor tree: an enumerated `K >= 2` simulation setup
    /// resolves `Ok`, with `n_scenarios` set to the derived count `K`.
    #[test]
    fn enumerated_k_ge_2_simulation_is_admitted() {
        let setup = try_k_fan_simulation_enumerated(K)
            .expect("enumerated K>=2 simulation must be admitted on a single-predecessor tree");
        assert_eq!(
            setup.simulation_config.n_scenarios,
            u32::try_from(K).expect("K fits u32"),
            "n_scenarios must resolve to the derived leaf-path count K"
        );
    }
}

mod visit_bound_overflow_guard {
    //! The release-active visit-bound overflow guard
    //! (`check_visit_bound` in `training/backward_pass_state.rs`): a named
    //! rejection when a realized routed count exceeds a pool's statistical
    //! `pool_cut_stride` floor, and structural non-firing on chain and
    //! enumerated graphs.

    use std::path::Path;

    use novomodelo_sddp::SddpError;
    use novomodelo_sddp::setup::NodePos;
    use novomodelo_sddp::test_support::{k_fan_setup, k_fan_setup_enumerated};
    use novomodelo_solver::ActiveSolver;

    use super::common::StubComm;
    use super::run_deterministic_with_setup;

    /// K=2, F=8: the smallest combination found by a documented sweep over
    /// `(k_fan branch count, forward_passes, max_iterations)` whose
    /// SAMPLED routing — under `k_fan_setup`'s fixed training seed — realizes
    /// a routed count above a fan pool's capped stride within the iteration
    /// budget (the sweep tried k in 2..=30, forward_passes in 3..=20, and
    /// max_iterations up to 50; every other combination trained clean the
    /// whole way). Overflow first occurs at iteration <= 27; 30 sits
    /// comfortably past that.
    const K: usize = 2;
    const FORWARD_PASSES: u32 = 8;
    const MAX_ITERATIONS: u32 = 30;

    /// Constructs a fixture whose capped stride sits strictly below a
    /// realizable routed count, drives training past it, and asserts the
    /// named rejection.
    #[test]
    fn overflow_guard_rejects_realized_visit_count_above_stride() {
        let mut fixture = k_fan_setup(K, FORWARD_PASSES, MAX_ITERATIONS);

        // Precondition (asserted, not assumed): some fan pool's capped
        // stride sits STRICTLY below forward_passes, the realizable routed
        // ceiling — otherwise an overflow cannot occur on this fixture at
        // all and the test below would pass vacuously.
        let node_graph = &fixture.setup.inputs.node_graph;
        let capped_pool = (0..node_graph.nodes.len())
            .map(NodePos)
            .filter(|&pos| !node_graph.successors[pos].is_empty())
            .map(|pos| node_graph.nodes[pos].pool_id)
            .find(|&pool_id| fixture.setup.fcf.pools[pool_id].visit_stride < FORWARD_PASSES)
            .expect(
                "power precondition: some fan pool's capped stride must sit strictly below \
                 forward_passes on this K/forward_passes combination, or an overflow cannot be \
                 realized on this fixture at all",
            );
        assert!(
            fixture.setup.fcf.pools[capped_pool].visit_stride < FORWARD_PASSES,
            "power precondition restated: pool {capped_pool}'s stride ({}) must be strictly \
             below forward_passes ({FORWARD_PASSES})",
            fixture.setup.fcf.pools[capped_pool].visit_stride
        );

        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = fixture
            .setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect(
                "train() itself must return Ok; a mid-training error surfaces as outcome.error",
            );

        match outcome.error {
            Some(SddpError::Validation(msg)) => {
                let msg = msg.to_string();
                assert!(
                    msg.contains("visit-bound overflow"),
                    "names the failure: {msg}"
                );
                assert!(
                    msg.contains(&format!("pool {capped_pool}")),
                    "names the overflowing pool: {msg}"
                );
                assert!(msg.contains("stride"), "names the stride: {msg}");
                assert!(msg.contains("routed"), "names the routed count: {msg}");
            }
            other => panic!(
                "expected a named SddpError::Validation visit-bound rejection on this \
                 (K={K}, forward_passes={FORWARD_PASSES}, max_iterations={MAX_ITERATIONS}) \
                 fixture, got {other:?}"
            ),
        }
    }

    /// Chain half: every shipped chain deterministic case already routes
    /// through the guard on every level; `run_deterministic_with_setup`
    /// asserts `outcome.error.is_none()` internally, so a misfiring guard
    /// would already fail this call. Additionally asserts the arithmetic
    /// identity the non-firing falls out of: a chain pool's reach
    /// probability is exactly `1`, so its `pool_cut_stride` margin equals
    /// `forward_passes` bit-for-bit (never merely `>=`).
    #[test]
    fn overflow_guard_never_fires_on_chain() {
        let case_dir = Path::new("../../examples/deterministic/d01-thermal-dispatch");
        let (setup, _system, result) = run_deterministic_with_setup(case_dir);
        assert!(
            result.iterations > 0,
            "must train at least one iteration for the guard to have run at all"
        );
        for (pool_id, pool) in setup.fcf.pools.iter().enumerate() {
            assert_eq!(
                pool.visit_stride, setup.loop_params.forward_passes,
                "pool {pool_id}: a chain pool's stride must equal forward_passes exactly \
                 (reach probability 1, pool_cut_stride's variance-0 identity)"
            );
        }
    }

    /// Enumerated half: the K-fan trained fully enumerated
    /// (`forward_passes` resolved to the graph's exact path count) must
    /// never trip the guard — every reachable pool's `pool_cut_stride`
    /// margin structurally upper-bounds its exact, deterministic enumerated
    /// visit count (no shape predicate: the margin's `+3σ` term is always
    /// `>= 0` and its cap never falls below the mean).
    #[test]
    fn overflow_guard_never_fires_on_enumerated_k_fan() {
        const K: usize = 4;
        const MAX_ITERATIONS: u32 = 8;

        let mut fixture = k_fan_setup_enumerated(K, MAX_ITERATIONS);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = fixture
            .setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("enumerated K-fan training must return Ok");
        assert!(
            outcome.error.is_none(),
            "the overflow guard must never fire on an enumerated graph: {:?}",
            outcome.error
        );
    }
}

mod heterogeneous_visit_bound_resume {
    //! `FutureCostFunction::new_resumed` threads the study's
    //! per-pool state-dimension and visit-bound arrays — the same per-pool
    //! contract `new_per_pool` takes — so a resumed run's pool geometry
    //! matches the cold-start run's. Exercised on the K-fan's HETEROGENEOUS
    //! per-pool strides (declared non-uniform branch weights): the shape the
    //! pre-fix scalar substitution (every resumed pool given `forward_passes`
    //! uniformly as its stride) silently broke. A fan checkpoint also holds
    //! vacant slots below its slot bound, which a resume leaves vacant.

    use novomodelo_io::{
        STAGE_CUTS_NODE_ID_SENTINEL, STAGE_CUTS_PRICED_STATE_DATE_SENTINEL, StageCutsReadResult,
        read_policy_checkpoint, write_policy_checkpoint,
    };
    use novomodelo_sddp::cut::SlotOrigin;
    use novomodelo_sddp::policy_export::{
        BindingCounters, build_stage_cut_records, build_stage_cuts_payloads,
    };
    use novomodelo_sddp::setup::NodeId;
    use novomodelo_sddp::test_support::{
        checkpoint_metadata, fixture_priced_date, k_fan_setup, producer_block,
        trivial_full_fcf_proof, ymd,
    };
    use novomodelo_sddp::{CutPool, FutureCostFunction};
    use novomodelo_solver::ActiveSolver;

    use crate::common::StubComm;

    const K: usize = 4;
    const FORWARD_PASSES: u32 = 3;
    const MAX_ITERATIONS: u32 = 5;

    #[test]
    fn resume_matches_cold_start_stride_and_slots_on_heterogeneous_bounds() {
        let cold = k_fan_setup(K, FORWARD_PASSES, MAX_ITERATIONS);
        let cold_strides: Vec<u32> = cold
            .setup
            .fcf
            .pools
            .iter()
            .map(|p| p.visit_stride)
            .collect();
        let cold_dims: Vec<usize> = cold
            .setup
            .fcf
            .pools
            .iter()
            .map(|p| p.state_dimension)
            .collect();

        // Power precondition: the K-fan's declared non-uniform branch weights
        // give distinct pools distinct strides — the shape a scalar
        // substitution (every pool given forward_passes uniformly) cannot be
        // distinguished from the fix on.
        assert!(
            cold_strides.iter().any(|&s| s != cold_strides[0]),
            "power precondition: the K-fan fixture must carry heterogeneous per-pool visit \
             strides (got {cold_strides:?}), or this test cannot distinguish the fix from the \
             pre-fix scalar substitution"
        );

        let proof = trivial_full_fcf_proof(
            u32::try_from(cold_dims[0]).expect("state dimension fits u32"),
            u32::try_from(cold.setup.num_stages()).expect("stage count fits u32"),
        );

        let pool_owner_node_id = |pool: usize| -> i32 {
            cold.setup
                .inputs
                .node_graph
                .sole_pool_owner(pool)
                .map_or(STAGE_CUTS_NODE_ID_SENTINEL, |node| node.0)
        };

        // A checkpoint with no warm-start cuts: this test's concern is the
        // constructor's per-pool dimension/stride threading, not cut-byte
        // fidelity (already covered by
        // `assert_cross_mode_load_preserves_cut_bytes` in
        // `chronological_telescoping`).
        let stage_results: Vec<StageCutsReadResult> = cold_dims
            .iter()
            .enumerate()
            .map(|(p, &dim)| StageCutsReadResult {
                stage_id: u32::try_from(p).expect("pool index fits u32"),
                state_dimension: u32::try_from(dim).expect("state dimension fits u32"),
                capacity: 0,
                warm_start_count: 0,
                populated_count: 0,
                cuts: Vec::new(),
                entity_manifest: Vec::new(),
                cost_scale_factor: None,
                node_id: pool_owner_node_id(p),
                graph_stage_id: -1,
                priced_state_date: STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
            })
            .collect();
        let visit_bounds: Vec<u64> = cold_strides.iter().map(|&s| u64::from(s)).collect();

        let mut resumed = FutureCostFunction::new_resumed(
            &proof,
            &stage_results,
            &cold_dims,
            &visit_bounds,
            FORWARD_PASSES,
            u64::from(MAX_ITERATIONS),
        )
        .expect("new_resumed must build from the injected per-pool arrays");

        let resumed_strides: Vec<u32> = resumed.pools.iter().map(|p| p.visit_stride).collect();
        assert_eq!(
            resumed_strides, cold_strides,
            "resumed per-pool strides must equal the cold-start run's on a heterogeneous-bound \
             graph — the deleted scalar substitution replaced every pool's stride with \
             forward_passes ({FORWARD_PASSES}) uniformly"
        );

        // Slot-index equivalence: the resumed pool's slot_base is 0
        // (no warm-start cuts here) and its iteration_base defaults to 0,
        // exactly like a fresh cold pool — so a cut at (iteration=1,
        // forward_pass_index=0) must land at the documented formula's slot,
        // `slot_base + iteration * stride + forward_pass_index`,
        // using the COLD-START run's own per-pool stride.
        for (pool_id, &stride) in cold_strides.iter().enumerate() {
            resumed.add_cut(
                NodeId(0),
                pool_id,
                1,
                0,
                1.0,
                &vec![0.0; cold_dims[pool_id]],
            );
            let expected_slot = stride as usize;
            assert!(
                resumed.pools[pool_id].is_active(expected_slot),
                "pool {pool_id}: a cut at iteration 1, forward_pass_index 0 must land at slot \
                 {expected_slot} (slot_base 0 + iteration 1 * stride {stride} + \
                 forward_pass_index 0) — the cold-start run's own stride"
            );
        }
    }

    #[test]
    fn a_fan_checkpoint_resumes_every_record_at_its_slot() {
        const FAN_ITERATIONS: u32 = 3;
        let mut fixture = k_fan_setup(8, 6, FAN_ITERATIONS);
        let setup = &mut fixture.setup;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(outcome.error.is_none(), "{:?}", outcome.error);

        let trained = &setup.fcf.pools;
        assert!(
            trained.iter().any(|pool| (0..pool.populated())
                .any(|slot| pool.role(slot).origin == SlotOrigin::Vacant)),
            "power: some pool must hold a vacant slot below its slot bound"
        );

        let node_graph = &setup.inputs.node_graph;
        let n_stages = setup.num_stages();
        let stage_ids: Vec<i32> = (0..).take(n_stages).collect();
        let stage_end_dates: Vec<_> = (0..)
            .take(n_stages)
            .map(|stage| fixture_priced_date(ymd(2030, 1, 1), stage))
            .collect();
        let cost_scale_factor = setup.inputs.stage_data.stage_templates.cost_scale_factor;
        let stage_records =
            build_stage_cut_records(&setup.fcf, BindingCounters::Omitted).expect("export");
        let stage_manifests = vec![Vec::new(); trained.len()];
        let payloads = build_stage_cuts_payloads(
            &setup.fcf,
            node_graph,
            &stage_ids,
            &stage_end_dates,
            cost_scale_factor,
            &stage_records,
            &stage_manifests,
        );
        let metadata = checkpoint_metadata(
            n_stages as u32,
            setup.build_graph_manifest(),
            novomodelo_io::ProducerBlock {
                cost_scale_factor: Some(cost_scale_factor),
                ..producer_block()
            },
        );
        let dir = tempfile::tempdir().expect("tempdir");
        write_policy_checkpoint(dir.path(), &payloads, &[], &metadata, &[])
            .expect("write_policy_checkpoint");
        let checkpoint = read_policy_checkpoint(dir.path()).expect("read_policy_checkpoint");
        assert_eq!(checkpoint.stage_cuts.len(), trained.len());

        let shared: Vec<usize> = (0..trained.len())
            .filter(|&pool| node_graph.sole_pool_owner(pool).is_none())
            .collect();
        assert_eq!(shared.len(), 1, "power: the fan's leaves share one pool");
        for (pool, read) in checkpoint.stage_cuts.iter().enumerate() {
            let expected = match node_graph.sole_pool_owner(pool) {
                None => STAGE_CUTS_NODE_ID_SENTINEL,
                Some(owner) => owner.0,
            };
            assert_eq!(read.node_id, expected, "pool {pool}: owning node id");
        }
        assert_eq!(
            checkpoint.stage_cuts[shared[0]].node_id, STAGE_CUTS_NODE_ID_SENTINEL,
            "the shared leaf pool names no node"
        );

        for (pool_id, (read, trained)) in checkpoint.stage_cuts.iter().zip(trained).enumerate() {
            let resumed = CutPool::new_resumed(
                trained.state_dimension,
                trained.visit_stride,
                u64::from(FAN_ITERATIONS) + 1,
                read.warm_start_count,
                read.capacity,
                &read.cuts,
            )
            .expect("a recorded pool must resume");
            assert_eq!(resumed.capacity, trained.capacity, "pool {pool_id}");
            assert_eq!(resumed.populated(), trained.populated(), "pool {pool_id}");
            assert_eq!(resumed.generated(), trained.generated(), "pool {pool_id}");
            assert_eq!(resumed.prefix_len(), trained.prefix_len(), "pool {pool_id}");
            assert_eq!(
                resumed.active_count(),
                trained.active_count(),
                "pool {pool_id}"
            );
            for slot in 0..trained.populated() {
                let at = format!("pool {pool_id} slot {slot}");
                assert_eq!(resumed.role(slot), trained.role(slot), "{at}: role");
                assert_eq!(
                    resumed.is_active(slot),
                    trained.is_active(slot),
                    "{at}: flag"
                );
                assert_eq!(
                    resumed.intercept(slot).to_bits(),
                    trained.intercept(slot).to_bits(),
                    "{at}: intercept"
                );
                let bits = |pool: &CutPool| -> Vec<u64> {
                    pool.coefficient_row(slot)
                        .iter()
                        .map(|c| c.to_bits())
                        .collect()
                };
                assert_eq!(bits(&resumed), bits(trained), "{at}: coefficients");
            }
        }
    }
}

/// Enumerated + external activation: a `|Ω| = 1` single-path chain whose nodes
/// each declare an external scenario column. The forward pin and the backward
/// `OpeningSource` match make both passes read the same `eta_slice(stage, k)`,
/// so the exact upper bound over the declared columns meets the lower bound.
mod enumerated_external {
    #![allow(clippy::cast_possible_wrap)]
    use super::all_hydro_block_rows;
    use super::common::row_layout::hydro_stage_value;

    use novomodelo_sddp::scenario_result_channel;
    use std::collections::BTreeMap;

    use chrono::NaiveDate;
    use novomodelo_core::{
        DeficitSegment, EntityId, HorizonGraph, System, SystemBuilder,
        entities::hydro::HydroGenerationModel,
        scenario::{ExternalScenarioRow, InflowModel, LoadModel, SamplingScheme, ScenarioSource},
        temporal::{
            Node as PolicyNode, NoiseMethod, PolicyGraphType, ScenarioSourceConfig,
            StageStateConfig, Transition,
        },
    };
    use novomodelo_io::config::InflowResidualDistribution;
    use novomodelo_sddp::{
        DEFAULT_COST_SCALE_FACTOR, InflowNonNegativityMethod, SimulationScenarioResult,
        StoppingMode, StoppingRule, StoppingRuleSet, StudySetup,
        cut::CutSet,
        hydro_models::PrepareHydroModelsResult,
        setup::{SimulationCountRequest, StudyParams},
    };
    use novomodelo_solver::ActiveSolver;
    use novomodelo_stochastic::{ClassSchemes, OpeningTreeInputs, build_stochastic_context};

    use crate::common::StubComm;
    use crate::common::builders::{
        BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage,
    };

    const N_STAGES: usize = 3;
    /// Raw external inflow (m³/s) each node's declared column realizes — distinct
    /// per stage, so the pinned column genuinely discriminates: were the backward
    /// pass to read the generated tree instead, its cut would price a different
    /// inflow and the lower bound would not meet the exact upper bound.
    const EXTERNAL_INFLOW_M3S: [f64; N_STAGES] = [90.0, 40.0, 70.0];
    /// A second external column (`scenario_id = 1`) the nodes do NOT declare.
    /// Distinct enough that pricing it yields a different converged bound, so a
    /// simulation walk that hash-selected (as `select_external_scenario` is
    /// stage-independent, the hash picks one column for every stage of a scenario)
    /// instead of honoring the node pin would evaluate a different policy — the
    /// discriminator against a dropped pin.
    const DECOY_INFLOW_M3S: [f64; N_STAGES] = [0.0, 0.0, 0.0];
    const INFLOW_MEAN_M3S: f64 = 60.0;
    const INFLOW_STD_M3S: f64 = 10.0;
    const DEMAND_MW: f64 = 50.0;

    fn build_system() -> System {
        let bus_id = EntityId(1);
        let hydro_id = EntityId(2);

        let bus = make_bus(
            bus_id,
            BusSpec {
                name: "B".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                excess_cost: 0.0,
            },
        );

        let hydro = make_hydro(
            hydro_id,
            HydroSpec {
                name: "H".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                bus_id,
                min_storage_hm3: 0.0,
                max_storage_hm3: 200.0,
                min_outflow_m3s: 0.0,
                max_outflow_m3s: None,
                generation_model: HydroGenerationModel::ConstantProductivity,
                min_turbined_m3s: 0.0,
                max_turbined_m3s: 100.0,
                specific_productivity_mw_per_m3s_per_m: Some(0.5),
                min_generation_mw: 0.0,
                max_generation_mw: 250.0,
                ..HydroSpec::default()
            },
        );

        let stages: Vec<_> = (0..N_STAGES)
            .map(|i| {
                make_stage(
                    i,
                    StageSpec {
                        start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                        end_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                        season_id: None,
                        state_config: StageStateConfig {
                            storage: true,
                            inflow_lags: false,
                        },
                        scenario_config: ScenarioSourceConfig {
                            branching_factor: 1,
                            noise_method: NoiseMethod::Saa,
                        },
                        ..StageSpec::default()
                    },
                )
            })
            .collect();

        let inflow_models: Vec<_> = (0..N_STAGES)
            .map(|i| InflowModel {
                hydro_id,
                stage_id: i as i32,
                mean_m3s: INFLOW_MEAN_M3S,
                std_m3s: INFLOW_STD_M3S,
                ar_coefficients: vec![],
                residual_std_ratio: 1.0,
                annual: None,
            })
            .collect();

        // Deterministic demand (std 0 ⇒ zero stochastic-load noise dimension), so
        // the only noise class is the external inflow.
        let load_models: Vec<_> = (0..N_STAGES)
            .map(|i| LoadModel {
                bus_id,
                stage_id: i as i32,
                mean_mw: DEMAND_MW,
                std_mw: 0.0,
            })
            .collect();

        // Two external columns per stage: column 0 (declared by the nodes here)
        // and a decoy column 1 the pin must never select.
        let external_scenarios: Vec<_> = (0..N_STAGES)
            .flat_map(|i| {
                [
                    ExternalScenarioRow {
                        stage_id: i as i32,
                        scenario_id: 0,
                        hydro_id,
                        value_m3s: EXTERNAL_INFLOW_M3S[i],
                    },
                    ExternalScenarioRow {
                        stage_id: i as i32,
                        scenario_id: 1,
                        hydro_id,
                        value_m3s: DECOY_INFLOW_M3S[i],
                    },
                ]
            })
            .collect();

        // Single-successor chain; every node declares external column 0, so the
        // graph is node-native (External openings), a single enumerated path. The
        // library also carries a decoy column 1 the nodes never declare — a
        // dropped pin would hash-select it and price a different policy.
        let nodes: Vec<_> = (0..N_STAGES)
            .map(|i| PolicyNode {
                id: i as i32,
                stage_id: i as i32,
                scenario_id: Some(0),
                label: None,
            })
            .collect();
        let transitions: Vec<_> = (0..N_STAGES - 1)
            .map(|i| Transition {
                source_id: i as i32,
                target_id: (i + 1) as i32,
                probability: 1.0,
                annual_discount_rate_override: None,
            })
            .collect();
        let policy_graph = HorizonGraph {
            graph_type: PolicyGraphType::FiniteHorizon,
            annual_discount_rate: 0.0,
            transitions,
            nodes,
            stage_discount_rate_overrides: BTreeMap::new(),
            season_map: None,
        };

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .hydros(vec![hydro.clone()])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
                    .external_scenarios(external_scenarios.clone())
                    .policy_graph(policy_graph.clone())
            },
            |_, _, penalties| {
                for s in 0..N_STAGES {
                    let cell = penalties.hydro_penalties_mut(0, s);
                    cell.spillage_cost = 0.01;
                    cell.storage_violation_below_cost = 500.0;
                    cell.inflow_nonnegativity_cost = 1000.0;
                    cell.fpha_violation_cost = 0.0;
                }
            },
        )
    }

    fn construction_config(
        backward_scheduler: novomodelo_io::config::BackwardScheduler,
        n_scenarios: u32,
    ) -> StudyParams {
        StudyParams {
            seed: 42,
            forward_passes: 1,
            training_enumerated: true,
            first_iteration_trial_storage:
                novomodelo_io::config::FirstIterationTrialStorage::Forward,
            stopping_rule_set: StoppingRuleSet {
                rules: vec![StoppingRule::IterationLimit { limit: 40 }],
                mode: StoppingMode::Any,
            },
            n_scenarios,
            simulation_count: SimulationCountRequest::Sampled,
            simulation_cut_set: CutSet::All,
            io_channel_capacity: 0,
            policy_path: String::new(),
            inflow_method: InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            cut_selection: None,
            cut_activity_tolerance: 0.0,
            budget: None,
            export_states: false,
            checkpoint_schedule: None,
            forward_pass_iterations: None,
            duals_export: novomodelo_io::config::DualsExportConfig::Default {},
            scalar_parameters: Vec::new(),
            generic_scenario: novomodelo_io::constraints::ScenarioLayer::default(),
            training_solver_backward: None,
            training_solver_forward: None,
            simulation_solver: None,
            backward_scheduler,
            cost_scale_factor: DEFAULT_COST_SCALE_FACTOR,
            boundary: novomodelo_sddp::BoundaryStateRequirements::none(),
        }
    }

    /// Train the enumerated-external chain under `backward_scheduler` and return
    /// the converged `(LB, UB)`. Both backward schedulers route an External
    /// successor node through the same `eta_slice(stage, k)` read.
    fn train_final_bounds(
        backward_scheduler: novomodelo_io::config::BackwardScheduler,
    ) -> (f64, f64) {
        let system = build_system();
        let source = ScenarioSource {
            inflow_scheme: SamplingScheme::External,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            seed: Some(42),
            historical_years: None,
        };
        let stochastic = build_stochastic_context(
            &system,
            42,
            Some(42),
            &[],
            &[],
            OpeningTreeInputs::default(),
            ClassSchemes {
                inflow: Some(SamplingScheme::External),
                load: Some(SamplingScheme::InSample),
                ncs: Some(SamplingScheme::InSample),
            },
        )
        .expect("build_stochastic_context must succeed");
        assert!(
            stochastic.n_stochastic_ncs() == 0,
            "fixture must carry no NCS noise dimension"
        );

        let hydro_models = PrepareHydroModelsResult::default_from_system(&system);
        let mut setup = StudySetup::from_broadcast_params(
            &system,
            stochastic,
            construction_config(backward_scheduler, 0),
            hydro_models,
            &source,
            &source,
        )
        .expect("StudySetup::from_broadcast_params must build");
        assert!(
            setup
                .inputs
                .scenario_libraries
                .training
                .external_inflow
                .is_some(),
            "external inflow library must be present under the External scheme"
        );

        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("enumerated-external training must return Ok");
        assert!(outcome.error.is_none(), "expected no training error");
        (outcome.result.final_lb, outcome.result.final_ub)
    }

    /// By-scenario backward (default): forward and backward both read
    /// `eta_slice(stage, k)` for the pinned column, so the exact upper bound over
    /// the declared path meets the lower bound.
    #[test]
    fn enumerated_external_chain_lb_equals_ub_by_scenario() {
        let (lb, ub) = train_final_bounds(novomodelo_io::config::BackwardScheduler::ByScenario {});
        assert!(
            (ub - lb).abs() < 1e-6,
            "by-scenario enumerated-external forward≡backward must converge LB==UB: \
             LB = {lb}, UB = {ub}",
        );
    }

    /// By-node backward: the opening-block scheduler's claim loop takes the same
    /// External `eta_slice(stage, k)` read, so it converges to the identical
    /// LB==UB as the by-scenario path.
    #[test]
    fn enumerated_external_chain_lb_equals_ub_by_node() {
        let (lb, ub) = train_final_bounds(novomodelo_io::config::BackwardScheduler::ByNode {
            block_size: None,
        });
        assert!(
            (ub - lb).abs() < 1e-6,
            "by-node enumerated-external forward≡backward must converge LB==UB: \
             LB = {lb}, UB = {ub}",
        );
    }

    /// Train the enumerated-external chain, then run `n_sim` sampled simulation
    /// scenarios over the same node graph, returning `(LB, UB, per-scenario
    /// simulation results sorted by scenario id)`.
    fn train_and_simulate(n_sim: u32) -> (f64, f64, Vec<SimulationScenarioResult>) {
        let system = build_system();
        let source = ScenarioSource {
            inflow_scheme: SamplingScheme::External,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            seed: Some(42),
            historical_years: None,
        };
        let stochastic = build_stochastic_context(
            &system,
            42,
            Some(42),
            &[],
            &[],
            OpeningTreeInputs::default(),
            ClassSchemes {
                inflow: Some(SamplingScheme::External),
                load: Some(SamplingScheme::InSample),
                ncs: Some(SamplingScheme::InSample),
            },
        )
        .expect("build_stochastic_context must succeed");

        let hydro_models = PrepareHydroModelsResult::default_from_system(&system);
        let mut setup = StudySetup::from_broadcast_params(
            &system,
            stochastic,
            construction_config(
                novomodelo_io::config::BackwardScheduler::ByScenario {},
                n_sim,
            ),
            hydro_models,
            &source,
            &source,
        )
        .expect("StudySetup::from_broadcast_params must build");

        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("enumerated-external training must return Ok");
        assert!(outcome.error.is_none(), "expected no training error");
        let (lb, ub) = (outcome.result.final_lb, outcome.result.final_ub);

        let mut pool = setup
            .create_workspace_pool(&comm, 1, ActiveSolver::new)
            .expect("create_workspace_pool must succeed");
        let (result_tx, result_rx) = scenario_result_channel(usize::try_from(n_sim).unwrap());
        let drain = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
        setup
            .simulate(
                &mut pool.workspaces,
                &comm,
                &result_tx,
                None,
                None,
                &outcome.result.basis_cache,
            )
            .expect("simulate must return Ok");
        drop(result_tx);
        let mut results = drain.join().expect("drain thread must not panic");
        results.sort_by_key(|r| r.scenario_id);
        (lb, ub, results)
    }

    /// Simulation honors the node's external pin: every simulated scenario replays
    /// the DECLARED column 0 (cost == UB == LB), even though the library carries a
    /// distinct decoy column 1. A dropped pin would hash-select over both columns
    /// (`select_external_scenario` is stage-independent, so a scenario reads one
    /// column for all its stages) and any scenario landing on the decoy would price
    /// a different, higher-inflow-deprived cost — so `cost == UB` for every scenario
    /// is the replay proof, not a hash-drawn value.
    #[test]
    fn enumerated_external_simulation_replays_the_declared_column() {
        // The decoy column must differ from the declared one, else the fixture
        // could not discriminate a pinned replay from a hash-drawn one.
        assert_ne!(
            EXTERNAL_INFLOW_M3S, DECOY_INFLOW_M3S,
            "declared and decoy external columns must differ for the test to have power",
        );
        let (lb, ub, results) = train_and_simulate(8);
        assert!(
            (ub - lb).abs() < 1e-6,
            "enumerated-external forward≡backward must converge LB==UB: LB = {lb}, UB = {ub}",
        );
        assert!(
            !results.is_empty(),
            "simulation must produce at least one scenario"
        );
        // The realized incremental inflow each stage is the pinned column's raw
        // value (no PAR lags), so it discriminates the declared column from the
        // decoy independently of the deficit-dominated cost: a dropped pin would
        // hash-select and the scenarios landing on the decoy would report its
        // inflow instead. The hydro is the sole entity, so `hydros[0]`.
        for r in &results {
            assert_eq!(
                r.stages.len(),
                N_STAGES,
                "each simulated scenario must span every stage",
            );
            for (t, stage) in r.stages.iter().enumerate() {
                let sole_hydro_id = all_hydro_block_rows(&stage.hydros)
                    .next()
                    .expect("the sole hydro has a block row")
                    .hydro_id;
                let realized =
                    hydro_stage_value(&stage.hydros, sole_hydro_id, |h| h.incremental_inflow_m3s);
                assert!(
                    (realized - EXTERNAL_INFLOW_M3S[t]).abs() < 1e-6,
                    "scenario {} stage {t}: simulation must replay declared column \
                     {} m³/s, got {realized} (decoy is {})",
                    r.scenario_id,
                    EXTERNAL_INFLOW_M3S[t],
                    DECOY_INFLOW_M3S[t],
                );
            }
            assert!(
                (r.total_cost - ub).abs() < 1e-6,
                "simulated scenario cost must match the exact bound UB {ub}, got {}",
                r.total_cost,
            );
        }
    }
}

/// Dual-folding verification.
///
/// On a deterministic PAR(1) trunk the inflow lag is redundant state, so the two
/// representations the engine supports — folded (`inflow_lags: false`, storage-only
/// trunk cuts, the production default; the lag is bound-fixed and priced through the
/// storage future cost) and unfolded (`inflow_lags: true`, the lag carried as an
/// explicit cut-state dimension) — must agree on the deterministic trunk.
///
/// Empirically the fold-invariant quantities are:
///   * the trunk **cut coefficients**: the two builds share one stage LP (identical
///     columns, pins, and successor solves) and one deterministic forward
///     trajectory, so the incoming-storage reduced cost — the storage subgradient —
///     is **bit-identical** across every trunk cut; only the cut PROJECTION differs
///     (the unfolded build additionally carries a nonzero lag coefficient the folded
///     build absorbs into the intercept);
///   * the **first-stage policy**: both builds realize the same optimal policy, so
///     the policy cost (`final_ub`) agrees to a stated tolerance — the folded and
///     unfolded LPs are different, so the simulation may settle on a
///     different-but-valid vertex at the degenerate optimum (~1 ULP here), the
///     hot != cold divergence the determinism contract permits (never asserted equal
///     bit-for-bit).
///
/// `final_lb` is deliberately NOT compared between the builds: a non-vacuous fold
/// (nonzero lag coefficient) forces the unfolded build to carry a redundant lag
/// dimension the deterministic forward under-samples, so its lower bound stays loose
/// while the folded build converges (`lb == ub`). That is the correct finding — it
/// is why folding is the default — not an agreement quantity.
mod dual_folding_f34 {
    use novomodelo_sddp::StudySetup;
    use novomodelo_sddp::test_support::{LagFold, dual_folding_setup, pool_cut_state_dimensions};
    use novomodelo_solver::ActiveSolver;

    use crate::common::StubComm;

    const FORWARD_PASSES: u32 = 3;
    const MAX_ITERATIONS: u32 = 12;
    /// Relative tolerance for the converged-value / policy-cost comparisons: a
    /// different-but-valid vertex at the degenerate optimum agrees only to solver
    /// optimality tolerance, never to the bit (the observed `final_ub` gap is ~1 ULP).
    const VALUE_REL_TOL: f64 = 1e-6;
    /// A coefficient magnitude above this counts as genuinely nonzero — the trunk
    /// storage/lag coefficients are ~0.07/0.14, far above solver noise.
    const NONZERO_EPS: f64 = 1e-9;

    struct Trained {
        setup: StudySetup,
        lb: f64,
        ub: f64,
    }

    fn train(fold: LagFold) -> Trained {
        let mut setup = dual_folding_setup(fold, FORWARD_PASSES, MAX_ITERATIONS);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("dual-folding training must return Ok");
        assert!(
            outcome.error.is_none(),
            "dual-folding training must not error: {:?}",
            outcome.error
        );
        Trained {
            lb: outcome.result.final_lb,
            ub: outcome.result.final_ub,
            setup,
        }
    }

    /// Pool ids of the trunk nodes (nodes with a successor own their own pool).
    fn trunk_pool_ids(setup: &StudySetup) -> Vec<usize> {
        let mut ids = Vec::new();
        for (pos, node) in setup.inputs.node_graph.nodes.iter_indexed() {
            if !setup.inputs.node_graph.successors[pos].is_empty() && !ids.contains(&node.pool_id) {
                ids.push(node.pool_id);
            }
        }
        ids.sort_unstable();
        ids
    }

    /// Widest successor count over all nodes — the terminal fan's width.
    fn fan_width(setup: &StudySetup) -> usize {
        setup
            .inputs
            .node_graph
            .nodes
            .iter_indexed()
            .map(|(pos, _)| setup.inputs.node_graph.successors[pos].len())
            .max()
            .unwrap_or(0)
    }

    /// Bit pattern of the storage coefficient (cut-state slot 0) of every active cut
    /// in `pool`, in the canonical append-only order.
    fn storage_coeff_bits(setup: &StudySetup, pool: usize) -> Vec<u64> {
        setup
            .fcf
            .active_cuts(pool)
            .map(|(_slot, _intercept, coeffs)| coeffs[0].to_bits())
            .collect()
    }

    /// Largest absolute value of coefficient `slot` over `pool`'s active cuts.
    fn max_abs_coeff(setup: &StudySetup, pool: usize, slot: usize) -> f64 {
        setup
            .fcf
            .active_cuts(pool)
            .map(|(_s, _i, coeffs)| coeffs.get(slot).copied().unwrap_or(0.0).abs())
            .fold(0.0_f64, f64::max)
    }

    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: trains two policies; run with --features slow-tests"
    )]
    #[test]
    fn f34_dual_folding_trunk_agreement() {
        let folded = train(LagFold::Folded);
        let unfolded = train(LagFold::Unfolded);

        let trunk_a = trunk_pool_ids(&folded.setup);
        let trunk_b = trunk_pool_ids(&unfolded.setup);
        assert_eq!(
            trunk_a, trunk_b,
            "folded and unfolded share one graph, so their trunk pools coincide"
        );

        // ── Power preconditions — the agreement must not be vacuous ──
        assert!(
            fan_width(&folded.setup) >= 2,
            "terminal fan must carry >= 2 successors (got {})",
            fan_width(&folded.setup)
        );
        assert!(
            folded.setup.stage_state().max_par_order > 0,
            "trunk must carry a genuine inflow lag (max_par_order > 0)"
        );

        let dims_a = pool_cut_state_dimensions(&folded.setup);
        let dims_b = pool_cut_state_dimensions(&unfolded.setup);
        for &p in &trunk_a {
            assert!(
                dims_b[p] > dims_a[p],
                "fold must be structurally non-vacuous: unfolded trunk pool {p} must \
                 project more cut-state dims ({}) than folded ({})",
                dims_b[p],
                dims_a[p]
            );
        }

        // Numerical non-vacuity: the unfolded build carries a nonzero lag coefficient
        // (the fold folds something real), and the shared storage coefficient is
        // nonzero (so its bit-identity below has power).
        for &p in &trunk_b {
            assert!(
                max_abs_coeff(&unfolded.setup, p, 1) > NONZERO_EPS,
                "unfolded trunk pool {p} must carry a nonzero lag coefficient"
            );
        }
        for &p in &trunk_a {
            assert!(
                max_abs_coeff(&folded.setup, p, 0) > NONZERO_EPS,
                "folded trunk pool {p} must carry a nonzero storage coefficient"
            );
        }

        // ── Trunk agreement ──
        // (1) Trunk cut coefficients: the storage subgradient is bit-identical. The
        //     two builds solve one identical stage LP over one identical deterministic
        //     trajectory; only the cut projection differs, so the incoming-storage
        //     reduced cost is fixed bit-for-bit by the determinism contract.
        for (&pa, &pb) in trunk_a.iter().zip(trunk_b.iter()) {
            assert_eq!(
                storage_coeff_bits(&folded.setup, pa),
                storage_coeff_bits(&unfolded.setup, pb),
                "trunk storage cut coefficients must be bit-identical (pool {pa})"
            );
        }

        // (2) The folded (default) build converges: its lower bound reaches the
        //     policy cost, so `final_ub` below is the true optimum.
        assert!(
            (folded.lb - folded.ub).abs() <= VALUE_REL_TOL * folded.ub.abs(),
            "folded build must converge: lb {} vs ub {}",
            folded.lb,
            folded.ub
        );

        // (3) First-stage policy: both builds realize the same optimum, compared to a
        //     stated tolerance because the different LPs may reach a
        //     different-but-valid vertex (never bit-for-bit; the determinism contract
        //     forbids asserting hot == cold across a representation change).
        assert!(
            (folded.ub - unfolded.ub).abs() <= VALUE_REL_TOL * folded.ub.abs(),
            "first-stage policy cost must agree within tolerance: folded {} vs unfolded {}",
            folded.ub,
            unfolded.ub
        );

        // (4) The unfolded lower bound is valid (never exceeds the shared optimum),
        //     even though it stays loose — the redundant deterministic lag is
        //     under-sampled, so its gap does not close.
        assert!(
            unfolded.lb <= unfolded.ub * (1.0 + VALUE_REL_TOL),
            "unfolded lower bound {} must not exceed the optimum {}",
            unfolded.lb,
            unfolded.ub
        );
    }
}

mod f36_gap_attainability {
    //! Fixture-based gap-attainability check on the enumerated DECOMP K-fan.
    //! Under enumerated forwards + an expectation measure, the `Gap { tolerance }`
    //! stopping rule halts training once the EXACT canonical-R$ gap
    //! `final_ub − final_lb` closes to `<= tolerance`. `final_ub` is exact under
    //! enumerated (`final_ub_std == 0`), so the gap is a hard quantity, not a
    //! statistical estimate. `Gap` is admissible only under enumerated +
    //! expectation (rejected elsewhere at setup — that admission test is owned
    //! elsewhere and not re-authored here).

    use novomodelo_sddp::stopping_rule::RULE_GAP;
    use novomodelo_sddp::test_support::k_fan_setup_gap;
    use novomodelo_solver::ActiveSolver;

    use super::common::StubComm;

    /// Fan width and iteration budget. The enumerated K-fan learns its exact policy
    /// in a single backward pass, so the gap closes well within the budget; the
    /// budget only bounds a hypothetical non-converging run.
    const K: usize = 4;
    const MAX_ITERATIONS: u32 = 30;

    /// Absolute gap tolerance, canonical R$. The fixture's optimum is ~8.928e7 R$
    /// and the converged gap sits at the LP-solver ULP floor (~1e-8 R$), so 10.0 R$
    /// is comfortably above the feasibility-noise floor (~1e-9 × the objective
    /// magnitude ≈ 0.09 R$) yet far below the objective — a genuinely attainable
    /// absolute tolerance. A tolerance below the noise floor would leave the gap
    /// `> tolerance`, so the run would stop on a NON-`gap` rule instead — the
    /// mandatory `iteration_limit`, the only other rule this fixture declares — and
    /// the `reason == gap` assertion below is that unattainability failure signal.
    const GAP_TOLERANCE_R: f64 = 10.0;

    /// Train the gap-configured fixture at `cost_scale_factor`, returning
    /// `(final_lb, final_ub, final_ub_std, reason)`.
    fn train_gap(cost_scale_factor: Option<f64>) -> (f64, f64, f64, String) {
        let mut fixture = k_fan_setup_gap(K, GAP_TOLERANCE_R, MAX_ITERATIONS, cost_scale_factor);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = fixture
            .setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("gap-configured K-fan training must return Ok");
        assert!(
            outcome.error.is_none(),
            "gap-configured K-fan training must not error: {:?}",
            outcome.error
        );
        let r = &outcome.result;
        (r.final_lb, r.final_ub, r.final_ub_std, r.reason.clone())
    }

    /// Attainability (+ expectation-only): on the enumerated + expectation fixture,
    /// the achieved canonical-R$ gap closes to `<= GAP_TOLERANCE_R` and the run
    /// stops on the `gap` rule (not the mandatory `iteration_limit`) — the
    /// attainability signal.
    #[test]
    fn gap_tolerance_attained_under_enumerated_expectation() {
        let (lb, ub, ub_std, reason) = train_gap(None);

        assert_eq!(
            ub_std, 0.0,
            "enumerated forwards give an exact UB: final_ub_std must be 0"
        );
        let gap = ub - lb;
        assert!(
            gap <= GAP_TOLERANCE_R,
            "achieved canonical-R$ gap {gap} must close to <= tolerance {GAP_TOLERANCE_R}"
        );
        assert_eq!(
            reason, RULE_GAP,
            "must stop on the gap rule (attainable tolerance); a non-gap stop \
             ({reason}) with gap > tolerance is the unattainability failure signal"
        );
    }

    /// Canonical-units pinning: the absolute gap comparison is on the UNSCALED
    /// (canonical-R$) side. The same fixture at `cost_scale_factor == 1.0`
    /// (unscaled LP) and at a non-unit factor converges to the same
    /// gap-in-canonical-R$ and the same lower bound. A comparison performed on the
    /// SCALED bounds would shift the reported bounds by the factor (the non-unit
    /// run's `final_lb` would be `× 1/factor`) and fail the lb-match. Mirrors
    /// `d02_single_hydro_cost_scale_invariant`.
    #[test]
    fn gap_comparison_is_canonical_units_invariant_to_cost_scale() {
        let (lb_unit, ub_unit, _, reason_unit) = train_gap(Some(1.0));
        let (lb_scaled, ub_scaled, _, reason_scaled) = train_gap(Some(1e6));

        assert_eq!(
            reason_unit, RULE_GAP,
            "unit-factor run must stop on the gap rule"
        );
        assert_eq!(
            reason_scaled, RULE_GAP,
            "non-unit-factor run must stop on the gap rule"
        );

        let gap_unit = ub_unit - lb_unit;
        let gap_scaled = ub_scaled - lb_scaled;
        assert!(
            gap_unit <= GAP_TOLERANCE_R && gap_scaled <= GAP_TOLERANCE_R,
            "both runs' canonical-R$ gap must close to <= tolerance \
             (unit {gap_unit}, scaled {gap_scaled})"
        );

        // Same gap-in-canonical-R$: both converge to the ~0 gap and must agree far
        // tighter than the stopping tolerance (a genuine equality, not a restatement
        // of `both <= tolerance`). A scaled-side comparison would let the non-unit
        // run stop at a canonical gap up to tolerance × factor, diverging here.
        let gap_match_tol = 1e-3;
        assert!(
            (gap_unit - gap_scaled).abs() <= gap_match_tol,
            "the two runs must close to the same gap-in-canonical-R$ \
             (unit {gap_unit}, scaled {gap_scaled}, tol {gap_match_tol})"
        );
        // The lower bound is scale-invariant in canonical R$ — this carries the
        // pin's power: a scaled-bounds comparison/report would shift it by the
        // factor (the ~8.928e7 R$ optimum vs a ~1/factor-shifted value). The
        // magnitude-relative tolerance admits scaling roundoff yet rejects the
        // factor-sized shift.
        let lb_match_tol = 1e-6 * ub_unit.abs().max(1.0);
        assert!(
            (lb_unit - lb_scaled).abs() <= lb_match_tol,
            "canonical-R$ lower bound must be invariant to cost_scale_factor \
             (unit {lb_unit}, scaled {lb_scaled}, tol {lb_match_tol})"
        );
    }
}

/// Enumerated-study checkpoint export→re-load round-trip under the stride-1
/// slot numbering. The sampled half is `d12_checkpoint_round_trip`; this pins
/// the enumerated half — an enumerated non-leaf pool writes one cut per
/// iteration at forward pass 0, so its slot advances by one per iteration
/// (`visit_stride == 1`, never a larger stride), and `(slot_index, iteration,
/// forward_pass_index)` survives write→read intact. The
/// trunk+fan enumerated graph carries several non-leaf pools (root plus each
/// fan node) and one shared leaf pool, so the round-trip is pinned across both
/// stride-1 and stride-0 pools on both backends.
#[cfg(feature = "test-support")]
mod enumerated_checkpoint {
    use std::collections::HashSet;

    use novomodelo_io::test_support::{producer_block_defaults, stage_cuts_payload_defaults};
    use novomodelo_io::{
        GraphManifest, ProducerBlock, STAGE_CUTS_NODE_ID_SENTINEL,
        STAGE_CUTS_PRICED_STATE_DATE_SENTINEL, StageCutsPayload, read_policy_checkpoint,
        write_policy_checkpoint,
    };
    use novomodelo_sddp::policy_export::{BindingCounters, build_stage_cut_records};
    use novomodelo_sddp::setup::NodePos;
    use novomodelo_sddp::test_support::k_fan_setup_enumerated;
    use novomodelo_solver::ActiveSolver;

    use crate::common::StubComm;

    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn enumerated_checkpoint_round_trips_slot_and_iteration_under_stride_one() {
        const K: usize = 3;
        const MAX_ITERATIONS: u32 = 4;

        let mut fixture = k_fan_setup_enumerated(K, MAX_ITERATIONS);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = fixture
            .setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("enumerated training must return Ok");
        assert!(
            outcome.error.is_none(),
            "enumerated training error: {:?}",
            outcome.error
        );
        let result = outcome.result;
        // Required side effect before the cut extraction below (mirrors d12).
        let _training_output = fixture.setup.build_training_output(&result, &[]);

        // Partition pools into leaf (stride 0) and non-leaf (stride 1).
        let node_graph = &fixture.setup.inputs.node_graph;
        let mut leaf_pools: HashSet<usize> = HashSet::new();
        let mut nonleaf_pools: HashSet<usize> = HashSet::new();
        for i in 0..node_graph.nodes.len() {
            let pos = NodePos(i);
            let pool = node_graph.nodes[pos].pool_id;
            if node_graph.successors[pos].is_empty() {
                leaf_pools.insert(pool);
            } else {
                nonleaf_pools.insert(pool);
            }
        }
        assert!(
            !nonleaf_pools.is_empty() && !leaf_pools.is_empty(),
            "the trunk+fan fixture must exercise both non-leaf and leaf pools"
        );

        let fcf = &fixture.setup.fcf;
        // The stride that drives the enumerated slot numbering.
        for &p in &nonleaf_pools {
            assert_eq!(
                fcf.pools[p].visit_stride, 1,
                "non-leaf pool {p} sizes at stride 1"
            );
        }
        for &p in &leaf_pools {
            assert_eq!(
                fcf.pools[p].visit_stride, 0,
                "shared leaf pool {p} sizes at stride 0"
            );
        }

        // The real export path.
        let cut_records_per_stage =
            build_stage_cut_records(fcf, BindingCounters::Omitted).expect("export");

        // Write-side stride-1 pin: a non-leaf pool's slot advances by one per
        // iteration at forward pass 0, never by a larger stride; the leaf pool
        // emits none.
        let mut nonleaf_cut_count = 0usize;
        for (pool_idx, records) in cut_records_per_stage.iter().enumerate() {
            if nonleaf_pools.contains(&pool_idx) {
                for rec in records {
                    assert_eq!(
                        (
                            rec.slot_index - records[0].slot_index,
                            rec.iteration - records[0].iteration,
                            rec.forward_pass_index
                        ),
                        (
                            rec.iteration - records[0].iteration,
                            rec.iteration - records[0].iteration,
                            0
                        ),
                        "non-leaf pool {pool_idx}: stride-1 slots follow the iteration at pass 0"
                    );
                    nonleaf_cut_count += 1;
                }
            } else {
                assert!(
                    records.is_empty(),
                    "leaf pool {pool_idx} generates no cut (stride 0)"
                );
            }
        }
        assert!(
            nonleaf_cut_count > 0,
            "training must produce non-leaf cuts for the round-trip to pin"
        );

        let pool_owner_node_id = |pool: usize| -> i32 {
            node_graph
                .sole_pool_owner(pool)
                .map_or(STAGE_CUTS_NODE_ID_SENTINEL, |node| node.0)
        };

        let stage_cuts_payloads: Vec<StageCutsPayload<'_>> = fcf
            .pools
            .iter()
            .enumerate()
            .map(|(pool_idx, pool)| StageCutsPayload {
                stage_id: pool_idx as u32,
                state_dimension: pool.state_dimension as u32,
                capacity: pool.capacity as u32,
                warm_start_count: pool.prefix_len() as u32,
                cuts: &cut_records_per_stage[pool_idx],
                populated_count: pool.populated() as u32,
                entity_manifest: &[],
                cost_scale_factor: 1_000_000.0,
                node_id: pool_owner_node_id(pool_idx),
                priced_state_date: STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
                ..stage_cuts_payload_defaults()
            })
            .collect();

        let n_pools = fcf.pools.len();
        let warm_start_counts: Vec<u32> = fcf.pools.iter().map(|p| p.prefix_len() as u32).collect();
        let policy_metadata = novomodelo_sddp::test_support::checkpoint_metadata(
            n_pools as u32,
            GraphManifest::default(),
            ProducerBlock {
                completed_iterations: result.iterations as u32,
                final_lower_bound: result.final_lb,
                best_upper_bound: Some(result.final_ub),
                max_iterations: MAX_ITERATIONS,
                forward_passes: fixture.forward_passes,
                warm_start_cuts: warm_start_counts.iter().copied().max().unwrap_or(0),
                warm_start_counts,
                rng_seed: 42,
                cost_scale_factor: None,
                ..producer_block_defaults()
            },
        );

        let tmp = tempfile::tempdir().expect("tempdir must succeed");
        let policy_dir = tmp.path().join("policy");
        write_policy_checkpoint(
            &policy_dir,
            &stage_cuts_payloads,
            &[],
            &policy_metadata,
            &[],
        )
        .expect("write_policy_checkpoint must succeed");
        let checkpoint =
            read_policy_checkpoint(&policy_dir).expect("read_policy_checkpoint must succeed");

        assert_eq!(
            checkpoint.metadata.num_stages as usize, n_pools,
            "num_stages round-trips"
        );
        assert_eq!(checkpoint.stage_cuts.len(), n_pools, "one payload per pool");

        // Every pool's cuts round-trip byte-for-byte, and every reloaded non-leaf
        // cut keeps its stride-1 slot, iteration and forward pass.
        for (pool_idx, stage) in checkpoint.stage_cuts.iter().enumerate() {
            let written = &cut_records_per_stage[pool_idx];
            assert_eq!(
                stage.cuts.len(),
                written.len(),
                "pool {pool_idx} cut count round-trips"
            );
            assert_eq!(
                stage.state_dimension as usize, fcf.pools[pool_idx].state_dimension,
                "pool {pool_idx} state_dimension round-trips"
            );
            for (loaded, w) in stage.cuts.iter().zip(written) {
                assert_eq!(
                    (
                        loaded.slot_index,
                        loaded.iteration,
                        loaded.forward_pass_index
                    ),
                    (w.slot_index, w.iteration, w.forward_pass_index),
                    "slot_index, iteration and forward_pass_index round-trip"
                );
                assert_eq!(
                    loaded.intercept.to_bits(),
                    w.intercept.to_bits(),
                    "intercept round-trips bit-for-bit"
                );
                assert_eq!(
                    loaded.coefficients.as_slice(),
                    w.coefficients,
                    "coefficients round-trip bit-for-bit"
                );
            }
            if nonleaf_pools.contains(&pool_idx) {
                for loaded in &stage.cuts {
                    assert_eq!(
                        (
                            loaded.slot_index - stage.cuts[0].slot_index,
                            loaded.forward_pass_index
                        ),
                        (loaded.iteration - stage.cuts[0].iteration, 0),
                        "reloaded non-leaf pool {pool_idx}: stride-1 slots survive the round-trip"
                    );
                }
            }
        }
    }
}

/// Terminal in-transit water-bucket keep-live + FCF valuation when a boundary
/// FCF is present: `build_transit_bucket_topology`'s terminal-lag mask
/// un-caps only when `config.policy.boundary` is declared, so a
/// zero-terminal-value study (no boundary) keeps the masked layout
/// byte-for-byte (Terminal credit deferred), while a boundary-loaded study
/// carries the deep-lag terminal slots live and prices them through the
/// already-generic cut-state projection (the Delivery-family right-boundary
/// pricing contract). Reuses d45's already-vetted
/// mixed-calendar arc (depth 3 into a 4-stage horizon, so the terminal's own
/// uncapped reach is nonzero) rather than a fresh fixture.
#[cfg(feature = "test-support")]
// Rationale (cast_sign_loss): `StageTemplate`'s CSC arrays (`col_starts`,
// `row_indices`) are solver-side `i32` indices that are always non-negative
// by construction (row/column counts, never a sentinel or delta).
#[allow(clippy::cast_sign_loss)]
mod water_terminal_fcf_valuation {
    use std::path::Path;

    use chrono::NaiveDate;
    use novomodelo_core::EntityId;
    use novomodelo_io::{BoundaryPolicy, BoundaryRowSet};
    use novomodelo_sddp::setup::StageIdx;
    use novomodelo_sddp::test_support::{ProbeCuts, prep_for_counterfactual_probe};
    use novomodelo_sddp::workspace::SolverWorkspace;
    use novomodelo_sddp::{
        BoundaryLoadRequest, StudySetup, build_cut_row_batch_into, inject_boundary_cuts,
        load_boundary_cuts,
    };
    use novomodelo_solver::{
        ActiveSolver, FreezeScratch, RowBatch, SolverInterface, StageTemplate,
        freeze_rows_into_template,
    };

    use crate::common::{StubComm, fresh_setup_with};

    const CASE_DIR: &str = "../../examples/deterministic/d45-travel-time-mixed-calendar";
    const TRAVEL_TIME_HOURS: f64 = 360.0;
    const STAGE_HOURS: [f64; 4] = [720.0, 168.0, 168.0, 168.0];
    const DOWNSTREAM_ID: EntityId = EntityId(1);
    /// Boundary cut intercept `alpha`, positive so the injected cut binds `theta`
    /// above its zero floor for every in-transit volume `x >= 0`.
    const ALPHA: f64 = 5.0;
    /// Boundary cut coefficient `beta` on the terminal bucket slot.
    const BETA: f64 = 3.0;
    const TOL: f64 = 1e-6;

    fn case_dir() -> &'static Path {
        Path::new(CASE_DIR)
    }

    fn boundary_policy() -> BoundaryPolicy {
        BoundaryPolicy {
            path: "unused".to_string(),
            strict: false,
            cut_set: BoundaryRowSet::Active,
        }
    }

    /// This gate's power precondition: the terminal stage's own uncapped
    /// reach (`resolve_spread` at the last stage, padded past the horizon)
    /// must be nonzero, or un-capping the mask would be a no-op.
    fn terminal_uncapped_reach() -> usize {
        let padded = super::pad_calendar_for_resolution(&STAGE_HOURS, TRAVEL_TIME_HOURS);
        let terminal = STAGE_HOURS.len() - 1;
        super::resolve_spread(TRAVEL_TIME_HOURS, terminal, &padded, None).stage_reach
    }

    /// J's (the downstream plant's) global bucket state index for `lag`
    /// (`state.transit_buckets_out.start` plus `column_order`'s position),
    /// resolved by canonical hydro index — the single derivation site every
    /// helper below reads through.
    fn bucket_state_index(setup: &StudySetup, lag: usize) -> usize {
        let system = novomodelo_io::load_case(case_dir()).expect("load_case must succeed");
        let j_idx = system
            .hydros()
            .iter()
            .position(|h| h.id == DOWNSTREAM_ID)
            .expect("downstream plant must exist in the canonical hydro order");
        let state = setup.stage_state();
        let pos = state
            .transit_bucket_column_order
            .iter()
            .position(|&(p, l)| p.get() == j_idx && l == lag)
            .unwrap_or_else(|| panic!("lag {lag} must be a declared bucket slot"));
        state.transit_buckets_out.start + pos
    }

    /// Count of nonzero entries in `template` landing on `row` — the
    /// structural half of the keep-live pin (no solve).
    fn row_nnz(template: &StageTemplate, row: usize) -> usize {
        (0..template.num_cols)
            .flat_map(|col| {
                let start = template.col_starts[col] as usize;
                let end = template.col_starts[col + 1] as usize;
                template.row_indices[start..end].iter().map(|&r| r as usize)
            })
            .filter(|&r| r == row)
            .count()
    }

    /// `col`'s own CSC entries in `template` — a live bucket outgoing column
    /// carries exactly one (its own `emit_shift_rows` `+1.0` definition row);
    /// a masked/frozen one carries none.
    fn col_entries(template: &StageTemplate, col: usize) -> &[i32] {
        let start = template.col_starts[col] as usize;
        let end = template.col_starts[col + 1] as usize;
        &template.row_indices[start..end]
    }

    /// Pool `pool`'s fixture `priced_state_date`: `2030-01-01` plus `pool`
    /// months.
    fn fixture_priced_date(pool: u32) -> NaiveDate {
        novomodelo_sddp::test_support::fixture_priced_date(
            novomodelo_sddp::test_support::ymd(2030, 1, 1),
            pool,
        )
    }

    /// Load a bucket-only boundary (`BETA` on `bucket_col`, zero elsewhere,
    /// intercept `ALPHA`) and inject it into `setup`'s terminal pool.
    fn inject_bucket_boundary(setup: &mut StudySetup, dir: &Path, bucket_col: usize) {
        let state_dimension = setup.fcf.state_dimension as u32;
        let mut coefficients = vec![0.0_f64; state_dimension as usize];
        coefficients[bucket_col] = BETA;
        novomodelo_sddp::test_support::write_synthetic_boundary(
            dir,
            state_dimension,
            ALPHA,
            &coefficients,
            fixture_priced_date(0),
        );

        let boundary_cuts = load_boundary_cuts(&BoundaryLoadRequest::new(
            dir,
            fixture_priced_date(0),
            state_dimension,
            &[],
            1.0,
        ))
        .expect("boundary cut must load");
        inject_boundary_cuts(setup, &boundary_cuts).unwrap();
    }

    /// Build the terminal pool's FROZEN LP template: the base structural
    /// template plus one literal row per active cut, exactly as production
    /// freezes a pool once per iteration.
    fn freeze_terminal_template(setup: &StudySetup, pool_id: usize) -> StageTemplate {
        let state = setup.stage_state();
        let terminal_stage = setup.num_stages() - 1;
        let ctx = setup.stage_ctx();
        let base = &ctx.templates[terminal_stage];

        let mut batch = RowBatch {
            num_rows: 0,
            row_starts: Vec::new(),
            col_indices: Vec::new(),
            values: Vec::new(),
            row_lower: Vec::new(),
            row_upper: Vec::new(),
        };
        build_cut_row_batch_into(
            &mut batch,
            &setup.fcf,
            pool_id,
            state,
            &setup.training_ctx().cut_state_layouts[pool_id],
            &base.col_scale,
        );

        let mut frozen = StageTemplate::empty();
        let mut scratch = FreezeScratch::new();
        freeze_rows_into_template(base, &batch, &mut frozen, &mut scratch);
        frozen
    }

    /// Solve the terminal stage's frozen `template` against `pool` with the
    /// state vector pinned to `pinned_state`, returning `(theta, priced_col)`'s
    /// primal values — `priced_col` is read back from the SOLVED outgoing
    /// column (never assumed equal to a pin), since the ring's shift-row
    /// definition (`b_d^out = b_{d+1}^in + k_d * D`) makes the outgoing value
    /// an affine, not identity, function of whichever incoming slot is
    /// pinned. `raw_noise` is sized from `training_ctx.stochastic.dim()`
    /// (never hand-picked), so an all-zero draw is always the correct shape
    /// regardless of which fixture calls this.
    fn terminal_theta(
        setup: &StudySetup,
        template: &StageTemplate,
        pool_id: usize,
        pinned_state: &[f64],
        priced_col: usize,
    ) -> (f64, f64) {
        let comm = StubComm;
        let mut workspace_pool = setup
            .create_workspace_pool(&comm, 1, ActiveSolver::new)
            .expect("create_workspace_pool");
        let ws: &mut SolverWorkspace<ActiveSolver> = &mut workspace_pool.workspaces[0];
        let ctx = setup.stage_ctx();
        let training_ctx = setup.training_ctx();
        let theta_col = setup.stage_state().theta;
        let terminal_stage = setup.num_stages() - 1;

        let raw_noise = vec![0.0_f64; training_ctx.stochastic.dim()];
        let slots: Vec<usize> = setup
            .fcf
            .active_cuts(pool_id)
            .map(|(slot, _, _)| slot)
            .collect();

        ws.solver.reset_solver_state();
        ws.solver.load_model(template);
        prep_for_counterfactual_probe(
            ws,
            &ctx,
            &training_ctx,
            StageIdx(terminal_stage),
            pinned_state,
            &raw_noise,
            &ProbeCuts {
                pool: &setup.fcf.pools[pool_id],
                pool_id,
                slots: &slots,
            },
        );

        let view = ws
            .solver
            .solve(None)
            .expect("terminal stage solve must not error");
        (view.primal[theta_col], view.primal[priced_col])
    }

    /// Pin the state vector with `x` on `bucket_col` and `0.0` elsewhere.
    fn bucket_pin(setup: &StudySetup, bucket_col: usize, x: f64) -> Vec<f64> {
        let mut pin = vec![0.0_f64; setup.stage_state().n_state];
        pin[bucket_col] = x;
        pin
    }

    /// The gated-off build reproduces today's capped mask (structural
    /// byte-neutrality anchor), the boundary-present build un-caps the
    /// terminal stage's own reach, sizing (`n_state`, bucket region ranges)
    /// stays identical across the gate, and the newly-live terminal row
    /// carries real nonzero coupling (not an empty shell).
    #[test]
    fn terminal_deep_lag_rows_and_columns_are_live_only_with_boundary_present() {
        let uncapped_terminal_reach = terminal_uncapped_reach();
        assert!(
            uncapped_terminal_reach >= 1,
            "gate has no power unless the terminal's own reach is nonzero (got \
             {uncapped_terminal_reach})"
        );

        let setup_off = fresh_setup_with(case_dir(), |_cfg| {});
        let setup_on = fresh_setup_with(case_dir(), |cfg| {
            cfg.policy.boundary = Some(boundary_policy());
        });

        let state_off = setup_off.stage_state();
        let state_on = setup_on.stage_state();
        assert_eq!(
            state_off.n_state, state_on.n_state,
            "n_state must be gate-invariant"
        );
        assert_eq!(state_off.n_buckets, state_on.n_buckets);
        assert_eq!(
            state_off.transit_bucket_column_order,
            state_on.transit_bucket_column_order
        );
        assert_eq!(state_off.transit_buckets_out, state_on.transit_buckets_out);
        assert_eq!(state_off.transit_buckets_in, state_on.transit_buckets_in);

        let terminal_stage = setup_off.num_stages() - 1;
        let template_off = &setup_off.stage_ctx().templates[terminal_stage];
        let template_on = &setup_on.stage_ctx().templates[terminal_stage];

        assert_eq!(
            template_on.num_rows,
            template_off.num_rows + uncapped_terminal_reach,
            "boundary-present must emit exactly the un-masked bucket-definition rows"
        );

        // The lag-1 slot's outgoing column follows row_pos automatically
        // (frozen [0,0] off, live [0, inf) on) with no separate column edit.
        let lag1_col = bucket_state_index(&setup_off, 1);
        assert_eq!(template_off.col_lower[lag1_col], 0.0);
        assert_eq!(template_off.col_upper[lag1_col], 0.0);
        assert_eq!(template_on.col_lower[lag1_col], 0.0);
        assert_eq!(template_on.col_upper[lag1_col], f64::INFINITY);

        // Off, the masked column defines no row at all; on, it defines
        // exactly one — a genuine equality carrying real coupling (the
        // shift-row identity, plus the release column whenever the arc
        // deposits at this lag/stage) — never an empty shell.
        assert!(
            col_entries(template_off, lag1_col).is_empty(),
            "a masked bucket outgoing column must define no row"
        );
        let on_entries = col_entries(template_on, lag1_col);
        assert_eq!(
            on_entries.len(),
            1,
            "a live bucket outgoing column must define exactly its own row"
        );
        let new_row = on_entries[0] as usize;
        assert_eq!(template_on.row_lower[new_row], 0.0);
        assert_eq!(template_on.row_upper[new_row], 0.0);
        assert!(
            row_nnz(template_on, new_row) >= 2,
            "a live bucket-definition row must carry at least its own shift-row identity"
        );
    }

    /// derived: with no `policy.boundary`, the 1 MW load over the `720 + 3 × 168` h of
    /// the four stages is met by the 10 $/MWh thermal, net of the 200 MWh that U's
    /// 100 hm³ deliver through U and again through J (0.0036 MW per m³/s each).
    #[test]
    fn gated_off_final_lb_equals_the_thermal_cost_net_of_delivered_hydro() {
        let mut setup = fresh_setup_with(case_dir(), |_cfg| {});
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(outcome.error.is_none(), "expected no training error");
        let expected = 10.0 * (720.0 + 3.0 * 168.0 - 2.0 * 100.0);
        assert!(
            (outcome.result.final_lb - expected).abs() <= TOL,
            "gated-off final_lb {} must equal the thermal cost net of delivered hydro {expected}",
            outcome.result.final_lb
        );
    }

    /// A terminal boundary cut carrying a known coefficient `BETA` on the
    /// terminal lag-1 bucket slot prices theta by exactly `BETA * x`
    /// (closed-form), mirroring `right_boundary_pricing.rs`'s thermal
    /// `beta * x` pin on the bucket family.
    ///
    /// The probe pins lag **2**'s incoming column, not lag 1's: the ring's
    /// shift-row definition is `b_d^out = b_{d+1}^in + k_d * D` (never an
    /// identity), so lag 1's outgoing value — what the cut and theta actually
    /// price — is controlled by lag 2's incoming, one hop deeper. The arc's
    /// own release `D` adds a constant, cost-optimal offset independent of
    /// this pin, so it cancels in the delta between the two solves below.
    #[test]
    fn boundary_cut_prices_the_terminal_bucket_state_by_beta_times_x() {
        let mut setup = fresh_setup_with(case_dir(), |cfg| {
            cfg.policy.boundary = Some(boundary_policy());
            cfg.modeling.cost_scale_factor = Some(1.0);
        });
        let bucket_col = bucket_state_index(&setup, 1);
        let pin_col = bucket_state_index(&setup, 2);

        let tmp = tempfile::tempdir().expect("tempdir");
        inject_bucket_boundary(&mut setup, &tmp.path().join("boundary"), bucket_col);

        let terminal_pool_id = setup
            .inputs
            .node_graph
            .terminal_pool(setup.num_stages())
            .unwrap();
        let template = freeze_terminal_template(&setup, terminal_pool_id);

        let x0 = 0.0;
        let x1 = 2.0;
        let (theta0, outgoing0) = terminal_theta(
            &setup,
            &template,
            terminal_pool_id,
            &bucket_pin(&setup, pin_col, x0),
            bucket_col,
        );
        let (theta1, outgoing1) = terminal_theta(
            &setup,
            &template,
            terminal_pool_id,
            &bucket_pin(&setup, pin_col, x1),
            bucket_col,
        );

        assert!(
            theta0 > 0.0 && theta1 > 0.0,
            "both solves must land on the injected cut's binding regime \
             (theta0={theta0}, theta1={theta1})"
        );
        assert!(
            (outgoing1 - outgoing0 - (x1 - x0)).abs() < TOL,
            "the deeper pin must move the priced outgoing lag 1:1 through the \
             shift-row identity (b_1^out = b_2^in + k_1*D, D cost-optimal and \
             pin-independent): outgoing0={outgoing0}, outgoing1={outgoing1}"
        );

        // Closed form: theta = alpha + beta * outgoing, using the SOLVED
        // outgoing value (never the pin) — exact regardless of the arc's own
        // cost-optimal release D, which the pin does not determine.
        assert!(
            (theta0 - (ALPHA + BETA * outgoing0)).abs() < TOL
                && (theta1 - (ALPHA + BETA * outgoing1)).abs() < TOL,
            "theta must equal alpha + beta*outgoing: theta0={theta0} \
             (expected {}), theta1={theta1} (expected {})",
            ALPHA + BETA * outgoing0,
            ALPHA + BETA * outgoing1
        );

        let expected_delta = BETA * (outgoing1 - outgoing0);
        let actual_delta = theta1 - theta0;
        assert!(
            (actual_delta - expected_delta).abs() < TOL,
            "theta must respond to the in-transit volume by beta*x: expected \
             delta {expected_delta}, got {actual_delta}"
        );
    }

    /// The backward pass propagates the boundary coefficient inward —
    /// after one training iteration, pool 0's (the earliest stage's)
    /// generated cut carries a nonzero coefficient on the terminal bucket
    /// state, reached through the shift-row chain connecting every stage's
    /// outgoing column to the next stage's incoming column at the same
    /// global index.
    #[test]
    fn backward_pass_propagates_boundary_coefficient_to_pool_zero() {
        let mut setup = fresh_setup_with(case_dir(), |cfg| {
            cfg.policy.boundary = Some(boundary_policy());
        });
        let bucket_col = bucket_state_index(&setup, 1);

        let tmp = tempfile::tempdir().expect("tempdir");
        inject_bucket_boundary(&mut setup, &tmp.path().join("boundary"), bucket_col);

        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must not return Err");
        assert!(
            outcome.error.is_none(),
            "training error must be None; got {:?}",
            outcome.error
        );

        let (_slot, _intercept, coefficients) = setup
            .fcf
            .active_cuts(0)
            .next()
            .expect("pool 0 must carry a generated cut after training");
        assert!(
            coefficients[bucket_col].abs() > TOL,
            "pool 0's cut must carry a nonzero coefficient on the terminal bucket \
             state; got {}",
            coefficients[bucket_col]
        );
    }
}

/// Enumerated forward selection makes the exact risk-adjusted upper bound
/// computable, so a `gap` stopping rule is admissible under a uniform `CVaR` —
/// the DECOMP-parity capability. These integration tests drive the whole
/// pipeline (`StudySetup::new` admission gate → enumerated forward UB → gap).
mod enumerated_cvar_gap {
    use chrono::NaiveDate;
    use novomodelo_core::entities::hydro::HydroGenerationModel;
    use novomodelo_core::scenario::{InflowModel, LoadModel};
    use novomodelo_core::temporal::{
        Block, BlockMode, NoiseMethod, ScenarioSourceConfig, Stage, StageRiskConfig,
        StageStateConfig,
    };
    use novomodelo_core::{
        DeficitSegment, EntityId, HydroStorage, InitialConditions, System, SystemBuilder,
    };
    use novomodelo_io::config::{
        Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
        InflowNonNegativityMethod, InflowResidualConfig, ModelingConfig, PolicyConfig,
        RowSelectionConfig, SimulationConfig as IoSimulationConfig, StoppingMode,
        StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
        UpperBoundEvaluationConfig,
    };
    use novomodelo_solver::ActiveSolver;

    use super::common::builders::{
        BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage,
    };
    use super::common::{StubComm, build_setup_in_code, try_build_setup_in_code};

    const BUS_ID: i32 = 1;
    const HYDRO_ID: i32 = 1;
    const N_STAGES: usize = 2;
    const CVAR: StageRiskConfig = StageRiskConfig::CVaR {
        alpha: 0.15,
        lambda: 0.4,
    };

    fn stages() -> Vec<Stage> {
        let start = NaiveDate::from_ymd_opt(2024, 1, 1).expect("valid date");
        (0..N_STAGES)
            .map(|i| {
                let s = start + chrono::Duration::days(30 * i64::try_from(i).unwrap_or(0));
                make_stage(
                    i,
                    StageSpec {
                        start_date: s,
                        end_date: s + chrono::Duration::days(30),
                        blocks: vec![Block {
                            index: 0,
                            name: "S".to_string(),
                            duration_hours: 730.0,
                        }],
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
                        ..Default::default()
                    },
                )
            })
            .collect()
    }

    /// One bus (deterministic 100 MW load served entirely by deficit — the
    /// default zero productivity leaves the hydro non-generating) and one
    /// reservoir hydro, with `risk_config` applied per stage.
    fn build_system(risk_config: &[StageRiskConfig]) -> System {
        assert_eq!(risk_config.len(), N_STAGES);
        let bus = make_bus(
            EntityId(BUS_ID),
            BusSpec {
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                excess_cost: 0.0,
                ..Default::default()
            },
        );
        let hydro = make_hydro(
            EntityId(HYDRO_ID),
            HydroSpec {
                bus_id: EntityId(BUS_ID),
                max_storage_hm3: 200.0,
                max_turbined_m3s: 100.0,
                max_generation_mw: 100.0,
                generation_model: HydroGenerationModel::ConstantProductivity,
                ..Default::default()
            },
        );

        let mut stages = stages();
        for (stage, rc) in stages.iter_mut().zip(risk_config) {
            stage.risk_config = *rc;
        }

        let inflow_models: Vec<InflowModel> = (0..N_STAGES)
            .map(|i| InflowModel {
                hydro_id: EntityId(HYDRO_ID),
                stage_id: i32::try_from(i).unwrap_or(0),
                mean_m3s: 50.0,
                std_m3s: 0.0,
                ar_coefficients: vec![],
                residual_std_ratio: 1.0,
                annual: None,
            })
            .collect();
        let load_models: Vec<LoadModel> = (0..N_STAGES)
            .map(|i| LoadModel {
                bus_id: EntityId(BUS_ID),
                stage_id: i32::try_from(i).unwrap_or(0),
                mean_mw: 100.0,
                std_mw: 0.0,
            })
            .collect();

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .hydros(vec![hydro.clone()])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
                    .initial_conditions(InitialConditions {
                        storage: vec![HydroStorage {
                            hydro_id: EntityId(HYDRO_ID),
                            value_hm3: 100.0,
                        }],
                        ..InitialConditions::default()
                    })
            },
            |_, _, penalties| {
                for s in 0..N_STAGES {
                    penalties.hydro_penalties_mut(0, s).fpha_violation_cost = 0.0;
                }
            },
        )
    }

    fn enumerated_gap_config() -> Config {
        Config {
            schema: None,
            modeling: ModelingConfig {
                inflow_non_negativity: InflowNonNegativityConfig {
                    method: InflowNonNegativityMethod::Penalty,
                },
                inflow_residual: InflowResidualConfig::default(),
                cost_scale_factor: Some(1.0),
            },
            training: TrainingConfig {
                enabled: true,
                tree_seed: Some(42),
                stopping_rules: Some(vec![
                    StoppingRuleConfig::Gap {
                        tolerance: Some(1.0e9),
                        relative_tolerance: None,
                    },
                    StoppingRuleConfig::IterationLimit { limit: 20 },
                ]),
                stopping_mode: StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: novomodelo_io::config::ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::Enumerated {}),
            },
            upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: IoSimulationConfig {
                enabled: false,
                ..IoSimulationConfig::default()
            },
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    /// A gap rule under enumerated forwards + a UNIFORM CVaR builds (the gate now
    /// admits it), trains without error, and reports a NON-NEGATIVE gap — the
    /// risk-adjusted upper bound brackets the risk-adjusted lower bound. Before
    /// the change `StudySetup::new` rejected this pairing outright.
    #[test]
    fn uniform_cvar_gap_admits_trains_and_brackets() {
        let system = build_system(&[CVAR, CVAR]);
        let config = enumerated_gap_config();

        assert!(
            try_build_setup_in_code(build_system(&[CVAR, CVAR]), &config).is_ok(),
            "enumerated + uniform CVaR + gap rule must be admitted by StudySetup::new"
        );

        let mut setup = build_setup_in_code(system, &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "training must not error: {:?}",
            outcome.error
        );

        let r = &outcome.result;
        assert!(r.final_ub.is_finite(), "final_ub must be finite");
        assert!(
            r.final_ub >= r.final_lb - 1e-6,
            "the risk-adjusted UB ({}) must bracket the LB ({}); a risk-neutral UB \
             under a CVaR LB is the negative-gap defect this change fixes",
            r.final_ub,
            r.final_lb
        );
        assert!(
            r.final_gap >= -1e-6,
            "reported gap must be non-negative, got {}",
            r.final_gap
        );
    }

    /// A gap rule under enumerated forwards but a NON-UNIFORM measure (stage 0
    /// expectation, stage 1 CVaR) stays rejected: the static path-cost bound has
    /// no single measure to apply.
    #[test]
    fn nonuniform_risk_gap_is_rejected() {
        let config = enumerated_gap_config();
        let result =
            try_build_setup_in_code(build_system(&[StageRiskConfig::Expectation, CVAR]), &config);
        match result {
            Err(novomodelo_sddp::SddpError::Validation(msg)) => {
                let msg = msg.to_string();
                assert!(
                    msg.contains("uniform") && msg.contains("gap"),
                    "reject message must name the uniformity requirement: {msg}"
                );
            }
            other => panic!("expected a uniformity Validation reject, got {other:?}"),
        }
    }
}

/// JSON fixture text shared verbatim by
/// [`security_curve_integrated_productivity_equivalence`] and
/// [`stored_energy_columns_determinism`]: one bus, default penalties, and a
/// 2-stage/730h-block calendar with hydro 0 seeded at 500 hm3 and hydro 1 at
/// 100 hm3.
mod stored_energy_fixture_json {
    pub(super) const PENALTIES_JSON: &str = r#"{
  "bus": { "deficit_segments": [ { "depth_mw": null, "cost": 1000.0 } ], "excess_cost": 0.01 },
  "line": { "exchange_cost": 0.01 },
  "hydro": {
    "spillage_cost": 0.01, "turbined_cost": 0.01, "diversion_cost": 0.01,
    "storage_violation_below_cost": 10000.0, "filling_target_violation_cost": 10000.0,
    "turbined_violation_below_cost": 10000.0, "outflow_violation_below_cost": 10000.0,
    "outflow_violation_above_cost": 10000.0, "generation_violation_below_cost": 10000.0,
    "fpha_violation_cost": 110000.0,
    "evaporation_violation_cost": 10000.0, "water_withdrawal_violation_cost": 10000.0
  },
  "non_controllable_source": { "curtailment_cost": 0.005 }
}"#;

    pub(super) const STAGES_JSON: &str = r#"{
  "policy_graph": { "type": "finite_horizon", "annual_discount_rate": 0.0 },
  "stages": [
    { "id": 0, "start_date": "2024-01-01", "end_date": "2024-02-01",
      "blocks": [ { "id": 0, "name": "SINGLE", "hours": 730 } ], "num_openings": 1 },
    { "id": 1, "start_date": "2024-02-01", "end_date": "2024-03-01",
      "blocks": [ { "id": 0, "name": "SINGLE", "hours": 730 } ], "num_openings": 1 }
  ]
}"#;

    pub(super) const INITIAL_CONDITIONS_JSON: &str = r#"{
  "storage": [
    { "hydro_id": 0, "value_hm3": 500.0 },
    { "hydro_id": 1, "value_hm3": 100.0 }
  ],
  "filling_storage": []
}"#;

    pub(super) const BUSES_JSON: &str = r#"{
  "buses": [
    { "id": 0, "name": "B0", "operational_start_date": "2020-01-01",
      "deficit_segments": [ { "depth_mw": null, "cost": 1000.0 } ] }
  ]
}"#;

    pub(super) const LINES_JSON: &str = r#"{ "lines": [] }"#;
}

/// In-code deck with real VHA geometry, an operative `hydro_bounds` ceiling
/// below the entity's physical range, and both productivity override columns.
mod security_curve_integrated_productivity_equivalence {
    use std::path::Path;
    use std::sync::Arc;

    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    use novomodelo_sddp::{
        build_generic_constraint_echo, hydro_models::prepare_hydro_models,
        setup::prepare_stochastic,
    };

    use crate::common::build_setup_for_case;
    use crate::common::parquet_fixtures::{write_hydro_geometry, write_seasonal_stats};

    use super::stored_energy_fixture_json::{
        BUSES_JSON, INITIAL_CONDITIONS_JSON, LINES_JSON, PENALTIES_JSON, STAGES_JSON,
    };

    /// `(hydro_id, stage_id, equivalent_productivity_mw_per_m3s,
    /// specific_productivity_mw_per_m3s_per_m,
    /// integrated_equivalent_productivity_mw_per_m3s)` overrides —
    /// `reference_outflow_m3s` stays `NULL` for every row (Q_ref override is out of
    /// this fixture's scope).
    type ProductivityOverrideRow = (i32, i32, Option<f64>, Option<f64>, Option<f64>);

    fn write_hydro_energy_productivity(dest: &Path, rows: &[ProductivityOverrideRow]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, true),
            Field::new(
                "equivalent_productivity_mw_per_m3s",
                DataType::Float64,
                true,
            ),
            Field::new("reference_outflow_m3s", DataType::Float64, true),
            Field::new(
                "specific_productivity_mw_per_m3s_per_m",
                DataType::Float64,
                true,
            ),
            Field::new(
                "integrated_equivalent_productivity_mw_per_m3s",
                DataType::Float64,
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| Some(r.1)).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(vec![None::<f64>; rows.len()])),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.3).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.4).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("valid RecordBatch for hydro_energy_productivity");
        let file = std::fs::File::create(dest).expect("create hydro_energy_productivity.parquet");
        let mut writer = ArrowWriter::try_new(file, schema, None)
            .expect("ArrowWriter for productivity override");
        writer.write(&batch).expect("write productivity batch");
        writer.close().expect("close productivity writer");
    }

    fn write_hydro_bounds_max_storage(
        dest: &Path,
        hydro_id: i32,
        stage_id: i32,
        max_storage_hm3: f64,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("max_storage_hm3", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![hydro_id])),
                Arc::new(Int32Array::from(vec![stage_id])),
                Arc::new(Float64Array::from(vec![max_storage_hm3])),
            ],
        )
        .expect("valid RecordBatch for hydro_bounds");
        let file = std::fs::File::create(dest).expect("create hydro_bounds.parquet");
        let mut writer =
            ArrowWriter::try_new(file, schema, None).expect("ArrowWriter for hydro bounds");
        writer.write(&batch).expect("write hydro bounds batch");
        writer.close().expect("close hydro bounds writer");
    }

    /// `(constraint_id, stage_id, bound_lower)` — `block_id` and `bound_upper`
    /// stay `NULL` for every row; every constraint in this fixture is stage-level
    /// and lower-bounded (or driven entirely by its own inline affine remainder).
    fn write_generic_constraint_bounds(dest: &Path, rows: &[(i32, i32, Option<f64>)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("constraint_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("block_id", DataType::Int32, true),
            Field::new("bound_lower", DataType::Float64, true),
            Field::new("bound_upper", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::new_null(rows.len())),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::new_null(rows.len())),
            ],
        )
        .expect("valid RecordBatch for generic_constraint_bounds");
        let file = std::fs::File::create(dest).expect("create generic_constraint_bounds.parquet");
        let mut writer =
            ArrowWriter::try_new(file, schema, None).expect("ArrowWriter for constraint bounds");
        writer.write(&batch).expect("write constraint bounds batch");
        writer.close().expect("close constraint bounds writer");
    }

    const CONFIG_JSON: &str = r#"{
  "training": { "selection": { "method": "sampled", "forward_passes": 1 },
    "stopping_rules": [ { "type": "iteration_limit", "limit": 1 } ] },
  "simulation": { "enabled": false },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

    const THERMALS_JSON: &str = r#"{
  "thermals": [
    { "id": 0, "name": "T0", "operational_start_date": "2020-01-01", "bus_id": 0,
      "generation": { "min_mw": 0.0, "max_mw": 100.0 }, "cost_per_mwh": 50.0 }
  ]
}"#;

    /// Hydro 0 carries the exactly-representable VHA range `[256, 1280]` (a
    /// power-of-two multiple of 256, per the exact-geometry hand-oracle
    /// convention) and the entity `ρ_esp = 0.125`; hydro 1 is a bare
    /// non-FPHA plant whose `ρ_eq` is only ever supplied by the
    /// `hydro_energy_productivity.parquet` override at stage 1.
    const HYDROS_JSON: &str = r#"{
  "hydros": [
    { "id": 0, "name": "H0", "operational_start_date": "2020-01-01", "downstream_id": null,
      "reservoir": { "min_storage_hm3": 256.0, "max_storage_hm3": 1280.0 },
      "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": 50.0 },
      "generation": { "model": "constant_productivity", "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 50.0, "min_generation_mw": 0.0, "max_generation_mw": 50.0 },
      "unit_groups": [ { "id": 0, "name": "H0", "bus_id": 0, "min_generation_mw": 0.0,
        "max_generation_mw": 50.0, "min_turbined_m3s": 0.0, "max_turbined_m3s": 50.0 } ],
      "specific_productivity_mw_per_m3s_per_m": 0.125 },
    { "id": 1, "name": "H1", "operational_start_date": "2020-01-01", "downstream_id": null,
      "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 200.0 },
      "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": 50.0 },
      "generation": { "model": "constant_productivity", "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 50.0, "min_generation_mw": 0.0, "max_generation_mw": 50.0 },
      "unit_groups": [ { "id": 0, "name": "H1", "bus_id": 0, "min_generation_mw": 0.0,
        "max_generation_mw": 50.0, "min_turbined_m3s": 0.0, "max_turbined_m3s": 50.0 } ] }
  ]
}"#;

    /// Hydro 1's `stage_ranges` covers ONLY stage 0, leaving stage 1 with no JSON
    /// productivity source — the `equivalent_productivity_mw_per_m3s` override at
    /// stage 1 is then the sole supplier there (the Layer-6 exactly-one-source rule).
    const PRODUCTION_MODELS_JSON: &str = r#"{
  "production_models": [
    { "hydro_id": 0, "selection_mode": "stage_ranges", "stage_ranges": [
      { "start_stage_id": 0, "end_stage_id": null, "model": "constant_productivity",
        "productivity_mw_per_m3s": 1.0 } ] },
    { "hydro_id": 1, "selection_mode": "stage_ranges", "stage_ranges": [
      { "start_stage_id": 0, "end_stage_id": 0, "model": "constant_productivity",
        "productivity_mw_per_m3s": 2.0 } ] }
  ]
}"#;

    const GENERIC_PARAMETERS_JSON: &str = r#"{
  "scalar_parameters": [
    { "id": 1, "name": "int_rho", "kind": "computed",
      "computed_spec": { "tag": "integrated_accumulated_productivity", "hydro_id": 0 } },
    { "id": 2, "name": "max_energy", "kind": "computed",
      "computed_spec": { "tag": "max_stored_energy", "hydro_id": 0 } },
    { "id": 3, "name": "rho_point", "kind": "computed",
      "computed_spec": { "tag": "accumulated_productivity", "hydro_id": 0 } },
    { "id": 4, "name": "h1_ref", "kind": "computed",
      "computed_spec": { "tag": "equivalent_productivity", "hydro_id": 1 } },
    { "id": 5, "name": "h1_int", "kind": "computed",
      "computed_spec": { "tag": "integrated_equivalent_productivity", "hydro_id": 1 } }
  ]
}"#;

    /// Builds the fixture deck in a fresh `TempDir`. `int_rho_stage1` is baked in
    /// as the "before" form's literal coefficient (`hydro_storage_final`, no
    /// `@name` reference — the hand-folded form the bridge injects today);
    /// `bound_stage1`/`max_storage_ceiling` similarly drive the "before" form's
    /// literal RHS and the operative storage ceiling below the entity max.
    fn build_fixture(int_rho_stage1: f64, bound_stage1: f64) -> tempfile::TempDir {
        let tmp = tempfile::tempdir().expect("tempdir must succeed");
        let root = tmp.path();
        std::fs::create_dir_all(root.join("system")).expect("create system dir");
        std::fs::create_dir_all(root.join("constraints")).expect("create constraints dir");
        std::fs::create_dir_all(root.join("scenarios")).expect("create scenarios dir");

        std::fs::write(root.join("config.json"), CONFIG_JSON).expect("write config.json");
        std::fs::write(root.join("penalties.json"), PENALTIES_JSON).expect("write penalties.json");
        std::fs::write(root.join("stages.json"), STAGES_JSON).expect("write stages.json");
        std::fs::write(
            root.join("initial_conditions.json"),
            INITIAL_CONDITIONS_JSON,
        )
        .expect("write initial_conditions.json");
        std::fs::write(root.join("system/buses.json"), BUSES_JSON).expect("write buses.json");
        std::fs::write(root.join("system/lines.json"), LINES_JSON).expect("write lines.json");
        std::fs::write(root.join("system/thermals.json"), THERMALS_JSON)
            .expect("write thermals.json");
        std::fs::write(root.join("system/hydros.json"), HYDROS_JSON).expect("write hydros.json");
        std::fs::write(
            root.join("system/hydro_production_models.json"),
            PRODUCTION_MODELS_JSON,
        )
        .expect("write hydro_production_models.json");
        std::fs::write(
            root.join("constraints/generic_parameters.json"),
            GENERIC_PARAMETERS_JSON,
        )
        .expect("write generic_parameters.json");

        let constraints_json = format!(
            r#"{{
  "constraints": [
    {{ "id": 0, "name": "after_form", "slack": {{ "enabled": false }},
       "expression": "@int_rho * hydro_useful_volume_final(0) >= 0.5 * @max_energy" }},
    {{ "id": 1, "name": "before_form", "slack": {{ "enabled": false }},
       "expression": "{int_rho_stage1} * hydro_storage_final(0)" }},
    {{ "id": 2, "name": "hydro0_reference_point_probe", "slack": {{ "enabled": false }},
       "expression": "@rho_point * hydro_storage(1)" }},
    {{ "id": 3, "name": "hydro1_reference_point_override_probe", "slack": {{ "enabled": false }},
       "expression": "@h1_ref * hydro_storage(1)" }},
    {{ "id": 4, "name": "hydro1_integrated_override_probe", "slack": {{ "enabled": false }},
       "expression": "@h1_int * hydro_storage(1)" }},
    {{ "id": 5, "name": "hydro0_max_stored_energy_probe", "slack": {{ "enabled": false }},
       "expression": "@max_energy * hydro_storage(1)" }}
  ]
}}"#
        );
        std::fs::write(
            root.join("constraints/generic_constraints.json"),
            constraints_json,
        )
        .expect("write generic_constraints.json");

        write_hydro_geometry(
            &root.join("system/hydro_geometry.parquet"),
            &[
                (0, 256.0, 300.0, 1.0),
                (0, 768.0, 340.0, 1.0),
                (0, 1280.0, 348.0, 1.0),
            ],
        );
        write_hydro_energy_productivity(
            &root.join("system/hydro_energy_productivity.parquet"),
            &[
                // Hydro 0: ρ_esp override at stage 1 only; stage 0 uses the entity value.
                (0, 1, None, Some(0.375), None),
                // Hydro 1: ρ_eq override at stage 1, the sole productivity source
                // there, plus a separate integrated own-term override.
                (1, 1, Some(0.75), None, Some(0.5)),
            ],
        );
        write_hydro_bounds_max_storage(&root.join("constraints/hydro_bounds.parquet"), 0, 0, 700.0);
        write_generic_constraint_bounds(
            &root.join("constraints/generic_constraint_bounds.parquet"),
            &[
                (0, 0, None),
                (0, 1, None),
                (1, 1, Some(bound_stage1)),
                (2, 0, Some(0.0)),
                (3, 1, Some(0.0)),
                (4, 1, Some(0.0)),
                (5, 0, Some(0.0)),
            ],
        );

        write_seasonal_stats(
            &root.join("scenarios/inflow_seasonal_stats.parquet"),
            "hydro_id",
            "mean_m3s",
            "std_m3s",
            &[
                (0, 0, 40.0, 0.0),
                (0, 1, 10.0, 0.0),
                (1, 0, 0.0, 0.0),
                (1, 1, 0.0, 0.0),
            ],
        );
        write_seasonal_stats(
            &root.join("scenarios/load_seasonal_stats.parquet"),
            "bus_id",
            "mean_mw",
            "std_mw",
            &[(0, 0, 80.0, 0.0), (0, 1, 80.0, 0.0)],
        );

        tmp
    }

    /// The security curve `useful >= pct * useful_max` authored both as
    /// primitives (`hydro_useful_volume_final`, coefficient `@int_rho`, bound
    /// `pct * @max_energy`) and hand-folded (a literal `int_rho` on
    /// `hydro_storage_final`, bound `pct*int_rho*(V_hi-V_lo) + int_rho*V_lo`)
    /// resolve to the same coefficient and the same folded bound, at both an
    /// unoverridden and a ρ_esp-overridden stage, unaffected by an operative
    /// `hydro_bounds` ceiling below the entity range, and distinct from the
    /// plant's reference-point productivity; a non-FPHA `ρ_eq` override
    /// separately wins both evaluators for its own (hydro, stage).
    #[test]
    fn after_and_before_forms_match_the_hand_oracle() {
        // VHA breakpoints spanning hydro 0's entity range exactly (no fractional
        // interpolation in `ForebayTable::mean_height`): volumes at multiples of
        // 256, heights non-uniform so the mean genuinely integrates the curve.
        const V_LO: f64 = 256.0;
        const V_MID: f64 = 768.0;
        const V_HI: f64 = 1280.0;
        const H_LO: f64 = 300.0;
        const H_MID: f64 = 340.0;
        const H_HI: f64 = 348.0;
        const ENTITY_RHO_ESP: f64 = 0.125;
        const OVERRIDE_RHO_ESP: f64 = 0.375;
        const PCT: f64 = 0.5;
        const HYDRO1_OVERRIDE_RHO_EQ: f64 = 0.75;
        const HYDRO1_OVERRIDE_INTEGRATED_RHO_EQ: f64 = 0.5;

        let mean_height = (0.5 * (H_LO + H_MID) * (V_MID - V_LO)
            + 0.5 * (H_MID + H_HI) * (V_HI - V_MID))
            / (V_HI - V_LO);

        let int_rho_stage0 = ENTITY_RHO_ESP * mean_height;
        let int_rho_stage1 = OVERRIDE_RHO_ESP * mean_height;
        let max_energy_stage0 = int_rho_stage0 * (V_HI - V_LO);
        let max_energy_stage1 = int_rho_stage1 * (V_HI - V_LO);
        let bound_stage0 = PCT * max_energy_stage0 + int_rho_stage0 * V_LO;
        let bound_stage1 = PCT * max_energy_stage1 + int_rho_stage1 * V_LO;

        let tmp = build_fixture(int_rho_stage1, bound_stage1);
        let case_dir = tmp.path();

        let config_path = case_dir.join("config.json");
        let config = novomodelo_io::parse_config(&config_path).expect("config must parse");
        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");
        let training_source = config
            .training_scenario_source(&config_path)
            .expect("training_scenario_source must parse");
        let prepare_result = prepare_stochastic(
            system,
            case_dir,
            &artifacts,
            &config,
            42,
            &training_source,
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepare_result.system;
        let stochastic = prepare_result.stochastic;
        let hydro_models = prepare_hydro_models(&system, case_dir, false)
            .expect("prepare_hydro_models must succeed");
        let setup = build_setup_for_case(case_dir, &config, &system, stochastic, hydro_models);

        let echo = build_generic_constraint_echo(&setup, &system).expect("echo must build");
        let at = |key: &novomodelo_io::GenericConstraintEchoKey, constraint_id, stage_id| {
            key.constraint_id == constraint_id && key.stage_id == stage_id
        };
        let row = |constraint_id: i32, stage_id: i32| {
            echo.rows
                .iter()
                .find(|r| at(&r.key, constraint_id, stage_id))
                .unwrap_or_else(|| {
                    panic!("no echo row for constraint {constraint_id} at stage {stage_id}")
                })
        };
        let term = |constraint_id: i32, stage_id: i32| {
            echo.terms
                .iter()
                .find(|t| at(&t.key, constraint_id, stage_id))
                .unwrap_or_else(|| {
                    panic!("no echo term for constraint {constraint_id} at stage {stage_id}")
                })
        };
        let close =
            |value: f64, expected: f64| (value - expected).abs() <= 1e-9 * expected.abs().max(1.0);

        // after == before == hand oracle at the overridden stage, to tolerance —
        // never `==` on a trapezoid-derived value.
        let after1_coef = term(0, 1).coefficient;
        let after1_bound = row(0, 1).bound_lower.expect("after1 bound_lower");
        let before1_coef = term(1, 1).coefficient;
        let before1_bound = row(1, 1).bound_lower.expect("before1 bound_lower");
        assert!(
            close(after1_coef, int_rho_stage1),
            "after-form coefficient {after1_coef} != hand oracle {int_rho_stage1}"
        );
        assert!(
            close(after1_bound, bound_stage1),
            "after-form bound_lower {after1_bound} != hand oracle {bound_stage1}"
        );
        assert!(
            close(before1_coef, int_rho_stage1),
            "before-form coefficient {before1_coef} != hand oracle {int_rho_stage1}"
        );
        assert!(
            close(before1_bound, bound_stage1),
            "before-form bound_lower {before1_bound} != hand oracle {bound_stage1}"
        );
        assert!(
            close(after1_coef, before1_coef),
            "after coefficient {after1_coef} != before coefficient {before1_coef}"
        );
        assert!(
            close(after1_bound, before1_bound),
            "after bound_lower {after1_bound} != before bound_lower {before1_bound}"
        );
        // `HydroStorageFinal` and `HydroUsefulVolumeFinal` both resolve through
        // `resolve_hydro_storage_boundary` to the same fixed boundary column
        // (crates/novomodelo-sddp/src/lp/generic_constraints.rs); the coefficient and
        // bound_lower agreement above is that shared-column fact's only
        // observable surface at this build-time, no-solve echo layer.
        assert_eq!(term(0, 1).variable_kind, "hydro_useful_volume_final");
        assert_eq!(term(1, 1).variable_kind, "hydro_storage_final");

        // The after-form at stage 0 — under an operative `hydro_bounds` ceiling
        // (700) below the entity max (1280) — still reflects the entity range,
        // and so does `max_stored_energy` itself.
        let after0_coef = term(0, 0).coefficient;
        let after0_bound = row(0, 0).bound_lower.expect("after0 bound_lower");
        assert!(
            close(after0_bound, bound_stage0),
            "hydro_bounds ceiling leaked into the folded bound: {after0_bound} != {bound_stage0}"
        );
        let max_energy0 = term(5, 0).coefficient;
        assert!(
            close(max_energy0, max_energy_stage0),
            "hydro_bounds ceiling leaked into max_stored_energy: {max_energy0} != {max_energy_stage0}"
        );

        // The integrated cascade productivity genuinely differs from the
        // plant's reference-point `accumulated_productivity`.
        let rho_point0 = term(2, 0).coefficient;
        assert!(
            (after0_coef - rho_point0).abs() > 1.0,
            "integrated ({after0_coef}) must differ from reference-point ({rho_point0})"
        );

        // The ρ_esp override shifts int_rho only at its own stage;
        // exactly-representable geometry makes `to_bits()` provable, not
        // coincidental.
        assert_eq!(after0_coef.to_bits(), int_rho_stage0.to_bits());
        assert_eq!(after1_coef.to_bits(), int_rho_stage1.to_bits());

        // The ρ_eq override reaches only the reference-point tag; the integrated
        // tag reads the integrated own-term override on the same row.
        let h1_ref = term(3, 1).coefficient;
        let h1_int = term(4, 1).coefficient;
        assert_eq!(h1_ref.to_bits(), HYDRO1_OVERRIDE_RHO_EQ.to_bits());
        assert_eq!(
            h1_int.to_bits(),
            HYDRO1_OVERRIDE_INTEGRATED_RHO_EQ.to_bits()
        );
    }
}

/// The six simulation-output hydro columns outside the parity hash's field
/// whitelist (`tests/common/parity_hash.rs`'s module doc) — the four
/// integrated-grid/stored-energy-power columns and the moved
/// `stored_energy_{initial,final}_mwh` pair — must still be declaration-order
/// invariant and run-to-run reproducible, exactly like every hashed column.
/// The fixture's VHA-geometry hydro gives the gate power: its integrated
/// productivity genuinely differs from its reference-point productivity, so a
/// permutation that left the two coincidentally equal could not hide a bug.
mod stored_energy_columns_determinism {
    use super::all_hydro_block_rows;
    use super::common::row_layout::hydro_stage_value;
    use std::path::Path;

    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_io::config::SimulationSelection;
    use novomodelo_sddp::hydro_models::prepare_hydro_models;
    use novomodelo_sddp::setup::prepare_stochastic;
    use novomodelo_sddp::{SimulationHydroResult, SimulationScenarioResult};

    use crate::common::parquet_fixtures::{write_hydro_geometry, write_seasonal_stats};
    use crate::common::permute::permute_case;
    use crate::common::{build_setup_for_case, run_simulation};

    use super::stored_energy_fixture_json::{
        BUSES_JSON, INITIAL_CONDITIONS_JSON, LINES_JSON, PENALTIES_JSON, STAGES_JSON,
    };

    /// Fixed seed for the declaration-order-invariance probe, matching the
    /// sibling `nonzero_stage_fpha_override_regression` idiom.
    const PERMUTATION_SEED: u64 = 20_260_922;

    const CONFIG_JSON: &str = r#"{
  "training": { "selection": { "method": "sampled", "forward_passes": 1 },
    "stopping_rules": [ { "type": "iteration_limit", "limit": 10 } ] },
  "simulation": { "enabled": false },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

    const THERMALS_JSON: &str = r#"{
  "thermals": [
    { "id": 0, "name": "T0", "operational_start_date": "2020-01-01", "bus_id": 0,
      "generation": { "min_mw": 0.0, "max_mw": 200.0 }, "cost_per_mwh": 50.0 }
  ]
}"#;

    /// Hydro 0 carries the exactly-representable VHA range `[256, 1280]` and the
    /// entity `ρ_esp = 0.125`, so its integrated equivalent productivity
    /// (`ρ_esp * mean_height`) differs from its `ConstantProductivity`
    /// reference-point value (`1.0`) — the fixture's "gate has power" property.
    /// Hydro 1 carries no geometry (its two grids coincide); its only role is
    /// giving the declaration-order permutation a second entity to reorder.
    const HYDROS_JSON: &str = r#"{
  "hydros": [
    { "id": 0, "name": "H0", "operational_start_date": "2020-01-01", "downstream_id": null,
      "reservoir": { "min_storage_hm3": 256.0, "max_storage_hm3": 1280.0 },
      "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": 100.0 },
      "generation": { "model": "constant_productivity", "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 100.0, "min_generation_mw": 0.0, "max_generation_mw": 100.0 },
      "unit_groups": [ { "id": 0, "name": "H0", "bus_id": 0, "min_generation_mw": 0.0,
        "max_generation_mw": 100.0, "min_turbined_m3s": 0.0, "max_turbined_m3s": 100.0 } ],
      "specific_productivity_mw_per_m3s_per_m": 0.125 },
    { "id": 1, "name": "H1", "operational_start_date": "2020-01-01", "downstream_id": null,
      "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 500.0 },
      "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": 80.0 },
      "generation": { "model": "constant_productivity", "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 80.0, "min_generation_mw": 0.0, "max_generation_mw": 160.0 },
      "unit_groups": [ { "id": 0, "name": "H1", "bus_id": 0, "min_generation_mw": 0.0,
        "max_generation_mw": 160.0, "min_turbined_m3s": 0.0, "max_turbined_m3s": 80.0 } ] }
  ]
}"#;

    const PRODUCTION_MODELS_JSON: &str = r#"{
  "production_models": [
    { "hydro_id": 0, "selection_mode": "stage_ranges", "stage_ranges": [
      { "start_stage_id": 0, "end_stage_id": null, "model": "constant_productivity",
        "productivity_mw_per_m3s": 1.0 } ] },
    { "hydro_id": 1, "selection_mode": "stage_ranges", "stage_ranges": [
      { "start_stage_id": 0, "end_stage_id": null, "model": "constant_productivity",
        "productivity_mw_per_m3s": 2.0 } ] }
  ]
}"#;

    /// Builds the fixture deck in a fresh `TempDir`: two `ConstantProductivity`
    /// hydros on one bus, one carrying VHA geometry so its integrated grid
    /// genuinely differs from its reference-point grid.
    fn build_fixture() -> tempfile::TempDir {
        let tmp = tempfile::tempdir().expect("tempdir must succeed");
        let root = tmp.path();
        std::fs::create_dir_all(root.join("system")).expect("create system dir");
        std::fs::create_dir_all(root.join("scenarios")).expect("create scenarios dir");

        std::fs::write(root.join("config.json"), CONFIG_JSON).expect("write config.json");
        std::fs::write(root.join("penalties.json"), PENALTIES_JSON).expect("write penalties.json");
        std::fs::write(root.join("stages.json"), STAGES_JSON).expect("write stages.json");
        std::fs::write(
            root.join("initial_conditions.json"),
            INITIAL_CONDITIONS_JSON,
        )
        .expect("write initial_conditions.json");
        std::fs::write(root.join("system/buses.json"), BUSES_JSON).expect("write buses.json");
        std::fs::write(root.join("system/lines.json"), LINES_JSON).expect("write lines.json");
        std::fs::write(root.join("system/thermals.json"), THERMALS_JSON)
            .expect("write thermals.json");
        std::fs::write(root.join("system/hydros.json"), HYDROS_JSON).expect("write hydros.json");
        std::fs::write(
            root.join("system/hydro_production_models.json"),
            PRODUCTION_MODELS_JSON,
        )
        .expect("write hydro_production_models.json");

        write_hydro_geometry(
            &root.join("system/hydro_geometry.parquet"),
            &[
                (0, 256.0, 300.0, 1.0),
                (0, 768.0, 340.0, 1.0),
                (0, 1280.0, 348.0, 1.0),
            ],
        );

        write_seasonal_stats(
            &root.join("scenarios/inflow_seasonal_stats.parquet"),
            "hydro_id",
            "mean_m3s",
            "std_m3s",
            &[
                (0, 0, 30.0, 0.0),
                (0, 1, 20.0, 0.0),
                (1, 0, 15.0, 0.0),
                (1, 1, 10.0, 0.0),
            ],
        );
        write_seasonal_stats(
            &root.join("scenarios/load_seasonal_stats.parquet"),
            "bus_id",
            "mean_mw",
            "std_mw",
            &[(0, 0, 40.0, 0.0), (0, 1, 35.0, 0.0)],
        );

        tmp
    }

    /// Train + one-scenario-simulate `dir` and return the drained per-scenario
    /// results — the same `build_setup_for_case`/`run_simulation` harness the
    /// sibling permutation probe (`nonzero_stage_fpha_override_regression`) uses.
    fn train_and_simulate(dir: &Path) -> Vec<SimulationScenarioResult> {
        let config_path = dir.join("config.json");
        let config = novomodelo_io::parse_config(&config_path).expect("config must parse");
        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(dir).expect("load_case must succeed");

        let pr = prepare_stochastic(
            system,
            dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = pr.system;
        let stochastic = pr.stochastic;

        let hydro_models =
            prepare_hydro_models(&system, dir, false).expect("prepare_hydro_models must succeed");

        let mut config_with_sim = config.clone();
        config_with_sim.simulation.enabled = true;
        config_with_sim.simulation.selection =
            Some(SimulationSelection::Sampled { num_scenarios: 1 });

        let mut setup =
            build_setup_for_case(dir, &config_with_sim, &system, stochastic, hydro_models);
        run_simulation(&mut setup, 1)
    }

    /// Flattens every scenario's per-block hydro rows into one canonically
    /// ordered list.
    fn sorted_hydro_rows(results: &[SimulationScenarioResult]) -> Vec<SimulationHydroResult> {
        let mut rows: Vec<SimulationHydroResult> = results
            .iter()
            .flat_map(|s| &s.stages)
            .flat_map(|stage| all_hydro_block_rows(&stage.hydros).cloned())
            .collect();
        rows.sort_by_key(|h| (h.stage_id, h.block_id, h.hydro_id));
        rows
    }

    /// Asserts `to_bits()` equality of the six parity-hash-excluded columns at
    /// every `(hydro_id, stage_id)` key, between two comparably ordered runs.
    fn assert_six_columns_bit_identical(
        label: &str,
        base: &[SimulationScenarioResult],
        other: &[SimulationScenarioResult],
    ) {
        let (base_rows, other_rows) = (sorted_hydro_rows(base), sorted_hydro_rows(other));
        assert_eq!(
            base_rows.len(),
            other_rows.len(),
            "{label}: row count differs"
        );
        for (b, o) in base_rows.iter().zip(&other_rows) {
            assert_eq!(
                (b.hydro_id, b.stage_id, b.block_id),
                (o.hydro_id, o.stage_id, o.block_id),
                "{label}: row key mismatch"
            );
        }
        let base_stages: Vec<_> = base.iter().flat_map(|s| &s.stages).collect();
        let other_stages: Vec<_> = other.iter().flat_map(|s| &s.stages).collect();
        assert_eq!(
            base_stages.len(),
            other_stages.len(),
            "{label}: stage count differs"
        );
        for (base_stage, other_stage) in base_stages.into_iter().zip(other_stages) {
            let mut hydro_ids: Vec<i32> = all_hydro_block_rows(&base_stage.hydros)
                .map(|h| h.hydro_id)
                .collect();
            hydro_ids.dedup();
            for hydro_id in hydro_ids {
                let key = format!("hydro {hydro_id} stage {}", base_stage.stage_id);
                assert_eq!(
                    hydro_stage_value(&base_stage.hydros, hydro_id, |h| h
                        .integrated_equivalent_productivity_mw_per_m3s)
                    .to_bits(),
                    hydro_stage_value(&other_stage.hydros, hydro_id, |h| h
                        .integrated_equivalent_productivity_mw_per_m3s)
                    .to_bits(),
                    "{label}: integrated_equivalent_productivity_mw_per_m3s differs at {key}"
                );
                assert_eq!(
                    hydro_stage_value(&base_stage.hydros, hydro_id, |h| h
                        .integrated_accumulated_productivity_mw_per_m3s)
                    .to_bits(),
                    hydro_stage_value(&other_stage.hydros, hydro_id, |h| h
                        .integrated_accumulated_productivity_mw_per_m3s)
                    .to_bits(),
                    "{label}: integrated_accumulated_productivity_mw_per_m3s differs at {key}"
                );
                assert_eq!(
                    hydro_stage_value(&base_stage.hydros, hydro_id, |h| h.stored_energy_initial_mw)
                        .to_bits(),
                    hydro_stage_value(&other_stage.hydros, hydro_id, |h| h
                        .stored_energy_initial_mw)
                    .to_bits(),
                    "{label}: stored_energy_initial_mw differs at {key}"
                );
                assert_eq!(
                    hydro_stage_value(&base_stage.hydros, hydro_id, |h| h.stored_energy_final_mw)
                        .to_bits(),
                    hydro_stage_value(&other_stage.hydros, hydro_id, |h| h.stored_energy_final_mw)
                        .to_bits(),
                    "{label}: stored_energy_final_mw differs at {key}"
                );
                assert_eq!(
                    hydro_stage_value(&base_stage.hydros, hydro_id, |h| h
                        .stored_energy_initial_mwh)
                    .to_bits(),
                    hydro_stage_value(&other_stage.hydros, hydro_id, |h| h
                        .stored_energy_initial_mwh)
                    .to_bits(),
                    "{label}: stored_energy_initial_mwh differs at {key}"
                );
                assert_eq!(
                    hydro_stage_value(&base_stage.hydros, hydro_id, |h| h.stored_energy_final_mwh)
                        .to_bits(),
                    hydro_stage_value(&other_stage.hydros, hydro_id, |h| h.stored_energy_final_mwh)
                        .to_bits(),
                    "{label}: stored_energy_final_mwh differs at {key}"
                );
            }
        }
    }

    /// Permuting hydro (and every other whitelisted registry's) declaration
    /// order must not change the six parity-hash-excluded columns.
    #[test]
    fn declaration_order_is_invariant() {
        let base_dir = build_fixture();
        let permuted_dir = permute_case(base_dir.path(), PERMUTATION_SEED);

        let base_results = train_and_simulate(base_dir.path());
        let permuted_results = train_and_simulate(permuted_dir.path());

        assert_six_columns_bit_identical(
            "declaration-order permutation",
            &base_results,
            &permuted_results,
        );

        let stage0 = &base_results[0].stages[0];
        assert_ne!(
            hydro_stage_value(&stage0.hydros, 0, |h| {
                h.integrated_equivalent_productivity_mw_per_m3s
            })
            .to_bits(),
            hydro_stage_value(&stage0.hydros, 0, |h| h.equivalent_productivity_mw_per_m3s)
                .to_bits(),
            "fixture must exercise the integrated grid: hydro 0's integrated \
             productivity must differ from its reference-point productivity"
        );
    }

    /// Two fresh training + simulation runs over the SAME (unpermuted) deck must
    /// produce `to_bits()`-identical values for the six columns — the
    /// `clp_determinism.rs` fresh-instance idiom applied to the output layer.
    #[test]
    fn run_to_run_is_reproducible() {
        let dir = build_fixture();
        let run_a = train_and_simulate(dir.path());
        let run_b = train_and_simulate(dir.path());

        assert_six_columns_bit_identical("run-to-run reproducibility", &run_a, &run_b);
    }
}

/// D59: a useful-volume floor on H0 whose coefficient is the sum of two scalar
/// parameters, softened by a `per_unit` slack, with no inflow and a 100 MW load.
mod parameter_sum_useful_volume_floor {
    use super::common::row_layout::{
        held, hydro_block_rows, hydro_stage_value, thermal_block_rows,
    };
    use std::path::Path;

    use novomodelo_io::{GenericConstraintEcho, GenericConstraintEchoKey};
    use novomodelo_sddp::build_generic_constraint_echo;
    use novomodelo_sddp::test_support::assert_all_templates_byte_identical;

    use crate::common::fresh_system_and_setup_with;

    use super::{assert_cost, copy_case_dir, run_with_simulation};

    const CASE_DIR: &str = "../../examples/deterministic/d59-parameter-sum-useful-volume-floor";

    const HOURS: f64 = 250.0;
    const TAU: f64 = HOURS * 3600.0 / 1e6;
    const V_LO: f64 = 100.0;
    const V_INIT: f64 = 245.0;
    const RHS: f64 = 200.0;
    const WEIGHT_A: f64 = 0.5;
    const WEIGHT_B: f64 = 1.5;
    const PENALTY: f64 = 10_000.0;
    const THERMAL_COST: f64 = 100.0;
    const LOAD_MW: f64 = 100.0;

    /// derived: the row coefficient is the parameter sum `a + b = 0.5 + 1.5 = 2`.
    const D59_COEFFICIENT: f64 = WEIGHT_A + WEIGHT_B;
    /// derived: `coef · (V − V_lo) ≥ RHS` folds to `coef · V ≥ RHS + coef · V_lo`,
    /// `200 + 2 · 100 = 400`.
    const D59_BOUND_LOWER: f64 = RHS + D59_COEFFICIENT * V_LO;
    /// derived: the floor on storage, `V ≥ (RHS + coef · V_lo) / coef = 200` hm³.
    const D59_FLOOR_HM3: f64 = D59_BOUND_LOWER / D59_COEFFICIENT;
    /// derived: a m³/s turbined over a stage displaces `H · c_th = 25,000` of
    /// thermal, while under `per_unit` the same m³/s below the floor costs
    /// `coef · τ · penalty = 2 · 0.9 · 10,000 = 18,000` at every stage it stays
    /// short. The last stage violates (`18,000 < 25,000`) and H0 serves the whole
    /// load; a stage-0 shortfall also lowers the last stage's end storage, so it
    /// costs `36,000 > 25,000` and H0 stops at the floor, `(245 − 200) / 0.9 = 50`.
    const D59_TURBINED_M3S: [f64; 2] = [(V_INIT - D59_FLOOR_HM3) / TAU, LOAD_MW];
    /// derived: `V_t = V_{t−1} − τ · q_t` from `V_init`, with no inflow.
    const D59_STORAGE_FINAL_HM3: [f64; 2] = [
        V_INIT - TAU * D59_TURBINED_M3S[0],
        V_INIT - TAU * D59_TURBINED_M3S[0] - TAU * D59_TURBINED_M3S[1],
    ];
    /// derived: T0 covers the load H0 does not, `L − ρ · q_t` with `ρ = 1`.
    const D59_THERMAL_MW: [f64; 2] = [LOAD_MW - D59_TURBINED_M3S[0], LOAD_MW - D59_TURBINED_M3S[1]];
    /// derived: the floor shortfall `RHS + coef · V_lo − coef · V_t`, zero at the floor.
    const D59_SLACK: [f64; 2] = [
        D59_BOUND_LOWER - D59_COEFFICIENT * D59_STORAGE_FINAL_HM3[0],
        D59_BOUND_LOWER - D59_COEFFICIENT * D59_STORAGE_FINAL_HM3[1],
    ];
    /// derived: `Σ_t (H · c_th · g_t + penalty · s_t)`, the `per_unit` slack
    /// carrying no stage hours: `1,250,000 + 1,800,000 = 3,050,000`.
    const D59_TOTAL_COST: f64 = HOURS * THERMAL_COST * D59_THERMAL_MW[0]
        + PENALTY * D59_SLACK[0]
        + HOURS * THERMAL_COST * D59_THERMAL_MW[1]
        + PENALTY * D59_SLACK[1];

    fn case_dir() -> &'static Path {
        Path::new(CASE_DIR)
    }

    fn build_echo(case_dir: &Path) -> GenericConstraintEcho {
        let (system, setup) = fresh_system_and_setup_with(case_dir, |_| {});
        build_generic_constraint_echo(&setup, &system).expect("echo must build")
    }

    fn assert_floor_echo(echo: &GenericConstraintEcho, label: &str) {
        assert_eq!(echo.rows.len(), 2, "{label}: one echo row per stage");
        assert_eq!(echo.terms.len(), 2, "{label}: one echo term per stage");
        assert!(echo.data_reads.is_empty(), "{label}: no data read");
        for (stage, (row, term)) in echo.rows.iter().zip(&echo.terms).enumerate() {
            let key = GenericConstraintEchoKey {
                stage_id: i32::try_from(stage).expect("stage index fits i32"),
                block_id: None,
                constraint_id: 1,
            };
            assert_eq!(row.key, key, "{label} stage {stage}: row key");
            assert_eq!(term.key, key, "{label} stage {stage}: term key");
            assert_eq!(term.term_index, 0, "{label} stage {stage}: term index");
            assert_eq!(
                term.variable_kind, "hydro_useful_volume_final",
                "{label} stage {stage}: variable kind"
            );
            assert_eq!(
                term.coefficient.to_bits(),
                D59_COEFFICIENT.to_bits(),
                "{label} stage {stage}: coefficient"
            );
            assert_eq!(
                row.bound_lower.map(f64::to_bits),
                Some(D59_BOUND_LOWER.to_bits()),
                "{label} stage {stage}: bound_lower"
            );
            assert_eq!(row.bound_upper, None, "{label} stage {stage}: bound_upper");
            assert_eq!(
                row.derived_shape, "floor",
                "{label} stage {stage}: derived shape"
            );
            assert_eq!(
                row.slack.map(|slack| slack.penalty_basis),
                Some(novomodelo_core::PenaltyBasis::PerUnit),
                "{label} stage {stage}: slack penalty basis"
            );
        }
    }

    /// Materializes the deck with the parameter sum declared once as an
    /// expression parameter and the constraint reading it.
    fn expression_parameter_twin(case_dir: &Path) -> tempfile::TempDir {
        let twin = copy_case_dir(case_dir);

        let parameters_path = twin.path().join("constraints/generic_parameters.json");
        let mut parameters: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&parameters_path).expect("read generic_parameters.json"),
        )
        .expect("generic_parameters.json is JSON");
        parameters["scalar_parameters"]
            .as_array_mut()
            .expect("generic_parameters.json has a scalar_parameters array")
            .push(serde_json::json!({
                "id": 3,
                "name": "weight_sum",
                "kind": "expression",
                "expression": "@weight_a + @weight_b"
            }));
        std::fs::write(
            &parameters_path,
            serde_json::to_string_pretty(&parameters).expect("serialize generic_parameters.json"),
        )
        .expect("write generic_parameters.json");

        let constraints_path = twin.path().join("constraints/generic_constraints.json");
        let mut constraints: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&constraints_path).expect("read generic_constraints.json"),
        )
        .expect("generic_constraints.json is JSON");
        constraints["constraints"][0]["expression"] =
            serde_json::Value::from("@weight_sum * hydro_useful_volume_final(0) >= 200");
        std::fs::write(
            &constraints_path,
            serde_json::to_string_pretty(&constraints).expect("serialize generic_constraints.json"),
        )
        .expect("write generic_constraints.json");

        twin
    }

    /// Trains and simulates D59 against its closed form: H0 stops at the floor at
    /// stage 0 and violates it at the last stage, where a `per_unit` shortfall is
    /// cheaper than thermal. The echo carries the parameter sum and the folded bound.
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn d59_parameter_sum_floor_matches_closed_form() {
        let case_dir = case_dir();
        let (result, scenario_results, summary) = run_with_simulation(case_dir);

        assert_cost(
            result.final_lb,
            D59_TOTAL_COST,
            1e-6 * D59_TOTAL_COST,
            "D59",
        );
        assert_cost(
            summary.mean_cost,
            D59_TOTAL_COST,
            1e-6 * D59_TOTAL_COST,
            "D59-sim",
        );

        assert_eq!(
            scenario_results.len(),
            1,
            "D59: simulation must produce exactly 1 scenario"
        );
        let stages = &scenario_results[0].stages;
        assert_eq!(stages.len(), 2, "D59: expected 2 stages");
        for (stage, stage_result) in stages.iter().enumerate() {
            let hydro = {
                let rows: Vec<_> = hydro_block_rows(&stage_result.hydros, 0).collect();
                assert_eq!(rows.len(), 1, "D59 stage {stage}: one H0 row");
                rows[0]
            };
            let storage_final_hm3 =
                hydro_stage_value(&stage_result.hydros, 0, |h| h.storage_final_hm3);
            assert!(
                (storage_final_hm3 - D59_STORAGE_FINAL_HM3[stage]).abs() < 1e-6,
                "D59 stage {stage}: storage_final_hm3 expected {}, got {storage_final_hm3}",
                D59_STORAGE_FINAL_HM3[stage]
            );
            let turbined_m3s = held(hydro.turbined_m3s);
            assert!(
                (turbined_m3s - D59_TURBINED_M3S[stage]).abs() < 1e-6,
                "D59 stage {stage}: turbined_m3s expected {}, got {turbined_m3s}",
                D59_TURBINED_M3S[stage]
            );

            let thermal = {
                let rows: Vec<_> = thermal_block_rows(&stage_result.thermals, 0).collect();
                assert_eq!(rows.len(), 1, "D59 stage {stage}: one T0 row");
                rows[0]
            };
            let generation_mw = held(thermal.generation_mw);
            assert!(
                (generation_mw - D59_THERMAL_MW[stage]).abs() < 1e-6,
                "D59 stage {stage}: T0 generation_mw expected {}, got {generation_mw}",
                D59_THERMAL_MW[stage]
            );

            assert_eq!(
                stage_result.generic_violations.len(),
                1,
                "D59 stage {stage}: exactly one generic violation record"
            );
            let violation = &stage_result.generic_violations[0];
            assert_eq!(
                violation.constraint_id, 1,
                "D59 stage {stage}: violation constraint id"
            );
            assert_eq!(
                violation.block_id, None,
                "D59 stage {stage}: violation block id"
            );
            assert!(
                (violation.slack_value - D59_SLACK[stage]).abs() < 1e-6,
                "D59 stage {stage}: slack_value expected {}, got {}",
                D59_SLACK[stage],
                violation.slack_value
            );
            assert!(
                (violation.slack_cost - PENALTY * violation.slack_value).abs()
                    <= 1e-6 * PENALTY * D59_SLACK[stage].max(1.0),
                "D59 stage {stage}: slack_cost expected {}, got {}",
                PENALTY * violation.slack_value,
                violation.slack_cost
            );
        }

        assert_floor_echo(&build_echo(case_dir), "D59 echo");
    }

    /// Declaring the parameter sum as an expression parameter builds the same
    /// stage templates, bit for bit, and the same echo as the inline sum.
    #[test]
    fn d59_expression_parameter_twin_matches_inline_sum() {
        let case_dir = case_dir();
        let twin = expression_parameter_twin(case_dir);

        let (inline_system, inline) = fresh_system_and_setup_with(case_dir, |_| {});
        let (twin_system, twin_setup) = fresh_system_and_setup_with(twin.path(), |_| {});
        let inline_echo =
            build_generic_constraint_echo(&inline, &inline_system).expect("echo must build");
        let twin_echo =
            build_generic_constraint_echo(&twin_setup, &twin_system).expect("echo must build");
        assert_floor_echo(&inline_echo, "D59 inline echo");
        assert_floor_echo(&twin_echo, "D59 twin echo");

        assert_all_templates_byte_identical(
            &inline.inputs.stage_data.stage_templates.templates,
            &twin_setup.inputs.stage_data.stage_templates.templates,
            "d59 expression-parameter twin",
        );

        assert_eq!(
            format!("{inline_echo:?}"),
            format!("{twin_echo:?}"),
            "D59: the twin's echo must match the inline sum's"
        );
    }

    /// The expression-parameter twin trains to the inline deck's lower bound,
    /// bit for bit.
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn d59_expression_parameter_twin_trains_to_the_same_bound() {
        let case_dir = case_dir();
        let twin = expression_parameter_twin(case_dir);

        let (inline, _, _) = run_with_simulation(case_dir);
        let (twin_result, _, _) = run_with_simulation(twin.path());

        assert_eq!(
            inline.final_lb.to_bits(),
            twin_result.final_lb.to_bits(),
            "D59: the twin's final lower bound must match the inline sum's bit for bit"
        );
    }
}

mod d58_stored_energy_bound_composition {
    use super::common::row_layout::{hydro_block_rows, hydro_stage_value};
    use std::path::Path;

    use novomodelo_sddp::build_generic_constraint_echo;

    use crate::common::fresh_system_and_setup_with;

    use super::run_with_simulation;

    const CASE_DIR: &str = "../../examples/deterministic/d58-stored-energy-coefficient";
    const CONSTRAINT_ID: i32 = 1;

    const HOURS_PER_HM3_AT_ONE_M3S: f64 = 1e6 / 3600.0;
    const LOSS_FACTOR: f64 = 0.03;
    const SPECIFIC_PRODUCTIVITY: [f64; 2] = [0.0085, 0.009];
    const TAILRACE_M: [f64; 2] = [300.0, 280.0];
    const FOREBAY_HEIGHTS_M: [[f64; 5]; 2] = [
        [350.0, 370.0, 385.0, 395.0, 400.0],
        [280.0, 295.0, 310.0, 320.0, 330.0],
    ];
    const MIN_STORAGE_HM3: [f64; 2] = [0.0, 0.0];
    const MAX_STORAGE_HM3: [f64; 2] = [200.0, 150.0];
    const PCT_VMINOP: [f64; 2] = [0.25, 0.30];
    const PARQUET_BASE: f64 = 0.0;
    const PENALTY: f64 = 5000.0;

    /// derived: the trapezoid mean head over four equal volume steps,
    /// `(h_0/2 + h_1 + h_2 + h_3 + h_4/2) / 4`: 381.25 m for H0, 307.5 m for H1.
    const MEAN_HEAD_M: [f64; 2] = [
        (FOREBAY_HEIGHTS_M[0][0] / 2.0
            + FOREBAY_HEIGHTS_M[0][1]
            + FOREBAY_HEIGHTS_M[0][2]
            + FOREBAY_HEIGHTS_M[0][3]
            + FOREBAY_HEIGHTS_M[0][4] / 2.0)
            / 4.0,
        (FOREBAY_HEIGHTS_M[1][0] / 2.0
            + FOREBAY_HEIGHTS_M[1][1]
            + FOREBAY_HEIGHTS_M[1][2]
            + FOREBAY_HEIGHTS_M[1][3]
            + FOREBAY_HEIGHTS_M[1][4] / 2.0)
            / 4.0,
    ];
    /// derived: the integrated productivity in MWh per hm³,
    /// `ρ_h = ρ_esp,h · (h̄_h − h_tail,h) · (1 − loss) · 10⁶ / 3600`.
    const RHO_MWH_PER_HM3: [f64; 2] = [
        SPECIFIC_PRODUCTIVITY[0]
            * (MEAN_HEAD_M[0] - TAILRACE_M[0])
            * (1.0 - LOSS_FACTOR)
            * HOURS_PER_HM3_AT_ONE_M3S,
        SPECIFIC_PRODUCTIVITY[1]
            * (MEAN_HEAD_M[1] - TAILRACE_M[1])
            * (1.0 - LOSS_FACTOR)
            * HOURS_PER_HM3_AT_ONE_M3S,
    ];

    /// derived: `bound_t = base_t + pct_t · Σ_h V̄_h · ρ_h + Σ_h ρ_h · V_lo,h`, with
    /// the deck's Parquet base `0.0` and `V_lo,h = 0.0`; `stage_idx` is the study
    /// index, equal to the `pct_vminop` stage id here.
    fn derived_bound(stage_idx: usize) -> f64 {
        PARQUET_BASE
            + PCT_VMINOP[stage_idx]
                * (MAX_STORAGE_HM3[0] * RHO_MWH_PER_HM3[0]
                    + MAX_STORAGE_HM3[1] * RHO_MWH_PER_HM3[1])
            + (RHO_MWH_PER_HM3[0] * MIN_STORAGE_HM3[0] + RHO_MWH_PER_HM3[1] * MIN_STORAGE_HM3[1])
    }

    fn close(value: f64, expected: f64) -> bool {
        (value - expected).abs() <= 1e-12 * expected.abs()
    }

    /// The stored-energy floor's row bound is the Parquet base plus the
    /// remainder program read at the row's own stage plus the useful-volume
    /// shift, in the row entry, the unscaled template row and the echo alike.
    #[test]
    fn d58_bound_composition_matches_the_derived_fold() {
        let case_dir = Path::new(CASE_DIR);
        let (system, setup) = fresh_system_and_setup_with(case_dir, |_| {});
        let stage_templates = &setup.inputs.stage_data.stage_templates;
        let echo = build_generic_constraint_echo(&setup, &system).expect("echo must build");

        let mut entry_bounds = [0.0; 2];
        for (stage_idx, entry_bound) in entry_bounds.iter_mut().enumerate() {
            let expected = derived_bound(stage_idx);

            let entries = &stage_templates.generic_constraint_row_entries[stage_idx];
            assert_eq!(
                entries.len(),
                1,
                "D58 stage {stage_idx}: generic row entry count"
            );
            let entry = &entries[0];
            assert_eq!(
                entry.entity_id, CONSTRAINT_ID,
                "D58 stage {stage_idx}: row entry constraint id"
            );
            assert!(
                entry.is_stage_level,
                "D58 stage {stage_idx}: row entry must be stage-level"
            );
            let lower = entry
                .bound_lower
                .expect("D58: the row entry carries a lower bound");
            assert!(
                close(lower, expected),
                "D58 stage {stage_idx}: row entry bound_lower expected {expected}, got {lower}"
            );
            assert_eq!(
                entry.bound_upper, None,
                "D58 stage {stage_idx}: row entry bound_upper"
            );
            *entry_bound = lower;

            let template = &stage_templates.templates[stage_idx];
            let row = template.num_rows - entries.len();
            let row_scale = template.row_scale.get(row).copied().unwrap_or(1.0);
            let row_lower = template.row_lower[row] / row_scale;
            assert!(
                close(row_lower, expected),
                "D58 stage {stage_idx}: unscaled template row_lower expected {expected}, got {row_lower}"
            );

            let stage_id = i32::try_from(stage_idx).expect("stage index fits i32");
            let at = |key: &novomodelo_io::GenericConstraintEchoKey| {
                key.constraint_id == CONSTRAINT_ID && key.stage_id == stage_id
            };
            let rows: Vec<_> = echo.rows.iter().filter(|r| at(&r.key)).collect();
            assert_eq!(rows.len(), 1, "D58 stage {stage_idx}: echo row count");
            let echo_lower = rows[0]
                .bound_lower
                .expect("D58: echo row carries a lower bound");
            assert!(
                close(echo_lower, expected),
                "D58 stage {stage_idx}: echo bound_lower expected {expected}, got {echo_lower}"
            );
            let terms: Vec<_> = echo.terms.iter().filter(|t| at(&t.key)).collect();
            assert_eq!(terms.len(), 2, "D58 stage {stage_idx}: echo term count");
            for (index, term) in terms.iter().enumerate() {
                assert_eq!(
                    term.term_index,
                    i32::try_from(index).expect("term index fits i32"),
                    "D58 stage {stage_idx}: echo term index"
                );
                assert!(
                    close(term.coefficient, RHO_MWH_PER_HM3[index]),
                    "D58 stage {stage_idx} term {index}: echo coefficient expected {}, got {}",
                    RHO_MWH_PER_HM3[index],
                    term.coefficient
                );
            }
        }

        assert!(
            entry_bounds[0] != entry_bounds[1],
            "D58: the two stages' bounds must differ, got {} at both",
            entry_bounds[0]
        );
        let ratio = entry_bounds[1] / entry_bounds[0];
        let expected_ratio = PCT_VMINOP[1] / PCT_VMINOP[0];
        assert!(
            close(ratio, expected_ratio),
            "D58: stage 1 to stage 0 bound ratio expected {expected_ratio}, got {ratio}"
        );
    }

    /// The solved run brackets its bounds, and at every stage the floor holds
    /// against the derived bound once its slack is counted, with the slack
    /// priced at the `per_unit` penalty.
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn d58_generic_rows_hold_or_price_their_slack() {
        let case_dir = Path::new(CASE_DIR);
        let (result, scenarios, _) = run_with_simulation(case_dir);

        assert!(
            result.final_lb.is_finite(),
            "D58: final_lb must be finite, got {}",
            result.final_lb
        );
        assert!(
            result.final_lb <= result.final_ub + 1e-6 * result.final_ub.abs().max(1.0),
            "D58: final_lb {} exceeds final_ub {}",
            result.final_lb,
            result.final_ub
        );

        assert_eq!(scenarios.len(), 1, "D58: simulated scenario count");
        let stages = &scenarios[0].stages;
        assert_eq!(stages.len(), 2, "D58: simulated stage count");
        for (stage_idx, stage) in stages.iter().enumerate() {
            assert_eq!(
                stage.generic_violations.len(),
                1,
                "D58 stage {stage_idx}: generic violation record count"
            );
            let violation = &stage.generic_violations[0];
            assert_eq!(
                violation.constraint_id, CONSTRAINT_ID,
                "D58 stage {stage_idx}: violation constraint id"
            );
            assert_eq!(
                violation.block_id, None,
                "D58 stage {stage_idx}: violation block id"
            );
            assert!(
                violation.slack_value >= -1e-9,
                "D58 stage {stage_idx}: slack_value must be non-negative, got {}",
                violation.slack_value
            );
            assert!(
                (violation.slack_cost - PENALTY * violation.slack_value).abs() <= 1e-6,
                "D58 stage {stage_idx}: slack_cost expected {}, got {}",
                PENALTY * violation.slack_value,
                violation.slack_cost
            );

            let mut stored_energy = 0.0;
            for (hydro, (&rho, &v_lo)) in RHO_MWH_PER_HM3.iter().zip(&MIN_STORAGE_HM3).enumerate() {
                let hydro_id = i32::try_from(hydro).expect("hydro index fits i32");
                assert_eq!(
                    hydro_block_rows(&stage.hydros, hydro_id).count(),
                    1,
                    "D58 stage {stage_idx}: hydro {hydro_id} row count"
                );
                stored_energy += rho
                    * (hydro_stage_value(&stage.hydros, hydro_id, |h| h.storage_final_hm3) - v_lo);
            }
            let bound = derived_bound(stage_idx);
            let lhs = stored_energy + violation.slack_value;
            assert!(
                lhs >= bound - 1e-6 * bound,
                "D58 stage {stage_idx}: stored energy plus slack {lhs} below the derived bound {bound}"
            );
        }
    }
}

mod stage_outflow_volume_cap {
    use super::common::row_layout::{held, hydro_block_rows, hydro_stage_value};
    use std::path::Path;

    use novomodelo_io::{GenericConstraintEcho, GenericConstraintEchoKey};
    use novomodelo_sddp::build_generic_constraint_echo;
    use novomodelo_sddp::test_support::assert_all_templates_byte_identical;

    use crate::common::fresh_system_and_setup_with;
    use crate::common::parquet_fixtures::write_generic_constraint_bounds;

    use super::{assert_cost, copy_case_dir, edit_json, run_with_simulation};

    const CASE_DIR: &str = "../../examples/deterministic/d60-stage-outflow-volume-cap";

    const HOURS: [f64; 2] = [100.0, 300.0];
    const TAU: [f64; 2] = [
        HOURS[0] * (3_600.0 / 1_000_000.0),
        HOURS[1] * (3_600.0 / 1_000_000.0),
    ];
    const LOAD_MW: f64 = 125.0;
    const LOAD_FACTOR: [f64; 2] = [1.2, 0.8];
    const Q_MAX: f64 = 40.0;
    const CHEAP_COST: f64 = 10.0;
    const CHEAP_MAX_MW: f64 = 100.0;
    const SUB_COST: f64 = 300.0;
    const PENALTY: f64 = 10_000.0;
    const SPILL_COST: f64 = 0.01;
    const V_INIT: f64 = 900.0;
    const EQUALITY_HM3: f64 = 36.0;
    const CEILING_HM3: f64 = 10.8;
    const FLOOR_HM3: f64 = 64.8;
    const EQUAL_HOURS: f64 = 200.0;
    const TAU_EQUAL: f64 = EQUAL_HOURS * (3_600.0 / 1_000_000.0);
    const TWIN_RATE_M3S: f64 = 25.0;

    /// derived: a PEAK hm³ displaces `SUB_COST · HOURS[0] / TAU[0]` $ of T-SUB and an OFFPEAK hm³ `CHEAP_COST · HOURS[1] / TAU[1]` $ of T-CHEAP, so PEAK runs at `Q_MAX` and stage 0 gives OFFPEAK `(EQUALITY_HM3 − TAU[0] · Q_MAX) / TAU[1]`, stage 1 releases only PEAK, and stages 2 and 3 run both blocks at `Q_MAX`; water never binds.
    const D60_TURBINED_M3S: [[f64; 2]; 4] = [
        [Q_MAX, (EQUALITY_HM3 - TAU[0] * Q_MAX) / TAU[1]],
        [Q_MAX, 0.0],
        [Q_MAX, Q_MAX],
        [Q_MAX, Q_MAX],
    ];
    /// derived: stage 1's PEAK release `TAU[0] · Q_MAX` exceeds `CEILING_HM3` by the slack, since a PEAK hm³ is worth more than `PENALTY`; stages 0 and 2 meet their bound.
    const D60_SLACK_HM3: [f64; 3] = [0.0, TAU[0] * Q_MAX - CEILING_HM3, 0.0];
    /// derived: stage 2's `FLOOR_HM3` exceeds the `(TAU[0] + TAU[1]) · Q_MAX` both blocks turbine, and spilling the gap costs `SPILL_COST · 10⁶ / 3600` per hm³ against `PENALTY` per hm³ of slack.
    const D60_SPILL_HM3: f64 = FLOOR_HM3 - (TAU[0] + TAU[1]) * Q_MAX;

    /// derived: `Σ_k hours[k] · (CHEAP_COST · min(L_k − q_k, CHEAP_MAX_MW) + SUB_COST · max(L_k − q_k − CHEAP_MAX_MW, 0))` with `L_k = LOAD_MW · LOAD_FACTOR[k]`.
    const fn thermal_cost(hours: [f64; 2], turbined_m3s: [f64; 2]) -> f64 {
        let mut cost = 0.0;
        let mut block = 0;
        while block < 2 {
            let net_mw = LOAD_MW * LOAD_FACTOR[block] - turbined_m3s[block];
            cost += hours[block]
                * (CHEAP_COST * net_mw.min(CHEAP_MAX_MW)
                    + SUB_COST * (net_mw - CHEAP_MAX_MW).max(0.0));
            block += 1;
        }
        cost
    }

    /// derived: `thermal_cost(HOURS, q)` at each stage's closed-form dispatch.
    const D60_THERMAL_COST: [f64; 4] = [
        thermal_cost(HOURS, D60_TURBINED_M3S[0]),
        thermal_cost(HOURS, D60_TURBINED_M3S[1]),
        thermal_cost(HOURS, D60_TURBINED_M3S[2]),
        thermal_cost(HOURS, D60_TURBINED_M3S[3]),
    ];
    /// derived: `PENALTY · slack`, a `per_unit` price carrying no stage hours; stage 3 has no bounds row.
    const D60_VIOLATION_COST: [f64; 4] = [
        PENALTY * D60_SLACK_HM3[0],
        PENALTY * D60_SLACK_HM3[1],
        PENALTY * D60_SLACK_HM3[2],
        0.0,
    ];
    /// derived: `SPILL_COST · spill · 10⁶ / 3600`, block-independent, at stage 2 only.
    const D60_SPILLAGE_COST: [f64; 4] = [
        0.0,
        0.0,
        SPILL_COST * D60_SPILL_HM3 * (1_000_000.0 / 3_600.0),
        0.0,
    ];
    /// derived: thermal plus violation plus spillage cost per stage.
    const D60_IMMEDIATE_COST: [f64; 4] = [
        D60_THERMAL_COST[0] + D60_VIOLATION_COST[0] + D60_SPILLAGE_COST[0],
        D60_THERMAL_COST[1] + D60_VIOLATION_COST[1] + D60_SPILLAGE_COST[1],
        D60_THERMAL_COST[2] + D60_VIOLATION_COST[2] + D60_SPILLAGE_COST[2],
        D60_THERMAL_COST[3] + D60_VIOLATION_COST[3] + D60_SPILLAGE_COST[3],
    ];
    /// derived: the stages' immediate costs summed, with no discount.
    const D60_TOTAL_COST: f64 = D60_IMMEDIATE_COST[0]
        + D60_IMMEDIATE_COST[1]
        + D60_IMMEDIATE_COST[2]
        + D60_IMMEDIATE_COST[3];
    /// derived: `Σ_k TAU[k] · q_k` plus the stage-2 spill.
    const D60_OUTFLOW_VOLUME_HM3: [f64; 4] = [
        TAU[0] * D60_TURBINED_M3S[0][0] + TAU[1] * D60_TURBINED_M3S[0][1],
        TAU[0] * D60_TURBINED_M3S[1][0] + TAU[1] * D60_TURBINED_M3S[1][1],
        TAU[0] * D60_TURBINED_M3S[2][0] + TAU[1] * D60_TURBINED_M3S[2][1] + D60_SPILL_HM3,
        TAU[0] * D60_TURBINED_M3S[3][0] + TAU[1] * D60_TURBINED_M3S[3][1],
    ];
    /// derived: `V_INIT` less the stages' outflow volumes so far, with no inflow.
    const D60_STORAGE_FINAL_HM3: [f64; 4] = [
        V_INIT - D60_OUTFLOW_VOLUME_HM3[0],
        V_INIT - D60_OUTFLOW_VOLUME_HM3[0] - D60_OUTFLOW_VOLUME_HM3[1],
        V_INIT - D60_OUTFLOW_VOLUME_HM3[0] - D60_OUTFLOW_VOLUME_HM3[1] - D60_OUTFLOW_VOLUME_HM3[2],
        V_INIT
            - D60_OUTFLOW_VOLUME_HM3[0]
            - D60_OUTFLOW_VOLUME_HM3[1]
            - D60_OUTFLOW_VOLUME_HM3[2]
            - D60_OUTFLOW_VOLUME_HM3[3],
    ];

    /// derived: with `EQUAL_HOURS` blocks the stage-0 equality gives `(Q_MAX, (EQUALITY_HM3 − TAU_EQUAL · Q_MAX) / TAU_EQUAL)`.
    const D60_EQUAL_HOURS_STAGE0_TURBINED_M3S: [f64; 2] =
        [Q_MAX, (EQUALITY_HM3 - TAU_EQUAL * Q_MAX) / TAU_EQUAL];
    /// derived: `thermal_cost` of the equal-hours stage-0 dispatch, with no slack or spill at stage 0.
    const D60_EQUAL_HOURS_STAGE0_COST: f64 =
        thermal_cost([EQUAL_HOURS; 2], D60_EQUAL_HOURS_STAGE0_TURBINED_M3S);
    /// derived: the four equal-hours stage costs summed, where stage 1 adds the ceiling slack `PENALTY · (TAU_EQUAL · Q_MAX − CEILING_HM3)` to its thermal cost and stage 2 adds the spill `SPILL_COST · (FLOOR_HM3 − 2 · TAU_EQUAL · Q_MAX) · 10⁶ / 3600`.
    const D60_EQUAL_HOURS_TOTAL_COST: f64 = D60_EQUAL_HOURS_STAGE0_COST
        + thermal_cost([EQUAL_HOURS; 2], [Q_MAX, 0.0])
        + PENALTY * (TAU_EQUAL * Q_MAX - CEILING_HM3)
        + thermal_cost([EQUAL_HOURS; 2], [Q_MAX, Q_MAX])
        + SPILL_COST * (FLOOR_HM3 - 2.0 * TAU_EQUAL * Q_MAX) * (1_000_000.0 / 3_600.0)
        + thermal_cost([EQUAL_HOURS; 2], [Q_MAX, Q_MAX]);

    /// derived: `EQUALITY_HM3` spread as one uniform rate, `EQUALITY_HM3 / (TAU[0] + TAU[1])` m³/s in both blocks, the rate `TWIN_RATE_M3S` sets on the twin.
    const D60_PER_BLOCK_RATE_M3S: f64 = EQUALITY_HM3 / (TAU[0] + TAU[1]);
    /// derived: `thermal_cost` of the uniform-rate dispatch at stage 0.
    const D60_PER_BLOCK_STAGE0_COST: f64 = thermal_cost(HOURS, [D60_PER_BLOCK_RATE_M3S; 2]);
    /// derived: stage 0 plus three stages with no bounds row, each at `thermal_cost(HOURS, (Q_MAX, Q_MAX))`.
    const D60_PER_BLOCK_TOTAL_COST: f64 =
        D60_PER_BLOCK_STAGE0_COST + 3.0 * thermal_cost(HOURS, [Q_MAX, Q_MAX]);

    fn case_dir() -> &'static Path {
        Path::new(CASE_DIR)
    }

    fn build_echo(case_dir: &Path) -> GenericConstraintEcho {
        let (system, setup) = fresh_system_and_setup_with(case_dir, |_| {});
        build_generic_constraint_echo(&setup, &system).expect("echo must build")
    }

    fn cost_tolerance(expected: f64) -> f64 {
        if expected == 0.0 {
            1e-6
        } else {
            1e-6 * expected.abs()
        }
    }

    fn assert_close(actual: f64, expected: f64, label: &str) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "{label}: expected {expected}, got {actual}"
        );
    }

    fn equal_hours_twin(case_dir: &Path) -> tempfile::TempDir {
        let twin = copy_case_dir(case_dir);
        edit_json(&twin.path().join("stages.json"), |stages| {
            for stage in stages["stages"]
                .as_array_mut()
                .expect("stages.json has a stages array")
            {
                for block in stage["blocks"]
                    .as_array_mut()
                    .expect("each stage has a blocks array")
                {
                    block["hours"] = serde_json::Value::from(EQUAL_HOURS);
                }
            }
        });
        twin
    }

    fn per_block_rate_twin(case_dir: &Path) -> tempfile::TempDir {
        let twin = copy_case_dir(case_dir);
        edit_json(
            &twin.path().join("constraints/generic_constraints.json"),
            |constraints| {
                let constraint = &mut constraints["constraints"][0];
                constraint["expression"] = serde_json::Value::from("hydro_outflow(0)");
                constraint["slack"] = serde_json::json!({ "enabled": false });
            },
        );
        write_generic_constraint_bounds(
            &twin
                .path()
                .join("constraints/generic_constraint_bounds.parquet"),
            &[(1, 0, None, Some(TWIN_RATE_M3S), Some(TWIN_RATE_M3S))],
        );
        twin
    }

    fn without_bounds_file(case_dir: &Path) -> tempfile::TempDir {
        let twin = copy_case_dir(case_dir);
        std::fs::remove_file(
            twin.path()
                .join("constraints/generic_constraint_bounds.parquet"),
        )
        .expect("the d60 deck carries a bounds file to remove");
        twin
    }

    fn with_empty_bounds_file(case_dir: &Path) -> tempfile::TempDir {
        let twin = copy_case_dir(case_dir);
        write_generic_constraint_bounds(
            &twin
                .path()
                .join("constraints/generic_constraint_bounds.parquet"),
            &[],
        );
        twin
    }

    fn without_the_constraint(case_dir: &Path) -> tempfile::TempDir {
        let twin = copy_case_dir(case_dir);
        for file in [
            "constraints/generic_constraints.json",
            "constraints/generic_constraint_bounds.parquet",
        ] {
            std::fs::remove_file(twin.path().join(file))
                .expect("the d60 deck carries both constraint files");
        }
        twin
    }

    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn d60_outflow_volume_band_matches_closed_form() {
        let (result, scenario_results, summary) = run_with_simulation(case_dir());

        assert_cost(
            result.final_lb,
            D60_TOTAL_COST,
            1e-6 * D60_TOTAL_COST,
            "D60",
        );
        assert_cost(
            summary.mean_cost,
            D60_TOTAL_COST,
            1e-6 * D60_TOTAL_COST,
            "D60-sim",
        );

        assert_eq!(
            scenario_results.len(),
            1,
            "D60: simulation must produce exactly 1 scenario"
        );
        let stages = &scenario_results[0].stages;
        assert_eq!(stages.len(), 4, "D60: expected 4 stages");
        for (stage, stage_result) in stages.iter().enumerate() {
            assert_eq!(
                stage_result.costs.len(),
                1,
                "D60 stage {stage}: one stage-level cost row"
            );
            let costs = &stage_result.costs[0];
            for (name, actual, expected) in [
                (
                    "immediate_cost",
                    costs.immediate_cost,
                    D60_IMMEDIATE_COST[stage],
                ),
                ("thermal_cost", costs.thermal_cost, D60_THERMAL_COST[stage]),
                (
                    "generic_violation_cost",
                    costs.generic_violation_cost,
                    D60_VIOLATION_COST[stage],
                ),
                (
                    "spillage_cost",
                    costs.spillage_cost,
                    D60_SPILLAGE_COST[stage],
                ),
            ] {
                assert_cost(
                    actual,
                    expected,
                    cost_tolerance(expected),
                    &format!("D60 stage {stage} {name}"),
                );
            }

            let hydros: Vec<_> = hydro_block_rows(&stage_result.hydros, 0).collect();
            assert_eq!(
                hydros.iter().map(|h| h.block_id).collect::<Vec<_>>(),
                [Some(0), Some(1)],
                "D60 stage {stage}: H0 block ids"
            );
            let mut outflow_volume = 0.0;
            for (block, hydro) in hydros.iter().enumerate() {
                assert_close(
                    held(hydro.turbined_m3s),
                    D60_TURBINED_M3S[stage][block],
                    &format!("D60 stage {stage} block {block}: turbined_m3s"),
                );
                if stage != 2 {
                    assert_close(
                        held(hydro.spillage_m3s),
                        0.0,
                        &format!("D60 stage {stage} block {block}: spillage_m3s"),
                    );
                }
                outflow_volume +=
                    TAU[block] * (held(hydro.turbined_m3s) + held(hydro.spillage_m3s));
            }
            assert_close(
                outflow_volume,
                D60_OUTFLOW_VOLUME_HM3[stage],
                &format!("D60 stage {stage}: outflow volume"),
            );
            assert_close(
                hydro_stage_value(&stage_result.hydros, 0, |h| h.storage_final_hm3),
                D60_STORAGE_FINAL_HM3[stage],
                &format!("D60 stage {stage}: storage_final_hm3"),
            );

            let violations = &stage_result.generic_violations;
            if let Some(&slack) = D60_SLACK_HM3.get(stage) {
                assert_eq!(
                    violations.len(),
                    1,
                    "D60 stage {stage}: exactly one generic violation record"
                );
                let violation = &violations[0];
                assert_eq!(
                    violation.constraint_id, 1,
                    "D60 stage {stage}: violation constraint id"
                );
                assert_eq!(
                    violation.block_id, None,
                    "D60 stage {stage}: violation block id"
                );
                assert_close(
                    violation.slack_value,
                    slack,
                    &format!("D60 stage {stage}: slack_value"),
                );
                assert_cost(
                    violation.slack_cost,
                    PENALTY * violation.slack_value,
                    1e-6 * PENALTY,
                    &format!("D60 stage {stage}: slack_cost"),
                );
            } else {
                assert!(
                    violations.is_empty(),
                    "D60 stage {stage}: a stage without a bounds row has no violation record"
                );
            }
        }
    }

    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn d60_equal_hours_twin_matches_its_own_closed_form() {
        let twin = equal_hours_twin(case_dir());
        let (result, scenario_results, summary) = run_with_simulation(twin.path());

        assert_cost(
            result.final_lb,
            D60_EQUAL_HOURS_TOTAL_COST,
            1e-6 * D60_EQUAL_HOURS_TOTAL_COST,
            "D60 equal hours",
        );
        assert_cost(
            summary.mean_cost,
            D60_EQUAL_HOURS_TOTAL_COST,
            1e-6 * D60_EQUAL_HOURS_TOTAL_COST,
            "D60 equal hours-sim",
        );

        let stage_zero = &scenario_results[0].stages[0];
        let turbined: Vec<f64> = hydro_block_rows(&stage_zero.hydros, 0)
            .map(|h| held(h.turbined_m3s))
            .collect();
        assert_eq!(turbined.len(), 2, "D60 equal hours: two H0 block rows");
        for (block, q) in turbined.iter().enumerate() {
            assert_close(
                *q,
                D60_EQUAL_HOURS_STAGE0_TURBINED_M3S[block],
                &format!("D60 equal hours stage 0 block {block}: turbined_m3s"),
            );
        }
        assert_cost(
            stage_zero.costs[0].immediate_cost,
            D60_EQUAL_HOURS_STAGE0_COST,
            cost_tolerance(D60_EQUAL_HOURS_STAGE0_COST),
            "D60 equal hours stage 0 immediate_cost",
        );
    }

    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    #[test]
    fn d60_per_block_rate_twin_matches_its_own_closed_form() {
        let twin = per_block_rate_twin(case_dir());
        let (result, scenario_results, summary) = run_with_simulation(twin.path());

        assert_cost(
            result.final_lb,
            D60_PER_BLOCK_TOTAL_COST,
            1e-6 * D60_PER_BLOCK_TOTAL_COST,
            "D60 per-block",
        );
        assert_cost(
            summary.mean_cost,
            D60_PER_BLOCK_TOTAL_COST,
            1e-6 * D60_PER_BLOCK_TOTAL_COST,
            "D60 per-block-sim",
        );

        let stage_zero = &scenario_results[0].stages[0];
        let turbined: Vec<f64> = hydro_block_rows(&stage_zero.hydros, 0)
            .map(|h| held(h.turbined_m3s))
            .collect();
        assert_eq!(turbined.len(), 2, "D60 per-block: two H0 block rows");
        for (block, q) in turbined.iter().enumerate() {
            assert_close(
                *q,
                D60_PER_BLOCK_RATE_M3S,
                &format!("D60 per-block stage 0 block {block}: turbined_m3s"),
            );
        }
        assert_cost(
            stage_zero.costs[0].immediate_cost,
            D60_PER_BLOCK_STAGE0_COST,
            cost_tolerance(D60_PER_BLOCK_STAGE0_COST),
            "D60 per-block stage 0 immediate_cost",
        );
    }

    #[test]
    fn d60_echo_carries_the_declared_coefficient_and_shapes() {
        let echo = build_echo(case_dir());
        let expected_bounds = [
            (Some(EQUALITY_HM3), Some(EQUALITY_HM3)),
            (None, Some(CEILING_HM3)),
            (Some(FLOOR_HM3), None),
        ];
        let expected_shapes = ["equality", "cap", "floor"];

        assert_eq!(
            echo.rows.len(),
            3,
            "D60 echo: one row per stage with a bounds row"
        );
        assert_eq!(echo.terms.len(), 3, "D60 echo: one term per row");
        assert!(echo.data_reads.is_empty(), "D60 echo: no data read");
        for (stage, (row, term)) in echo.rows.iter().zip(&echo.terms).enumerate() {
            let key = GenericConstraintEchoKey {
                stage_id: i32::try_from(stage).expect("stage index fits i32"),
                block_id: None,
                constraint_id: 1,
            };
            assert_eq!(row.key, key, "D60 echo stage {stage}: row key");
            assert_eq!(term.key, key, "D60 echo stage {stage}: term key");
            assert_eq!(
                row.constraint_name, "outflow_volume_band",
                "D60 echo stage {stage}: constraint name"
            );
            assert_eq!(term.term_index, 0, "D60 echo stage {stage}: term index");
            assert_eq!(
                term.variable_kind, "hydro_outflow_volume",
                "D60 echo stage {stage}: variable kind"
            );
            assert_eq!(
                term.variable, "hydro_outflow_volume(id=0)",
                "D60 echo stage {stage}: variable label"
            );
            assert_eq!(
                (
                    term.variable_entity_id,
                    term.variable_block_id,
                    term.variable_bus_id
                ),
                (0, None, None),
                "D60 echo stage {stage}: variable entity and selectors"
            );
            assert_eq!(
                term.coefficient.to_bits(),
                1.0_f64.to_bits(),
                "D60 echo stage {stage}: coefficient is the declared 1.0, never tau-scaled"
            );
            assert_eq!(
                row.bound_lower.map(f64::to_bits),
                expected_bounds[stage].0.map(f64::to_bits),
                "D60 echo stage {stage}: bound_lower"
            );
            assert_eq!(
                row.bound_upper.map(f64::to_bits),
                expected_bounds[stage].1.map(f64::to_bits),
                "D60 echo stage {stage}: bound_upper"
            );
            assert_eq!(
                row.derived_shape, expected_shapes[stage],
                "D60 echo stage {stage}: derived shape"
            );
            assert_eq!(
                row.slack,
                Some(novomodelo_core::SlackConfig {
                    penalty: PENALTY,
                    penalty_basis: novomodelo_core::PenaltyBasis::PerUnit,
                }),
                "D60 echo stage {stage}: slack"
            );
        }
    }

    #[test]
    fn d60_unbounded_volume_constraint_without_a_bounds_file_builds_the_unconstrained_templates() {
        let unbounded = without_bounds_file(case_dir());
        let bare = without_the_constraint(case_dir());
        let (unbounded_system, unbounded_setup) =
            fresh_system_and_setup_with(unbounded.path(), |_| {});
        let (bare_system, bare_setup) = fresh_system_and_setup_with(bare.path(), |_| {});

        assert_eq!(
            unbounded_system.generic_constraints().len(),
            1,
            "D60 without a bounds file: the constraint is loaded"
        );
        assert_eq!(
            bare_system.generic_constraints().len(),
            0,
            "D60 without the constraint: no constraint is loaded"
        );
        for (stage, entries) in unbounded_setup
            .inputs
            .stage_data
            .stage_templates
            .generic_constraint_row_entries
            .iter()
            .enumerate()
        {
            assert!(
                entries.is_empty(),
                "D60 without a bounds file, stage {stage}: no generic row entry"
            );
        }
        assert_all_templates_byte_identical(
            &unbounded_setup.inputs.stage_data.stage_templates.templates,
            &bare_setup.inputs.stage_data.stage_templates.templates,
            "d60 volume constraint without a bounds file",
        );
    }

    #[test]
    fn d60_unbounded_volume_constraint_with_an_empty_bounds_file_builds_the_unconstrained_templates()
     {
        let unbounded = with_empty_bounds_file(case_dir());
        let bare = without_the_constraint(case_dir());
        let (unbounded_system, unbounded_setup) =
            fresh_system_and_setup_with(unbounded.path(), |_| {});
        let (bare_system, bare_setup) = fresh_system_and_setup_with(bare.path(), |_| {});

        assert_eq!(
            unbounded_system.generic_constraints().len(),
            1,
            "D60 with an empty bounds file: the constraint is loaded"
        );
        assert_eq!(
            bare_system.generic_constraints().len(),
            0,
            "D60 without the constraint: no constraint is loaded"
        );
        for (stage, entries) in unbounded_setup
            .inputs
            .stage_data
            .stage_templates
            .generic_constraint_row_entries
            .iter()
            .enumerate()
        {
            assert!(
                entries.is_empty(),
                "D60 with an empty bounds file, stage {stage}: no generic row entry"
            );
        }
        assert_all_templates_byte_identical(
            &unbounded_setup.inputs.stage_data.stage_templates.templates,
            &bare_setup.inputs.stage_data.stage_templates.templates,
            "d60 volume constraint with an empty bounds file",
        );
    }

    #[test]
    fn d60_bounded_volume_constraint_adds_one_stage_level_row_per_bounded_stage() {
        const ADDED_ROWS: [usize; 4] = [1, 1, 1, 0];
        let bare = without_the_constraint(case_dir());
        let (_, bounded_setup) = fresh_system_and_setup_with(case_dir(), |_| {});
        let (_, bare_setup) = fresh_system_and_setup_with(bare.path(), |_| {});
        let bounded = &bounded_setup.inputs.stage_data.stage_templates;
        let unconstrained = &bare_setup.inputs.stage_data.stage_templates;

        for (stage, added) in ADDED_ROWS.into_iter().enumerate() {
            assert_eq!(
                bounded.templates[stage].num_rows,
                unconstrained.templates[stage].num_rows + added,
                "D60 stage {stage}: rows the bounded constraint adds"
            );
            let entries = &bounded.generic_constraint_row_entries[stage];
            assert_eq!(
                entries.len(),
                added,
                "D60 stage {stage}: generic row entry count"
            );
            for entry in entries {
                assert_eq!(
                    entry.entity_id, 1,
                    "D60 stage {stage}: row entry constraint id"
                );
                assert!(
                    entry.is_stage_level,
                    "D60 stage {stage}: row entry must be stage-level"
                );
            }
        }
    }
}
