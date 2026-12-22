//! Consolidated cut / basis / warm-start integration tests for `novomodelo-sddp`.
//!
//! Each cut/basis domain group lives in its own inner `mod` so the suite links
//! the statically-bound solver once rather than once per file. Per-`mod` scoping
//! isolates each group's consts, helpers, and fixtures.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::too_many_lines
)]
// `..Default::default()` in the make_* Spec calls is the intentional future-field
// seam from `common::builders` — a no-op today, not dead code.
#![allow(clippy::needless_update)]

mod common;

use novomodelo_sddp::{SolverStatsDelta, SolverStatsLogEntry};

fn sum_forward_deltas(log: &[SolverStatsLogEntry]) -> SolverStatsDelta {
    SolverStatsDelta::aggregate(
        log.iter()
            .filter(|e| e.phase == "forward")
            .map(|e| &e.delta),
    )
}

/// Ascending, distinct `end_date` per pool (`2030-01-01` plus the pool
/// index in months): the study-stage calendar each module's `write_test_checkpoint`
/// feeds `build_stage_cuts_payloads` to self-describe each pool's
/// `priced_state_date`.
fn ascending_stage_end_dates(n_pools: usize) -> Vec<chrono::NaiveDate> {
    let base = chrono::NaiveDate::from_ymd_opt(2030, 1, 1).unwrap();
    (0..n_pools as u32)
        .map(|i| base.checked_add_months(chrono::Months::new(i)).unwrap())
        .collect()
}

mod boundary_cuts {
    //! Terminal-stage boundary cuts: a consumer study loads boundary cuts from a
    //! source checkpoint; they must inject into the terminal pool and the lower
    //! bound must not degrade versus the same study without them.
    use novomodelo_io::constraints::ScenarioLayer;

    use std::path::Path;
    use std::sync::mpsc;

    use novomodelo_core::TrainingEvent;
    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_io::STAGE_CUTS_PRICED_STATE_DATE_SENTINEL;
    use novomodelo_io::config::StoppingRuleConfig;
    use novomodelo_io::output::policy::{read_policy_checkpoint, write_policy_checkpoint};
    use novomodelo_io::test_support::producer_block_defaults;
    use novomodelo_sddp::setup::StageIdx;
    use novomodelo_sddp::{
        StudySetup, hydro_models::prepare_hydro_models, setup::prepare_stochastic,
    };
    use novomodelo_solver::ActiveSolver;

    use super::ascending_stage_end_dates;
    use super::common::StubComm;
    use super::common::selection_fingerprint::SelectionFingerprint;

    fn d01_case_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("examples/deterministic/d01-thermal-dispatch")
    }

    fn write_test_checkpoint(
        policy_dir: &Path,
        setup: &StudySetup,
        result: &novomodelo_sddp::TrainingResult,
        seed: u64,
    ) {
        use novomodelo_sddp::policy_export::{
            BindingCounters, build_basis_store_entries, build_stage_basis_records,
            build_stage_cut_records, build_stage_cuts_payloads, convert_basis_store,
        };
        let fcf = &setup.fcf;
        // Each value times the study's factor under marker 1.0, so a load at that
        // factor gives `(value * s) / s`, the values this fixture always loaded.
        let s = setup.inputs.stage_data.stage_templates.cost_scale_factor;
        let held = build_stage_cut_records(fcf, BindingCounters::Omitted).expect("export");
        let scaled_coefficients: Vec<Vec<Vec<f64>>> = held
            .iter()
            .map(|pool| {
                pool.iter()
                    .map(|r| r.coefficients.iter().map(|c| c * s).collect())
                    .collect()
            })
            .collect();
        let stage_records: Vec<Vec<novomodelo_io::PolicyCutRecord<'_>>> = held
            .iter()
            .zip(&scaled_coefficients)
            .map(|(pool, coefficients)| {
                pool.iter()
                    .zip(coefficients)
                    .map(|(r, c)| novomodelo_io::PolicyCutRecord {
                        intercept: r.intercept * s,
                        coefficients: c,
                        ..r.clone()
                    })
                    .collect()
            })
            .collect();
        let stage_manifests: Vec<Vec<novomodelo_io::EntitySlot>> =
            vec![Vec::new(); fcf.pools.len()];
        let study_stage_ids: Vec<i32> = (0..fcf.pools.len() as i32).collect();
        let study_stage_end_dates = ascending_stage_end_dates(fcf.pools.len());
        let stage_cuts = build_stage_cuts_payloads(
            fcf,
            &setup.inputs.node_graph,
            &study_stage_ids,
            &study_stage_end_dates,
            1.0,
            &stage_records,
            &stage_manifests,
        );
        let basis_statuses = convert_basis_store(&result.checkpoint_bases);
        let basis_entries = build_basis_store_entries(&result.checkpoint_bases, &basis_statuses);
        let stage_bases =
            build_stage_basis_records(&basis_entries, result.iterations).expect("bases");
        let warm_start_counts: Vec<u32> = fcf.pools.iter().map(|p| p.prefix_len() as u32).collect();
        let metadata = novomodelo_sddp::test_support::checkpoint_metadata(
            fcf.pools.len() as u32,
            setup.build_graph_manifest(),
            novomodelo_io::ProducerBlock {
                completed_iterations: result.iterations as u32,
                final_lower_bound: result.final_lb,
                best_upper_bound: Some(result.final_ub),
                max_iterations: setup.loop_params.max_iterations as u32,
                forward_passes: setup.loop_params.forward_passes,
                warm_start_cuts: warm_start_counts.iter().copied().max().unwrap_or(0),
                warm_start_counts,
                rng_seed: seed,
                cost_scale_factor: None,
                ..producer_block_defaults()
            },
        );
        write_policy_checkpoint(policy_dir, &stage_cuts, &stage_bases, &metadata, &[])
            .expect("write checkpoint");
    }

    fn build_setup(
        case_dir: &Path,
        config: &novomodelo_io::Config,
    ) -> (StudySetup, novomodelo_core::System) {
        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case");
        let prep = prepare_stochastic(
            system,
            case_dir,
            &artifacts,
            config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic");
        let hydro_models =
            prepare_hydro_models(&prep.system, case_dir, false).expect("prepare_hydro_models");
        let setup = StudySetup::new(
            &prep.system,
            config,
            prep.stochastic,
            hydro_models,
            Vec::new(),
            ScenarioLayer::default(),
        )
        .expect("StudySetup::new");
        (setup, prep.system)
    }

    #[test]
    fn boundary_cuts_improve_terminal_stage_objective() {
        let case_dir = d01_case_dir();
        let config_path = case_dir.join("config.json");
        let config = novomodelo_io::parse_config(&config_path).expect("config");

        let mut config_5iter = config;
        config_5iter.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 5 }]);

        let (mut setup_a, _system_a) = build_setup(&case_dir, &config_5iter);
        let comm = StubComm;
        let mut solver_a = ActiveSolver::new().expect("solver");
        let outcome_a = setup_a
            .train(&mut solver_a, &comm, 1, ActiveSolver::new, None, None)
            .expect("train A");
        assert!(outcome_a.error.is_none());

        let tmpdir = tempfile::tempdir().expect("tempdir");
        let source_policy_dir = tmpdir.path().join("source_policy");
        write_test_checkpoint(&source_policy_dir, &setup_a, &outcome_a.result, 42);

        let num_stages = setup_a.fcf.pools.len();
        // terminal stage has no backward-pass cuts
        let boundary_date = ascending_stage_end_dates(num_stages)[num_stages - 2];

        let (mut setup_b, _system_b) = build_setup(&case_dir, &config_5iter);
        let mut solver_b = ActiveSolver::new().expect("solver");
        let outcome_b = setup_b
            .train(&mut solver_b, &comm, 1, ActiveSolver::new, None, None)
            .expect("train B");
        assert!(outcome_b.error.is_none());
        let lb_no_boundary = outcome_b.result.final_lb;

        let (mut setup_c, system_c) = build_setup(&case_dir, &config_5iter);
        let state_dim = setup_c.fcf.state_dimension as u32;
        let current_manifest = setup_c.build_terminal_entity_manifest(&system_c);
        let boundary_records =
            novomodelo_sddp::load_boundary_cuts(&novomodelo_sddp::BoundaryLoadRequest::new(
                &source_policy_dir,
                boundary_date,
                state_dim,
                &current_manifest,
                1_000_000.0,
            ))
            .expect("load_boundary_cuts");
        assert!(
            !boundary_records.is_empty(),
            "source stage must have cuts after training"
        );
        novomodelo_sddp::inject_boundary_cuts(&mut setup_c, &boundary_records).unwrap();

        let terminal_pool_id = setup_c.inputs.node_graph.terminal_pool(num_stages).unwrap();
        let terminal_pool = &setup_c.fcf.pools[terminal_pool_id];
        assert!(
            terminal_pool.has_prefix_cuts(),
            "terminal pool must have boundary cuts"
        );
        assert!(
            terminal_pool.populated() >= terminal_pool.prefix_len(),
            "populated_count must include boundary cuts"
        );

        let mut solver_c = ActiveSolver::new().expect("solver");
        let outcome_c = setup_c
            .train(&mut solver_c, &comm, 1, ActiveSolver::new, None, None)
            .expect("train C");
        assert!(outcome_c.error.is_none());
        let lb_with_boundary = outcome_c.result.final_lb;

        assert!(
            lb_with_boundary >= lb_no_boundary - 1e-6,
            "boundary LB ({lb_with_boundary}) must be >= baseline LB ({lb_no_boundary})"
        );
    }

    /// Every pool [`write_test_checkpoint`] writes carries a non-sentinel
    /// `priced_state_date`, and no two pools share one.
    #[test]
    fn write_test_checkpoint_pools_carry_distinct_priced_dates() {
        let case_dir = d01_case_dir();
        let config_path = case_dir.join("config.json");
        let config = novomodelo_io::parse_config(&config_path).expect("config");

        let mut config_5iter = config;
        config_5iter.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 5 }]);

        let (mut setup, _system) = build_setup(&case_dir, &config_5iter);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("solver");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train");
        assert!(outcome.error.is_none());

        let tmpdir = tempfile::tempdir().expect("tempdir");
        let policy_dir = tmpdir.path().join("policy");
        write_test_checkpoint(&policy_dir, &setup, &outcome.result, 42);

        let checkpoint = read_policy_checkpoint(&policy_dir).expect("read_policy_checkpoint");
        let dates: Vec<i32> = checkpoint
            .stage_cuts
            .iter()
            .map(|sr| sr.priced_state_date)
            .collect();
        assert!(
            dates
                .iter()
                .all(|&d| d != STAGE_CUTS_PRICED_STATE_DATE_SENTINEL)
        );
        let mut sorted = dates.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), dates.len());
    }

    /// Trains a d01 consumer holding the boundary cuts of a source run, once
    /// under a budget below the boundary cut count and once without a budget.
    ///
    /// derived: the budget evicts no row, because d01 has two stages and so no
    /// interior pool exists: the cap has no pool to act on.
    ///
    /// derived: the cuts, provenance and bounds of the budget run equal those of
    /// the run without a budget, for the same reason.
    #[test]
    fn budget_below_the_boundary_cut_count_leaves_the_boundary_run_unchanged() {
        const ITERATIONS: u32 = 5;
        const BUDGET: u32 = 2;

        let case_dir = d01_case_dir();
        let mut config =
            novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config");
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: ITERATIONS,
        }]);
        let comm = StubComm;

        let (mut source, _) = build_setup(&case_dir, &config);
        let mut source_solver = ActiveSolver::new().expect("solver");
        let source_outcome = source
            .train(&mut source_solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train source");
        assert!(source_outcome.error.is_none());
        let tmpdir = tempfile::tempdir().expect("tempdir");
        let source_policy_dir = tmpdir.path().join("source_policy");
        write_test_checkpoint(&source_policy_dir, &source, &source_outcome.result, 42);
        let num_stages = source.fcf.pools.len();
        let boundary_date = ascending_stage_end_dates(num_stages)[num_stages - 2];

        let train_consumer = |budget: Option<u32>| {
            let mut config = config.clone();
            config.training.cut_selection.max_active_per_stage = budget;
            let (mut setup, system) = build_setup(&case_dir, &config);
            let records =
                novomodelo_sddp::load_boundary_cuts(&novomodelo_sddp::BoundaryLoadRequest::new(
                    &source_policy_dir,
                    boundary_date,
                    setup.fcf.state_dimension as u32,
                    &setup.build_terminal_entity_manifest(&system),
                    1_000_000.0,
                ))
                .expect("load_boundary_cuts");
            assert!(records.len() > BUDGET as usize);
            assert!(records.iter().all(|record| record.is_active));
            novomodelo_sddp::inject_boundary_cuts(&mut setup, &records).unwrap();

            let (tx, rx) = mpsc::channel();
            let mut solver = ActiveSolver::new().expect("solver");
            let outcome = setup
                .train(&mut solver, &comm, 1, ActiveSolver::new, Some(tx), None)
                .expect("train consumer");
            assert!(
                outcome.error.is_none(),
                "budget {budget:?}: training error: {:?}",
                outcome.error
            );
            assert_eq!(outcome.result.iterations, u64::from(ITERATIONS));
            let events: Vec<TrainingEvent> = rx.try_iter().collect();
            (setup, outcome.result, events)
        };
        let (capped, capped_result, capped_events) = train_consumer(Some(BUDGET));
        let (uncapped, uncapped_result, _) = train_consumer(None);

        let budget_evictions: Vec<u32> = capped_events
            .iter()
            .filter_map(|event| match event {
                TrainingEvent::PolicyBudgetEnforcementComplete { rows_evicted, .. } => {
                    Some(*rows_evicted)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            budget_evictions.len(),
            ITERATIONS as usize,
            "the budget must have been enforced every iteration"
        );
        let basis_failures: u64 = capped_result
            .solver_stats_log
            .iter()
            .map(|entry| entry.delta.basis_consistency_failures)
            .sum();
        let terminal_pool = &capped.fcf.pools[capped
            .inputs
            .node_graph
            .terminal_pool(num_stages)
            .expect("terminal pool")];
        let root_pool = &capped.fcf.pools[capped
            .inputs
            .node_graph
            .pool_stage
            .iter()
            .position(|&stage| stage == StageIdx(0))
            .expect("root pool")];
        let boundary_cuts = terminal_pool.prefix_len();
        assert_eq!(
            terminal_pool.active_count(),
            boundary_cuts,
            "the budget deactivated boundary cuts (basis consistency failures: {basis_failures})"
        );
        assert!(root_pool.populated() > BUDGET as usize);
        assert_eq!(root_pool.active_count(), root_pool.populated());
        assert_eq!(basis_failures, 0);
        assert_eq!(budget_evictions.iter().sum::<u32>(), 0);

        let capped_fingerprint = SelectionFingerprint::capture(&capped, &capped_result);
        let uncapped_fingerprint = SelectionFingerprint::capture(&uncapped, &uncapped_result);
        assert_eq!(capped_fingerprint.cuts, uncapped_fingerprint.cuts);
        assert_eq!(
            capped_fingerprint.provenance,
            uncapped_fingerprint.provenance
        );
        assert_eq!(capped_fingerprint.bounds, uncapped_fingerprint.bounds);
    }
}

mod cut_subgradient_parity {
    //! KKT parity test: `reduced_costs[storage_in.start]` matches the hand-computed
    //! closed-form value derived from row duals of the same LP solve.
    //!
    //! ## What is being verified
    //!
    //! Cut-subgradient extraction reads the reduced cost of the incoming-state column
    //! (`view.reduced_costs[state_to_lp_incoming_column(j)]`), not the dual of a
    //! state-fixing equality row.
    //!
    //! By KKT optimality, the reduced cost of a column with `lb == ub` equals the
    //! dual of the equivalent equality row — but the same identity holds for the
    //! multi-row case via the full KKT stationarity condition:
    //!
    //! ```text
    //! rc[j] = c_j - sum_i( a_{i,j} * y_i )
    //! ```
    //!
    //! where `c_j` is the column objective coefficient, `a_{i,j}` are the
    //! constraint-matrix coefficients, and `y_i` are the row dual variables.
    //!
    //! For the `storage_in[0]` column (incoming storage, `c_j = 0`):
    //! - Water-balance row: coefficient `-1.0`
    //! - FPHA row:          coefficient `-gamma_v / 2`
    //! - Evaporation row:   coefficient `-volume_slope_m3s_per_hm3 / 2`
    //!
    //! Therefore: `rc[storage_in[0]] = y_wb + (gamma_v/2)*y_fpha + (volume_slope_m3s_per_hm3/2)*y_evap`
    //!
    //! ## System layout
    //!
    //! - N=1 FPHA hydro, L=0 (no lags), A=0 (no anticipated thermals)
    //! - 1 bus, 1 block (K=1)
    //! - No thermal plant — deficit variable absorbs any load-generation gap
    //! - FPHA: 1 plane with `gamma_v=0.002, gamma_q=0.8, gamma_0=0.0`
    //! - Evaporation: `volume_slope_m3s_per_hm3=0.01, intercept_m3s=0.0`
    //!
    //! ## Column and row indices (storage_fixing = 0..0)
    //!
    //! Column layout for N=1, L=0, A=0, K=1 (no penalty, no thermal):
    //! ```text
    //! col 0: storage (v_out)
    //! col 1: z_inflow
    //! col 2: storage_in (v_in) ← pinned via set_col_bounds; reduced cost tested here
    //! col 3: theta
    //! col 4: turbine
    //! col 5: spillage
    //! col 6: diversion
    //! col 7: deficit
    //! col 8: excess
    //! col 9: withdrawal_slack_neg
    //! col 10: withdrawal_slack_pos
    //! cols 11-14: 4 × operational violation slacks
    //! col 15: evaporation outflow
    //! col 16: f_evap_plus
    //! col 17: f_evap_minus
    //! col 18: g_fpha (FPHA generation variable)
    //! ```
    //!
    //! Row layout (storage_fixing = 0..0, z_inflow at row 0):
    //! ```text
    //! row 0: z_inflow definition (z = RHS)
    //! row 1: water_balance       ← dual = y_wb
    //! row 2: load_balance
    //! row 3: FPHA plane 0        ← dual = y_fpha
    //! row 4: evaporation equality ← dual = y_evap
    //! rows 5-8: operational violation constraints
    //! ```

    use chrono::NaiveDate;
    use novomodelo_core::{
        DeficitSegment, EntityId, HydroPenalties, SystemBuilder,
        entities::hydro::HydroGenerationModel,
        scenario::{InflowModel, LoadModel},
        temporal::{
            Block, BlockMode, NoiseMethod, ScenarioSourceConfig, StageRiskConfig, StageStateConfig,
        },
    };
    use novomodelo_sddp::{
        build_stage_templates_resolving_layout,
        hydro_models::{
            EvaporationCoefficientSign, EvaporationModel, EvaporationModelSet, FphaPlane,
            LinearizedEvaporation, PrepareHydroModelsResult, ProductionModelSet,
            ResolvedProductionModel, prepare_hydro_models,
        },
        inflow_method::InflowNonNegativityMethod,
        resolved_parameters::ResolvedParameters,
    };
    use novomodelo_solver::{ActiveSolver, RowBatch, SolverInterface};
    use novomodelo_stochastic::{PrecomputedPar, normal::precompute::PrecomputedNormal};
    use std::path::Path;

    use super::common::builders::{
        BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage,
    };

    /// FPHA plane coefficients for the test: modest gamma_v so the FPHA constraint
    /// can be active with reasonable storage values.
    const GAMMA_V: f64 = 0.002;
    const GAMMA_Q: f64 = 0.8;
    const GAMMA_0: f64 = 0.0;

    const VOLUME_SLOPE_M3S_PER_HM3: f64 = 0.01;
    const INTERCEPT_M3S: f64 = 0.0;

    const V_IN_HM3: f64 = 100.0;

    /// Indices into the column/row layout documented in the module doc; the
    /// closed-form KKT reference and the post-solve assertions both depend on these.
    const COL_STORAGE_IN: usize = 1;
    const ROW_WATER_BALANCE: usize = 0;
    const ROW_FPHA: usize = 2;
    const ROW_EVAP: usize = 3;

    /// Build a minimal 1-FPHA-hydro, 1-bus system with linearized evaporation.
    ///
    /// Parameters chosen so the LP is feasible and the FPHA constraint is active
    /// at the optimum (maximising turbine use to minimise thermal/deficit cost).
    fn fpha_evap_system() -> novomodelo_core::System {
        let bus = make_bus(
            EntityId(1),
            BusSpec {
                name: "B1".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                excess_cost: 0.0,
                ..Default::default()
            },
        );

        let hydro = make_hydro(
            EntityId(2),
            HydroSpec {
                name: "H_FPHA".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                bus_id: EntityId(1),
                downstream_id: None,
                entry_stage_id: None,
                exit_stage_id: None,
                min_storage_hm3: 0.0,
                max_storage_hm3: 200.0,
                min_outflow_m3s: 0.0,
                max_outflow_m3s: None,
                generation_model: HydroGenerationModel::Fpha,
                min_turbined_m3s: 0.0,
                max_turbined_m3s: 50.0,
                specific_productivity_mw_per_m3s_per_m: None,
                min_generation_mw: 0.0,
                max_generation_mw: 100.0,
                tailrace: None,
                hydraulic_losses: None,
                efficiency: None,
                evaporation_coefficients_mm: None,
                evaporation_reference_volumes_hm3: None,
                diversion: None,
                filling: None,
                penalties: HydroPenalties {
                    spillage_cost: 0.01,
                    diversion_cost: 0.0,
                    turbined_cost: 0.0,
                    storage_violation_below_cost: 0.0,
                    filling_target_violation_cost: 0.0,
                    turbined_violation_below_cost: 0.0,
                    outflow_violation_below_cost: 0.0,
                    outflow_violation_above_cost: 0.0,
                    generation_violation_below_cost: 0.0,
                    fpha_violation_cost: 5000.0,
                    evaporation_violation_cost: 0.0,
                    water_withdrawal_violation_cost: 0.0,
                    water_withdrawal_violation_pos_cost: 0.0,
                    water_withdrawal_violation_neg_cost: 0.0,
                    evaporation_violation_pos_cost: 0.0,
                    evaporation_violation_neg_cost: 0.0,
                    inflow_nonnegativity_cost: 1000.0,
                },
                ..Default::default()
            },
        );

        let stages = vec![make_stage(
            0,
            StageSpec {
                start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                end_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                season_id: None,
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
        )];

        let inflow_models = vec![InflowModel {
            hydro_id: EntityId(2),
            stage_id: 0,
            mean_m3s: 0.0,
            std_m3s: 0.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        }];

        let load_models = vec![LoadModel {
            bus_id: EntityId(1),
            stage_id: 0,
            mean_mw: 50.0,
            std_mw: 0.0,
        }];

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .hydros(vec![hydro.clone()])
                    .stages(stages.clone())
                    .inflow_models(inflow_models.clone())
                    .load_models(load_models.clone())
            },
            |_, _, _| {},
        )
    }

    fn fpha_production() -> ProductionModelSet {
        let plane = FphaPlane {
            intercept: GAMMA_0,
            gamma_v: GAMMA_V,
            gamma_q: GAMMA_Q,
            gamma_s: 0.0,
        };
        let models = vec![vec![ResolvedProductionModel::Fpha {
            planes: vec![plane],
        }]];
        ProductionModelSet::new(models, &novomodelo_sddp::test_support::minimal_hydros(1), 1)
    }

    fn fpha_evap_evaporation() -> EvaporationModelSet {
        let models = vec![EvaporationModel::Linearized {
            coefficients: vec![LinearizedEvaporation {
                intercept_m3s: INTERCEPT_M3S,
                volume_slope_m3s_per_hm3: VOLUME_SLOPE_M3S_PER_HM3,
                coefficient_sign: EvaporationCoefficientSign::Positive,
            }],
            reference_volumes_hm3: vec![100.0],
        }];
        EvaporationModelSet::new(models)
    }

    /// KKT parity: `reduced_costs[storage_in.start]` equals the closed-form
    /// reference `y_wb + (gamma_v/2)*y_fpha + (volume_slope_m3s_per_hm3/2)*y_evap`
    /// from the same LP solve.
    ///
    /// This confirms that `state_to_lp_incoming_column` returns the correct column
    /// for cut-subgradient extraction in the presence of both FPHA and evaporation
    /// contributions to the incoming-storage column's KKT stationarity condition.
    #[test]
    fn cut_subgradient_parity_with_fpha_and_evaporation() {
        let system = fpha_evap_system();
        let production = fpha_production();
        let evaporation = fpha_evap_evaporation();

        let result = build_stage_templates_resolving_layout(
            &system,
            InflowNonNegativityMethod::None,
            &PrecomputedPar::default(),
            &PrecomputedNormal::default(),
            &production,
            &evaporation,
            &ResolvedParameters::default(),
        )
        .expect("FPHA+evap template must build");

        let template = &result.templates[0];

        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        solver.load_model(template);

        let empty_cuts = RowBatch {
            num_rows: 0,
            row_starts: vec![0_i32],
            col_indices: vec![],
            values: vec![],
            row_lower: vec![],
            row_upper: vec![],
        };
        solver.add_rows(&empty_cuts);

        // Pin storage_in[0] via column bounds (lb == ub) — NOT a state-fixing row.
        solver.set_col_bounds(&[COL_STORAGE_IN], &[V_IN_HM3], &[V_IN_HM3]);

        let view = solver
            .solve(None)
            .expect("FPHA+evap LP must be feasible and optimal");

        let rc_storage_in = view.reduced_costs[COL_STORAGE_IN];
        let y_wb = view.dual[ROW_WATER_BALANCE];
        let y_fpha = view.dual[ROW_FPHA];
        let y_evap = view.dual[ROW_EVAP];
        let obj = view.objective;

        // Closed-form KKT reference.
        //
        // storage_in[0] participates in:
        //   water-balance row: coefficient  -1.0
        //   FPHA row:          coefficient  -gamma_v / 2
        //   evap row:          coefficient  -volume_slope_m3s_per_hm3 / 2
        //
        // KKT stationarity: rc[j] = c_j - sum_i( a_{i,j} * y_i )
        //   = 0 - ( (-1.0)*y_wb + (-GAMMA_V/2)*y_fpha + (-VOLUME_SLOPE_M3S_PER_HM3/2)*y_evap )
        //   = y_wb + (GAMMA_V/2)*y_fpha + (VOLUME_SLOPE_M3S_PER_HM3/2)*y_evap
        let kkt_ref = y_wb + (GAMMA_V / 2.0) * y_fpha + (VOLUME_SLOPE_M3S_PER_HM3 / 2.0) * y_evap;

        assert!(
            obj.is_finite(),
            "LP objective must be finite (LP must be feasible and bounded)"
        );

        assert!(
            (rc_storage_in - kkt_ref).abs() < 1e-8,
            "KKT parity failed:\n  \
             rc[storage_in[0]]  = {rc_storage_in:.12}\n  \
             KKT reference      = {kkt_ref:.12}\n  \
             |delta|            = {:.2e}\n  \
             y_wb               = {y_wb:.12}\n  \
             y_fpha             = {y_fpha:.12}\n  \
             y_evap             = {y_evap:.12}\n  \
             gamma_v/2          = {:.6}\n  \
             volume_slope_m3s_per_hm3/2 = {:.6}",
            (rc_storage_in - kkt_ref).abs(),
            GAMMA_V / 2.0,
            VOLUME_SLOPE_M3S_PER_HM3 / 2.0,
        );
    }

    /// The planes the volume-independent fit gives D64's run-of-river plant at
    /// stage 0.
    fn volume_independent_planes() -> Vec<FphaPlane> {
        let case_dir = Path::new("../../examples/deterministic/d64-fpha-run-of-river");
        let system = novomodelo_io::load_case(case_dir).expect("load_case must accept D64");
        let models = prepare_hydro_models(&system, case_dir, false).expect("D64 must fit");
        let ResolvedProductionModel::Fpha { planes } = models.production.model(0, 0) else {
            panic!("D64's plant must resolve to FPHA at stage 0");
        };
        planes.clone()
    }

    /// A plant fitted on the volume-independent path adds nothing to the storage
    /// cut coefficient. With D64's planes in place of the single plane above, every
    /// plane row's entry on `storage_in[0]` is zero, and its reduced cost is the
    /// closed form without the FPHA term, `y_wb + (volume_slope_m3s_per_hm3/2)*y_evap`,
    /// while a plane row binds. The plane rows start at `ROW_FPHA`, one per plane,
    /// and the evaporation row follows them.
    #[test]
    fn volume_independent_fpha_planes_add_nothing_to_the_storage_cut_coefficient() {
        let planes = volume_independent_planes();
        assert!(
            planes.len() > 1
                && planes
                    .iter()
                    .all(|plane| plane.gamma_v.to_bits() == 0.0_f64.to_bits()),
            "D64 must fit several planes, each with gamma_v = +0.0: {planes:?}"
        );
        let fpha_rows = ROW_FPHA..ROW_FPHA + planes.len();
        let row_evap = fpha_rows.end;
        let production = ProductionModelSet::new(
            vec![vec![ResolvedProductionModel::Fpha { planes }]],
            &novomodelo_sddp::test_support::minimal_hydros(1),
            1,
        );

        let result = build_stage_templates_resolving_layout(
            &fpha_evap_system(),
            InflowNonNegativityMethod::None,
            &PrecomputedPar::default(),
            &PrecomputedNormal::default(),
            &production,
            &fpha_evap_evaporation(),
            &ResolvedParameters::default(),
        )
        .expect("FPHA+evap template must build");
        let template = &result.templates[0];

        let column = template.col_starts[COL_STORAGE_IN] as usize
            ..template.col_starts[COL_STORAGE_IN + 1] as usize;
        let entries: Vec<(usize, f64)> = column
            .map(|nz| (template.row_indices[nz] as usize, template.values[nz]))
            .collect();
        assert!(
            entries.contains(&(ROW_WATER_BALANCE, -1.0))
                && entries.contains(&(row_evap, -VOLUME_SLOPE_M3S_PER_HM3 / 2.0)),
            "the water-balance and evaporation rows must hold storage_in[0] where the \
             layout puts them: {entries:?}"
        );
        assert!(
            entries
                .iter()
                .all(|&(row, value)| !fpha_rows.contains(&row) || value == 0.0),
            "no plane row may weigh storage_in[0]: {entries:?}"
        );

        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        solver.load_model(template);
        solver.add_rows(&RowBatch {
            num_rows: 0,
            row_starts: vec![0_i32],
            col_indices: vec![],
            values: vec![],
            row_lower: vec![],
            row_upper: vec![],
        });
        solver.set_col_bounds(&[COL_STORAGE_IN], &[V_IN_HM3], &[V_IN_HM3]);
        let view = solver
            .solve(None)
            .expect("FPHA+evap LP must be feasible and optimal");

        let largest_plane_dual = fpha_rows
            .clone()
            .map(|row| view.dual[row].abs())
            .fold(0.0, f64::max);
        assert!(
            largest_plane_dual > 1e-6,
            "a plane row must bind, or the FPHA term the comparison excludes is zero \
             anyway: plane duals {:?}",
            &view.dual[fpha_rows]
        );
        let rc_storage_in = view.reduced_costs[COL_STORAGE_IN];
        let without_fpha =
            view.dual[ROW_WATER_BALANCE] + (VOLUME_SLOPE_M3S_PER_HM3 / 2.0) * view.dual[row_evap];
        assert!(
            (rc_storage_in - without_fpha).abs() < 1e-8,
            "rc[storage_in[0]] = {rc_storage_in:.12} must equal y_wb + \
             (volume_slope/2)*y_evap = {without_fpha:.12}"
        );
    }

    /// Structural guard: `PrepareHydroModelsResult::default_from_system` produces
    /// a model set that does NOT include FPHA for a system declared with
    /// `HydroGenerationModel::ConstantProductivity`. This confirms that the FPHA
    /// plane override in `fpha_production()` is required and meaningful.
    #[test]
    fn default_production_is_not_fpha_for_this_system() {
        let system = fpha_evap_system();
        let default_prod = PrepareHydroModelsResult::default_from_system(&system);
        assert!(
            matches!(
                default_prod.production.model(0, 0),
                ResolvedProductionModel::ConstantProductivity { .. }
            ),
            "default_from_system must return ConstantProductivity as fallback"
        );
    }
}

mod basis_reconstruct_churn {
    //! Churn regressions for [`novomodelo_sddp::basis_reconstruct`]: the solver
    //! rejects no reconstructed basis under `level1` deactivation, budget
    //! eviction and new cuts, with no churn, or with every earlier cut
    //! deactivated; under the churn the lower bound reaches the d03 optimum.
    //! Slot pairing is pinned by `hybrid_reconstruction`, not here.
    use novomodelo_io::constraints::ScenarioLayer;

    use novomodelo_io::config::{SimulationSelection, TrainingSelection};
    use novomodelo_sddp::scenario_result_channel;
    use std::path::Path;
    use std::sync::mpsc;

    use novomodelo_core::{TrainingEvent, scenario::ScenarioSource};
    use novomodelo_io::config::{SelectionMethod, StoppingRuleConfig};
    use novomodelo_sddp::{
        CutPool, FutureCostFunction, SolverStatsDelta, StudySetup,
        hydro_models::prepare_hydro_models, setup::prepare_stochastic,
    };
    use novomodelo_solver::ActiveSolver;

    use super::common::selection_fingerprint::SelectionPower;
    use super::common::{D03_EXPECTED_COST, StubComm, positive};
    use super::sum_forward_deltas;

    // ---------------------------------------------------------------------------
    // Path helpers
    // ---------------------------------------------------------------------------

    fn d03_case_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/<crate> must have a parent")
            .parent()
            .expect("crates/ must have a parent (repo root)")
            .join("examples/deterministic/d03-two-hydro-cascade")
    }

    fn d01_case_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/<crate> must have a parent")
            .parent()
            .expect("crates/ must have a parent (repo root)")
            .join("examples/deterministic/d01-thermal-dispatch")
    }

    // ---------------------------------------------------------------------------
    // Test 1: Cross-churn — level1 + budget + new cuts
    // ---------------------------------------------------------------------------

    /// Every churn type active at once: selection deactivation and
    /// reactivation, budget eviction and new cuts. Pins that the solver rejects
    /// no reconstructed basis under that churn, and the d03 optimum, both
    /// asserted only once the run is shown to have churned.
    #[test]
    fn basis_reconstruct_churn() {
        let case_dir = d03_case_dir();
        let config_path = case_dir.join("config.json");
        let mut config = novomodelo_io::parse_config(&config_path).expect("config must parse");

        config.training.selection = Some(TrainingSelection::sampled(3));
        config.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 8 }]);

        config.training.cut_selection.selection = Some(SelectionMethod::Level1 {
            check_frequency: positive(2),
            lookback_iterations: None,
        });

        // check_frequency 1 and a cap of 4 both evict nothing on d03; 3 is the
        // forward passes of one iteration, the floor.
        config.training.cut_selection.max_active_per_stage = Some(3);

        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");
        let prepare_result = prepare_stochastic(
            system,
            &case_dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepare_result.system;
        let stochastic = prepare_result.stochastic;

        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("prepare_hydro_models must succeed");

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

        let (tx, rx) = mpsc::channel();
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, Some(tx), None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "basis_reconstruct_churn: expected no training error, got: {:?}",
            outcome.error
        );
        let result = outcome.result;
        assert_eq!(
            result.iterations, 8,
            "basis_reconstruct_churn: expected 8 iterations, got {}",
            result.iterations
        );

        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let interior_rows_deactivated: u32 = events
            .iter()
            .filter_map(|event| match event {
                TrainingEvent::PolicyPoolSummary { pools, .. } => Some(pools),
                _ => None,
            })
            .flatten()
            .filter_map(|record| record.rows_deactivated)
            .sum();
        let rows_evicted: u32 = events
            .iter()
            .filter_map(|event| match event {
                TrainingEvent::PolicyBudgetEnforcementComplete { rows_evicted, .. } => {
                    Some(*rows_evicted)
                }
                _ => None,
            })
            .sum();
        let rows_reactivated = SelectionPower::from_events(&events).reactivations;
        let pools = &setup.fcf.pools;
        let mixed_interior_pools = pools[1..pools.len() - 1]
            .iter()
            .filter(|pool| 0 < pool.active_count() && pool.active_count() < pool.populated())
            .count();
        let churn = format!(
            "deactivated={interior_rows_deactivated}, evicted={rows_evicted}, \
             mixed pools={mixed_interior_pools}"
        );
        assert!(
            interior_rows_deactivated > 0,
            "basis_reconstruct_churn: selection deactivated no interior row ({churn})"
        );
        assert!(
            rows_evicted > 0,
            "basis_reconstruct_churn: the budget evicted no row ({churn})"
        );
        assert!(
            mixed_interior_pools > 0,
            "basis_reconstruct_churn: no interior pool holds both active and inactive rows \
             ({churn})"
        );
        assert!(
            rows_reactivated > 0,
            "basis_reconstruct_churn: selection reactivated no interior row \
             (reactivated={rows_reactivated}, {churn})"
        );

        let fwd = sum_forward_deltas(&result.solver_stats_log);

        assert_eq!(
            fwd.basis_consistency_failures, 0,
            "basis_reconstruct_churn: expected 0 basis rejections, got {} \
             (reconstructed bases must always be accepted by the solver)",
            fwd.basis_consistency_failures
        );

        let lb_rel_err = (result.final_lb - D03_EXPECTED_COST).abs() / D03_EXPECTED_COST;
        assert!(
            lb_rel_err <= 1e-9,
            "basis_reconstruct_churn: final_lb={} deviates from the d03 optimum \
             {D03_EXPECTED_COST} by relative error {lb_rel_err:.3e} (> 1e-9)",
            result.final_lb
        );
    }

    // ---------------------------------------------------------------------------
    // Test 2: No-churn — happy path, reconstruction active across iterations
    // ---------------------------------------------------------------------------

    /// No-churn happy path: cuts only accumulate. `basis_consistency_failures == 0`
    /// confirms the always-frozen reconstruction stays active across iterations.
    #[test]
    fn test_basis_reconstruct_no_churn_full_preservation() {
        let case_dir = d03_case_dir();
        let config_path = case_dir.join("config.json");
        let mut config = novomodelo_io::parse_config(&config_path).expect("config must parse");

        config.training.selection = Some(TrainingSelection::sampled(2));
        config.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 3 }]);

        config.training.cut_selection.selection = None;
        config.training.cut_selection.max_active_per_stage = None;

        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");
        let prepare_result = prepare_stochastic(
            system,
            &case_dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepare_result.system;
        let stochastic = prepare_result.stochastic;

        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("prepare_hydro_models must succeed");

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
            "test_basis_reconstruct_no_churn_full_preservation: unexpected training error: {:?}",
            outcome.error
        );
        let result = outcome.result;
        assert_eq!(
            result.iterations, 3,
            "no_churn: expected 3 iterations, got {}",
            result.iterations
        );

        let fwd = sum_forward_deltas(&result.solver_stats_log);

        assert_eq!(
            fwd.basis_consistency_failures, 0,
            "no_churn: expected 0 basis rejections, got {}",
            fwd.basis_consistency_failures
        );

        assert!(
            result.final_lb.is_finite() && result.final_lb > 0.0,
            "no_churn: expected finite positive lower bound, got {}",
            result.final_lb
        );
    }

    // ---------------------------------------------------------------------------
    // Test 3: Full churn — all iteration-1 cuts deactivated before iteration 2
    // ---------------------------------------------------------------------------

    /// Full-churn edge case: every iteration-1 cut deactivated before the
    /// iteration-2 forward pass, so the reconstruction path meets an empty FCF.
    /// Phase 2 rebuilds a fresh cold-start `setup2` with no stored basis, so no
    /// reconstruction runs (`SolverWorkspace::basis_reconstructions` stays 0); the
    /// safety goal is that an empty FCF neither panics nor produces an invalid basis
    /// (`basis_consistency_failures == 0`).
    #[test]
    fn test_basis_reconstruct_full_churn_no_rows_preserved() {
        let case_dir = d01_case_dir();
        let config_path = case_dir.join("config.json");
        let mut config = novomodelo_io::parse_config(&config_path).expect("config must parse");

        // Two IterationLimit rules in "any" mode: limit 2 sizes the FCF pool to
        // (2+1) × forward_passes slots/stage (capacity headroom); limit 1 fires first
        // and stops after iteration 1.
        config.training.selection = Some(TrainingSelection::sampled(2));
        config.training.stopping_rules = Some(vec![
            StoppingRuleConfig::IterationLimit { limit: 2 },
            StoppingRuleConfig::IterationLimit { limit: 1 },
        ]);
        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(&case_dir)
                .expect("load_case phase1 must succeed");
        let prepare_result = prepare_stochastic(
            system,
            &case_dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic phase1 must succeed");
        let system = prepare_result.system;
        let stochastic = prepare_result.stochastic;

        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("prepare_hydro_models must succeed");

        let mut setup = StudySetup::new(
            &system,
            &config,
            stochastic,
            hydro_models,
            Vec::new(),
            ScenarioLayer::default(),
        )
        .expect("StudySetup phase1 must build");

        let comm = StubComm;
        let mut solver1 = ActiveSolver::new().expect("ActiveSolver phase1 must succeed");

        let outcome1 = setup
            .train(&mut solver1, &comm, 1, ActiveSolver::new, None, None)
            .expect("phase1 train must return Ok");
        assert!(
            outcome1.error.is_none(),
            "full_churn: phase 1 unexpected error: {:?}",
            outcome1.error
        );
        assert_eq!(
            outcome1.result.iterations, 1,
            "full_churn: phase 1 must complete exactly 1 iteration"
        );

        let cuts_after_iter1: Vec<usize> =
            setup.fcf.pools.iter().map(CutPool::active_count).collect();
        let total_cuts_iter1: usize = cuts_after_iter1.iter().sum();
        assert!(
            total_cuts_iter1 > 0,
            "full_churn: phase 1 must generate at least 1 cut, got 0; \
             test cannot exercise the deactivation path otherwise"
        );

        {
            let fcf = &mut setup.fcf;
            for (stage, pool) in fcf.pools.iter_mut().enumerate() {
                let active_indices: Vec<u32> = (0..pool.populated())
                    .filter(|&i| pool.is_active(i))
                    .map(|i| i as u32)
                    .collect();
                if !active_indices.is_empty() {
                    pool.deactivate(&active_indices);
                }
                assert_eq!(
                    pool.active_count(),
                    0,
                    "full_churn: stage {stage} pool must have 0 active cuts after deactivation, \
                     got {}",
                    pool.active_count()
                );
            }
        }

        config.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 2 }]);

        setup.set_resume_point(1, Vec::new());

        let mut solver2 = ActiveSolver::new().expect("ActiveSolver phase2 must succeed");

        // The config is locked into setup at construction, so phase 2 cannot reuse the
        // phase-1 setup with the new stopping rule: rebuild a fresh setup from the same
        // system and transplant the fully-deactivated FCF into it.
        {
            let novomodelo_io::LoadedCase {
                system: system2,
                artifacts: artifacts2,
            } = novomodelo_io::load_case_with_artifacts(&case_dir)
                .expect("load_case phase2 must succeed");
            let prepare2 = prepare_stochastic(
                system2,
                &case_dir,
                &artifacts2,
                &config,
                42,
                &ScenarioSource::default(),
                None,
            )
            .expect("prepare_stochastic phase2 must succeed");
            let system2 = prepare2.system;
            let stochastic2 = prepare2.stochastic;
            let hydro2 = prepare_hydro_models(&system2, &case_dir, false)
                .expect("prepare_hydro_models phase2");

            let mut setup2 = StudySetup::new(
                &system2,
                &config,
                stochastic2,
                hydro2,
                Vec::new(),
                ScenarioLayer::default(),
            )
            .expect("StudySetup phase2");

            // Read the placeholder-FCF metadata before the mutable borrow below
            // (borrow checker).
            let n_stages = setup.fcf.pools.len();
            let state_dim = setup.fcf.state_dimension;
            let fwd_passes = setup.loop_params.forward_passes;
            let max_iters = setup.loop_params.max_iterations;
            let placeholder_fcf = FutureCostFunction::new(
                n_stages,
                state_dim,
                fwd_passes,
                max_iters,
                &vec![0u32; n_stages],
            );
            let deactivated_fcf = std::mem::replace(&mut setup.fcf, placeholder_fcf);
            setup2.replace_fcf(deactivated_fcf);
            setup2.set_resume_point(1, Vec::new());

            let outcome2 = setup2
                .train(&mut solver2, &comm, 1, ActiveSolver::new, None, None)
                .expect("phase2 train must return Ok");
            assert!(
                outcome2.error.is_none(),
                "full_churn: phase 2 unexpected error: {:?}",
                outcome2.error
            );
            assert_eq!(
                outcome2.result.iterations, 2,
                "full_churn: phase 2 must report 2 total iterations, got {}",
                outcome2.result.iterations
            );

            let result2 = outcome2.result;

            let iter2_fwd: Vec<&SolverStatsDelta> = result2
                .solver_stats_log
                .iter()
                .filter(|e| e.iteration == 2 && e.phase == "forward")
                .map(|e| &e.delta)
                .collect();

            assert!(
                !iter2_fwd.is_empty(),
                "full_churn: must have at least one forward log entry for iteration 2"
            );

            let iter2_fwd_agg = SolverStatsDelta::aggregate(iter2_fwd.into_iter());

            assert_eq!(
                iter2_fwd_agg.basis_consistency_failures, 0,
                "full_churn: iteration 2 forward must have 0 basis rejections, got {} \
                 (empty FCF must not cause HiGHS to reject the warm-start basis)",
                iter2_fwd_agg.basis_consistency_failures
            );

            assert!(
                result2.final_lb.is_finite(),
                "full_churn: final_lb must be finite after full-churn iteration, got {}",
                result2.final_lb
            );
        }
    }

    // ---------------------------------------------------------------------------
    // Test 4: Simulation smoke — frozen-path simulate completes with zero failures
    // ---------------------------------------------------------------------------

    /// Smoke test: after 2-iteration training on D03, frozen-path simulation with the
    /// trained `basis_cache` reconstructs a basis per stage/scenario with zero
    /// `basis_consistency_failures` (no reconstructed basis is rejected by `HiGHS`).
    #[test]
    fn simulate_frozen_path_zero_consistency_failures() {
        let case_dir = d03_case_dir();
        let config_path = case_dir.join("config.json");
        let mut config = novomodelo_io::parse_config(&config_path).expect("config must parse");

        // 2 iterations so iter 2's forward pass captures a basis with non-empty
        // cut_row_slots into basis_cache for the simulation warm-start.
        config.training.selection = Some(TrainingSelection::sampled(2));
        config.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 2 }]);

        config.training.cut_selection.selection = None;
        config.training.cut_selection.max_active_per_stage = None;

        config.simulation.enabled = true;
        config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 2 });

        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");
        let prepare_result = prepare_stochastic(
            system,
            &case_dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepare_result.system;
        let stochastic = prepare_result.stochastic;

        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("prepare_hydro_models must succeed");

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
        let mut train_solver = ActiveSolver::new().expect("ActiveSolver for training must succeed");

        let outcome = setup
            .train(&mut train_solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "simulate_warm_start: expected no training error, got: {:?}",
            outcome.error
        );
        assert_eq!(
            outcome.result.iterations, 2,
            "simulate_warm_start: expected 2 iterations, got {}",
            outcome.result.iterations
        );

        let frozen_templates = outcome.result.frozen_templates.as_deref().expect(
            "simulate_warm_start: training must produce frozen_templates after >= 2 iterations",
        );
        let basis_cache = &outcome.result.basis_cache;
        assert!(
            basis_cache
                .iter()
                .any(|cb| cb.as_ref().is_some_and(|b| !b.cut_row_slots.is_empty())),
            "simulate_warm_start: at least one stage must have a CapturedBasis with \
             non-empty cut_row_slots in basis_cache after 2 iterations"
        );

        let mut pool = setup
            .create_workspace_pool(&comm, 1, ActiveSolver::new)
            .expect("simulation workspace pool must build");

        let io_capacity = setup.simulation_config.io_channel_capacity;
        let (result_tx, result_rx) = scenario_result_channel(io_capacity);

        // Drain results on a background thread to avoid channel backpressure.
        let drain_handle = std::thread::spawn(move || result_rx.into_iter().count());

        let sim_result = setup
            .simulate(
                &mut pool.workspaces,
                &comm,
                &result_tx,
                None,
                Some(frozen_templates),
                basis_cache,
            )
            .expect("simulate must return Ok");

        drop(result_tx);
        drain_handle.join().expect("drain thread must not panic");

        let total_rejections: u64 = sim_result
            .solver_stats
            .iter()
            .map(|(_, _, delta)| delta.basis_consistency_failures)
            .sum();

        assert_eq!(
            total_rejections, 0,
            "simulate_warm_start: expected 0 basis_consistency_failures in frozen-path simulation, \
             got {total_rejections} (reconstructed bases must always be accepted by HiGHS)"
        );
    }
}

mod selection_in_a_training_run {
    use novomodelo_io::constraints::ScenarioLayer;
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::path::Path;
    use std::sync::mpsc;

    use novomodelo_core::{PoolRowCounts, System, TrainingEvent, scenario::ScenarioSource};
    use novomodelo_io::Config;
    use novomodelo_io::config::{
        SelectionMethod, SimulationSelection, StoppingRuleConfig, TrainingSelection,
    };
    use novomodelo_sddp::test_support::bits;
    use novomodelo_sddp::{
        FutureCostFunction, StudySetup, TrainingResult, build_training_output,
        cut::{CutPool, CutSet, SlotOrigin, SlotRole},
        hydro_models::prepare_hydro_models,
        policy::full_fcf_load::{
            CheckedFullFcfLoad, FullFcfLoadKind, check_full_fcf_load, locate_policy_dir,
        },
        policy::orchestration::{CheckpointParams, write_checkpoint},
        setup::{StageIdx, prepare_stochastic},
    };
    use novomodelo_solver::ActiveSolver;
    use tempfile::TempDir;

    use super::common::selection_fingerprint::{
        PoolOwnership, SelectionFingerprint, SelectionPower, interior_pool_ids,
    };
    use super::common::{StubComm, positive};
    use super::simulation_cut_set::{bitwise, simulate_with};
    use super::sum_forward_deltas;

    const FORWARD_PASSES: u32 = 2;
    const ITERATIONS: u32 = 10;
    const CHECK_FREQUENCY: u32 = 2;
    /// derived: a pool receives `FORWARD_PASSES` cuts per iteration, so no pool
    /// ever holds more than this and a budget at this value evicts nothing.
    const BUDGET_NO_POOL_REACHES: u32 = ITERATIONS * FORWARD_PASSES;

    fn train_with(
        selection: SelectionMethod,
        export_states: bool,
        iterations: u32,
        events: Option<mpsc::Sender<TrainingEvent>>,
    ) -> (StudySetup, TrainingResult) {
        train_configured(iterations, events, |config| {
            config.training.cut_selection.selection = Some(selection);
            config.exports.states = export_states;
        })
    }

    fn train_configured(
        iterations: u32,
        events: Option<mpsc::Sender<TrainingEvent>>,
        configure: impl FnOnce(&mut Config),
    ) -> (StudySetup, TrainingResult) {
        let (mut setup, _) = build_setup(iterations, configure);
        let result = train_setup(&mut setup, iterations, events);
        (setup, result)
    }

    fn build_setup(iterations: u32, configure: impl FnOnce(&mut Config)) -> (StudySetup, System) {
        let case_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/<crate> must have a parent")
            .parent()
            .expect("crates/ must have a parent (repo root)")
            .join("examples/1dtoy");
        let mut config =
            novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");
        config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: iterations,
        }]);
        configure(&mut config);

        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");
        let prepared = prepare_stochastic(
            system,
            &case_dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepared.system;
        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("prepare_hydro_models must succeed");
        let setup = StudySetup::new(
            &system,
            &config,
            prepared.stochastic,
            hydro_models,
            Vec::new(),
            ScenarioLayer::default(),
        )
        .expect("StudySetup must build");
        (setup, system)
    }

    fn train_setup(
        setup: &mut StudySetup,
        iterations: u32,
        events: Option<mpsc::Sender<TrainingEvent>>,
    ) -> TrainingResult {
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &StubComm, 1, ActiveSolver::new, events, None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "expected no training error, got: {:?}",
            outcome.error
        );
        assert_eq!(outcome.result.iterations, u64::from(iterations));
        outcome.result
    }

    /// The pool counts of each iteration, in iteration order.
    fn pool_summaries(events: &[TrainingEvent]) -> Vec<(u64, &[PoolRowCounts])> {
        events
            .iter()
            .filter_map(|event| match event {
                TrainingEvent::PolicyPoolSummary { iteration, pools } => {
                    Some((*iteration, pools.as_slice()))
                }
                _ => None,
            })
            .collect()
    }

    /// The pool counts of the iterations whose selection pass ran.
    fn train_collecting_selection_runs() -> (StudySetup, Vec<(u64, Vec<PoolRowCounts>)>) {
        let (tx, rx) = mpsc::channel();
        let (setup, _) = train_with(level1(), false, ITERATIONS, Some(tx));
        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let selection_iterations: Vec<u64> = events
            .iter()
            .filter_map(|event| match event {
                TrainingEvent::PolicySelectionComplete { iteration, .. } => Some(*iteration),
                _ => None,
            })
            .collect();
        let runs = events
            .into_iter()
            .filter_map(|event| match event {
                TrainingEvent::PolicyPoolSummary { iteration, pools }
                    if selection_iterations.contains(&iteration) =>
                {
                    Some((iteration, pools))
                }
                _ => None,
            })
            .collect();
        (setup, runs)
    }

    #[test]
    fn level1_deactivates_cuts_in_a_training_run() {
        let (setup, runs) = train_collecting_selection_runs();
        let pools = &setup.fcf.pools;
        let interior_pools = 1..pools.len() - 1;
        let final_iteration = u64::from(ITERATIONS);

        let run_iterations: Vec<u64> = runs.iter().map(|(iteration, _)| *iteration).collect();
        let scheduled_iterations: Vec<u64> = (1..=final_iteration)
            .filter(|iteration| iteration % u64::from(CHECK_FREQUENCY) == 0)
            .collect();
        assert_eq!(
            run_iterations, scheduled_iterations,
            "selection must run at every multiple of check_frequency, the last at the final iteration"
        );

        for (iteration, records) in &runs {
            assert_eq!(
                records.len(),
                pools.len(),
                "iteration {iteration}: one record per pool"
            );
            for record in [&records[0], &records[pools.len() - 1]] {
                assert!(
                    record.rows_deactivated.is_none()
                        && record.rows_reactivated.is_none()
                        && record.selection_time_ms.is_none(),
                    "iteration {iteration}: the root and terminal records carry no selection fields"
                );
            }
        }
        let (_, last_run) = runs.last().expect("selection must have run");
        assert!(
            last_run[0].rows_in_pool >= 2,
            "the root must hold cuts to judge, got {}",
            last_run[0].rows_in_pool
        );
        assert_eq!(
            pools[0].active_count(),
            pools[0].populated(),
            "every root cut must stay active"
        );

        assert!(
            runs.iter()
                .flat_map(|(_, records)| records)
                .any(|record| record.rows_deactivated.is_some_and(|rows| rows > 0)),
            "no interior node deactivated a cut"
        );

        for pool_id in interior_pools {
            let pool = &pools[pool_id];
            assert_eq!(
                pool.populated(),
                (ITERATIONS * FORWARD_PASSES) as usize,
                "pool {pool_id}: selection must deactivate cuts, never delete them"
            );

            // derived: the final iteration ran selection last, so each scored
            // cut's flag is the one the ownership record implies.
            for slot in 0..pool.populated() {
                assert!(pool.role(slot).scored, "pool {pool_id} slot {slot}");
                assert_eq!(
                    pool.is_active(slot),
                    pool.owned_states(slot) > 0,
                    "pool {pool_id} slot {slot}: a scored cut is active exactly when it owns a \
                     stored state"
                );
            }
            assert!(
                (0..pool.populated()).any(|slot| {
                    pool.metadata(slot).iteration_generated < final_iteration
                        && !pool.is_active(slot)
                }),
                "pool {pool_id}: no cut of an earlier iteration is inactive"
            );
        }
    }

    /// The envelope invariant read from a run: selection ran last at the final
    /// iteration and no budget is set, so each stored state's owner is active,
    /// each active scored cut owns a state, and the incremental record is the
    /// one a rebuild computes.
    #[test]
    fn level1_keeps_the_owner_of_every_stored_state_after_a_training_run() {
        let (setup, _) = train_with(level1(), false, ITERATIONS, None);
        let pools = &setup.fcf.pools;
        assert_eq!(ITERATIONS % CHECK_FREQUENCY, 0);

        let interior_pools = pools.iter().enumerate().take(pools.len() - 1).skip(1);
        for (pool_id, pool) in interior_pools {
            let slots = 0..pool.populated();
            let record = |pool: &novomodelo_sddp::cut::CutPool| -> Vec<_> {
                slots
                    .clone()
                    .map(|slot| {
                        (
                            pool.state_owner(slot),
                            pool.state_best_value(slot).map(f64::to_bits),
                            pool.owned_states(slot),
                        )
                    })
                    .collect()
            };

            assert_eq!(
                pool.stored_trial_states(),
                (ITERATIONS * FORWARD_PASSES) as usize,
                "pool {pool_id}: one stored state per generated cut"
            );
            assert!(
                slots.clone().any(|slot| !pool.is_active(slot)),
                "pool {pool_id}: no cut is inactive, so the invariant is not exercised"
            );
            for slot in slots.clone() {
                let owner = pool.state_owner(slot).unwrap_or_else(|| {
                    panic!("pool {pool_id}: the state at slot {slot} is unowned")
                });
                assert!(
                    pool.is_active(owner),
                    "pool {pool_id}: slot {owner} owns the state at slot {slot} and is inactive"
                );
                assert!(
                    !pool.is_active(slot) || pool.owned_states(slot) > 0,
                    "pool {pool_id}: slot {slot} is active and owns no state"
                );
            }

            let mut rebuilt = pool.clone();
            rebuilt.rebuild_ownership();
            assert_eq!(
                record(pool),
                record(&rebuilt),
                "pool {pool_id}: the run's record differs from a rebuild"
            );
        }
    }

    const WINDOW_RUN_ITERATIONS: u32 = 12;

    fn train_level1_with_lookback(lookback: Option<u32>) -> (StudySetup, TrainingResult) {
        train_configured(WINDOW_RUN_ITERATIONS, None, |config| {
            config.training.cut_selection.selection = Some(SelectionMethod::Level1 {
                check_frequency: positive(CHECK_FREQUENCY),
                lookback_iterations: lookback.and_then(NonZeroU32::new),
            });
        })
    }

    /// derived: the last selection run is at iteration 12, so with a lookback of
    /// 4 the states kept are those of the cuts generated in iterations 9 to 12,
    /// `FORWARD_PASSES` per iteration. Selection is the only reader of the
    /// states and no budget is set, so the envelope invariant holds at them.
    #[test]
    fn a_level1_window_keeps_only_the_states_of_the_last_iterations() {
        const LOOKBACK: u32 = 4;
        let (setup, _) = train_level1_with_lookback(Some(LOOKBACK));
        let pools = &setup.fcf.pools;
        let oldest_kept = u64::from(WINDOW_RUN_ITERATIONS - LOOKBACK + 1);

        let mut a_cut_competes_without_its_state = false;
        for (pool_id, pool) in pools.iter().enumerate().take(pools.len() - 1).skip(1) {
            assert_eq!(
                pool.populated(),
                (WINDOW_RUN_ITERATIONS * FORWARD_PASSES) as usize,
                "pool {pool_id}: a window drops states, never cuts"
            );
            assert_eq!(
                pool.stored_trial_states(),
                (LOOKBACK * FORWARD_PASSES) as usize,
                "pool {pool_id}"
            );
            for slot in 0..pool.populated() {
                let stored = pool.trial_state(slot).is_some();
                assert!(pool.role(slot).scored, "pool {pool_id} slot {slot}");
                assert_eq!(
                    stored,
                    pool.metadata(slot).iteration_generated >= oldest_kept,
                    "pool {pool_id} slot {slot}: a state is stored exactly when its cut was \
                     generated in the last {LOOKBACK} iterations"
                );
                if stored {
                    let owner = pool.state_owner(slot).unwrap_or_else(|| {
                        panic!("pool {pool_id}: the state at slot {slot} is unowned")
                    });
                    assert!(
                        pool.is_active(owner),
                        "pool {pool_id}: slot {owner} owns the state at slot {slot} and is inactive"
                    );
                } else {
                    assert_eq!(pool.state_owner(slot), None, "pool {pool_id} slot {slot}");
                    a_cut_competes_without_its_state |= pool.is_active(slot);
                }
                assert_eq!(
                    pool.is_active(slot),
                    pool.owned_states(slot) > 0,
                    "pool {pool_id} slot {slot}: a scored cut is active exactly when it owns a \
                     stored state"
                );
            }

            let mut rebuilt = pool.clone();
            rebuilt.rebuild_ownership();
            for slot in 0..pool.populated() {
                assert_eq!(
                    (
                        pool.state_owner(slot),
                        pool.state_best_value(slot).map(f64::to_bits),
                        pool.owned_states(slot)
                    ),
                    (
                        rebuilt.state_owner(slot),
                        rebuilt.state_best_value(slot).map(f64::to_bits),
                        rebuilt.owned_states(slot)
                    ),
                    "pool {pool_id} slot {slot}: the run's record differs from a rebuild"
                );
            }
        }
        assert!(
            a_cut_competes_without_its_state,
            "power: no cut whose state left is still active"
        );
    }

    /// derived: at the last run `r = 12`, so a window of 12 starts at the first
    /// slot and drops nothing.
    #[test]
    fn a_window_longer_than_the_run_changes_nothing() {
        let (unwindowed, result) = train_level1_with_lookback(None);
        let expected = SelectionFingerprint::capture(&unwindowed, &result);
        assert!(
            expected
                .cuts
                .iter()
                .any(|pool| pool.active.contains(&false)),
            "the run deactivated no cut, so a dropped state had nothing to change"
        );

        let (windowed, result) = train_level1_with_lookback(Some(WINDOW_RUN_ITERATIONS));

        for pool in &windowed.fcf.pools[1..windowed.fcf.pools.len() - 1] {
            assert_eq!(
                pool.stored_trial_states(),
                (WINDOW_RUN_ITERATIONS * FORWARD_PASSES) as usize
            );
        }
        assert_eq!(SelectionFingerprint::capture(&windowed, &result), expected);
    }

    /// derived: an interior pool receives `FORWARD_PASSES` cuts per iteration,
    /// so from iteration 4 on it has received more than this many; whether more
    /// than this many are then active is what the eviction assertion checks.
    const BUDGET_BELOW_THE_POOL_SIZE: u32 = 3 * FORWARD_PASSES;

    /// The budget clears the flag of a cut that owns states, the next selection
    /// run reactivates the owner, and the budget is applied again in that
    /// iteration. The events carry counts and no slot, so the three steps are
    /// asserted as existence over the run.
    #[test]
    fn level1_reactivates_an_owner_the_budget_evicted() {
        let (tx, rx) = mpsc::channel();
        train_configured(ITERATIONS, Some(tx), |config| {
            config.training.cut_selection.selection = Some(level1());
            config.training.cut_selection.max_active_per_stage = Some(BUDGET_BELOW_THE_POOL_SIZE);
        });
        let events: Vec<TrainingEvent> = rx.try_iter().collect();

        let power = SelectionPower::from_events(&events);
        assert!(
            power.budget_evictions > 0,
            "the budget evicted no interior cut: {power:?}"
        );
        assert!(
            power.reactivations > 0,
            "no selection run reactivated an interior cut: {power:?}"
        );
        let evicted_again_after_a_reactivation = events.iter().any(|event| match event {
            TrainingEvent::PolicyPoolSummary { pools, .. } => pools.iter().any(|record| {
                record.rows_reactivated.is_some_and(|n| n > 0)
                    && record.budget_evicted.is_some_and(|n| n > 0)
            }),
            _ => false,
        });
        assert!(
            evicted_again_after_a_reactivation,
            "no interior pool was capped again in an iteration whose selection run \
             reactivated one of its cuts"
        );
    }

    /// derived: a chain pool is owned by one node, so `node_id` is the pool's
    /// own id. Within an iteration the active rows move by the selection pass
    /// (`rows_active_after = before - deactivated + reactivated`), then by the
    /// cap (`active_after_budget = after - evicted`), and the template the next
    /// iteration loads holds the rows left active. Between iterations the active
    /// rows grow by the rows the next backward pass generates, and the last
    /// iteration's counts are the pools' own.
    #[test]
    fn pool_counts_add_up_on_every_iteration() {
        let (tx, rx) = mpsc::channel();
        let (setup, _) = train_configured(ITERATIONS, Some(tx), |config| {
            config.training.cut_selection.selection = Some(level1());
            config.training.cut_selection.max_active_per_stage = Some(BUDGET_BELOW_THE_POOL_SIZE);
        });
        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let summaries = pool_summaries(&events);
        let pools = &setup.fcf.pools;
        let interior = interior_pool_ids(&setup);
        let generated: BTreeMap<u64, u32> = events
            .iter()
            .filter_map(|event| match event {
                TrainingEvent::BackwardPassComplete {
                    iteration,
                    rows_generated,
                    ..
                } => Some((*iteration, *rows_generated)),
                _ => None,
            })
            .collect();

        assert_eq!(
            summaries.len(),
            ITERATIONS as usize,
            "one summary per iteration"
        );
        let (mut deactivated, mut reactivated, mut evicted_off_schedule) = (0, 0, 0);
        let mut final_active_before = 0_u32;
        for (iteration, records) in &summaries {
            assert_eq!(
                records.len(),
                pools.len(),
                "iteration {iteration}: one record per pool"
            );
            let on_schedule = iteration % u64::from(CHECK_FREQUENCY) == 0;
            let (mut active_before, mut final_active) = (0_u32, 0_u32);
            for (pool_id, record) in records.iter().enumerate() {
                let at = format!("iteration {iteration} pool {pool_id}");
                let is_interior = interior.contains(&pool_id);
                assert_eq!(record.pool_id as usize, pool_id, "{at}");
                assert_eq!(record.node_id, Some(pool_id as i32), "{at}");

                let selected = is_interior && on_schedule;
                assert_eq!(record.rows_deactivated.is_some(), selected, "{at}");
                assert_eq!(record.rows_reactivated.is_some(), selected, "{at}");
                assert_eq!(record.selection_time_ms.is_some(), selected, "{at}");
                assert_eq!(record.budget_evicted.is_some(), is_interior, "{at}");
                assert_eq!(record.active_after_budget.is_some(), is_interior, "{at}");

                assert_eq!(
                    record.rows_active_after + record.rows_deactivated.unwrap_or(0),
                    record.rows_active_before + record.rows_reactivated.unwrap_or(0),
                    "{at}: selection moves the active rows by its two counts"
                );
                if let (Some(evicted), Some(after_budget)) =
                    (record.budget_evicted, record.active_after_budget)
                {
                    assert_eq!(after_budget + evicted, record.rows_active_after, "{at}");
                }
                let active = record
                    .active_after_budget
                    .unwrap_or(record.rows_active_after);
                assert_eq!(record.rows_in_lp, Some(active), "{at}");

                active_before += record.rows_active_before;
                final_active += active;
                deactivated += u64::from(record.rows_deactivated.unwrap_or(0));
                reactivated += u64::from(record.rows_reactivated.unwrap_or(0));
                if !on_schedule {
                    evicted_off_schedule += u64::from(record.budget_evicted.unwrap_or(0));
                }
            }
            assert_eq!(
                active_before,
                final_active_before + generated[iteration],
                "iteration {iteration}: the active rows grow by the rows its backward pass generated"
            );
            final_active_before = final_active;
        }

        let mut selection_passes = 0;
        for event in &events {
            if let TrainingEvent::PolicySelectionComplete {
                iteration,
                rows_deactivated,
                stages_processed,
                ..
            } = event
            {
                selection_passes += 1;
                let (_, records) = summaries
                    .iter()
                    .find(|(summary_iteration, _)| summary_iteration == iteration)
                    .expect("a selection pass has a summary");
                assert_eq!(
                    *stages_processed as usize,
                    interior.len(),
                    "iteration {iteration}: the pass visits every interior pool"
                );
                assert_eq!(
                    *rows_deactivated,
                    records
                        .iter()
                        .filter_map(|record| record.rows_deactivated)
                        .sum::<u32>(),
                    "iteration {iteration}: the pass total is the sum over the pools"
                );
            }
        }
        assert_eq!(
            selection_passes,
            ITERATIONS / CHECK_FREQUENCY,
            "one selection event per scheduled iteration"
        );

        let (_, last) = summaries.last().expect("the run has iterations");
        for (pool_id, (record, pool)) in last.iter().zip(pools).enumerate() {
            assert_eq!(
                record
                    .active_after_budget
                    .unwrap_or(record.rows_active_after) as usize,
                pool.active_count(),
                "pool {pool_id}"
            );
            assert_eq!(
                record.rows_in_pool as usize,
                pool.generated(),
                "pool {pool_id}"
            );
        }

        assert!(
            deactivated > 0 && reactivated > 0 && evicted_off_schedule > 0,
            "power: deactivated {deactivated}, reactivated {reactivated}, evicted off the \
             selection schedule {evicted_off_schedule}"
        );
    }

    /// derived: an iteration clears the flag of `rows_deactivated` + `budget_evicted`
    /// rows and sets the flag of `rows_reactivated` rows, and the rows its backward
    /// pass generates join the active rows, so
    /// `cuts_active[i] + cuts_removed[i] == cuts_active[i - 1] + cuts_added[i] + reactivated[i]`
    /// with `cuts_active[0]` read as 0 (1dtoy loads no cut). The cap runs on every
    /// iteration and the selection pass on every `CHECK_FREQUENCY`-th, so an
    /// iteration off the schedule removes rows by eviction alone.
    #[test]
    fn convergence_counts_follow_the_pools() {
        let (tx, rx) = mpsc::channel();
        let (setup, result) = train_configured(ITERATIONS, Some(tx), |config| {
            config.training.cut_selection.selection = Some(level1());
            config.training.cut_selection.max_active_per_stage = Some(BUDGET_BELOW_THE_POOL_SIZE);
        });
        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let output = build_training_output(&result, &events, &setup.fcf, false);
        let summaries = pool_summaries(&events);
        let records = &output.convergence_records;

        assert_eq!(records.len(), ITERATIONS as usize);
        assert_eq!(records.len(), summaries.len());
        let mut previous_active = 0_u32;
        let mut reactivated_in_run = 0_u32;
        for (record, (iteration, pools)) in records.iter().zip(&summaries) {
            let at = format!("iteration {iteration}");
            assert_eq!(u64::from(record.iteration), *iteration, "{at}");
            let removed: u32 = pools
                .iter()
                .map(|pool| pool.rows_deactivated.unwrap_or(0) + pool.budget_evicted.unwrap_or(0))
                .sum();
            let active: u32 = pools
                .iter()
                .map(|pool| pool.active_after_budget.unwrap_or(pool.rows_active_after))
                .sum();
            let reactivated: u32 = pools
                .iter()
                .map(|pool| pool.rows_reactivated.unwrap_or(0))
                .sum();
            assert_eq!(record.cuts_removed, removed, "{at}");
            assert_eq!(record.cuts_active, active, "{at}");
            assert_eq!(
                record.cuts_active + record.cuts_removed,
                previous_active + record.cuts_added + reactivated,
                "{at}: active {} + removed {} against previous active {previous_active} \
                 + added {} + reactivated {reactivated}",
                record.cuts_active,
                record.cuts_removed,
                record.cuts_added
            );
            previous_active = record.cuts_active;
            reactivated_in_run += reactivated;
        }

        assert_eq!(
            u64::from(previous_active),
            setup.fcf.total_active_cuts() as u64,
            "the last iteration's active rows are the pools' own"
        );
        let removed_per_iteration: Vec<(u32, u32)> = records
            .iter()
            .map(|record| (record.iteration, record.cuts_removed))
            .collect();
        assert!(
            records.iter().any(|record| {
                record.iteration % CHECK_FREQUENCY != 0 && record.cuts_removed > 0
            }),
            "power: no iteration off the selection schedule removed a row by eviction; removed \
             per iteration {removed_per_iteration:?}"
        );
        assert!(
            reactivated_in_run > 0,
            "power: no row was reactivated; removed per iteration {removed_per_iteration:?}"
        );
    }

    /// derived: the cap alone runs no selection pass, so no selection field is
    /// set, and it is applied to every interior pool at every iteration.
    #[test]
    fn a_budget_alone_reports_every_pool_on_every_iteration() {
        let (tx, rx) = mpsc::channel();
        let (setup, _) = train_configured(ITERATIONS, Some(tx), |config| {
            config.training.cut_selection.max_active_per_stage = Some(BUDGET_BELOW_THE_POOL_SIZE);
        });
        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let summaries = pool_summaries(&events);
        let interior = interior_pool_ids(&setup);

        assert_eq!(
            summaries.len(),
            ITERATIONS as usize,
            "one summary per iteration"
        );
        let mut evicted = 0;
        for (iteration, records) in &summaries {
            assert_eq!(
                records.len(),
                setup.fcf.pools.len(),
                "iteration {iteration}"
            );
            for (pool_id, record) in records.iter().enumerate() {
                let at = format!("iteration {iteration} pool {pool_id}");
                assert!(
                    record.rows_deactivated.is_none()
                        && record.rows_reactivated.is_none()
                        && record.selection_time_ms.is_none(),
                    "{at}: no selection pass ran"
                );
                assert_eq!(record.rows_active_after, record.rows_active_before, "{at}");
                let is_interior = interior.contains(&pool_id);
                assert_eq!(record.budget_evicted.is_some(), is_interior, "{at}");
                assert_eq!(record.active_after_budget.is_some(), is_interior, "{at}");
                assert_eq!(
                    record.rows_in_lp,
                    Some(
                        record
                            .active_after_budget
                            .unwrap_or(record.rows_active_after)
                    ),
                    "{at}"
                );
                evicted += u64::from(record.budget_evicted.unwrap_or(0));
            }
        }
        assert!(evicted > 0, "power: the cap evicted no row");
    }

    /// derived: a lazy method loads a resident subset per solve, so no template
    /// row count is reported, and it runs no pool pass and no cap.
    #[test]
    fn a_dynamic_run_reports_every_pool_without_template_rows() {
        let (tx, rx) = mpsc::channel();
        let (setup, _) = train_with(dynamic(), false, ITERATIONS, Some(tx));
        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let summaries = pool_summaries(&events);

        assert_eq!(
            summaries.len(),
            ITERATIONS as usize,
            "one summary per iteration"
        );
        for (iteration, records) in &summaries {
            assert_eq!(
                records.len(),
                setup.fcf.pools.len(),
                "iteration {iteration}"
            );
            for (pool_id, record) in records.iter().enumerate() {
                assert!(
                    record.rows_in_lp.is_none()
                        && record.rows_deactivated.is_none()
                        && record.rows_reactivated.is_none()
                        && record.selection_time_ms.is_none()
                        && record.budget_evicted.is_none()
                        && record.active_after_budget.is_none(),
                    "iteration {iteration} pool {pool_id}: {record:?}"
                );
            }
        }
    }

    /// Pins that the solver rejects no reconstructed basis while a `level1` run
    /// with a budget deactivates, reactivates and evicts cuts. The pool shape is
    /// read once training has ended: after the selection run of the final
    /// iteration and the budget applied after it.
    #[test]
    fn a_level1_run_with_a_budget_rejects_no_reconstructed_basis() {
        let (tx, rx) = mpsc::channel();
        let (setup, result) = train_configured(ITERATIONS, Some(tx), |config| {
            config.training.cut_selection.selection = Some(level1());
            config.training.cut_selection.max_active_per_stage = Some(BUDGET_BELOW_THE_POOL_SIZE);
        });
        let events: Vec<TrainingEvent> = rx.try_iter().collect();

        let power = SelectionPower::from_events(&events);
        assert!(
            power.deactivations > 0,
            "selection deactivated no interior cut: {power:?}"
        );
        assert!(
            power.reactivations > 0,
            "selection reactivated no interior cut: {power:?}"
        );
        assert!(
            power.budget_evictions > 0,
            "the budget evicted no interior cut: {power:?}"
        );
        let pools = &setup.fcf.pools;
        assert!(
            interior_pool_ids(&setup).into_iter().any(|pool_id| {
                let pool = &pools[pool_id];
                pool.active_count() >= 2 && (0..pool.populated()).any(|slot| !pool.is_active(slot))
            }),
            "no interior pool ends the run with two or more active cuts and an inactive \
             populated slot: {power:?}"
        );

        let forward = sum_forward_deltas(&result.solver_stats_log);
        assert!(
            forward.basis_offered > 0,
            "the forward pass offered no basis"
        );
        assert_eq!(
            forward.basis_consistency_failures, 0,
            "expected 0 forward basis rejections, got {} (reconstructed bases must always be \
             accepted by the solver)",
            forward.basis_consistency_failures
        );
    }

    #[test]
    fn simulation_follows_the_cut_set_of_the_setup() {
        let (mut setup, result) = train_configured(ITERATIONS, None, |config| {
            config.training.cut_selection.selection = Some(level1());
            config.training.cut_selection.max_active_per_stage = Some(BUDGET_BELOW_THE_POOL_SIZE);
            config.simulation.enabled = true;
            config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 4 });
        });
        let pools = &setup.fcf.pools;
        assert!(
            interior_pool_ids(&setup)
                .into_iter()
                .any(|pool_id| pools[pool_id].count_in(CutSet::All) > pools[pool_id].active_count()),
            "no interior pool holds a cut outside its active cuts"
        );
        let frozen_templates = result.frozen_templates.as_deref();

        setup.simulation_cut_set = CutSet::All;
        let (all, _) = simulate_with(&setup, &result, frozen_templates);
        setup.simulation_cut_set = CutSet::Active;
        let (active, _) = simulate_with(&setup, &result, frozen_templates);

        assert_ne!(
            bitwise(&all),
            bitwise(&active),
            "simulating every cut and simulating the active cuts gave the same results"
        );
    }

    const EXPORT_RUN_ITERATIONS: u32 = 3;

    fn level1() -> SelectionMethod {
        SelectionMethod::Level1 {
            check_frequency: positive(CHECK_FREQUENCY),
            lookback_iterations: None,
        }
    }

    fn dynamic() -> SelectionMethod {
        SelectionMethod::Dynamic {
            start_iteration: positive(2),
            seed_window: 5,
            candidate_recency: None,
            max_added_per_round: positive(10),
            violation_tolerance: None,
        }
    }

    /// An absent `violation_tolerance` resolves, in each phase, to the primal
    /// feasibility tolerance of that phase's own profile. A tolerance of 1 leaves
    /// no candidate violated, so a lazy solve ends on its seed after one LP solve,
    /// while a tight one appends rows and re-solves: the phase with the tight
    /// profile makes more LP solves, and swapping the two profiles swaps the
    /// phases. Per-phase solver overrides are `highs`-only.
    #[cfg(feature = "highs")]
    #[test]
    fn each_phase_resolves_a_dynamic_violation_tolerance_from_its_own_profile() {
        const TIGHT: f64 = 1e-9;
        const NEVER_VIOLATED: f64 = 1.0;

        let case_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/deterministic/d43-storage-only-cut");
        let profile = |tolerance: f64| -> novomodelo_io::config::PhaseSolverProfileConfig {
            serde_json::from_value(serde_json::json!({ "primal_feasibility_tolerance": tolerance }))
                .expect("a profile with one tolerance parses")
        };
        let lp_solves = |forward: f64, backward: f64| {
            let mut setup = super::common::fresh_setup_with_openings(&case_dir, 5, |config| {
                config.training.selection = Some(TrainingSelection::sampled(4));
                config.training.stopping_rules =
                    Some(vec![StoppingRuleConfig::IterationLimit { limit: 10 }]);
                config.training.cut_selection.selection = Some(SelectionMethod::Dynamic {
                    start_iteration: positive(2),
                    seed_window: 0,
                    candidate_recency: None,
                    max_added_per_round: positive(10),
                    violation_tolerance: None,
                });
                config.training.solver.forward = Some(profile(forward));
                config.training.solver.backward = Some(profile(backward));
            });
            let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
            let outcome = setup
                .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
                .expect("train must return Ok");
            assert!(outcome.error.is_none(), "{:?}", outcome.error);
            let phase = |name: &str| {
                outcome
                    .result
                    .solver_stats_log
                    .iter()
                    .filter(|entry| entry.phase == name)
                    .map(|entry| entry.delta.lp_solves)
                    .sum::<u64>()
            };
            (phase("forward"), phase("backward"))
        };

        let (forward_seed_only, backward_re_solving) = lp_solves(NEVER_VIOLATED, TIGHT);
        let (forward_re_solving, backward_seed_only) = lp_solves(TIGHT, NEVER_VIOLATED);
        assert!(
            forward_seed_only < forward_re_solving,
            "the forward phase resolves its own profile: {forward_seed_only} against {forward_re_solving}"
        );
        assert!(
            backward_seed_only < backward_re_solving,
            "the backward phase resolves its own profile: {backward_seed_only} against {backward_re_solving}"
        );
    }

    /// The pool of the study's root, which selection never scores.
    fn root_pool_id(setup: &StudySetup) -> usize {
        let graph = &setup.inputs.node_graph;
        graph
            .nodes
            .iter()
            .zip(graph.successors.iter())
            .find(|(node, successors)| node.stage == StageIdx(0) && !successors.is_empty())
            .map(|(node, _)| node.pool_id)
            .expect("the study must have a root that generates cuts")
    }

    /// derived: a chain pool receives `FORWARD_PASSES` cuts per iteration, so a
    /// pool that trims nothing stores one state per generated cut. Every pool that
    /// receives cuts stores, the root's included; the terminal pool receives none.
    fn assert_every_cut_generating_pool_stores_every_trial_state(
        setup: &StudySetup,
        iterations: u32,
    ) {
        let interior = interior_pool_ids(setup);
        assert!(!interior.is_empty(), "the run must have an interior pool");
        let root = root_pool_id(setup);
        for pool_id in interior.into_iter().chain([root]) {
            let pool = &setup.fcf.pools[pool_id];
            assert!(pool.stores_trial_states(), "pool {pool_id} stores no state");
            assert_eq!(
                pool.stored_trial_states(),
                (iterations * FORWARD_PASSES) as usize,
                "pool {pool_id}: one stored state per generated cut"
            );
        }
        let terminal = setup
            .inputs
            .node_graph
            .terminal_pool(setup.num_stages())
            .expect("the study has a terminal pool");
        assert!(
            !setup.fcf.pools[terminal].stores_trial_states(),
            "the terminal pool receives no cut and stores no state"
        );
    }

    #[test]
    fn a_dynamic_run_with_exported_states_stores_every_trial_state() {
        let (setup, _) = train_with(dynamic(), true, EXPORT_RUN_ITERATIONS, None);
        assert_every_cut_generating_pool_stores_every_trial_state(&setup, EXPORT_RUN_ITERATIONS);
    }

    #[test]
    fn a_level1_run_with_exported_states_keeps_every_trial_state() {
        let (setup, _) = train_with(level1(), true, ITERATIONS, None);
        assert_every_cut_generating_pool_stores_every_trial_state(&setup, ITERATIONS);
    }

    /// derived: `level1` stores in the pools it selects over, which exclude the
    /// root's, and `exports.states` alone adds the root.
    #[test]
    fn level1_without_exported_states_stores_in_the_interior_pools_only() {
        let (setup, _) = train_with(level1(), false, EXPORT_RUN_ITERATIONS, None);
        assert!(!setup.fcf.pools[root_pool_id(&setup)].stores_trial_states());
        let interior = interior_pool_ids(&setup);
        assert!(!interior.is_empty(), "the run must have an interior pool");
        for pool_id in interior {
            assert!(
                setup.fcf.pools[pool_id].stores_trial_states(),
                "pool {pool_id}"
            );
        }
    }

    fn slots_with_recorded_binding(setup: &StudySetup) -> usize {
        setup
            .fcf
            .pools
            .iter()
            .map(|pool| {
                (0..pool.populated())
                    .filter(|&slot| pool.metadata(slot).active_count > 0)
                    .count()
            })
            .sum()
    }

    /// Binding activity has two readers, the budget's eviction key and the
    /// `dynamic` seed window; a run that configures neither records none.
    #[test]
    fn binding_activity_is_recorded_only_for_a_reader() {
        let (no_reader, _) = train_with(level1(), false, ITERATIONS, None);
        let pools = &no_reader.fcf.pools;
        assert!(
            pools.iter().any(|pool| pool.populated() > 0),
            "the level1 run must generate cuts"
        );
        assert_eq!(
            slots_with_recorded_binding(&no_reader),
            0,
            "level1 without a budget has no reader, so no slot may record binding"
        );
        for (pool_id, pool) in pools.iter().enumerate() {
            for slot in 0..pool.populated() {
                let metadata = pool.metadata(slot);
                assert_eq!(
                    metadata.last_active_iter, metadata.iteration_generated,
                    "pool {pool_id} slot {slot}: the activity clock must stay at the generating iteration"
                );
            }
        }

        let (budget_only, budget_only_result) = train_configured(ITERATIONS, None, |config| {
            config.training.cut_selection.max_active_per_stage = Some(BUDGET_NO_POOL_REACHES);
        });
        for (pool_id, pool) in budget_only.fcf.pools.iter().enumerate() {
            assert_eq!(
                pool.active_count(),
                pool.populated(),
                "pool {pool_id}: the budget must evict nothing"
            );
        }
        assert!(
            slots_with_recorded_binding(&budget_only) > 0,
            "a budget reads binding activity, so the run must record it"
        );

        // A budget that evicts nothing differs from no budget only in recording
        // binding activity, so the two runs must produce the same cuts and bounds.
        let (plain, plain_result) = train_configured(ITERATIONS, None, |_| {});
        assert_eq!(slots_with_recorded_binding(&plain), 0);
        let recording = SelectionFingerprint::capture(&budget_only, &budget_only_result);
        let not_recording = SelectionFingerprint::capture(&plain, &plain_result);
        assert_eq!(recording.cuts, not_recording.cuts);
        assert_eq!(recording.provenance, not_recording.provenance);
        assert_eq!(recording.bounds, not_recording.bounds);

        let (dynamic_run, _) = train_with(dynamic(), false, ITERATIONS, None);
        assert!(
            slots_with_recorded_binding(&dynamic_run) > 0,
            "the dynamic seed window reads binding activity, so the run must record it"
        );
    }

    const SOURCE_ITERATIONS: u32 = 6;
    const WARM_START_ITERATIONS: u32 = 4;

    fn select_level1(config: &mut Config) {
        config.training.cut_selection.selection = Some(level1());
    }

    /// Trains a source run, writes its checkpoint with the production writer and
    /// reads it back with the production reader into the load of a fresh setup.
    fn load_checkpoint(
        source_configure: impl FnOnce(&mut Config),
        kind: FullFcfLoadKind,
    ) -> (StudySetup, CheckedFullFcfLoad, StudySetup) {
        load_checkpoint_between(
            SOURCE_ITERATIONS,
            source_configure,
            WARM_START_ITERATIONS,
            select_level1,
            kind,
        )
    }

    fn load_checkpoint_between(
        source_iterations: u32,
        source_configure: impl FnOnce(&mut Config),
        loading_iterations: u32,
        loading_configure: impl FnOnce(&mut Config),
        kind: FullFcfLoadKind,
    ) -> (StudySetup, CheckedFullFcfLoad, StudySetup) {
        let (mut source, system) = build_setup(source_iterations, source_configure);
        let result = train_setup(&mut source, source_iterations, None);

        let output = TempDir::new().expect("tempdir");
        let policy_dir = output.path().join(&source.policy_path);
        std::fs::create_dir_all(&policy_dir).expect("policy dir");
        let params = CheckpointParams {
            max_iterations: source.loop_params.max_iterations,
            forward_passes: source.loop_params.forward_passes,
            seed: source.loop_params.seed,
        };
        write_checkpoint(&policy_dir, &source, &system, &result, &params)
            .expect("write_checkpoint must succeed");

        let (setup, _) = build_setup(loading_iterations, loading_configure);
        let policy_dir =
            locate_policy_dir(kind, output.path(), &setup).expect("the policy must be found");
        let checked = check_full_fcf_load(kind, &policy_dir, &system, &setup, &mut |_| {})
            .expect("the checkpoint must load");
        (source, checked, setup)
    }

    /// The role and activity flag of every loaded slot of every pool, and the
    /// setup after a `level1` run warm-started from a `source_configure` source.
    fn warm_start_level1_run(
        source_configure: impl FnOnce(&mut Config),
    ) -> (Vec<Vec<(SlotRole, bool)>>, StudySetup) {
        let (_, checked, mut setup) = load_checkpoint(source_configure, FullFcfLoadKind::WarmStart);
        checked.apply_to_training(&mut setup);
        let loaded: Vec<Vec<(SlotRole, bool)>> = setup
            .fcf
            .pools
            .iter()
            .map(|pool| {
                (0..pool.populated())
                    .map(|slot| (pool.role(slot), pool.is_active(slot)))
                    .collect()
            })
            .collect();
        train_setup(&mut setup, WARM_START_ITERATIONS, None);
        (loaded, setup)
    }

    #[test]
    fn a_warm_started_scored_cut_is_selected_like_a_generated_one() {
        let (loaded, setup) = warm_start_level1_run(select_level1);

        let mut loaded_scored = 0;
        let mut flipped = 0;
        for (pool_id, slots) in loaded.iter().enumerate() {
            let pool = &setup.fcf.pools[pool_id];
            for (slot, &(role, was_active)) in slots.iter().enumerate() {
                assert!(
                    pool.is_prefix_slot(slot),
                    "pool {pool_id} slot {slot}: a loaded cut stays a prefix cut"
                );
                loaded_scored += usize::from(role.scored);
                flipped += usize::from(pool.is_active(slot) != was_active);
            }
        }
        let loaded_in_interior_pools: usize = interior_pool_ids(&setup)
            .into_iter()
            .map(|pool_id| loaded[pool_id].len())
            .sum();

        assert!(loaded_in_interior_pools > 0, "the source must hold cuts");
        assert_eq!(
            loaded_scored, loaded_in_interior_pools,
            "the cuts of the pools that stored states are the scored ones, as written and read back"
        );
        assert!(
            flipped > 0,
            "no loaded cut was deactivated or reactivated by the warm-started run"
        );
    }

    #[test]
    fn a_warm_started_unscored_cut_keeps_its_flag() {
        let (loaded, setup) = warm_start_level1_run(|_| {});

        let mut loaded_cuts = 0;
        for (pool_id, slots) in loaded.iter().enumerate() {
            let pool = &setup.fcf.pools[pool_id];
            for (slot, &(role, was_active)) in slots.iter().enumerate() {
                loaded_cuts += 1;
                assert!(!role.scored, "pool {pool_id} slot {slot}");
                assert!(pool.is_prefix_slot(slot), "pool {pool_id} slot {slot}");
                assert_eq!(
                    pool.is_active(slot),
                    was_active,
                    "pool {pool_id} slot {slot}: a loaded cut that was never scored keeps its flag"
                );
            }
        }
        let deactivated_generated_cuts: usize = interior_pool_ids(&setup)
            .into_iter()
            .map(|pool_id| {
                let pool = &setup.fcf.pools[pool_id];
                (0..pool.populated())
                    .filter(|&slot| {
                        pool.role(slot).origin == SlotOrigin::Generated && !pool.is_active(slot)
                    })
                    .count()
            })
            .sum();

        assert!(loaded_cuts > 0, "the source must hold cuts");
        assert!(
            deactivated_generated_cuts > 0,
            "selection deactivated no generated cut, so it had no power over the loaded ones"
        );
    }

    #[test]
    fn a_simulation_only_load_holds_the_cuts_training_all_held() {
        let (source, checked, _) = load_checkpoint(select_level1, FullFcfLoadKind::SimulationOnly);
        let (loaded, _) = checked.into_simulation_policy();

        let counts = |fcf: &FutureCostFunction| -> Vec<(usize, usize)> {
            fcf.pools
                .iter()
                .map(|pool| (pool.count_in(CutSet::All), pool.active_count()))
                .collect()
        };
        let source_counts = counts(&source.fcf);
        assert!(
            source_counts.iter().any(|&(all, active)| all > active),
            "the source must hold a deactivated cut"
        );
        assert_eq!(counts(&loaded), source_counts);
    }

    fn level1_within(lookback: Option<u32>) -> impl Fn(&mut Config) + Copy {
        move |config: &mut Config| {
            config.training.cut_selection.selection = Some(SelectionMethod::Level1 {
                check_frequency: positive(CHECK_FREQUENCY),
                lookback_iterations: lookback.and_then(NonZeroU32::new),
            });
        }
    }

    /// The pool's roles and stored states, with the ownership record a rebuild
    /// computes from them.
    fn ownership_after_a_rebuild(pool: &CutPool) -> PoolOwnership {
        let mut rebuilt = pool.clone();
        rebuilt.rebuild_ownership();
        let slots = || 0..pool.populated();
        PoolOwnership {
            roles: slots().map(|slot| pool.role(slot)).collect(),
            trial_state_bits: slots()
                .map(|slot| pool.trial_state(slot).map(bits))
                .collect(),
            best_value_bits: slots()
                .map(|slot| rebuilt.state_best_value(slot).map(f64::to_bits))
                .collect(),
            owner: slots().map(|slot| rebuilt.state_owner(slot)).collect(),
            owned_states: slots().map(|slot| rebuilt.owned_states(slot)).collect(),
        }
    }

    /// derived: a run of 5 iterations at 2 passes writes 10 slots per interior
    /// pool, and checks every 2 iterations, so its last selection run is at
    /// iteration 4, before the checkpoint, which the rebuild brings up to date.
    /// A window of 2 has dropped the states of slots 0 to 3 by then.
    #[test]
    fn a_resumed_level1_pool_holds_the_states_and_record_of_the_interrupted_run() {
        const STOP: u32 = 5;
        for (lookback, stored) in [(None, 10), (Some(2), 6)] {
            let configure = level1_within(lookback);
            let (interrupted, checked, mut resumed) =
                load_checkpoint_between(STOP, configure, STOP, configure, FullFcfLoadKind::Resume);
            checked.apply_to_training(&mut resumed);
            train_setup(&mut resumed, STOP, None);

            let pool_ids = interior_pool_ids(&interrupted);
            assert!(!pool_ids.is_empty(), "the run must have an interior pool");
            for pool_id in pool_ids {
                let (before, after) =
                    (&interrupted.fcf.pools[pool_id], &resumed.fcf.pools[pool_id]);
                assert_eq!(
                    before.stored_trial_states(),
                    stored,
                    "lookback {lookback:?} pool {pool_id}: power: the states the run held"
                );
                assert_eq!(
                    ownership_after_a_rebuild(after),
                    ownership_after_a_rebuild(before),
                    "lookback {lookback:?} pool {pool_id}"
                );
            }
        }
    }

    const AGED_OUT_SOURCE_ITERATIONS: u32 = 8;
    const SOURCE_WINDOW: u32 = 2;

    /// derived: a source of 8 iterations at 2 passes writes 16 slots per interior
    /// pool, and its last selection run, at iteration 8, keeps the states of the
    /// last 2 iterations, slots 12 to 15: the other 12 scored cuts are written
    /// with no row.
    #[test]
    fn a_warm_started_cut_whose_state_aged_out_competes_at_the_new_states() {
        let (source, checked, mut setup) = load_checkpoint_between(
            AGED_OUT_SOURCE_ITERATIONS,
            level1_within(Some(SOURCE_WINDOW)),
            WARM_START_ITERATIONS,
            level1_within(None),
            FullFcfLoadKind::WarmStart,
        );
        checked.apply_to_training(&mut setup);
        train_setup(&mut setup, WARM_START_ITERATIONS, None);

        let (mut owning, mut inactive_and_owning_none) = (0, 0);
        for pool_id in interior_pool_ids(&setup) {
            let (before, after) = (&source.fcf.pools[pool_id], &setup.fcf.pools[pool_id]);
            let loaded = 0..before.populated();
            let aged_out: Vec<usize> = loaded
                .clone()
                .filter(|&slot| before.role(slot).scored && before.trial_state(slot).is_none())
                .collect();
            assert!(
                !aged_out.is_empty(),
                "pool {pool_id}: power: the source wrote no scored cut without a row"
            );
            for slot in loaded {
                assert_eq!(
                    after.trial_state(slot).map(bits),
                    before.trial_state(slot).map(bits),
                    "pool {pool_id} slot {slot}: a loaded state is restored where it was"
                );
            }
            for slot in aged_out {
                owning += usize::from(after.owned_states(slot) > 0);
                inactive_and_owning_none +=
                    usize::from(!after.is_active(slot) && after.owned_states(slot) == 0);
            }
        }
        assert!(
            owning > 0,
            "no cut whose state aged out owns a stored state"
        );
        assert!(
            inactive_and_owning_none > 0,
            "every cut whose state aged out owns a state"
        );
    }
}

mod trial_state_store {
    //! The state each scored cut was computed at, stored by slot. Every run gives
    //! `level1` a `check_frequency` above the iteration limit.

    use std::collections::BTreeSet;
    use std::path::Path;

    use novomodelo_io::Config;
    use novomodelo_io::config::{SelectionMethod, StoppingRuleConfig, TrainingSelection};
    use novomodelo_sddp::StudySetup;
    use novomodelo_sddp::cut::SlotOrigin;
    use novomodelo_sddp::test_support::{k_fan_setup, oracle_chain_setup_with_selection};
    use novomodelo_solver::ActiveSolver;

    use super::common::selection_fingerprint::interior_pool_ids;
    use super::common::{StubComm, fresh_setup_with, fresh_setup_with_openings, positive};

    const ITERATIONS: u32 = 6;
    const UNIFORM_CASE: &str = "../../examples/1dtoy";
    const NON_UNIFORM_CASE: &str = "../../examples/deterministic/d43-storage-only-cut";
    const NON_UNIFORM_OPENINGS: u32 = 5;

    fn level1_without_a_selection_run() -> SelectionMethod {
        SelectionMethod::Level1 {
            check_frequency: positive(ITERATIONS + 1),
            lookback_iterations: None,
        }
    }

    fn sampled(
        forward_passes: u32,
        selection: Option<SelectionMethod>,
    ) -> impl FnOnce(&mut Config) {
        move |config| {
            config.training.selection = Some(TrainingSelection::sampled(forward_passes));
            config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
                limit: ITERATIONS,
            }]);
            config.training.cut_selection.selection = selection;
        }
    }

    fn train(setup: &mut StudySetup) {
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "expected no training error, got: {:?}",
            outcome.error
        );
    }

    /// Checks a chain run whose position of a cut in its pool is its slot: every
    /// interior pool holds, at each generated slot and nowhere else, a state at
    /// the pool's projected dimension, none of the iterations' states are
    /// trimmed, and every other pool stores nothing. Returns the number of
    /// stored states.
    fn assert_stored_states_sit_at_the_generated_slots(setup: &StudySetup) -> usize {
        let training_ctx = setup.training_ctx();
        let interior = interior_pool_ids(setup);
        let mut stored = 0;
        for (pool_id, pool) in setup.fcf.pools.iter().enumerate() {
            if !interior.contains(&pool_id) {
                assert!(
                    !pool.stores_trial_states(),
                    "pool {pool_id}: only an interior pool stores states"
                );
                continue;
            }
            assert!(pool.stores_trial_states(), "pool {pool_id}");
            assert_eq!(pool.slot_base, 0, "pool {pool_id}");
            assert_eq!(
                pool.generated(),
                ITERATIONS as usize * pool.visit_stride as usize,
                "pool {pool_id}: every iteration's cuts"
            );
            let layout = &training_ctx.cut_state_layouts[pool_id];
            assert_eq!(pool.state_dimension, layout.n_slots(), "pool {pool_id}");
            for slot in 0..pool.capacity {
                let role = pool.role(slot);
                match (pool.trial_state(slot), role.origin == SlotOrigin::Generated) {
                    (Some(row), true) => {
                        assert!(role.scored, "pool {pool_id} slot {slot}");
                        assert_eq!(row.len(), layout.n_slots(), "pool {pool_id} slot {slot}");
                    }
                    (None, false) => {}
                    (Some(_), false) => {
                        panic!(
                            "pool {pool_id} slot {slot}: a state is stored with no generated cut"
                        )
                    }
                    (None, true) => {
                        panic!("pool {pool_id} slot {slot}: a generated cut has no state")
                    }
                }
            }
            assert_eq!(
                pool.stored_trial_states(),
                pool.generated(),
                "pool {pool_id}"
            );
            stored += pool.stored_trial_states();
        }
        stored
    }

    #[test]
    fn a_level1_run_stores_the_trial_state_of_every_generated_cut() {
        let mut setup = fresh_setup_with(
            Path::new(UNIFORM_CASE),
            sampled(2, Some(level1_without_a_selection_run())),
        );
        train(&mut setup);

        let stored = assert_stored_states_sit_at_the_generated_slots(&setup);

        assert!(stored > 0, "the run must generate cuts in an interior pool");
    }

    #[test]
    fn a_level1_run_stores_states_at_each_pools_projected_dimension() {
        let mut setup = fresh_setup_with_openings(
            Path::new(NON_UNIFORM_CASE),
            NON_UNIFORM_OPENINGS,
            sampled(4, Some(level1_without_a_selection_run())),
        );
        let dimensions: BTreeSet<usize> = interior_pool_ids(&setup)
            .iter()
            .map(|&pool_id| setup.fcf.pools[pool_id].state_dimension)
            .collect();
        assert!(
            dimensions.len() > 1,
            "the interior pools must project different cut-state dimensions, got {dimensions:?}"
        );
        train(&mut setup);

        let stored = assert_stored_states_sit_at_the_generated_slots(&setup);

        assert!(stored > 0, "the run must generate cuts in an interior pool");
    }

    #[test]
    fn an_enumerated_level1_run_stores_one_trial_state_per_cut() {
        let mut setup =
            oracle_chain_setup_with_selection(ITERATIONS, level1_without_a_selection_run());
        train(&mut setup);

        let stored = assert_stored_states_sit_at_the_generated_slots(&setup);

        assert_eq!(
            stored, ITERATIONS as usize,
            "one interior pool, one cut per iteration"
        );
    }

    #[test]
    fn a_sampled_fan_stores_only_each_nodes_own_trial_states() {
        const ITERATIONS: usize = 3;
        let mut fixture = k_fan_setup(8, 6, ITERATIONS as u32);
        let forward_passes = fixture.forward_passes as usize;
        let fan = interior_pool_ids(&fixture.setup);
        assert_eq!(fan.len(), fixture.k);
        for &pool_id in &fan {
            fixture.setup.fcf.pools[pool_id].enable_trial_states();
        }
        train(&mut fixture.setup);

        let setup = &fixture.setup;
        let layout = &setup.training_ctx().cut_state_layouts[fan[0]];
        let mut stored = 0;
        let mut some_pool_holds_fewer_than_the_level = false;
        let mut vacant_below_the_bound = false;
        for &pool_id in &fan {
            let pool = &setup.fcf.pools[pool_id];
            assert_eq!(pool.state_dimension, layout.n_slots(), "pool {pool_id}");
            for slot in 0..pool.capacity {
                let origin = pool.role(slot).origin;
                assert_eq!(
                    pool.trial_state(slot).is_some(),
                    origin == SlotOrigin::Generated,
                    "pool {pool_id} slot {slot} ({origin:?})"
                );
                vacant_below_the_bound |= origin == SlotOrigin::Vacant && slot < pool.populated();
            }
            stored += pool.stored_trial_states();
            some_pool_holds_fewer_than_the_level |=
                pool.stored_trial_states() < forward_passes * ITERATIONS;
        }
        assert!(
            vacant_below_the_bound,
            "power: some fan pool must hold a vacant slot below its slot bound"
        );
        assert_eq!(stored, forward_passes * ITERATIONS);
        assert!(
            some_pool_holds_fewer_than_the_level,
            "every fan pool stores the states of every trial"
        );

        for iteration in 1..=ITERATIONS as u64 {
            let held: usize = fan
                .iter()
                .map(|&pool_id| {
                    let pool = &setup.fcf.pools[pool_id];
                    (0..pool.populated())
                        .filter(|&slot| {
                            pool.role(slot).origin == SlotOrigin::Generated
                                && pool.metadata(slot).iteration_generated == iteration
                                && pool.trial_state(slot).is_some()
                        })
                        .count()
                })
                .sum();
            assert_eq!(
                held, forward_passes,
                "iteration {iteration}: each trial's state is stored in exactly one fan pool"
            );
        }
    }

    fn without_level1() -> [Option<SelectionMethod>; 2] {
        [
            None,
            Some(SelectionMethod::Dynamic {
                start_iteration: positive(2),
                seed_window: 5,
                candidate_recency: None,
                max_added_per_round: positive(10),
                violation_tolerance: None,
            }),
        ]
    }

    #[test]
    fn a_run_without_level1_stores_no_trial_state() {
        for selection in without_level1() {
            let label = format!("{selection:?}");
            let mut setup = fresh_setup_with(Path::new(UNIFORM_CASE), sampled(2, selection));
            train(&mut setup);

            let mut generated = 0;
            for (pool_id, pool) in setup.fcf.pools.iter().enumerate() {
                assert!(!pool.stores_trial_states(), "{label}: pool {pool_id}");
                assert_eq!(pool.stored_trial_states(), 0, "{label}: pool {pool_id}");
                for slot in 0..pool.populated() {
                    let role = pool.role(slot);
                    assert!(!role.scored, "{label}: pool {pool_id} slot {slot}");
                    generated += usize::from(role.origin == SlotOrigin::Generated);
                }
            }
            assert!(generated > 0, "{label}: the run must generate cuts");
        }
    }

    /// derived: a pool that receives cuts holds generated cuts, and with
    /// `exports.states` it stores the state of each whatever the selection method.
    #[test]
    fn exported_states_make_every_pool_that_receives_cuts_store_without_level1() {
        for selection in without_level1() {
            let label = format!("{selection:?}");
            let mut setup = fresh_setup_with(Path::new(UNIFORM_CASE), sampled(2, selection));
            setup.set_export_states(true);
            train(&mut setup);

            let mut storing = 0;
            for (pool_id, pool) in setup.fcf.pools.iter().enumerate() {
                let receives_cuts = pool.generated() > 0;
                assert_eq!(
                    pool.stores_trial_states(),
                    receives_cuts,
                    "{label}: pool {pool_id}"
                );
                assert_eq!(
                    pool.stored_trial_states(),
                    pool.generated(),
                    "{label}: pool {pool_id}"
                );
                for slot in 0..pool.populated() {
                    assert!(
                        pool.role(slot).scored,
                        "{label}: pool {pool_id} slot {slot}"
                    );
                }
                storing += usize::from(receives_cuts);
            }
            assert!(storing > 1, "{label}: the root and an interior pool store");
        }
    }
}

mod hybrid_reconstruction {
    //! Integration smoke for the slot-identity basis-reconstruction path.

    use novomodelo_sddp::basis_reconstruct::{
        ReconstructionStats, ReconstructionTarget, reconstruct_basis,
    };
    use novomodelo_sddp::setup::NodeId;
    use novomodelo_sddp::workspace::CapturedBasis;
    use novomodelo_solver::Basis;
    use novomodelo_solver::BasisStatus::{Basic as B, Lower as L};

    /// All columns are `BASIC` so the column block does not perturb the test focus.
    fn make_stored(
        base_rows: usize,
        num_cols: usize,
        slots: &[u32],
        cut_statuses: &[novomodelo_solver::BasisStatus],
    ) -> CapturedBasis {
        assert_eq!(slots.len(), cut_statuses.len());
        let total_rows = base_rows + cut_statuses.len();
        let mut cb = CapturedBasis::new(num_cols, total_rows, base_rows, slots.len(), NodeId(0));
        cb.basis.row_status.clear();
        cb.basis.row_status.resize(base_rows, B);
        cb.basis.row_status.extend_from_slice(cut_statuses);
        cb.basis.col_status.clear();
        cb.basis.col_status.resize(num_cols, B);
        cb.cut_row_slots.extend_from_slice(slots);
        cb
    }

    #[test]
    fn mixed_case_5_rows() {
        let stored = make_stored(2, 3, &[10, 20, 30, 40], &[L, B, L, B]);
        let cuts: Vec<(usize, f64, Vec<f64>)> = vec![
            (10, 0.0, vec![0.0, 0.0]),
            (25, 0.0, vec![0.0, 0.0]),
            (30, 0.0, vec![0.0, 0.0]),
            (45, 0.0, vec![0.0, 0.0]),
            (50, 0.0, vec![0.0, 0.0]),
        ];
        let target = ReconstructionTarget {
            base_row_count: 2,
            num_cols: 3,
        };
        let mut out = Basis::new(0, 0);
        let mut lookup: Vec<Option<u32>> = vec![None; 64];

        let stats = reconstruct_basis(
            &stored,
            target,
            cuts.iter().map(|(s, i, c)| (*s, *i, c.as_slice())),
            &mut out,
            &mut lookup,
        );

        assert_eq!(
            stats,
            ReconstructionStats {
                preserved: 2,
                new_slack: 3,
            },
            "preserved={{10, 30}} (2), new_slack={{25, 45, 50}} (3)",
        );
        assert_eq!(out.row_status.len(), 7, "2 template + 5 cut rows");
        assert_eq!(&out.row_status[..2], &[B, B], "template rows preserved");
        assert_eq!(out.row_status[2], L, "slot 10 → stored LOWER");
        assert_eq!(out.row_status[3], B, "slot 25 → new → BASIC");
        assert_eq!(out.row_status[4], L, "slot 30 → stored LOWER");
        assert_eq!(out.row_status[5], B, "slot 45 → new → BASIC");
        assert_eq!(out.row_status[6], B, "slot 50 → new → BASIC");
    }

    #[test]
    fn all_preserved() {
        let stored = make_stored(1, 2, &[10, 20, 30], &[L, B, L]);
        let cuts: Vec<(usize, f64, Vec<f64>)> = vec![
            (10, 0.0, vec![0.0]),
            (20, 0.0, vec![0.0]),
            (30, 0.0, vec![0.0]),
        ];
        let target = ReconstructionTarget {
            base_row_count: 1,
            num_cols: 2,
        };
        let mut out = Basis::new(0, 0);
        let mut lookup: Vec<Option<u32>> = vec![None; 64];

        let stats = reconstruct_basis(
            &stored,
            target,
            cuts.iter().map(|(s, i, c)| (*s, *i, c.as_slice())),
            &mut out,
            &mut lookup,
        );

        assert_eq!(
            stats,
            ReconstructionStats {
                preserved: 3,
                new_slack: 0,
            },
        );
        assert_eq!(&out.row_status[1..], &[L, B, L]);
    }

    #[test]
    fn all_new() {
        let stored = make_stored(1, 2, &[], &[]);
        let cuts: Vec<(usize, f64, Vec<f64>)> = vec![
            (5, 0.0, vec![0.0]),
            (6, 0.0, vec![0.0]),
            (7, 0.0, vec![0.0]),
        ];
        let target = ReconstructionTarget {
            base_row_count: 1,
            num_cols: 2,
        };
        let mut out = Basis::new(0, 0);
        let mut lookup: Vec<Option<u32>> = vec![None; 64];

        let stats = reconstruct_basis(
            &stored,
            target,
            cuts.iter().map(|(s, i, c)| (*s, *i, c.as_slice())),
            &mut out,
            &mut lookup,
        );

        assert_eq!(
            stats,
            ReconstructionStats {
                preserved: 0,
                new_slack: 3,
            },
        );
        assert_eq!(&out.row_status[1..], &[B, B, B]);
    }
}

mod warm_start {
    //! Warm-start training: a run resumed from saved cuts reuses them
    //! (`prefix_len() > 0`) and yields a lower bound no worse than fresh training.
    use novomodelo_io::constraints::ScenarioLayer;

    use std::path::Path;

    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_io::config::StoppingRuleConfig;
    use novomodelo_io::output::policy::{read_policy_checkpoint, write_policy_checkpoint};
    use novomodelo_io::test_support::producer_block_defaults;
    use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadKind, LoadedSlotMap};
    use novomodelo_sddp::{
        FutureCostFunction, LoadedPolicy, SolverStatsDelta, StoredBasisMisfit, StudySetup,
        build_basis_cache_from_checkpoint, hydro_models::prepare_hydro_models,
        setup::prepare_stochastic,
    };
    use novomodelo_solver::ActiveSolver;

    use super::ascending_stage_end_dates;
    use super::common::StubComm;

    fn d01_case_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("examples/deterministic/d01-thermal-dispatch")
    }

    fn write_test_checkpoint(
        policy_dir: &Path,
        setup: &StudySetup,
        result: &novomodelo_sddp::TrainingResult,
        seed: u64,
    ) {
        use novomodelo_sddp::policy_export::{
            BindingCounters, build_basis_store_entries, build_stage_basis_records,
            build_stage_cut_records, build_stage_cuts_payloads, convert_basis_store,
        };
        let fcf = &setup.fcf;
        let stage_records = build_stage_cut_records(fcf, BindingCounters::Omitted).expect("export");
        let stage_manifests: Vec<Vec<novomodelo_io::EntitySlot>> =
            vec![Vec::new(); fcf.pools.len()];
        let study_stage_ids: Vec<i32> = (0..fcf.pools.len() as i32).collect();
        let study_stage_end_dates = ascending_stage_end_dates(fcf.pools.len());
        let stage_cuts = build_stage_cuts_payloads(
            fcf,
            &setup.inputs.node_graph,
            &study_stage_ids,
            &study_stage_end_dates,
            1_000_000.0,
            &stage_records,
            &stage_manifests,
        );
        let basis_statuses = convert_basis_store(&result.checkpoint_bases);
        let basis_entries = build_basis_store_entries(&result.checkpoint_bases, &basis_statuses);
        let stage_bases =
            build_stage_basis_records(&basis_entries, result.iterations).expect("bases");
        let warm_start_counts: Vec<u32> = fcf.pools.iter().map(|p| p.prefix_len() as u32).collect();
        let metadata = novomodelo_sddp::test_support::checkpoint_metadata(
            fcf.pools.len() as u32,
            setup.build_graph_manifest(),
            novomodelo_io::ProducerBlock {
                completed_iterations: result.iterations as u32,
                final_lower_bound: result.final_lb,
                best_upper_bound: Some(result.final_ub),
                max_iterations: setup.loop_params.max_iterations as u32,
                forward_passes: setup.loop_params.forward_passes,
                warm_start_cuts: warm_start_counts.iter().copied().max().unwrap_or(0),
                warm_start_counts,
                rng_seed: seed,
                cost_scale_factor: None,
                ..producer_block_defaults()
            },
        );
        write_policy_checkpoint(policy_dir, &stage_cuts, &stage_bases, &metadata, &[])
            .expect("write checkpoint");
    }

    fn build_setup(case_dir: &Path, config: &novomodelo_io::Config) -> StudySetup {
        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case");
        let prep = prepare_stochastic(
            system,
            case_dir,
            &artifacts,
            config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic");
        let hydro_models =
            prepare_hydro_models(&prep.system, case_dir, false).expect("prepare_hydro_models");
        StudySetup::new(
            &prep.system,
            config,
            prep.stochastic,
            hydro_models,
            Vec::new(),
            ScenarioLayer::default(),
        )
        .expect("StudySetup::new")
    }

    #[test]
    fn resume_training_from_checkpoint() {
        let case_dir = d01_case_dir();
        let config_path = case_dir.join("config.json");
        let config_full = novomodelo_io::parse_config(&config_path).expect("config must parse");

        let mut config_phase1 = config_full.clone();
        config_phase1.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 5 }]);

        let mut setup_phase1 = build_setup(&case_dir, &config_phase1);
        let comm = StubComm;
        let mut solver_phase1 = ActiveSolver::new().expect("ActiveSolver");
        let outcome_phase1 = setup_phase1
            .train(&mut solver_phase1, &comm, 1, ActiveSolver::new, None, None)
            .expect("train phase1");
        assert!(outcome_phase1.error.is_none());
        let result_phase1 = outcome_phase1.result;
        assert_eq!(
            result_phase1.iterations, 5,
            "phase 1 must complete exactly 5 iterations"
        );
        let lb_phase1 = result_phase1.final_lb;

        let tmpdir = tempfile::tempdir().expect("tempdir");
        let policy_dir = tmpdir.path().join("policy");
        write_test_checkpoint(&policy_dir, &setup_phase1, &result_phase1, 42);

        let checkpoint = read_policy_checkpoint(&policy_dir).expect("read checkpoint");
        let mut setup_phase2 = build_setup(&case_dir, &config_full);

        let proof = novomodelo_sddp::test_support::trivial_full_fcf_proof(
            checkpoint.stage_cuts[0].state_dimension,
            checkpoint.metadata.num_stages,
        );
        let pool_state_dimensions: Vec<usize> = setup_phase2
            .fcf
            .pools
            .iter()
            .map(|p| p.state_dimension)
            .collect();
        let visit_bounds: Vec<u64> = setup_phase2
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
            setup_phase2.loop_params.forward_passes,
            setup_phase2.loop_params.max_iterations.saturating_add(1),
        )
        .expect("warm-start FCF");
        setup_phase2.replace_fcf(warm_fcf);
        setup_phase2.set_resume_point(
            u64::from(checkpoint.metadata.producer.completed_iterations),
            checkpoint.metadata.producer.lower_bound_history.clone(),
        );

        let mut solver_phase2 = ActiveSolver::new().expect("ActiveSolver");
        let outcome_phase2 = setup_phase2
            .train(&mut solver_phase2, &comm, 1, ActiveSolver::new, None, None)
            .expect("train phase2");
        assert!(outcome_phase2.error.is_none());
        let result_phase2 = outcome_phase2.result;

        assert_eq!(
            result_phase2.iterations, 10,
            "resumed run must report 10 total iterations (not 5 delta)"
        );

        assert!(
            result_phase2.final_lb >= lb_phase1 - 1e-6,
            "resumed LB ({}) must be >= phase-1 LB ({})",
            result_phase2.final_lb,
            lb_phase1
        );
    }

    #[test]
    fn exported_basis_records_count_the_cut_rows_each_basis_was_captured_with() {
        use novomodelo_sddp::policy_export::{
            build_basis_store_entries, build_stage_basis_records, convert_basis_store,
        };

        let case_dir = d01_case_dir();
        let mut config =
            novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");
        config.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 5 }]);

        let mut setup = build_setup(&case_dir, &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train");
        assert!(outcome.error.is_none());
        let result = outcome.result;

        let basis_statuses = convert_basis_store(&result.checkpoint_bases);
        let basis_entries = build_basis_store_entries(&result.checkpoint_bases, &basis_statuses);
        let records = build_stage_basis_records(&basis_entries, result.iterations).expect("bases");
        assert!(
            !records.is_empty(),
            "training must capture at least one basis"
        );

        for rec in &records {
            let cb = result.basis_cache[rec.stage_id as usize]
                .as_ref()
                .expect("every record comes from a captured basis");
            assert_eq!(
                rec.entries[0].piece_row_slots.len(),
                cb.basis.row_status.len() - cb.base_row_count,
                "node {} must record the cut rows its basis was captured with",
                rec.stage_id
            );
        }

        let root = records
            .iter()
            .find(|rec| rec.stage_id == 0)
            .expect("the root node's basis is exported");
        let root_pool_populated = setup.fcf.pools[0].populated();
        assert!(
            root.entries[0].piece_row_slots.len() < root_pool_populated,
            "the root basis is captured before the last backward pass, so it must carry fewer \
             cut rows ({}) than its pool holds at export ({root_pool_populated})",
            root.entries[0].piece_row_slots.len()
        );
    }

    #[test]
    fn warm_start_training_preserves_cuts_and_trains_further() {
        let case_dir = d01_case_dir();
        let config_path = case_dir.join("config.json");
        let config = novomodelo_io::parse_config(&config_path).expect("config must parse");

        let mut setup_fresh = build_setup(&case_dir, &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver");
        let fresh_outcome = setup_fresh
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train");
        assert!(fresh_outcome.error.is_none());
        let fresh_result = fresh_outcome.result;
        let fresh_lb = fresh_result.final_lb;
        let fresh_active = setup_fresh.fcf.total_active_cuts();

        let tmpdir = tempfile::tempdir().expect("tempdir");
        let policy_dir = tmpdir.path().join("policy");
        write_test_checkpoint(&policy_dir, &setup_fresh, &fresh_result, 42);

        let checkpoint = read_policy_checkpoint(&policy_dir).expect("read checkpoint");
        let mut setup_warm = build_setup(&case_dir, &config);

        // Capacity must match from_broadcast_params's saturating_add(1) or the slot
        // layout diverges.
        let proof = novomodelo_sddp::test_support::trivial_full_fcf_proof(
            checkpoint.stage_cuts[0].state_dimension,
            checkpoint.metadata.num_stages,
        );
        let pool_state_dimensions: Vec<usize> = setup_warm
            .fcf
            .pools
            .iter()
            .map(|p| p.state_dimension)
            .collect();
        let visit_bounds: Vec<u64> = setup_warm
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
            setup_warm.loop_params.forward_passes,
            setup_warm.loop_params.max_iterations.saturating_add(1),
        )
        .expect("warm-start FCF");
        setup_warm.replace_fcf(warm_fcf);

        let prefix_len = setup_warm.fcf.pools[0].prefix_len();
        assert!(prefix_len > 0, "prefix_len should be > 0");
        assert_eq!(
            setup_warm.fcf.total_active_cuts(),
            fresh_active,
            "warm-start FCF should have same active cuts as fresh training"
        );

        let mut solver_warm = ActiveSolver::new().expect("ActiveSolver");
        let warm_outcome = setup_warm
            .train(&mut solver_warm, &comm, 1, ActiveSolver::new, None, None)
            .expect("warm-start train");
        assert!(warm_outcome.error.is_none());
        let warm_result = warm_outcome.result;

        assert!(
            warm_result.final_lb >= fresh_lb - 1e-6,
            "warm-start LB ({}) should be >= fresh LB ({})",
            warm_result.final_lb,
            fresh_lb
        );

        let total_active_after = setup_warm.fcf.total_active_cuts();
        assert!(
            total_active_after > fresh_active,
            "warm-start training should produce more total cuts"
        );
    }

    #[test]
    fn warm_start_skips_a_stored_basis_with_too_few_basic_entries_instead_of_aborting() {
        const MISFIT_NODE: u32 = 1;
        const MISFIT_STAGE: i32 = 1;
        const OTHER_STAGE: i32 = 0;

        let case_dir = d01_case_dir();
        let config =
            novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");

        let mut setup_fresh = build_setup(&case_dir, &config);
        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver");
        let fresh_outcome = setup_fresh
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train");
        assert!(fresh_outcome.error.is_none());

        let tmpdir = tempfile::tempdir().expect("tempdir");
        let policy_dir = tmpdir.path().join("policy");
        write_test_checkpoint(&policy_dir, &setup_fresh, &fresh_outcome.result, 42);

        let mut checkpoint = read_policy_checkpoint(&policy_dir).expect("read checkpoint");
        assert!(
            checkpoint.stage_bases.len() >= 2,
            "the checkpoint must store a basis for the root and for the misfit node"
        );
        let misfit = checkpoint
            .stage_bases
            .iter_mut()
            .find(|record| record.stage_id == MISFIT_NODE)
            .expect("the misfit node's basis is stored");
        misfit.entries[0].column_status.fill(0);
        misfit.entries[0].row_status.fill(0);

        let mut setup_warm = build_setup(&case_dir, &config);
        let proof = novomodelo_sddp::test_support::trivial_full_fcf_proof(
            checkpoint.stage_cuts[0].state_dimension,
            checkpoint.metadata.num_stages,
        );
        let pool_state_dimensions: Vec<usize> = setup_warm
            .fcf
            .pools
            .iter()
            .map(|p| p.state_dimension)
            .collect();
        let visit_bounds: Vec<u64> = setup_warm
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
            setup_warm.loop_params.forward_passes,
            setup_warm.loop_params.max_iterations.saturating_add(1),
        )
        .expect("warm-start FCF");
        setup_warm.replace_fcf(warm_fcf);

        let load = build_basis_cache_from_checkpoint(
            &checkpoint.stage_bases,
            &LoadedSlotMap::for_pools(FullFcfLoadKind::WarmStart, &checkpoint.stage_cuts),
            &setup_warm,
        );
        let unused = load.unused.expect("the misfit record must be reported");
        assert_eq!(unused.count, 1);
        assert!(
            matches!(unused.first_reason, StoredBasisMisfit::BasicCount { .. }),
            "{:?}",
            unused.first_reason
        );
        setup_warm.set_loaded_policy(LoadedPolicy {
            scenario_bases: load.store,
            ..LoadedPolicy::default()
        });

        let mut solver_warm = ActiveSolver::new().expect("ActiveSolver");
        let warm_outcome = setup_warm
            .train(&mut solver_warm, &comm, 1, ActiveSolver::new, None, None)
            .expect("warm-start train");
        assert!(warm_outcome.error.is_none(), "{:?}", warm_outcome.error);

        let first_iteration_forward_at = |stage_id: i32| {
            SolverStatsDelta::aggregate(
                warm_outcome
                    .result
                    .solver_stats_log
                    .iter()
                    .filter(|e| {
                        e.phase == "forward" && e.iteration == 1 && e.stage_id == Some(stage_id)
                    })
                    .map(|e| &e.delta),
            )
        };
        let at_misfit = first_iteration_forward_at(MISFIT_STAGE);
        let at_other = first_iteration_forward_at(OTHER_STAGE);
        assert_eq!(
            at_misfit.basis_offered, 0,
            "the dropped node must cold-start in iteration 1"
        );
        assert!(
            at_other.basis_offered > 0,
            "the admitted node must warm-start in iteration 1"
        );
        assert_eq!(
            at_misfit.basis_consistency_failures + at_other.basis_consistency_failures,
            0,
            "no basis offered to the solver may be rejected"
        );
    }
}

mod test_backward_cache_reduces_pivots {
    //! Backward-basis-cache sanity test.
    //!
    //! Verifies that the backward-basis cache plumbing (capture → broadcast →
    //! swap → read) is operational end-to-end on D03 and does not cause
    //! catastrophic regressions.
    //!
    //! ## Why this is a sanity test, not a performance test
    //!
    //! At ω=0 the forward basis has an exact state match (same iter, same trial
    //! point `x_hat`) and so outperforms the backward cache's state-drift warm-start;
    //! on D03 the cache adds roughly +4× pivots at ω=0 iter ≥ 2. The cache's net win
    //! comes from a secondary effect at scale: its richer ω=0 pivoting leaves the
    //! `HiGHS` retained LU in a state that accelerates the subsequent ω ≥ 1 chain,
    //! and with ω ≥ 1 LPs ≈ 19× the ω=0 count the amortization produces a net
    //! backward wall-time win.
    //!
    //! D03 has too few cuts for that ω ≥ 1 amortization, so any strict "pivots reduce
    //! on iter ≥ 2" assertion on D03 is empirically wrong and would fail on working
    //! code. This test instead verifies a loose property: backward ω=0 pivot counts
    //! stay within a generous bound, catching only catastrophic failures (basis
    //! rejected every iteration, capture path never fires, wire-format corruption).
    //! The real performance metric is total backward wall time, measured separately.
    //!
    //! The 20× bound on the baseline mean sits well above the observed ~4× state-drift
    //! regression while still catching order-of-magnitude blowups.
    use novomodelo_io::constraints::ScenarioLayer;

    use std::path::Path;
    use std::sync::mpsc;

    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_sddp::{
        StudySetup, hydro_models::prepare_hydro_models, setup::prepare_stochastic,
    };
    use novomodelo_solver::ActiveSolver;

    use super::common::StubComm;

    // ---------------------------------------------------------------------------
    // Baseline constant
    //
    // Default D03 config (10 iterations, 1 forward pass, no cut selection):
    //   backward ω=0 (opening == 0) iter ≥ 2 rows: 18, sum(simplex_iterations): 2,
    //   mean: 2.0 / 18.0 ≈ 0.1111.
    // Set to 0.112 — just above the measured mean — for a tight but noise-tolerant
    // threshold; with the cache the mean drops to 0.0, so the assertion has margin.
    // ---------------------------------------------------------------------------

    const D03_PRE_PLAN_BWD_OMEGA0_MEAN_PIVOTS: f64 = 0.112;

    // ---------------------------------------------------------------------------
    // Path helpers
    // ---------------------------------------------------------------------------

    fn d03_case_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/<crate> must have a parent")
            .parent()
            .expect("crates/ must have a parent (repo root)")
            .join("examples/deterministic/d03-two-hydro-cascade")
    }

    // ---------------------------------------------------------------------------
    // Test
    // ---------------------------------------------------------------------------

    /// Asserts that the backward-basis cache keeps iter-≥2 ω=0 backward-pass simplex
    /// iterations on D03 within the sanity bound (see module docs for why this is a
    /// loose bound, not a strict reduction). From iteration 2 the ω=0 backward solve
    /// warm-starts from the cached rank-0 m=0 basis rather than the forward basis.
    ///
    /// On failure, the assertion message lists the triage steps; the key read site is
    /// `process_by_scenario_backward`, which must prefer `succ.backward_store[stage]`
    /// over `succ.basis_store.get(m, s)` when the stored backward basis is `Some`.
    #[test]
    fn test_backward_cache_reduces_pivots() {
        let case_dir = d03_case_dir();
        let config_path = case_dir.join("config.json");
        let mut config = novomodelo_io::parse_config(&config_path).expect("config must parse");

        // Clear cut-selection overrides so the default no-selection path the baseline
        // was measured on is exercised.
        config.training.cut_selection.selection = None;
        config.training.cut_selection.max_active_per_stage = None;

        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");
        let prepare_result = prepare_stochastic(
            system,
            &case_dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepare_result.system;
        let stochastic = prepare_result.stochastic;

        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("prepare_hydro_models must succeed");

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
        let (tx, _rx) = mpsc::channel();
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");

        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, Some(tx), None)
            .expect("train must succeed");

        assert!(
            outcome.error.is_none(),
            "test_backward_cache_reduces_pivots: unexpected training error: {:?}",
            outcome.error
        );

        let result = outcome.result;

        assert_eq!(
            result.iterations, 10,
            "test_backward_cache_reduces_pivots: expected 10 iterations (D03 default), got {}",
            result.iterations
        );

        // The iter≥2 ω=0 rows are the ones whose warm-start quality the cache affects.
        let bwd_omega0_ge2: Vec<u64> = result
            .solver_stats_log
            .iter()
            .filter(|e| e.phase == "backward" && e.opening == Some(0) && e.iteration >= 2)
            .map(|e| e.delta.simplex_iterations)
            .collect();

        assert!(
            !bwd_omega0_ge2.is_empty(),
            "test_backward_cache_reduces_pivots: no backward ω=0 iter≥2 entries found in \
             solver_stats_log — check that the backward pass emits per-opening entries"
        );

        let n = bwd_omega0_ge2.len();
        let sum: u64 = bwd_omega0_ge2.iter().sum();
        // Cast is lossless for u64 < 2^53.
        #[allow(clippy::cast_precision_loss)]
        let observed_mean = sum as f64 / n as f64;

        let upper_bound = D03_PRE_PLAN_BWD_OMEGA0_MEAN_PIVOTS * 20.0;
        assert!(
            observed_mean < upper_bound,
            "test_backward_cache_reduces_pivots: observed backward ω=0 iter≥2 mean \
             simplex iterations ({observed_mean:.6}) exceeds the sanity bound \
             ({upper_bound:.6} = 20× pre-plan baseline {D03_PRE_PLAN_BWD_OMEGA0_MEAN_PIVOTS:.6}).\n\
             n={n}, sum={sum}\n\
             This indicates a catastrophic failure in the backward-basis cache \
             pipeline.\n\
             Triage: (1) confirm backward log entries have opening==0; \
             (2) verify stored backward basis is Some from iter 2; \
             (3) check that the backward-pass read site correctly constructs stored_basis; \
             (4) verify the backward-pass basis cache is updated at end of each iteration; \
             (5) inspect basis_consistency_failures counter in solver_iterations.parquet."
        );
    }
}

mod group_state_invariance {
    //! Declaring `unit_groups`, or splitting a plant across buses, must change
    //! only the per-cell turbine/FPHA-generation column count. The recourse
    //! state (one storage coordinate per reservoir), the cut coefficients
    //! keyed off it, and the terminal entity manifest must stay identical.
    //! Compared here as two live runs (no committed golden): the real
    //! two-bus `d51-split-plant-two-bus` deck, an in-code single-mirror-group
    //! equivalent of the same plant, and an in-code same-bus multi-group
    //! variant.

    use std::path::Path;

    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_core::{EntityId, HydroUnitGroup, System, SystemBuilder};
    use novomodelo_sddp::indexer::{HydroCellIndex, HydroSys};
    use novomodelo_sddp::policy_export::{BindingCounters, build_stage_cut_records};
    use novomodelo_sddp::{
        StudySetup, hydro_models::prepare_hydro_models, setup::prepare_stochastic,
    };
    use novomodelo_solver::ActiveSolver;

    use super::common::{StubComm, build_setup_for_case};

    fn d51_case_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/<crate> must have a parent")
            .parent()
            .expect("crates/ must have a parent (repo root)")
            .join("examples/deterministic/d51-split-plant-two-bus")
    }

    /// Rebuilds `system` with hydro-position-0's `unit_groups` replaced by
    /// `groups`, cloning every other resolved table verbatim. Safe because the
    /// group-bound overlay addresses `(hydro_idx, group POSITION, stage,
    /// block)`, never a group's own `id` -- changing which or how many groups
    /// occupy that position only shifts the per-cell column bound the LP
    /// resolves (deliberately not asserted in this module), never the state
    /// layout, which depends only on hydro count and per-stage state config.
    fn rebuild_with_hydro0_groups(system: &System, groups: Vec<HydroUnitGroup>) -> System {
        let mut hydros = system.hydros().to_vec();
        hydros[0].unit_groups = groups;
        SystemBuilder::new()
            .buses(system.buses().to_vec())
            .lines(system.lines().to_vec())
            .hydros(hydros)
            .thermals(system.thermals().to_vec())
            .pumping_stations(system.pumping_stations().to_vec())
            .contracts(system.contracts().to_vec())
            .non_controllable_sources(system.non_controllable_sources().to_vec())
            .stages(system.stages().to_vec())
            .policy_graph(system.policy_graph().clone())
            .penalties(system.penalties().clone())
            .bounds(system.bounds().clone())
            .resolved_generic_bounds(system.resolved_generic_bounds().clone())
            .resolved_load_factors(system.resolved_load_factors().clone())
            .resolved_ncs_bounds(system.resolved_ncs_bounds().clone())
            .resolved_ncs_factors(system.resolved_ncs_factors().clone())
            .inflow_models(system.inflow_models().to_vec())
            .load_models(system.load_models().to_vec())
            .ncs_models(system.ncs_models().to_vec())
            .correlation(system.correlation().clone())
            .initial_conditions(system.initial_conditions().clone())
            .generic_constraints(system.generic_constraints().to_vec())
            .inflow_history(system.inflow_history().to_vec())
            .external_scenarios(system.external_scenarios().to_vec())
            .external_load_scenarios(system.external_load_scenarios().to_vec())
            .external_ncs_scenarios(system.external_ncs_scenarios().to_vec())
            .build()
            .expect("mutated d51 system must still build")
    }

    /// One group mirroring H0's own declared envelope onto `bus_id`: every
    /// hydro must declare at least one unit group, so this is the
    /// single-group equivalent of a groupless deck.
    fn single_mirror_group(system: &System, bus_id: i32) -> Vec<HydroUnitGroup> {
        let mut h0 = system.hydros()[0].clone();
        h0.unit_groups.clear();
        h0.declare_mirror_unit_group(EntityId(bus_id));
        h0.unit_groups
    }

    /// H0's own two declared groups, unmodified except both now share one
    /// bus -- the same-bus collapse of two groups into one cell.
    fn same_bus_groups(system: &System) -> Vec<HydroUnitGroup> {
        let mut groups = system.hydros()[0].unit_groups.clone();
        assert_eq!(
            groups.len(),
            2,
            "d51's H0 must declare exactly 2 groups before the same-bus collapse"
        );
        let shared_bus = groups[0].bus_id;
        groups[1].bus_id = shared_bus;
        groups
    }

    /// Number of bus-partitioned cells H0 (hydro position 0) resolves into.
    fn n_cells_h0(system: &System) -> usize {
        HydroCellIndex::build(system.hydros())
            .cells_of(HydroSys::new(0))
            .len()
    }

    /// Trains a short run over `system`, returning the trained setup alongside
    /// the stochastic-prepared system it was built against — needed for the
    /// terminal-manifest and cell-count reads.
    fn train_short_run(
        system: System,
        config: &novomodelo_io::Config,
        case_dir: &Path,
        artifacts: &novomodelo_io::CaseArtifacts,
    ) -> (StudySetup, System) {
        let prepare_result = prepare_stochastic(
            system,
            case_dir,
            artifacts,
            config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepare_result.system;
        let hydro_models = prepare_hydro_models(&system, case_dir, false)
            .expect("prepare_hydro_models must succeed");
        let mut setup = build_setup_for_case(
            case_dir,
            config,
            &system,
            prepare_result.stochastic,
            hydro_models,
        );

        let comm = StubComm;
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
            .expect("train must succeed");
        assert!(
            outcome.error.is_none(),
            "training must not error: {:?}",
            outcome.error
        );
        (setup, system)
    }

    /// State/cut/manifest-derived quantities this module's invariance claim
    /// covers. Deliberately excludes column counts: those are cell-sized and
    /// grow with cells, the additive change this module must not flatten into
    /// an equality.
    struct StateCutManifestSnapshot {
        state_dimension: usize,
        pool_state_dimensions: Vec<usize>,
        populated_cut_coefficient_lengths: Vec<Option<usize>>,
        terminal_slot_keys: Vec<(u8, i32, u32)>,
    }

    fn snapshot(setup: &StudySetup, system: &System) -> StateCutManifestSnapshot {
        let pool_state_dimensions: Vec<usize> = setup
            .fcf
            .pools
            .iter()
            .map(|pool| pool.state_dimension)
            .collect();

        let stage_records =
            build_stage_cut_records(&setup.fcf, BindingCounters::Omitted).expect("export");
        let populated_cut_coefficient_lengths: Vec<Option<usize>> = stage_records
            .iter()
            .map(|records| records.first().map(|record| record.coefficients.len()))
            .collect();

        let terminal_manifest = setup.build_terminal_entity_manifest(system);
        let terminal_slot_keys: Vec<(u8, i32, u32)> = terminal_manifest
            .iter()
            .map(|slot| (slot.entity_type, slot.entity_id, slot.subindex))
            .collect();

        StateCutManifestSnapshot {
            state_dimension: setup.fcf.state_dimension,
            pool_state_dimensions,
            populated_cut_coefficient_lengths,
            terminal_slot_keys,
        }
    }

    fn assert_state_cut_manifest_identical(
        a: &StateCutManifestSnapshot,
        b: &StateCutManifestSnapshot,
        label_a: &str,
        label_b: &str,
    ) {
        assert_eq!(
            a.state_dimension, b.state_dimension,
            "{label_a} vs {label_b}: state dimension must be identical"
        );
        assert_eq!(
            a.pool_state_dimensions, b.pool_state_dimensions,
            "{label_a} vs {label_b}: per-stage cut-pool state dimension must be identical"
        );
        assert_eq!(
            a.populated_cut_coefficient_lengths, b.populated_cut_coefficient_lengths,
            "{label_a} vs {label_b}: per-stage cut-record coefficient-vector length must be identical"
        );
        assert_eq!(
            a.terminal_slot_keys, b.terminal_slot_keys,
            "{label_a} vs {label_b}: terminal manifest entity/subindex slot keys must be identical"
        );
    }

    /// A two-bus, two-group, two-cell split and its single-mirror-group,
    /// one-cell equivalent train to identical state dimension, cut-record
    /// shape, and terminal manifest -- even though the cell count, and with
    /// it the turbine/FPHA-generation column count, differs.
    #[test]
    fn two_bus_split_matches_single_mirror_group_state_cut_manifest() {
        let case_dir = d51_case_dir();
        let config =
            novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");

        let novomodelo_io::LoadedCase {
            system: two_bus_system,
            artifacts,
        } = novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");
        let mirror_groups = single_mirror_group(&two_bus_system, 0);
        let mirror_system = rebuild_with_hydro0_groups(&two_bus_system, mirror_groups);

        let (setup_two_bus, system_two_bus) =
            train_short_run(two_bus_system, &config, &case_dir, &artifacts);
        let (setup_mirror, system_mirror) =
            train_short_run(mirror_system, &config, &case_dir, &artifacts);

        let cells_two_bus = n_cells_h0(&system_two_bus);
        let cells_mirror = n_cells_h0(&system_mirror);
        assert_eq!(
            cells_two_bus, 2,
            "the real d51 fixture must partition H0 into 2 cells"
        );
        assert_eq!(
            cells_mirror, 1,
            "the single-mirror-group equivalent must partition H0 into 1 cell"
        );
        assert_ne!(
            cells_two_bus, cells_mirror,
            "the cell count, and with it the turbine/FPHA-generation column \
             count, must differ between the two-bus split and its \
             single-mirror-group equivalent, or this test stops exercising \
             the additive change it is meant to pin"
        );

        let snapshot_two_bus = snapshot(&setup_two_bus, &system_two_bus);
        let snapshot_mirror = snapshot(&setup_mirror, &system_mirror);
        assert_state_cut_manifest_identical(
            &snapshot_two_bus,
            &snapshot_mirror,
            "two-bus split",
            "single-mirror-group equivalent",
        );
    }

    /// A same-bus, two-group, one-cell collapse and its single-mirror-group,
    /// one-cell equivalent train to identical state dimension, cut-record
    /// shape, and terminal manifest: the collapse changes the resolved
    /// per-cell bound (fold-then-sum of two groups versus one group's own
    /// box), never the cell count or the state.
    #[test]
    fn same_bus_collapse_matches_single_mirror_group_state_cut_manifest() {
        let case_dir = d51_case_dir();
        let config =
            novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");

        let novomodelo_io::LoadedCase {
            system: base_system,
            artifacts,
        } = novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");

        let same_bus_groups_h0 = same_bus_groups(&base_system);
        let same_bus_system = rebuild_with_hydro0_groups(&base_system, same_bus_groups_h0);
        let (setup_same_bus, system_same_bus) =
            train_short_run(same_bus_system, &config, &case_dir, &artifacts);

        let mirror_groups = single_mirror_group(&base_system, 0);
        let mirror_system = rebuild_with_hydro0_groups(&base_system, mirror_groups);
        let (setup_mirror, system_mirror) =
            train_short_run(mirror_system, &config, &case_dir, &artifacts);

        assert_eq!(
            n_cells_h0(&system_same_bus),
            1,
            "two groups sharing one bus must still collapse to 1 cell"
        );
        assert_eq!(
            n_cells_h0(&system_mirror),
            1,
            "the single-mirror-group equivalent must partition H0 into 1 cell"
        );

        let snapshot_same_bus = snapshot(&setup_same_bus, &system_same_bus);
        let snapshot_mirror = snapshot(&setup_mirror, &system_mirror);
        assert_state_cut_manifest_identical(
            &snapshot_same_bus,
            &snapshot_mirror,
            "same-bus multi-group collapse",
            "single-mirror-group equivalent",
        );
    }
}

mod range_warm_start_determinism {
    //! Empirical evidence for the range-row basis-reconstruction safety argument
    //! (the highest-risk coverage gap): `BasisStatus::Upper` on a real,
    //! solved range row surviving `reconstruct_basis`, warm-start/cold objective
    //! agreement, run-to-run reproducibility, `generic_constraints.json`
    //! declaration-order invariance, and range-vs-two-row solution equivalence.
    //!
    //! Every fixture pins the range row's upper bound below the cheapest
    //! generator's unconstrained dispatch and below its own column bound, so the
    //! LP is economically forced to rest exactly at the row's upper bound — a
    //! degenerate coincident-bound row (`bound_lower == bound_upper`) could never
    //! demonstrate this economic forcing, since it would pin there trivially.
    use novomodelo_io::constraints::ScenarioLayer;

    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use chrono::NaiveDate;
    use parquet::arrow::ArrowWriter;

    use novomodelo_core::scenario::{LoadModel, ScenarioSource};
    use novomodelo_core::temporal::{
        Block, BlockMode, NoiseMethod, ScenarioSourceConfig, StageRiskConfig, StageStateConfig,
    };
    use novomodelo_core::{
        ConstraintExpression, DeficitSegment, EntityId, GenericConstraint, LinearTerm,
        ResolvedGenericConstraintBounds, SystemBuilder, VariableRef,
    };
    use novomodelo_io::config::{
        Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
        InflowNonNegativityMethod as CfgInflowMethod, InflowResidualConfig, ModelingConfig,
        ParallelismConfig, PolicyConfig, RowSelectionConfig,
        SimulationConfig as IoSimulationConfig, SimulationSelection, StoppingMode,
        StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
    };
    use novomodelo_io::output::policy::{read_policy_checkpoint, write_policy_checkpoint};
    use novomodelo_io::test_support::producer_block_defaults;
    use novomodelo_sddp::basis_reconstruct::{
        ReconstructionTarget, enforce_basic_count_invariant, reconstruct_basis,
    };
    use novomodelo_sddp::hydro_models::{PrepareHydroModelsResult, prepare_hydro_models};
    use novomodelo_sddp::inflow_method::InflowNonNegativityMethod;
    use novomodelo_sddp::policy_export::{
        BindingCounters, build_basis_store_entries, build_stage_basis_records,
        build_stage_cut_records, build_stage_cuts_payloads, convert_basis_store,
    };
    use novomodelo_sddp::resolved_parameters::ResolvedParameters;
    use novomodelo_sddp::setup::prepare_stochastic;
    use novomodelo_sddp::{
        FutureCostFunction, SolverStatsDelta, StudySetup, build_stage_templates_resolving_layout,
    };
    use novomodelo_solver::{ActiveSolver, Basis, BasisStatus};

    use super::ascending_stage_end_dates;
    use super::common::builders::{
        BusSpec, StageSpec, ThermalSpec, make_bus, make_stage, make_thermal,
    };
    use super::common::row_layout::{held, thermal_block_rows};
    use super::common::{StubComm, build_setup_in_code, run_simulation};

    /// `(constraint_id, stage_id, block_id, bound_lower, bound_upper)` — the
    /// raw-row shape [`ResolvedGenericConstraintBounds::new`] consumes.
    type RawBoundRow = (i32, i32, Option<i32>, Option<f64>, Option<f64>);

    // ---------------------------------------------------------------------------
    // Shared fixture identities
    // ---------------------------------------------------------------------------

    fn range_bus_id() -> EntityId {
        EntityId(0)
    }

    fn range_thermal_id() -> EntityId {
        EntityId(0)
    }

    fn thermal_generation_expr() -> ConstraintExpression {
        ConstraintExpression {
            terms: vec![LinearTerm::literal(
                1.0,
                VariableRef::ThermalGeneration {
                    thermal_id: range_thermal_id(),
                    block_id: None,
                },
            )],
        }
    }

    // ---------------------------------------------------------------------------
    // 3-constraint fixture: a range row (binds at upper) plus two loose siblings
    // ---------------------------------------------------------------------------

    /// `cap_loose (<= 25)`, `band (range [3, 8])`, `floor_trivial (>= 0)` — all on
    /// `thermal_generation(0)`. T0's cost (50/MWh) is far below the bus deficit
    /// cost (1000/MWh) and demand (20 MW) exceeds the band's upper bound, so the
    /// optimum pushes T0 to exactly 8 MW: `cap_loose` and `floor_trivial` stay
    /// slack (`Basic`), only `band`'s row rests at its upper bound.
    fn build_range_constraints() -> Vec<GenericConstraint> {
        vec![
            GenericConstraint {
                id: EntityId(1),
                name: "cap_loose".to_string(),
                description: None,
                expression: thermal_generation_expr(),
                slack: None,
                bound_lower: None,
                bound_upper: None,
            },
            GenericConstraint {
                id: EntityId(2),
                name: "band".to_string(),
                description: None,
                expression: thermal_generation_expr(),
                slack: None,
                bound_lower: None,
                bound_upper: None,
            },
            GenericConstraint {
                id: EntityId(3),
                name: "floor_trivial".to_string(),
                description: None,
                expression: thermal_generation_expr(),
                slack: None,
                bound_lower: None,
                bound_upper: None,
            },
        ]
    }

    fn build_range_bounds() -> ResolvedGenericConstraintBounds {
        let id_map: HashMap<i32, usize> = [(1, 0), (2, 1), (3, 2)].into_iter().collect();
        let rows: Vec<RawBoundRow> = vec![
            (1, 0, None, None, Some(25.0)),
            (1, 1, None, None, Some(25.0)),
            (2, 0, None, Some(3.0), Some(8.0)),
            (2, 1, None, Some(3.0), Some(8.0)),
            (3, 0, None, Some(0.0), None),
            (3, 1, None, Some(0.0), None),
        ];
        ResolvedGenericConstraintBounds::new(&id_map, rows.into_iter())
    }

    // ---------------------------------------------------------------------------
    // Band-only fixture (range vs. two-row equivalence)
    // ---------------------------------------------------------------------------

    /// The same `[3, 8]` band on `thermal_generation(0)`, expressed either as one
    /// `range` constraint or as a `>= 3` plus a `<= 8` constraint.
    fn build_band_constraints(
        as_range: bool,
    ) -> (Vec<GenericConstraint>, ResolvedGenericConstraintBounds) {
        if as_range {
            let constraints = vec![GenericConstraint {
                id: EntityId(1),
                name: "band".to_string(),
                description: None,
                expression: thermal_generation_expr(),
                slack: None,
                bound_lower: None,
                bound_upper: None,
            }];
            let id_map: HashMap<i32, usize> = [(1, 0)].into_iter().collect();
            let rows: Vec<RawBoundRow> = vec![
                (1, 0, None, Some(3.0), Some(8.0)),
                (1, 1, None, Some(3.0), Some(8.0)),
            ];
            (
                constraints,
                ResolvedGenericConstraintBounds::new(&id_map, rows.into_iter()),
            )
        } else {
            let constraints = vec![
                GenericConstraint {
                    id: EntityId(1),
                    name: "band_lower".to_string(),
                    description: None,
                    expression: thermal_generation_expr(),
                    slack: None,
                    bound_lower: None,
                    bound_upper: None,
                },
                GenericConstraint {
                    id: EntityId(2),
                    name: "band_upper".to_string(),
                    description: None,
                    expression: thermal_generation_expr(),
                    slack: None,
                    bound_lower: None,
                    bound_upper: None,
                },
            ];
            let id_map: HashMap<i32, usize> = [(1, 0), (2, 1)].into_iter().collect();
            let rows: Vec<RawBoundRow> = vec![
                (1, 0, None, Some(3.0), None),
                (1, 1, None, Some(3.0), None),
                (2, 0, None, None, Some(8.0)),
                (2, 1, None, None, Some(8.0)),
            ];
            (
                constraints,
                ResolvedGenericConstraintBounds::new(&id_map, rows.into_iter()),
            )
        }
    }

    // ---------------------------------------------------------------------------
    // System / config builders (in-code, no case directory)
    // ---------------------------------------------------------------------------

    /// A 2-stage, 1-bus, 1-thermal, 0-hydro system: bus deficit cost 1000/MWh,
    /// thermal T0 [0, 30] MW at 50/MWh, demand 20 MW (`std = 0`) both stages.
    /// Economics mirror `examples/deterministic/d13-generic-constraint`.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
    )]
    fn build_system(
        constraints: Vec<GenericConstraint>,
        bounds: ResolvedGenericConstraintBounds,
    ) -> novomodelo_core::System {
        let bus = make_bus(
            range_bus_id(),
            BusSpec {
                name: "B0".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2020, 1, 1).expect("valid date"),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 1000.0,
                }],
                excess_cost: 0.0,
                ..Default::default()
            },
        );

        let thermal = make_thermal(
            range_thermal_id(),
            ThermalSpec {
                name: "T0".to_string(),
                operational_start_date: NaiveDate::from_ymd_opt(2020, 1, 1).expect("valid date"),
                bus_id: range_bus_id(),
                min_generation_mw: 0.0,
                max_generation_mw: 30.0,
                cost_per_mwh: 50.0,
                anticipated_config: None,
                entry_stage_id: None,
                exit_stage_id: None,
                ..Default::default()
            },
        );

        let stage_dates = [
            (
                NaiveDate::from_ymd_opt(2024, 1, 1).expect("valid date"),
                NaiveDate::from_ymd_opt(2024, 2, 1).expect("valid date"),
            ),
            (
                NaiveDate::from_ymd_opt(2024, 2, 1).expect("valid date"),
                NaiveDate::from_ymd_opt(2024, 3, 1).expect("valid date"),
            ),
        ];
        let stages: Vec<novomodelo_core::temporal::Stage> = stage_dates
            .iter()
            .enumerate()
            .map(|(i, (start, end))| {
                make_stage(
                    i,
                    StageSpec {
                        start_date: *start,
                        end_date: *end,
                        season_id: None,
                        blocks: vec![Block {
                            index: 0,
                            name: "SINGLE".to_string(),
                            duration_hours: 730.0,
                        }],
                        block_mode: BlockMode::Parallel,
                        state_config: StageStateConfig {
                            storage: false,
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

        let load_models: Vec<LoadModel> = (0..2)
            .map(|i| LoadModel {
                bus_id: range_bus_id(),
                stage_id: i,
                mean_mw: 20.0,
                std_mw: 0.0,
            })
            .collect();

        novomodelo_sddp::test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![bus.clone()])
                    .thermals(vec![thermal.clone()])
                    .stages(stages.clone())
                    .load_models(load_models.clone())
                    .generic_constraints(constraints.clone())
                    .resolved_generic_bounds(bounds.clone())
            },
            |_, b, _| {
                for stage in 0..2 {
                    b.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                }
            },
        )
    }

    fn build_config(limit: u32) -> Config {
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
                stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit { limit }]),
                stopping_mode: StoppingMode::Any,
                cut_selection: RowSelectionConfig::default(),
                solver: TrainingSolverConfig::default(),
                parallelism: ParallelismConfig::default(),
                scenario_source: None,
                selection: Some(TrainingSelection::sampled(1)),
            },
            upper_bound_evaluation: novomodelo_io::config::UpperBoundEvaluationConfig::default(),
            policy: PolicyConfig::default(),
            simulation: IoSimulationConfig::default(),
            exports: ExportsConfig::default(),
            estimation: EstimationConfig::default(),
        }
    }

    /// The row index in stage 0's structural template whose `(row_lower,
    /// row_upper)` is exactly `(3.0, 8.0)` — the range row's unique bound pair
    /// (no other row in the fixture shares it). Located structurally rather than
    /// by a hand-derived offset so the test stays correct if the LP layout shifts.
    fn find_range_row_stage0(system: &novomodelo_core::System) -> usize {
        let prepared = PrepareHydroModelsResult::default_from_system(system);
        let templates = build_stage_templates_resolving_layout(
            system,
            InflowNonNegativityMethod::None,
            &novomodelo_stochastic::par::precompute::PrecomputedPar::default(),
            &novomodelo_stochastic::normal::precompute::PrecomputedNormal::default(),
            &prepared.production,
            &prepared.evaporation,
            &ResolvedParameters::default(),
        )
        .expect("build_stage_templates_resolving_layout: valid")
        .templates;

        templates[0]
            .row_lower
            .iter()
            .zip(templates[0].row_upper.iter())
            .position(|(&lo, &hi)| lo == 3.0 && hi == 8.0)
            .expect("the range row [3, 8] must be present in stage 0's structural template")
    }

    /// Local mirror of the `warm_start` mod's checkpoint writer (module-scoped
    /// helpers are not shared across `mod` blocks in this file).
    fn write_test_checkpoint(
        policy_dir: &Path,
        setup: &StudySetup,
        result: &novomodelo_sddp::TrainingResult,
        seed: u64,
    ) {
        let fcf = &setup.fcf;
        let stage_records = build_stage_cut_records(fcf, BindingCounters::Omitted).expect("export");
        let stage_manifests: Vec<Vec<novomodelo_io::EntitySlot>> =
            vec![Vec::new(); fcf.pools.len()];
        let study_stage_ids: Vec<i32> = (0..fcf.pools.len() as i32).collect();
        let study_stage_end_dates = ascending_stage_end_dates(fcf.pools.len());
        let stage_cuts = build_stage_cuts_payloads(
            fcf,
            &setup.inputs.node_graph,
            &study_stage_ids,
            &study_stage_end_dates,
            1_000_000.0,
            &stage_records,
            &stage_manifests,
        );
        let basis_statuses = convert_basis_store(&result.checkpoint_bases);
        let basis_entries = build_basis_store_entries(&result.checkpoint_bases, &basis_statuses);
        let stage_bases =
            build_stage_basis_records(&basis_entries, result.iterations).expect("bases");
        let warm_start_counts: Vec<u32> = fcf.pools.iter().map(|p| p.prefix_len() as u32).collect();
        let metadata = novomodelo_sddp::test_support::checkpoint_metadata(
            fcf.pools.len() as u32,
            setup.build_graph_manifest(),
            novomodelo_io::ProducerBlock {
                completed_iterations: result.iterations as u32,
                final_lower_bound: result.final_lb,
                best_upper_bound: Some(result.final_ub),
                max_iterations: setup.loop_params.max_iterations as u32,
                forward_passes: setup.loop_params.forward_passes,
                warm_start_cuts: warm_start_counts.iter().copied().max().unwrap_or(0),
                warm_start_counts,
                rng_seed: seed,
                cost_scale_factor: None,
                ..producer_block_defaults()
            },
        );
        write_policy_checkpoint(policy_dir, &stage_cuts, &stage_bases, &metadata, &[])
            .expect("write checkpoint");
    }

    // ---------------------------------------------------------------------------
    // BasisStatus::Upper round-trips through reconstruct_basis
    // ---------------------------------------------------------------------------

    /// A range row whose optimum rests on its upper bound
    /// captures `BasisStatus::Upper`, and `reconstruct_basis` (the sole hot-path
    /// entry point over `reconstruct_template_row_statuses`) preserves it
    /// verbatim. Runs on both backends: HiGHS validates a warm-start basis and
    /// would reject a corrupted one loudly; CLP would accept it silently, so this
    /// test alone cannot prove backend-acceptance — the HiGHS test below does.
    #[test]
    fn range_row_rests_at_upper_and_survives_reconstruction() {
        let system = build_system(build_range_constraints(), build_range_bounds());
        let range_row = find_range_row_stage0(&system);

        let config = build_config(2);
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

        let stored = outcome.result.basis_cache[0]
            .as_ref()
            .expect("stage 0 must have a captured basis after training");

        assert_eq!(
            stored.basis.row_status[range_row],
            BasisStatus::Upper,
            "the range row [3, 8] must rest at BasisStatus::Upper: T0's own [0, 30] \
             column bound and the loose <=25 sibling row are both slack at the optimum \
             (T0 = 8, deficit = 12), so only the range row's own upper bound forces the \
             remaining demand onto the bus deficit"
        );

        // Round-trip through the production entry point (reconstruct_basis calls
        // reconstruct_template_row_statuses internally — never bypass it).
        let target = ReconstructionTarget {
            base_row_count: stored.base_row_count,
            num_cols: stored.basis.col_status.len(),
        };
        let mut out = Basis::new(0, 0);
        let mut slot_lookup: Vec<Option<u32>> = vec![None; 16];
        let stats = reconstruct_basis(
            stored,
            target,
            std::iter::empty::<(usize, f64, &[f64])>(),
            &mut out,
            &mut slot_lookup,
        );
        assert_eq!(
            stats.preserved, 0,
            "this round-trip carries zero cut rows by construction — it isolates the \
             template-row path"
        );
        assert_eq!(
            out.row_status[range_row],
            BasisStatus::Upper,
            "reconstruct_basis must preserve the range row's Upper status verbatim — \
             it is not folded to Lower, Fixed, or Basic"
        );

        let num_row = out.row_status.len();
        enforce_basic_count_invariant(&mut out, num_row, stored.base_row_count).expect(
            "enforce_basic_count_invariant must accept a same-shape (no-churn) \
                 reconstruction of a basis captured from a real HiGHS/CLP solve",
        );
        assert_eq!(
            out.row_status[range_row],
            BasisStatus::Upper,
            "enforce_basic_count_invariant demotes only cut rows (index >= \
             base_row_count), never a template row"
        );
    }

    // ---------------------------------------------------------------------------
    // basic-count invariant survives; warm objective matches cold
    // ---------------------------------------------------------------------------

    /// With a range row present, training accepts every
    /// reconstructed basis (zero `basis_consistency_failures`, meaningful on
    /// HiGHS — CLP would accept a corrupted basis silently), and a checkpoint
    /// warm-started resume reaches the same converged objective as an
    /// equal-total-iteration cold run, within tolerance. Never `hot == cold`:
    /// this compares two independent runs' scalar `final_lb`, never a per-solve
    /// basis or dual.
    #[test]
    fn warm_start_matches_cold_objective_with_range_row() {
        const TOTAL_ITERS: u32 = 3;
        let comm = StubComm;

        let cold_config = build_config(TOTAL_ITERS);
        let mut setup_cold = build_setup_in_code(
            build_system(build_range_constraints(), build_range_bounds()),
            &cold_config,
        );
        let mut solver_cold = ActiveSolver::new().expect("ActiveSolver::new");
        let cold_outcome = setup_cold
            .train(&mut solver_cold, &comm, 1, ActiveSolver::new, None, None)
            .expect("cold train must not return Err");
        assert!(cold_outcome.error.is_none(), "cold training error");
        let cold_lb = cold_outcome.result.final_lb;
        let cold_stats = SolverStatsDelta::aggregate(
            cold_outcome
                .result
                .solver_stats_log
                .iter()
                .map(|e| &e.delta),
        );
        assert_eq!(
            cold_stats.basis_consistency_failures, 0,
            "cold training with a range row present must never have the solver \
             reject a reconstructed basis"
        );

        let checkpoint_config = build_config(1);
        let mut setup_checkpoint = build_setup_in_code(
            build_system(build_range_constraints(), build_range_bounds()),
            &checkpoint_config,
        );
        let mut solver_checkpoint = ActiveSolver::new().expect("ActiveSolver::new");
        let checkpoint_outcome = setup_checkpoint
            .train(
                &mut solver_checkpoint,
                &comm,
                1,
                ActiveSolver::new,
                None,
                None,
            )
            .expect("checkpoint train must not return Err");
        assert!(
            checkpoint_outcome.error.is_none(),
            "checkpoint training error"
        );

        let tmpdir = tempfile::tempdir().expect("tempdir");
        let policy_dir = tmpdir.path().join("policy");
        write_test_checkpoint(
            &policy_dir,
            &setup_checkpoint,
            &checkpoint_outcome.result,
            42,
        );
        let checkpoint = read_policy_checkpoint(&policy_dir).expect("read checkpoint");

        let mut setup_warm = build_setup_in_code(
            build_system(build_range_constraints(), build_range_bounds()),
            &cold_config,
        );
        let proof = novomodelo_sddp::test_support::trivial_full_fcf_proof(
            checkpoint.stage_cuts[0].state_dimension,
            checkpoint.metadata.num_stages,
        );
        let pool_state_dimensions: Vec<usize> = setup_warm
            .fcf
            .pools
            .iter()
            .map(|p| p.state_dimension)
            .collect();
        let visit_bounds: Vec<u64> = setup_warm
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
            setup_warm.loop_params.forward_passes,
            setup_warm.loop_params.max_iterations.saturating_add(1),
        )
        .expect("warm-start FCF");
        setup_warm.replace_fcf(warm_fcf);
        setup_warm.set_resume_point(
            u64::from(checkpoint.metadata.producer.completed_iterations),
            checkpoint.metadata.producer.lower_bound_history.clone(),
        );

        let mut solver_warm = ActiveSolver::new().expect("ActiveSolver::new");
        let warm_outcome = setup_warm
            .train(&mut solver_warm, &comm, 1, ActiveSolver::new, None, None)
            .expect("warm-start train must not return Err");
        assert!(warm_outcome.error.is_none(), "warm-start training error");
        assert_eq!(
            warm_outcome.result.iterations,
            u64::from(TOTAL_ITERS),
            "the warm-started resume must reach the same total iteration count as \
             the cold run"
        );

        let warm_stats = SolverStatsDelta::aggregate(
            warm_outcome
                .result
                .solver_stats_log
                .iter()
                .map(|e| &e.delta),
        );
        assert_eq!(
            warm_stats.basis_consistency_failures, 0,
            "warm-started re-solve with a range row present must never have the \
             solver reject the reconstructed basis"
        );

        assert!(
            (warm_outcome.result.final_lb - cold_lb).abs() < 1e-6,
            "a warm-started re-solve must reach the same objective as an \
             equal-total-iteration cold solve within tolerance: warm={}, cold={}",
            warm_outcome.result.final_lb,
            cold_lb
        );
    }

    // ---------------------------------------------------------------------------
    // run-to-run reproducibility
    // ---------------------------------------------------------------------------

    /// Two fresh solver instances over the same
    /// range-constraint study produce bit-identical results — compared via
    /// `to_bits()`/`==`, never a tolerance (mirrors
    /// `crates/novomodelo-solver/tests/clp_determinism.rs`'s determinism harness).
    #[test]
    fn range_study_run_to_run_reproducibility() {
        let config = build_config(3);
        let comm = StubComm;

        let mut setup1 = build_setup_in_code(
            build_system(build_range_constraints(), build_range_bounds()),
            &config,
        );
        let mut solver1 = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome1 = setup1
            .train(&mut solver1, &comm, 1, ActiveSolver::new, None, None)
            .expect("run 1 must not return Err");
        assert!(outcome1.error.is_none());

        let mut setup2 = build_setup_in_code(
            build_system(build_range_constraints(), build_range_bounds()),
            &config,
        );
        let mut solver2 = ActiveSolver::new().expect("ActiveSolver::new");
        let outcome2 = setup2
            .train(&mut solver2, &comm, 1, ActiveSolver::new, None, None)
            .expect("run 2 must not return Err");
        assert!(outcome2.error.is_none());

        assert_eq!(
            outcome1.result.iterations, outcome2.result.iterations,
            "both fresh runs must converge in the same iteration count"
        );
        assert_eq!(
            outcome1.result.final_lb.to_bits(),
            outcome2.result.final_lb.to_bits(),
            "two fresh solver instances over the same range-constraint study must \
             produce a bit-identical final_lb: {} vs {}",
            outcome1.result.final_lb,
            outcome2.result.final_lb
        );

        let templates1 = outcome1
            .result
            .frozen_templates
            .expect("run 1 frozen_templates");
        let templates2 = outcome2
            .result
            .frozen_templates
            .expect("run 2 frozen_templates");
        assert_eq!(templates1.len(), templates2.len());
        for (t1, t2) in templates1.iter().zip(templates2.iter()) {
            assert_eq!(
                t1.row_lower, t2.row_lower,
                "row_lower must be bit-identical"
            );
            assert_eq!(
                t1.row_upper, t2.row_upper,
                "row_upper must be bit-identical"
            );
            assert_eq!(
                t1.objective, t2.objective,
                "objective must be bit-identical"
            );
            assert_eq!(
                t1.col_starts, t2.col_starts,
                "col_starts must be bit-identical"
            );
            assert_eq!(
                t1.row_indices, t2.row_indices,
                "row_indices must be bit-identical"
            );
            assert_eq!(t1.values, t2.values, "CSC values must be bit-identical");
        }
    }

    // ---------------------------------------------------------------------------
    // declaration-order invariance for generic_constraints.json
    // ---------------------------------------------------------------------------

    /// `(id, name)` for the three constraints declared in every permutation test.
    const CONSTRAINT_DEFS: [(i32, &str); 3] = [(1, "cap_loose"), (2, "band"), (3, "floor_trivial")];

    /// Every ordering of 3 elements (property-style — a single hand-picked
    /// reordering can be a tautology).
    const ALL_ORDERINGS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    fn generic_constraints_json(order: &[usize; 3]) -> String {
        let entries: Vec<String> = order
            .iter()
            .map(|&i| {
                let (id, name) = CONSTRAINT_DEFS[i];
                format!(
                    "    {{\n      \"id\": {id},\n      \"name\": \"{name}\",\n      \
                     \"expression\": \"thermal_generation(0)\",\n      \
                     \"slack\": {{ \"enabled\": false }}\n    }}"
                )
            })
            .collect();
        format!(
            "{{\n  \"constraints\": [\n{}\n  ]\n}}\n",
            entries.join(",\n")
        )
    }

    /// Sort-contract tier: `novomodelo_io::parse_generic_constraints`
    /// sorts by id regardless of the JSON array's declared order — the mechanism
    /// that makes declaration-order invariance hold. Exhaustive over every
    /// ordering of 3 elements, not one hand-picked reordering.
    #[test]
    fn generic_constraints_json_sorts_by_id_for_every_ordering() {
        let mut canonical: Option<Vec<novomodelo_core::GenericConstraint>> = None;
        for order in ALL_ORDERINGS {
            let tmp = tempfile::tempdir().expect("tempdir");
            let path = tmp.path().join("generic_constraints.json");
            std::fs::write(&path, generic_constraints_json(&order)).expect("write json");
            let parsed = novomodelo_io::parse_generic_constraints(
                &path,
                &HashMap::new(),
                &novomodelo_io::LineBusPairIndex::default(),
            )
            .unwrap_or_else(|e| panic!("parse_generic_constraints failed for {order:?}: {e}"));
            match &canonical {
                None => canonical = Some(parsed),
                Some(expected) => assert_eq!(
                    &parsed, expected,
                    "ordering {order:?} must parse to the same canonical, id-sorted \
                     Vec<GenericConstraint> as ordering {:?}",
                    ALL_ORDERINGS[0]
                ),
            }
        }
        let ids: Vec<i32> = canonical
            .expect("at least one ordering ran")
            .iter()
            .map(|c| c.id.0)
            .collect();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "parse_generic_constraints must sort by id ascending"
        );
    }

    fn d13_case_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/<crate> must have a parent")
            .parent()
            .expect("crates/ must have a parent (repo root)")
            .join("examples/deterministic/d13-generic-constraint")
    }

    fn copy_dir_recursive(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).expect("create_dir_all");
        for entry in std::fs::read_dir(src).expect("read_dir") {
            let entry = entry.expect("dir entry");
            let file_type = entry.file_type().expect("file_type");
            let src_path = entry.path();
            let dst_path = dst.join(entry.file_name());
            if file_type.is_dir() {
                if entry.file_name() == "output" {
                    continue;
                }
                copy_dir_recursive(&src_path, &dst_path);
            } else {
                std::fs::copy(&src_path, &dst_path).expect("copy file");
            }
        }
    }

    /// Overwrite `constraints/generic_constraint_bounds.parquet` with bound rows
    /// for all 3 [`CONSTRAINT_DEFS`] across both d13 stages: `cap_loose <= 25`,
    /// `band` in `[3, 8]`, `floor_trivial >= 0`.
    fn write_generic_constraint_bounds_parquet(path: &Path) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("constraint_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("block_id", DataType::Int32, true),
            Field::new("bound_lower", DataType::Float64, true),
            Field::new("bound_upper", DataType::Float64, true),
        ]));

        let constraint_ids = vec![1, 1, 2, 2, 3, 3];
        let stage_ids = vec![0, 1, 0, 1, 0, 1];
        let block_ids: Int32Array = vec![None, None, None, None, None, None]
            .into_iter()
            .collect();
        // constraint 1 = cap_loose (<=25, upper-only); constraint 2 = band
        // ([3, 8], two-sided); constraint 3 = floor_trivial (>=0, lower-only).
        let bound_lowers: Float64Array =
            vec![None, None, Some(3.0), Some(3.0), Some(0.0), Some(0.0)]
                .into_iter()
                .collect();
        let bound_uppers: Float64Array =
            vec![Some(25.0), Some(25.0), Some(8.0), Some(8.0), None, None]
                .into_iter()
                .collect();

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(constraint_ids)),
                Arc::new(Int32Array::from(stage_ids)),
                Arc::new(block_ids),
                Arc::new(bound_lowers),
                Arc::new(bound_uppers),
            ],
        )
        .expect("valid record batch");

        let file = std::fs::File::create(path).expect("create parquet file");
        let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter::try_new");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");
    }

    /// A fresh copy of `d13-generic-constraint` with `constraints/generic_constraints.json`
    /// (3 constraints in `order`) and `constraints/generic_constraint_bounds.parquet`
    /// (fixed content, order-independent) replaced. Never mutates the committed
    /// example — everything is written into a fresh `TempDir`.
    fn build_permuted_case(order: &[usize; 3]) -> tempfile::TempDir {
        let tmp = tempfile::tempdir().expect("tempdir");
        copy_dir_recursive(&d13_case_dir(), tmp.path());
        std::fs::write(
            tmp.path().join("constraints/generic_constraints.json"),
            generic_constraints_json(order),
        )
        .expect("write generic_constraints.json");
        write_generic_constraint_bounds_parquet(
            &tmp.path()
                .join("constraints/generic_constraint_bounds.parquet"),
        );
        tmp
    }

    /// End-to-end tier: every ordering of
    /// `generic_constraints.json`'s 3 constraints (including `band`, the range
    /// one) produces a bit-identical LP (`frozen_templates`' CSC arrays and row
    /// bounds) and a bit-identical result (`final_lb`) through the real
    /// `novomodelo_io::load_case_with_artifacts -> train` pipeline. Gated behind
    /// `slow-tests`: it builds and trains 6 full case directories.
    #[test]
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "slow: run with --features slow-tests"
    )]
    fn declaration_order_invariance_full_pipeline() {
        #[allow(clippy::type_complexity)]
        let mut baseline: Option<(
            u64,
            Vec<f64>,
            Vec<Vec<f64>>,
            Vec<Vec<f64>>,
            Vec<Vec<i32>>,
            Vec<Vec<i32>>,
            Vec<Vec<f64>>,
        )> = None;

        for order in ALL_ORDERINGS {
            let tmp = build_permuted_case(&order);
            let dir = tmp.path();

            let config = novomodelo_io::parse_config(&dir.join("config.json")).expect("config");
            let novomodelo_io::LoadedCase { system, artifacts } =
                novomodelo_io::load_case_with_artifacts(dir).expect("load_case must succeed");

            let ids: Vec<i32> = system
                .generic_constraints()
                .iter()
                .map(|c| c.id.0)
                .collect();
            assert_eq!(
                ids,
                vec![1, 2, 3],
                "system.generic_constraints() must be canonically id-sorted regardless \
                 of generic_constraints.json's declared order {order:?}"
            );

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
            let hydro_models = prepare_hydro_models(&system, dir, false)
                .expect("prepare_hydro_models must succeed");
            let mut setup = StudySetup::new(
                &system,
                &config,
                stochastic,
                hydro_models,
                Vec::new(),
                ScenarioLayer::default(),
            )
            .expect("StudySetup::new must succeed");

            let comm = StubComm;
            let mut solver = ActiveSolver::new().expect("ActiveSolver::new");
            let outcome = setup
                .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
                .expect("train must not return Err");
            assert!(
                outcome.error.is_none(),
                "training error for ordering {order:?}: {:?}",
                outcome.error
            );

            let templates = outcome
                .result
                .frozen_templates
                .expect("frozen_templates must be Some");
            let signature = (
                outcome.result.iterations,
                vec![outcome.result.final_lb],
                templates
                    .iter()
                    .map(|t| t.row_lower.clone())
                    .collect::<Vec<_>>(),
                templates
                    .iter()
                    .map(|t| t.row_upper.clone())
                    .collect::<Vec<_>>(),
                templates
                    .iter()
                    .map(|t| t.col_starts.clone())
                    .collect::<Vec<_>>(),
                templates
                    .iter()
                    .map(|t| t.row_indices.clone())
                    .collect::<Vec<_>>(),
                templates
                    .iter()
                    .map(|t| t.values.clone())
                    .collect::<Vec<_>>(),
            );

            match &baseline {
                None => baseline = Some(signature),
                Some(base) => {
                    assert_eq!(
                        base.0, signature.0,
                        "iterations differ for ordering {order:?}"
                    );
                    assert_eq!(
                        base.1[0].to_bits(),
                        signature.1[0].to_bits(),
                        "final_lb differs for ordering {order:?}: {} vs baseline {}",
                        signature.1[0],
                        base.1[0]
                    );
                    assert_eq!(
                        base.2, signature.2,
                        "row_lower differs for ordering {order:?}"
                    );
                    assert_eq!(
                        base.3, signature.3,
                        "row_upper differs for ordering {order:?}"
                    );
                    assert_eq!(
                        base.4, signature.4,
                        "col_starts differs for ordering {order:?}"
                    );
                    assert_eq!(
                        base.5, signature.5,
                        "row_indices differs for ordering {order:?}"
                    );
                    assert_eq!(
                        base.6, signature.6,
                        "CSC values differ for ordering {order:?}"
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------------
    // range vs. two-row solution equivalence
    // ---------------------------------------------------------------------------

    /// The same `[3, 8]` band expressed as one `range`
    /// constraint versus a `>= 3` plus a `<= 8` constraint reaches equal optimal
    /// objective and equal primals within the suite's tolerance. Duals and row
    /// counts are never compared — the two formulations have different row
    /// counts by construction and may settle on a different-but-equally-valid
    /// vertex.
    #[test]
    fn range_matches_two_row_formulation_objective_and_primals() {
        let mut config = build_config(2);
        config.simulation.enabled = true;
        config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 1 });

        let (range_constraints, range_bounds) = build_band_constraints(true);
        let (two_row_constraints, two_row_bounds) = build_band_constraints(false);

        let mut setup_range =
            build_setup_in_code(build_system(range_constraints, range_bounds), &config);
        let mut setup_two_row =
            build_setup_in_code(build_system(two_row_constraints, two_row_bounds), &config);

        let range_scenarios = run_simulation(&mut setup_range, 1);
        let two_row_scenarios = run_simulation(&mut setup_two_row, 1);

        assert_eq!(range_scenarios.len(), 1);
        assert_eq!(two_row_scenarios.len(), 1);

        let range_total = range_scenarios[0].total_cost;
        let two_row_total = two_row_scenarios[0].total_cost;
        assert!(
            (range_total - two_row_total).abs() < 1e-6,
            "range and two-row formulations of the same band must reach the same \
             optimal objective: range={range_total}, two_row={two_row_total}"
        );

        assert_eq!(
            range_scenarios[0].stages.len(),
            two_row_scenarios[0].stages.len()
        );
        for (rs, ts) in range_scenarios[0]
            .stages
            .iter()
            .zip(two_row_scenarios[0].stages.iter())
        {
            let r_rows: Vec<_> = thermal_block_rows(&rs.thermals, range_thermal_id().0).collect();
            let t_rows: Vec<_> = thermal_block_rows(&ts.thermals, range_thermal_id().0).collect();
            assert_eq!(r_rows.len(), 1);
            assert_eq!(t_rows.len(), 1);
            let r_gen = held(r_rows[0].generation_mw);
            let t_gen = held(t_rows[0].generation_mw);
            assert!(
                (r_gen - t_gen).abs() < 1e-6,
                "stage {}: range T0 generation {r_gen} must match two-row T0 \
                 generation {t_gen} within tolerance",
                rs.stage_id
            );
            assert!(
                (r_gen - 8.0).abs() < 1e-6,
                "stage {}: both formulations must dispatch T0 at the band's upper \
                 bound (8 MW); got {r_gen}",
                rs.stage_id
            );
        }
    }
}

mod simulation_cut_set {
    //! Simulation builds each stage LP from the chosen cut set and applies the
    //! training basis by slot over its rows: under `All` the LP holds the cuts
    //! selection and the cap deactivated, and a run with nothing deactivated
    //! has one set.
    use novomodelo_io::constraints::ScenarioLayer;

    use novomodelo_sddp::scenario_result_channel;
    use std::path::Path;

    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_io::Config;
    use novomodelo_io::config::{
        SelectionMethod, SimulationSelection, StoppingRuleConfig, TrainingSelection,
    };
    use novomodelo_sddp::cut::CutSet;
    use novomodelo_sddp::{
        SimulationScenarioResult, StudySetup, TrainingResult, hydro_models::prepare_hydro_models,
        setup::prepare_stochastic,
    };
    use novomodelo_solver::{ActiveSolver, StageTemplate};

    use super::common::{StubComm, positive};

    const FORWARD_PASSES: u32 = 3;
    const ITERATIONS: u32 = 8;
    const SCENARIOS: u32 = 4;

    fn level1() -> SelectionMethod {
        SelectionMethod::Level1 {
            check_frequency: positive(2),
            lookback_iterations: None,
        }
    }

    fn train_d03(configure: impl FnOnce(&mut Config)) -> (StudySetup, TrainingResult) {
        let case_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/<crate> must have a parent")
            .parent()
            .expect("crates/ must have a parent (repo root)")
            .join("examples/deterministic/d03-two-hydro-cascade");
        let mut config =
            novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");
        config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: ITERATIONS,
        }]);
        config.simulation.enabled = true;
        config.simulation.selection = Some(SimulationSelection::Sampled {
            num_scenarios: SCENARIOS,
        });
        configure(&mut config);

        let novomodelo_io::LoadedCase { system, artifacts } =
            novomodelo_io::load_case_with_artifacts(&case_dir).expect("load_case must succeed");
        let prepared = prepare_stochastic(
            system,
            &case_dir,
            &artifacts,
            &config,
            42,
            &ScenarioSource::default(),
            None,
        )
        .expect("prepare_stochastic must succeed");
        let system = prepared.system;
        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("prepare_hydro_models must succeed");
        let mut setup = StudySetup::new(
            &system,
            &config,
            prepared.stochastic,
            hydro_models,
            Vec::new(),
            ScenarioLayer::default(),
        )
        .expect("StudySetup must build");

        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "expected no training error, got: {:?}",
            outcome.error
        );
        assert_eq!(outcome.result.iterations, u64::from(ITERATIONS));
        (setup, outcome.result)
    }

    /// Simulates on a fresh workspace pool with the setup's cut set and the
    /// run's bases; returns the scenario results by id and the summed basis
    /// rejections.
    pub(super) fn simulate_with(
        setup: &StudySetup,
        result: &TrainingResult,
        frozen_templates: Option<&[StageTemplate]>,
    ) -> (Vec<SimulationScenarioResult>, u64) {
        let comm = StubComm;
        let mut pool = setup
            .create_workspace_pool(&comm, 1, ActiveSolver::new)
            .expect("simulation workspace pool must build");
        let (result_tx, result_rx) =
            scenario_result_channel(setup.simulation_config.io_channel_capacity);
        let drain = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

        let run = setup
            .simulate(
                &mut pool.workspaces,
                &comm,
                &result_tx,
                None,
                frozen_templates,
                &result.basis_cache,
            )
            .expect("simulate must return Ok");

        drop(result_tx);
        let mut scenarios = drain.join().expect("drain thread must not panic");
        scenarios.sort_by_key(|scenario| scenario.scenario_id);
        let rejections = run
            .solver_stats
            .iter()
            .map(|(_, _, delta)| delta.basis_consistency_failures)
            .sum();
        (scenarios, rejections)
    }

    /// `Debug` prints the shortest text that parses back to the same bits, so
    /// equal text is bitwise-equal results.
    pub(super) fn bitwise(scenarios: &[SimulationScenarioResult]) -> String {
        format!("{scenarios:?}")
    }

    fn counts_per_pool(setup: &StudySetup) -> Vec<(usize, usize)> {
        setup
            .fcf
            .pools
            .iter()
            .map(|pool| (pool.count_in(CutSet::All), pool.active_count()))
            .collect()
    }

    #[test]
    fn simulating_all_cuts_matches_the_flagged_twin() {
        let (mut setup, result) = train_d03(|config| {
            config.training.cut_selection.selection = Some(level1());
            config.training.cut_selection.max_active_per_stage = Some(FORWARD_PASSES);
        });
        let counts = counts_per_pool(&setup);
        let interior = &counts[1..counts.len() - 1];
        assert!(
            interior.iter().any(|&(all, active)| all > active),
            "no interior pool holds a cut outside its active cuts, (all, active) per pool: \
             {counts:?}"
        );
        let frozen_templates = result
            .frozen_templates
            .as_deref()
            .expect("training must produce frozen templates");

        setup.simulation_cut_set = CutSet::All;
        let (all, rejections) = simulate_with(&setup, &result, Some(frozen_templates));
        assert_eq!(all.len(), SCENARIOS as usize);
        assert_eq!(rejections, 0, "the basis must apply over the rows of All");

        let mut twin = setup.fcf.clone();
        for (pool_id, pool) in setup.fcf.pools.iter().enumerate() {
            for (slot, _, _) in pool.cuts_in(CutSet::All) {
                twin.set_active(pool_id, u32::try_from(slot).expect("slot fits"), true);
            }
        }
        setup.replace_fcf(twin);
        setup.simulation_cut_set = CutSet::Active;
        let (flagged, twin_rejections) = simulate_with(&setup, &result, None);

        assert_eq!(twin_rejections, 0);
        assert_eq!(bitwise(&all), bitwise(&flagged));
    }

    #[test]
    fn selection_off_simulates_identically_under_either_cut_set() {
        let (mut setup, result) = train_d03(|config| {
            config.training.cut_selection.selection = None;
            config.training.cut_selection.max_active_per_stage = None;
        });
        assert!(
            counts_per_pool(&setup)
                .iter()
                .zip(&setup.fcf.pools)
                .all(|(&(all, active), pool)| all == active && active == pool.populated()),
            "a run without selection or a cap deactivates nothing"
        );
        let frozen_templates = result
            .frozen_templates
            .as_deref()
            .expect("training must produce frozen templates");

        setup.simulation_cut_set = CutSet::Active;
        let (active, active_rejections) = simulate_with(&setup, &result, Some(frozen_templates));
        setup.simulation_cut_set = CutSet::All;
        let (all, all_rejections) = simulate_with(&setup, &result, Some(frozen_templates));

        assert_eq!((active_rejections, all_rejections), (0, 0));
        assert_eq!(all.len(), SCENARIOS as usize);
        assert_eq!(bitwise(&all), bitwise(&active));
    }

    #[test]
    fn a_dynamic_run_has_one_cut_set() {
        let (setup, _) = train_d03(|config| {
            config.training.cut_selection.selection = Some(SelectionMethod::Dynamic {
                start_iteration: positive(2),
                seed_window: 5,
                candidate_recency: None,
                max_added_per_round: positive(10),
                violation_tolerance: None,
            });
        });

        for (pool_id, pool) in setup.fcf.pools.iter().enumerate() {
            assert_eq!(
                pool.count_in(CutSet::All),
                pool.active_count(),
                "pool {pool_id}: no cut is deactivated under dynamic selection"
            );
        }
    }
}

mod solve_cache_equivalence {
    use std::path::Path;

    use novomodelo_comm::{BackendKind, Communicator, LocalBackend, create_communicator};
    use novomodelo_io::config::{
        BackwardScheduler, InflowResidualDistribution, SelectionMethod, StoppingRuleConfig,
        TrainingSelection,
    };
    use novomodelo_sddp::test_support::decks::committed_decks;
    use novomodelo_sddp::test_support::template_structure::state_lag_dims;
    use novomodelo_sddp::{
        BoundaryStateRequirements, SolverProfiles, SolverStatsDelta, StudySetup, TrainingOutcome,
    };
    use novomodelo_solver::ActiveSolver;

    use super::common::in_code_studies::{FphaLagOptions, fpha_lag_study_with};
    use super::common::stored_cut_oracles::apply_oracle_config;
    use super::common::{
        StubComm, build_setup_in_code_with_models, fresh_system_and_setup_with,
        fresh_system_and_setup_with_boundary, inject_synthetic_boundary_cut, is_chain, positive,
    };

    type Run = (StudySetup, TrainingOutcome);

    const BY_SCENARIO: BackwardScheduler = BackwardScheduler::ByScenario {};
    const BY_NODE: BackwardScheduler = BackwardScheduler::ByNode { block_size: None };
    const FORWARD_PASSES: u32 = 2;
    const ITERATIONS: u32 = 5;
    const FULL_LANE_GROUP_ROWS: usize = 8;
    const WORLD_OPENINGS: usize = 3;
    const WORLD_FORWARD_PASSES: u32 = 8;
    const WORLD_ITERATIONS: u32 = 2;
    const LAGLESS_DECK: &str = "examples/deterministic/d28-decomp-weekly-monthly";
    const BOUNDARY_LAG_DEPTH: u32 = 1;
    const BOUNDARY_INTERCEPT: f64 = 1.0e4;
    const BOUNDARY_LAG_SLOPE: f64 = -0.01;

    fn lag_study(
        openings: usize,
        forward_passes: u32,
        iterations: u32,
        selection: Option<SelectionMethod>,
    ) -> StudySetup {
        let (system, mut config, hydro_models) = fpha_lag_study_with(FphaLagOptions {
            openings,
            ..FphaLagOptions::default()
        });
        config.training.selection = Some(TrainingSelection::sampled(forward_passes));
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: iterations,
        }]);
        config.training.cut_selection.selection = selection;
        build_setup_in_code_with_models(system, &config, hydro_models)
    }

    fn lognormal_lag_study() -> StudySetup {
        let (system, mut config, hydro_models) = fpha_lag_study_with(FphaLagOptions {
            openings: WORLD_OPENINGS,
            ..FphaLagOptions::default()
        });
        config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: ITERATIONS,
        }]);
        config.training.cut_selection.selection = None;
        config.modeling.inflow_residual.distribution = InflowResidualDistribution::Lognormal3p;
        build_setup_in_code_with_models(system, &config, hydro_models)
    }

    fn train(mut setup: StudySetup, comm: &impl Communicator, profiles: SolverProfiles) -> Run {
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train_with_solver_profiles(&mut solver, comm, 2, ActiveSolver::new, profiles)
            .expect("train_with_solver_profiles must return Ok");
        assert!(
            outcome.error.is_none(),
            "expected no training error, got: {:?}",
            outcome.error
        );
        (setup, outcome)
    }

    fn assert_same_bits(label: &str, cached: &Run, bypassed: &Run) {
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (cached_result, bypassed_result) = (&cached.1.result, &bypassed.1.result);
        assert_eq!(
            cached_result.final_lb.to_bits(),
            bypassed_result.final_lb.to_bits(),
            "{label}: final_lb"
        );
        assert_eq!(
            cached_result.iterations, bypassed_result.iterations,
            "{label}: iterations"
        );
        assert_eq!(
            bits(&cached_result.lower_bound_history),
            bits(&bypassed_result.lower_bound_history),
            "{label}: lower_bound_history"
        );
        assert_eq!(
            cached.0.fcf.pools.len(),
            bypassed.0.fcf.pools.len(),
            "{label}: pool count"
        );
        for (pool_id, (cached_pool, bypassed_pool)) in cached
            .0
            .fcf
            .pools
            .iter()
            .zip(&bypassed.0.fcf.pools)
            .enumerate()
        {
            assert_eq!(
                cached_pool.populated(),
                bypassed_pool.populated(),
                "{label}: pool {pool_id} populated"
            );
            assert_eq!(
                bits(cached_pool.intercepts_prefix()),
                bits(bypassed_pool.intercepts_prefix()),
                "{label}: pool {pool_id} intercepts"
            );
            assert_eq!(
                bits(cached_pool.coefficients_prefix()),
                bits(bypassed_pool.coefficients_prefix()),
                "{label}: pool {pool_id} coefficients"
            );
        }
    }

    fn stores_a_lag_cut(setup: &StudySetup) -> bool {
        let training_ctx = setup.training_ctx();
        setup.fcf.pools.iter().enumerate().any(|(pool_id, pool)| {
            let lag_slots = training_ctx.cut_state_layouts[pool_id].lag_point().full();
            (0..pool.populated()).any(|slot| {
                pool.coefficient_row(slot)[lag_slots.clone()]
                    .iter()
                    .any(|&c| c != 0.0)
            })
        })
    }

    fn train_cached_and_bypassed(
        build: impl Fn() -> StudySetup,
        comm: &impl Communicator,
        backward_scheduler: BackwardScheduler,
    ) -> (Run, Run) {
        let leg = |bypass_solve_caches| {
            let profiles = SolverProfiles {
                backward_scheduler,
                bypass_solve_caches,
                ..SolverProfiles::default()
            };
            train(build(), comm, profiles)
        };
        (leg(false), leg(true))
    }

    fn largest_frozen_pin(setup: &StudySetup, last_iteration: u64) -> usize {
        setup
            .fcf
            .pools
            .iter()
            .skip(1)
            .map(|pool| {
                (0..pool.populated())
                    .filter(|&slot| {
                        pool.is_active(slot)
                            && pool.metadata(slot).iteration_generated < last_iteration
                    })
                    .count()
            })
            .max()
            .expect("a chain has pools")
    }

    #[test]
    fn fpha_lag_study_trains_to_the_same_bits_with_the_solve_caches_bypassed() {
        for backward_scheduler in [BY_SCENARIO, BY_NODE] {
            let (cached, bypassed) = train_cached_and_bypassed(
                || lag_study(1, FORWARD_PASSES, ITERATIONS, None),
                &StubComm,
                backward_scheduler,
            );
            let label = format!("{backward_scheduler:?}");

            assert!(is_chain(&cached.0), "{label}: the study must be a chain");
            assert!(
                stores_a_lag_cut(&cached.0),
                "{label}: no stored cut has a nonzero lag coefficient"
            );
            let frozen_rows = largest_frozen_pin(&cached.0, cached.1.result.iterations);
            assert!(
                frozen_rows >= FULL_LANE_GROUP_ROWS,
                "{label}: the largest backward pin holds {frozen_rows} frozen rows, below the \
                 {FULL_LANE_GROUP_ROWS} of a full lane group"
            );
            assert_same_bits(&label, &cached, &bypassed);
            assert_eq!(cached.1.slab_misses, 0, "{label}: cached slab misses");
            assert!(
                bypassed.1.slab_misses > 0,
                "{label}: the bypass recomputed no bracket"
            );
        }
    }

    #[test]
    fn lognormal_lag_study_trains_to_the_same_bits_with_the_solve_caches_bypassed() {
        for backward_scheduler in [BY_SCENARIO, BY_NODE] {
            let (cached, bypassed) =
                train_cached_and_bypassed(lognormal_lag_study, &StubComm, backward_scheduler);
            let label = format!("lognormal {backward_scheduler:?}");

            assert!(
                stores_a_lag_cut(&cached.0),
                "{label}: no stored cut has a nonzero lag coefficient"
            );
            assert_same_bits(&label, &cached, &bypassed);
            assert_eq!(cached.1.slab_misses, 0, "{label}: cached slab misses");
        }
    }

    #[test]
    fn fpha_lag_study_trains_to_the_same_bits_with_the_solve_caches_bypassed_under_dynamic_cut_selection()
     {
        let selection_start = ITERATIONS - 1;
        let selection = SelectionMethod::Dynamic {
            start_iteration: positive(selection_start),
            seed_window: 5,
            candidate_recency: None,
            max_added_per_round: positive(10),
            violation_tolerance: None,
        };
        for backward_scheduler in [BY_SCENARIO, BY_NODE] {
            let (cached, bypassed) = train_cached_and_bypassed(
                || lag_study(1, FORWARD_PASSES, ITERATIONS, Some(selection.clone())),
                &StubComm,
                backward_scheduler,
            );
            let label = format!("{backward_scheduler:?}");

            let backward = SolverStatsDelta::aggregate(
                cached
                    .1
                    .result
                    .solver_stats_log
                    .iter()
                    .filter(|entry| {
                        entry.phase == "backward" && entry.iteration >= u64::from(selection_start)
                    })
                    .map(|entry| &entry.delta),
            );
            assert!(
                backward.lp_solves > 0 && backward.basis_offered == 0,
                "{label}: selection was inactive from iteration {selection_start}: the backward \
                 offered {} bases over {} solves",
                backward.basis_offered,
                backward.lp_solves
            );
            assert_same_bits(&label, &cached, &bypassed);
        }
    }

    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow: trains on the MPI world")]
    fn fpha_lag_study_trains_to_the_same_bits_with_the_solve_caches_bypassed_on_the_world() {
        let world =
            create_communicator(BackendKind::Auto).expect("communicator construction must succeed");
        assert!(
            2 * world.size() <= usize::try_from(WORLD_FORWARD_PASSES).unwrap(),
            "{WORLD_FORWARD_PASSES} forward passes leave a rank of {} without trials",
            world.size()
        );
        let label = format!("rank {} of {}", world.rank(), world.size());
        let build = || lag_study(WORLD_OPENINGS, WORLD_FORWARD_PASSES, WORLD_ITERATIONS, None);

        let (cached, bypassed) = train_cached_and_bypassed(build, &world, BY_NODE);
        let reference = train(
            build(),
            &LocalBackend,
            SolverProfiles {
                backward_scheduler: BY_NODE,
                ..SolverProfiles::default()
            },
        );

        assert_same_bits(&label, &cached, &bypassed);
        assert_same_bits(&label, &cached, &reference);
        assert_eq!(cached.1.slab_misses, 0, "{label}: cached slab misses");
        assert!(
            bypassed.1.slab_misses > 0,
            "{label}: the bypass recomputed no bracket"
        );
    }

    fn lagless_deck_with_lag_bearing_boundary(deck_dir: &Path, boundary_dir: &Path) -> StudySetup {
        let (_, mut setup) = fresh_system_and_setup_with_boundary(
            deck_dir,
            BoundaryStateRequirements::present(BOUNDARY_LAG_DEPTH),
            apply_oracle_config,
        );
        let lag_dims = state_lag_dims(setup.stage_state());
        let coefficients: Vec<f64> = (0..setup.fcf.state_dimension)
            .map(|dim| {
                if lag_dims.contains(&dim) {
                    BOUNDARY_LAG_SLOPE
                } else {
                    0.0
                }
            })
            .collect();
        inject_synthetic_boundary_cut(&mut setup, boundary_dir, BOUNDARY_INTERCEPT, &coefficients);
        setup
    }

    #[test]
    fn a_lagless_deck_with_a_lag_bearing_boundary_trains_to_the_same_bits_with_the_solve_caches_bypassed()
     {
        let deck = committed_decks()
            .into_iter()
            .find(|deck| deck.key == LAGLESS_DECK)
            .expect("the lagless deck is committed");
        for backward_scheduler in [BY_SCENARIO, BY_NODE] {
            let (cached, bypassed) = train_cached_and_bypassed(
                || {
                    let boundary_dir = tempfile::tempdir().expect("tempdir");
                    lagless_deck_with_lag_bearing_boundary(&deck.dir, boundary_dir.path())
                },
                &StubComm,
                backward_scheduler,
            );
            let label = format!("{backward_scheduler:?}");
            eprintln!(
                "{label}: slab misses cached={} bypassed={}",
                cached.1.slab_misses, bypassed.1.slab_misses
            );

            let par_order = cached.0.training_ctx().stochastic.par().max_order();
            assert!(
                par_order == 0,
                "{label}: the PAR order is {par_order}, not 0"
            );
            let lag_depth = cached.0.stage_state().max_par_order;
            assert!(
                lag_depth == 1,
                "{label}: the lag-state depth is {lag_depth}, not 1"
            );
            assert!(
                bypassed.1.slab_misses > 0,
                "{label}: the bypass recomputed no bracket"
            );
            assert_same_bits(&label, &cached, &bypassed);
        }
    }

    #[test]
    fn lag_cut_guard_is_false_without_inflow_lags() {
        let setup = committed_decks()
            .into_iter()
            .find_map(|deck| {
                let (_, setup) = fresh_system_and_setup_with(&deck.dir, apply_oracle_config);
                (setup.stage_state().max_par_order == 0).then_some(setup)
            })
            .expect("some committed deck has no inflow lags");

        let (trained, _) = train(setup, &StubComm, SolverProfiles::default());

        assert!(
            trained.fcf.pools.iter().any(|pool| pool.populated() > 0),
            "the de-powered deck stored no cut"
        );
        assert!(!stores_a_lag_cut(&trained));
    }

    /// The skip reads the lag-state depth, the boundary's included, never the AR order.
    #[test]
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "trains every committed deck with inflow lags twice"
    )]
    fn every_lagged_deck_trains_to_the_same_bits_with_the_solve_caches_bypassed() {
        let mut selected: Vec<String> = Vec::new();
        let mut powered_decks = 0;
        for deck in committed_decks() {
            let build = || fresh_system_and_setup_with(&deck.dir, apply_oracle_config).1;
            let setup = build();
            if setup.stage_state().max_par_order == 0 {
                continue;
            }
            let cached = train(setup, &StubComm, SolverProfiles::default());
            let bypassed = train(
                build(),
                &StubComm,
                SolverProfiles {
                    bypass_solve_caches: true,
                    ..SolverProfiles::default()
                },
            );

            assert_same_bits(&deck.key, &cached, &bypassed);
            if is_chain(&cached.0) {
                assert_eq!(cached.1.slab_misses, 0, "{}: cached slab misses", deck.key);
            }
            assert!(
                bypassed.1.slab_misses >= cached.1.slab_misses,
                "{}: the bypass missed less than the cache",
                deck.key
            );
            powered_decks += usize::from(stores_a_lag_cut(&cached.0) && bypassed.1.slab_misses > 0);
            selected.push(deck.key.clone());
        }
        eprintln!(
            "selected {} decks: {selected:?}; powered={powered_decks}",
            selected.len()
        );
        assert!(
            !selected.is_empty(),
            "no committed deck has inflow-lag state"
        );
        assert!(
            powered_decks > 0,
            "no deck stored a lag cut and recomputed a bracket under the bypass"
        );
    }
}

mod first_iteration_trial_storage {
    use novomodelo_core::System;
    use novomodelo_io::config::{
        FirstIterationTrialStorage, InflowNonNegativityMethod as CfgInflowMethod,
        StoppingRuleConfig, TrainingSelection,
    };
    use novomodelo_sddp::setup::NodePos;

    use super::common::in_code_studies::{
        chronological_noise_hydro_models, chronological_noise_study, negative_draw_water_value_spec,
    };
    use super::common::{
        build_setup_in_code_with_models, stored_trial_states, train_storing_trial_states,
    };

    const FORWARD_PASSES: usize = 4;
    const N_HYDROS: usize = 2;

    fn study() -> (System, novomodelo_io::Config) {
        chronological_noise_study(&negative_draw_water_value_spec(CfgInflowMethod::Truncation))
    }

    /// The root stage's trial states of every iteration, in slot order.
    fn root_trial_states(
        first_iteration_trial_storage: FirstIterationTrialStorage,
        iterations: u32,
    ) -> Vec<Vec<f64>> {
        let spec = negative_draw_water_value_spec(CfgInflowMethod::Truncation);
        let (system, mut config) = chronological_noise_study(&spec);
        config.training.selection = Some(TrainingSelection::Sampled {
            forward_passes: u32::try_from(FORWARD_PASSES).expect("forward passes fit u32"),
            first_iteration_trial_storage,
        });
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: iterations,
        }]);
        let hydro_models = chronological_noise_hydro_models(&spec, &system);
        let mut setup = build_setup_in_code_with_models(system, &config, hydro_models);
        train_storing_trial_states("storage grid study", &mut setup);
        stored_trial_states(&setup, NodePos(0))
    }

    /// derived: pass `k` of `N` holds `min + (k / N) * (max - min)` of each hydro.
    fn grid_storage(pass: usize) -> Vec<f64> {
        let (system, _) = study();
        let share = [0.25, 0.5, 0.75, 1.0][pass];
        system
            .hydros()
            .iter()
            .map(|h| h.min_storage_hm3 + share * (h.max_storage_hm3 - h.min_storage_hm3))
            .collect()
    }

    #[test]
    fn the_first_backward_pass_visits_the_even_storage_grid() {
        let states = root_trial_states(FirstIterationTrialStorage::StorageGrid, 1);

        assert_eq!(states.len(), FORWARD_PASSES);
        for (pass, state) in states.iter().enumerate() {
            assert_eq!(state[..N_HYDROS], grid_storage(pass)[..], "pass {pass}");
        }
    }

    #[test]
    fn without_the_option_the_first_backward_pass_visits_the_forward_storage() {
        let states = root_trial_states(FirstIterationTrialStorage::Forward, 1);

        assert!(
            (0..FORWARD_PASSES).any(|pass| states[pass][..N_HYDROS] != grid_storage(pass)[..]),
            "the forward path must differ from the grid for the grid test to have power"
        );
    }

    #[test]
    fn the_grid_keeps_the_inflow_lags_of_the_forward_path() {
        let on_grid = root_trial_states(FirstIterationTrialStorage::StorageGrid, 1);
        let forward = root_trial_states(FirstIterationTrialStorage::Forward, 1);

        assert!(
            on_grid[0].len() > N_HYDROS,
            "the study must carry inflow lags"
        );
        for (pass, (grid_state, forward_state)) in on_grid.iter().zip(&forward).enumerate() {
            assert_eq!(
                grid_state[N_HYDROS..],
                forward_state[N_HYDROS..],
                "pass {pass}"
            );
        }
    }

    #[test]
    fn iterations_after_the_first_visit_the_forward_storage() {
        let states = root_trial_states(FirstIterationTrialStorage::StorageGrid, 2);

        assert_eq!(states.len(), 2 * FORWARD_PASSES);
        assert!(
            (0..FORWARD_PASSES)
                .any(|pass| states[FORWARD_PASSES + pass][..N_HYDROS] != grid_storage(pass)[..]),
            "iteration 2 must leave the grid"
        );
    }
}

#[path = "cut_basis/cut_row_push_coverage.rs"]
mod cut_row_push_coverage;

#[path = "cut_basis/boundary_lag_civil_month.rs"]
mod boundary_lag_civil_month;

#[path = "cut_basis/lag_calendar_fixtures.rs"]
mod lag_calendar_fixtures;

#[path = "cut_basis/boundary_lag_period_dating.rs"]
mod boundary_lag_period_dating;

#[path = "cut_basis/boundary_period_dated_load.rs"]
mod boundary_period_dated_load;
