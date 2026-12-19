//! The forward passes of the iterations a recorder lists, sampled or enumerated, are sent through
//! it, one record per pass or per path, and a dropped receiver aborts training.

use std::collections::{BTreeSet, HashMap};
use std::sync::mpsc::{self, sync_channel};
use std::thread;

use novomodelo_core::TrainingEvent;
use novomodelo_io::config::{BackwardScheduler, StoppingRuleConfig, TrainingSelection};
use novomodelo_io::output::ExportedIterations;
use novomodelo_sddp::forward::{ForwardPassRecord, ForwardRecorder};
use novomodelo_sddp::test_support::{
    BRANCHING_TREE_LEFT_WEIGHT, BRANCHING_TREE_RIGHT_WEIGHT, WATER_BINDING_INFLOWS,
    attach_forward_recorder, branching_tree_setup_enumerated, external_fan_leaf_weight,
    water_binding_external_fan_setup, with_backward_phase_probe,
};
use novomodelo_sddp::training::TrainingOutcome;
use novomodelo_sddp::{ForwardPassExportError, SddpError, StudySetup};
use novomodelo_solver::ActiveSolver;

use crate::bits;
use crate::common::in_code_studies::{FphaLagOptions, fpha_lag_study_with};
use crate::common::row_layout::hydro_stage_value;
use crate::common::{StubComm, build_setup_in_code_with_models};

const FORWARD_PASSES: u32 = 4;
const ITERATIONS: u32 = 3;
const OPENINGS: usize = 3;
const THREADS: usize = 2;
const CHANNEL_CAPACITY: usize = 2;
const RECORDED: [u64; 2] = [2, 3];
const TREE_PATHS: usize = 4;
const TREE_ITERATIONS: u32 = 3;
const TREE_RECORDED_ITERATION: u64 = 2;
const FAN_LEAVES: usize = 3;
const FAN_ITERATIONS: u32 = 4;
const PROBABILITY_TOLERANCE: f64 = 1.0e-12;

fn study() -> StudySetup {
    let (system, mut config, hydro_models) = fpha_lag_study_with(FphaLagOptions {
        openings: OPENINGS,
        ..FphaLagOptions::default()
    });
    config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
    config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
        limit: ITERATIONS,
    }]);
    build_setup_in_code_with_models(system, &config, hydro_models)
}

fn train(setup: &mut StudySetup) -> TrainingOutcome {
    let mut solver = ActiveSolver::new().unwrap();
    setup
        .train(
            &mut solver,
            &StubComm,
            THREADS,
            ActiveSolver::new,
            None,
            None,
        )
        .unwrap()
}

#[test]
fn sampled_recorder_receives_one_record_per_pass() {
    let mut setup = study();
    let num_stages = setup.num_stages();
    let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
    let drain = thread::spawn(move || rx.into_iter().collect::<Vec<ForwardPassRecord>>());
    attach_forward_recorder(
        &mut setup,
        ForwardRecorder::new(
            ExportedIterations::Listed {
                values: RECORDED.to_vec(),
            },
            tx,
        ),
    );

    let outcome = train(&mut setup);
    assert!(outcome.error.is_none(), "{:?}", outcome.error);
    assert_eq!(outcome.result.iterations, u64::from(ITERATIONS));
    drop(setup);
    let records = drain.join().unwrap();

    let received: Vec<(u64, u32)> = records
        .iter()
        .map(|record| (record.iteration, record.forward_pass))
        .collect();
    let expected: BTreeSet<(u64, u32)> = RECORDED
        .iter()
        .flat_map(|&iteration| (0..FORWARD_PASSES).map(move |pass| (iteration, pass)))
        .collect();
    assert_eq!(
        received.len(),
        expected.len(),
        "one record per recorded pass"
    );
    assert_eq!(received.into_iter().collect::<BTreeSet<_>>(), expected);

    for record in &records {
        assert!(record.probability.is_none());
        assert_eq!(record.result.scenario_id, record.forward_pass);
        assert!(record.result.total_cost.is_finite());
        assert_eq!(record.result.stages.len(), num_stages);
        assert_eq!(record.draws.len(), num_stages);
    }
    assert!(
        records
            .iter()
            .flat_map(|record| &record.draws)
            .any(|draw| draw.inflow.is_some()),
        "no draw names an inflow member, so the draws were not read from the sampler"
    );
}

#[test]
fn a_dropped_receiver_aborts_training_with_the_export_error() {
    let mut setup = study();
    let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
    drop(rx);
    attach_forward_recorder(
        &mut setup,
        ForwardRecorder::new(
            ExportedIterations::Listed {
                values: vec![RECORDED[0]],
            },
            tx,
        ),
    );

    let outcome = train(&mut setup);
    assert!(
        matches!(
            outcome.error,
            Some(SddpError::ForwardPassExport(
                ForwardPassExportError::ReceiverClosed { iteration, .. }
            )) if iteration == RECORDED[0]
        ),
        "{:?}",
        outcome.error
    );
    assert_eq!(outcome.result.iterations, RECORDED[0] - 1);
}

#[test]
fn recording_leaves_the_training_bounds_unchanged() {
    let plain = train(&mut study());

    let mut setup = study();
    let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
    let drain = thread::spawn(move || rx.into_iter().count());
    attach_forward_recorder(
        &mut setup,
        ForwardRecorder::new(ExportedIterations::Rolling { count: u64::MAX }, tx),
    );
    let recorded = train(&mut setup);
    drop(setup);
    assert!(recorded.error.is_none(), "{:?}", recorded.error);
    assert_eq!(
        drain.join().unwrap(),
        (ITERATIONS * FORWARD_PASSES) as usize
    );

    assert_eq!(
        bits(&recorded.result.lower_bound_history),
        bits(&plain.result.lower_bound_history)
    );
    assert_eq!(
        bits(&[recorded.result.final_ub, recorded.result.final_ub_std]),
        bits(&[plain.result.final_ub, plain.result.final_ub_std])
    );
}

fn stage_json(stage: &novomodelo_sddp::SimulationStageResult) -> String {
    serde_json::to_string(stage).unwrap()
}

fn record_tree(threads: usize) -> (Vec<ForwardPassRecord>, Vec<f64>, usize) {
    let mut setup = branching_tree_setup_enumerated(TREE_ITERATIONS);
    let num_stages = setup.num_stages();
    let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
    let drain = thread::spawn(move || rx.into_iter().collect::<Vec<ForwardPassRecord>>());
    attach_forward_recorder(
        &mut setup,
        ForwardRecorder::new(
            ExportedIterations::Listed {
                values: vec![TREE_RECORDED_ITERATION],
            },
            tx,
        ),
    );
    let scenario_costs = with_backward_phase_probe(
        &mut setup,
        &StubComm,
        threads,
        BackwardScheduler::default(),
        |mut probe| {
            probe.run_iteration(TREE_RECORDED_ITERATION - 1).unwrap();
            probe
                .run_forward_pass_only(TREE_RECORDED_ITERATION)
                .unwrap()
                .scenario_costs
        },
    )
    .unwrap();
    drop(setup);
    let mut records = drain.join().unwrap();
    records.sort_by_key(|record| record.forward_pass);
    (records, scenario_costs, num_stages)
}

#[test]
fn enumerated_recorder_receives_one_record_per_path() {
    for threads in [1, 2] {
        let (records, scenario_costs, num_stages) = record_tree(threads);

        assert_eq!(records.len(), TREE_PATHS, "{threads} threads");
        assert_eq!(scenario_costs.len(), TREE_PATHS, "{threads} threads");
        assert_eq!(
            records
                .iter()
                .map(|record| record.forward_pass as usize)
                .collect::<Vec<_>>(),
            (0..TREE_PATHS).collect::<Vec<_>>(),
            "{threads} threads"
        );

        let [left, right] = [BRANCHING_TREE_LEFT_WEIGHT, BRANCHING_TREE_RIGHT_WEIGHT];
        let expected = [left * left, left * right, right * left, right * right];
        let mut total = 0.0;
        for (record, expected) in records.iter().zip(expected) {
            let probability = record.probability.unwrap();
            assert!(
                (probability - expected).abs() <= PROBABILITY_TOLERANCE,
                "{threads} threads: path {} has probability {probability}, derived {expected}",
                record.forward_pass
            );
            total += probability;
        }
        assert!(
            (total - 1.0).abs() <= PROBABILITY_TOLERANCE,
            "{threads} threads: probabilities sum to {total}"
        );

        for record in &records {
            let path = record.forward_pass as usize;
            assert_eq!(record.iteration, TREE_RECORDED_ITERATION);
            assert_eq!(record.result.scenario_id, record.forward_pass);
            assert_eq!(
                record.result.total_cost.to_bits(),
                scenario_costs[path].to_bits(),
                "{threads} threads: path {path} total cost"
            );
            assert_eq!(record.result.stages.len(), num_stages);
            assert_eq!(record.draws.len(), num_stages);
        }

        let mut shared = 0;
        for (first, a) in records.iter().enumerate() {
            for b in &records[first + 1..] {
                for (stage_a, stage_b) in a.result.stages.iter().zip(&b.result.stages) {
                    if stage_a.node_id == stage_b.node_id {
                        assert_eq!(
                            stage_json(stage_a),
                            stage_json(stage_b),
                            "{threads} threads: paths {} and {} differ at node {:?}",
                            a.forward_pass,
                            b.forward_pass,
                            stage_a.node_id
                        );
                        shared += 1;
                    }
                }
            }
        }
        assert_eq!(
            shared,
            6 + 2,
            "{threads} threads: the root is shared by all six path pairs and each fan node by one"
        );
    }
}

#[test]
fn enumerated_dropped_receiver_aborts_training_with_the_export_error() {
    let mut setup = branching_tree_setup_enumerated(TREE_ITERATIONS);
    let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
    drop(rx);
    attach_forward_recorder(
        &mut setup,
        ForwardRecorder::new(
            ExportedIterations::Listed {
                values: vec![TREE_RECORDED_ITERATION],
            },
            tx,
        ),
    );

    let outcome = train(&mut setup);
    assert!(
        matches!(
            outcome.error,
            Some(SddpError::ForwardPassExport(
                ForwardPassExportError::ReceiverClosed {
                    iteration: TREE_RECORDED_ITERATION,
                    forward_pass: 0,
                }
            ))
        ),
        "{:?}",
        outcome.error
    );
    assert_eq!(outcome.result.iterations, TREE_RECORDED_ITERATION - 1);
}

struct FanRun {
    outcome: TrainingOutcome,
    cuts: Vec<Vec<(usize, u64, Vec<u64>)>>,
    backward_lp_solves: u64,
    records: Vec<ForwardPassRecord>,
}

fn backward_lp_solves(outcome: &TrainingOutcome, events: &mpsc::Receiver<TrainingEvent>) -> u64 {
    let mut outside_backward: HashMap<u64, u64> = HashMap::new();
    for entry in &outcome.result.solver_stats_log {
        if entry.phase == "forward" || entry.phase == "lower_bound" {
            *outside_backward.entry(entry.iteration).or_default() += entry.delta.lp_solves;
        }
    }
    events
        .try_iter()
        .filter_map(|event| match event {
            TrainingEvent::IterationSummary {
                iteration,
                lp_solves,
                ..
            } => Some(
                lp_solves.saturating_sub(outside_backward.get(&iteration).copied().unwrap_or(0)),
            ),
            _ => None,
        })
        .sum()
}

fn train_fan(recorded: bool) -> FanRun {
    let mut setup = water_binding_external_fan_setup(FAN_LEAVES, FAN_ITERATIONS);
    let drain = recorded.then(|| {
        let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
        attach_forward_recorder(
            &mut setup,
            ForwardRecorder::new(ExportedIterations::Rolling { count: u64::MAX }, tx),
        );
        thread::spawn(move || rx.into_iter().collect::<Vec<ForwardPassRecord>>())
    });
    let (events, event_rx) = mpsc::channel();
    let mut solver = ActiveSolver::new().unwrap();
    let outcome = setup
        .train(
            &mut solver,
            &StubComm,
            THREADS,
            ActiveSolver::new,
            Some(events),
            None,
        )
        .unwrap();
    assert!(outcome.error.is_none(), "{:?}", outcome.error);
    let backward_lp_solves = backward_lp_solves(&outcome, &event_rx);
    let cuts = setup
        .fcf
        .pools
        .iter()
        .map(|pool| {
            pool.active_cuts()
                .map(|(slot, intercept, coefficients)| {
                    (slot, intercept.to_bits(), bits(coefficients))
                })
                .collect()
        })
        .collect();
    drop(setup);
    let mut records = drain.map_or_else(Vec::new, |drain| drain.join().unwrap());
    records.sort_by_key(|record| (record.iteration, record.forward_pass));
    FanRun {
        outcome,
        cuts,
        backward_lp_solves,
        records,
    }
}

#[test]
fn recording_through_a_fused_terminal_leaf_leaves_its_cuts_unchanged() {
    let plain = train_fan(false);
    let recorded = train_fan(true);

    assert_eq!(
        recorded.backward_lp_solves, 0,
        "the leaves' cuts were not taken from their forward solves, so the run fused nothing"
    );
    assert_eq!(plain.backward_lp_solves, 0);
    assert!(
        recorded
            .cuts
            .iter()
            .flatten()
            .flat_map(|(_, _, coefficients)| coefficients)
            .any(|&coefficient| f64::from_bits(coefficient) != 0.0),
        "every cut coefficient is zero, so a mis-scaled dual would go unseen"
    );
    assert_eq!(recorded.cuts, plain.cuts);
    assert_eq!(
        bits(&recorded.outcome.result.lower_bound_history),
        bits(&plain.outcome.result.lower_bound_history)
    );

    let iterations = usize::try_from(recorded.outcome.result.iterations).unwrap();
    assert_eq!(recorded.records.len(), iterations * FAN_LEAVES);
    for record in &recorded.records {
        let path = record.forward_pass as usize;
        let probability = record.probability.unwrap();
        assert!(
            (probability - external_fan_leaf_weight(path, FAN_LEAVES)).abs()
                <= PROBABILITY_TOLERANCE,
            "path {path} has probability {probability}"
        );
        let leaf = record.result.stages.last().unwrap();
        let hydro_id = leaf
            .hydros
            .iter()
            .find(|hydro| hydro.block_id.is_some())
            .expect("the leaf has a hydro block row")
            .hydro_id;
        let inflow =
            hydro_stage_value(&leaf.hydros, hydro_id, |hydro| hydro.incremental_inflow_m3s);
        assert!(
            (inflow - WATER_BINDING_INFLOWS[path]).abs() <= 1.0e-9,
            "path {path} records leaf inflow {inflow}"
        );
    }
    assert!(
        recorded
            .records
            .iter()
            .filter_map(|record| record.result.stages.last())
            .any(|leaf| {
                leaf.hydros
                    .iter()
                    .filter(|hydro| hydro.block_id.is_some())
                    .any(|hydro| {
                        hydro_stage_value(&leaf.hydros, hydro.hydro_id, |row| {
                            row.water_value_per_hm3
                        }) != 0.0
                    })
            }),
        "every recorded leaf water value is zero, so the recorded duals prove nothing"
    );
}
