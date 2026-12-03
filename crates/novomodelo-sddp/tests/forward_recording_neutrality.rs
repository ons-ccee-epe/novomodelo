//! Attaching a forward recorder to training changes no bound, cut or simulation result bit for bit,
//! sampled or enumerated, at one and at several threads.

#![cfg(feature = "test-support")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::path::Path;
use std::sync::mpsc::{self, sync_channel};
use std::thread;

use novomodelo_core::TrainingEvent;
use novomodelo_io::Config;
use novomodelo_io::config::{SimulationSelection, StoppingRuleConfig, TrainingSelection};
use novomodelo_sddp::SimulationScenarioResult;
use novomodelo_sddp::StudySetup;
use novomodelo_sddp::forward::{ForwardRecorder, RecordedIterations};
use novomodelo_sddp::test_support::attach_forward_recorder;
use novomodelo_solver::ActiveSolver;
use serde_json::json;
use tempfile::TempDir;

use common::{StubComm, fresh_setup_with};

const FOUR_REE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/4ree");
const ITERATIONS: u32 = 3;
const FORWARD_PASSES: u32 = 4;
const BRANCH_WEIGHTS: [f64; 2] = [0.4, 0.6];
const BRANCHING_STAGES: u32 = 2;
const SIMULATED_SCENARIOS: u32 = 8;
const THREAD_COUNTS: [usize; 2] = [1, 4];
const CHANNEL_CAPACITY: usize = 2;

struct PoolCuts {
    populated: usize,
    active: Vec<bool>,
    intercepts: Vec<u64>,
    coefficients: Vec<u64>,
}

struct Outcome {
    iterations: u64,
    lower_bounds: Vec<u64>,
    convergence: Vec<u64>,
    pools: Vec<PoolCuts>,
    scenarios: Vec<SimulationScenarioResult>,
    records: usize,
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().copied().map(f64::to_bits).collect()
}

fn pool_cuts(setup: &StudySetup) -> Vec<PoolCuts> {
    setup
        .fcf
        .pools
        .iter()
        .map(|pool| PoolCuts {
            populated: pool.populated(),
            active: (0..pool.populated())
                .map(|slot| pool.is_active(slot))
                .collect(),
            intercepts: bits(pool.intercepts_prefix()),
            coefficients: bits(pool.coefficients_prefix()),
        })
        .collect()
}

fn convergence_bits(events: &mpsc::Receiver<TrainingEvent>) -> Vec<u64> {
    events
        .try_iter()
        .filter_map(|event| match event {
            TrainingEvent::ConvergenceUpdate {
                iteration,
                lower_bound,
                upper_bound,
                upper_bound_std,
                ..
            } => Some([
                iteration,
                lower_bound.to_bits(),
                upper_bound.to_bits(),
                upper_bound_std.to_bits(),
            ]),
            _ => None,
        })
        .flatten()
        .collect()
}

fn train_and_simulate(mut setup: StudySetup, n_threads: usize, record: bool) -> Outcome {
    let drain = record.then(|| {
        let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
        attach_forward_recorder(
            &mut setup,
            ForwardRecorder::new(RecordedIterations::All, tx),
        );
        thread::spawn(move || rx.into_iter().count())
    });
    let (events, event_rx) = mpsc::channel();
    let threads = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .unwrap();
    let (result, mut scenarios) = threads.install(|| {
        let comm = StubComm;
        let mut solver = ActiveSolver::new().unwrap();
        let outcome = setup
            .train(
                &mut solver,
                &comm,
                n_threads,
                ActiveSolver::new,
                Some(events),
                None,
            )
            .unwrap();
        assert!(outcome.error.is_none(), "{:?}", outcome.error);

        let mut workspaces = setup
            .create_workspace_pool(&comm, n_threads, ActiveSolver::new)
            .unwrap();
        let (result_tx, result_rx) = sync_channel(CHANNEL_CAPACITY);
        let collect = thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
        setup
            .simulate(
                &mut workspaces.workspaces,
                &comm,
                &result_tx,
                None,
                None,
                &outcome.result.basis_cache,
            )
            .unwrap();
        drop(result_tx);
        (outcome.result, collect.join().unwrap())
    });
    scenarios.sort_by_key(|scenario| scenario.scenario_id);
    let pools = pool_cuts(&setup);
    drop(setup);
    Outcome {
        iterations: result.iterations,
        lower_bounds: bits(&result.lower_bound_history),
        convergence: convergence_bits(&event_rx),
        pools,
        scenarios,
        records: drain.map_or(0, |drain| drain.join().unwrap()),
    }
}

fn train_twice(case: &Path, mutate: impl Fn(&mut Config), n_threads: usize) -> (Outcome, Outcome) {
    let build = || {
        let adjust = |config: &mut Config| {
            config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
                limit: ITERATIONS,
            }]);
            config.simulation.enabled = true;
            config.simulation.selection = Some(SimulationSelection::Sampled {
                num_scenarios: SIMULATED_SCENARIOS,
            });
            mutate(config);
        };
        fresh_setup_with(case, adjust)
    };
    (
        train_and_simulate(build(), n_threads, false),
        train_and_simulate(build(), n_threads, true),
    )
}

fn assert_same_bits(quantity: &str, plain: &[u64], recorded: &[u64]) {
    assert_eq!(plain.len(), recorded.len(), "{quantity}: length");
    if let Some(at) = plain.iter().zip(recorded).position(|(a, b)| a != b) {
        panic!(
            "{quantity}[{at}]: plain {:#018x}, recorded {:#018x}",
            plain[at], recorded[at]
        );
    }
}

fn assert_identical(plain: &Outcome, recorded: &Outcome) {
    assert_eq!(plain.iterations, recorded.iterations, "iterations");
    assert_same_bits("lower bounds", &plain.lower_bounds, &recorded.lower_bounds);
    assert_same_bits(
        "iteration, lower bound, upper bound mean and std",
        &plain.convergence,
        &recorded.convergence,
    );

    assert_eq!(plain.pools.len(), recorded.pools.len(), "pool count");
    for (pool, (plain, recorded)) in plain.pools.iter().zip(&recorded.pools).enumerate() {
        assert_eq!(plain.populated, recorded.populated, "pool {pool} cut count");
        assert_eq!(plain.active, recorded.active, "pool {pool} active cuts");
        assert_same_bits(
            &format!("pool {pool} intercepts"),
            &plain.intercepts,
            &recorded.intercepts,
        );
        assert_same_bits(
            &format!("pool {pool} coefficients"),
            &plain.coefficients,
            &recorded.coefficients,
        );
    }

    assert_eq!(
        plain.scenarios.len(),
        recorded.scenarios.len(),
        "simulated scenario count"
    );
    for (plain, recorded) in plain.scenarios.iter().zip(&recorded.scenarios) {
        assert_eq!(plain.scenario_id, recorded.scenario_id, "scenario ids");
        assert_eq!(
            plain.total_cost.to_bits(),
            recorded.total_cost.to_bits(),
            "scenario {} total cost",
            plain.scenario_id
        );
        assert!(
            plain == recorded,
            "scenario {} differs beyond its total cost",
            plain.scenario_id
        );
    }
}

fn assert_recording_neutral(case: &Path, mutate: impl Fn(&mut Config), records_per_iteration: u32) {
    for threads in THREAD_COUNTS {
        let (plain, recorded) = train_twice(case, &mutate, threads);
        assert_eq!(plain.iterations, u64::from(ITERATIONS), "{threads} threads");
        assert_eq!(plain.records, 0, "{threads} threads: nothing was attached");
        assert_eq!(
            recorded.records,
            (ITERATIONS * records_per_iteration) as usize,
            "{threads} threads: one record per recorded pass"
        );
        assert_eq!(
            recorded.scenarios.len(),
            SIMULATED_SCENARIOS as usize,
            "{threads} threads: simulated scenarios"
        );
        assert!(
            recorded
                .pools
                .iter()
                .flat_map(|pool| &pool.coefficients)
                .any(|&coefficient| f64::from_bits(coefficient) != 0.0),
            "{threads} threads: every cut coefficient is zero, so the cut comparison proves nothing"
        );
        assert_identical(&plain, &recorded);
    }
}

#[test]
fn recording_does_not_change_sampled_training() {
    assert_recording_neutral(
        Path::new(FOUR_REE),
        |config| {
            config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
        },
        FORWARD_PASSES,
    );
}

fn branching_deck(case: &str) -> TempDir {
    let deck = TempDir::new().unwrap();
    common::copy_toy_case(Path::new(case), deck.path());
    common::edit_json(&deck.path().join("stages.json"), |stages| {
        let stage_count = stages["stages"].as_array().unwrap().len();
        let mut nodes = vec![json!({"id": 0, "stage_id": 0})];
        let mut transitions = Vec::new();
        let mut frontier = vec![0];
        for stage in 1..stage_count {
            let branches: &[f64] = if stage <= BRANCHING_STAGES as usize {
                &BRANCH_WEIGHTS
            } else {
                &[1.0]
            };
            let mut next_frontier = Vec::new();
            for &parent in &frontier {
                for &probability in branches {
                    let id = nodes.len();
                    nodes.push(json!({"id": id, "stage_id": stage}));
                    transitions.push(
                        json!({"source_id": parent, "target_id": id, "probability": probability}),
                    );
                    next_frontier.push(id);
                }
            }
            frontier = next_frontier;
        }
        stages["policy_graph"]["nodes"] = json!(nodes);
        stages["policy_graph"]["transitions"] = json!(transitions);
        for stage in stages["stages"].as_array_mut().unwrap() {
            stage["num_openings"] = json!(1);
        }
    });
    deck
}

/// derived: the first `BRANCHING_STAGES` stages after the root each split every node in
/// `BRANCH_WEIGHTS.len()`, and the rest of the horizon is a chain, so the enumerated forward walks
/// `BRANCH_WEIGHTS.len()` to the power of `BRANCHING_STAGES` paths.
fn tree_paths() -> u32 {
    u32::try_from(BRANCH_WEIGHTS.len())
        .unwrap()
        .pow(BRANCHING_STAGES)
}

#[test]
fn recording_does_not_change_enumerated_training() {
    let deck = branching_deck(FOUR_REE);
    assert_recording_neutral(
        deck.path(),
        |config| {
            config.training.selection = Some(TrainingSelection::Enumerated {});
        },
        tree_paths(),
    );
}
