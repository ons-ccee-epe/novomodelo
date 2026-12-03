//! The cost an exported forward pass carries is the cost its upper bound was computed from: the
//! recorded total of a pass is the trajectory cost the bound estimator received, and under a
//! nested risk measure each recorded stage-level cost is the per-stage cost it received.

#![cfg(feature = "test-support")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::path::Path;
use std::sync::mpsc::sync_channel;
use std::thread;

use novomodelo_io::Config;
use novomodelo_io::config::{BackwardScheduler, StoppingRuleConfig, TrainingSelection};
use novomodelo_sddp::forward::{ForwardPassRecord, ForwardRecorder, RecordedIterations};
use novomodelo_sddp::test_support::{
    ForwardObservation, attach_forward_recorder, with_backward_phase_probe,
};
use novomodelo_sddp::{RiskMeasure, StudySetup};
use serde_json::json;
use tempfile::TempDir;

use common::{StubComm, fresh_setup_with};

const FOUR_REE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/4ree");
const ITERATIONS: u32 = 3;
const FORWARD_PASSES: u32 = 4;
const BRANCH_WEIGHTS: [f64; 2] = [0.4, 0.6];
const BRANCHING_STAGES: u32 = 2;
const THREADS: usize = 2;
const CHANNEL_CAPACITY: usize = 2;
const CVAR_ALPHA: f64 = 0.5;
const CVAR_LAMBDA: f64 = 0.5;

struct Observed {
    observations: Vec<ForwardObservation>,
    records: Vec<ForwardPassRecord>,
    num_stages: usize,
}

impl Observed {
    fn records_of(&self, iteration: usize) -> Vec<&ForwardPassRecord> {
        self.records
            .iter()
            .filter(|record| record.iteration == iteration as u64)
            .collect()
    }
}

fn adjusted_setup(case: &Path, mutate: impl FnOnce(&mut Config)) -> StudySetup {
    fresh_setup_with(case, |config| {
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: ITERATIONS,
        }]);
        mutate(config);
    })
}

fn train_observing(mut setup: StudySetup) -> Observed {
    let num_stages = setup.num_stages();
    let (tx, rx) = sync_channel(CHANNEL_CAPACITY);
    let drain = thread::spawn(move || rx.into_iter().collect::<Vec<ForwardPassRecord>>());
    attach_forward_recorder(
        &mut setup,
        ForwardRecorder::new(RecordedIterations::All, tx),
    );
    let observations = with_backward_phase_probe(
        &mut setup,
        &StubComm,
        THREADS,
        BackwardScheduler::default(),
        |mut probe| {
            (1..=u64::from(ITERATIONS))
                .map(|iteration| {
                    let observation = probe.run_forward_phase_observed(iteration).unwrap();
                    probe.run_backward_phase(iteration).unwrap();
                    probe.finish_iteration(iteration).unwrap();
                    observation
                })
                .collect::<Vec<_>>()
        },
    )
    .unwrap();
    drop(setup);
    Observed {
        observations,
        records: drain.join().unwrap(),
        num_stages,
    }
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
fn tree_paths() -> usize {
    BRANCH_WEIGHTS.len().pow(BRANCHING_STAGES)
}

fn enumerated_observed(risk: Option<RiskMeasure>) -> Observed {
    let deck = branching_deck(FOUR_REE);
    let mut setup = adjusted_setup(deck.path(), |config| {
        config.training.selection = Some(TrainingSelection::Enumerated {});
    });
    if let Some(risk) = risk {
        setup.set_risk_measures(vec![risk; setup.num_stages()]);
    }
    train_observing(setup)
}

#[test]
fn statistical_bound_input_equals_recorded_totals() {
    let setup = adjusted_setup(Path::new(FOUR_REE), |config| {
        config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
    });
    let observed = train_observing(setup);

    assert_eq!(observed.observations.len(), ITERATIONS as usize);
    for (index, observation) in observed.observations.iter().enumerate() {
        let iteration = index + 1;
        assert_eq!(
            observation.scenario_costs.len(),
            FORWARD_PASSES as usize,
            "iteration {iteration}"
        );
        assert!(observation.path_weights.is_empty(), "iteration {iteration}");
        assert!(observation.stage_costs.is_empty(), "iteration {iteration}");
        let records = observed.records_of(iteration);
        assert_eq!(
            records.len(),
            FORWARD_PASSES as usize,
            "iteration {iteration}: one record per pass"
        );
        for record in records {
            assert!(record.probability.is_none());
            assert_eq!(
                record.result.total_cost.to_bits(),
                observation.scenario_costs[record.forward_pass as usize].to_bits(),
                "iteration {iteration} pass {}",
                record.forward_pass
            );
        }
    }
}

#[test]
fn exact_bound_input_equals_recorded_totals() {
    let observed = enumerated_observed(None);
    let paths = tree_paths();

    assert_eq!(observed.observations.len(), ITERATIONS as usize);
    for (index, observation) in observed.observations.iter().enumerate() {
        let iteration = index + 1;
        assert_eq!(
            observation.scenario_costs.len(),
            paths,
            "iteration {iteration}"
        );
        assert_eq!(
            observation.path_weights.len(),
            paths,
            "iteration {iteration}"
        );
        assert!(observation.stage_costs.is_empty(), "iteration {iteration}");
        let records = observed.records_of(iteration);
        assert_eq!(
            records.len(),
            paths,
            "iteration {iteration}: one record per path"
        );
        for record in records {
            let path = record.forward_pass as usize;
            assert_eq!(
                record.result.total_cost.to_bits(),
                observation.scenario_costs[path].to_bits(),
                "iteration {iteration} path {path}: total cost"
            );
            assert_eq!(
                record.probability.unwrap().to_bits(),
                observation.path_weights[path].to_bits(),
                "iteration {iteration} path {path}: probability"
            );
        }
    }
}

#[test]
fn nested_risk_bound_input_equals_recorded_stage_costs() {
    let observed = enumerated_observed(Some(RiskMeasure::CVaR {
        alpha: CVAR_ALPHA,
        lambda: CVAR_LAMBDA,
    }));
    let paths = tree_paths();
    let num_stages = observed.num_stages;

    assert_eq!(observed.observations.len(), ITERATIONS as usize);
    for (index, observation) in observed.observations.iter().enumerate() {
        let iteration = index + 1;
        assert!(observation.path_weights.is_empty(), "iteration {iteration}");
        assert_eq!(
            observation.stage_costs.len(),
            paths * num_stages,
            "iteration {iteration}: the nested-risk bound was not selected"
        );
        assert!(
            observation.stage_costs.iter().any(|&cost| cost != 0.0),
            "iteration {iteration}: every stage cost is zero, so the comparison proves nothing"
        );
        let records = observed.records_of(iteration);
        assert_eq!(
            records.len(),
            paths,
            "iteration {iteration}: one record per path"
        );
        for record in records {
            let path = record.forward_pass as usize;
            assert_eq!(record.result.stages.len(), num_stages);
            for (stage, result) in record.result.stages.iter().enumerate() {
                let stage_rows: Vec<_> = result
                    .costs
                    .iter()
                    .filter(|row| row.block_id.is_none())
                    .collect();
                assert_eq!(
                    stage_rows.len(),
                    1,
                    "iteration {iteration} path {path} stage {stage}: stage-level cost rows"
                );
                assert_eq!(
                    stage_rows[0].immediate_cost.to_bits(),
                    observation.stage_costs[path * num_stages + stage].to_bits(),
                    "iteration {iteration} path {path} stage {stage}: immediate cost"
                );
            }
        }
    }
}
