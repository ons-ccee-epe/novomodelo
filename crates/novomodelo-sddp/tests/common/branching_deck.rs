#![allow(clippy::unwrap_used)]

use std::path::Path;

use serde_json::json;
use tempfile::TempDir;

use super::{copy_toy_case, edit_json};

pub const FOUR_REE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/4ree");
pub const BRANCH_WEIGHTS: [f64; 2] = [0.4, 0.6];
pub const BRANCHING_STAGES: u32 = 2;

/// Copies `case` and rewrites its stages into a branching tree with one opening per stage.
pub fn branching_deck(case: &str) -> TempDir {
    let deck = TempDir::new().unwrap();
    copy_toy_case(Path::new(case), deck.path());
    edit_json(&deck.path().join("stages.json"), |stages| {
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
pub fn tree_paths() -> u32 {
    u32::try_from(BRANCH_WEIGHTS.len())
        .unwrap()
        .pow(BRANCHING_STAGES)
}
