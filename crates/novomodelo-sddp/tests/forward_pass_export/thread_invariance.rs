use novomodelo_io::config::{CheckpointingConfig, StoppingRuleConfig};
use novomodelo_solver::ActiveSolver;
use tempfile::TempDir;

use super::{export_setup, list_selection};
use crate::common::StubComm;
use crate::common::export_tree::assert_export_trees_equal;

const FORWARD_PASSES: u32 = 4;
const EXPORTED_ITERATIONS: [u32; 2] = [1, 3];
const ITERATIONS: u32 = 3;

fn export_at_threads(n_threads: usize) -> TempDir {
    let out = TempDir::new().unwrap();
    let (system, mut setup) = export_setup(
        Some(list_selection(EXPORTED_ITERATIONS.to_vec())),
        FORWARD_PASSES,
        vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }],
        CheckpointingConfig::default(),
    );
    setup.enable_forward_pass_export(&system, out.path());
    let mut solver = ActiveSolver::new().unwrap();
    let outcome = setup
        .train(
            &mut solver,
            &StubComm,
            n_threads,
            ActiveSolver::new,
            None,
            None,
        )
        .unwrap();
    assert!(
        outcome.error.is_none(),
        "training error at {n_threads} threads: {:?}",
        outcome.error
    );
    out
}

#[test]
fn export_tree_is_identical_at_one_and_four_threads() {
    let one_thread = export_at_threads(1);
    let four_threads = export_at_threads(4);

    let families = one_thread.path().join("training/forward_passes");
    assert!(
        families
            .join("costs/iteration=0001/forward_pass=0003/data.parquet")
            .exists()
    );
    assert!(
        families
            .join("summary/iteration=0003/data.parquet")
            .exists()
    );
    assert!(!families.join("summary/iteration=0002").exists());

    assert_export_trees_equal(one_thread.path(), four_threads.path(), "1 vs 4 threads");
}
