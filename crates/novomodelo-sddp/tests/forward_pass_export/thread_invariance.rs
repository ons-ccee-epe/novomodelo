use novomodelo_io::config::{CheckpointingConfig, StoppingRuleConfig};
use tempfile::TempDir;

use super::{assert_trained, export_setup, list_selection, run_training};
use crate::common::StubComm;
use crate::common::export_tree::{
    assert_export_trees_equal, export_root, iteration_file, iteration_partition, pass_file,
};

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
    assert_trained(run_training(&mut setup, &StubComm, n_threads, None));
    out
}

#[test]
fn export_tree_is_identical_at_one_and_four_threads() {
    let one_thread = export_at_threads(1);
    let four_threads = export_at_threads(4);

    let out = one_thread.path();
    assert!(pass_file(out, "costs", 1, 3).exists());
    assert!(iteration_file(out, "summary", 3).exists());
    assert!(
        !export_root(out)
            .join("summary")
            .join(iteration_partition(2))
            .exists()
    );

    assert_export_trees_equal(one_thread.path(), four_threads.path(), "1 vs 4 threads");
}
