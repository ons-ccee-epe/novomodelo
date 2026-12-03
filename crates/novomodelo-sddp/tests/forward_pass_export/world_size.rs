use novomodelo_comm::{BackendKind, Communicator, LocalBackend, create_communicator};
use tempfile::TempDir;

use super::{WORLD_FORWARD_PASSES, broadcast_root_path, train_into};
use crate::common::export_tree::assert_export_trees_equal;

/// Shows more than a single-rank rerun only when launched on several ranks
/// (`scripts/ci/run-mpi-launcher-gates.sh`).
#[test]
fn export_tree_is_world_size_invariant() {
    let world =
        create_communicator(BackendKind::Auto).expect("communicator construction must succeed");
    assert!(
        world.size() <= WORLD_FORWARD_PASSES as usize,
        "a world of {} ranks leaves a rank without a trial",
        world.size()
    );
    let (rank, size) = (world.rank(), world.size());

    let reference = TempDir::new().unwrap();
    let outcome = train_into(&LocalBackend, vec![1, 3], reference.path());
    assert!(
        outcome.error.is_none(),
        "rank {rank}: single-rank training error: {:?}",
        outcome.error
    );

    let root_out = (rank == 0).then(|| TempDir::new().unwrap());
    let world_out = broadcast_root_path(&world, root_out.as_ref().map(TempDir::path));
    let outcome = train_into(&world, vec![1, 3], &world_out);
    assert!(
        outcome.error.is_none(),
        "rank {rank}: world training error: {:?}",
        outcome.error
    );

    world.barrier().expect("the barrier after training");
    assert_export_trees_equal(
        reference.path(),
        &world_out,
        &format!("rank {rank} of {size}"),
    );
    world.barrier().expect("the barrier after comparing");
    drop(root_out);
}
