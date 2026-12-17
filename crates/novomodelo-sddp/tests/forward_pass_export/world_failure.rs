use std::fs;

use novomodelo_comm::{BackendKind, CommError, Communicator, create_communicator};
use novomodelo_sddp::{ErrorClass, ForwardPassExportError, SddpError};
use serde_json::json;
use tempfile::TempDir;

use super::{WORLD_FORWARD_PASSES, broadcast_root_path, export_metadata, train_into};
use crate::common::export_tree::{export_root, iteration_file, iteration_partition};

/// The planted regular file is reached only by rank 0's commit of iteration 2: the start-up
/// scan skips an `iteration=` entry that is not a directory.
#[test]
fn a_rank_zero_write_failure_is_agreed_by_every_rank() {
    let world =
        create_communicator(BackendKind::Auto).expect("communicator construction must succeed");
    assert!(
        world.size() <= WORLD_FORWARD_PASSES as usize,
        "a world of {} ranks leaves a rank without a trial",
        world.size()
    );
    let rank = world.rank();

    let root_out = (rank == 0).then(|| {
        let out = TempDir::new().unwrap();
        let paths = export_root(out.path()).join("paths");
        fs::create_dir_all(&paths).unwrap();
        fs::write(paths.join(iteration_partition(2)), b"not a directory").unwrap();
        out
    });
    let out = broadcast_root_path(&world, root_out.as_ref().map(TempDir::path));

    let outcome = train_into(&world, vec![1, 2], &out);

    if rank == 0 {
        assert!(
            matches!(
                outcome.error,
                Some(SddpError::ForwardPassExport(
                    ForwardPassExportError::WriteFailed { iteration: 2, .. }
                ))
            ),
            "{:?}",
            outcome.error
        );
        assert_eq!(
            outcome.error.as_ref().map(SddpError::class),
            Some(ErrorClass::Io)
        );
    } else {
        assert!(
            matches!(
                outcome.error,
                Some(SddpError::Communication(CommError::CollectiveFailed {
                    operation: "reconcile_error_flag",
                    ..
                }))
            ),
            "rank {rank}: {:?}",
            outcome.error
        );
    }

    world.barrier().expect("the barrier after training");
    if rank == 0 {
        assert!(iteration_file(&out, "summary", 1).exists());
        assert!(
            !export_root(&out)
                .join("summary")
                .join(iteration_partition(2))
                .exists()
        );
        assert_eq!(export_metadata(&out)["committed_iterations"], json!([1]));
    }
    world
        .barrier()
        .expect("the barrier after checking the tree");
    drop(root_out);
}
