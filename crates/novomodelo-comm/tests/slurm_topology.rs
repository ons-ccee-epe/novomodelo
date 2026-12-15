//! Only a build without the `numa` feature, like the `mpi` build the CLI
//! ships, catches a loss of the SLURM job metadata from the topology.

#![cfg(feature = "mpi")]
#![allow(clippy::expect_used)]

use std::env;

use novomodelo_comm::{FerrompiBackend, TopologyProvider};

const TEST_JOB_ID: &str = "4242";

#[test]
fn slurm_job_id_reaches_the_topology_under_the_mpi_feature() {
    // SAFETY: `set_var` races only with another thread touching the
    // environment; this binary holds this one test and sets the variable
    // before MPI starts any thread.
    unsafe { env::set_var("SLURM_JOB_ID", TEST_JOB_ID) };

    let backend = FerrompiBackend::new().expect("MPI must initialize");

    let job_id = backend
        .topology()
        .slurm
        .as_ref()
        .map(|slurm| slurm.job_id.as_str());
    assert_eq!(
        job_id,
        Some(TEST_JOB_ID),
        "SLURM_JOB_ID is set, so the MPI topology must carry its job id"
    );
}
