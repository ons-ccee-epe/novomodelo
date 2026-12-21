//! `novomodelo.write_statistics`: rebuilds the statistics trees of a run directory.

use std::io;
use std::path::{Path, PathBuf};

use pyo3::prelude::*;

use novomodelo_io::output::statistics_sources;
use novomodelo_io::{StatisticsContext, StatisticsError, load_case};

use crate::run::{
    DiagnosticLevel, RunError, log_diagnostic, run_statistics_step, validated_threads,
};
use crate::study::resolve_output_dir;

/// Rebuild `simulation/statistics/` and `training/forward_passes/statistics/` of an
/// existing run directory without solving. A tree is rebuilt when its source is
/// complete (`simulation/_SUCCESS`; `training/_SUCCESS` with at least one committed
/// forward-pass iteration) and skipped with a log line otherwise. Raises
/// `CaseIoError` when the directory has neither source. A Ctrl-C during the step
/// stops it at its next tile: the tree being written gets no `_SUCCESS`, and the
/// call raises `KeyboardInterrupt`.
#[pyfunction]
#[pyo3(signature = (case_dir, output_dir=None, *, threads=None))]
pub fn write_statistics(
    py: Python<'_>,
    case_dir: PathBuf,
    output_dir: Option<PathBuf>,
    threads: Option<u32>,
) -> PyResult<()> {
    let threads = validated_threads(threads)?;
    let output_dir = resolve_output_dir(&case_dir, output_dir);
    py.detach(move || rebuild(&case_dir, &output_dir, threads))
        .map_err(RunError::into_pyerr)
}

fn rebuild(case_dir: &Path, output_dir: &Path, threads: Option<u32>) -> Result<(), RunError> {
    let sources = statistics_sources(output_dir)?;
    if !sources.simulation && !sources.forward_passes {
        return Err(StatisticsError::Io {
            path: output_dir.to_path_buf(),
            // NotFound would map to FileNotFoundError; the contract is CaseIoError.
            source: io::Error::other(
                "no completed simulation or training with a forward-pass export",
            ),
        }
        .into());
    }
    for (found, tree) in [
        (sources.simulation, "simulation/"),
        (sources.forward_passes, "training/forward_passes/"),
    ] {
        if !found {
            log_diagnostic(DiagnosticLevel::Info, &format!("{tree} not found: skipped"));
        }
    }
    let system = load_case(case_dir).map_err(RunError::Load)?;
    run_statistics_step(
        &StatisticsContext::new(&system),
        output_dir,
        threads,
        sources.simulation,
        sources.forward_passes,
    )
}
