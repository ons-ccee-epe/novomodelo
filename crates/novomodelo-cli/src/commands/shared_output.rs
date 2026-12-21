//! The startup check that every rank sees the output directory rank 0 writes to.

use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use novomodelo_comm::{CommError, Communicator, ReduceOp};

use crate::commands::run::RunFailure;
use crate::error::{CliError, ExitCode};
use crate::i18n::{Active as T, ErrorText};

const PROBE_PREFIX: &str = ".novomodelo-output-probe-";

/// Refuses, on every rank, an output directory in which some rank cannot read a
/// file rank 0 wrote there; does nothing at world size 1. Every rank must call it.
///
/// # Errors
///
/// [`RunFailure::Agreed`] with [`CliError::Io`] on every rank when some rank cannot
/// read the file. When rank 0 cannot create the directory or write the file,
/// [`RunFailure::Agreed`] with [`CliError::Io`] on rank 0 and the peer failure of exit
/// code 2 on the others. [`RunFailure::Local`] with [`CliError::Io`] on rank 0 when
/// the file cannot be removed, and with [`CliError::Internal`] when a collective fails.
pub(crate) fn refuse_unshared_output_dir<C: Communicator>(
    comm: &C,
    output_dir: &Path,
) -> Result<(), RunFailure> {
    if comm.size() == 1 {
        return Ok(());
    }
    let is_root = comm.rank() == 0;
    let mut announcement = [0_u64; 2];
    let mut root_write = Ok(());
    if is_root {
        let token = probe_token();
        root_write = write_probe(output_dir, token);
        announcement = [token, u64::from(root_write.is_ok())];
    }
    // Rank 0 enters both collectives even when its write failed: a peer would
    // otherwise wait in them forever.
    comm.broadcast(&mut announcement, 0)
        .map_err(|e| collective_failed(&e))?;
    let [token, written] = announcement;
    let probe = probe_path(output_dir, token);
    let unreadable = written == 1
        && !fs::read_to_string(&probe).is_ok_and(|content| content == token_text(token));
    let mut refused = [0_i32];
    comm.allreduce(&[i32::from(unreadable)], &mut refused, ReduceOp::Max)
        .map_err(|e| collective_failed(&e))?;
    if written == 0 {
        return Err(RunFailure::Agreed(match root_write {
            Err(error) => error,
            Ok(()) => CliError::for_peer_failure(ExitCode::Io.code()),
        }));
    }
    let removed = if is_root {
        fs::remove_file(&probe).map_err(|source| io_error(source, &probe))
    } else {
        Ok(())
    };
    if refused[0] != 0 {
        return Err(RunFailure::Agreed(CliError::Io {
            source: io::Error::new(
                ErrorKind::NotFound,
                T.output_dir_not_shared(output_dir.display()),
            ),
            context: output_dir.display().to_string(),
        }));
    }
    removed.map_err(RunFailure::Local)
}

fn probe_token() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| u64::try_from(elapsed.as_nanos()).ok())
        .unwrap_or_default();
    (u64::from(process::id()) << 32) ^ nanos
}

fn token_text(token: u64) -> String {
    format!("{token:016x}")
}

fn probe_path(output_dir: &Path, token: u64) -> PathBuf {
    output_dir.join(format!("{PROBE_PREFIX}{}", token_text(token)))
}

fn write_probe(output_dir: &Path, token: u64) -> Result<(), CliError> {
    fs::create_dir_all(output_dir).map_err(|source| io_error(source, output_dir))?;
    let probe = probe_path(output_dir, token);
    fs::write(&probe, token_text(token)).map_err(|source| io_error(source, &probe))
}

fn io_error(source: io::Error, path: &Path) -> CliError {
    CliError::Io {
        source,
        context: path.display().to_string(),
    }
}

fn collective_failed(err: &CommError) -> CliError {
    CliError::Internal {
        message: T.comm_error(err),
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_comm::LocalBackend;
    use tempfile::TempDir;

    use super::refuse_unshared_output_dir;

    #[test]
    fn a_single_rank_writes_no_probe_file() {
        let parent = TempDir::new().unwrap();
        let output_dir = parent.path().join("output");

        refuse_unshared_output_dir(&LocalBackend, &output_dir).expect("no check at one rank");

        assert!(!output_dir.exists());
    }
}
