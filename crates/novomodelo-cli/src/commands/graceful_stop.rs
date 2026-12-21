//! SIGTERM and SIGINT handling for `novomodelo run`, and the cross-rank agreement
//! that settles a signal stop after the training writes.

use std::ffi::c_int;
use std::fmt::Display;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use novomodelo_comm::{Communicator, ReduceOp};
use novomodelo_sddp::config::ShutdownSource;
use signal_hook::consts::signal::{SIGINT, SIGTERM};
use signal_hook::{flag, low_level};

use crate::error::CliError;
use crate::i18n::{Active as T, ErrorText};

/// The graceful window: while it is open, SIGTERM and SIGINT request a stop at
/// the next iteration boundary instead of taking their default action.
pub(crate) struct SignalWindow {
    shutdown: Arc<AtomicUsize>,
    immediate: Arc<AtomicBool>,
    sigint_armed: Arc<AtomicBool>,
    last_signal: Arc<AtomicUsize>,
}

static SIGNAL_WINDOW: OnceLock<io::Result<SignalWindow>> = OnceLock::new();

/// Registers the SIGTERM and SIGINT handlers once per process, with the window
/// closed; `arm_second_sigint` makes a second SIGINT inside the window take its
/// default action.
pub(crate) fn install(arm_second_sigint: bool) -> Result<&'static SignalWindow, CliError> {
    SIGNAL_WINDOW
        .get_or_init(|| SignalWindow::register(arm_second_sigint))
        .as_ref()
        .map_err(|e| CliError::Internal {
            message: T.signal_handler_registration_failed(e),
        })
}

impl SignalWindow {
    fn register(arm_second_sigint: bool) -> io::Result<Self> {
        let window = Self {
            shutdown: Arc::new(AtomicUsize::new(0)),
            immediate: Arc::new(AtomicBool::new(true)),
            sigint_armed: Arc::new(AtomicBool::new(false)),
            last_signal: Arc::new(AtomicUsize::new(0)),
        };
        let signal_level = ShutdownSource::Signal.level();
        // A signal's actions run in registration order: the default-action check
        // goes first so a partly registered chain still dies by the signal,
        // `sigint_armed` is checked before it is set, and `last_signal` is stored
        // before `shutdown`.
        flag::register_conditional_default(SIGTERM, Arc::clone(&window.immediate))?;
        flag::register_usize(
            SIGTERM,
            Arc::clone(&window.last_signal),
            signal_number(SIGTERM)?,
        )?;
        flag::register_usize(SIGTERM, Arc::clone(&window.shutdown), signal_level)?;
        flag::register_conditional_default(SIGINT, Arc::clone(&window.immediate))?;
        flag::register_conditional_default(SIGINT, Arc::clone(&window.sigint_armed))?;
        flag::register_usize(
            SIGINT,
            Arc::clone(&window.last_signal),
            signal_number(SIGINT)?,
        )?;
        flag::register_usize(SIGINT, Arc::clone(&window.shutdown), signal_level)?;
        if arm_second_sigint {
            flag::register(SIGINT, Arc::clone(&window.sigint_armed))?;
        }
        Ok(window)
    }

    pub(crate) fn shutdown_flag(&self) -> &Arc<AtomicUsize> {
        &self.shutdown
    }

    pub(crate) fn sample_level(&self) -> usize {
        self.shutdown.load(Ordering::SeqCst)
    }

    pub(crate) fn open(&self) {
        // The resets run while a signal still takes its default action, so none
        // of them can erase a request.
        self.shutdown.store(0, Ordering::SeqCst);
        self.last_signal.store(0, Ordering::SeqCst);
        self.sigint_armed.store(false, Ordering::SeqCst);
        self.immediate.store(false, Ordering::SeqCst);
    }

    /// Gives each signal its default action back, then re-raises a signal that
    /// arrived inside the window, so the process dies by it.
    pub(crate) fn close(&self) -> Result<(), CliError> {
        self.immediate.store(true, Ordering::SeqCst);
        if self.shutdown.load(Ordering::SeqCst) != ShutdownSource::Signal.level() {
            return Ok(());
        }
        let last_signal = self.last_signal.load(Ordering::SeqCst);
        c_int::try_from(last_signal)
            .map_err(io::Error::other)
            .and_then(low_level::raise)
            .map_err(|e| CliError::Internal {
                message: T.signal_reraise_failed(last_signal, e),
            })
    }
}

fn signal_number(signal: c_int) -> io::Result<usize> {
    usize::try_from(signal).map_err(io::Error::other)
}

/// Rank 0's write failure code (`0` for none) and the shutdown level, each the
/// largest over every rank.
pub(crate) struct PostWriteAgreement {
    pub(crate) failure_code: i32,
    pub(crate) level: usize,
}

pub(crate) fn failure_code<T>(local: &Result<T, CliError>) -> i32 {
    local.as_ref().err().map_or(0, CliError::exit_code)
}

/// Agrees the failure code and the shutdown level with a `Max` reduction, which
/// is independent of rank order and count, so every rank takes the same exit
/// code and the same stop decision.
pub(crate) fn agree_post_write<C: Communicator>(
    comm: &C,
    local_failure_code: i32,
    local_level: usize,
) -> Result<PostWriteAgreement, CliError> {
    let (failure_code, level) = max_over_ranks(comm, local_failure_code, local_level)?;
    Ok(PostWriteAgreement {
        failure_code,
        level,
    })
}

/// Whether any rank is done and the largest shutdown level, by the same
/// reduction as [`agree_post_write`].
pub(crate) fn heartbeat_round<C: Communicator>(
    comm: &C,
    done: bool,
    level: usize,
) -> Result<(bool, usize), CliError> {
    let (done, level) = max_over_ranks(comm, i32::from(done), level)?;
    Ok((done != 0, level))
}

fn max_over_ranks<C: Communicator>(
    comm: &C,
    local_value: i32,
    local_level: usize,
) -> Result<(i32, usize), CliError> {
    if comm.size() == 1 {
        return Ok((local_value, local_level));
    }
    let reconcile_error = |e: &dyn Display| CliError::Internal {
        message: T.rank_agreement_error(e),
    };
    let level = i32::try_from(local_level).map_err(|e| reconcile_error(&e))?;
    let mut agreed = [0_i32; 2];
    comm.allreduce(&[local_value, level], &mut agreed, ReduceOp::Max)
        .map_err(|e| reconcile_error(&T.comm_error(&e)))?;
    Ok((
        agreed[0],
        usize::try_from(agreed[1]).map_err(|e| reconcile_error(&e))?,
    ))
}

pub(crate) fn into_agreed_result(
    local: Result<(), CliError>,
    agreed: &PostWriteAgreement,
) -> Result<(), CliError> {
    into_agreed_result_with(local, agreed, CliError::for_peer_failure)
}

pub(crate) fn into_agreed_result_with<T>(
    local: Result<T, CliError>,
    agreed: &PostWriteAgreement,
    peer_failure: fn(i32) -> CliError,
) -> Result<T, CliError> {
    match local {
        Ok(value) if agreed.failure_code == 0 => Ok(value),
        Err(e) if e.exit_code() == agreed.failure_code => Err(e),
        _ => Err(peer_failure(agreed.failure_code)),
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_comm::LocalBackend;

    use super::{PostWriteAgreement, agree_post_write, heartbeat_round, into_agreed_result};
    use crate::i18n::ErrorText;
    use crate::i18n::en::En;

    #[test]
    fn single_rank_post_write_agreement_is_the_local_value() {
        for (code, level) in [(2, 0), (0, 2)] {
            let agreed = agree_post_write(&LocalBackend, code, level).expect("no collective runs");
            assert_eq!((agreed.failure_code, agreed.level), (code, level));
        }

        let peer = into_agreed_result(
            Ok(()),
            &PostWriteAgreement {
                failure_code: 2,
                level: 0,
            },
        );
        assert_eq!(peer.map_err(|e| e.exit_code()), Err(2));
    }

    #[test]
    fn a_single_rank_heartbeat_round_is_the_local_value() {
        for (done, level) in [(false, 0), (true, 7)] {
            let agreed = heartbeat_round(&LocalBackend, done, level).expect("no collective runs");
            assert_eq!(agreed, (done, level));
        }
    }

    #[test]
    fn en_graceful_stop_messages_match_base_literals() {
        assert_eq!(
            En.signal_handler_registration_failed("bad signal"),
            "signal handler registration failed: bad signal"
        );
        assert_eq!(
            En.signal_reraise_failed(15, "bad signal"),
            "re-raising signal 15 failed: bad signal"
        );
        assert_eq!(
            En.rank_agreement_error("peer lost"),
            "rank agreement error: peer lost"
        );
    }
}
