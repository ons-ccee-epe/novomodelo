//! Policy load/warm-start/resume phase for `novomodelo run`.

use std::path::Path;

use novomodelo_comm::Communicator;
use novomodelo_core::System;
use novomodelo_io::Config;
use novomodelo_io::OwnedPolicyCutRecord;
use novomodelo_io::PolicyMode;
use novomodelo_io::PolicyMode::Fresh;
use novomodelo_io::PolicyMode::Resume;
use novomodelo_io::PolicyMode::WarmStart;
use novomodelo_io::write_boundary_reconciliation;
use novomodelo_sddp::StudySetup;
use novomodelo_sddp::TrainingResult;
use novomodelo_sddp::ValidatedBoundaryCuts;
use novomodelo_sddp::inject_boundary_cuts;
use novomodelo_sddp::policy::full_fcf_load::CheckedFullFcfLoad;
use novomodelo_sddp::policy::full_fcf_load::FullFcfLoadKind;
use novomodelo_sddp::policy::full_fcf_load::check_full_fcf_load;
use novomodelo_sddp::policy::full_fcf_load::locate_policy_dir;
use novomodelo_sddp::reconcile_boundary_policy;

use crate::commands::broadcast::broadcast_value;
use crate::error::CliError;
use crate::i18n::{Active as T, CommandText, ErrorText, PayloadText};
use crate::summary::print_boundary_summary;

use super::{RunContext, RunFailure, agree_outcome};

fn check_policy_load(
    ctx: &RunContext<impl Communicator>,
    kind: FullFcfLoadKind,
    policy_dir: &Path,
    system: &System,
    setup: &StudySetup,
) -> Result<CheckedFullFcfLoad, CliError> {
    check_full_fcf_load(kind, policy_dir, system, setup, &mut |warning| {
        if ctx.is_root && !ctx.quiet {
            let _ = ctx.stderr.write_line(&format!(
                "{} {}",
                T::WARNING_LABEL,
                T.policy_load_warning(warning)
            ));
        }
    })
    .map_err(CliError::from)
}

/// Apply warm-start or resume policy before training, if requested.
pub(super) fn apply_training_policy(
    ctx: &RunContext<impl Communicator>,
    system: &System,
    setup: &mut StudySetup,
    root_config: Option<&Config>,
    policy_mode: PolicyMode,
) -> Result<(), RunFailure> {
    match policy_mode {
        WarmStart => {
            let loaded = locate_policy_dir(FullFcfLoadKind::WarmStart, &ctx.output_dir, setup)
                .map_err(CliError::from)
                .and_then(|policy_dir| {
                    if ctx.is_root && !ctx.quiet {
                        let _ = ctx.stdout.write_line(T::POLICY_LOADING_WARM_START);
                    }
                    check_policy_load(ctx, FullFcfLoadKind::WarmStart, &policy_dir, system, setup)
                });
            let checked = agree_outcome(&ctx.comm, loaded, CliError::for_setup_peer_failure)?;
            checked.apply_to_training(setup);
            if ctx.is_root && !ctx.quiet {
                // pools[0] as representative; this is not a per-pool count.
                let warm_count = setup.fcf.pools[0].prefix_len();
                let _ = ctx
                    .stdout
                    .write_line(&T.policy_warm_start_loaded(warm_count));
            }
        }
        Resume => {
            let loaded = locate_policy_dir(FullFcfLoadKind::Resume, &ctx.output_dir, setup)
                .map_err(CliError::from)
                .and_then(|policy_dir| {
                    if ctx.is_root && !ctx.quiet {
                        let _ = ctx.stdout.write_line(T::POLICY_LOADING_RESUME);
                    }
                    check_policy_load(ctx, FullFcfLoadKind::Resume, &policy_dir, system, setup)
                });
            let checked = agree_outcome(&ctx.comm, loaded, CliError::for_setup_peer_failure)?;
            let completed = checked.completed_iterations();
            if completed >= setup.loop_params.max_iterations && ctx.is_root && !ctx.quiet {
                let _ = ctx.stderr.write_line(
                    &T.policy_resume_already_complete(completed, setup.loop_params.max_iterations),
                );
            }
            checked.apply_to_training(setup);
            if ctx.is_root && !ctx.quiet {
                let warm_count = setup.fcf.pools[0].prefix_len();
                let _ = ctx
                    .stdout
                    .write_line(&T.policy_resume_loaded(warm_count, completed));
            }
        }
        Fresh => {}
    }

    // Must run after the match: warm-start replaces the whole FCF first, then
    // boundary cuts overwrite only the terminal pool.
    //
    // boundary_requirements() is identical on all ranks; rank 0 reads and
    // broadcasts the reconciled cuts, then every rank injects the identical
    // terminal pool. Gating on root_config would leave non-root ranks with an
    // empty terminal pool — a rank-count-dependent wrong bound.
    if setup.boundary_requirements().is_present() {
        let boundary_records = if ctx.is_root {
            reconcile_root_boundary(ctx, system, setup, root_config).map(Some)
        } else {
            Ok(None)
        };
        let boundary_records = agree_outcome(
            &ctx.comm,
            boundary_records,
            CliError::for_setup_peer_failure,
        )?;

        // Collective: rank 0 sends the reconciled records, every rank receives
        // and injects the same terminal pool.
        let boundary_records = broadcast_value(boundary_records, &ctx.comm)?;
        let validated = ValidatedBoundaryCuts::from_broadcast_records(boundary_records);
        inject_boundary_cuts(setup, &validated).map_err(CliError::from)?;
    }

    Ok(())
}

/// Rank 0's boundary reconciliation: reads `policy.boundary`, writes the
/// reconciliation file and returns the reconciled records to broadcast.
fn reconcile_root_boundary(
    ctx: &RunContext<impl Communicator>,
    system: &System,
    setup: &StudySetup,
    root_config: Option<&Config>,
) -> Result<Vec<OwnedPolicyCutRecord>, CliError> {
    let bp = root_config
        .and_then(|c| c.policy.boundary.as_ref())
        .ok_or_else(|| CliError::Internal {
            message: T::BOUNDARY_POLICY_MISSING.to_string(),
        })?;
    let reconciled = reconcile_boundary_policy(setup, system, bp, &ctx.case_dir)?;
    write_boundary_reconciliation(
        &ctx.output_dir
            .join(novomodelo_io::BOUNDARY_RECONCILIATION_FILE),
        &reconciled.record(),
    )
    .map_err(|e| CliError::Internal {
        message: T.boundary_reconciliation_write_failed(T.output_error(&e)),
    })?;
    if !ctx.quiet {
        print_boundary_summary(&ctx.stdout, &reconciled, system.hydros());
    }
    for line in reconciled.cuts.report().detail_lines() {
        tracing::debug!("{line}");
    }
    Ok(reconciled.cuts.to_vec())
}

/// Load a policy checkpoint and build a synthetic `TrainingResult` for simulation-only mode.
pub(super) fn load_policy_for_simulation(
    ctx: &RunContext<impl Communicator>,
    system: &System,
    setup: &mut StudySetup,
) -> Result<TrainingResult, RunFailure> {
    if ctx.is_root && !ctx.quiet {
        let _ = ctx.stdout.write_line(T::POLICY_LOADING_SIMULATION_ONLY);
    }

    let loaded = locate_policy_dir(FullFcfLoadKind::SimulationOnly, &ctx.output_dir, setup)
        .map_err(CliError::from)
        .and_then(|policy_dir| {
            check_policy_load(
                ctx,
                FullFcfLoadKind::SimulationOnly,
                &policy_dir,
                system,
                setup,
            )
        });
    let checked = agree_outcome(&ctx.comm, loaded, CliError::for_setup_peer_failure)?;
    let (loaded_fcf, result) = checked.into_simulation_policy();
    setup.replace_fcf(loaded_fcf);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use crate::i18n::en::En;
    use crate::i18n::{CommandText, ErrorText};

    #[test]
    fn en_policy_messages_match_base_literals() {
        assert_eq!(
            En::POLICY_LOADING_WARM_START,
            "Loading prior policy for warm-start training..."
        );
        assert_eq!(
            En.policy_warm_start_loaded(12),
            "Warm-start: loaded 12 cuts per stage from prior policy."
        );
        assert_eq!(
            En::POLICY_LOADING_RESUME,
            "Loading prior checkpoint for resume training..."
        );
        assert_eq!(
            En.policy_resume_already_complete(5, 5),
            "WARNING: Checkpoint already completed 5 iterations (max_iterations = 5). No \
             additional training will occur."
        );
        assert_eq!(
            En.policy_resume_loaded(12, 5),
            "Resume: loaded 12 cuts per stage, resuming from iteration 5."
        );
        assert_eq!(
            En::BOUNDARY_POLICY_MISSING,
            "rank 0 missing policy.boundary while boundary_requirements reports present — \
             internal invariant violated"
        );
        assert_eq!(
            En.boundary_reconciliation_write_failed("disk full"),
            "failed to write boundary reconciliation: disk full"
        );
        assert_eq!(
            En::POLICY_LOADING_SIMULATION_ONLY,
            "Training disabled. Loading policy for simulation-only mode..."
        );
    }
}
