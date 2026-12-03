use std::fs;
use std::path::Path;

use novomodelo_core::System;
use novomodelo_io::config::{
    CheckpointingConfig, ForwardPassesExportConfig, IterationSelection, StoppingRuleConfig,
};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadKind, check_full_fcf_load};
use novomodelo_sddp::policy::orchestration::{CheckpointParams, write_checkpoint};
use novomodelo_sddp::{StudySetup, TrainingResult};
use tempfile::TempDir;

use super::{
    FORWARD_PASSES, costs_file, export_setup, iteration_dirs, iteration_table, seed_file,
    train_setup,
};
use crate::common::export_tree::assert_export_trees_equal;

const INTERRUPTED_AT: u32 = 3;
const ITERATIONS: u32 = 6;

fn setup_to(limit: u32, selection: &IterationSelection, time_limit: bool) -> (System, StudySetup) {
    let mut rules = vec![StoppingRuleConfig::IterationLimit { limit }];
    if time_limit {
        rules.push(StoppingRuleConfig::TimeLimit { seconds: 3600.0 });
    }
    export_setup(
        Some(ForwardPassesExportConfig {
            iterations: selection.clone(),
        }),
        FORWARD_PASSES,
        rules,
        CheckpointingConfig::default(),
    )
}

fn train(system: &System, setup: &mut StudySetup, out: &Path) -> TrainingResult {
    let (outcome, _) = train_setup(system, setup, None, out);
    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    outcome.result
}

fn copy_committed_iteration(out: &Path, from: u32, to: u32) {
    for table in ["paths", "summary"] {
        let copy = iteration_table(out, table, to);
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::copy(iteration_table(out, table, from), copy).unwrap();
    }
}

fn assert_resume_matches_uninterrupted(
    selection: &IterationSelection,
    time_limit: bool,
    debris: impl Fn(&Path),
) -> TempDir {
    let full_out = TempDir::new().unwrap();
    let (system, mut setup) = setup_to(ITERATIONS, selection, time_limit);
    train(&system, &mut setup, full_out.path());

    let cut_out = TempDir::new().unwrap();
    let (system, mut setup) = setup_to(INTERRUPTED_AT, selection, time_limit);
    let result = train(&system, &mut setup, cut_out.path());
    let policy_dir = cut_out.path().join(&setup.policy_path);
    write_checkpoint(
        &policy_dir,
        &setup,
        &system,
        &result,
        &CheckpointParams {
            max_iterations: setup.loop_params.max_iterations,
            forward_passes: setup.loop_params.forward_passes,
            seed: setup.loop_params.seed,
        },
    )
    .expect("write_checkpoint must succeed");

    seed_file(&costs_file(cut_out.path(), 4, 7));
    debris(cut_out.path());

    let (system, mut setup) = setup_to(ITERATIONS, selection, time_limit);
    check_full_fcf_load(
        FullFcfLoadKind::Resume,
        &policy_dir,
        &system,
        &setup,
        &mut |_msg: &str| {},
    )
    .expect("the checkpoint must load")
    .apply_to_training(&mut setup);
    train(&system, &mut setup, cut_out.path());

    assert_export_trees_equal(full_out.path(), cut_out.path(), &format!("{selection:?}"));
    cut_out
}

#[test]
fn resume_matches_the_uninterrupted_run_for_a_list() {
    let resumed = assert_resume_matches_uninterrupted(
        &IterationSelection::List {
            values: vec![2, 4, 5],
        },
        false,
        |out| copy_committed_iteration(out, 2, 3),
    );

    assert!(!costs_file(resumed.path(), 4, 7).exists());
    for table in ["paths", "summary"] {
        assert!(!iteration_table(resumed.path(), table, 3).exists());
    }
}

#[test]
fn resume_matches_the_uninterrupted_run_for_every_other_iteration() {
    assert_resume_matches_uninterrupted(
        &IterationSelection::Every {
            interval_iterations: 2,
        },
        false,
        |_| {},
    );
}

#[test]
fn resume_matches_the_uninterrupted_run_for_a_rolling_window() {
    let resumed =
        assert_resume_matches_uninterrupted(&IterationSelection::Last { count: 2 }, true, |out| {
            copy_committed_iteration(out, 2, 1);
        });

    assert_eq!(
        iteration_dirs(resumed.path(), "summary"),
        ["iteration=0005", "iteration=0006"]
    );
}
