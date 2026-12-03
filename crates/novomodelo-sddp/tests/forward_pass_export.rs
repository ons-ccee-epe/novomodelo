//! Training writes the family files of the iterations `exports.forward_passes` selects, and
//! nothing with the key off.

#![cfg(feature = "test-support")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "forward_pass_export/comparator.rs"]
mod comparator;
#[path = "forward_pass_export/driver_agreement.rs"]
mod driver_agreement;
#[path = "forward_pass_export/resume_equality.rs"]
mod resume_equality;
#[path = "forward_pass_export/thread_invariance.rs"]
mod thread_invariance;
#[path = "forward_pass_export/world_failure.rs"]
mod world_failure;
#[path = "forward_pass_export/world_size.rs"]
mod world_size;
#[path = "forward_pass_export/writer_fidelity.rs"]
mod writer_fidelity;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use arrow::array::{Array, AsArray};
use arrow::datatypes::Float64Type;
use arrow::record_batch::RecordBatch;
use novomodelo_comm::Communicator;
use novomodelo_core::{System, TrainingEvent};
use novomodelo_io::config::{
    CheckpointingConfig, ForwardPassesExportConfig, IterationSelection, StoppingRuleConfig,
    TrainingSelection,
};
use novomodelo_sddp::training::TrainingOutcome;
use novomodelo_sddp::{ForwardPassExportError, SddpError, StudySetup};
use novomodelo_solver::ActiveSolver;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};
use tempfile::TempDir;

use common::{StubComm, fresh_system_and_setup_with};

const FORWARD_PASSES: u32 = 2;
const ITERATIONS: u32 = 3;
const WORLD_FORWARD_PASSES: u32 = 4;

fn toy_case() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/1dtoy")
}

fn train_exporting(
    export: Option<ForwardPassesExportConfig>,
    output_dir: &Path,
) -> TrainingOutcome {
    let rules = vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }];
    train_with(export, FORWARD_PASSES, rules, None, output_dir).0
}

fn train_with(
    export: Option<ForwardPassesExportConfig>,
    forward_passes: u32,
    stopping_rules: Vec<StoppingRuleConfig>,
    events: Option<mpsc::Sender<TrainingEvent>>,
    output_dir: &Path,
) -> (TrainingOutcome, usize) {
    let (system, mut setup) = export_setup(
        export,
        forward_passes,
        stopping_rules,
        CheckpointingConfig::default(),
    );
    train_setup(&system, &mut setup, events, output_dir)
}

fn export_setup(
    export: Option<ForwardPassesExportConfig>,
    forward_passes: u32,
    stopping_rules: Vec<StoppingRuleConfig>,
    checkpointing: CheckpointingConfig,
) -> (System, StudySetup) {
    fresh_system_and_setup_with(&toy_case(), |config| {
        config.exports.forward_passes = export;
        config.training.selection = Some(TrainingSelection::sampled(forward_passes));
        config.training.stopping_rules = Some(stopping_rules);
        config.policy.checkpointing = checkpointing;
    })
}

fn train_setup(
    system: &System,
    setup: &mut StudySetup,
    events: Option<mpsc::Sender<TrainingEvent>>,
    output_dir: &Path,
) -> (TrainingOutcome, usize) {
    setup.enable_forward_pass_export(system, output_dir);
    let mut solver = ActiveSolver::new().unwrap();
    let outcome = setup
        .train(&mut solver, &StubComm, 1, ActiveSolver::new, events, None)
        .unwrap();
    (outcome, setup.num_stages())
}

fn train_into<C: Communicator>(
    comm: &C,
    recorded_iterations: Vec<u32>,
    out: &Path,
) -> TrainingOutcome {
    let (system, mut setup) = export_setup(
        Some(list_selection(recorded_iterations)),
        WORLD_FORWARD_PASSES,
        vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }],
        CheckpointingConfig::default(),
    );
    setup.enable_forward_pass_export(&system, out);
    let mut solver = ActiveSolver::new().unwrap();
    setup
        .train(&mut solver, comm, 1, ActiveSolver::new, None, None)
        .unwrap()
}

fn broadcast_root_path<C: Communicator>(comm: &C, root_path: Option<&Path>) -> PathBuf {
    let mut bytes = root_path
        .map(|path| path.to_str().expect("a UTF-8 path").as_bytes().to_vec())
        .unwrap_or_default();
    let mut len = [bytes.len() as u64];
    comm.broadcast(&mut len, 0)
        .expect("the path length broadcasts");
    bytes.resize(usize::try_from(len[0]).unwrap(), 0);
    comm.broadcast(&mut bytes, 0).expect("the path broadcasts");
    PathBuf::from(String::from_utf8(bytes).expect("a UTF-8 path"))
}

fn read_batches(path: &Path) -> Vec<RecordBatch> {
    let file = fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn row_count(path: &Path) -> usize {
    read_batches(path).iter().map(RecordBatch::num_rows).sum()
}

fn iteration_table(out: &Path, table: &str, iteration: u32) -> PathBuf {
    out.join("training/forward_passes")
        .join(table)
        .join(format!("iteration={iteration:04}"))
        .join("data.parquet")
}

fn iteration_dirs(out: &Path, dataset: &str) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(out.join("training/forward_passes").join(dataset))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.starts_with("iteration="))
        .collect();
    names.sort();
    names
}

fn export_metadata(out: &Path) -> Value {
    let text = fs::read_to_string(out.join("training/forward_passes/metadata.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn recorded_iterations_1_and_2() -> ForwardPassesExportConfig {
    list_selection(vec![1, 2])
}

#[test]
fn export_writes_family_files_of_recorded_iterations() {
    let out = TempDir::new().unwrap();

    let outcome = train_exporting(Some(recorded_iterations_1_and_2()), out.path());

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    let families = out.path().join("training/forward_passes");
    for (iteration, forward_pass) in [(1, 0), (2, 1)] {
        let data = families
            .join("costs")
            .join(format!("iteration={iteration:04}"))
            .join(format!("forward_pass={forward_pass:04}"))
            .join("data.parquet");
        assert!(data.exists(), "{} is missing", data.display());
    }
    for family in fs::read_dir(&families).unwrap() {
        let family = family.unwrap().path();
        assert!(
            !family.join("iteration=0003").exists(),
            "{} holds an unrecorded iteration",
            family.display()
        );
    }
}

#[test]
fn key_off_training_writes_no_export_tree() {
    let out = TempDir::new().unwrap();

    let outcome = train_exporting(None, out.path());

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    assert!(!out.path().join("training/forward_passes").exists());
}

#[test]
fn write_failure_is_the_outcome_error_of_the_first_recorded_iteration() {
    let out = TempDir::new().unwrap();
    let blocked = out.path().join("training/forward_passes/costs");
    fs::create_dir_all(&blocked).unwrap();
    fs::write(blocked.join("iteration=0001"), b"not a directory").unwrap();

    let outcome = train_exporting(Some(recorded_iterations_1_and_2()), out.path());

    assert!(matches!(
        outcome.error,
        Some(SddpError::ForwardPassExport(
            ForwardPassExportError::WriteFailed { iteration: 1, .. }
        ))
    ));
}

#[test]
fn export_commits_paths_summary_and_metadata() {
    let out = TempDir::new().unwrap();
    let rules = vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }];

    let (outcome, num_stages) = train_with(
        Some(recorded_iterations_1_and_2()),
        FORWARD_PASSES,
        rules,
        None,
        out.path(),
    );

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    for iteration in [1, 2] {
        assert_eq!(
            row_count(&iteration_table(out.path(), "paths", iteration)),
            FORWARD_PASSES as usize * num_stages
        );
        let summary = read_batches(&iteration_table(out.path(), "summary", iteration));
        assert_eq!(
            summary.iter().map(RecordBatch::num_rows).sum::<usize>(),
            FORWARD_PASSES as usize
        );
        for batch in &summary {
            let probability = batch.column_by_name("probability").unwrap();
            assert_eq!(probability.null_count(), batch.num_rows());
        }
    }
    assert_eq!(
        export_metadata(out.path()),
        json!({
            "iterations": {"method": "listed", "values": [1, 2]},
            "committed_iterations": [1, 2],
        })
    );
}

#[test]
fn rolling_window_keeps_only_the_newest_iteration() {
    let out = TempDir::new().unwrap();
    let rules = vec![
        StoppingRuleConfig::IterationLimit { limit: ITERATIONS },
        StoppingRuleConfig::TimeLimit { seconds: 3600.0 },
    ];
    let export = ForwardPassesExportConfig {
        iterations: IterationSelection::Last { count: 1 },
    };

    let (outcome, _) = train_with(Some(export), FORWARD_PASSES, rules, None, out.path());

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    for dataset in ["costs", "paths", "summary"] {
        assert_eq!(
            iteration_dirs(out.path(), dataset),
            ["iteration=0003"],
            "{dataset}"
        );
    }
    assert_eq!(
        export_metadata(out.path())["committed_iterations"],
        json!([3])
    );
}

#[test]
fn summary_cost_is_the_bound_input() {
    let out = TempDir::new().unwrap();
    let rules = vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }];
    let (events, event_rx) = mpsc::channel();

    let (outcome, _) = train_with(
        Some(recorded_iterations_1_and_2()),
        1,
        rules,
        Some(events),
        out.path(),
    );

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    let bound_inputs: Vec<(u64, f64)> = event_rx
        .try_iter()
        .filter_map(|event| match event {
            TrainingEvent::ForwardPassComplete {
                iteration, ub_mean, ..
            } => Some((iteration, ub_mean)),
            _ => None,
        })
        .collect();
    for iteration in [1_u32, 2] {
        let (_, ub_mean) = bound_inputs
            .iter()
            .copied()
            .find(|&(event_iteration, _)| event_iteration == u64::from(iteration))
            .unwrap();
        let costs: Vec<f64> = read_batches(&iteration_table(out.path(), "summary", iteration))
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("discounted_immediate_cost")
                    .unwrap()
                    .as_primitive::<Float64Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(costs.len(), 1);
        assert_eq!(
            costs[0].to_bits(),
            ub_mean.to_bits(),
            "iteration {iteration}"
        );
    }
}

fn costs_file(out: &Path, iteration: u32, forward_pass: u32) -> PathBuf {
    out.join("training/forward_passes/costs")
        .join(format!("iteration={iteration:04}"))
        .join(format!("forward_pass={forward_pass:04}/data.parquet"))
}

fn seed_file(path: &Path) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, format!("placeholder {}", path.display())).unwrap();
}

fn committed_files(out: &Path, iteration: u32) -> [PathBuf; 3] {
    [
        costs_file(out, iteration, 0),
        iteration_table(out, "paths", iteration),
        iteration_table(out, "summary", iteration),
    ]
}

fn seed_interrupted_run(out: &Path) {
    for iteration in [1, 2, 5] {
        for path in &committed_files(out, iteration) {
            seed_file(path);
        }
    }
    seed_file(&costs_file(out, 3, 7));
}

fn iteration_partitions(dir: &Path) -> Vec<String> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        if !entry.file_type().unwrap().is_dir() {
            continue;
        }
        let name = entry.file_name().into_string().unwrap();
        if name.starts_with("iteration=") {
            found.push(name);
        } else {
            found.extend(iteration_partitions(&entry.path()));
        }
    }
    found.sort();
    found.dedup();
    found
}

fn list_selection(values: Vec<u32>) -> ForwardPassesExportConfig {
    ForwardPassesExportConfig {
        iterations: IterationSelection::List { values },
    }
}

#[test]
fn resume_keeps_committed_iterations_up_to_the_resume_point() {
    let out = TempDir::new().unwrap();
    seed_interrupted_run(out.path());
    let kept: Vec<(PathBuf, Vec<u8>)> = [1, 2]
        .into_iter()
        .flat_map(|iteration| committed_files(out.path(), iteration))
        .map(|path| {
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    let (system, mut setup) = export_setup(
        Some(list_selection(vec![1, 2, 3, 5])),
        FORWARD_PASSES,
        vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }],
        CheckpointingConfig::default(),
    );
    setup.set_resume_point(2, vec![0.0; 2]);

    let (outcome, _) = train_setup(&system, &mut setup, None, out.path());

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    for (path, bytes) in &kept {
        assert_eq!(&fs::read(path).unwrap(), bytes, "{}", path.display());
    }
    assert_eq!(
        iteration_partitions(&out.path().join("training/forward_passes")),
        ["iteration=0001", "iteration=0002", "iteration=0003"]
    );
    assert_eq!(
        row_count(&iteration_table(out.path(), "summary", 3)),
        FORWARD_PASSES as usize
    );
    assert!(row_count(&costs_file(out.path(), 3, 0)) > 0);
    assert!(!costs_file(out.path(), 3, 7).exists());
    assert_eq!(
        export_metadata(out.path()),
        json!({
            "iterations": {"method": "listed", "values": [1, 2, 3, 5]},
            "committed_iterations": [1, 2, 3],
        })
    );
}

#[test]
fn fresh_start_removes_every_earlier_iteration() {
    let out = TempDir::new().unwrap();
    seed_interrupted_run(out.path());

    let outcome = train_with(
        Some(list_selection(vec![1])),
        FORWARD_PASSES,
        vec![StoppingRuleConfig::IterationLimit { limit: 1 }],
        None,
        out.path(),
    )
    .0;

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    assert_eq!(
        iteration_partitions(&out.path().join("training/forward_passes")),
        ["iteration=0001"]
    );
    assert!(
        out.path()
            .join("training/dictionaries/forward_passes.csv")
            .exists()
    );
}

#[test]
fn unwritable_export_tree_fails_at_start_up_with_the_start_iteration() {
    let out = TempDir::new().unwrap();
    fs::write(out.path().join("training"), b"not a directory").unwrap();

    let outcome = train_exporting(Some(recorded_iterations_1_and_2()), out.path());

    assert!(matches!(
        outcome.error,
        Some(SddpError::ForwardPassExport(
            ForwardPassExportError::WriteFailed { iteration: 0, .. }
        ))
    ));
}

#[test]
fn commit_precedes_the_checkpoint_of_its_iteration() {
    let out = TempDir::new().unwrap();
    let checkpointing = CheckpointingConfig {
        enabled: Some(true),
        interval_iterations: Some(1),
        ..CheckpointingConfig::default()
    };
    let (system, mut setup) = export_setup(
        Some(recorded_iterations_1_and_2()),
        FORWARD_PASSES,
        vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }],
        checkpointing,
    );
    setup.enable_periodic_checkpoints(&system, out.path());
    let (events, event_rx) = mpsc::channel();
    let committed_summary = iteration_table(out.path(), "summary", 1);
    let observer = std::thread::spawn(move || {
        let mut summary_at_checkpoint = None;
        for event in event_rx {
            if matches!(
                event,
                TrainingEvent::CheckpointComplete { iteration: 1, .. }
            ) {
                summary_at_checkpoint = Some(committed_summary.exists());
            }
        }
        summary_at_checkpoint
    });

    let (outcome, _) = train_setup(&system, &mut setup, Some(events), out.path());

    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    assert_eq!(observer.join().unwrap(), Some(true));
}
