//! Training writes the family files of the iterations `exports.forward_passes` selects, and
//! nothing with the key off.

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

use arrow::array::Array;
use arrow::datatypes::{Float64Type, Int32Type};
use novomodelo_comm::Communicator;
use novomodelo_core::{System, TrainingEvent};
use novomodelo_io::OutputError;
use novomodelo_io::config::{
    CheckpointingConfig, DualsExportConfig, ForwardPassesExportConfig, IterationSelection,
    SimulationSelection, StoppingRuleConfig, TrainingSelection,
};
use novomodelo_io::output::simulation_writer::{ScenarioWritePayload, SimulationParquetWriter};
use novomodelo_io::test_support::column_classes::{
    ColumnClass, HYDRO_COLUMN_CLASSES, NullException, THERMAL_COLUMN_CLASSES, is_named_null,
};
use novomodelo_sddp::training::TrainingOutcome;
use novomodelo_sddp::{ForwardPassExportError, SddpError, StudySetup, TrainingResult};
use novomodelo_solver::ActiveSolver;
use serde_json::{Value, json};
use tempfile::TempDir;

use common::export_tree::{
    dictionary_file, export_root, iteration_file, iteration_partition, metadata_file, pass_file,
    primitive_column, read_table, row_count,
};
use common::{
    StubComm, copy_case_with_stage_field, edit_json, fresh_system_and_setup_with, simulate_policy,
};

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
    let outcome = run_training(setup, &StubComm, 1, events);
    (outcome, setup.num_stages())
}

/// Trains `setup`, whose export the caller has enabled, on `comm` with `n_threads` workers.
fn run_training<C: Communicator>(
    setup: &mut StudySetup,
    comm: &C,
    n_threads: usize,
    events: Option<mpsc::Sender<TrainingEvent>>,
) -> TrainingOutcome {
    let mut solver = ActiveSolver::new().unwrap();
    setup
        .train(
            &mut solver,
            comm,
            n_threads,
            ActiveSolver::new,
            events,
            None,
        )
        .unwrap()
}

fn assert_trained(outcome: TrainingOutcome) -> TrainingResult {
    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    outcome.result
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
    run_training(&mut setup, comm, 1, None)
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

fn iteration_dirs(out: &Path, dataset: &str) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(export_root(out).join(dataset))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.starts_with("iteration="))
        .collect();
    names.sort();
    names
}

fn export_metadata(out: &Path) -> Value {
    let text = fs::read_to_string(metadata_file(out)).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn recorded_iterations_1_and_2() -> ForwardPassesExportConfig {
    list_selection(vec![1, 2])
}

#[test]
fn export_writes_family_files_of_recorded_iterations() {
    let out = TempDir::new().unwrap();

    let outcome = train_exporting(Some(recorded_iterations_1_and_2()), out.path());

    assert_trained(outcome);
    for (iteration, forward_pass) in [(1, 0), (2, 1)] {
        let data = pass_file(out.path(), "costs", iteration, forward_pass);
        assert!(data.exists(), "{} is missing", data.display());
    }
    for family in fs::read_dir(export_root(out.path())).unwrap() {
        let family = family.unwrap().path();
        assert!(
            !family.join(iteration_partition(3)).exists(),
            "{} holds an unrecorded iteration",
            family.display()
        );
    }
}

#[test]
fn key_off_training_writes_no_export_tree() {
    let out = TempDir::new().unwrap();

    let outcome = train_exporting(None, out.path());

    assert_trained(outcome);
    assert!(!export_root(out.path()).exists());
}

#[test]
fn write_failure_is_the_outcome_error_of_the_first_recorded_iteration() {
    let out = TempDir::new().unwrap();
    let blocked = export_root(out.path()).join("costs");
    fs::create_dir_all(&blocked).unwrap();
    fs::write(blocked.join(iteration_partition(1)), b"not a directory").unwrap();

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

    let (outcome, num_stages) = train_with(
        Some(recorded_iterations_1_and_2()),
        FORWARD_PASSES,
        vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }],
        None,
        out.path(),
    );

    assert_trained(outcome);
    for iteration in [1, 2] {
        assert_eq!(
            row_count(&iteration_file(out.path(), "paths", iteration)),
            FORWARD_PASSES as usize * num_stages
        );
        let summary = read_table(&iteration_file(out.path(), "summary", iteration));
        assert_eq!(summary.num_rows(), FORWARD_PASSES as usize);
        let probability = primitive_column::<Float64Type>(&summary, "probability");
        assert_eq!(probability.null_count(), summary.num_rows());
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

    assert_trained(outcome);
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
    let (events, event_rx) = mpsc::channel();

    let (outcome, _) = train_with(
        Some(recorded_iterations_1_and_2()),
        1,
        vec![StoppingRuleConfig::IterationLimit { limit: ITERATIONS }],
        Some(events),
        out.path(),
    );

    assert_trained(outcome);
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
        let summary = read_table(&iteration_file(out.path(), "summary", iteration));
        let costs = primitive_column::<Float64Type>(&summary, "discounted_immediate_cost").values();
        assert_eq!(costs.len(), 1);
        assert_eq!(
            costs[0].to_bits(),
            ub_mean.to_bits(),
            "iteration {iteration}"
        );
    }
}

fn seed_file(path: &Path) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, format!("placeholder {}", path.display())).unwrap();
}

fn committed_files(out: &Path, iteration: u32) -> [PathBuf; 3] {
    [
        pass_file(out, "costs", iteration, 0),
        iteration_file(out, "paths", iteration),
        iteration_file(out, "summary", iteration),
    ]
}

fn seed_interrupted_run(out: &Path) {
    for iteration in [1, 2, 5] {
        for path in &committed_files(out, iteration) {
            seed_file(path);
        }
    }
    seed_file(&pass_file(out, "costs", 3, 7));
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

    assert_trained(outcome);
    for (path, bytes) in &kept {
        assert_eq!(&fs::read(path).unwrap(), bytes, "{}", path.display());
    }
    assert_eq!(
        iteration_partitions(&export_root(out.path())),
        ["iteration=0001", "iteration=0002", "iteration=0003"]
    );
    assert_eq!(
        row_count(&iteration_file(out.path(), "summary", 3)),
        FORWARD_PASSES as usize
    );
    assert!(row_count(&pass_file(out.path(), "costs", 3, 0)) > 0);
    assert!(!pass_file(out.path(), "costs", 3, 7).exists());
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

    assert_trained(outcome);
    assert_eq!(
        iteration_partitions(&export_root(out.path())),
        ["iteration=0001"]
    );
    assert!(dictionary_file(out.path()).exists());
}

fn seed_statistics_tree(out: &Path) {
    let statistics = export_root(out).join("statistics");
    for file in [
        "_SUCCESS",
        "metadata.json",
        "hydros/iteration=0001/data.parquet",
        "summary/iteration=0002/data.parquet",
    ] {
        seed_file(&statistics.join(file));
    }
}

#[test]
fn a_training_start_removes_the_forward_statistics_tree() {
    let fresh = TempDir::new().unwrap();
    seed_interrupted_run(fresh.path());
    seed_statistics_tree(fresh.path());

    let outcome = train_with(
        Some(list_selection(vec![1])),
        FORWARD_PASSES,
        vec![StoppingRuleConfig::IterationLimit { limit: 1 }],
        None,
        fresh.path(),
    )
    .0;

    assert_trained(outcome);
    assert!(!export_root(fresh.path()).join("statistics").exists());

    let resumed = TempDir::new().unwrap();
    seed_interrupted_run(resumed.path());
    seed_statistics_tree(resumed.path());
    let kept: Vec<(PathBuf, Vec<u8>)> = [1, 2]
        .into_iter()
        .flat_map(|iteration| committed_files(resumed.path(), iteration))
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

    let (outcome, _) = train_setup(&system, &mut setup, None, resumed.path());

    assert_trained(outcome);
    assert!(!export_root(resumed.path()).join("statistics").exists());
    for (path, bytes) in &kept {
        assert_eq!(&fs::read(path).unwrap(), bytes, "{}", path.display());
    }
    assert_eq!(
        iteration_partitions(&export_root(resumed.path())),
        ["iteration=0001", "iteration=0002", "iteration=0003"]
    );
}

#[test]
fn a_forward_statistics_marker_that_cannot_be_removed_fails_before_the_prune() {
    let out = TempDir::new().unwrap();
    seed_interrupted_run(out.path());
    fs::create_dir_all(export_root(out.path()).join("statistics/_SUCCESS")).unwrap();

    let outcome = train_exporting(Some(recorded_iterations_1_and_2()), out.path());

    let Some(SddpError::ForwardPassExport(ForwardPassExportError::WriteFailed {
        iteration: 0,
        source: OutputError::IoError { path, .. },
    })) = outcome.error
    else {
        panic!("unexpected outcome error: {:?}", outcome.error);
    };
    assert!(path.ends_with("statistics/_SUCCESS"), "{}", path.display());
    assert!(pass_file(out.path(), "costs", 3, 7).is_file());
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
    let committed_summary = iteration_file(out.path(), "summary", 1);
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

    assert_trained(outcome);
    assert_eq!(observer.join().unwrap(), Some(true));
}

struct ClassCase {
    label: &'static str,
    dir: TempDirOrPath,
    chronological: bool,
    blocks_per_stage: &'static [usize],
    hydro_nulls: Vec<NullException>,
    thermal_nulls: Vec<NullException>,
    expected_thermal_order: Option<&'static [i32]>,
    nonzero_anticipated_stage_row: bool,
}

enum TempDirOrPath {
    Deck(PathBuf),
    Copy(TempDir),
}

impl TempDirOrPath {
    fn path(&self) -> &Path {
        match self {
            Self::Deck(path) => path,
            Self::Copy(dir) => dir.path(),
        }
    }
}

fn deck(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/deterministic")
        .join(name)
}

fn named_nulls(columns: &[&'static str], entity_id: i32, stages: &[i32]) -> Vec<NullException> {
    columns
        .iter()
        .flat_map(|&column| {
            stages.iter().map(move |&stage_id| NullException {
                column,
                entity_id,
                stage_id,
            })
        })
        .collect()
}

fn class_cases() -> Vec<ClassCase> {
    let two_blocks = json!([
        {"id": 0, "name": "A", "hours": 300},
        {"id": 1, "name": "B", "hours": 430}
    ]);
    let d07_two_blocks = || {
        let blocks = copy_case_with_stage_field(&deck("d07-fpha-computed"), "blocks", &two_blocks);
        copy_case_with_stage_field(blocks.path(), "block_mode", &json!("parallel"))
    };
    let d34_tailrace = named_nulls(
        &["tailrace_flow_m3s", "tailrace_level_m", "net_head_m"],
        0,
        &[0, 1, 2],
    );
    let no_filling_target_or_evaporation_row = |stages: &[i32]| {
        named_nulls(
            &[
                "filling_target_marginal_cost_per_hm3",
                "evaporation_marginal_cost_per_hm3",
            ],
            0,
            stages,
        )
    };
    let d34_hydro_nulls = || {
        let mut nulls = d34_tailrace.clone();
        nulls.extend(named_nulls(
            &["max_generation_benefit_per_mwh"],
            0,
            &[0, 1, 2],
        ));
        nulls.extend(no_filling_target_or_evaporation_row(&[0, 1, 2]));
        nulls
    };
    let d34_thermal_nulls = || {
        named_nulls(
            &[
                "anticipated_decision_mw",
                "anticipated_decision_benefit_per_mwh",
            ],
            1,
            &[2],
        )
    };
    let d34_chronological = {
        let copy = copy_case_with_stage_field(
            &deck("d34-anticipated-varying-blocks"),
            "block_mode",
            &json!("chronological"),
        );
        edit_json(&copy.path().join("system/thermals.json"), |thermals| {
            thermals["thermals"][0]["operational_start_date"] = json!("2020-01-03");
        });
        copy
    };
    vec![
        ClassCase {
            label: "d07",
            dir: TempDirOrPath::Deck(deck("d07-fpha-computed")),
            chronological: false,
            blocks_per_stage: &[1, 1],
            hydro_nulls: no_filling_target_or_evaporation_row(&[0, 1]),
            thermal_nulls: vec![],
            expected_thermal_order: None,
            nonzero_anticipated_stage_row: false,
        },
        ClassCase {
            label: "d07, two blocks, parallel",
            dir: TempDirOrPath::Copy(d07_two_blocks()),
            chronological: false,
            blocks_per_stage: &[2, 2],
            hydro_nulls: no_filling_target_or_evaporation_row(&[0, 1]),
            thermal_nulls: vec![],
            expected_thermal_order: None,
            nonzero_anticipated_stage_row: false,
        },
        ClassCase {
            label: "d07, two blocks, chronological",
            dir: TempDirOrPath::Copy(copy_case_with_stage_field(
                d07_two_blocks().path(),
                "block_mode",
                &json!("chronological"),
            )),
            chronological: true,
            blocks_per_stage: &[2, 2],
            hydro_nulls: no_filling_target_or_evaporation_row(&[0, 1]),
            thermal_nulls: vec![],
            expected_thermal_order: None,
            nonzero_anticipated_stage_row: false,
        },
        ClassCase {
            label: "d34",
            dir: TempDirOrPath::Deck(deck("d34-anticipated-varying-blocks")),
            chronological: false,
            blocks_per_stage: &[1, 3, 2],
            hydro_nulls: d34_hydro_nulls(),
            thermal_nulls: d34_thermal_nulls(),
            expected_thermal_order: Some(&[0, 1]),
            nonzero_anticipated_stage_row: false,
        },
        ClassCase {
            label: "d34, chronological, thermal 1 first",
            dir: TempDirOrPath::Copy(d34_chronological),
            chronological: true,
            blocks_per_stage: &[1, 3, 2],
            hydro_nulls: d34_hydro_nulls(),
            thermal_nulls: d34_thermal_nulls(),
            expected_thermal_order: Some(&[1, 0]),
            nonzero_anticipated_stage_row: true,
        },
    ]
}

fn parquet_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in fs::read_dir(&next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// derived: the rows of a file follow the stage, the entity in the order of the `System`, a stage
/// row with a null `block_id` before the block rows; a cell is non-null exactly where its class
/// holds it and no named null applies.
fn assert_follows_the_classes(
    file: &Path,
    case: &ClassCase,
    id_column: &str,
    classes: &[(&str, ColumnClass)],
    entities: &[(i32, bool)],
    named_nulls: &[NullException],
) -> bool {
    let batch = read_table(file);
    let stage_ids = primitive_column::<Int32Type>(&batch, "stage_id");
    let entity_ids = primitive_column::<Int32Type>(&batch, id_column);
    let block_ids = primitive_column::<Int32Type>(&batch, "block_id");

    let mut expected: Vec<(i32, i32, Option<i32>)> = Vec::new();
    for (stage, &k) in case.blocks_per_stage.iter().enumerate() {
        let stage = i32::try_from(stage).unwrap();
        for &(id, has_stage_row) in entities {
            if has_stage_row {
                expected.push((stage, id, None));
            }
            expected.extend((0..i32::try_from(k).unwrap()).map(|b| (stage, id, Some(b))));
        }
    }
    let actual: Vec<(i32, i32, Option<i32>)> = (0..batch.num_rows())
        .map(|i| {
            (
                stage_ids.value(i),
                entity_ids.value(i),
                block_ids.is_valid(i).then(|| block_ids.value(i)),
            )
        })
        .collect();
    assert_eq!(
        actual,
        expected,
        "{} {}: rows follow stage, entity, stage row, block",
        case.label,
        file.display()
    );

    let mut stage_row_anticipated_nonzero = false;
    for (name, class) in classes {
        if matches!(class, ColumnClass::Key) {
            continue;
        }
        let column = batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("{}: no column {name}", file.display()));
        for (i, &(stage, id, block)) in actual.iter().enumerate() {
            let expected_value = class.held(block.is_none(), case.chronological)
                && !is_named_null(named_nulls, name, id, stage);
            assert_eq!(
                column.is_valid(i),
                expected_value,
                "{} {}: stage {stage} entity {id} block {block:?}: column {name}",
                case.label,
                file.display()
            );
            if block.is_none() && name.starts_with("anticipated_") && column.is_valid(i) {
                stage_row_anticipated_nonzero |=
                    primitive_column::<Float64Type>(&batch, name).value(i) != 0.0;
            }
        }
    }
    stage_row_anticipated_nonzero
}

#[test]
fn written_hydros_and_thermals_follow_the_column_classes() {
    for case in class_cases() {
        let out = TempDir::new().unwrap();
        let (system, mut setup) = fresh_system_and_setup_with(case.dir.path(), |config| {
            config.exports.forward_passes = Some(recorded_iterations_1_and_2());
            config.exports.duals = DualsExportConfig::All {};
            config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
            config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
                limit: ITERATIONS,
            }]);
            config.simulation.enabled = true;
            config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 2 });
        });
        setup.enable_forward_pass_export(&system, out.path());
        let trained = assert_trained(run_training(&mut setup, &StubComm, 1, None));
        let scenarios = simulate_policy(&mut setup, &trained);
        let mut writer = SimulationParquetWriter::new(out.path(), &system).unwrap();
        for scenario in scenarios {
            writer
                .write_scenario(ScenarioWritePayload::from(scenario))
                .unwrap();
        }
        let _ = writer.finalize(0);

        let hydros: Vec<(i32, bool)> = system.hydros().iter().map(|h| (h.id.0, true)).collect();
        let thermals: Vec<(i32, bool)> = system
            .thermals()
            .iter()
            .map(|t| (t.id.0, t.anticipated_config.is_some()))
            .collect();
        if let Some(order) = case.expected_thermal_order {
            let ids: Vec<i32> = thermals.iter().map(|&(id, _)| id).collect();
            assert_eq!(ids, order, "{}: the canonical thermal order", case.label);
        }

        let mut checked_files = 0;
        let mut anticipated_stage_row_nonzero = false;
        for root in [out.path().join("simulation"), export_root(out.path())] {
            for (family, id_column, classes, entities, named_nulls) in [
                (
                    "hydros",
                    "hydro_id",
                    HYDRO_COLUMN_CLASSES,
                    &hydros,
                    &case.hydro_nulls,
                ),
                (
                    "thermals",
                    "thermal_id",
                    THERMAL_COLUMN_CLASSES,
                    &thermals,
                    &case.thermal_nulls,
                ),
            ] {
                let files = parquet_files(&root.join(family));
                assert!(
                    !files.is_empty(),
                    "{}: no {family} file under {}: {:?}",
                    case.label,
                    root.display(),
                    fs::read_dir(&root)
                        .map(|d| d.map(|e| e.unwrap().file_name()).collect::<Vec<_>>())
                );
                for file in files {
                    anticipated_stage_row_nonzero |= assert_follows_the_classes(
                        &file,
                        &case,
                        id_column,
                        classes,
                        entities,
                        named_nulls,
                    );
                    checked_files += 1;
                }
            }
        }
        assert!(checked_files >= 4, "{}: files checked", case.label);
        if case.nonzero_anticipated_stage_row {
            assert!(
                anticipated_stage_row_nonzero,
                "{}: every anticipated value on a stage row is zero",
                case.label
            );
        }

        for family in fs::read_dir(out.path().join("simulation")).unwrap() {
            let family = family.unwrap().path();
            let name = family.file_name().unwrap().to_str().unwrap().to_owned();
            if name == "hydros" || name == "thermals" {
                continue;
            }
            // costs is stage-level by design: one row without a block per stage.
            let nulls = if name == "costs" {
                case.blocks_per_stage.len()
            } else {
                0
            };
            for file in parquet_files(&family) {
                let batch = read_table(&file);
                if let Some(block_ids) = batch.column_by_name("block_id") {
                    assert_eq!(block_ids.null_count(), nulls, "{} {name}", case.label);
                }
            }
        }
    }
}
