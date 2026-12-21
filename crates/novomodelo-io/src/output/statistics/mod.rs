//! Cross-scenario statistics of the simulation and forward-pass outputs.

mod aggregate;
mod context;
mod engine;
mod error;
mod estimators;
mod families;
mod keys;
mod metadata;
mod rules;
mod scenarios;
mod spill;
mod table_writer;
mod tile;

use std::io::ErrorKind;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

pub use context::StatisticsContext;
use engine::{TableResult, compute_tree};
pub use error::{NonFiniteColumn, StatisticsError, StatisticsErrorClass};
pub(crate) use families::{
    ANTICIPATED_IN_TRANSIT_STATISTICS, ANTICIPATED_LANES_STATISTICS, BUSES_STATISTICS,
    CONTRACTS_STATISTICS, COSTS_STATISTICS, EXCHANGES_STATISTICS, FamilyStatistics,
    GENERIC_VIOLATIONS_STATISTICS, HYDRO_BUS_GENERATION_STATISTICS, HYDROS_STATISTICS,
    IN_TRANSIT_STATISTICS, NON_CONTROLLABLES_STATISTICS, PUMPING_STATIONS_STATISTICS, RawLayout,
    SCENARIO_SUMMARY_STATISTICS, STATISTICS_FAMILIES, StatisticsTree, THERMALS_STATISTICS,
    TableKind,
};
use metadata::{
    ExclusionRecord, METADATA_FILE, RunRecord, TableRecord, read_reusable_metadata, run_record,
    statistics_metadata, write_statistics_metadata,
};
pub(crate) use rules::{BlockRule, ColumnRule, EntityRule};
use scenarios::{RawTree, resolve_scenario_set};
use table_writer::write_table;
pub(crate) use table_writer::{remove_statistics_tree, statistics_root, statistics_table_file};
use tile::TileShape;

use super::atomic::ensure_parent_dir;
use super::error::OutputError;
use super::forward_pass_writer::read_committed_iterations;
use super::results_writer::remove_success_marker;
use super::schemas::statistics_table_schema;
use super::simulation_writer::{remove_dir_if_empty, remove_file_if_present};

/// How a statistics writer ended.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatisticsOutcome {
    /// Every table and `metadata.json` are written.
    Complete,
    /// `stop` returned true first; the tree has no `metadata.json`.
    Stopped,
}

/// Writes `simulation/statistics/` under `output_dir`, replacing any earlier tree,
/// and leaves `_SUCCESS` to the caller. `source_completed_at` is the simulation's
/// own `completed_at`. Each family's tables are written as soon as the family is
/// computed, and `metadata.json` last, so a failed run leaves neither it nor a marker.
///
/// `stop` is called on the calling thread before each family and each tile. Once it
/// returns true the writer writes no further table and no `metadata.json`, and returns
/// [`StatisticsOutcome::Stopped`]; the tables already written stay.
///
/// # Errors
///
/// Any [`StatisticsError`] of the raw tree or of a write. A failure to remove the
/// earlier tree is a [`StatisticsError::Write`] of an [`OutputError::IoError`].
pub fn write_simulation_statistics(
    output_dir: &Path,
    context: &StatisticsContext,
    source_completed_at: &str,
    threads: NonZeroUsize,
    stop: &impl Fn() -> bool,
) -> Result<StatisticsOutcome, StatisticsError> {
    write_simulation_statistics_shaped(
        output_dir,
        context,
        source_completed_at,
        threads,
        stop,
        TileShape::FromBound,
    )
}

fn write_simulation_statistics_shaped(
    output_dir: &Path,
    context: &StatisticsContext,
    source_completed_at: &str,
    threads: NonZeroUsize,
    stop: &impl Fn() -> bool,
    shape: TileShape,
) -> Result<StatisticsOutcome, StatisticsError> {
    let statistics_dir = statistics_root(output_dir, StatisticsTree::Simulation);
    remove_statistics_tree(output_dir, StatisticsTree::Simulation)?;

    let set = resolve_scenario_set(output_dir, RawTree::Simulation)?;
    let mut records = Vec::new();
    let outcome = compute_tree(
        output_dir,
        RawTree::Simulation,
        context,
        &set,
        threads,
        shape,
        stop,
        &|family: &'static FamilyStatistics, kind| {
            statistics_table_file(
                output_dir,
                StatisticsTree::Simulation,
                kind,
                family.subpath,
                None,
            )
        },
        &mut |table| {
            records.push(write_statistics_table(output_dir, None, table)?);
            Ok(())
        },
    )?;
    if outcome == StatisticsOutcome::Stopped {
        return Ok(outcome);
    }
    let run = run_record(&set, None, records);
    write_run_metadata(&statistics_dir, source_completed_at, vec![run])?;
    Ok(StatisticsOutcome::Complete)
}

/// The trees of a run directory a statistics tree can be built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatisticsSources {
    /// `simulation/_SUCCESS` is a file.
    pub simulation: bool,
    /// `training/_SUCCESS` is a file and the forward export committed an iteration.
    pub forward_passes: bool,
}

/// Which statistics trees `output_dir` can rebuild, by the markers and the
/// committed iterations on disk. A missing `training/forward_passes/metadata.json`
/// commits no iteration.
///
/// # Errors
///
/// [`StatisticsError::Io`] when the export's `metadata.json` exists and cannot be
/// read, and [`StatisticsError::Write`] when it is not a committed-iterations list.
pub fn statistics_sources(output_dir: &Path) -> Result<StatisticsSources, StatisticsError> {
    let forward_passes = output_dir.join("training/_SUCCESS").is_file()
        && match committed_iterations(output_dir) {
            Ok(committed) => !committed.is_empty(),
            Err(StatisticsError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                false
            }
            Err(error) => return Err(error),
        };
    Ok(StatisticsSources {
        simulation: output_dir.join("simulation/_SUCCESS").is_file(),
        forward_passes,
    })
}

/// Prunes `training/forward_passes/statistics/` under `output_dir` to the runs of the
/// `retained` iterations, removing `_SUCCESS` first in every case. When `_SUCCESS` was
/// a file and `metadata.json` is of this build and lists a retained run, `metadata.json`
/// is rewritten with the retained runs in their stored order, and only then are the
/// tables of every other run removed. Any other tree is removed whole; a missing tree
/// is accepted.
///
/// # Errors
///
/// [`OutputError::IoError`] at the first `_SUCCESS`, `metadata.json` or table that
/// exists and cannot be read, written or removed.
pub fn prune_forward_pass_statistics(
    output_dir: &Path,
    retained: &[u64],
) -> Result<(), OutputError> {
    let root = statistics_root(output_dir, StatisticsTree::ForwardPasses);
    let complete = root.join("_SUCCESS").is_file();
    remove_success_marker(&root)?;
    let stored = if complete {
        read_reusable_metadata(&root)?
    } else {
        None
    };
    let Some(stored) = stored else {
        return remove_statistics_tree(output_dir, StatisticsTree::ForwardPasses);
    };
    let source_completed_at = stored.source_completed_at().to_owned();
    let (kept, stale): (Vec<RunRecord>, Vec<RunRecord>) =
        stored.into_runs().into_iter().partition(|run| {
            run.iteration()
                .is_some_and(|iteration| retained.contains(&iteration))
        });
    if kept.is_empty() {
        return remove_statistics_tree(output_dir, StatisticsTree::ForwardPasses);
    }
    write_statistics_metadata(&root, &statistics_metadata(&source_completed_at, kept))?;
    for iteration in stale.iter().filter_map(RunRecord::iteration) {
        remove_forward_iteration_tables(output_dir, iteration)?;
    }
    Ok(())
}

/// Builds each path from the registry, never from a stored `TableRecord::path`, which
/// a hand-edited `metadata.json` could point anywhere.
fn remove_forward_iteration_tables(output_dir: &Path, iteration: u64) -> Result<(), OutputError> {
    for family in STATISTICS_FAMILIES {
        for kind in family.table_kinds() {
            let table = statistics_table_file(
                output_dir,
                StatisticsTree::ForwardPasses,
                kind,
                family.subpath,
                Some(iteration),
            );
            remove_file_if_present(&table)?;
            if let Some(partition) = table.parent() {
                remove_dir_if_empty(partition)?;
            }
        }
    }
    Ok(())
}

/// Writes `training/forward_passes/statistics/` under `output_dir` for each iteration
/// in `committed_iterations` of the forward export's `metadata.json`, and leaves
/// `_SUCCESS` to the caller. When the earlier tree's `metadata.json` is of this build,
/// its runs of committed iterations are reused with their tables, uncomputed, the
/// tables of its other runs are removed, and only the remaining iterations are
/// computed; any other earlier tree is replaced. An iteration on disk that
/// is not committed is ignored. `source_completed_at` is the training's own
/// `completed_at`. Each family's tables are written as soon as the family is
/// computed, and `metadata.json` last, so a failed run leaves neither it nor a marker.
///
/// `stop` is called on the calling thread before each family and each tile. Once it
/// returns true the writer computes no later iteration, writes no further table and no `metadata.json`, and returns
/// [`StatisticsOutcome::Stopped`]; the tables already written stay.
///
/// # Errors
///
/// Any [`StatisticsError`] of a raw tree or of a write, and [`StatisticsError::Io`]
/// when the export's `metadata.json` cannot be read. A failure to read the earlier
/// `metadata.json` or to remove a file of the earlier tree is a
/// [`StatisticsError::Write`] of an [`OutputError::IoError`].
pub fn write_forward_pass_statistics(
    output_dir: &Path,
    context: &StatisticsContext,
    source_completed_at: &str,
    threads: NonZeroUsize,
    stop: &impl Fn() -> bool,
) -> Result<StatisticsOutcome, StatisticsError> {
    write_forward_pass_statistics_shaped(
        output_dir,
        context,
        source_completed_at,
        threads,
        stop,
        TileShape::FromBound,
    )
}

fn write_forward_pass_statistics_shaped(
    output_dir: &Path,
    context: &StatisticsContext,
    source_completed_at: &str,
    threads: NonZeroUsize,
    stop: &impl Fn() -> bool,
    shape: TileShape,
) -> Result<StatisticsOutcome, StatisticsError> {
    let statistics_dir = statistics_root(output_dir, StatisticsTree::ForwardPasses);
    let mut stored = if let Some(stored) = read_reusable_metadata(&statistics_dir)? {
        remove_success_marker(&statistics_dir)?;
        remove_file_if_present(&statistics_dir.join(METADATA_FILE))?;
        stored.into_runs()
    } else {
        remove_statistics_tree(output_dir, StatisticsTree::ForwardPasses)?;
        Vec::new()
    };

    let committed = committed_iterations(output_dir)?;
    for iteration in stored
        .iter()
        .filter_map(RunRecord::iteration)
        .filter(|iteration| !committed.contains(iteration))
    {
        remove_forward_iteration_tables(output_dir, iteration)?;
    }
    let mut runs = Vec::with_capacity(committed.len());
    for iteration in committed {
        if let Some(position) = stored
            .iter()
            .position(|run| run.iteration() == Some(iteration))
        {
            runs.push(stored.swap_remove(position));
            continue;
        }
        let tree = RawTree::ForwardIteration(iteration);
        let set = resolve_scenario_set(output_dir, tree)?;
        let mut records = Vec::new();
        let outcome = compute_tree(
            output_dir,
            tree,
            context,
            &set,
            threads,
            shape,
            stop,
            &|family: &'static FamilyStatistics, kind| {
                statistics_table_file(
                    output_dir,
                    StatisticsTree::ForwardPasses,
                    kind,
                    family.subpath,
                    Some(iteration),
                )
            },
            &mut |table| {
                records.push(write_statistics_table(output_dir, Some(iteration), table)?);
                Ok(())
            },
        )?;
        if outcome == StatisticsOutcome::Stopped {
            return Ok(outcome);
        }
        runs.push(run_record(&set, Some(iteration), records));
    }
    write_run_metadata(&statistics_dir, source_completed_at, runs)?;
    Ok(StatisticsOutcome::Complete)
}

fn committed_iterations(output_dir: &Path) -> Result<Vec<u64>, StatisticsError> {
    read_committed_iterations(output_dir).map_err(|error| match error {
        OutputError::IoError { path, source } => StatisticsError::Io { path, source },
        other => StatisticsError::Write(other),
    })
}

fn write_run_metadata(
    statistics_dir: &Path,
    source_completed_at: &str,
    runs: Vec<RunRecord>,
) -> Result<(), StatisticsError> {
    ensure_parent_dir(&statistics_dir.join(METADATA_FILE))?;
    write_statistics_metadata(
        statistics_dir,
        &statistics_metadata(source_completed_at, runs),
    )?;
    Ok(())
}

fn write_statistics_table(
    output_dir: &Path,
    iteration: Option<u64>,
    table: TableResult,
) -> Result<TableRecord, StatisticsError> {
    let tree = if iteration.is_some() {
        StatisticsTree::ForwardPasses
    } else {
        StatisticsTree::Simulation
    };
    let (family, kind) = (table.family, table.kind);
    let relative = statistics_table_file(Path::new(""), tree, kind, family.subpath, iteration);
    let schema = statistics_table_schema(family, kind, tree);
    let rows = write_table(
        &output_dir.join(&relative),
        Arc::new(schema),
        table,
        iteration,
    )?;
    Ok(TableRecord {
        path: relative
            .iter()
            .map(|part| part.to_string_lossy())
            .collect::<Vec<_>>()
            .join("/"),
        family: family.subpath.to_owned(),
        keys: kind
            .key_columns(family)
            .iter()
            .map(|&key| key.to_owned())
            .collect(),
        excluded_columns: family
            .excluded
            .iter()
            .map(|&(name, reason)| ExclusionRecord {
                name: name.to_owned(),
                reason: reason.token().to_owned(),
            })
            .collect(),
        rows,
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::fs;
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};

    use arrow::array::Int32Array;
    use novomodelo_core::{Block, EntityId, Stage, SystemBuilder};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use proptest::prelude::{ProptestConfig, proptest};
    use proptest::test_runner::RngSeed;
    use tempfile::TempDir;

    use super::{
        STATISTICS_FAMILIES, StatisticsContext, StatisticsError, StatisticsOutcome,
        StatisticsSources, TileShape, prune_forward_pass_statistics, statistics_sources,
        write_forward_pass_statistics, write_forward_pass_statistics_shaped,
        write_simulation_statistics, write_simulation_statistics_shaped,
    };
    use crate::output::OutputError;
    use crate::output::forward_pass_writer::{
        ExportedIterations, ForwardPassExportMetadata, write_forward_pass_metadata,
    };
    use crate::test_support::output::simulation::{make_hydro, make_stage};
    use crate::test_support::raw_tree::{RawTreeBuilder, SyntheticTree, family_batch};
    use crate::test_support::{make_bus_with_deficit, make_thermal};

    const COMPLETED_AT: &str = "2026-01-17T13:15:00Z";
    const FAMILIES: [(&str, &str, &[i32]); 3] = [
        ("hydros", "hydro_id", &[1, 2]),
        ("thermals", "thermal_id", &[7, 2, 5]),
        ("buses", "bus_id", &[10, 20]),
    ];

    fn threads(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).expect("a positive thread count")
    }

    fn context() -> StatisticsContext {
        let stage = |id: i32| {
            let mut stage = make_stage(id, 1.0);
            for (index, hours) in [(1, 2.0), (2, 3.0)] {
                stage.blocks.push(Block {
                    index,
                    name: format!("B{index}"),
                    duration_hours: hours,
                });
            }
            stage
        };
        let mut pre_study: Stage = make_stage(-1, 0.0);
        pre_study.blocks.clear();
        let thermals = [(7, 10), (2, 10), (5, 20)]
            .map(|(id, bus)| {
                let mut thermal = make_thermal(id, 0.0, 10.0);
                thermal.bus_id = EntityId::from(bus);
                thermal
            })
            .to_vec();
        let system = SystemBuilder::new()
            .buses(vec![
                make_bus_with_deficit(10, 1000.0),
                make_bus_with_deficit(20, 1000.0),
            ])
            .hydros(vec![make_hydro(1), make_hydro(2)])
            .thermals(thermals)
            .stages(vec![pre_study, stage(0), stage(1)])
            .build()
            .expect("test system must be valid");
        StatisticsContext::new(&system)
    }

    /// `nan` names a family and a scenario whose first row holds a NaN.
    fn write_families(
        builder: &RawTreeBuilder,
        scenarios: impl IntoIterator<Item = i32>,
        nan: Option<(&str, i32)>,
    ) {
        for scenario in scenarios {
            for (subpath, entity_key, entities) in FAMILIES {
                let nan_in = (nan == Some((subpath, scenario))).then_some("generation_mw");
                builder.write_family(
                    subpath,
                    scenario,
                    &family_batch(subpath, entity_key, entities, 2, 3, scenario, nan_in),
                );
            }
        }
    }

    /// Scenarios 0 to 2.
    fn write_raw_tree(dir: &Path, nan: Option<(&str, i32)>) {
        let builder = RawTreeBuilder::new(dir, SyntheticTree::Simulation);
        builder.write_summary(&[(0, None, 10.0), (1, None, 12.5), (2, None, 11.0)]);
        write_families(&builder, 0..3, nan);
    }

    /// Forward passes 0 and 1 of each iteration in `on_disk`; the export metadata
    /// commits only `committed`.
    fn write_forward_tree(dir: &Path, on_disk: &[u64], committed: &[u64]) {
        for &iteration in on_disk {
            let builder = RawTreeBuilder::new(dir, SyntheticTree::ForwardIteration(iteration));
            builder.write_summary(&[(0, None, 10.0), (1, None, 12.5)]);
            write_families(&builder, 0..2, None);
        }
        let metadata = ForwardPassExportMetadata {
            iterations: ExportedIterations::Listed {
                values: on_disk.to_vec(),
            },
            committed_iterations: committed.to_vec(),
        };
        write_forward_pass_metadata(dir, &metadata).expect("the export metadata writes");
    }

    fn files_under(root: &Path) -> Vec<String> {
        fn walk(dir: &Path, root: &Path, out: &mut Vec<String>) {
            for entry in fs::read_dir(dir).expect("a readable directory") {
                let path: PathBuf = entry.expect("an entry").path();
                if path.is_dir() {
                    walk(&path, root, out);
                } else {
                    let relative = path.strip_prefix(root).expect("under the root");
                    out.push(relative.to_string_lossy().into_owned());
                }
            }
        }
        let mut files = Vec::new();
        if root.exists() {
            walk(root, root, &mut files);
        }
        files.sort();
        files
    }

    fn statistics_dir(output_dir: &Path) -> PathBuf {
        output_dir.join("simulation").join("statistics")
    }

    fn forward_statistics_dir(output_dir: &Path) -> PathBuf {
        output_dir
            .join("training")
            .join("forward_passes")
            .join("statistics")
    }

    fn forward_files(iterations: &[u64]) -> Vec<String> {
        const TABLES: [&str; 8] = [
            "buses",
            "by_bus/thermals",
            "hydros",
            "summary",
            "system/buses",
            "system/hydros",
            "system/thermals",
            "thermals",
        ];
        let mut files: Vec<String> = iterations
            .iter()
            .flat_map(|iteration| {
                TABLES
                    .iter()
                    .map(move |table| format!("{table}/iteration={iteration:04}/data.parquet"))
            })
            .chain(["metadata.json".to_owned()])
            .collect();
        files.sort();
        files
    }

    fn recorded_iterations(statistics_dir: &Path) -> Vec<u64> {
        let text = fs::read(statistics_dir.join("metadata.json")).expect("a metadata file");
        let metadata: serde_json::Value = serde_json::from_slice(&text).expect("a JSON record");
        metadata["runs"]
            .as_array()
            .expect("a runs array")
            .iter()
            .map(|run| {
                run["iteration"]
                    .as_u64()
                    .expect("a forward run names its iteration")
            })
            .collect()
    }

    fn iteration_column(table: &Path) -> Vec<i32> {
        let file = fs::File::open(table).expect("a readable table");
        ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("a parquet table")
            .build()
            .expect("a reader")
            .flat_map(|batch| {
                let batch = batch.expect("a decodable batch");
                let column = batch
                    .column_by_name("iteration")
                    .expect("an iteration column")
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("an Int32 column")
                    .clone();
                column.values().to_vec()
            })
            .collect()
    }

    #[test]
    fn a_simulation_run_writes_every_statistics_file() {
        let dir = TempDir::new().expect("temp dir");
        write_raw_tree(dir.path(), None);

        assert_eq!(
            write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(2), &|| {
                false
            })
            .expect("the tree computes"),
            StatisticsOutcome::Complete
        );

        assert_eq!(
            files_under(&statistics_dir(dir.path())),
            [
                "buses.parquet",
                "by_bus/thermals.parquet",
                "hydros.parquet",
                "metadata.json",
                "scenario_summary.parquet",
                "system/buses.parquet",
                "system/hydros.parquet",
                "system/thermals.parquet",
                "thermals.parquet",
            ]
        );
    }

    #[test]
    fn a_rerun_replaces_the_previous_tree() {
        let dir = TempDir::new().expect("temp dir");
        write_raw_tree(dir.path(), None);
        let stale = statistics_dir(dir.path());
        fs::create_dir_all(&stale).expect("the statistics dir");
        fs::write(stale.join("_SUCCESS"), "").expect("a marker");
        fs::write(stale.join("contracts.parquet"), "stale").expect("a stale table");

        assert_eq!(
            write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(2), &|| {
                false
            })
            .expect("the tree computes"),
            StatisticsOutcome::Complete
        );

        let files = files_under(&stale);
        assert!(
            !files
                .iter()
                .any(|f| f == "_SUCCESS" || f == "contracts.parquet")
        );
        assert!(files.iter().any(|f| f == "metadata.json"));
    }

    const RAW_ROWS: usize = 24;

    fn measures() -> usize {
        STATISTICS_FAMILIES
            .iter()
            .filter(|family| FAMILIES.iter().any(|f| f.0 == family.subpath))
            .map(|family| (family.schema)().fields().len())
            .max()
            .expect("the registry holds the test families")
    }

    fn assert_same_tree(actual: &Path, reference: &Path, case: &str) {
        let files = files_under(reference);
        assert_eq!(files_under(actual), files, "{case}");
        for file in files {
            let read = |root: &Path| fs::read(root.join(&file)).expect("a readable file");
            let (got, want) = (read(actual), read(reference));
            if file == "metadata.json" {
                let fields = |bytes: &[u8]| -> serde_json::Value {
                    serde_json::from_slice(bytes).expect("a JSON record")
                };
                assert_eq!(fields(&got), fields(&want), "{file} {case}");
            } else {
                assert!(got == want, "{file} {case}");
            }
        }
    }

    fn simulation_tree(workers: usize, shape: TileShape) -> TempDir {
        let dir = TempDir::new().expect("temp dir");
        write_raw_tree(dir.path(), None);
        assert_eq!(
            write_simulation_statistics_shaped(
                dir.path(),
                &context(),
                COMPLETED_AT,
                threads(workers),
                &|| false,
                shape
            )
            .expect("the tree computes"),
            StatisticsOutcome::Complete
        );
        dir
    }

    fn forward_tree(workers: usize, shape: TileShape) -> TempDir {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[1, 3], &[1, 3]);
        assert_eq!(
            write_forward_pass_statistics_shaped(
                dir.path(),
                &context(),
                COMPLETED_AT,
                threads(workers),
                &|| false,
                shape
            )
            .expect("the tree computes"),
            StatisticsOutcome::Complete
        );
        dir
    }

    fn engine_parameters() -> ProptestConfig {
        ProptestConfig {
            cases: 16,
            rng_seed: RngSeed::Fixed(0x5EED),
            failure_persistence: None,
            ..ProptestConfig::default()
        }
    }

    proptest! {
        #![proptest_config(engine_parameters())]

        #[test]
        fn the_simulation_tree_bytes_do_not_depend_on_any_engine_parameter(
            workers in proptest::sample::select(vec![1_usize, 4, 16]),
            rows in 1..=RAW_ROWS,
            columns in 1..=measures(),
        ) {
            let reference = simulation_tree(1, TileShape::FromBound);
            let shape = TileShape::Fixed { rows, columns };
            let tree = simulation_tree(workers, shape);
            assert_same_tree(
                &statistics_dir(tree.path()),
                &statistics_dir(reference.path()),
                &format!("{workers} threads, {shape:?}"),
            );
        }

        #[test]
        #[cfg_attr(
            not(feature = "slow-tests"),
            ignore = "writes 16 forward trees, about a minute in a debug build"
        )]
        fn the_forward_tree_bytes_do_not_depend_on_any_engine_parameter(
            workers in proptest::sample::select(vec![1_usize, 4, 16]),
            rows in 1..=RAW_ROWS,
            columns in 1..=measures(),
        ) {
            let reference = forward_tree(1, TileShape::FromBound);
            let shape = TileShape::Fixed { rows, columns };
            let tree = forward_tree(workers, shape);
            assert_same_tree(
                &forward_statistics_dir(tree.path()),
                &forward_statistics_dir(reference.path()),
                &format!("{workers} threads, {shape:?}"),
            );
        }
    }

    #[test]
    fn the_tree_bytes_do_not_depend_on_the_order_scenarios_were_written() {
        let trees: Vec<TempDir> = [false, true]
            .into_iter()
            .map(|reversed| {
                let dir = TempDir::new().expect("temp dir");
                let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
                builder.write_summary(&[(0, None, 10.0), (1, None, 12.5), (2, None, 11.0)]);
                if reversed {
                    write_families(&builder, (0..3).rev(), None);
                } else {
                    write_families(&builder, 0..3, None);
                }
                assert_eq!(
                    write_simulation_statistics(
                        dir.path(),
                        &context(),
                        COMPLETED_AT,
                        threads(2),
                        &|| false
                    )
                    .expect("the tree computes"),
                    StatisticsOutcome::Complete
                );
                dir
            })
            .collect();

        assert_same_tree(
            &statistics_dir(trees[1].path()),
            &statistics_dir(trees[0].path()),
            "reversed",
        );
    }

    #[test]
    fn a_written_tree_holds_no_spill_file() {
        let dir = TempDir::new().expect("temp dir");
        write_raw_tree(dir.path(), None);

        assert_eq!(
            write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(2), &|| {
                false
            })
            .expect("the tree computes"),
            StatisticsOutcome::Complete
        );

        let files = files_under(&statistics_dir(dir.path()));
        assert!(files.iter().any(|f| f == "hydros.parquet"), "{files:?}");
        assert!(
            !files
                .iter()
                .any(|f| Path::new(f).extension().is_some_and(|e| e == "spill")),
            "{files:?}"
        );
    }

    #[test]
    fn a_failed_step_leaves_no_metadata_and_no_marker() {
        let cases: [(&str, &[&str]); 2] = [
            ("hydros", &["hydros.parquet", "system/hydros.parquet"]),
            (
                "thermals",
                &[
                    "thermals.parquet",
                    "by_bus/thermals.parquet",
                    "system/thermals.parquet",
                ],
            ),
        ];
        for (failing, tables) in cases {
            let dir = TempDir::new().expect("temp dir");
            write_raw_tree(dir.path(), Some((failing, 1)));
            let target = statistics_dir(dir.path());
            fs::create_dir_all(&target).expect("the statistics dir");
            fs::write(target.join("_SUCCESS"), "").expect("a marker");

            let error = write_simulation_statistics(
                dir.path(),
                &context(),
                COMPLETED_AT,
                threads(2),
                &|| false,
            )
            .expect_err("a NaN stops the step");

            assert!(
                matches!(&error, StatisticsError::NonFiniteValues { tree, iteration: None, columns }
                    if *tree == dir.path().join("simulation")
                        && columns.len() == 1
                        && columns[0].family == failing
                        && columns[0].column == "generation_mw"
                        && columns[0].scenario_ids == [1]
                        && columns[0].count == 1),
                "{failing}: {error:?}"
            );
            let files = files_under(&target);
            assert!(files.iter().any(|f| f == "buses.parquet"), "{files:?}");
            for absent in tables.iter().chain(&["metadata.json", "_SUCCESS"]) {
                assert!(!files.iter().any(|f| f == absent), "{absent} in {files:?}");
            }
            assert!(
                !files
                    .iter()
                    .any(|f| Path::new(f).extension().is_some_and(|e| e == "spill")),
                "{files:?}"
            );
        }
    }

    #[test]
    fn a_non_finite_value_names_its_forward_iteration() {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[1, 3], &[1, 3]);
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::ForwardIteration(3));
        write_families(&builder, 1..2, Some(("hydros", 1)));

        let error = write_forward_pass_statistics(
            dir.path(),
            &context(),
            COMPLETED_AT,
            threads(2),
            &|| false,
        )
        .expect_err("a NaN stops the step");

        assert!(
            matches!(&error, StatisticsError::NonFiniteValues { iteration: Some(3), columns, .. }
                if columns.len() == 1
                    && columns[0].family == "hydros"
                    && columns[0].scenario_ids == [1]),
            "{error:?}"
        );
    }

    #[test]
    fn a_stopped_simulation_writer_writes_no_metadata() {
        let dir = TempDir::new().expect("temp dir");
        write_raw_tree(dir.path(), None);
        let target = statistics_dir(dir.path());
        fs::create_dir_all(&target).expect("the statistics dir");
        fs::write(target.join("_SUCCESS"), "").expect("a marker");

        let outcome =
            write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(2), &|| true)
                .expect("a stop is not an error");

        assert_eq!(outcome, StatisticsOutcome::Stopped);
        let files = files_under(&target);
        for absent in ["metadata.json", "_SUCCESS"] {
            assert!(!files.iter().any(|f| f == absent), "{absent} in {files:?}");
        }
    }

    #[test]
    fn a_stopped_forward_writer_computes_no_later_iteration() {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[1, 3], &[1, 3]);
        let target = forward_statistics_dir(dir.path());
        let first_table = target.join("hydros/iteration=0001/data.parquet");

        let outcome = write_forward_pass_statistics(
            dir.path(),
            &context(),
            COMPLETED_AT,
            threads(2),
            &|| first_table.exists(),
        )
        .expect("a stop is not an error");

        assert_eq!(outcome, StatisticsOutcome::Stopped);
        let files = files_under(&target);
        assert!(
            files.iter().any(|f| f.starts_with("hydros/iteration=0001")),
            "{files:?}"
        );
        assert!(
            !files
                .iter()
                .any(|f| f.contains("iteration=0003") || f == "metadata.json"),
            "{files:?}"
        );
    }

    #[test]
    fn each_committed_iteration_gets_its_partition() {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[1, 3], &[1, 3]);

        assert_eq!(
            write_forward_pass_statistics(
                dir.path(),
                &context(),
                COMPLETED_AT,
                threads(2),
                &|| false
            )
            .expect("the tree computes"),
            StatisticsOutcome::Complete
        );

        let target = forward_statistics_dir(dir.path());
        assert_eq!(files_under(&target), forward_files(&[1, 3]));
        assert_eq!(recorded_iterations(&target), [1, 3]);
        for iteration in [1, 3] {
            let column = iteration_column(
                &target.join(format!("hydros/iteration={iteration:04}/data.parquet")),
            );
            assert!(!column.is_empty());
            assert!(column.iter().all(|&value| value == iteration));
        }
    }

    #[test]
    fn an_uncommitted_iteration_on_disk_is_ignored() {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[1, 3, 4], &[1, 3]);

        assert_eq!(
            write_forward_pass_statistics(
                dir.path(),
                &context(),
                COMPLETED_AT,
                threads(2),
                &|| false
            )
            .expect("the tree computes"),
            StatisticsOutcome::Complete
        );

        let target = forward_statistics_dir(dir.path());
        assert_eq!(files_under(&target), forward_files(&[1, 3]));
        assert_eq!(recorded_iterations(&target), [1, 3]);
    }

    #[test]
    fn no_committed_iteration_writes_only_the_metadata() {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[], &[]);

        assert_eq!(
            write_forward_pass_statistics(
                dir.path(),
                &context(),
                COMPLETED_AT,
                threads(2),
                &|| false
            )
            .expect("the step runs"),
            StatisticsOutcome::Complete
        );

        let target = forward_statistics_dir(dir.path());
        assert_eq!(files_under(&target), ["metadata.json"]);
        assert!(recorded_iterations(&target).is_empty());
    }

    #[test]
    fn the_sources_follow_the_markers_and_the_committed_iterations() {
        let sources = |simulation, forward_passes| StatisticsSources {
            simulation,
            forward_passes,
        };
        let cases = [
            (false, false, None, sources(false, false)),
            (true, false, None, sources(true, false)),
            (false, true, None, sources(false, false)),
            (false, true, Some("[]"), sources(false, false)),
            (false, false, Some("[1]"), sources(false, false)),
            (false, true, Some("[1, 3]"), sources(false, true)),
            (true, true, Some("[2]"), sources(true, true)),
        ];
        for (simulation, training, committed, expected) in cases {
            let dir = TempDir::new().expect("temp dir");
            if simulation {
                fs::create_dir_all(dir.path().join("simulation")).expect("dir");
                fs::write(dir.path().join("simulation/_SUCCESS"), "").expect("marker");
            }
            if training {
                fs::create_dir_all(dir.path().join("training")).expect("dir");
                fs::write(dir.path().join("training/_SUCCESS"), "").expect("marker");
            }
            if let Some(committed) = committed {
                fs::create_dir_all(dir.path().join("training/forward_passes")).expect("dir");
                fs::write(
                    dir.path().join("training/forward_passes/metadata.json"),
                    format!("{{\"committed_iterations\": {committed}}}"),
                )
                .expect("metadata");
            }
            assert_eq!(
                statistics_sources(dir.path()).expect("sources"),
                expected,
                "simulation {simulation}, training {training}, committed {committed:?}"
            );
        }
    }

    #[test]
    fn an_unreadable_forward_metadata_is_an_io_error() {
        let dir = TempDir::new().expect("temp dir");
        fs::create_dir_all(dir.path().join("training/forward_passes/metadata.json")).expect("dir");
        fs::write(dir.path().join("training/_SUCCESS"), "").expect("marker");

        assert!(matches!(
            statistics_sources(dir.path()),
            Err(StatisticsError::Io { .. })
        ));
    }

    /// The forward tree of iterations 1 to 3, written and marked complete.
    fn complete_forward_tree(dir: &Path) -> PathBuf {
        write_forward_tree(dir, &[1, 2, 3], &[1, 2, 3]);
        write_forward(dir);
        let target = forward_statistics_dir(dir);
        fs::write(target.join("_SUCCESS"), "").expect("a marker");
        target
    }

    fn write_forward(dir: &Path) {
        assert_eq!(
            write_forward_pass_statistics(dir, &context(), COMPLETED_AT, threads(2), &|| false)
                .expect("the tree computes"),
            StatisticsOutcome::Complete
        );
    }

    fn commit(dir: &Path, committed: &[u64]) {
        let metadata = ForwardPassExportMetadata {
            iterations: ExportedIterations::Listed {
                values: vec![1, 2, 3],
            },
            committed_iterations: committed.to_vec(),
        };
        write_forward_pass_metadata(dir, &metadata).expect("the export metadata writes");
    }

    fn stored_runs(target: &Path) -> Vec<serde_json::Value> {
        let text = fs::read(target.join("metadata.json")).expect("a metadata file");
        let metadata: serde_json::Value = serde_json::from_slice(&text).expect("a JSON record");
        metadata["runs"].as_array().expect("a runs array").clone()
    }

    fn edit_metadata(target: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
        let path = target.join("metadata.json");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).expect("a metadata file")).expect("JSON");
        edit(&mut metadata);
        fs::write(
            &path,
            serde_json::to_vec_pretty(&metadata).expect("serializes"),
        )
        .expect("writes");
    }

    #[test]
    fn a_prune_keeps_the_runs_of_the_retained_iterations() {
        let dir = TempDir::new().expect("temp dir");
        let target = complete_forward_tree(dir.path());
        let runs = stored_runs(&target);
        let partitions: Vec<(String, Vec<u8>)> = files_under(&target)
            .into_iter()
            .filter(|f| !f.contains("iteration=0002") && f != "metadata.json" && f != "_SUCCESS")
            .map(|f| {
                let bytes = fs::read(target.join(&f)).expect("a table");
                (f, bytes)
            })
            .collect();

        prune_forward_pass_statistics(dir.path(), &[1, 3]).expect("the prune runs");

        assert!(!target.join("_SUCCESS").exists());
        assert_eq!(stored_runs(&target), [runs[0].clone(), runs[2].clone()]);
        assert_eq!(files_under(&target), forward_files(&[1, 3]));
        for table in ["hydros", "summary", "by_bus/thermals"] {
            assert!(
                !target.join(table).join("iteration=0002").exists(),
                "{table}"
            );
        }
        for (file, bytes) in partitions {
            assert_eq!(
                fs::read(target.join(&file)).expect("a table"),
                bytes,
                "{file}"
            );
        }
    }

    type Damage = (&'static str, fn(&Path));

    #[test]
    fn a_prune_removes_a_tree_that_is_incomplete_or_of_another_build() {
        let damages: [Damage; 5] = [
            ("no marker", |target| {
                fs::remove_file(target.join("_SUCCESS")).expect("removes");
            }),
            ("another software version", |target| {
                edit_metadata(target, |m| m["software_version"] = "0.0.0".into());
            }),
            ("another format version", |target| {
                edit_metadata(target, |m| m["format_version"] = 0.into());
            }),
            ("an unparsable record", |target| {
                fs::write(target.join("metadata.json"), "{").expect("writes");
            }),
            ("nothing retained", |_| {}),
        ];
        for (damage, apply) in damages {
            let dir = TempDir::new().expect("temp dir");
            let target = complete_forward_tree(dir.path());
            apply(&target);
            let retained: &[u64] = if damage == "nothing retained" {
                &[]
            } else {
                &[1]
            };

            prune_forward_pass_statistics(dir.path(), retained).expect("the prune runs");

            assert!(!target.exists(), "{damage}");
        }
        let missing = TempDir::new().expect("temp dir");
        prune_forward_pass_statistics(missing.path(), &[1]).expect("a missing tree is accepted");
    }

    #[test]
    fn a_prune_reports_a_marker_it_cannot_remove() {
        let dir = TempDir::new().expect("temp dir");
        let target = forward_statistics_dir(dir.path());
        fs::create_dir_all(target.join("_SUCCESS")).expect("a marker directory");

        let error =
            prune_forward_pass_statistics(dir.path(), &[1]).expect_err("a directory marker");

        assert!(
            matches!(&error, OutputError::IoError { path, .. } if path.ends_with("statistics/_SUCCESS")),
            "{error:?}"
        );
    }

    #[test]
    fn a_forward_writer_keeps_the_partitions_of_the_runs_a_pruned_tree_lists() {
        let dir = TempDir::new().expect("temp dir");
        let target = complete_forward_tree(dir.path());
        prune_forward_pass_statistics(dir.path(), &[1, 2]).expect("the prune runs");
        let reused = target.join("hydros/iteration=0001/data.parquet");
        fs::write(&reused, "kept").expect("writes");

        write_forward(dir.path());

        assert_eq!(fs::read(&reused).expect("a table"), b"kept");
        assert_eq!(recorded_iterations(&target), [1, 2, 3]);
    }

    #[test]
    fn a_resumed_forward_tree_has_the_bytes_of_a_full_recompute() {
        for (retained, committed) in [(&[1][..], &[1, 3][..]), (&[1, 2][..], &[2, 3][..])] {
            let resumed = TempDir::new().expect("temp dir");
            complete_forward_tree(resumed.path());
            prune_forward_pass_statistics(resumed.path(), retained).expect("the prune runs");
            commit(resumed.path(), committed);
            write_forward(resumed.path());

            let fresh = TempDir::new().expect("temp dir");
            write_forward_tree(fresh.path(), &[1, 2, 3], &[1, 2, 3]);
            commit(fresh.path(), committed);
            write_forward(fresh.path());

            let (resumed, fresh) = (
                forward_statistics_dir(resumed.path()),
                forward_statistics_dir(fresh.path()),
            );
            let files = files_under(&resumed);
            assert_eq!(
                files,
                files_under(&fresh),
                "{retained:?} then {committed:?}"
            );
            for file in files {
                assert_eq!(
                    fs::read(resumed.join(&file)).expect("a readable file"),
                    fs::read(fresh.join(&file)).expect("a readable file"),
                    "{file} for {retained:?} then {committed:?}"
                );
            }
        }
    }

    #[test]
    fn a_forward_writer_recomputes_a_tree_of_another_build() {
        let dir = TempDir::new().expect("temp dir");
        let target = complete_forward_tree(dir.path());
        let table = target.join("hydros/iteration=0001/data.parquet");
        fs::write(&table, "kept").expect("writes");
        edit_metadata(&target, |m| m["software_version"] = "0.0.0".into());

        write_forward(dir.path());

        assert_ne!(fs::read(&table).expect("a table"), b"kept");
        assert_eq!(recorded_iterations(&target), [1, 2, 3]);
    }
}
