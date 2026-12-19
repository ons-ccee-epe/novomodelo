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
mod table_writer;
mod tile;

use std::fs;
use std::io::ErrorKind;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

pub use context::StatisticsContext;
use engine::{TableKind, TableResult, compute_tree};
pub use error::{StatisticsError, StatisticsErrorClass};
pub(crate) use families::{
    AggregatedTable, FamilyStatistics, RawLayout, STATISTICS_FAMILIES, StatisticsTree,
};
use metadata::{
    ExclusionRecord, RunRecord, TableRecord, run_record, statistics_metadata,
    write_statistics_metadata,
};
pub(crate) use rules::{BlockRule, ColumnRule, EntityRule};
pub use scenarios::StatisticsWarning;
use scenarios::{RawTree, resolve_scenario_set};
use table_writer::{statistics_table_file, write_table};
use tile::TileWidth;

use super::atomic::ensure_parent_dir;
use super::error::OutputError;
use super::forward_pass_writer::read_committed_iterations;
use super::results_writer::remove_success_marker;
use super::schemas::{aggregated_statistics_schema, with_statistic_identity};

/// What a statistics run reports besides the files it writes.
#[derive(Debug, Clone, PartialEq)]
pub struct StatisticsReport {
    /// Conditions of the raw tree that did not stop the run.
    pub warnings: Vec<StatisticsWarning>,
}

/// Writes `simulation/statistics/` under `output_dir`, replacing any earlier tree,
/// and leaves `_SUCCESS` to the caller. `source_completed_at` is the simulation's
/// own `completed_at`. Each family's tables are written as soon as the family is
/// computed, and `metadata.json` last, so a failed run leaves neither it nor a marker.
///
/// # Errors
///
/// Any [`StatisticsError`] of the raw tree or of a write, and
/// [`StatisticsError::Io`] when the earlier tree cannot be removed.
pub fn write_simulation_statistics(
    output_dir: &Path,
    context: &StatisticsContext,
    source_completed_at: &str,
    threads: NonZeroUsize,
) -> Result<StatisticsReport, StatisticsError> {
    let statistics_dir = output_dir.join("simulation").join("statistics");
    remove_statistics_tree(&statistics_dir)?;

    let (set, warnings) = resolve_scenario_set(output_dir, RawTree::Simulation)?;
    let mut records = Vec::new();
    compute_tree(
        output_dir,
        RawTree::Simulation,
        context,
        &set,
        threads,
        TileWidth::FromBound,
        &mut |table| {
            records.push(write_statistics_table(output_dir, None, &table)?);
            Ok(())
        },
    )?;
    let run = run_record(&set, None, records);
    write_run_metadata(&statistics_dir, source_completed_at, vec![run])?;
    Ok(StatisticsReport { warnings })
}

/// Writes `training/forward_passes/statistics/` under `output_dir`, replacing any
/// earlier tree, for each iteration in `committed_iterations` of the forward export's
/// `metadata.json`, and leaves `_SUCCESS` to the caller. An iteration on disk that
/// is not committed is ignored. `source_completed_at` is the training's own
/// `completed_at`. Each family's tables are written as soon as the family is
/// computed, and `metadata.json` last, so a failed run leaves neither it nor a marker.
///
/// # Errors
///
/// Any [`StatisticsError`] of a raw tree or of a write, and [`StatisticsError::Io`]
/// when the earlier tree cannot be removed or the export's `metadata.json` cannot be read.
pub fn write_forward_pass_statistics(
    output_dir: &Path,
    context: &StatisticsContext,
    source_completed_at: &str,
    threads: NonZeroUsize,
) -> Result<StatisticsReport, StatisticsError> {
    let statistics_dir = output_dir
        .join("training")
        .join("forward_passes")
        .join("statistics");
    remove_statistics_tree(&statistics_dir)?;

    let committed = read_committed_iterations(output_dir).map_err(|error| match error {
        OutputError::IoError { path, source } => StatisticsError::Io { path, source },
        other => StatisticsError::Write(other),
    })?;
    let mut warnings = Vec::new();
    let mut runs = Vec::with_capacity(committed.len());
    for iteration in committed {
        let tree = RawTree::ForwardIteration(iteration);
        let (set, iteration_warnings) = resolve_scenario_set(output_dir, tree)?;
        warnings.extend(iteration_warnings);
        let mut records = Vec::new();
        compute_tree(
            output_dir,
            tree,
            context,
            &set,
            threads,
            TileWidth::FromBound,
            &mut |table| {
                records.push(write_statistics_table(output_dir, Some(iteration), &table)?);
                Ok(())
            },
        )?;
        runs.push(run_record(&set, Some(iteration), records));
    }
    write_run_metadata(&statistics_dir, source_completed_at, runs)?;
    Ok(StatisticsReport { warnings })
}

fn remove_statistics_tree(statistics_dir: &Path) -> Result<(), StatisticsError> {
    remove_success_marker(statistics_dir)?;
    match fs::remove_dir_all(statistics_dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(StatisticsError::Io {
            path: statistics_dir.to_owned(),
            source,
        }),
    }
}

fn write_run_metadata(
    statistics_dir: &Path,
    source_completed_at: &str,
    runs: Vec<RunRecord>,
) -> Result<(), StatisticsError> {
    ensure_parent_dir(&statistics_dir.join("metadata.json"))?;
    write_statistics_metadata(
        statistics_dir,
        &statistics_metadata(source_completed_at, runs),
    )
}

fn write_statistics_table(
    output_dir: &Path,
    iteration: Option<u64>,
    table: &TableResult,
) -> Result<TableRecord, StatisticsError> {
    let tree = if iteration.is_some() {
        StatisticsTree::ForwardPasses
    } else {
        StatisticsTree::Simulation
    };
    let family = table.family;
    let relative =
        statistics_table_file(Path::new(""), tree, table.kind, family.subpath, iteration);
    let schema = match table.kind {
        TableKind::Entity | TableKind::Summary => with_statistic_identity(family, tree),
        TableKind::ByBus => aggregated_statistics_schema(family, AggregatedTable::ByBus, tree),
        TableKind::System => aggregated_statistics_schema(family, AggregatedTable::System, tree),
    };
    let rows = write_table(
        &output_dir.join(&relative),
        Arc::new(schema),
        table,
        iteration,
    )?;
    let keys = match table.kind {
        TableKind::Entity | TableKind::Summary => family.keys.to_vec(),
        TableKind::ByBus => vec!["stage_id", "block_id", "bus_id"],
        TableKind::System => vec!["stage_id", "block_id"],
    };
    Ok(TableRecord {
        path: relative
            .iter()
            .map(|part| part.to_string_lossy())
            .collect::<Vec<_>>()
            .join("/"),
        family: family.subpath,
        keys,
        excluded_columns: family
            .excluded
            .iter()
            .map(|&(name, reason)| ExclusionRecord {
                name,
                reason: reason.token(),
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
    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Array, Int32Array, new_null_array};
    use arrow::compute::cast;
    use arrow::datatypes::DataType;
    use arrow::record_batch::RecordBatch;
    use novomodelo_core::{Block, EntityId, Stage, SystemBuilder};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::TempDir;

    use super::{
        STATISTICS_FAMILIES, StatisticsContext, StatisticsError, write_forward_pass_statistics,
        write_simulation_statistics,
    };
    use crate::output::forward_pass_writer::{
        ExportedIterations, ForwardPassExportMetadata, write_forward_pass_metadata,
    };
    use crate::test_support::output::simulation::{make_hydro, make_stage};
    use crate::test_support::raw_tree::{RawTreeBuilder, SyntheticTree};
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

    fn family_batch(
        subpath: &str,
        entity_key: &str,
        entities: &[i32],
        scenario: i32,
        nan_in: Option<&str>,
    ) -> RecordBatch {
        let rows: Vec<(i32, Option<i32>, i32)> = (0..2)
            .flat_map(|stage| {
                entities.iter().flat_map(move |&entity| {
                    [None, Some(0), Some(1), Some(2)]
                        .into_iter()
                        .map(move |block| (stage, block, entity))
                })
            })
            .collect();
        let family = STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered");
        let schema = Arc::new((family.schema)());
        let keys: [(&str, ArrayRef); 3] = [
            (
                "stage_id",
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
            ),
            (
                "block_id",
                Arc::new(rows.iter().map(|r| r.1).collect::<Int32Array>()),
            ),
            (
                entity_key,
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
            ),
        ];
        let columns = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(column, field)| {
                if let Some((_, key)) = keys.iter().find(|(name, _)| name == field.name()) {
                    return Arc::clone(key);
                }
                match field.data_type() {
                    DataType::Float64 => Arc::new(
                        (0..rows.len())
                            .map(|row| {
                                let value = f64::from(scenario) * 3.5
                                    + f64::from(
                                        u32::try_from(row + column).expect("a small index"),
                                    );
                                Some(if nan_in == Some(field.name().as_str()) && row == 0 {
                                    f64::NAN
                                } else {
                                    value
                                })
                            })
                            .collect::<Float64Array>(),
                    ) as ArrayRef,
                    other if !field.is_nullable() => {
                        cast(&Int32Array::from(vec![0; rows.len()]), other)
                            .expect("a zero casts to every non-nullable column type")
                    }
                    other => new_null_array(other, rows.len()),
                }
            })
            .collect();
        RecordBatch::try_new(schema, columns).expect("the columns match the registry schema")
    }

    fn write_families(builder: &RawTreeBuilder, scenarios: Range<i32>, nan_scenario: Option<i32>) {
        for (subpath, entity_key, entities) in FAMILIES {
            for scenario in scenarios.clone() {
                let nan_in = (subpath == "hydros" && nan_scenario == Some(scenario))
                    .then_some("generation_mw");
                builder.write_family(
                    subpath,
                    scenario,
                    &family_batch(subpath, entity_key, entities, scenario, nan_in),
                );
            }
        }
    }

    /// Scenarios 0 to 2; `nan_scenario` holds a NaN in its first `hydros` row.
    fn write_raw_tree(dir: &Path, nan_scenario: Option<i32>) {
        let builder = RawTreeBuilder::new(dir, SyntheticTree::Simulation);
        builder.write_summary(&[(0, None, 10.0), (1, None, 12.5), (2, None, 11.0)]);
        write_families(&builder, 0..3, nan_scenario);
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

        write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(2))
            .expect("the tree computes");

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

        write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(2))
            .expect("the tree computes");

        let files = files_under(&stale);
        assert!(
            !files
                .iter()
                .any(|f| f == "_SUCCESS" || f == "contracts.parquet")
        );
        assert!(files.iter().any(|f| f == "metadata.json"));
    }

    #[test]
    fn the_tree_bytes_do_not_depend_on_the_thread_count() {
        let trees: Vec<TempDir> = [1, 8]
            .into_iter()
            .map(|workers| {
                let dir = TempDir::new().expect("temp dir");
                write_raw_tree(dir.path(), None);
                write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(workers))
                    .expect("the tree computes");
                dir
            })
            .collect();

        let (one, many) = (
            statistics_dir(trees[0].path()),
            statistics_dir(trees[1].path()),
        );
        let files = files_under(&one);
        assert_eq!(files, files_under(&many));
        for file in files {
            assert_eq!(
                fs::read(one.join(&file)).expect("a readable file"),
                fs::read(many.join(&file)).expect("a readable file"),
                "{file}"
            );
        }
    }

    #[test]
    fn a_failed_step_leaves_no_metadata_and_no_marker() {
        let dir = TempDir::new().expect("temp dir");
        write_raw_tree(dir.path(), Some(1));
        let target = statistics_dir(dir.path());
        fs::create_dir_all(&target).expect("the statistics dir");
        fs::write(target.join("_SUCCESS"), "").expect("a marker");

        let error = write_simulation_statistics(dir.path(), &context(), COMPLETED_AT, threads(2))
            .expect_err("a NaN stops the step");

        assert!(matches!(error, StatisticsError::NonFiniteValue { .. }));
        let files = files_under(&target);
        for absent in [
            "hydros.parquet",
            "system/hydros.parquet",
            "metadata.json",
            "_SUCCESS",
        ] {
            assert!(!files.iter().any(|f| f == absent), "{absent} in {files:?}");
        }
    }

    #[test]
    fn each_committed_iteration_gets_its_partition() {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[1, 3], &[1, 3]);

        write_forward_pass_statistics(dir.path(), &context(), COMPLETED_AT, threads(2))
            .expect("the tree computes");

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

        write_forward_pass_statistics(dir.path(), &context(), COMPLETED_AT, threads(2))
            .expect("the tree computes");

        let target = forward_statistics_dir(dir.path());
        assert_eq!(files_under(&target), forward_files(&[1, 3]));
        assert_eq!(recorded_iterations(&target), [1, 3]);
    }

    #[test]
    fn no_committed_iteration_writes_only_the_metadata() {
        let dir = TempDir::new().expect("temp dir");
        write_forward_tree(dir.path(), &[], &[]);

        write_forward_pass_statistics(dir.path(), &context(), COMPLETED_AT, threads(2))
            .expect("the step runs");

        let target = forward_statistics_dir(dir.path());
        assert_eq!(files_under(&target), ["metadata.json"]);
        assert!(recorded_iterations(&target).is_empty());
    }
}
