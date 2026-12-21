//! Parquet sink for recorded training forward passes.
//!
//! [`ForwardPassFamilySink`] writes one file per non-empty entity family per
//! pass at
//! `training/forward_passes/<family>/iteration=NNNN/forward_pass=NNNN/data.parquet`;
//! [`write_forward_pass_paths`] and [`write_forward_pass_summary`] write the two
//! per-iteration tables at `training/forward_passes/{paths,summary}/iteration=NNNN/data.parquet`;
//! [`write_forward_pass_metadata`] writes `training/forward_passes/metadata.json`;
//! [`scan_forward_pass_iterations`] and [`remove_forward_pass_iteration`] find
//! and delete exported iterations.

use std::collections::BTreeSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Builder, Int32Array, Int32Builder};
use arrow::record_batch::RecordBatch;
use novomodelo_core::System;
use serde::{Deserialize, Serialize};

use super::atomic::{ensure_parent_dir, write_batch_atomic, write_json_atomic};
use super::error::OutputError;
use super::schemas::{
    forward_pass_paths_schema, forward_pass_summary_schema, with_forward_pass_identity,
};
use super::simulation_writer::{
    ScenarioWritePayload, SimulationBatchCore, remove_dir_if_empty, simulation_family_subpaths,
};
use super::statistics::{
    FamilyStatistics, STATISTICS_FAMILIES, StatisticsTree, TableKind, statistics_table_file,
};

/// Writes each recorded forward pass as one Parquet file per entity family,
/// with the simulation family schema whose `scenario_id` column is replaced by
/// the `(iteration, forward_pass)` identity.
pub struct ForwardPassFamilySink {
    output_dir: PathBuf,
    core: SimulationBatchCore,
}

impl ForwardPassFamilySink {
    /// Create a sink rooted at `output_dir`; no directory is created until a
    /// family file is written.
    #[must_use]
    pub fn new(output_dir: &Path, system: &System) -> Self {
        Self {
            output_dir: output_dir.to_path_buf(),
            core: SimulationBatchCore::new(system),
        }
    }

    /// Write one pass: a file for every family whose batch is non-empty for
    /// `payload`, and nothing for the others.
    ///
    /// # Errors
    ///
    /// - [`OutputError::SerializationError`] if `iteration` or `forward_pass`
    ///   exceeds `i32::MAX` (nothing is written), or a batch cannot be built.
    /// - [`OutputError::IoError`] if a directory or file cannot be written.
    ///
    /// The first error stops the call.
    pub fn write_pass(
        &self,
        iteration: u64,
        forward_pass: u32,
        payload: &ScenarioWritePayload,
    ) -> Result<(), OutputError> {
        let iteration_id = int32_value(FORWARD_PASSES_ENTITY, "iteration", iteration)?;
        let forward_pass_id = int32_value(FORWARD_PASSES_ENTITY, "forward_pass", forward_pass)?;

        self.core
            .for_each_family_batch(payload, forward_pass_id, |subpath, batch| {
                let projected = project(iteration_id, forward_pass_id, batch)?;
                let path =
                    forward_pass_family_file(&self.output_dir, subpath, iteration, forward_pass);
                write_batch_atomic(&path, &projected)
            })
    }
}

/// One row of the per-iteration path table: the node a pass visited at a stage.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardPassPathRow {
    /// Global forward-pass index.
    pub forward_pass: u32,
    /// Stage the node belongs to.
    pub stage_id: u32,
    /// Node visited at `stage_id`.
    pub node_id: i32,
    /// Inflow draw index; `None` when the class is not sampled.
    pub inflow_draw_id: Option<u32>,
    /// Load draw index; `None` when the class is not sampled.
    pub load_draw_id: Option<u32>,
    /// NCS draw index; `None` when the class is not sampled.
    pub ncs_draw_id: Option<u32>,
}

/// One row of the per-iteration summary table.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardPassSummaryRow {
    /// Global forward-pass index.
    pub forward_pass: u32,
    /// Path probability under enumeration; `None` when sampled.
    pub probability: Option<f64>,
    /// The pass cost exactly as it entered the upper-bound estimate.
    pub discounted_immediate_cost: f64,
}

/// The resolved iteration selection the export records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum ExportedIterations {
    /// Exactly the listed iterations.
    Listed {
        /// Selected iteration indices.
        values: Vec<u64>,
    },
    /// Every iteration is recorded and only the newest `count` committed ones stay.
    Rolling {
        /// Number of newest committed iterations kept.
        count: u64,
    },
}

impl ExportedIterations {
    /// Whether the passes of `iteration` are recorded.
    #[must_use]
    pub fn records(&self, iteration: u64) -> bool {
        match self {
            Self::Rolling { .. } => true,
            Self::Listed { values } => values.contains(&iteration),
        }
    }

    /// Whether a committed `iteration` stays exported once the iterations up to
    /// `committed_through` are committed.
    #[must_use]
    pub fn retains(&self, iteration: u64, committed_through: u64) -> bool {
        match self {
            Self::Listed { .. } => self.records(iteration),
            Self::Rolling { count } => iteration.saturating_add(*count) > committed_through,
        }
    }
}

/// Content of `training/forward_passes/metadata.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ForwardPassExportMetadata {
    /// The resolved iteration selection.
    pub iterations: ExportedIterations,
    /// Iterations whose partitions are committed, ascending.
    pub committed_iterations: Vec<u64>,
}

/// Entity label of the export's per-pass family files and of its iteration-level errors.
pub const FORWARD_PASSES_ENTITY: &str = "forward_passes";
const PATHS_ENTITY: &str = "forward_passes/paths";
const SUMMARY_ENTITY: &str = "forward_passes/summary";
const METADATA_ENTITY: &str = "forward_passes/metadata";

/// Write `training/forward_passes/paths/iteration=NNNN/data.parquet` from the
/// rows of one iteration, sorted in place by `(forward_pass, stage_id)` so the
/// file is independent of the order the rows were gathered in.
///
/// # Errors
///
/// - [`OutputError::SerializationError`] if `iteration` or any row value
///   exceeds `i32::MAX` (nothing is written), or the batch cannot be built.
/// - [`OutputError::IoError`] if the directory or file cannot be written.
pub fn write_forward_pass_paths(
    output_dir: &Path,
    iteration: u64,
    rows: &mut [ForwardPassPathRow],
) -> Result<(), OutputError> {
    let iteration_id = int32_value(PATHS_ENTITY, "iteration", iteration)?;
    rows.sort_by_key(|row| (row.forward_pass, row.stage_id));

    let n = rows.len();
    let mut forward_pass = Int32Builder::with_capacity(n);
    let mut stage_id = Int32Builder::with_capacity(n);
    let mut node_id = Int32Builder::with_capacity(n);
    let mut inflow_draw_id = Int32Builder::with_capacity(n);
    let mut load_draw_id = Int32Builder::with_capacity(n);
    let mut ncs_draw_id = Int32Builder::with_capacity(n);
    for row in rows.iter() {
        forward_pass.append_value(int32_value(PATHS_ENTITY, "forward_pass", row.forward_pass)?);
        stage_id.append_value(int32_value(PATHS_ENTITY, "stage_id", row.stage_id)?);
        node_id.append_value(row.node_id);
        inflow_draw_id.append_option(optional_int32_value(
            PATHS_ENTITY,
            "inflow_draw_id",
            row.inflow_draw_id,
        )?);
        load_draw_id.append_option(optional_int32_value(
            PATHS_ENTITY,
            "load_draw_id",
            row.load_draw_id,
        )?);
        ncs_draw_id.append_option(optional_int32_value(
            PATHS_ENTITY,
            "ncs_draw_id",
            row.ncs_draw_id,
        )?);
    }

    let batch = RecordBatch::try_new(
        Arc::new(forward_pass_paths_schema()),
        vec![
            Arc::new(Int32Array::from_value(iteration_id, n)),
            Arc::new(forward_pass.finish()),
            Arc::new(stage_id.finish()),
            Arc::new(node_id.finish()),
            Arc::new(inflow_draw_id.finish()),
            Arc::new(load_draw_id.finish()),
            Arc::new(ncs_draw_id.finish()),
        ],
    )
    .map_err(|e| OutputError::serialization(PATHS_ENTITY, e.to_string()))?;
    write_batch_atomic(
        &iteration_table_path(output_dir, "paths", iteration),
        &batch,
    )
}

/// Write `training/forward_passes/summary/iteration=NNNN/data.parquet` from the
/// rows of one iteration, sorted in place by `forward_pass`.
///
/// # Errors
///
/// - [`OutputError::SerializationError`] if `iteration` or a `forward_pass`
///   exceeds `i32::MAX` (nothing is written), or the batch cannot be built.
/// - [`OutputError::IoError`] if the directory or file cannot be written.
pub fn write_forward_pass_summary(
    output_dir: &Path,
    iteration: u64,
    rows: &mut [ForwardPassSummaryRow],
) -> Result<(), OutputError> {
    let iteration_id = int32_value(SUMMARY_ENTITY, "iteration", iteration)?;
    rows.sort_by_key(|row| row.forward_pass);

    let n = rows.len();
    let mut forward_pass = Int32Builder::with_capacity(n);
    let mut probability = Float64Builder::with_capacity(n);
    let mut discounted_immediate_cost = Float64Builder::with_capacity(n);
    for row in rows.iter() {
        forward_pass.append_value(int32_value(
            SUMMARY_ENTITY,
            "forward_pass",
            row.forward_pass,
        )?);
        probability.append_option(row.probability);
        discounted_immediate_cost.append_value(row.discounted_immediate_cost);
    }

    let batch = RecordBatch::try_new(
        Arc::new(forward_pass_summary_schema()),
        vec![
            Arc::new(Int32Array::from_value(iteration_id, n)),
            Arc::new(forward_pass.finish()),
            Arc::new(probability.finish()),
            Arc::new(discounted_immediate_cost.finish()),
        ],
    )
    .map_err(|e| OutputError::serialization(SUMMARY_ENTITY, e.to_string()))?;
    write_batch_atomic(
        &iteration_table_path(output_dir, "summary", iteration),
        &batch,
    )
}

/// Write `training/forward_passes/metadata.json` atomically, replacing any
/// previous file.
///
/// `metadata.committed_iterations` must be strictly increasing.
///
/// # Errors
///
/// - [`OutputError::SerializationError`] if JSON serialization fails.
/// - [`OutputError::IoError`] if the directory or file cannot be written.
pub fn write_forward_pass_metadata(
    output_dir: &Path,
    metadata: &ForwardPassExportMetadata,
) -> Result<(), OutputError> {
    debug_assert!(
        metadata
            .committed_iterations
            .windows(2)
            .all(|pair| pair[0] < pair[1]),
        "committed_iterations must be strictly increasing"
    );
    let path = metadata_path(output_dir);
    ensure_parent_dir(&path)?;
    write_json_atomic(&path, metadata, METADATA_ENTITY)
}

#[derive(Deserialize)]
struct CommittedIterations {
    committed_iterations: Vec<u64>,
}

/// The `committed_iterations` of `training/forward_passes/metadata.json`, in file order.
///
/// # Errors
///
/// - [`OutputError::IoError`] if the file cannot be read.
/// - [`OutputError::SerializationError`] if it is not a JSON object with a
///   `committed_iterations` list of iteration numbers.
pub(crate) fn read_committed_iterations(output_dir: &Path) -> Result<Vec<u64>, OutputError> {
    let path = metadata_path(output_dir);
    let text = std::fs::read_to_string(&path).map_err(|e| OutputError::io(&path, e))?;
    serde_json::from_str::<CommittedIterations>(&text)
        .map(|metadata| metadata.committed_iterations)
        .map_err(|e| OutputError::serialization(METADATA_ENTITY, e.to_string()))
}

/// The iterations found under `training/forward_passes/`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExportedIterationScan {
    /// Every iteration with an `iteration=<n>` partition in any dataset.
    pub present: BTreeSet<u64>,
    /// Every iteration whose `summary/iteration=<n>/data.parquet` exists; the
    /// summary is the last file an iteration's commit writes.
    pub committed: BTreeSet<u64>,
}

/// Lists the iterations present in, and committed to, the forward-pass export
/// tree. Read-only; an absent tree or dataset yields empty sets, and entries
/// that are not `iteration=<digits>` directories are ignored.
///
/// # Errors
///
/// [`OutputError::IoError`] for the first path that cannot be read, other than
/// a missing one.
pub fn scan_forward_pass_iterations(
    output_dir: &Path,
) -> Result<ExportedIterationScan, OutputError> {
    let mut scan = ExportedIterationScan::default();
    for subpath in dataset_subpaths() {
        let dir = export_root(output_dir).join(&subpath);
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(OutputError::io(&dir, e)),
        };
        for entry in entries {
            let entry = entry.map_err(|e| OutputError::io(&dir, e))?;
            let Some(iteration) = entry.file_name().to_str().and_then(parse_iteration_dir) else {
                continue;
            };
            let path = entry.path();
            if !entry
                .file_type()
                .map_err(|e| OutputError::io(&path, e))?
                .is_dir()
            {
                continue;
            }
            scan.present.insert(iteration);
            if subpath == SUMMARY_DATASET && is_file(&path.join("data.parquet"))? {
                scan.committed.insert(iteration);
            }
        }
    }
    Ok(scan)
}

/// Deletes the `iteration=NNNN` partition of `iteration` from every
/// forward-pass dataset, then each directory the removal leaves empty, up to the
/// forward-pass root.
/// A missing partition is not an error; `metadata.json` and entries outside the
/// partitions are never touched.
///
/// # Errors
///
/// [`OutputError::IoError`] for the first path that cannot be removed, other
/// than a missing one.
pub fn remove_forward_pass_iteration(output_dir: &Path, iteration: u64) -> Result<(), OutputError> {
    let root = export_root(output_dir);
    let partition = format!("iteration={iteration:04}");
    for subpath in dataset_subpaths() {
        let dir = root.join(&subpath).join(&partition);
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(OutputError::io(&dir, e)),
        }
    }
    for subpath in dataset_subpaths() {
        let dataset_dir = root.join(subpath);
        for dir in dataset_dir.ancestors().take_while(|dir| *dir != root) {
            remove_dir_if_empty(dir)?;
        }
    }
    Ok(())
}

const SUMMARY_DATASET: &str = "summary";

fn export_root(output_dir: &Path) -> PathBuf {
    output_dir.join("training").join("forward_passes")
}

fn metadata_path(output_dir: &Path) -> PathBuf {
    export_root(output_dir).join("metadata.json")
}

/// Summary first, so an interrupted removal never leaves an iteration that
/// still looks committed.
fn dataset_subpaths() -> impl Iterator<Item = String> {
    let raw = [SUMMARY_DATASET, "paths"]
        .into_iter()
        .chain(simulation_family_subpaths())
        .map(str::to_owned);
    let statistics = STATISTICS_FAMILIES.iter().flat_map(|family| {
        family
            .table_kinds()
            .into_iter()
            .filter_map(|kind| statistics_dataset_subpath(family, kind))
    });
    raw.chain(statistics)
}

fn statistics_dataset_subpath(family: &FamilyStatistics, kind: TableKind) -> Option<String> {
    let file = statistics_table_file(
        Path::new(""),
        StatisticsTree::ForwardPasses,
        kind,
        family.subpath,
        Some(0),
    );
    let dataset_dir = file.parent()?.parent()?;
    let relative = dataset_dir.strip_prefix(export_root(Path::new(""))).ok()?;
    let parts = relative
        .iter()
        .map(|part| part.to_str())
        .collect::<Option<Vec<_>>>()?;
    Some(parts.join("/"))
}

fn parse_iteration_dir(name: &str) -> Option<u64> {
    let digits = name.strip_prefix("iteration=")?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn is_file(path: &Path) -> Result<bool, OutputError> {
    match std::fs::metadata(path) {
        Ok(metadata) => Ok(metadata.is_file()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(OutputError::io(path, e)),
    }
}

pub(crate) fn forward_pass_family_file(
    output_dir: &Path,
    subpath: &str,
    iteration: u64,
    forward_pass: u32,
) -> PathBuf {
    export_root(output_dir)
        .join(subpath)
        .join(format!("iteration={iteration:04}"))
        .join(format!("forward_pass={forward_pass:04}"))
        .join("data.parquet")
}

pub(crate) fn iteration_table_path(output_dir: &Path, table: &str, iteration: u64) -> PathBuf {
    export_root(output_dir)
        .join(table)
        .join(format!("iteration={iteration:04}"))
        .join("data.parquet")
}

fn optional_int32_value(
    entity: &str,
    column: &str,
    value: Option<u32>,
) -> Result<Option<i32>, OutputError> {
    value
        .map(|value| int32_value(entity, column, value))
        .transpose()
}

fn int32_value(entity: &str, column: &str, value: impl Into<u64>) -> Result<i32, OutputError> {
    let value = value.into();
    i32::try_from(value).map_err(|_| {
        OutputError::serialization(
            entity,
            format!(
                "{column} {value} exceeds the Int32 column maximum {}",
                i32::MAX
            ),
        )
    })
}

pub(crate) fn project(
    iteration: i32,
    forward_pass: i32,
    batch: &RecordBatch,
) -> Result<RecordBatch, OutputError> {
    let schema = with_forward_pass_identity(batch.schema().as_ref());
    let rows = batch.num_rows();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(batch.num_columns() + 1);
    columns.push(Arc::new(Int32Array::from_value(iteration, rows)));
    columns.push(Arc::new(Int32Array::from_value(forward_pass, rows)));
    columns.extend(batch.columns()[1..].iter().cloned());
    RecordBatch::try_new(Arc::new(schema), columns)
        .map_err(|e| OutputError::serialization(FORWARD_PASSES_ENTITY, e.to_string()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::output::file_registry::FileLayout;
    use crate::output::file_registry::OUTPUT_FILES;
    use crate::output::schemas::schema_entry;
    use crate::output::simulation_writer::SimulationParquetWriter;
    use crate::test_support::output::read_first_batch;
    use crate::test_support::output::simulation::{make_scenario_payload, make_test_system};
    use arrow::array::Array;
    use arrow::datatypes::Schema;

    const _: fn() = || {
        fn assert<T: Send + Sync>() {}
        assert::<ForwardPassFamilySink>();
    };

    const WRITTEN_FAMILIES: [&str; 2] = ["costs", "hydros"];

    fn pass_file(root: &Path, subpath: &str) -> PathBuf {
        root.join("training/forward_passes")
            .join(subpath)
            .join("iteration=0003/forward_pass=0012/data.parquet")
    }

    fn registry_schema(path: &str) -> Schema {
        let row = OUTPUT_FILES
            .iter()
            .find(|row| row.path == path)
            .unwrap_or_else(|| panic!("{path}: no OUTPUT_FILES row"));
        let schema = schema_entry(row.schema)
            .unwrap_or_else(|| panic!("{path}: schema {:?} not registered", row.schema));
        (schema.schema_fn)()
    }

    fn write_fixture_pass(root: &Path) {
        let sink = ForwardPassFamilySink::new(root, &make_test_system());
        sink.write_pass(3, 12, &make_scenario_payload(0, 2))
            .expect("write_pass must succeed");
    }

    #[test]
    fn write_pass_places_each_family_under_its_hive_path() {
        let tmp = tempfile::tempdir().unwrap();
        write_fixture_pass(tmp.path());

        for subpath in WRITTEN_FAMILIES {
            let path = pass_file(tmp.path(), subpath);
            assert!(path.exists(), "{} must exist", path.display());
            let batch = read_first_batch(&path);
            let expected = registry_schema(&format!("training/forward_passes/{subpath}"));
            assert_eq!(
                batch.schema().as_ref(),
                &expected,
                "{subpath}: file schema must equal the registry schema"
            );
        }
    }

    #[test]
    fn family_columns_match_the_simulation_bit_for_bit() {
        let tmp = tempfile::tempdir().unwrap();
        let system = make_test_system();
        let mut simulation = SimulationParquetWriter::new(tmp.path(), &system).unwrap();
        simulation
            .write_scenario(make_scenario_payload(0, 2))
            .unwrap();
        write_fixture_pass(tmp.path());

        let mut compared = 0;
        for subpath in simulation_family_subpaths() {
            let export_path = pass_file(tmp.path(), subpath);
            let simulation_path = tmp
                .path()
                .join("simulation")
                .join(subpath)
                .join("scenario_id=0000/data.parquet");
            assert_eq!(
                export_path.exists(),
                simulation_path.exists(),
                "{subpath}: the export and the simulation must write the same families"
            );
            if !export_path.exists() {
                continue;
            }
            let export = read_first_batch(&export_path);
            let simulated = read_first_batch(&simulation_path);
            assert_eq!(
                export.columns()[2..],
                simulated.columns()[1..],
                "{subpath}: family columns must match the simulation"
            );
            for (index, expected) in [(0, 3), (1, 12)] {
                let identity = export
                    .column(index)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("identity columns are Int32");
                assert_eq!(identity.null_count(), 0, "{subpath}: column {index} nulls");
                assert!(
                    identity.values().iter().all(|value| *value == expected),
                    "{subpath}: column {index} must hold only {expected}"
                );
            }
            compared += 1;
        }
        assert_eq!(compared, WRITTEN_FAMILIES.len());
    }

    #[test]
    fn empty_family_writes_no_partition() {
        let tmp = tempfile::tempdir().unwrap();
        write_fixture_pass(tmp.path());

        let root = tmp.path().join("training/forward_passes");
        let mut empty = 0;
        for subpath in simulation_family_subpaths() {
            if WRITTEN_FAMILIES.contains(&subpath) {
                continue;
            }
            assert!(
                !root.join(subpath).exists(),
                "{subpath}: an empty family must create no directory"
            );
            empty += 1;
        }
        assert!(
            empty > 0,
            "the fixture must leave at least one family empty"
        );
    }

    fn path_row(forward_pass: u32, stage_id: u32, draws: [Option<u32>; 3]) -> ForwardPassPathRow {
        ForwardPassPathRow {
            forward_pass,
            stage_id,
            node_id: i32::try_from(10 * forward_pass + stage_id).unwrap(),
            inflow_draw_id: draws[0],
            load_draw_id: draws[1],
            ncs_draw_id: draws[2],
        }
    }

    fn int32_column(batch: &RecordBatch, name: &str) -> Vec<Option<i32>> {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap_or_else(|| panic!("{name} must be Int32"))
            .iter()
            .collect()
    }

    fn float64_column(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap_or_else(|| panic!("{name} must be Float64"))
            .iter()
            .collect()
    }

    #[test]
    fn paths_table_is_sorted_and_nullable_where_declared() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rows = vec![
            path_row(1, 0, [Some(4), None, Some(7)]),
            path_row(0, 1, [None, Some(2), None]),
            path_row(1, 1, [Some(5), Some(3), None]),
            path_row(0, 0, [Some(0), None, Some(1)]),
        ];
        let mut expected = rows.clone();
        expected.sort_by_key(|row| (row.forward_pass, row.stage_id));

        write_forward_pass_paths(tmp.path(), 2, &mut rows).unwrap();

        let path = tmp
            .path()
            .join("training/forward_passes/paths/iteration=0002/data.parquet");
        assert!(path.exists(), "{} must exist", path.display());
        let batch = read_first_batch(&path);
        assert_eq!(
            batch.schema().as_ref(),
            &registry_schema("training/forward_passes/paths")
        );
        assert_eq!(int32_column(&batch, "iteration"), vec![Some(2); 4]);
        let to_i32 = |value: u32| Some(i32::try_from(value).unwrap());
        assert_eq!(
            int32_column(&batch, "forward_pass"),
            expected
                .iter()
                .map(|r| to_i32(r.forward_pass))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            int32_column(&batch, "stage_id"),
            expected
                .iter()
                .map(|r| to_i32(r.stage_id))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            int32_column(&batch, "node_id"),
            expected.iter().map(|r| Some(r.node_id)).collect::<Vec<_>>()
        );
        let draw_columns = |draw: fn(&ForwardPassPathRow) -> Option<u32>| {
            expected
                .iter()
                .map(|r| draw(r).map(|v| i32::try_from(v).unwrap()))
                .collect::<Vec<_>>()
        };
        for (name, column) in [
            ("inflow_draw_id", draw_columns(|r| r.inflow_draw_id)),
            ("load_draw_id", draw_columns(|r| r.load_draw_id)),
            ("ncs_draw_id", draw_columns(|r| r.ncs_draw_id)),
        ] {
            assert_eq!(
                int32_column(&batch, name),
                column,
                "{name}: NULL exactly where the draw was None"
            );
        }
    }

    #[test]
    fn summary_table_keeps_cost_bits_and_null_probability() {
        let tmp = tempfile::tempdir().unwrap();
        let costs = [0.1 + 0.2, f64::MIN_POSITIVE, 1.234_567_890_123_456_7e12];
        let mut rows = vec![
            ForwardPassSummaryRow {
                forward_pass: 2,
                probability: None,
                discounted_immediate_cost: costs[2],
            },
            ForwardPassSummaryRow {
                forward_pass: 0,
                probability: Some(0.25),
                discounted_immediate_cost: costs[0],
            },
            ForwardPassSummaryRow {
                forward_pass: 1,
                probability: None,
                discounted_immediate_cost: costs[1],
            },
        ];

        write_forward_pass_summary(tmp.path(), 7, &mut rows).unwrap();

        let path = tmp
            .path()
            .join("training/forward_passes/summary/iteration=0007/data.parquet");
        let batch = read_first_batch(&path);
        assert_eq!(
            batch.schema().as_ref(),
            &registry_schema("training/forward_passes/summary")
        );
        assert_eq!(int32_column(&batch, "iteration"), vec![Some(7); 3]);
        assert_eq!(
            int32_column(&batch, "forward_pass"),
            vec![Some(0), Some(1), Some(2)]
        );
        assert_eq!(
            float64_column(&batch, "probability"),
            vec![Some(0.25), None, None]
        );
        let written: Vec<u64> = float64_column(&batch, "discounted_immediate_cost")
            .into_iter()
            .map(|cost| cost.expect("cost is non-null").to_bits())
            .collect();
        assert_eq!(written, costs.map(f64::to_bits).to_vec());
    }

    #[test]
    fn paths_row_above_i32_max_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let mut rows = vec![ForwardPassPathRow {
            forward_pass: 0,
            stage_id: u32::MAX,
            node_id: 0,
            inflow_draw_id: None,
            load_draw_id: None,
            ncs_draw_id: None,
        }];

        let err = write_forward_pass_paths(tmp.path(), 1, &mut rows)
            .expect_err("a stage_id above i32::MAX must be refused");
        assert!(
            matches!(err, OutputError::SerializationError { .. }),
            "expected SerializationError, got {err:?}"
        );
        assert!(
            err.to_string().contains(&u32::MAX.to_string()),
            "the error must name the value: {err}"
        );
        assert!(
            !tmp.path().join("training").exists(),
            "a refused table must write nothing"
        );
    }

    #[test]
    fn identity_above_i32_max_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let sink = ForwardPassFamilySink::new(tmp.path(), &make_test_system());
        let payload = make_scenario_payload(0, 2);

        for (iteration, forward_pass) in [(3, u32::MAX), (u64::from(u32::MAX), 12)] {
            let err = sink
                .write_pass(iteration, forward_pass, &payload)
                .expect_err("an identity above i32::MAX must be refused");
            assert!(
                matches!(err, OutputError::SerializationError { .. }),
                "expected SerializationError, got {err:?}"
            );
            assert!(
                err.to_string().contains(&u32::MAX.to_string()),
                "the error must name the value: {err}"
            );
        }
        assert!(
            !tmp.path().join("training").exists(),
            "a refused pass must write nothing"
        );
    }

    fn metadata_value(root: &Path) -> serde_json::Value {
        let text =
            std::fs::read_to_string(root.join("training/forward_passes/metadata.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    #[test]
    fn metadata_file_has_exactly_selection_and_committed_list() {
        let tmp = tempfile::tempdir().unwrap();
        let metadata = ForwardPassExportMetadata {
            iterations: ExportedIterations::Listed { values: vec![2, 5] },
            committed_iterations: vec![2],
        };
        write_forward_pass_metadata(tmp.path(), &metadata).unwrap();

        assert_eq!(
            metadata_value(tmp.path()),
            serde_json::json!({
                "iterations": {"method": "listed", "values": [2, 5]},
                "committed_iterations": [2],
            })
        );
    }

    #[test]
    fn committed_iterations_are_read_back_from_the_metadata_file() {
        let tmp = tempfile::tempdir().unwrap();
        let metadata = ForwardPassExportMetadata {
            iterations: ExportedIterations::Listed {
                values: vec![2, 5, 9],
            },
            committed_iterations: vec![2, 5],
        };
        write_forward_pass_metadata(tmp.path(), &metadata).unwrap();

        assert_eq!(read_committed_iterations(tmp.path()).unwrap(), [2, 5]);
    }

    #[test]
    fn listed_records_exactly_its_iterations() {
        let listed = ExportedIterations::Listed { values: vec![2, 5] };
        assert!(listed.records(2));
        assert!(listed.records(5));
        assert!(!listed.records(1));
        assert!(!listed.records(3));
    }

    #[test]
    fn an_empty_list_records_nothing() {
        assert!(!ExportedIterations::Listed { values: Vec::new() }.records(1));
    }

    #[test]
    fn rolling_records_every_iteration() {
        let rolling = ExportedIterations::Rolling { count: 3 };
        assert!(rolling.records(1));
        assert!(rolling.records(2));
        assert!(rolling.records(100));
    }

    #[test]
    fn rolling_retains_exactly_the_newest_committed_iterations() {
        let rolling = ExportedIterations::Rolling { count: 3 };
        for iteration in 8..=10 {
            assert!(rolling.retains(iteration, 10), "iteration {iteration}");
        }
        assert!(!rolling.retains(7, 10));
    }

    #[test]
    fn rolling_retains_everything_while_fewer_than_count_are_committed() {
        assert!(ExportedIterations::Rolling { count: 3 }.retains(1, 2));
    }

    #[test]
    fn rolling_with_a_huge_count_retains_everything_without_overflow() {
        assert!(ExportedIterations::Rolling { count: u64::MAX }.retains(2, 10));
    }

    #[test]
    fn listed_retains_exactly_its_iterations() {
        let listed = ExportedIterations::Listed { values: vec![2, 5] };
        assert!(listed.retains(2, 10));
        assert!(!listed.retains(3, 10));
    }

    #[test]
    fn metadata_selection_tags() {
        let cases = [
            (
                ExportedIterations::Listed { values: vec![2, 5] },
                serde_json::json!({"method": "listed", "values": [2, 5]}),
            ),
            (
                ExportedIterations::Rolling { count: 3 },
                serde_json::json!({"method": "rolling", "count": 3}),
            ),
        ];
        for (iterations, expected) in cases {
            let tmp = tempfile::tempdir().unwrap();
            let metadata = ForwardPassExportMetadata {
                iterations,
                committed_iterations: Vec::new(),
            };
            write_forward_pass_metadata(tmp.path(), &metadata).unwrap();
            assert_eq!(metadata_value(tmp.path())["iterations"], expected);
        }
    }

    #[test]
    fn metadata_rewrite_replaces_the_file_atomically() {
        let tmp = tempfile::tempdir().unwrap();
        let mut metadata = ForwardPassExportMetadata {
            iterations: ExportedIterations::Listed { values: vec![1, 2] },
            committed_iterations: vec![1],
        };
        write_forward_pass_metadata(tmp.path(), &metadata).unwrap();
        assert_eq!(
            metadata_value(tmp.path())["committed_iterations"],
            serde_json::json!([1])
        );

        metadata.committed_iterations = vec![1, 2];
        write_forward_pass_metadata(tmp.path(), &metadata).unwrap();

        assert_eq!(
            metadata_value(tmp.path())["committed_iterations"],
            serde_json::json!([1, 2])
        );
        let leftovers: Vec<PathBuf> = std::fs::read_dir(tmp.path().join("training/forward_passes"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temp files left: {leftovers:?}");
    }

    fn touch(root: &Path, relative: &str) {
        let path = root.join("training/forward_passes").join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }

    fn partition_dirs(root: &Path, name: &str) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let mut pending = vec![root.join("training/forward_passes")];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    if path.file_name().is_some_and(|file| file == name) {
                        found.push(path.clone());
                    }
                    pending.push(path);
                }
            }
        }
        found
    }

    #[test]
    fn scan_reports_present_and_committed_iterations() {
        let tmp = tempfile::tempdir().unwrap();
        touch(
            tmp.path(),
            "costs/iteration=0001/forward_pass=0000/data.parquet",
        );
        touch(
            tmp.path(),
            "costs/iteration=0002/forward_pass=0000/data.parquet",
        );
        touch(tmp.path(), "summary/iteration=0001/data.parquet");
        touch(tmp.path(), "costs/notes/readme.txt");
        touch(tmp.path(), "costs/iteration=x7/data.parquet");
        touch(tmp.path(), "paths/iteration=0009");
        touch(
            tmp.path(),
            "hydros/iteration=12345/forward_pass=0000/data.parquet",
        );

        let scan = scan_forward_pass_iterations(tmp.path()).unwrap();

        assert_eq!(scan.present, BTreeSet::from([1, 2, 12345]));
        assert_eq!(scan.committed, BTreeSet::from([1]));
        assert!(
            tmp.path()
                .join("training/forward_passes/costs/notes/readme.txt")
                .is_file(),
            "the scan is read-only"
        );
    }

    #[test]
    fn scan_of_absent_tree_is_empty() {
        let tmp = tempfile::tempdir().unwrap();

        let scan = scan_forward_pass_iterations(tmp.path()).unwrap();

        assert!(scan.present.is_empty());
        assert!(scan.committed.is_empty());
    }

    const ITERATION_FILES: [&str; 4] = [
        "costs/iteration={i}/forward_pass=0000/data.parquet",
        "violations/generic/iteration={i}/forward_pass=0001/data.parquet",
        "paths/iteration={i}/data.parquet",
        "summary/iteration={i}/data.parquet",
    ];

    fn write_iteration(root: &Path, iteration: &str) {
        for file in ITERATION_FILES {
            touch(root, &file.replace("{i}", iteration));
        }
    }

    #[test]
    fn remove_iteration_deletes_it_from_every_dataset() {
        let tmp = tempfile::tempdir().unwrap();
        write_iteration(tmp.path(), "0001");
        write_iteration(tmp.path(), "0002");
        let metadata = ForwardPassExportMetadata {
            iterations: ExportedIterations::Listed { values: vec![1, 2] },
            committed_iterations: vec![1, 2],
        };
        write_forward_pass_metadata(tmp.path(), &metadata).unwrap();
        let metadata_before =
            std::fs::read(tmp.path().join("training/forward_passes/metadata.json")).unwrap();

        remove_forward_pass_iteration(tmp.path(), 2).unwrap();

        assert_eq!(
            partition_dirs(tmp.path(), "iteration=0002"),
            Vec::<PathBuf>::new()
        );
        assert_eq!(
            partition_dirs(tmp.path(), "iteration=0001").len(),
            ITERATION_FILES.len()
        );
        for file in ITERATION_FILES {
            let path = tmp
                .path()
                .join("training/forward_passes")
                .join(file.replace("{i}", "0001"));
            assert!(path.is_file(), "{} must survive", path.display());
        }
        assert_eq!(
            std::fs::read(tmp.path().join("training/forward_passes/metadata.json")).unwrap(),
            metadata_before
        );
    }

    #[test]
    fn remove_last_iteration_removes_empty_dataset_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        write_iteration(tmp.path(), "0001");

        remove_forward_pass_iteration(tmp.path(), 1).unwrap();
        remove_forward_pass_iteration(tmp.path(), 7).unwrap();

        let root = tmp.path().join("training/forward_passes");
        for dataset in ["costs", "violations", "paths", "summary"] {
            assert!(!root.join(dataset).exists(), "{dataset} must be removed");
        }
    }

    #[test]
    fn remove_iteration_keeps_foreign_entries() {
        let tmp = tempfile::tempdir().unwrap();
        write_iteration(tmp.path(), "0001");
        touch(tmp.path(), "costs/notes/readme.txt");
        touch(tmp.path(), "violations/readme.txt");

        remove_forward_pass_iteration(tmp.path(), 1).unwrap();

        let root = tmp.path().join("training/forward_passes");
        assert!(root.join("costs/notes/readme.txt").is_file());
        assert!(root.join("violations/readme.txt").is_file());
        assert!(!root.join("violations/generic").exists());
    }

    const STATISTICS_FILES: [&str; 5] = [
        "statistics/hydros/iteration={i}/data.parquet",
        "statistics/by_bus/thermals/iteration={i}/data.parquet",
        "statistics/system/hydros/iteration={i}/data.parquet",
        "statistics/violations/generic/iteration={i}/data.parquet",
        "statistics/summary/iteration={i}/data.parquet",
    ];

    fn write_iteration_with_statistics(root: &Path, iteration: &str) {
        write_iteration(root, iteration);
        for file in STATISTICS_FILES {
            touch(root, &file.replace("{i}", iteration));
        }
    }

    #[test]
    fn remove_iteration_deletes_its_statistics_partitions() {
        let tmp = tempfile::tempdir().unwrap();
        write_iteration_with_statistics(tmp.path(), "0001");
        write_iteration_with_statistics(tmp.path(), "0002");

        remove_forward_pass_iteration(tmp.path(), 2).unwrap();

        assert_eq!(
            partition_dirs(tmp.path(), "iteration=0002"),
            Vec::<PathBuf>::new()
        );
        for file in ITERATION_FILES.iter().chain(&STATISTICS_FILES) {
            let path = tmp
                .path()
                .join("training/forward_passes")
                .join(file.replace("{i}", "0001"));
            assert!(path.is_file(), "{} must survive", path.display());
        }
    }

    #[test]
    fn removing_the_last_iteration_leaves_no_empty_statistics_directory() {
        let tmp = tempfile::tempdir().unwrap();
        write_iteration_with_statistics(tmp.path(), "0001");
        remove_forward_pass_iteration(tmp.path(), 1).unwrap();
        let statistics = tmp.path().join("training/forward_passes/statistics");
        assert!(!statistics.exists(), "statistics/ must be removed");

        write_iteration_with_statistics(tmp.path(), "0001");
        touch(tmp.path(), "statistics/_SUCCESS");
        remove_forward_pass_iteration(tmp.path(), 1).unwrap();
        assert!(statistics.join("_SUCCESS").is_file());
        assert_eq!(
            std::fs::read_dir(&statistics).unwrap().count(),
            1,
            "only _SUCCESS stays under statistics/"
        );
    }

    #[test]
    fn a_statistics_only_iteration_is_present_and_not_committed() {
        let tmp = tempfile::tempdir().unwrap();
        touch(tmp.path(), "statistics/hydros/iteration=0004/data.parquet");
        touch(tmp.path(), "statistics/summary/iteration=0004/data.parquet");

        let scan = scan_forward_pass_iterations(tmp.path()).unwrap();

        assert_eq!(scan.present, BTreeSet::from([4]));
        assert!(scan.committed.is_empty());
    }

    #[test]
    fn dataset_dirs_match_the_registry() {
        let helper: BTreeSet<String> = dataset_subpaths()
            .map(|subpath| format!("training/forward_passes/{subpath}"))
            .collect();
        let registry: BTreeSet<String> = OUTPUT_FILES
            .iter()
            .filter(|row| {
                row.path.starts_with("training/forward_passes/")
                    && matches!(row.layout, FileLayout::Hive { .. })
            })
            .map(|row| row.path.to_owned())
            .collect();

        assert_eq!(dataset_subpaths().count(), 46);
        assert_eq!(helper, registry);
    }
}
