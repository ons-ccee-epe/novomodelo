//! The export of recorded forward passes: one drain thread per recorded iteration writes each
//! pass through the family sink and keeps the identity of the passes it wrote.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use novomodelo_comm::{Communicator, per_rank_counts, prefix_displs};
use novomodelo_core::System;
use novomodelo_io::OutputError;
use novomodelo_io::output::simulation_writer::ScenarioWritePayload;
use novomodelo_io::output::{
    ExportedIterations, ForwardPassExportMetadata, ForwardPassFamilySink, ForwardPassPathRow,
    ForwardPassSummaryRow, remove_forward_pass_iteration, scan_forward_pass_iterations,
    write_forward_pass_dictionary, write_forward_pass_metadata, write_forward_pass_paths,
    write_forward_pass_summary,
};
use novomodelo_stochastic::ClassDraws;

use crate::{
    SddpError,
    error::ForwardPassExportError,
    training::{
        forward::{ForwardPassRecord, RecordedIterations},
        rank_reconcile::reconcile_error_flag,
    },
};

pub(crate) const FORWARD_PASS_EXPORT_CHANNEL_CAPACITY: usize = 4;

/// The node a pass visited at one stage, and the sampler's draw there.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RecordedStage {
    pub(crate) stage_id: u32,
    pub(crate) node_id: i32,
    pub(crate) draws: ClassDraws,
}

/// What the `paths` and `summary` tables need of one written pass.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RecordedPass {
    pub(crate) forward_pass: u32,
    pub(crate) probability: Option<f64>,
    pub(crate) cost: f64,
    pub(crate) stages: Vec<RecordedStage>,
}

/// The passes one iteration's drain wrote, in `forward_pass` order.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RecordedIdentity {
    pub(crate) passes: Vec<RecordedPass>,
}

/// The schedule of recorded iterations and the sink their passes are written through.
#[derive(Clone)]
pub(crate) struct ForwardPassExport {
    iterations: RecordedIterations,
    output_dir: PathBuf,
    sink: Arc<ForwardPassFamilySink>,
}

impl fmt::Debug for ForwardPassExport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForwardPassExport")
            .field("iterations", &self.iterations)
            .field("output_dir", &self.output_dir)
            .finish_non_exhaustive()
    }
}

impl ForwardPassExport {
    pub(crate) fn new(iterations: RecordedIterations, output_dir: &Path, system: &System) -> Self {
        Self {
            iterations,
            output_dir: output_dir.to_path_buf(),
            sink: Arc::new(ForwardPassFamilySink::new(output_dir, system)),
        }
    }

    pub(crate) fn iterations(&self) -> &RecordedIterations {
        &self.iterations
    }

    pub(crate) fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// Starts the drain of `iteration`: passes sent on the returned sender are written until
    /// every clone of it is dropped. The channel is bounded, so a send blocks while the drain
    /// is [`FORWARD_PASS_EXPORT_CHANNEL_CAPACITY`] passes behind.
    ///
    /// # Errors
    ///
    /// [`ForwardPassExportError::WriteFailed`] if `iteration` does not fit the `u32` the sink
    /// partitions by, or the thread cannot be spawned.
    pub(crate) fn spawn_drain(
        &self,
        iteration: u64,
    ) -> Result<(SyncSender<ForwardPassRecord>, ForwardPassDrain), SddpError> {
        let iteration_u32 = partition_of(iteration)?;
        let (tx, rx) = sync_channel(FORWARD_PASS_EXPORT_CHANNEL_CAPACITY);
        let sink = Arc::clone(&self.sink);
        let handle = thread::Builder::new()
            .name("forward-pass-export".into())
            .spawn(move || drain(rx, &sink, iteration, iteration_u32))
            .map_err(|err| ForwardPassExportError::WriteFailed {
                iteration,
                source: OutputError::io(&self.output_dir, err),
            })?;
        Ok((tx, ForwardPassDrain { handle }))
    }
}

fn partition_of(iteration: u64) -> Result<u32, ForwardPassExportError> {
    u32::try_from(iteration).map_err(|_| ForwardPassExportError::WriteFailed {
        iteration,
        source: OutputError::serialization(
            "forward_passes",
            format!(
                "iteration {iteration} exceeds the u32 partition maximum {}",
                u32::MAX
            ),
        ),
    })
}

fn drain(
    rx: Receiver<ForwardPassRecord>,
    sink: &ForwardPassFamilySink,
    iteration: u64,
    iteration_u32: u32,
) -> Result<Vec<RecordedPass>, SddpError> {
    let mut passes = Vec::new();
    for record in rx {
        let ForwardPassRecord {
            forward_pass,
            probability,
            draws,
            result,
            ..
        } = record;
        debug_assert_eq!(result.stages.len(), draws.len());
        passes.push(RecordedPass {
            forward_pass,
            probability,
            cost: result.total_cost,
            stages: result
                .stages
                .iter()
                .zip(&draws)
                .map(|(stage, draws)| RecordedStage {
                    stage_id: stage.stage_id,
                    node_id: stage.node_id.0,
                    draws: *draws,
                })
                .collect(),
        });
        sink.write_pass(
            iteration_u32,
            forward_pass,
            &ScenarioWritePayload::from(result),
        )
        .map_err(|source| ForwardPassExportError::WriteFailed { iteration, source })?;
    }
    Ok(passes)
}

/// The running drain of one iteration.
#[derive(Debug)]
pub(crate) struct ForwardPassDrain {
    handle: JoinHandle<Result<Vec<RecordedPass>, SddpError>>,
}

impl ForwardPassDrain {
    /// Waits for the drain to end once every sender is dropped. Passes arrive in worker order;
    /// the identity is sorted by `forward_pass`.
    ///
    /// # Errors
    ///
    /// The first write failure, as [`ForwardPassExportError::WriteFailed`].
    pub(crate) fn join(self) -> Result<RecordedIdentity, SddpError> {
        let mut passes = match self.handle.join() {
            Ok(result) => result?,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        passes.sort_by_key(|pass| pass.forward_pass);
        Ok(RecordedIdentity { passes })
    }
}

/// What a recorded iteration's commit carries over from the drain and between iterations.
#[derive(Debug, Default)]
pub(crate) struct ExportProgress {
    pub(crate) pending: Option<RecordedIdentity>,
    pub(crate) committed: Vec<u64>,
    gather: IdentityGatherScratch,
}

pub(crate) fn exported_iterations(iterations: &RecordedIterations) -> ExportedIterations {
    match iterations {
        RecordedIterations::All => ExportedIterations::All,
        RecordedIterations::Listed(values) => ExportedIterations::Listed {
            values: values.clone(),
        },
        RecordedIterations::Rolling { count } => ExportedIterations::Rolling { count: *count },
    }
}

/// Commits a recorded `iteration`: gathers the identity of every rank's passes, has rank 0 write
/// the `paths` and `summary` tables, drop the iterations the selection no longer retains and
/// rewrite the metadata, then agrees rank 0's outcome across ranks.
///
/// Every rank must call it for the same iteration, after the drain of that iteration joined.
///
/// # Errors
///
/// The [`gather_identity`] error on the rank that met it;
/// [`ForwardPassExportError::WriteFailed`] on rank 0 when a write or removal fails, and the
/// peer failure from [`reconcile_error_flag`] on every other rank.
pub(crate) fn commit_iteration<C: Communicator>(
    export: &ForwardPassExport,
    progress: &mut ExportProgress,
    iteration: u64,
    num_stages: usize,
    total_passes: usize,
    comm: &C,
    reconcile_scratch: &mut [i32; 1],
) -> Result<(), SddpError> {
    debug_assert!(
        progress.pending.is_some(),
        "a recorded iteration commits the identity its drain joined"
    );
    let local = progress.pending.take().unwrap_or_default();
    let gathered = gather_identity(&local, num_stages, total_passes, comm, &mut progress.gather)?;

    progress.committed.push(iteration);
    let dropped: Vec<u64> = progress
        .committed
        .extract_if(.., |kept| !export.iterations().retains(*kept, iteration))
        .collect();

    let written = match gathered {
        Some(gathered) => {
            write_committed(export, &progress.committed, &dropped, iteration, gathered)
        }
        None => Ok(()),
    };
    reconcile_error_flag(written, comm, reconcile_scratch)
}

fn write_failed_at(iteration: u64) -> impl Fn(OutputError) -> ForwardPassExportError + Copy {
    move |source| ForwardPassExportError::WriteFailed { iteration, source }
}

fn write_committed(
    export: &ForwardPassExport,
    committed: &[u64],
    dropped: &[u64],
    iteration: u64,
    mut gathered: GatheredIdentity,
) -> Result<(), SddpError> {
    let write_failed = write_failed_at(iteration);
    let partition = partition_of(iteration)?;
    let output_dir = export.output_dir();
    write_forward_pass_paths(output_dir, partition, &mut gathered.paths).map_err(write_failed)?;
    // The summary is written last: its presence marks the iteration committed.
    write_forward_pass_summary(output_dir, partition, &mut gathered.summary)
        .map_err(write_failed)?;
    for &stale in dropped {
        remove_forward_pass_iteration(output_dir, stale).map_err(write_failed)?;
    }
    write_forward_pass_metadata(
        output_dir,
        &ForwardPassExportMetadata {
            iterations: exported_iterations(export.iterations()),
            committed_iterations: committed.to_vec(),
        },
    )
    .map_err(write_failed)?;
    Ok(())
}

/// Leaves the export tree holding exactly the iterations a run resuming from
/// `start_iteration` would itself have produced, and rewrites the key-on sidecars to match.
/// Kept are the committed iterations up to `start_iteration` the selection still retains
/// there; every other iteration, uncommitted ones included, is removed. A fresh start
/// (`start_iteration` of 0) keeps none.
///
/// Every rank must call it, before the first iteration; only rank 0 touches the tree and
/// holds the kept list in `progress.committed`.
///
/// # Errors
///
/// [`ForwardPassExportError::WriteFailed`] on rank 0 when the tree cannot be scanned, pruned
/// or rewritten, and the peer failure from [`reconcile_error_flag`] on every other rank.
pub(crate) fn prepare_export_tree<C: Communicator>(
    export: &ForwardPassExport,
    progress: &mut ExportProgress,
    start_iteration: u64,
    comm: &C,
    reconcile_scratch: &mut [i32; 1],
) -> Result<(), SddpError> {
    let prepared = if comm.rank() == 0 {
        prune_to_resume_point(export, start_iteration).map(|kept| progress.committed = kept)
    } else {
        Ok(())
    };
    reconcile_error_flag(prepared, comm, reconcile_scratch)
}

fn prune_to_resume_point(
    export: &ForwardPassExport,
    start_iteration: u64,
) -> Result<Vec<u64>, SddpError> {
    let write_failed = write_failed_at(start_iteration);
    let output_dir = export.output_dir();
    let scan = scan_forward_pass_iterations(output_dir).map_err(write_failed)?;
    let kept: Vec<u64> = scan
        .committed
        .iter()
        .copied()
        .filter(|&iteration| {
            iteration <= start_iteration && export.iterations().retains(iteration, start_iteration)
        })
        .collect();
    for stale in scan.present.iter().filter(|stale| !kept.contains(stale)) {
        remove_forward_pass_iteration(output_dir, *stale).map_err(write_failed)?;
    }
    write_forward_pass_dictionary(&output_dir.join("training/dictionaries"))
        .map_err(write_failed)?;
    write_forward_pass_metadata(
        output_dir,
        &ForwardPassExportMetadata {
            iterations: exported_iterations(export.iterations()),
            committed_iterations: kept.clone(),
        },
    )
    .map_err(write_failed)?;
    Ok(kept)
}

const PASS_FIELDS: usize = 4;
const STAGE_FIELDS: usize = 5;
const ABSENT_DRAW: f64 = -1.0;

/// Values per pass on the identity wire: `[forward_pass, has_probability, probability, cost]`,
/// then `[stage_id, node_id, inflow, load, ncs]` per stage, an absent draw as `-1.0`.
/// [`encode_identity`] and [`decode_identity`] are the only owners of this layout.
fn identity_stride(num_stages: usize) -> usize {
    PASS_FIELDS + STAGE_FIELDS * num_stages
}

/// Reused buffers of [`gather_identity`].
#[derive(Debug, Default)]
pub(crate) struct IdentityGatherScratch {
    send: Vec<f64>,
    counts: Vec<usize>,
    displs: Vec<usize>,
    gathered: Vec<f64>,
}

/// Every rank's recorded passes, decoded on rank 0 in rank-block order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GatheredIdentity {
    pub(crate) paths: Vec<ForwardPassPathRow>,
    pub(crate) summary: Vec<ForwardPassSummaryRow>,
}

/// Gathers every rank's identity rows across ranks in the canonical contiguous rank blocks of
/// [`per_rank_counts`]; rank 0 returns them decoded, every other rank `None`.
///
/// Every rank must call it for the same iteration, whatever its local pass count.
///
/// # Errors
///
/// [`SddpError::Validation`] if a draw index does not fit `u32`, before the collective;
/// [`SddpError::Communication`] if the gather fails on this rank.
pub(crate) fn gather_identity<C: Communicator>(
    local: &RecordedIdentity,
    num_stages: usize,
    total_passes: usize,
    comm: &C,
    scratch: &mut IdentityGatherScratch,
) -> Result<Option<GatheredIdentity>, SddpError> {
    debug_assert!(
        local
            .passes
            .iter()
            .all(|pass| pass.stages.len() == num_stages),
        "every recorded pass must visit {num_stages} stages"
    );
    let stride = identity_stride(num_stages);
    encode_identity(local, &mut scratch.send)?;

    scratch.counts.clear();
    scratch.counts.extend(
        per_rank_counts(total_passes, comm.size())
            .into_iter()
            .map(|count| count * stride),
    );
    scratch.displs.clear();
    scratch.displs.extend(prefix_displs(&scratch.counts));
    scratch.gathered.clear();
    scratch.gathered.resize(total_passes * stride, 0.0);
    debug_assert_eq!(scratch.send.len(), scratch.counts[comm.rank()]);

    comm.allgatherv(
        &scratch.send,
        &mut scratch.gathered,
        &scratch.counts,
        &scratch.displs,
    )?;

    Ok((comm.rank() == 0).then(|| decode_identity(&scratch.gathered, num_stages)))
}

fn encode_identity(local: &RecordedIdentity, send: &mut Vec<f64>) -> Result<(), SddpError> {
    send.clear();
    for pass in &local.passes {
        send.extend([
            f64::from(pass.forward_pass),
            if pass.probability.is_some() { 1.0 } else { 0.0 },
            pass.probability.unwrap_or(0.0),
            pass.cost,
        ]);
        for stage in &pass.stages {
            let draw = |class: &str, draw: Option<usize>| {
                encode_draw(class, draw, pass.forward_pass, stage.stage_id)
            };
            send.extend([
                f64::from(stage.stage_id),
                f64::from(stage.node_id),
                draw("inflow", stage.draws.inflow)?,
                draw("load", stage.draws.load)?,
                draw("ncs", stage.draws.ncs)?,
            ]);
        }
    }
    Ok(())
}

fn encode_draw(
    class: &str,
    draw: Option<usize>,
    forward_pass: u32,
    stage_id: u32,
) -> Result<f64, SddpError> {
    let Some(draw) = draw else {
        return Ok(ABSENT_DRAW);
    };
    u32::try_from(draw).map(f64::from).map_err(|_| {
        SddpError::Validation(format!(
            "forward pass {forward_pass}, stage {stage_id}: {class} draw {draw} exceeds the u32 \
             maximum {}",
            u32::MAX
        ))
    })
}

fn decode_identity(gathered: &[f64], num_stages: usize) -> GatheredIdentity {
    let stride = identity_stride(num_stages);
    debug_assert_eq!(gathered.len() % stride, 0);
    let num_passes = gathered.len() / stride;
    let mut paths = Vec::with_capacity(num_passes * num_stages);
    let mut summary = Vec::with_capacity(num_passes);
    for pass in gathered.chunks_exact(stride) {
        let (header, stages) = pass.split_at(PASS_FIELDS);
        let forward_pass = exact_u32(header[0]);
        summary.push(ForwardPassSummaryRow {
            forward_pass,
            probability: (header[1] > 0.0).then_some(header[2]),
            discounted_immediate_cost: header[3],
        });
        paths.extend(
            stages
                .chunks_exact(STAGE_FIELDS)
                .map(|stage| ForwardPassPathRow {
                    forward_pass,
                    stage_id: exact_u32(stage[0]),
                    node_id: exact_i32(stage[1]),
                    inflow_draw_id: decode_draw(stage[2]),
                    load_draw_id: decode_draw(stage[3]),
                    ncs_draw_id: decode_draw(stage[4]),
                }),
        );
    }
    GatheredIdentity { paths, summary }
}

fn decode_draw(value: f64) -> Option<u32> {
    (value != ABSENT_DRAW).then(|| exact_u32(value))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn exact_u32(value: f64) -> u32 {
    debug_assert!(
        value.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&value),
        "{value} is not an exact u32"
    );
    value as u32
}

#[allow(clippy::cast_possible_truncation)]
fn exact_i32(value: f64) -> i32 {
    debug_assert!(
        value.fract() == 0.0 && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&value),
        "{value} is not an exact i32"
    );
    value as i32
}

#[cfg(test)]
mod tests {
    use std::fs;

    use novomodelo_core::SystemBuilder;
    use novomodelo_stochastic::ClassDraws;

    use std::any::Any;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use novomodelo_comm::{CommData, CommError, Communicator, LocalBackend, ReduceOp};
    use novomodelo_io::output::{ExportedIterations, ForwardPassPathRow, ForwardPassSummaryRow};

    use super::{
        ForwardPassExport, IdentityGatherScratch, RecordedIdentity, RecordedPass, RecordedStage,
        encode_identity, exported_iterations, gather_identity,
    };
    use crate::{
        SddpError,
        error::ForwardPassExportError,
        setup::NodeId,
        simulation::{
            ScenarioCategoryCosts,
            types::{SimulationCostResult, SimulationScenarioResult, SimulationStageResult},
        },
        training::forward::{ForwardPassRecord, RecordedIterations},
    };

    const ITERATION: u64 = 3;

    fn cost_row(total_cost: f64) -> SimulationCostResult {
        SimulationCostResult {
            stage_id: 0,
            block_id: Some(0),
            total_cost,
            immediate_cost: total_cost,
            future_cost: 0.0,
            discount_factor: 1.0,
            thermal_cost: 0.0,
            anticipated_thermal_cost: 0.0,
            contract_cost: 0.0,
            deficit_cost: 0.0,
            excess_cost: 0.0,
            storage_violation_cost: 0.0,
            filling_target_cost: 0.0,
            hydro_violation_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            turbined_violation_cost: 0.0,
            generation_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            withdrawal_violation_cost: 0.0,
            fpha_violation_cost: 0.0,
            inflow_penalty_cost: 0.0,
            generic_violation_cost: 0.0,
            spillage_cost: 0.0,
            turbined_cost: 0.0,
            curtailment_cost: 0.0,
            exchange_cost: 0.0,
            pumping_cost: 0.0,
        }
    }

    fn sent_cost(forward_pass: u32) -> f64 {
        100.25 + f64::from(forward_pass)
    }

    fn draws_of(forward_pass: u32) -> ClassDraws {
        ClassDraws {
            inflow: Some(forward_pass as usize),
            load: None,
            ncs: Some(1),
        }
    }

    fn record(forward_pass: u32) -> ForwardPassRecord {
        let total_cost = sent_cost(forward_pass);
        ForwardPassRecord {
            iteration: ITERATION,
            forward_pass,
            probability: Some(0.5),
            draws: vec![draws_of(forward_pass)],
            result: SimulationScenarioResult {
                scenario_id: 0,
                total_cost,
                per_category_costs: ScenarioCategoryCosts {
                    resource_cost: 0.0,
                    recourse_cost: 0.0,
                    violation_cost: 0.0,
                    regularization_cost: 0.0,
                    imputed_cost: 0.0,
                },
                stages: vec![SimulationStageResult {
                    stage_id: 0,
                    node_id: NodeId(7),
                    costs: vec![cost_row(total_cost)],
                    hydros: vec![],
                    hydro_bus_generation: vec![],
                    thermals: vec![],
                    exchanges: vec![],
                    buses: vec![],
                    pumping_stations: vec![],
                    contracts: vec![],
                    non_controllables: vec![],
                    inflow_lags: vec![],
                    transit_buckets: vec![],
                    generic_violations: vec![],
                    generic_activation: vec![],
                    anticipated_lanes: vec![],
                }],
                transit_seed: vec![],
            },
        }
    }

    fn export_over(output_dir: &std::path::Path) -> ForwardPassExport {
        let system = SystemBuilder::new()
            .build()
            .expect("empty system must build");
        ForwardPassExport::new(RecordedIterations::All, output_dir, &system)
    }

    #[test]
    fn drain_writes_each_pass_and_returns_sorted_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let export = export_over(tmp.path());
        assert_eq!(export.iterations(), &RecordedIterations::All);
        assert_eq!(export.output_dir(), tmp.path());
        let (tx, drain) = export.spawn_drain(ITERATION).unwrap();
        for forward_pass in [2, 0, 1] {
            tx.send(record(forward_pass)).unwrap();
        }
        drop(tx);

        let identity = drain.join().unwrap();

        let order: Vec<u32> = identity
            .passes
            .iter()
            .map(|pass| pass.forward_pass)
            .collect();
        assert_eq!(order, [0, 1, 2]);
        for pass in &identity.passes {
            assert_eq!(pass.cost.to_bits(), sent_cost(pass.forward_pass).to_bits());
        }
        let expected = RecordedIdentity {
            passes: (0..3)
                .map(|forward_pass| RecordedPass {
                    forward_pass,
                    probability: Some(0.5),
                    cost: sent_cost(forward_pass),
                    stages: vec![RecordedStage {
                        stage_id: 0,
                        node_id: 7,
                        draws: draws_of(forward_pass),
                    }],
                })
                .collect(),
        };
        assert_eq!(identity, expected);
        assert!(
            tmp.path()
                .join("training/forward_passes/costs/iteration=0003/forward_pass=0001/data.parquet")
                .exists()
        );
    }

    #[test]
    fn write_failure_closes_the_channel_and_joins_to_write_failed() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("training"), b"not a directory").unwrap();
        let export = export_over(tmp.path());
        let (tx, drain) = export.spawn_drain(ITERATION).unwrap();

        let refused_at = (0..64).find(|&forward_pass| tx.send(record(forward_pass)).is_err());

        assert!(refused_at.is_some_and(|forward_pass| forward_pass >= 1));
        assert!(matches!(
            drain.join(),
            Err(SddpError::ForwardPassExport(
                ForwardPassExportError::WriteFailed { iteration: 3, .. }
            ))
        ));
    }

    #[test]
    fn iteration_above_u32_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let export = export_over(tmp.path());

        let refused = export.spawn_drain(u64::from(u32::MAX) + 1);

        assert!(matches!(
            refused,
            Err(SddpError::ForwardPassExport(
                ForwardPassExportError::WriteFailed { .. }
            ))
        ));
    }

    fn stage(stage_id: u32, node_id: i32, draws: ClassDraws) -> RecordedStage {
        RecordedStage {
            stage_id,
            node_id,
            draws,
        }
    }

    fn two_stage_pass(forward_pass: u32, probability: Option<f64>, cost: f64) -> RecordedPass {
        RecordedPass {
            forward_pass,
            probability,
            cost,
            stages: vec![
                stage(
                    0,
                    -3,
                    ClassDraws {
                        inflow: Some(forward_pass as usize),
                        load: None,
                        ncs: Some(7),
                    },
                ),
                stage(
                    1,
                    i32::try_from(forward_pass).unwrap() + 10,
                    ClassDraws {
                        inflow: None,
                        load: Some(2),
                        ncs: None,
                    },
                ),
            ],
        }
    }

    #[test]
    fn gather_round_trips_identity_on_one_rank() {
        let cost_0 = 0.1 + 0.2;
        let cost_1 = 1.0e300 / 3.0;
        let local = RecordedIdentity {
            passes: vec![
                two_stage_pass(0, None, cost_0),
                two_stage_pass(1, Some(0.5), cost_1),
            ],
        };
        let mut scratch = IdentityGatherScratch::default();

        let gathered = gather_identity(&local, 2, 2, &LocalBackend, &mut scratch)
            .unwrap()
            .expect("rank 0 decodes the gather");

        assert_eq!(
            gathered.summary,
            [
                ForwardPassSummaryRow {
                    forward_pass: 0,
                    probability: None,
                    discounted_immediate_cost: cost_0,
                },
                ForwardPassSummaryRow {
                    forward_pass: 1,
                    probability: Some(0.5),
                    discounted_immediate_cost: cost_1,
                },
            ]
        );
        assert_eq!(
            gathered.summary[0].discounted_immediate_cost.to_bits(),
            cost_0.to_bits()
        );
        assert_eq!(
            gathered.summary[1].discounted_immediate_cost.to_bits(),
            cost_1.to_bits()
        );
        let path = |forward_pass, stage_id, node_id, inflow, load, ncs| ForwardPassPathRow {
            forward_pass,
            stage_id,
            node_id,
            inflow_draw_id: inflow,
            load_draw_id: load,
            ncs_draw_id: ncs,
        };
        assert_eq!(
            gathered.paths,
            [
                path(0, 0, -3, Some(0), None, Some(7)),
                path(0, 1, 10, None, Some(2), None),
                path(1, 0, -3, Some(1), None, Some(7)),
                path(1, 1, 11, None, Some(2), None),
            ]
        );
    }

    /// A rank of a two-rank world whose `allgatherv` writes a prepared global buffer.
    struct TwoRankGather {
        rank: usize,
        gathered: Vec<f64>,
        calls: AtomicUsize,
    }

    impl TwoRankGather {
        fn at_rank(rank: usize, gathered: Vec<f64>) -> Self {
            Self {
                rank,
                gathered,
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl Communicator for TwoRankGather {
        fn allgatherv<T: CommData>(
            &self,
            send: &[T],
            recv: &mut [T],
            counts: &[usize],
            displs: &[usize],
        ) -> Result<(), CommError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            assert_eq!(counts.len(), 2);
            assert_eq!(displs, [0, counts[0]]);
            assert_eq!(send.len(), counts[self.rank]);
            assert_eq!(recv.len(), self.gathered.len());
            for (slot, value) in recv.iter_mut().zip(&self.gathered) {
                *(slot as &mut dyn Any)
                    .downcast_mut::<f64>()
                    .expect("the identity gather sends f64") = *value;
            }
            Ok(())
        }

        fn allreduce<T: CommData>(
            &self,
            _send: &[T],
            _recv: &mut [T],
            _op: ReduceOp,
        ) -> Result<(), CommError> {
            unreachable!("the identity gather does not reduce")
        }

        fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
            unreachable!("the identity gather does not broadcast")
        }

        fn barrier(&self) -> Result<(), CommError> {
            unreachable!("the identity gather has no barrier")
        }

        fn rank(&self) -> usize {
            self.rank
        }

        fn size(&self) -> usize {
            2
        }

        fn abort(&self, _error_code: i32) -> ! {
            unreachable!("the identity gather does not abort")
        }
    }

    #[test]
    fn gather_decodes_every_rank_block_on_rank_zero() {
        let num_stages = 2;
        let rank_0 = RecordedIdentity {
            passes: vec![
                two_stage_pass(0, Some(0.25), 10.0),
                two_stage_pass(1, Some(0.25), 11.0),
            ],
        };
        let rank_1 = RecordedIdentity {
            passes: vec![two_stage_pass(2, Some(0.5), 12.0)],
        };
        let mut global = Vec::new();
        let mut block = Vec::new();
        for identity in [&rank_0, &rank_1] {
            encode_identity(identity, &mut block).unwrap();
            global.extend_from_slice(&block);
        }

        let root = TwoRankGather::at_rank(0, global.clone());
        let gathered = gather_identity(
            &rank_0,
            num_stages,
            3,
            &root,
            &mut IdentityGatherScratch::default(),
        )
        .unwrap()
        .expect("rank 0 decodes the gather");
        let peer = TwoRankGather::at_rank(1, global);
        let on_peer = gather_identity(
            &rank_1,
            num_stages,
            3,
            &peer,
            &mut IdentityGatherScratch::default(),
        )
        .unwrap();

        assert_eq!(gathered.summary.len(), 3);
        assert_eq!(gathered.paths.len(), 3 * num_stages);
        let summary_passes: Vec<u32> = gathered
            .summary
            .iter()
            .map(|row| row.forward_pass)
            .collect();
        assert_eq!(summary_passes, [0, 1, 2]);
        assert_eq!(gathered.summary[2].probability, Some(0.5));
        assert_eq!(gathered.summary[2].discounted_immediate_cost, 12.0);
        assert_eq!(gathered.paths[5].node_id, 12);
        assert!(on_peer.is_none());
        assert_eq!(peer.calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn exported_iterations_maps_every_variant() {
        assert_eq!(
            exported_iterations(&RecordedIterations::All),
            ExportedIterations::All
        );
        assert_eq!(
            exported_iterations(&RecordedIterations::Listed(vec![2, 5])),
            ExportedIterations::Listed { values: vec![2, 5] }
        );
        assert_eq!(
            exported_iterations(&RecordedIterations::Rolling { count: 3 }),
            ExportedIterations::Rolling { count: 3 }
        );
    }

    #[test]
    fn oversized_draw_is_refused() {
        let mut pass = two_stage_pass(0, None, 1.0);
        pass.stages[1].draws.load = Some(usize::MAX);
        let local = RecordedIdentity { passes: vec![pass] };
        let comm = TwoRankGather::at_rank(0, Vec::new());

        let refused = gather_identity(&local, 2, 2, &comm, &mut IdentityGatherScratch::default());

        assert!(
            matches!(refused, Err(SddpError::Validation(ref msg)) if msg.contains("load draw"))
        );
        assert_eq!(comm.calls.load(Ordering::Relaxed), 0);
    }
}
