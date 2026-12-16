//! The export of recorded forward passes: a pool of writer threads per recorded iteration writes
//! each pass through the family sink and keeps the identity of the passes they wrote.

use std::fmt;
use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use novomodelo_comm::{Communicator, per_rank_counts, prefix_displs};
use novomodelo_core::System;
use novomodelo_io::OutputError;
use novomodelo_io::output::simulation_writer::ScenarioWritePayload;
use novomodelo_io::output::{
    ExportedIterations, FORWARD_PASSES_ENTITY, ForwardPassExportMetadata, ForwardPassFamilySink,
    ForwardPassPathRow, ForwardPassSummaryRow, remove_forward_pass_iteration,
    scan_forward_pass_iterations, write_forward_pass_dictionary, write_forward_pass_metadata,
    write_forward_pass_paths, write_forward_pass_summary,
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

const WRITER_CAP: usize = 8;

pub(crate) fn export_writer_count(forward_threads: usize) -> NonZeroUsize {
    NonZeroUsize::new(forward_threads.min(WRITER_CAP)).unwrap_or(NonZeroUsize::MIN)
}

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

/// The passes one iteration's writers wrote, in `forward_pass` order.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RecordedIdentity {
    pub(crate) passes: Vec<RecordedPass>,
}

/// Copies each record the writers receive before it is written, so a failed write still leaves
/// it; has no field without `test-support`.
#[derive(Clone, Default)]
pub(crate) struct WriterTee {
    #[cfg(any(test, feature = "test-support"))]
    records: Option<Arc<Mutex<Vec<ForwardPassRecord>>>>,
    #[cfg(test)]
    rendezvous: Option<Arc<std::sync::Barrier>>,
    #[cfg(test)]
    panic_at: Option<u32>,
}

impl WriterTee {
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn start(&mut self) -> Arc<Mutex<Vec<ForwardPassRecord>>> {
        let records = Arc::default();
        self.records = Some(Arc::clone(&records));
        records
    }

    #[cfg(any(test, feature = "test-support"))]
    fn observe(&self, record: &ForwardPassRecord) {
        if let Some(records) = &self.records {
            records
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(ForwardPassRecord {
                    iteration: record.iteration,
                    forward_pass: record.forward_pass,
                    probability: record.probability,
                    draws: record.draws.clone(),
                    result: record.result.clone(),
                });
        }
    }

    #[cfg(not(any(test, feature = "test-support")))]
    #[inline]
    // Rationale: the test-support `observe` reads `self`; both builds keep one call signature.
    #[allow(clippy::unused_self)]
    fn observe(&self, _record: &ForwardPassRecord) {}

    #[cfg(test)]
    fn after_receive(&self, forward_pass: u32, first: bool) {
        if first && let Some(rendezvous) = &self.rendezvous {
            rendezvous.wait();
        }
        assert!(
            self.panic_at != Some(forward_pass),
            "writer panic at forward pass {forward_pass}"
        );
    }

    #[cfg(not(test))]
    #[inline]
    // Rationale: the test `after_receive` reads `self`; both builds keep one call signature.
    #[allow(clippy::unused_self)]
    fn after_receive(&self, _forward_pass: u32, _first: bool) {}
}

/// The schedule of recorded iterations and the sink their passes are written through.
#[derive(Clone)]
pub(crate) struct ForwardPassExport {
    iterations: RecordedIterations,
    output_dir: PathBuf,
    sink: Arc<ForwardPassFamilySink>,
    pub(crate) tee: WriterTee,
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
            tee: WriterTee::default(),
        }
    }

    pub(crate) fn iterations(&self) -> &RecordedIterations {
        &self.iterations
    }

    pub(crate) fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// Starts `writers` threads for `iteration`: passes sent on the returned sender are written,
    /// each by whichever writer takes it, until every clone of the sender is dropped. The
    /// channel is bounded, so a send blocks while the writers are
    /// [`FORWARD_PASS_EXPORT_CHANNEL_CAPACITY`] passes behind.
    ///
    /// Once a writer fails or panics, nothing received after it is written or teed, and sends
    /// are refused once the receiver is dropped; a record still queued is discarded with it.
    ///
    /// # Errors
    ///
    /// [`ForwardPassExportError::WriteFailed`] if `iteration` does not fit the `u32` the sink
    /// partitions by, or a thread cannot be spawned, in which case the writers already started
    /// are joined first.
    pub(crate) fn spawn_writers(
        &self,
        iteration: u64,
        writers: NonZeroUsize,
    ) -> Result<(SyncSender<ForwardPassRecord>, ForwardPassWriters), SddpError> {
        let iteration_u32 = partition_of(iteration)?;
        let (tx, rx) = sync_channel(FORWARD_PASS_EXPORT_CHANNEL_CAPACITY);
        let queue = Arc::new(WriterQueue {
            records: Mutex::new(Some(rx)),
            stopped: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(writers.get());
        for _ in 0..writers.get() {
            let queue = Arc::clone(&queue);
            let sink = Arc::clone(&self.sink);
            let tee = self.tee.clone();
            let spawned = thread::Builder::new()
                .name("forward-pass-export".into())
                .spawn(move || run_writer(&queue, &sink, &tee, iteration, iteration_u32));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    drop(tx);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(ForwardPassExportError::WriteFailed {
                        iteration,
                        source: OutputError::io(&self.output_dir, err),
                    }
                    .into());
                }
            }
        }
        Ok((tx, ForwardPassWriters { handles }))
    }
}

fn partition_of(iteration: u64) -> Result<u32, ForwardPassExportError> {
    u32::try_from(iteration).map_err(|_| ForwardPassExportError::WriteFailed {
        iteration,
        source: OutputError::serialization(
            FORWARD_PASSES_ENTITY,
            format!(
                "iteration {iteration} exceeds the u32 partition maximum {}",
                u32::MAX
            ),
        ),
    })
}

struct WriterQueue {
    records: Mutex<Option<Receiver<ForwardPassRecord>>>,
    stopped: AtomicBool,
}

fn next_record(queue: &WriterQueue, tee: &WriterTee) -> Option<ForwardPassRecord> {
    let records = queue.records.lock().unwrap_or_else(PoisonError::into_inner);
    if queue.stopped.load(Ordering::Relaxed) {
        return None;
    }
    let record = records.as_ref()?.recv().ok()?;
    if queue.stopped.load(Ordering::Relaxed) {
        return None;
    }
    tee.observe(&record);
    Some(record)
}

fn run_writer(
    queue: &WriterQueue,
    sink: &ForwardPassFamilySink,
    tee: &WriterTee,
    iteration: u64,
    iteration_u32: u32,
) -> Result<Vec<RecordedPass>, SddpError> {
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        write_records(queue, sink, tee, iteration, iteration_u32)
    }));
    if !matches!(outcome, Ok(Ok(_))) {
        queue.stopped.store(true, Ordering::Relaxed);
        queue
            .records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
    }
    match outcome {
        Ok(result) => result,
        Err(payload) => panic::resume_unwind(payload),
    }
}

fn write_records(
    queue: &WriterQueue,
    sink: &ForwardPassFamilySink,
    tee: &WriterTee,
    iteration: u64,
    iteration_u32: u32,
) -> Result<Vec<RecordedPass>, SddpError> {
    let mut passes = Vec::new();
    while let Some(record) = next_record(queue, tee) {
        tee.after_receive(record.forward_pass, passes.is_empty());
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

/// The running writers of one iteration. After the first failure or panic of a writer, nothing
/// the writers receive is written or teed, and sends are refused once the receiver is dropped.
#[derive(Debug)]
pub(crate) struct ForwardPassWriters {
    handles: Vec<JoinHandle<Result<Vec<RecordedPass>, SddpError>>>,
}

impl ForwardPassWriters {
    /// Waits for every writer to end once every sender is dropped. Passes arrive in worker
    /// order and the writers take them in no fixed order; the identity is sorted by
    /// `forward_pass`.
    ///
    /// # Errors
    ///
    /// The write failure of the lowest-indexed writer that failed, as
    /// [`ForwardPassExportError::WriteFailed`].
    ///
    /// # Panics
    ///
    /// Re-raises the panic of the lowest-indexed writer that panicked, with its original
    /// payload, even when another writer failed.
    pub(crate) fn join(self) -> Result<RecordedIdentity, SddpError> {
        let mut passes = Vec::new();
        let mut failure = None;
        let mut panic = None;
        for handle in self.handles {
            match handle.join() {
                Ok(Ok(written)) => passes.extend(written),
                Ok(Err(err)) => {
                    failure.get_or_insert(err);
                }
                Err(payload) => {
                    panic.get_or_insert(payload);
                }
            }
        }
        if let Some(payload) = panic {
            panic::resume_unwind(payload);
        }
        if let Some(err) = failure {
            return Err(err);
        }
        passes.sort_by_key(|pass| pass.forward_pass);
        debug_assert!(
            passes
                .windows(2)
                .all(|pair| pair[0].forward_pass < pair[1].forward_pass)
        );
        Ok(RecordedIdentity { passes })
    }
}

/// What a recorded iteration's commit carries over from the writers and between iterations.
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
/// Every rank must call it for the same iteration, after the writers of that iteration joined.
///
/// # Errors
///
/// The [`gather_identity`] error: the same [`ForwardPassExportError::WriteFailed`] on every
/// rank when some rank's identity block is poisoned, before any table is written, or
/// [`SddpError::Communication`] on the rank whose gather failed;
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
    let gathered = gather_identity(
        progress.pending.take().as_ref(),
        iteration,
        num_stages,
        total_passes,
        comm,
        &mut progress.gather,
    )?;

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

const BLOCK_HEADER: usize = 4;
const PASS_FIELDS: usize = 4;
const STAGE_FIELDS: usize = 5;
const ABSENT_DRAW: f64 = -1.0;

/// Values per pass on the identity wire: `[forward_pass, has_probability, probability, cost]`,
/// then `[stage_id, node_id, inflow, load, ncs]` per stage, an absent draw as `-1.0`. Each
/// rank's block opens with the `BLOCK_HEADER` values of its [`BlockStatus`] and then holds its
/// passes, or zeros when the status is poisoned. [`encode_identity`] and [`decode_identity`]
/// are the only owners of this layout.
fn identity_stride(num_stages: usize) -> usize {
    PASS_FIELDS + STAGE_FIELDS * num_stages
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrawClass {
    Inflow,
    Load,
    Ncs,
}

impl DrawClass {
    fn code(self) -> f64 {
        match self {
            Self::Inflow => 0.0,
            Self::Load => 1.0,
            Self::Ncs => 2.0,
        }
    }

    fn from_code(code: f64) -> Self {
        match exact_u32(code) {
            0 => Self::Inflow,
            1 => Self::Load,
            _ => Self::Ncs,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Inflow => "inflow",
            Self::Load => "load",
            Self::Ncs => "ncs",
        }
    }
}

/// Whether a rank's identity block holds its passes, and what poisoned it otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockStatus {
    Valid,
    DrawOverflow {
        forward_pass: u32,
        stage_id: u32,
        class: DrawClass,
    },
    LayoutMismatch {
        local: u32,
        expected: u32,
        stage_count: bool,
    },
    Missing {
        expected: u32,
    },
}

impl BlockStatus {
    fn header(self) -> [f64; BLOCK_HEADER] {
        match self {
            Self::Valid => [0.0; BLOCK_HEADER],
            Self::DrawOverflow {
                forward_pass,
                stage_id,
                class,
            } => [
                1.0,
                f64::from(forward_pass),
                f64::from(stage_id),
                class.code(),
            ],
            Self::LayoutMismatch {
                local,
                expected,
                stage_count,
            } => [
                2.0,
                f64::from(local),
                f64::from(expected),
                f64::from(u8::from(stage_count)),
            ],
            Self::Missing { expected } => [3.0, 0.0, f64::from(expected), 0.0],
        }
    }

    fn from_header(header: &[f64]) -> Self {
        match exact_u32(header[0]) {
            0 => Self::Valid,
            1 => Self::DrawOverflow {
                forward_pass: exact_u32(header[1]),
                stage_id: exact_u32(header[2]),
                class: DrawClass::from_code(header[3]),
            },
            2 => Self::LayoutMismatch {
                local: exact_u32(header[1]),
                expected: exact_u32(header[2]),
                stage_count: header[3] > 0.0,
            },
            status => {
                debug_assert_eq!(status, 3, "unknown identity block status");
                Self::Missing {
                    expected: exact_u32(header[2]),
                }
            }
        }
    }

    fn failure(self, rank: usize, iteration: u64) -> Option<SddpError> {
        let detail = match self {
            Self::Valid => return None,
            Self::DrawOverflow {
                forward_pass,
                stage_id,
                class,
            } => format!(
                "forward pass {forward_pass}, stage {stage_id}: {} draw exceeds the u32 maximum",
                class.name()
            ),
            Self::LayoutMismatch {
                local,
                expected,
                stage_count: false,
            } => format!("{local} recorded passes where the gather expects {expected}"),
            Self::LayoutMismatch {
                local,
                expected,
                stage_count: true,
            } => format!(
                "a recorded pass visits another stage count than the study's ({local} passes, \
                 {expected} expected)"
            ),
            Self::Missing { expected } => {
                format!("no recorded identity for its {expected} passes")
            }
        };
        Some(SddpError::ForwardPassExport(
            ForwardPassExportError::WriteFailed {
                iteration,
                source: OutputError::serialization(
                    FORWARD_PASSES_ENTITY,
                    format!("rank {rank}: {detail}"),
                ),
            },
        ))
    }
}

fn wire_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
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
/// Every rank must call it for the same iteration, whatever its local pass count; every rank
/// enters the collective exactly once, its identity missing or unencodable included.
///
/// # Errors
///
/// [`ForwardPassExportError::WriteFailed`] at `iteration` on every rank, built from the
/// lowest-ranked poisoned block, when some rank's identity is missing, holds another pass or
/// stage count than the gather expects, or holds a draw index that does not fit `u32`;
/// [`SddpError::Communication`] if the gather fails on this rank.
pub(crate) fn gather_identity<C: Communicator>(
    local: Option<&RecordedIdentity>,
    iteration: u64,
    num_stages: usize,
    total_passes: usize,
    comm: &C,
    scratch: &mut IdentityGatherScratch,
) -> Result<Option<GatheredIdentity>, SddpError> {
    let stride = identity_stride(num_stages);
    let rank_passes = per_rank_counts(total_passes, comm.size());
    scratch.counts.clear();
    scratch.counts.extend(
        rank_passes
            .iter()
            .map(|&count| BLOCK_HEADER + count * stride),
    );
    scratch.displs.clear();
    scratch.displs.extend(prefix_displs(&scratch.counts));
    scratch.gathered.clear();
    scratch.gathered.resize(scratch.counts.iter().sum(), 0.0);

    encode_identity(
        local,
        num_stages,
        rank_passes[comm.rank()],
        &mut scratch.send,
    );
    debug_assert_eq!(scratch.send.len(), scratch.counts[comm.rank()]);

    comm.allgatherv(
        &scratch.send,
        &mut scratch.gathered,
        &scratch.counts,
        &scratch.displs,
    )?;

    if let Some(failure) = scratch
        .displs
        .iter()
        .enumerate()
        .find_map(|(rank, &displ)| {
            BlockStatus::from_header(&scratch.gathered[displ..displ + BLOCK_HEADER])
                .failure(rank, iteration)
        })
    {
        return Err(failure);
    }
    Ok((comm.rank() == 0).then(|| {
        decode_identity(
            &scratch.gathered,
            &scratch.counts,
            &scratch.displs,
            num_stages,
        )
    }))
}

/// Writes this rank's block of `BLOCK_HEADER + expected_passes * identity_stride(num_stages)`
/// values: every rank writes a full block, poisoned or not, so no peer waits in the gather.
fn encode_identity(
    local: Option<&RecordedIdentity>,
    num_stages: usize,
    expected_passes: usize,
    send: &mut Vec<f64>,
) {
    send.clear();
    send.extend([0.0; BLOCK_HEADER]);
    let status = match local {
        None => BlockStatus::Missing {
            expected: wire_count(expected_passes),
        },
        Some(local) => match layout_status(local, num_stages, expected_passes) {
            BlockStatus::Valid => encode_passes(local, send),
            mismatch => mismatch,
        },
    };
    if status != BlockStatus::Valid {
        send.truncate(BLOCK_HEADER);
        send.resize(
            BLOCK_HEADER + expected_passes * identity_stride(num_stages),
            0.0,
        );
    }
    send[..BLOCK_HEADER].copy_from_slice(&status.header());
}

fn layout_status(
    local: &RecordedIdentity,
    num_stages: usize,
    expected_passes: usize,
) -> BlockStatus {
    let mismatch = |stage_count| BlockStatus::LayoutMismatch {
        local: wire_count(local.passes.len()),
        expected: wire_count(expected_passes),
        stage_count,
    };
    if local.passes.len() != expected_passes {
        mismatch(false)
    } else if local
        .passes
        .iter()
        .any(|pass| pass.stages.len() != num_stages)
    {
        mismatch(true)
    } else {
        BlockStatus::Valid
    }
}

fn encode_passes(local: &RecordedIdentity, send: &mut Vec<f64>) -> BlockStatus {
    for pass in &local.passes {
        send.extend([
            f64::from(pass.forward_pass),
            if pass.probability.is_some() { 1.0 } else { 0.0 },
            pass.probability.unwrap_or(0.0),
            pass.cost,
        ]);
        for stage in &pass.stages {
            match encode_draws(&stage.draws) {
                Ok([inflow, load, ncs]) => send.extend([
                    f64::from(stage.stage_id),
                    f64::from(stage.node_id),
                    inflow,
                    load,
                    ncs,
                ]),
                Err(class) => {
                    return BlockStatus::DrawOverflow {
                        forward_pass: pass.forward_pass,
                        stage_id: stage.stage_id,
                        class,
                    };
                }
            }
        }
    }
    BlockStatus::Valid
}

fn encode_draws(draws: &ClassDraws) -> Result<[f64; 3], DrawClass> {
    Ok([
        encode_draw(DrawClass::Inflow, draws.inflow)?,
        encode_draw(DrawClass::Load, draws.load)?,
        encode_draw(DrawClass::Ncs, draws.ncs)?,
    ])
}

fn encode_draw(class: DrawClass, draw: Option<usize>) -> Result<f64, DrawClass> {
    match draw {
        None => Ok(ABSENT_DRAW),
        Some(draw) => u32::try_from(draw).map(f64::from).map_err(|_| class),
    }
}

fn decode_identity(
    gathered: &[f64],
    counts: &[usize],
    displs: &[usize],
    num_stages: usize,
) -> GatheredIdentity {
    let stride = identity_stride(num_stages);
    let num_passes: usize = counts
        .iter()
        .map(|count| (count - BLOCK_HEADER) / stride)
        .sum();
    let mut paths = Vec::with_capacity(num_passes * num_stages);
    let mut summary = Vec::with_capacity(num_passes);
    for (&count, &displ) in counts.iter().zip(displs) {
        let block = &gathered[displ + BLOCK_HEADER..displ + count];
        debug_assert_eq!(block.len() % stride, 0);
        for pass in block.chunks_exact(stride) {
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
    use std::num::NonZeroUsize;

    use novomodelo_core::SystemBuilder;
    use novomodelo_stochastic::ClassDraws;

    use std::any::Any;
    use std::panic::AssertUnwindSafe;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::SyncSender;
    use std::sync::{Arc, Barrier};

    use novomodelo_comm::{
        CommData, CommError, Communicator, LocalBackend, ReduceOp, per_rank_counts,
    };
    use novomodelo_io::output::{ExportedIterations, ForwardPassPathRow, ForwardPassSummaryRow};

    use super::{
        ForwardPassExport, ForwardPassWriters, IdentityGatherScratch, RecordedIdentity,
        RecordedPass, RecordedStage, encode_identity, export_writer_count, exported_iterations,
        gather_identity,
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
                    duals: vec![],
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
    fn writers_write_each_pass_and_return_sorted_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let export = export_over(tmp.path());
        assert_eq!(export.iterations(), &RecordedIterations::All);
        assert_eq!(export.output_dir(), tmp.path());
        let (tx, writers) = export.spawn_writers(ITERATION, NonZeroUsize::MIN).unwrap();
        for forward_pass in [2, 0, 1] {
            tx.send(record(forward_pass)).unwrap();
        }
        drop(tx);

        let identity = writers.join().unwrap();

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
    fn writers_tee_each_record_before_writing() {
        let tmp = tempfile::tempdir().unwrap();
        let mut export = export_over(tmp.path());
        let tee = export.tee.start();
        let (tx, writers) = export.spawn_writers(ITERATION, NonZeroUsize::MIN).unwrap();
        let sent = [1, 0];
        for forward_pass in sent {
            tx.send(record(forward_pass)).unwrap();
        }
        drop(tx);

        writers.join().unwrap();

        let held = tee.lock().unwrap();
        assert_eq!(held.len(), sent.len());
        for (teed, forward_pass) in held.iter().zip(sent) {
            let fresh = record(forward_pass);
            assert_eq!(teed.iteration, fresh.iteration);
            assert_eq!(teed.forward_pass, fresh.forward_pass);
            assert_eq!(teed.probability, fresh.probability);
            assert_eq!(teed.draws, fresh.draws);
            assert_eq!(teed.result, fresh.result);
            assert!(
                tmp.path()
                    .join(format!(
                        "training/forward_passes/costs/iteration=0003/forward_pass={forward_pass:04}/data.parquet"
                    ))
                    .exists()
            );
        }
    }

    #[test]
    fn write_failure_closes_the_channel_and_joins_to_write_failed() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("training"), b"not a directory").unwrap();
        let export = export_over(tmp.path());
        let (tx, writers) = export.spawn_writers(ITERATION, NonZeroUsize::MIN).unwrap();

        let refused_at = (0..64).find(|&forward_pass| tx.send(record(forward_pass)).is_err());

        assert!(refused_at.is_some_and(|forward_pass| forward_pass >= 1));
        assert!(matches!(
            writers.join(),
            Err(SddpError::ForwardPassExport(
                ForwardPassExportError::WriteFailed { iteration: 3, .. }
            ))
        ));
    }

    #[test]
    fn iteration_above_u32_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let export = export_over(tmp.path());

        let refused = export.spawn_writers(u64::from(u32::MAX) + 1, NonZeroUsize::MIN);

        assert!(matches!(
            refused,
            Err(SddpError::ForwardPassExport(
                ForwardPassExportError::WriteFailed { .. }
            ))
        ));
    }

    fn spawn_with(
        export: &ForwardPassExport,
        writers: usize,
    ) -> (SyncSender<ForwardPassRecord>, ForwardPassWriters) {
        export
            .spawn_writers(ITERATION, NonZeroUsize::new(writers).expect("k > 0"))
            .unwrap()
    }

    fn plant_failure(output_dir: &std::path::Path, forward_pass: u32) {
        let costs = output_dir.join("training/forward_passes/costs/iteration=0003");
        fs::create_dir_all(&costs).unwrap();
        fs::write(
            costs.join(format!("forward_pass={forward_pass:04}")),
            b"not a directory",
        )
        .unwrap();
    }

    fn files_named(dir: &std::path::Path, name: &str) -> usize {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .map(|path| {
                if path.is_dir() {
                    files_named(&path, name)
                } else {
                    usize::from(path.file_name().is_some_and(|file| file == name))
                }
            })
            .sum()
    }

    fn assert_identity_of_first(identity: &RecordedIdentity, count: u32) {
        let expected = RecordedIdentity {
            passes: (0..count)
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
        assert_eq!(identity, &expected);
        for (pass, forward_pass) in identity.passes.iter().zip(0..) {
            assert_eq!(pass.cost.to_bits(), sent_cost(forward_pass).to_bits());
        }
    }

    fn forward_passes_of(records: &[ForwardPassRecord]) -> Vec<u32> {
        records.iter().map(|record| record.forward_pass).collect()
    }

    fn panic_message(join: impl FnOnce() -> Result<RecordedIdentity, SddpError>) -> String {
        let payload = std::panic::catch_unwind(AssertUnwindSafe(join))
            .expect_err("join must resume the writer panic");
        payload
            .downcast_ref::<String>()
            .expect("a formatted panic carries a String payload")
            .clone()
    }

    #[test]
    fn export_writer_count_follows_threads_up_to_the_cap() {
        for (threads, expected) in [(0, 1), (1, 1), (4, 4), (8, 8), (9, 8), (96, 8)] {
            assert_eq!(export_writer_count(threads).get(), expected);
        }
    }

    #[test]
    fn several_writers_merge_identity_in_forward_pass_order() {
        let tmp = tempfile::tempdir().unwrap();
        let mut export = export_over(tmp.path());
        export.tee.rendezvous = Some(Arc::new(Barrier::new(4)));
        let tee = export.tee.start();
        let (tx, writers) = spawn_with(&export, 4);
        let sent = [15, 3, 9, 0, 12, 6, 1, 14, 4, 11, 2, 8, 13, 5, 10, 7];
        for forward_pass in sent {
            tx.send(record(forward_pass)).unwrap();
        }
        drop(tx);

        let identity = writers.join().unwrap();

        assert_identity_of_first(&identity, 16);
        assert_eq!(forward_passes_of(&tee.lock().unwrap()), sent);
    }

    #[test]
    fn one_failed_pass_refuses_later_sends_and_joins_to_write_failed() {
        let tmp = tempfile::tempdir().unwrap();
        plant_failure(tmp.path(), 5);
        let export = export_over(tmp.path());
        let (tx, writers) = spawn_with(&export, 4);

        let refused_at = (0..256).find(|&forward_pass| tx.send(record(forward_pass)).is_err());

        assert!(refused_at.is_some_and(|forward_pass| forward_pass > 5));
        assert!(matches!(
            writers.join(),
            Err(SddpError::ForwardPassExport(
                ForwardPassExportError::WriteFailed { iteration: 3, .. }
            ))
        ));
    }

    #[test]
    fn writer_panic_stops_the_pool_and_resumes_on_join() {
        let tmp = tempfile::tempdir().unwrap();
        let mut export = export_over(tmp.path());
        export.tee.panic_at = Some(2);
        let (tx, writers) = spawn_with(&export, 4);

        let refused_at = (0..256).find(|&forward_pass| tx.send(record(forward_pass)).is_err());

        assert!(refused_at.is_some_and(|forward_pass| forward_pass > 2));
        assert!(panic_message(|| writers.join()).contains("writer panic at forward pass 2"));
    }

    #[test]
    fn writer_panic_outranks_a_write_failure_in_the_same_iteration() {
        let tmp = tempfile::tempdir().unwrap();
        plant_failure(tmp.path(), 5);
        let mut export = export_over(tmp.path());
        export.tee.rendezvous = Some(Arc::new(Barrier::new(2)));
        export.tee.panic_at = Some(6);
        let (tx, writers) = spawn_with(&export, 2);
        tx.send(record(5)).unwrap();
        tx.send(record(6)).unwrap();
        drop(tx);

        assert!(panic_message(|| writers.join()).contains("writer panic at forward pass 6"));
    }

    #[test]
    fn every_record_is_written_exactly_once_with_several_writers() {
        let tmp = tempfile::tempdir().unwrap();
        let mut export = export_over(tmp.path());
        export.tee.rendezvous = Some(Arc::new(Barrier::new(4)));
        let tee = export.tee.start();
        let (tx, writers) = spawn_with(&export, 4);
        for forward_pass in 0..64 {
            tx.send(record(forward_pass)).unwrap();
        }
        drop(tx);

        let identity = writers.join().unwrap();

        let mut teed = forward_passes_of(&tee.lock().unwrap());
        assert_eq!(teed.len(), 64);
        teed.sort_unstable();
        teed.dedup();
        assert_eq!(teed, (0..64).collect::<Vec<_>>());
        assert_identity_of_first(&identity, 64);
        let costs = tmp
            .path()
            .join("training/forward_passes/costs/iteration=0003");
        assert_eq!(fs::read_dir(&costs).unwrap().count(), 64);
        for forward_pass in 0..64 {
            let files: Vec<String> =
                fs::read_dir(costs.join(format!("forward_pass={forward_pass:04}")))
                    .unwrap()
                    .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                    .collect();
            assert_eq!(files, ["data.parquet"]);
        }
        assert_eq!(files_named(tmp.path(), "data.parquet.tmp"), 0);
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

        let gathered = gather_identity(Some(&local), ITERATION, 2, 2, &LocalBackend, &mut scratch)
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
        let global = global_buffer([Some(&rank_0), Some(&rank_1)], num_stages, 3);

        let root = TwoRankGather::at_rank(0, global.clone());
        let gathered = gather_identity(
            Some(&rank_0),
            ITERATION,
            num_stages,
            3,
            &root,
            &mut IdentityGatherScratch::default(),
        )
        .unwrap()
        .expect("rank 0 decodes the gather");
        let peer = TwoRankGather::at_rank(1, global);
        let on_peer = gather_identity(
            Some(&rank_1),
            ITERATION,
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

    fn global_buffer(
        ranks: [Option<&RecordedIdentity>; 2],
        num_stages: usize,
        total_passes: usize,
    ) -> Vec<f64> {
        let mut global = Vec::new();
        let mut block = Vec::new();
        for (identity, expected) in ranks.into_iter().zip(per_rank_counts(total_passes, 2)) {
            encode_identity(identity, num_stages, expected, &mut block);
            global.extend_from_slice(&block);
        }
        global
    }

    const POISONED_ITERATION: u64 = 7;

    fn poisoned_on_both_ranks(
        ranks: [Option<&RecordedIdentity>; 2],
        num_stages: usize,
        total_passes: usize,
    ) -> String {
        let global = global_buffer(ranks, num_stages, total_passes);
        let errors: Vec<SddpError> = ranks
            .into_iter()
            .enumerate()
            .map(|(rank, local)| {
                let comm = TwoRankGather::at_rank(rank, global.clone());
                let outcome = gather_identity(
                    local,
                    POISONED_ITERATION,
                    num_stages,
                    total_passes,
                    &comm,
                    &mut IdentityGatherScratch::default(),
                );
                assert_eq!(comm.calls.load(Ordering::Relaxed), 1);
                outcome.expect_err("a poisoned block fails every rank")
            })
            .collect();
        for error in &errors {
            assert!(matches!(
                error,
                SddpError::ForwardPassExport(ForwardPassExportError::WriteFailed {
                    iteration: POISONED_ITERATION,
                    ..
                })
            ));
        }
        assert_eq!(format!("{:?}", errors[0]), format!("{:?}", errors[1]));
        format!("{:?}", errors[0])
    }

    #[test]
    fn oversized_draw_poisons_every_rank_after_one_collective() {
        let mut overflowing = two_stage_pass(0, None, 1.0);
        overflowing.stages[1].draws.load = Some(usize::MAX);
        let rank_0 = RecordedIdentity {
            passes: vec![overflowing, two_stage_pass(1, None, 2.0)],
        };
        let rank_1 = RecordedIdentity {
            passes: vec![two_stage_pass(2, None, 3.0)],
        };

        let message = poisoned_on_both_ranks([Some(&rank_0), Some(&rank_1)], 2, 3);

        assert!(message.contains("rank 0"), "{message}");
        assert!(message.contains("forward pass 0, stage 1"), "{message}");
        assert!(message.contains("load draw"), "{message}");
        assert!(!message.contains(&usize::MAX.to_string()), "{message}");
    }

    #[test]
    fn missing_identity_poisons_every_rank_after_one_collective() {
        let rank_0 = RecordedIdentity {
            passes: vec![two_stage_pass(0, None, 1.0), two_stage_pass(1, None, 2.0)],
        };

        let message = poisoned_on_both_ranks([Some(&rank_0), None], 2, 3);

        assert!(message.contains("rank 1"), "{message}");
        assert!(message.contains("no recorded identity"), "{message}");
    }

    #[test]
    fn pass_count_mismatch_poisons_every_rank_after_one_collective() {
        let rank_0 = RecordedIdentity {
            passes: vec![two_stage_pass(0, None, 1.0)],
        };
        let rank_1 = RecordedIdentity {
            passes: vec![two_stage_pass(2, None, 3.0)],
        };

        let message = poisoned_on_both_ranks([Some(&rank_0), Some(&rank_1)], 2, 3);

        assert!(message.contains("rank 0"), "{message}");
        assert!(
            message.contains("1 recorded passes where the gather expects 2"),
            "{message}"
        );
    }
}
