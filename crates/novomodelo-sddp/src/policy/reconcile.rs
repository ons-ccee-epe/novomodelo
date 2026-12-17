//! Boundary-policy coefficient reconciliation: per-target-slot rebind
//! operations that map a source cut's coefficients onto a target manifest of
//! possibly different shape than `source`.
//!
//! Storage and inflow-lag are the state's must-correspond core: a target slot
//! of either family with no source counterpart is [`RebindOp::Reject`] — the
//! entity (`entity_type`/`entity_id`) is never relaxed, only matched exactly.
//! Inflow-lag additionally validates a matched slot's `reference_date`
//! ([`resolve_inflow_lag`]), so identity alone does not guarantee a `Copy`.
//! Only a forward-dated family's calendar `subindex` is relaxed, by
//! [`resolve_by_interval_overlap`].
//!
//! Strict-superset guarantee: when every storage/lag/unclassified target slot
//! has a same-identity source counterpart and every forward-family slot is
//! still sentinel-dated — the shape an already target-aligned, pre-fan-out
//! boundary policy has — the rebind reproduces the source cut's own
//! coefficients bit-for-bit, the sentinel slots' `Zero` included: a masked
//! state dimension's source coefficient is itself always `0.0`.

use std::collections::HashMap;
use std::fmt;

use chrono::NaiveDate;
use novomodelo_core::AnticipatedCommitmentHistory;
use novomodelo_core::EntityId;
use novomodelo_core::EntityLabel;
use novomodelo_core::Hydro;
use novomodelo_core::hydro_label;
use novomodelo_io::ENTITY_SLOT_DATE_SENTINEL;
use novomodelo_io::EntitySlot;
use novomodelo_io::OwnedPolicyCutRecord;
use novomodelo_io::StateFamily;
use novomodelo_io::config::RawSamplingScheme;
use novomodelo_io::decode_slot_date;
use serde::Serialize;

use crate::SddpError;
use crate::validation_reason::{ReconcileReason, ValidationReason};

/// Tolerance (hours) for treating a target slot's covered-month overlap as
/// exactly `H_w` — the `Blend`-vs-`Renormalize` dividing line. Calendar-day
/// arithmetic converted to hours is exact in `f64` for any realistic
/// horizon, so this only absorbs a multi-term summation's rounding, never
/// masks a genuine gap.
const COVERAGE_TOLERANCE_HOURS: f64 = 1e-6;

/// One reconciliation operation, producing one target-manifest slot's
/// coefficient from a source cut's coefficients.
///
/// [`build_rebind`] assigns exactly one op per target slot; [`rebind_cut`]
/// applies the assignment to a source cut.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RebindOp {
    /// Take the source coefficient at this position verbatim.
    Copy(usize),
    /// Take the receiving hydro's source storage coefficient at this position verbatim.
    FillFromStorage(usize),
    /// No source coefficient applies (no counterpart, a structural pad, or an
    /// in-study delivery); the coefficient is `0.0`.
    Zero,
    /// An hours-weighted blend of source positions: [`rebind_cut`] applies
    /// `Σ cut.coefficients[p] · w` over the `(source_position, weight)`
    /// terms, whose weights [`resolve_by_interval_overlap`] owns.
    Blend(Vec<(usize, f64)>),
    /// A [`Self::Blend`] whose weights are additionally scaled by
    /// `H_w / Σ_covered overlap` so a partially covered target slot
    /// replicates the covered intervals' density across its uncovered span
    /// instead of deflating it with an implicit `0.0` term.
    Renormalize(Vec<(usize, f64)>),
    /// The target slot cannot be resolved from `source`. A sentinel:
    /// [`build_rebind`] converts this into an [`SddpError::Validation`]
    /// rather than returning it, so it never appears in a successfully built
    /// op vector.
    Reject {
        /// Why the slot cannot be resolved.
        reason: RejectReason,
    },
}

/// Why a target slot is rejected.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RejectReason {
    /// A user-facing reconciliation refusal.
    Reconcile(ReconcileReason),
    /// An internal invariant failure.
    Internal(String),
}

impl From<RejectReason> for ValidationReason {
    fn from(reason: RejectReason) -> Self {
        match reason {
            RejectReason::Reconcile(reason) => Self::Reconcile(reason),
            RejectReason::Internal(text) => Self::Internal(text),
        }
    }
}

impl fmt::Display for RejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reconcile(reason) => fmt::Display::fmt(reason, f),
            Self::Internal(text) => f.write_str(text),
        }
    }
}

/// `(entity_type, entity_id, subindex)` — the identity a reconciliation join
/// keys on.
pub(crate) type SlotKey = (u8, i32, u32);

fn slot_key(slot: &EntitySlot) -> SlotKey {
    (slot.entity_type, slot.entity_id, slot.subindex)
}

/// One [`SlotKey`] -> source position index, built once per `source`
/// manifest and shared by [`build_rebind`]'s identity-keyed resolution arms
/// and the topology-subset pre-check that runs ahead of it — the same
/// `source` manifest, so both consumers read one hashing of it.
pub(crate) fn build_identity_index(source: &[EntitySlot]) -> HashMap<SlotKey, usize> {
    source
        .iter()
        .enumerate()
        .map(|(pos, slot)| (slot_key(slot), pos))
        .collect()
}

/// One forward-family source slot's decoded delivery/arrival interval and its
/// position in `source`.
#[derive(Debug)]
pub(crate) struct SourceInterval {
    source_pos: usize,
    start: NaiveDate,
    end: NaiveDate,
    hours: f64,
}

/// `(entity_type, entity_id)` — the forward-family fan-out join key, shared
/// by `AnticipatedThermalState` and `HydroTransitBucket`. The family byte
/// keeps the two families' entries disjoint in
/// [`build_source_interval_index`]'s map, so one index serves both without a
/// discriminator parameter.
pub(crate) type SourceKey = (u8, i32);

/// Positive `[start, end)` span in hours; `0.0` for a degenerate or
/// backwards interval (`end <= start`), never a negative value.
fn positive_hours(start: NaiveDate, end: NaiveDate) -> f64 {
    if end <= start {
        return 0.0;
    }
    let days = u32::try_from((end - start).num_days()).unwrap_or(0);
    f64::from(days) * 24.0
}

/// Hours of overlap between two `[start, end)` calendar intervals; `0.0` when
/// they do not intersect.
pub(crate) fn overlap_hours(a: (NaiveDate, NaiveDate), b: (NaiveDate, NaiveDate)) -> f64 {
    positive_hours(a.0.max(b.0), a.1.min(b.1))
}

/// Index every LIVE (non-sentinel) forward-family source slot by its owning
/// [`SourceKey`], decoding the `[start, end)` span from the slot's own
/// `interval_start`/`interval_end` rather than reconstructing a month anchor.
///
/// # Errors
///
/// Returns [`SddpError::Validation`], naming the slot's identity and the raw
/// values, if a live forward-family source slot's
/// `interval_start`/`interval_end` fails to decode, or decodes to a
/// non-positive span.
pub(crate) fn build_source_interval_index(
    source: &[EntitySlot],
) -> Result<HashMap<SourceKey, Vec<SourceInterval>>, SddpError> {
    let mut index: HashMap<SourceKey, Vec<SourceInterval>> = HashMap::new();
    for (pos, slot) in source.iter().enumerate() {
        let is_forward_family = slot.entity_type == StateFamily::AnticipatedThermalState.code()
            || slot.entity_type == StateFamily::HydroTransitBucket.code();
        if !is_forward_family || slot.interval_start == ENTITY_SLOT_DATE_SENTINEL {
            continue;
        }
        let Some(start) = decode_slot_date(slot.interval_start) else {
            return Err(SddpError::from(ValidationReason::Reconcile(
                ReconcileReason::SourceIntervalStartUndecodable {
                    entity_id: slot.entity_id,
                    subindex: slot.subindex,
                    interval_start: slot.interval_start,
                },
            )));
        };
        let Some(end) = decode_slot_date(slot.interval_end) else {
            return Err(SddpError::from(ValidationReason::Reconcile(
                ReconcileReason::SourceIntervalEndUndecodable {
                    entity_id: slot.entity_id,
                    subindex: slot.subindex,
                    interval_end: slot.interval_end,
                },
            )));
        };
        let hours = positive_hours(start, end);
        if hours <= 0.0 {
            return Err(SddpError::from(ValidationReason::Reconcile(
                ReconcileReason::SourceIntervalNonPositive {
                    entity_id: slot.entity_id,
                    subindex: slot.subindex,
                    interval_start: slot.interval_start,
                    interval_end: slot.interval_end,
                },
            )));
        }
        index
            .entry((slot.entity_type, slot.entity_id))
            .or_default()
            .push(SourceInterval {
                source_pos: pos,
                start,
                end,
                hours,
            });
    }
    Ok(index)
}

/// The boundary intercept-fold vector `(source_pos, factor)` pricing a study's
/// fixed post-horizon commitments, reusing [`resolve_by_interval_overlap`]'s
/// per-source-interval `÷H_m` distribute against each fixed window's declared
/// MW instead of a state dimension. A window overlapping no source interval
/// contributes nothing (mirrors [`RebindOp::Zero`], never an error), and only
/// non-zero factors are emitted — an empty vector is the byte-neutral
/// no-contribution case the intercept fold relies on. `source_index` is
/// [`build_source_interval_index`]'s output, built once by the caller and
/// shared with [`build_rebind`]/[`build_reconciliation_report`] so a source
/// slot's span is never read two different ways.
///
/// Determinism (D5): accumulates into a `source_pos`-indexed `Vec`, iterating
/// `fixed_windows` and each plant's `source_index` records in given order;
/// the sole map use is the index lookup, never a `HashMap` iteration. The
/// lookup key's family byte is load-bearing: it is the only thing that keeps
/// a transit slot sharing an `entity_id` with an anticipated slot out of the
/// fold, so the key must never collapse to the bare `entity_id`
/// (`boundary_fold_ignores_transit_slots_sharing_an_entity_id`).
pub(crate) fn build_boundary_fold(
    source: &[EntitySlot],
    fixed_windows: &[AnticipatedCommitmentHistory],
    source_index: &HashMap<SourceKey, Vec<SourceInterval>>,
) -> Vec<(usize, f64)> {
    let mut factor = vec![0.0_f64; source.len()];
    for window in fixed_windows {
        if window.value_mw == 0.0 {
            continue;
        }
        let key = (
            StateFamily::AnticipatedThermalState.code(),
            window.thermal_id.0,
        );
        let Some(intervals) = source_index.get(&key) else {
            continue;
        };
        for interval in intervals {
            let overlap = overlap_hours(
                (window.start_date, window.end_date),
                (interval.start, interval.end),
            );
            if overlap > 0.0 {
                factor[interval.source_pos] += (overlap / interval.hours) * window.value_mw;
            }
        }
    }
    factor
        .into_iter()
        .enumerate()
        .filter(|&(_, f)| f != 0.0)
        .collect()
}

/// Build one [`RebindOp`] per `target` slot, dispatched by family
/// ([`resolve_target_slot`]). `source_index` is
/// [`build_source_interval_index`]'s output and `identity_index` is
/// [`build_identity_index`]'s output, both built once by the caller and
/// shared with [`build_reconciliation_report`] (`source_index`) and the
/// topology-subset pre-check (`identity_index`) so a source slot's span or
/// identity is never read two different ways.
///
/// # Errors
///
/// Returns [`SddpError::Validation`] if a storage, inflow-lag, or
/// unclassified `target` slot has no `source` counterpart under identity
/// resolution, or a live forward-family `target` slot's
/// `interval_start`/`interval_end` fails to decode. A live forward-family
/// `target` slot whose interval ends at or before `boundary_date` is an
/// in-study delivery, resolved to [`RebindOp::Zero`] rather than rejected
/// (see [`resolve_by_interval_overlap`]).
pub(crate) fn build_rebind(
    source: &[EntitySlot],
    target: &[EntitySlot],
    boundary_date: NaiveDate,
    source_index: &HashMap<SourceKey, Vec<SourceInterval>>,
    identity_index: &HashMap<SlotKey, usize>,
    hydros: &[Hydro],
) -> Result<Vec<RebindOp>, SddpError> {
    let mut ops = Vec::with_capacity(target.len());
    for (i, slot) in target.iter().enumerate() {
        match resolve_target_slot(
            i,
            slot,
            source,
            identity_index,
            source_index,
            boundary_date,
            hydros,
        ) {
            RebindOp::Reject { reason } => {
                return Err(SddpError::from(ValidationReason::from(reason)));
            }
            op => ops.push(op),
        }
    }
    Ok(ops)
}

/// Dispatch one target slot to its family's resolution rule.
fn resolve_target_slot(
    i: usize,
    slot: &EntitySlot,
    source: &[EntitySlot],
    by_identity: &HashMap<SlotKey, usize>,
    source_index: &HashMap<SourceKey, Vec<SourceInterval>>,
    boundary_date: NaiveDate,
    hydros: &[Hydro],
) -> RebindOp {
    match slot.family() {
        Some(StateFamily::HydroStorage) => resolve_storage(slot, by_identity, hydros),
        Some(StateFamily::HydroInflowLag) => resolve_inflow_lag(slot, source, by_identity, hydros),
        Some(StateFamily::HydroTransitBucket) => resolve_by_interval_overlap(
            slot,
            boundary_date,
            source_index,
            QuantityClass::Volume,
            receiver_storage_fill(slot, by_identity),
        ),
        Some(StateFamily::AnticipatedThermalState) => resolve_by_interval_overlap(
            slot,
            boundary_date,
            source_index,
            QuantityClass::Rate,
            RebindOp::Zero,
        ),
        None => resolve_by_identity(i, slot, by_identity),
    }
}

/// How a dated forward-family coefficient splits across a target slot that
/// covers only part of a source interval, or spans several.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantityClass {
    /// A density (MW): the target inherits the source interval's per-hour
    /// value, weighted `overlap / H_source`.
    Rate,
    /// A held quantity (hm3): the target's coefficient is the hours-average
    /// of the source values it overlaps, weighted `overlap / H_target`.
    Volume,
}

/// `HydroStorage` resolution, by `(entity_type, entity_id)` identity. Through
/// [`load_boundary_cuts`](crate::policy::policy_load::load_boundary_cuts),
/// the `check_topology_subset` gate normally reports this condition first,
/// over every missing hydro at once; this arm remains the enforcement of
/// [`build_rebind`]'s own postcondition for a caller that invokes it
/// directly.
fn resolve_storage(
    slot: &EntitySlot,
    by_identity: &HashMap<SlotKey, usize>,
    hydros: &[Hydro],
) -> RebindOp {
    match by_identity.get(&slot_key(slot)) {
        Some(&pos) => RebindOp::Copy(pos),
        None => RebindOp::Reject {
            reason: RejectReason::Reconcile(ReconcileReason::StoragePlantNotPriced {
                hydro: hydro_label(hydros, EntityId(slot.entity_id)),
            }),
        },
    }
}

/// The receiving hydro's own source `HydroStorage` coefficient, for a transit
/// bucket the source never priced; `Zero` when the source lacks that storage.
fn receiver_storage_fill(slot: &EntitySlot, by_identity: &HashMap<SlotKey, usize>) -> RebindOp {
    by_identity
        .get(&slot_key(&EntitySlot::storage(slot.entity_id, true)))
        .map_or(RebindOp::Zero, |&pos| RebindOp::FillFromStorage(pos))
}

/// `HydroInflowLag` resolution, by `(entity_type, entity_id, subindex)`
/// identity, under the same `check_topology_subset` relationship as
/// [`resolve_storage`].
///
/// An identity hit is then validated on `reference_date`: the two raw `i32`
/// stamps, never decoded `NaiveDate`s — two undecodable stamps must not fold
/// into a spurious equality. Both dated and DIFFERENT rejects, naming the
/// hydro, the lag depth, and both dates — a "different past" diagnosis,
/// worded distinctly from the identity-miss reject above so the two failures,
/// which have different remedies, are never conflated. Either side at
/// `ENTITY_SLOT_DATE_SENTINEL` copies by identity regardless: the
/// [`reserve_boundary_inflow_lag_slots`](crate::policy_export::reserve_boundary_inflow_lag_slots)
/// bridge builds slots from a manifest and coefficients, never a calendar, so
/// it can only ever emit the sentinel.
///
/// Two wrong-but-compiling alternatives: rejecting whenever either side is
/// undated breaks that bridge, the only supported external-authoring path;
/// keying the join on `(hydro, reference_date)` instead of `(hydro,
/// lag-index)` would make every undated slot unjoinable, to guard against a
/// convention drift
/// [`build_stage_entity_manifest`](crate::policy_export::build_stage_entity_manifest)
/// already precludes as the sole owner of the 1-based `subindex` convention
/// on both sides.
fn resolve_inflow_lag(
    slot: &EntitySlot,
    source: &[EntitySlot],
    by_identity: &HashMap<SlotKey, usize>,
    hydros: &[Hydro],
) -> RebindOp {
    let Some(&pos) = by_identity.get(&slot_key(slot)) else {
        return RebindOp::Reject {
            reason: RejectReason::Reconcile(ReconcileReason::LagCoefficientMissing {
                hydro: hydro_label(hydros, EntityId(slot.entity_id)),
                depth: slot.subindex,
            }),
        };
    };

    let target_date = slot.reference_date;
    let source_date = source[pos].reference_date;
    let target_live = target_date != ENTITY_SLOT_DATE_SENTINEL;
    let source_live = source_date != ENTITY_SLOT_DATE_SENTINEL;

    match (target_live, source_live) {
        (true, true) if target_date == source_date => RebindOp::Copy(pos),
        (true, true) => RebindOp::Reject {
            reason: RejectReason::Reconcile(ReconcileReason::LagReferenceDateDiffers {
                hydro: hydro_label(hydros, EntityId(slot.entity_id)),
                depth: slot.subindex,
                boundary: render_reference_date(source_date),
                current: render_reference_date(target_date),
            }),
        },
        (false, _) | (_, false) => RebindOp::Copy(pos),
    }
}

/// Renders an [`EntitySlot::reference_date`] stamp for a reject message,
/// never for the equality comparison itself (that stays on the raw `i32` in
/// [`resolve_inflow_lag`]).
fn render_reference_date(raw: i32) -> String {
    decode_slot_date(raw).map_or_else(|| raw.to_string(), |d| d.to_string())
}

/// Forward-dated resolution shared by `AnticipatedThermalState` and
/// `HydroTransitBucket` target slots — the two families whose delivery/
/// arrival intervals, not `subindex` identity, determine which source
/// position(s) a target coefficient draws from. `subindex` plays no part in
/// the join for either family: two transit buckets of one downstream plant at
/// different maturity lags, or two anticipated ring slots of one thermal, are
/// told apart entirely by their disjoint intervals.
///
/// `interval_start == SENTINEL` (pre-fan-out padding) resolves to `Zero`. A
/// live interval that fails to decode (never expected past
/// `read_policy_checkpoint`'s date validation, but not ruled out by the type
/// system) is [`RebindOp::Reject`] — loud rather than silently `Zero`. A live
/// interval ending at or before `boundary_date` is an IN-STUDY delivery,
/// already discharged inside the study, and resolves to `Zero`, never a
/// reject: the terminal boundary FCF prices only post-study obligations, and
/// rejecting here aborts a legitimate boundary load the moment any
/// anticipated thermal delivers in-horizon (the `K = 0` sub-stage-lead case).
///
/// Under a shared stage calendar, a live interval reaching past
/// `boundary_date` always STARTS at or after it too, so none straddles the
/// boundary. That is asserted by a `debug_assert!` rather than enforced by
/// clipping to `[max(start, boundary_date), end)` — clipping adds machinery
/// for a case the calendar forbids and masks the producer bug the assertion
/// surfaces.
///
/// Such an interval fans out against `source_index`'s same-family intervals:
/// an entity with no source interval at all returns `on_source_miss` — the
/// receiving hydro's storage coefficient for a transit bucket, `Zero`
/// otherwise; an entity whose source intervals overlap none of the slot yields
/// `Zero`; full coverage yields [`RebindOp::Blend`]; partial
/// coverage (a boundary-edge slot straddling into unpriced time) yields
/// [`RebindOp::Renormalize`], extending the covered intervals over the full
/// slot instead of an implicit `0.0` deflation term. The weight follows
/// [`QuantityClass`]: `Rate` is
/// `overlap / H_source` (renormalized by `H_w / covered`), `Volume` is
/// `overlap / H_w` (renormalized to `overlap / covered`).
fn resolve_by_interval_overlap(
    slot: &EntitySlot,
    boundary_date: NaiveDate,
    source_index: &HashMap<SourceKey, Vec<SourceInterval>>,
    class: QuantityClass,
    on_source_miss: RebindOp,
) -> RebindOp {
    if slot.interval_start == ENTITY_SLOT_DATE_SENTINEL {
        return RebindOp::Zero;
    }
    let Some(start_w) = decode_slot_date(slot.interval_start) else {
        return RebindOp::Reject {
            reason: RejectReason::Reconcile(ReconcileReason::TargetIntervalStartUndecodable {
                entity_id: slot.entity_id,
                subindex: slot.subindex,
                interval_start: slot.interval_start,
            }),
        };
    };
    let Some(end_w) = decode_slot_date(slot.interval_end) else {
        return RebindOp::Reject {
            reason: RejectReason::Reconcile(ReconcileReason::TargetIntervalEndUndecodable {
                entity_id: slot.entity_id,
                subindex: slot.subindex,
                interval_end: slot.interval_end,
            }),
        };
    };

    if end_w <= boundary_date {
        return RebindOp::Zero;
    }
    debug_assert!(
        start_w >= boundary_date,
        "a live target forward-family interval reaching past the boundary date must start at or \
         after it under a shared stage calendar: [{start_w}, {end_w}) vs boundary {boundary_date}"
    );

    let h_w = positive_hours(start_w, end_w);
    if h_w <= 0.0 {
        return RebindOp::Zero;
    }
    let Some(intervals) = source_index.get(&(slot.entity_type, slot.entity_id)) else {
        return on_source_miss;
    };

    let mut terms = Vec::new();
    let mut covered = 0.0;
    for interval in intervals {
        let overlap = overlap_hours((start_w, end_w), (interval.start, interval.end));
        if overlap > 0.0 {
            terms.push((interval.source_pos, overlap, interval.hours));
            covered += overlap;
        }
    }
    if terms.is_empty() {
        return RebindOp::Zero;
    }

    let fully_covered = (h_w - covered).abs() <= COVERAGE_TOLERANCE_HOURS;
    match (class, fully_covered) {
        (QuantityClass::Rate, true) => RebindOp::Blend(
            terms
                .into_iter()
                .map(|(pos, overlap, hours)| (pos, overlap / hours))
                .collect(),
        ),
        (QuantityClass::Rate, false) => {
            let scale = h_w / covered;
            RebindOp::Renormalize(
                terms
                    .into_iter()
                    .map(|(pos, overlap, hours)| (pos, (overlap / hours) * scale))
                    .collect(),
            )
        }
        (QuantityClass::Volume, true) => RebindOp::Blend(
            terms
                .into_iter()
                .map(|(pos, overlap, _)| (pos, overlap / h_w))
                .collect(),
        ),
        (QuantityClass::Volume, false) => RebindOp::Renormalize(
            terms
                .into_iter()
                .map(|(pos, overlap, _)| (pos, overlap / covered))
                .collect(),
        ),
    }
}

/// Generic identity resolution: the default for any family without its own
/// arm. Unmatched rejects naming the target's own position and identity.
fn resolve_by_identity(
    i: usize,
    slot: &EntitySlot,
    by_identity: &HashMap<SlotKey, usize>,
) -> RebindOp {
    match by_identity.get(&slot_key(slot)) {
        Some(&pos) => RebindOp::Copy(pos),
        None => RebindOp::Reject {
            reason: RejectReason::Internal(format!(
                "target slot {i} (entity_type={}, entity_id={}, subindex={}) has no source \
                 counterpart",
                slot.entity_type, slot.entity_id, slot.subindex
            )),
        },
    }
}

/// Produce `rebind`'s target-aligned coefficient vector from one source cut.
///
/// `Blend` and `Renormalize` both apply their precomputed `(source_position,
/// weight)` terms identically — `Σ cut.coefficients[p] · w` — the
/// distribute-vs-renormalize distinction lives entirely in how
/// [`build_rebind`] computed the weights, never in this application.
///
/// # Panics
///
/// Panics if `rebind` contains a [`RebindOp::Reject`] — a [`build_rebind`]
/// postcondition violation: `build_rebind` converts every `Reject` into an
/// error before returning.
pub(crate) fn rebind_cut(cut: &OwnedPolicyCutRecord, rebind: &[RebindOp]) -> Vec<f64> {
    rebind
        .iter()
        .map(|op| match op {
            RebindOp::Copy(pos) | RebindOp::FillFromStorage(pos) => cut.coefficients[*pos],
            RebindOp::Zero => 0.0,
            RebindOp::Blend(terms) | RebindOp::Renormalize(terms) => terms
                .iter()
                .map(|&(pos, w)| cut.coefficients[pos] * w)
                .sum(),
            RebindOp::Reject { reason } => unreachable!(
                "build_rebind must convert Reject into an error before rebind_cut sees it: \
                 {reason}"
            ),
        })
        .collect()
}

/// `source` positions no op in `rebind` ever references, excluding a
/// structural pad ([`is_structural_pad`]) — the source-side counterpart to
/// [`classify_op`]'s target-side pad exclusion: a pad prices nothing, so an
/// unreferenced pad is not a genuinely dropped coefficient.
fn dropped_source_positions(source: &[EntitySlot], rebind: &[RebindOp]) -> Vec<usize> {
    let len = source.len();
    let mut referenced = vec![false; len];
    for op in rebind {
        match op {
            RebindOp::Copy(pos) | RebindOp::FillFromStorage(pos) => {
                if *pos < len {
                    referenced[*pos] = true;
                }
            }
            RebindOp::Blend(terms) | RebindOp::Renormalize(terms) => {
                for &(pos, _) in terms {
                    if pos < len {
                        referenced[pos] = true;
                    }
                }
            }
            RebindOp::Zero | RebindOp::Reject { .. } => {}
        }
    }
    referenced
        .into_iter()
        .enumerate()
        .filter_map(|(pos, was_referenced)| {
            (!was_referenced && !is_structural_pad(&source[pos])).then_some(pos)
        })
        .collect()
}

/// Human-readable name for a slot's state family — the single owner of every
/// family's rendered name.
fn family_label(family: Option<StateFamily>) -> &'static str {
    match family {
        Some(StateFamily::HydroStorage) => "storage",
        Some(StateFamily::HydroInflowLag) => "inflow-lag",
        Some(StateFamily::HydroTransitBucket) => "transit-bucket",
        Some(StateFamily::AnticipatedThermalState) => "anticipated",
        None => "other-identity",
    }
}

/// Per-family tally of one [`BoundaryReconciliationReport`]'s per-operation
/// classification ([`classify_op`]).
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct FamilyTally {
    /// Target slots resolved by [`RebindOp::Copy`].
    pub copy: usize,
    /// Target slots resolved by [`RebindOp::Blend`] or [`RebindOp::Renormalize`].
    pub fan_out: usize,
    /// The [`RebindOp::Renormalize`] subset of `fan_out`.
    pub straddling: usize,
    /// Target slots resolved by [`RebindOp::FillFromStorage`].
    pub filled_from_storage: usize,
    /// Target-only [`RebindOp::Zero`] slots, excluding a sentinel-dated anticipated or
    /// transit-bucket pad.
    pub default_zero: usize,
    /// This family's source positions no op references.
    pub dropped_source: usize,
}

/// Anticipated-family fan-out coverage.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct AnticipatedCoverage {
    /// Live, dated anticipated source slots contributing a decoded delivery interval.
    pub source_interval_count: usize,
}

/// One [`EntitySlot`]'s identity and dating, as rendered into
/// [`BoundaryReconciliationReport::dropped_source_slots`],
/// [`BoundaryReconciliationReport::straddling_slots`] and
/// [`BoundaryReconciliationReport::filled_from_storage_slots`].
#[derive(Debug, Clone, Serialize)]
pub struct SlotDetail {
    /// This slot's state family, via [`family_label`].
    pub family: &'static str,
    /// The owning entity's id.
    pub entity_id: i32,
    /// The slot's secondary index (per-family meaning is the caller's).
    pub subindex: u32,
    /// The slot's own `[start, end)` delivery/arrival span, decoded, for the
    /// two forward-dated families; `None` otherwise, including an
    /// undecodable stamp.
    pub interval: Option<(NaiveDate, NaiveDate)>,
    /// The slot's own reference date, decoded, for `HydroInflowLag`; `None`
    /// otherwise, including an undecodable stamp.
    pub reference_date: Option<NaiveDate>,
}

/// Builds `slot`'s [`SlotDetail`], decoding only the date field(s) `slot`'s
/// own family populates. A stamp that fails to decode yields `None`, never an
/// error — the report is a diagnostic and must never fail a load that
/// otherwise succeeded.
fn slot_detail(slot: &EntitySlot) -> SlotDetail {
    let family = slot.family();
    let interval = matches!(
        family,
        Some(StateFamily::AnticipatedThermalState | StateFamily::HydroTransitBucket)
    )
    .then(|| decode_slot_date(slot.interval_start).zip(decode_slot_date(slot.interval_end)))
    .flatten();
    let reference_date = matches!(family, Some(StateFamily::HydroInflowLag))
        .then(|| decode_slot_date(slot.reference_date))
        .flatten();
    SlotDetail {
        family: family_label(family),
        entity_id: slot.entity_id,
        subindex: slot.subindex,
        interval,
        reference_date,
    }
}

/// A hydro's PAR order that differs between the boundary source and the loading
/// study at a season the study reaches; `season` is the dense season ordinal,
/// the index into the checkpoint descriptor's `orders`, not the season id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ParOrderDifference {
    /// Hydro whose order differs.
    pub hydro_id: i32,
    /// Dense season ordinal.
    pub season: u32,
    /// Order the boundary source was fitted at.
    pub source_order: u32,
    /// Order the loading study declares.
    pub destination_order: u32,
}

/// The dropped-source counts of a superset boundary, per state family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupersetSummary {
    /// Dropped source slots, summed over the families.
    pub total: usize,
    /// The families with a non-zero dropped count and that count, in the fixed family
    /// order; `None` is the family of an identity no family claims.
    pub per_family: Vec<(Option<StateFamily>, usize)>,
}

impl fmt::Display for SupersetSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let per_family = self
            .per_family
            .iter()
            .map(|(family, count)| format!("{}: {count}", family_label(*family)))
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "{} source slot(s) price entities this study does not model ({per_family})",
            self.total
        )
    }
}

/// A superset boundary's dropped-source counts plus the dropped slots' source-study entity
/// ids per family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DroppedSourceDetail {
    /// The dropped-source counts.
    pub summary: SupersetSummary,
    /// One group per family with dropped slot details, in the order of
    /// [`SupersetSummary::per_family`].
    pub groups: Vec<DroppedSourceGroup>,
}

impl fmt::Display for DroppedSourceDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.summary)?;
        if self.groups.is_empty() {
            return Ok(());
        }
        let groups = self
            .groups
            .iter()
            .map(|group| {
                let name = family_label(group.family);
                let ids = group
                    .ids
                    .iter()
                    .map(i32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                match group.span {
                    Some((start, end)) => format!("{name} {ids} @ [{start}, {end})"),
                    None => format!("{name} {ids}"),
                }
            })
            .collect::<Vec<_>>()
            .join("; ");
        write!(f, "; source-study ids: {groups}")
    }
}

/// The dropped source slots of one state family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DroppedSourceGroup {
    /// The state family; `None` is the family of an identity no family claims.
    pub family: Option<StateFamily>,
    /// The source study's entity ids, sorted and deduplicated; the checkpoint holds no
    /// names.
    pub ids: Vec<i32>,
    /// The `[start, end)` span of the family's dated slots; `None` when none is dated.
    pub span: Option<(NaiveDate, NaiveDate)>,
}

/// The PAR-order differences a console shows: the count, the destination scheme and the
/// first pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParOrderDetail {
    /// Every hydro-season pair whose order differs.
    pub total: usize,
    /// The destination study's inflow sampling scheme, never `Some(External)`; `None` is
    /// an unknown scheme.
    pub scheme: Option<RawSamplingScheme>,
    /// The first pairs, each with its plant, in ascending `(hydro_id, season)`, up to the console
    /// cap.
    pub shown: Vec<(EntityLabel, ParOrderDifference)>,
    /// The pairs beyond `shown`.
    pub more: usize,
}

impl ParOrderDetail {
    /// The English console lines: the header, one line per shown pair, then the count of
    /// the pairs not shown.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        let scheme = match self.scheme {
            Some(RawSamplingScheme::InSample) => "in_sample",
            Some(RawSamplingScheme::OutOfSample) => "out_of_sample",
            Some(RawSamplingScheme::External) => "external",
            Some(RawSamplingScheme::Historical) => "historical",
            None => "unknown",
        };
        let mut lines = Vec::with_capacity(self.shown.len() + 2);
        lines.push(format!(
            "PAR order differs from the source at {} hydro-season pair(s); cuts loaded \
             unchanged (destination inflow scheme: {scheme})",
            self.total
        ));
        lines.extend(self.shown.iter().map(|(hydro, difference)| {
            format!(
                "  {hydro} season {}: source order {}, destination order {}",
                difference.season, difference.source_order, difference.destination_order
            )
        }));
        if self.more > 0 {
            lines.push(format!("... and {} more", self.more));
        }
        lines
    }
}

/// How a target transit bucket's coefficient was resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitBucketResolution {
    /// An hours-weighted blend of source buckets; a bucket carried over
    /// unchanged is one source at weight `1.0`.
    FanOut,
    /// A blend renormalized over a partially covered target bucket.
    Straddling,
    /// Taken from the receiving hydro's source storage slot.
    FilledFromStorage,
    /// No source applies; the coefficient is `0.0`.
    DefaultZero,
}

/// One source slot feeding a [`TransitBucketMappingEntry`], with the weight
/// applied to its coefficient.
#[derive(Debug, Clone, Serialize)]
pub struct TransitBucketSource {
    /// The source slot.
    pub slot: SlotDetail,
    /// The applied weight.
    pub weight: f64,
}

/// One target transit bucket's resolution, as rendered into
/// [`BoundaryReconciliationReport::transit_bucket_mapping`].
#[derive(Debug, Clone, Serialize)]
pub struct TransitBucketMappingEntry {
    /// The target bucket.
    pub target: SlotDetail,
    /// How its coefficient was resolved.
    pub resolution: TransitBucketResolution,
    /// The source slots and weights applied, in the op's term order; empty
    /// for [`TransitBucketResolution::DefaultZero`].
    pub sources: Vec<TransitBucketSource>,
}

/// The "which boundary policy we have + what got reconciled" diagnostic:
/// [`build_reconciliation_report`]'s pure per-family tally of one
/// `load_boundary_cuts` reconciliation.
#[derive(Debug, Clone, Default, Serialize)]
pub struct BoundaryReconciliationReport {
    /// `false` on the skipped (dimension-only) load path; `true` when rebind ran.
    pub reconciled: bool,
    /// `HydroStorage` tally.
    pub storage: FamilyTally,
    /// `HydroInflowLag` tally.
    pub inflow_lag: FamilyTally,
    /// `HydroTransitBucket` tally.
    pub transit_bucket: FamilyTally,
    /// `AnticipatedThermalState` tally.
    pub anticipated: FamilyTally,
    /// The anticipated family's fan-out coverage summary.
    pub anticipated_coverage: AnticipatedCoverage,
    /// Every family without its own reconcile arm (the identity-reject default).
    pub other_identity: FamilyTally,
    /// Every dropped source slot's own identity and dating, in ascending
    /// source position — [`dropped_source_positions`] made readable.
    pub dropped_source_slots: Vec<SlotDetail>,
    /// Every straddling ([`RebindOp::Renormalize`]) target slot's own
    /// identity and dating, in ascending target position.
    pub straddling_slots: Vec<SlotDetail>,
    /// Every [`RebindOp::FillFromStorage`] target slot's own identity and
    /// dating, in ascending target position.
    pub filled_from_storage_slots: Vec<SlotDetail>,
    /// Every hydro's PAR order that differs at a season the study reaches, in
    /// ascending `(hydro_id, season)`; serialized even when empty.
    pub par_order_differences: Vec<ParOrderDifference>,
    /// The destination study's training inflow sampling scheme, always
    /// serialized. Every load through `reconcile_boundary_policy` sets it, on the
    /// reconciled and the dimension-only path alike, so it is `null` only on a
    /// report no such load produced (`BoundaryReconciliationReport::default()`,
    /// such as a peer rank's broadcast report) or on a direct `load_boundary_cuts`
    /// caller whose request names no scheme.
    pub destination_inflow_scheme: Option<RawSamplingScheme>,
    /// One entry per non-pad `HydroTransitBucket` target slot, in ascending
    /// target position.
    pub transit_bucket_mapping: Vec<TransitBucketMappingEntry>,
}

impl BoundaryReconciliationReport {
    fn tally_mut(&mut self, family: Option<StateFamily>) -> &mut FamilyTally {
        match family {
            Some(StateFamily::HydroStorage) => &mut self.storage,
            Some(StateFamily::HydroInflowLag) => &mut self.inflow_lag,
            Some(StateFamily::HydroTransitBucket) => &mut self.transit_bucket,
            Some(StateFamily::AnticipatedThermalState) => &mut self.anticipated,
            None => &mut self.other_identity,
        }
    }

    fn families(&self) -> [(Option<StateFamily>, FamilyTally); 5] {
        [
            (Some(StateFamily::HydroStorage), self.storage),
            (Some(StateFamily::HydroInflowLag), self.inflow_lag),
            (Some(StateFamily::HydroTransitBucket), self.transit_bucket),
            (Some(StateFamily::AnticipatedThermalState), self.anticipated),
            (None, self.other_identity),
        ]
    }

    /// Every [`FamilyTally`] field summed across the families, shared with the
    /// CLI's own rendering.
    #[must_use]
    pub fn tally_totals(&self) -> FamilyTally {
        let families = self.families();
        FamilyTally {
            copy: families.iter().map(|(_, t)| t.copy).sum(),
            fan_out: families.iter().map(|(_, t)| t.fan_out).sum(),
            straddling: families.iter().map(|(_, t)| t.straddling).sum(),
            filled_from_storage: families.iter().map(|(_, t)| t.filled_from_storage).sum(),
            default_zero: families.iter().map(|(_, t)| t.default_zero).sum(),
            dropped_source: families.iter().map(|(_, t)| t.dropped_source).sum(),
        }
    }

    /// One-line reconciliation summary: the dimension-only notice on the skip
    /// path, otherwise the totals the study mapped across every family; the
    /// dropped source slots are [`Self::dropped_source_line`].
    #[must_use]
    pub fn summary_line(&self) -> String {
        if !self.reconciled {
            return "boundary reconciliation: dimension-only load (entity manifest absent); no \
                    per-family tally"
                .to_string();
        }
        let totals = self.tally_totals();
        format!(
            "boundary reconciliation: {} copied, {} mapped by date, {} filled from storage, {} \
             defaulted to 0.0",
            totals.copy, totals.fan_out, totals.filled_from_storage, totals.default_zero
        )
    }

    /// The dropped-source counts behind a superset boundary (a source pricing
    /// state this study does not model), or `None` when every family's count
    /// is zero. Carries no framing and no per-slot examples — the caller
    /// supplies the framing.
    #[must_use]
    pub fn superset_summary(&self) -> Option<SupersetSummary> {
        let per_family: Vec<_> = self
            .families()
            .into_iter()
            .filter(|(_, tally)| tally.dropped_source > 0)
            .map(|(family, tally)| (family, tally.dropped_source))
            .collect();
        if per_family.is_empty() {
            return None;
        }
        let total = per_family.iter().map(|(_, count)| count).sum();
        Some(SupersetSummary { total, per_family })
    }

    /// [`Self::superset_summary`] with the dropped slots' source-study entity ids per
    /// family and the span of the delivery intervals of the families that carry one; `None`
    /// when nothing is dropped.
    #[must_use]
    pub fn dropped_source_detail(&self) -> Option<DroppedSourceDetail> {
        let summary = self.superset_summary()?;
        let groups = self
            .families()
            .into_iter()
            .filter_map(|(family, _)| {
                let name = family_label(family);
                let slots = || {
                    self.dropped_source_slots
                        .iter()
                        .filter(|slot| slot.family == name)
                };
                let mut ids: Vec<i32> = slots().map(|slot| slot.entity_id).collect();
                if ids.is_empty() {
                    return None;
                }
                ids.sort_unstable();
                ids.dedup();
                let span = slots()
                    .filter_map(|slot| slot.interval)
                    .reduce(|(start, end), (s, e)| (start.min(s), end.max(e)));
                Some(DroppedSourceGroup { family, ids, span })
            })
            .collect();
        Some(DroppedSourceDetail { summary, groups })
    }

    /// The English rendering of [`Self::dropped_source_detail`].
    #[must_use]
    pub fn dropped_source_line(&self) -> Option<String> {
        self.dropped_source_detail()
            .map(|detail| detail.to_string())
    }

    /// Per-family reconciliation breakdown, the anticipated coverage line,
    /// then the capped `dropped:`/`straddling:`/`filled:` slot lines — the verbose
    /// detail behind [`Self::summary_line`]. Empty on the dimension-only skip
    /// path.
    #[must_use]
    pub fn detail_lines(&self) -> Vec<String> {
        if !self.reconciled {
            return Vec::new();
        }
        let families = self.families();
        let mut lines = Vec::with_capacity(families.len() + 1 + 3 * (DETAIL_LINES_SLOT_CAP + 1));
        for (family, tally) in families {
            let name = family_label(family);
            lines.push(format!(
                "{name}: COPY={}, FAN-OUT={}, FILLED={}, DEFAULT-0.0={}, DROP={}",
                tally.copy,
                tally.fan_out,
                tally.filled_from_storage,
                tally.default_zero,
                tally.dropped_source
            ));
        }
        lines.push(format!(
            "anticipated: {} source delivery intervals fanned to {} target slots ({} \
             straddling, overlap-blended), {} months defaulted",
            self.anticipated_coverage.source_interval_count,
            self.anticipated.fan_out,
            self.anticipated.straddling,
            self.anticipated.default_zero
        ));
        push_capped_lines(&mut lines, &self.dropped_source_slots, |detail| {
            slot_detail_line("dropped", detail)
        });
        push_capped_lines(&mut lines, &self.straddling_slots, |detail| {
            slot_detail_line("straddling", detail)
        });
        push_capped_lines(&mut lines, &self.filled_from_storage_slots, |detail| {
            slot_detail_line("filled", detail)
        });
        lines
    }

    /// The PAR-order difference count with a capped sample of the pairs, `None`
    /// when none differ or under the `external` scheme, whose lags are state, so
    /// the console omits them and the report keeps them; independent of
    /// `reconciled`. `hydros` are the study's plants, by which a pair names its plant; a plant
    /// not among them is cited by id alone.
    #[must_use]
    pub fn par_order_detail(&self, hydros: &[Hydro]) -> Option<ParOrderDetail> {
        if self.par_order_differences.is_empty()
            || self.destination_inflow_scheme == Some(RawSamplingScheme::External)
        {
            return None;
        }
        let total = self.par_order_differences.len();
        let shown: Vec<_> = self
            .par_order_differences
            .iter()
            .take(DETAIL_LINES_SLOT_CAP)
            .map(|&difference| {
                (
                    hydro_label(hydros, EntityId(difference.hydro_id)),
                    difference,
                )
            })
            .collect();
        Some(ParOrderDetail {
            total,
            scheme: self.destination_inflow_scheme,
            more: total - shown.len(),
            shown,
        })
    }

    /// The English rendering of [`Self::par_order_detail`]; empty when it is `None`.
    #[must_use]
    pub fn par_order_difference_lines(&self, hydros: &[Hydro]) -> Vec<String> {
        self.par_order_detail(hydros)
            .map_or_else(Vec::new, |detail| detail.lines())
    }
}

/// Per-list rendering cap of [`BoundaryReconciliationReport::detail_lines`] and
/// [`BoundaryReconciliationReport::par_order_detail`] — a
/// terminal-rendering concern only; the report's own vectors stay uncapped.
const DETAIL_LINES_SLOT_CAP: usize = 5;

/// Renders `items`' first [`DETAIL_LINES_SLOT_CAP`] entries, appending a
/// `"... and N more"` line past the cap.
fn push_capped_lines<T>(lines: &mut Vec<String>, items: &[T], render: impl Fn(&T) -> String) {
    lines.extend(items.iter().take(DETAIL_LINES_SLOT_CAP).map(&render));
    if items.len() > DETAIL_LINES_SLOT_CAP {
        lines.push(format!(
            "... and {} more",
            items.len() - DETAIL_LINES_SLOT_CAP
        ));
    }
}

fn slot_detail_line(prefix: &str, detail: &SlotDetail) -> String {
    let date_clause = match (detail.interval, detail.reference_date) {
        (Some((start, end)), _) => format!(" @ [{start}, {end})"),
        (None, Some(reference_date)) => format!(" @ {reference_date}"),
        (None, None) => String::new(),
    };
    format!(
        "{prefix}: {} {}/{}{date_clause}",
        detail.family, detail.entity_id, detail.subindex
    )
}

/// A sentinel-interval forward-family slot — the ring buffer's structural
/// pad: it carries no delivery or arrival and prices nothing, so it is
/// excluded from both [`classify_op`]'s target-side `default_zero` tally and
/// [`dropped_source_positions`]'s source-side `dropped_source` tally.
fn is_structural_pad(slot: &EntitySlot) -> bool {
    let is_forward_family = matches!(
        slot.family(),
        Some(StateFamily::AnticipatedThermalState | StateFamily::HydroTransitBucket)
    );
    is_forward_family && slot.interval_start == ENTITY_SLOT_DATE_SENTINEL
}

/// Classify one target slot's `(op, slot)` into `tally`. A `Zero` on a
/// structural pad ([`is_structural_pad`]) is excluded from every tally.
fn classify_op(op: &RebindOp, slot: &EntitySlot, tally: &mut FamilyTally) {
    match op {
        RebindOp::Copy(_) => tally.copy += 1,
        RebindOp::FillFromStorage(_) => tally.filled_from_storage += 1,
        RebindOp::Blend(_) => tally.fan_out += 1,
        RebindOp::Renormalize(_) => {
            tally.fan_out += 1;
            tally.straddling += 1;
        }
        RebindOp::Zero => {
            if !is_structural_pad(slot) {
                tally.default_zero += 1;
            }
        }
        RebindOp::Reject { reason } => unreachable!(
            "build_rebind must convert Reject into an error before build_reconciliation_report \
             sees it: {reason}"
        ),
    }
}

fn source_entry(source: &[EntitySlot], pos: usize, weight: f64) -> TransitBucketSource {
    TransitBucketSource {
        slot: slot_detail(&source[pos]),
        weight,
    }
}

fn transit_mapping_entry(
    slot: &EntitySlot,
    op: &RebindOp,
    source: &[EntitySlot],
) -> TransitBucketMappingEntry {
    let (resolution, sources) = match op {
        RebindOp::Copy(_) => unreachable!(
            "build_rebind resolves a transit bucket by interval overlap, which never yields Copy"
        ),
        RebindOp::Blend(terms) => (
            TransitBucketResolution::FanOut,
            terms
                .iter()
                .map(|&(pos, weight)| source_entry(source, pos, weight))
                .collect(),
        ),
        RebindOp::Renormalize(terms) => (
            TransitBucketResolution::Straddling,
            terms
                .iter()
                .map(|&(pos, weight)| source_entry(source, pos, weight))
                .collect(),
        ),
        RebindOp::FillFromStorage(pos) => (
            TransitBucketResolution::FilledFromStorage,
            vec![source_entry(source, *pos, 1.0)],
        ),
        RebindOp::Zero => (TransitBucketResolution::DefaultZero, Vec::new()),
        RebindOp::Reject { reason } => unreachable!(
            "build_rebind must convert Reject into an error before build_reconciliation_report \
             sees it: {reason}"
        ),
    };
    TransitBucketMappingEntry {
        target: slot_detail(slot),
        resolution,
        sources,
    }
}

/// Build a [`BoundaryReconciliationReport`] over one `load_boundary_cuts`
/// reconciliation: a pure pass over the aligned `target`/`rebind` vectors,
/// against the same [`build_source_interval_index`] output [`build_rebind`]
/// resolved against. The slot-detail vectors are filled in ascending source
/// position (`dropped_source_slots`) or target position (`straddling_slots`,
/// `filled_from_storage_slots`) — positional orders, never sorted.
///
/// # Panics
///
/// Panics if `rebind` contains a [`RebindOp::Reject`] — the same
/// `build_rebind` postcondition violation [`rebind_cut`] guards against.
pub(crate) fn build_reconciliation_report(
    source: &[EntitySlot],
    target: &[EntitySlot],
    rebind: &[RebindOp],
    source_index: &HashMap<SourceKey, Vec<SourceInterval>>,
) -> BoundaryReconciliationReport {
    let mut report = BoundaryReconciliationReport {
        reconciled: true,
        ..BoundaryReconciliationReport::default()
    };

    for (slot, op) in target.iter().zip(rebind) {
        let family = slot.family();
        match op {
            RebindOp::Renormalize(_) => report.straddling_slots.push(slot_detail(slot)),
            RebindOp::FillFromStorage(_) => {
                report.filled_from_storage_slots.push(slot_detail(slot));
            }
            _ => {}
        }
        if family == Some(StateFamily::HydroTransitBucket) && !is_structural_pad(slot) {
            report
                .transit_bucket_mapping
                .push(transit_mapping_entry(slot, op, source));
        }
        classify_op(op, slot, report.tally_mut(family));
    }

    for pos in dropped_source_positions(source, rebind) {
        if let Some(slot) = source.get(pos) {
            report.tally_mut(slot.family()).dropped_source += 1;
            report.dropped_source_slots.push(slot_detail(slot));
        }
    }

    // AnticipatedCoverage is anticipated-only; the shared index also carries
    // HydroTransitBucket entries.
    report.anticipated_coverage.source_interval_count = source_index
        .iter()
        .filter(|(key, _)| key.0 == StateFamily::AnticipatedThermalState.code())
        .map(|(_, intervals)| intervals.len())
        .sum();

    report
}

#[cfg(test)]
mod tests {
    use chrono::NaiveDate;

    use super::{
        BoundaryReconciliationReport, DroppedSourceDetail, DroppedSourceGroup, FamilyTally,
        ParOrderDifference, RebindOp, SlotDetail, SupersetSummary, TransitBucketResolution,
        build_boundary_fold, build_identity_index, build_rebind, build_reconciliation_report,
        build_source_interval_index, dropped_source_positions, rebind_cut, slot_detail,
    };
    use crate::SddpError;
    use crate::test_support::{
        anticipated_slot, anticipated_slot_at, anticipated_slot_over, inflow_lag_slot,
        storage_slot, transit_bucket_slot, transit_bucket_slot_over, ymd,
    };
    use novomodelo_core::{AnticipatedCommitmentHistory, EntityId, Hydro};
    use novomodelo_io::config::RawSamplingScheme;
    use novomodelo_io::test_support::owned_piece_defaults;
    use novomodelo_io::{EntitySlot, OwnedPolicyCutRecord, StateFamily, encode_slot_date};

    /// The two-step index-then-rebind call `load_boundary_cuts` performs,
    /// collapsed into one.
    fn rebind_via_index(
        source: &[EntitySlot],
        target: &[EntitySlot],
        boundary_date: NaiveDate,
    ) -> Result<Vec<RebindOp>, SddpError> {
        rebind_via_index_citing(source, target, boundary_date, &[])
    }

    fn rebind_via_index_citing(
        source: &[EntitySlot],
        target: &[EntitySlot],
        boundary_date: NaiveDate,
        hydros: &[Hydro],
    ) -> Result<Vec<RebindOp>, SddpError> {
        let source_index = build_source_interval_index(source)?;
        let identity_index = build_identity_index(source);
        build_rebind(
            source,
            target,
            boundary_date,
            &source_index,
            &identity_index,
            hydros,
        )
    }

    fn named_hydro(id: i32, name: &str) -> Hydro {
        crate::test_support::builders::make_hydro(
            EntityId(id),
            crate::test_support::builders::HydroSpec {
                name: name.to_string(),
                ..crate::test_support::builders::HydroSpec::default()
            },
        )
    }

    /// [`rebind_via_index`]'s counterpart for
    /// [`build_reconciliation_report`].
    fn report_via_index(
        source: &[EntitySlot],
        target: &[EntitySlot],
        rebind: &[RebindOp],
    ) -> BoundaryReconciliationReport {
        let source_index = build_source_interval_index(source).unwrap();
        build_reconciliation_report(source, target, rebind, &source_index)
    }

    /// [`build_boundary_fold`]'s index-then-fold call, collapsed into one —
    /// mirrors [`rebind_via_index`].
    fn fold_via_index(
        source: &[EntitySlot],
        fixed_windows: &[AnticipatedCommitmentHistory],
    ) -> Vec<(usize, f64)> {
        let source_index = build_source_interval_index(source).unwrap();
        build_boundary_fold(source, fixed_windows, &source_index)
    }

    fn owned_cut(coefficients: Vec<f64>) -> OwnedPolicyCutRecord {
        OwnedPolicyCutRecord {
            slot_index: 0,
            iteration: 0,
            intercept: 0.0,
            coefficients,
            is_active: true,
            ..owned_piece_defaults()
        }
    }

    /// For tests exercising only the identity families or a sentinel-padded
    /// forward-family slot, none of which reads `boundary_date`.
    fn arbitrary_boundary_date() -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 1, 1).expect("valid calendar date")
    }

    fn fixed_window(
        thermal_id: i32,
        start: NaiveDate,
        end: NaiveDate,
        value_mw: f64,
    ) -> AnticipatedCommitmentHistory {
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(thermal_id),
            start_date: start,
            end_date: end,
            value_mw,
        }
    }

    /// Given a `source` and `target` manifest of equal shape (all storage),
    /// when `build_rebind` runs, then it returns one `Copy` per slot at the
    /// matching source position.
    #[test]
    fn build_rebind_equal_shape_all_storage_yields_identity_copy() {
        let source = vec![storage_slot(1), storage_slot(2), storage_slot(3)];
        let target = source.clone();

        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();

        assert_eq!(
            rebind,
            vec![RebindOp::Copy(0), RebindOp::Copy(1), RebindOp::Copy(2)]
        );
    }

    /// Given a target manifest mixing storage and inflow-lag slots that both
    /// match the source by identity, when `build_rebind` runs, then every slot
    /// resolves to `Copy` at its identity-matched source position — order
    /// independent, since matching is by identity, not position.
    #[test]
    fn build_rebind_storage_and_lag_identity_match_yields_copy() {
        let source = vec![
            storage_slot(1),
            inflow_lag_slot(1, 1),
            storage_slot(2),
            inflow_lag_slot(2, 1),
        ];
        let target = vec![storage_slot(2), inflow_lag_slot(1, 1)];

        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();

        assert_eq!(rebind, vec![RebindOp::Copy(2), RebindOp::Copy(1)]);
    }

    /// Given a target storage slot for a hydro absent from the source, when
    /// `build_rebind` runs, then it rejects, naming the unpriced hydro.
    #[test]
    fn build_rebind_storage_miss_rejects_naming_hydro() {
        let source = vec![storage_slot(1)];
        let target = vec![storage_slot(1), storage_slot(42)];

        let err = rebind_via_index_citing(
            &source,
            &target,
            arbitrary_boundary_date(),
            &[named_hydro(42, "ITAIPU")],
        )
        .unwrap_err();

        let msg = err.to_string();
        assert!(
            msg.contains(r#"does not price Hydro "ITAIPU" (id=42);"#),
            "must name the unpriced hydro: {msg}"
        );
    }

    /// Given a target inflow-lag slot whose `(entity_id, subindex)` is absent
    /// from the source, when `build_rebind` runs, then it rejects as a
    /// lag-depth incompatibility, naming the offending hydro and lag depth.
    #[test]
    fn build_rebind_lag_miss_rejects_naming_lag_depth() {
        let source = vec![storage_slot(1), inflow_lag_slot(1, 1)];
        let target = vec![storage_slot(1), inflow_lag_slot(1, 2)];

        let err = rebind_via_index_citing(
            &source,
            &target,
            arbitrary_boundary_date(),
            &[named_hydro(1, "FURNAS")],
        )
        .unwrap_err();

        let msg = err.to_string();
        assert!(
            msg.contains(r#"for Hydro "FURNAS" (id=1) at lag depth 2:"#),
            "must name hydro 1 and lag depth 2: {msg}"
        );
    }

    /// Given a source and a target inflow-lag slot for the same hydro and lag
    /// depth, but with DIFFERENT non-sentinel `reference_date`s, when
    /// `build_rebind` runs, then it rejects naming the hydro, the lag depth,
    /// and both dates — never the identity-miss lag-depth-incompatibility
    /// wording.
    #[test]
    fn inflow_lag_differing_reference_dates_reject_naming_both_dates() {
        let source = vec![inflow_lag_slot(1, 2).with_reference_date(20_300_301)];
        let target = vec![inflow_lag_slot(1, 2).with_reference_date(20_300_401)];

        let err = rebind_via_index_citing(
            &source,
            &target,
            arbitrary_boundary_date(),
            &[named_hydro(1, "FURNAS")],
        )
        .unwrap_err();

        let msg = err.to_string();
        assert!(
            msg.contains(r#"for Hydro "FURNAS" (id=1) at lag depth 2 references"#),
            "must name hydro 1 and lag depth 2: {msg}"
        );
        assert!(
            msg.contains("2030-03-01"),
            "must name the source date: {msg}"
        );
        assert!(
            msg.contains("2030-04-01"),
            "must name the target date: {msg}"
        );
        assert!(
            !msg.contains("lag-depth-incompatible"),
            "a date mismatch is not a depth incompatibility: {msg}"
        );
    }

    /// Given a source and a target inflow-lag slot agreeing on a non-sentinel
    /// `reference_date`, when `build_rebind` runs, then the coefficient still
    /// copies by identity — matching dates is not a new requirement, only a
    /// mismatch is newly rejected.
    #[test]
    fn inflow_lag_matching_reference_dates_copy() {
        let source = vec![inflow_lag_slot(1, 2).with_reference_date(20_300_301)];
        let target = vec![inflow_lag_slot(1, 2).with_reference_date(20_300_301)];

        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();

        assert_eq!(rebind, vec![RebindOp::Copy(0)]);
    }

    /// Given an inflow-lag slot pair where exactly one side carries a real
    /// `reference_date` and the other the sentinel — both directions — when
    /// `build_rebind` runs, then it still copies by identity: the
    /// `reserve_boundary_inflow_lag_slots` bridge carve-out.
    #[test]
    fn inflow_lag_sentinel_on_either_side_copies_by_identity() {
        let dated_source = vec![inflow_lag_slot(1, 2).with_reference_date(20_300_301)];
        let sentinel_target = vec![inflow_lag_slot(1, 2)];
        let rebind =
            rebind_via_index(&dated_source, &sentinel_target, arbitrary_boundary_date()).unwrap();
        assert_eq!(
            rebind,
            vec![RebindOp::Copy(0)],
            "dated source, sentinel target"
        );

        let sentinel_source = vec![inflow_lag_slot(1, 2)];
        let dated_target = vec![inflow_lag_slot(1, 2).with_reference_date(20_300_301)];
        let rebind =
            rebind_via_index(&sentinel_source, &dated_target, arbitrary_boundary_date()).unwrap();
        assert_eq!(
            rebind,
            vec![RebindOp::Copy(0)],
            "sentinel source, dated target"
        );
    }

    /// A target storage slot never matches a source slot sharing its
    /// `entity_id` under a different family (inflow-lag): the entity is
    /// identified by `(entity_type, entity_id[, subindex])` jointly, never
    /// `entity_id` alone — the entity is never relaxed across families.
    #[test]
    fn build_rebind_entity_never_crosses_family() {
        let source = vec![inflow_lag_slot(5, 1)];
        let target = vec![storage_slot(5)];

        let err = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap_err();

        assert!(matches!(err, SddpError::Validation(_)));
    }

    /// Given a rebind of all `Copy` ops and a source cut, when `rebind_cut`
    /// runs, then the returned coefficient vector equals the source cut's
    /// coefficients verbatim.
    #[test]
    fn rebind_cut_all_copy_matches_source_coefficients_verbatim() {
        let source = vec![storage_slot(1), storage_slot(2)];
        let target = source.clone();
        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();
        let cut = owned_cut(vec![10.0, -5.0]);

        let coefficients = rebind_cut(&cut, &rebind);

        assert_eq!(coefficients, cut.coefficients);
    }

    /// Given a rebind containing a `Zero` op at position `j`, when
    /// `rebind_cut` runs, then `coefficients[j] == 0.0`.
    #[test]
    fn rebind_cut_zero_op_yields_zero_coefficient() {
        let rebind = vec![RebindOp::Copy(0), RebindOp::Zero];
        let cut = owned_cut(vec![7.0]);

        let coefficients = rebind_cut(&cut, &rebind);

        assert_eq!(coefficients, vec![7.0, 0.0]);
    }

    /// Given a `Blend` op with two weighted source positions, when
    /// `rebind_cut` runs, then it returns their weighted sum — the mechanical
    /// application `build_rebind`'s weight computation feeds.
    #[test]
    fn rebind_cut_blend_op_sums_weighted_source_positions() {
        let rebind = vec![RebindOp::Blend(vec![(0, 0.25), (1, 0.75)])];
        let cut = owned_cut(vec![100.0, 200.0]);

        let coefficients = rebind_cut(&cut, &rebind);

        assert_eq!(coefficients, vec![175.0]);
    }

    /// Given a `Renormalize` op, when `rebind_cut` runs, then it applies the
    /// identical weighted-sum mechanics as `Blend` — the distinction is only
    /// in the weight value, never in how `rebind_cut` uses it.
    #[test]
    fn rebind_cut_renormalize_op_sums_weighted_source_positions() {
        let rebind = vec![RebindOp::Renormalize(vec![(0, 0.5)])];
        let cut = owned_cut(vec![40.0]);

        let coefficients = rebind_cut(&cut, &rebind);

        assert_eq!(coefficients, vec![20.0]);
    }

    #[test]
    fn build_rebind_rejects_target_slot_with_no_source_counterpart() {
        let source = vec![storage_slot(1)];
        let target = vec![storage_slot(1), storage_slot(2)];

        let err = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap_err();

        assert!(matches!(err, SddpError::Validation(_)));
    }

    #[test]
    fn dropped_source_positions_reports_unreferenced_source_slots() {
        let source = vec![storage_slot(1), storage_slot(2), storage_slot(3)];
        let rebind = vec![RebindOp::Copy(1)];

        let dropped = dropped_source_positions(&source, &rebind);

        assert_eq!(dropped, vec![0, 2]);
    }

    /// A storage slot no op references is a genuine superset drop, never a
    /// structural pad — `is_structural_pad` never widens to storage.
    #[test]
    fn dropped_source_positions_reports_an_unreferenced_storage_slot() {
        let source = vec![storage_slot(1), storage_slot(2)];
        let rebind = vec![RebindOp::Copy(0)];

        let dropped = dropped_source_positions(&source, &rebind);

        assert_eq!(dropped, vec![1]);
    }

    /// Given a source mixing a referenced storage slot, an unreferenced
    /// dated anticipated slot, and an unreferenced sentinel anticipated pad,
    /// when `dropped_source_positions` runs, then only the dated slot's
    /// position is returned — the pad is a structural pad and is excluded.
    #[test]
    fn dropped_source_positions_excludes_sentinel_forward_family_pads() {
        let source = vec![
            storage_slot(1),
            anticipated_slot_at(9, 1, 20_320_101),
            anticipated_slot(9, 2),
        ];
        let rebind = vec![RebindOp::Copy(0)];

        let dropped = dropped_source_positions(&source, &rebind);

        assert_eq!(dropped, vec![1]);
    }

    /// Given a target transit-bucket slot at the sentinel `interval_start` and
    /// a source that prices the receiver's storage, when `build_rebind` runs,
    /// then it resolves to `Zero` even when the source carries the same
    /// `(entity_id, subindex)` transit slot at the same sentinel — transit
    /// does not resolve by identity, so a same-identity match with no arrival
    /// interval never copies, and the priced storage is never filled in.
    #[test]
    fn build_rebind_sentinel_transit_bucket_target_is_always_zero() {
        let source = vec![storage_slot(1), storage_slot(2), transit_bucket_slot(2, 1)];
        let matching_target = vec![storage_slot(1), transit_bucket_slot(2, 1)];

        let rebind =
            rebind_via_index(&source, &matching_target, arbitrary_boundary_date()).unwrap();

        assert_eq!(rebind, vec![RebindOp::Copy(0), RebindOp::Zero]);
    }

    /// Given a source and a target transit-bucket slot sharing the SAME
    /// arrival interval, when `build_rebind` runs, then it resolves to
    /// `Blend` with a single unit-weight term — the exact-match case, whose
    /// coefficient is bit-identical to the source's own — and the
    /// reconciliation report tallies it as `fan_out`, never `copy`: the
    /// join mechanism changed even though the coefficient did not.
    #[test]
    fn transit_bucket_identical_arrival_interval_blends_at_unit_weight() {
        let start = encode_slot_date(ymd(2026, 4, 1));
        let end = encode_slot_date(ymd(2026, 5, 1));
        let source = vec![transit_bucket_slot_over(2, 1, start, end)];
        let target = vec![transit_bucket_slot_over(2, 1, start, end)];
        let boundary_date = ymd(2026, 4, 1);

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        assert_eq!(rebind, vec![RebindOp::Blend(vec![(0, 1.0)])]);

        let cut = owned_cut(vec![77.0]);
        let coefficients = rebind_cut(&cut, &rebind);
        assert_eq!(
            coefficients[0].to_bits(),
            cut.coefficients[0].to_bits(),
            "an identical-interval unit-weight Blend term must reproduce the source \
             coefficient bit-for-bit"
        );

        let report = report_via_index(&source, &target, &rebind);
        assert_eq!(
            report.transit_bucket.fan_out, 1,
            "an interval-join match tallies as fan_out, not copy"
        );
        assert_eq!(report.transit_bucket.copy, 0);
    }

    /// Given a target transit-bucket slot whose arrival interval is fully
    /// inside the ONE wider source interval covering it, when `build_rebind`
    /// runs, then it resolves to `Blend` (full coverage, never
    /// `Renormalize`) at the `overlap / H_target` volume weight — `1.0`
    /// here, the source's $/hm3 value carried to every hm3 the target holds.
    #[test]
    fn transit_bucket_target_inside_one_source_interval_takes_its_target_hours_share() {
        let source = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 1)),
            encode_slot_date(ymd(2026, 5, 1)),
        )];
        let boundary_date = ymd(2026, 4, 1);
        let target = vec![transit_bucket_slot_over(
            2,
            100,
            encode_slot_date(ymd(2026, 4, 1)),
            encode_slot_date(ymd(2026, 4, 8)),
        )];

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        match &rebind[0] {
            RebindOp::Blend(terms) => {
                assert_eq!(terms.len(), 1);
                assert_eq!(terms[0].0, 0);
                let expected_weight = 1.0;
                assert!(
                    (terms[0].1 - expected_weight).abs() < expected_weight * 1e-9,
                    "weight {} != expected {expected_weight}",
                    terms[0].1
                );
            }
            other => panic!("expected Blend, got {other:?}"),
        }
    }

    /// Given one anticipated source interval `[Jan 1, Feb 1)` with
    /// `beta = -30` split into target slots `[Jan 1, Jan 15)` and
    /// `[Jan 15, Feb 1)`, when the cut is rebound, then each slot keeps the
    /// `overlap / H_source` rate weight (`-13.548`, `-16.452`) and 60 MW
    /// committed across both prices `-1,800`, the unsplit term.
    #[test]
    fn anticipated_lane_target_inside_one_source_interval_keeps_source_hours_weight() {
        let source = vec![anticipated_slot_over(
            9,
            0,
            encode_slot_date(ymd(2027, 1, 1)),
            encode_slot_date(ymd(2027, 2, 1)),
        )];
        let target = vec![
            anticipated_slot_over(
                9,
                0,
                encode_slot_date(ymd(2027, 1, 1)),
                encode_slot_date(ymd(2027, 1, 15)),
            ),
            anticipated_slot_over(
                9,
                1,
                encode_slot_date(ymd(2027, 1, 15)),
                encode_slot_date(ymd(2027, 2, 1)),
            ),
        ];

        let rebind = rebind_via_index(&source, &target, ymd(2027, 1, 1)).unwrap();
        let coefficients = rebind_cut(&owned_cut(vec![-30.0]), &rebind);

        let expected = [-30.0 * 14.0 / 31.0, -30.0 * 17.0 / 31.0];
        for (got, want) in coefficients.iter().zip(expected) {
            assert!(
                ((got - want) / want).abs() < 1e-9,
                "coefficient {got} != {want}"
            );
        }
        assert!((coefficients[0] - (-13.548)).abs() < 5e-4);
        assert!((coefficients[1] - (-16.452)).abs() < 5e-4);

        let term = 60.0 * (coefficients[0] + coefficients[1]);
        assert!(
            ((term - (-1_800.0)) / -1_800.0).abs() < 1e-9,
            "split term {term} != unsplit -1800"
        );
    }

    /// Given one transit source interval `[Jan 1, Jan 21)` with
    /// `beta = -50` $/hm3 and target buckets `[Jan 1, Jan 6)`,
    /// `[Jan 6, Jan 11)`, `[Jan 11, Jan 21)` holding 43.2, 43.2 and
    /// 86.4 hm3, when the cut is rebound, then every bucket carries `-50`
    /// and the held volume prices `-8,640`, the unsplit term — the
    /// source-hours weight would give `-3,240`.
    #[test]
    fn transit_bucket_volume_golden_matches_unsplit_term() {
        let source = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2027, 1, 1)),
            encode_slot_date(ymd(2027, 1, 21)),
        )];
        let target = vec![
            transit_bucket_slot_over(
                2,
                1,
                encode_slot_date(ymd(2027, 1, 1)),
                encode_slot_date(ymd(2027, 1, 6)),
            ),
            transit_bucket_slot_over(
                2,
                2,
                encode_slot_date(ymd(2027, 1, 6)),
                encode_slot_date(ymd(2027, 1, 11)),
            ),
            transit_bucket_slot_over(
                2,
                3,
                encode_slot_date(ymd(2027, 1, 11)),
                encode_slot_date(ymd(2027, 1, 21)),
            ),
        ];

        let rebind = rebind_via_index(&source, &target, ymd(2027, 1, 1)).unwrap();
        let coefficients = rebind_cut(&owned_cut(vec![-50.0]), &rebind);

        let volumes_hm3 = [43.2, 43.2, 86.4];
        let term: f64 = coefficients
            .iter()
            .zip(volumes_hm3)
            .map(|(beta, v)| beta * v)
            .sum();
        assert!(
            ((term - (-8_640.0)) / -8_640.0).abs() < 1e-9,
            "split term {term} != unsplit -8640"
        );
    }

    /// Given a weekly-dated source bucket index read by a monthly-dated
    /// target slot — the shape a deck has when it loads
    /// a boundary policy on a foreign bucket grid — when `build_rebind`
    /// runs, then the target takes `overlap / H_target` volume weights:
    /// full coverage blends to an hours-average, and a target reaching past
    /// the last source week renormalizes to `overlap / covered`.
    #[test]
    fn mismatched_bucket_grid_uses_target_hours_for_every_deck() {
        let weeks = [
            (ymd(2027, 2, 1), ymd(2027, 2, 8)),
            (ymd(2027, 2, 8), ymd(2027, 2, 15)),
            (ymd(2027, 2, 15), ymd(2027, 2, 22)),
            (ymd(2027, 2, 22), ymd(2027, 3, 1)),
        ];
        let source: Vec<EntitySlot> = weeks
            .iter()
            .zip(1_u32..)
            .map(|(&(s, e), lag)| {
                transit_bucket_slot_over(2, lag, encode_slot_date(s), encode_slot_date(e))
            })
            .collect();
        let target = vec![
            transit_bucket_slot_over(
                2,
                1,
                encode_slot_date(ymd(2027, 2, 1)),
                encode_slot_date(ymd(2027, 3, 1)),
            ),
            transit_bucket_slot_over(
                2,
                2,
                encode_slot_date(ymd(2027, 2, 15)),
                encode_slot_date(ymd(2027, 3, 15)),
            ),
        ];

        let rebind = rebind_via_index(&source, &target, ymd(2027, 2, 1)).unwrap();

        assert_eq!(
            rebind[0],
            RebindOp::Blend(vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]),
            "a 28-day target over four 7-day source weeks takes 7/28 of each"
        );
        assert_eq!(
            rebind[1],
            RebindOp::Renormalize(vec![(2, 0.5), (3, 0.5)]),
            "a target covering two source weeks of its 28 days takes 7/14 of each"
        );

        let coefficients = rebind_cut(&owned_cut(vec![-10.0, -20.0, -30.0, -40.0]), &rebind);
        assert!((coefficients[0] - (-25.0)).abs() < 25.0 * 1e-9);
        assert!((coefficients[1] - (-35.0)).abs() < 35.0 * 1e-9);
    }

    /// Given source buckets of unequal width (7 d, 14 d) read by two 10 d
    /// target buckets, the first straddling the source edge 7 d / 3 d, when
    /// the cut is rebound, then every non-zero term is weighted
    /// `overlap / H_target`: `-10·7/10 - 40·3/10 = -19` and `-40·10/10 = -40`.
    /// `overlap / H_source` would give `-10 - 40·3/14` and `-40·10/14`, so
    /// each term tells the two weightings apart.
    #[test]
    fn uneven_bucket_straddle_weights_every_nonzero_term_by_target_hours() {
        let source = vec![
            transit_bucket_slot_over(
                2,
                1,
                encode_slot_date(ymd(2027, 1, 1)),
                encode_slot_date(ymd(2027, 1, 8)),
            ),
            transit_bucket_slot_over(
                2,
                2,
                encode_slot_date(ymd(2027, 1, 8)),
                encode_slot_date(ymd(2027, 1, 22)),
            ),
        ];
        let target = vec![
            transit_bucket_slot_over(
                2,
                1,
                encode_slot_date(ymd(2027, 1, 1)),
                encode_slot_date(ymd(2027, 1, 11)),
            ),
            transit_bucket_slot_over(
                2,
                2,
                encode_slot_date(ymd(2027, 1, 11)),
                encode_slot_date(ymd(2027, 1, 21)),
            ),
        ];

        let rebind = rebind_via_index(&source, &target, ymd(2027, 1, 1)).unwrap();
        let coefficients = rebind_cut(&owned_cut(vec![-10.0, -40.0]), &rebind);

        let expected = [-10.0 * 7.0 / 10.0 - 40.0 * 3.0 / 10.0, -40.0];
        let source_hours = [-10.0 - 40.0 * 3.0 / 14.0, -40.0 * 10.0 / 14.0];
        for (slot, ((&actual, want), wrong)) in coefficients
            .iter()
            .zip(expected)
            .zip(source_hours)
            .enumerate()
        {
            assert!(
                (actual - want).abs() < want.abs() * 1e-12,
                "target bucket {slot}: {actual} != {want}"
            );
            assert!(
                (want - wrong).abs() > want.abs() * 1e-3,
                "target bucket {slot} cannot tell target- from source-hours weighting"
            );
        }
    }

    /// Given a target transit-bucket slot whose arrival interval does not
    /// overlap the source's, and a source that prices the receiver's storage,
    /// when `build_rebind` runs, then it resolves to `Zero` — the source has
    /// transit intervals for the receiver, so this is not a source miss and
    /// the priced storage is never filled in.
    #[test]
    fn transit_bucket_non_overlapping_arrival_interval_zeroes() {
        let source = vec![
            transit_bucket_slot_over(
                2,
                1,
                encode_slot_date(ymd(2026, 4, 1)),
                encode_slot_date(ymd(2026, 5, 1)),
            ),
            storage_slot(2),
        ];
        let boundary_date = ymd(2026, 4, 1);
        let target = vec![transit_bucket_slot_over(
            2,
            100,
            encode_slot_date(ymd(2026, 5, 1)),
            encode_slot_date(ymd(2026, 6, 1)),
        )];

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        assert_eq!(rebind, vec![RebindOp::Zero]);
    }

    /// Given a live post-boundary transit-bucket target whose receiver has no
    /// source transit interval but whose storage the source prices, when
    /// `build_rebind` runs, then it resolves to `FillFromStorage` at the
    /// storage position and `rebind_cut` carries that coefficient bit-for-bit.
    #[test]
    fn transit_bucket_source_miss_fills_from_receiver_storage() {
        let source = vec![storage_slot(2)];
        let target = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 8)),
            encode_slot_date(ymd(2026, 4, 15)),
        )];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert_eq!(rebind, vec![RebindOp::FillFromStorage(0)]);
        let coefficients = rebind_cut(&owned_cut(vec![-37.25]), &rebind);
        assert_eq!(coefficients[0].to_bits(), (-37.25_f64).to_bits());
    }

    /// Given a source pricing storage for hydros 1 and 2 and a target with
    /// hydro 1's storage plus a source-miss transit bucket of hydro 2, when the
    /// rebind is reported, then the fill consumes hydro 2's storage position,
    /// so none is dropped, and the slot tallies as `filled_from_storage`
    /// rather than `default_zero`.
    #[test]
    fn transit_bucket_fill_consumes_the_receiver_storage_position() {
        let source = vec![storage_slot(1), storage_slot(2)];
        let target = vec![
            storage_slot(1),
            transit_bucket_slot_over(
                2,
                1,
                encode_slot_date(ymd(2026, 4, 8)),
                encode_slot_date(ymd(2026, 4, 15)),
            ),
        ];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert!(dropped_source_positions(&source, &rebind).is_empty());
        let report = report_via_index(&source, &target, &rebind);
        assert_eq!(report.transit_bucket.filled_from_storage, 1);
        assert_eq!(report.transit_bucket.default_zero, 0);
    }

    /// Given a live post-boundary transit-bucket target whose receiver has no
    /// source transit interval and whose storage the source does not price,
    /// when the rebind is reported, then the slot stays `Zero` and tallies as
    /// `default_zero`, never `filled_from_storage`.
    #[test]
    fn transit_bucket_source_miss_without_receiver_storage_stays_zero() {
        let source = vec![storage_slot(1)];
        let target = vec![
            storage_slot(1),
            transit_bucket_slot_over(
                2,
                1,
                encode_slot_date(ymd(2026, 4, 8)),
                encode_slot_date(ymd(2026, 4, 15)),
            ),
        ];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert_eq!(rebind, vec![RebindOp::Copy(0), RebindOp::Zero]);
        let report = report_via_index(&source, &target, &rebind);
        assert_eq!(report.transit_bucket.default_zero, 1);
        assert_eq!(report.transit_bucket.filled_from_storage, 0);
    }

    /// Given an in-study transit-bucket target (its arrival interval ends at
    /// the boundary date) whose receiver's storage the source prices, when
    /// `build_rebind` runs, then it resolves to `Zero`: only a post-boundary
    /// slot fills.
    #[test]
    fn transit_bucket_in_study_target_stays_zero_when_receiver_storage_is_priced() {
        let source = vec![storage_slot(2)];
        let target = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 3, 1)),
            encode_slot_date(ymd(2026, 4, 1)),
        )];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert_eq!(rebind, vec![RebindOp::Zero]);
    }

    /// Given a source whose only transit slot for the receiver is a sentinel
    /// structural pad, plus the receiver's storage, when `build_rebind` runs on
    /// a live post-boundary transit target, then it is the same source miss as
    /// a source with no transit slot and resolves to `FillFromStorage`.
    #[test]
    fn transit_bucket_all_sentinel_source_transit_fills_from_storage() {
        let source = vec![storage_slot(2), transit_bucket_slot(2, 1)];
        let target = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 8)),
            encode_slot_date(ymd(2026, 4, 15)),
        )];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert_eq!(rebind, vec![RebindOp::FillFromStorage(0)]);
    }

    /// Given a source that prices hydro 1's bucket and both hydros' storage,
    /// and a target with a bucket for each hydro over the same post-boundary
    /// week, when `build_rebind` runs, then hydro 1's bucket blends its source
    /// bucket and hydro 2's fills from hydro 2's storage: the fill follows the
    /// receiver's own source miss, not a source that holds no bucket at all.
    #[test]
    fn transit_bucket_fill_triggers_per_receiver_not_per_source() {
        let week = |id| {
            transit_bucket_slot_over(
                id,
                1,
                encode_slot_date(ymd(2026, 4, 1)),
                encode_slot_date(ymd(2026, 4, 8)),
            )
        };
        let source = vec![storage_slot(1), storage_slot(2), week(1)];
        let target = vec![week(1), week(2)];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert_eq!(
            rebind,
            vec![
                RebindOp::Blend(vec![(2, 1.0)]),
                RebindOp::FillFromStorage(1)
            ]
        );
    }

    /// Given a source that prices a storage slot with the same entity id as a
    /// post-boundary anticipated target, when `build_rebind` runs, then the
    /// anticipated source miss resolves to `Zero`: only a transit bucket fills
    /// from storage.
    #[test]
    fn anticipated_source_miss_never_fills_from_a_same_id_storage_slot() {
        let source = vec![storage_slot(9)];
        let target = vec![anticipated_slot_over(
            9,
            0,
            encode_slot_date(ymd(2026, 5, 1)),
            encode_slot_date(ymd(2026, 6, 1)),
        )];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert_eq!(rebind, vec![RebindOp::Zero]);
    }

    /// Given two hydros' source-miss transit buckets and sources and targets
    /// each declared in both orders, when each pair is rebound and applied to
    /// the source's own cut, then hydro 1's bucket carries `-11.0` and hydro
    /// 2's carries `-22.0`, bit-for-bit, in all four pairings.
    #[test]
    fn transit_bucket_fill_is_declaration_order_invariant() {
        let transit = |id| {
            transit_bucket_slot_over(
                id,
                1,
                encode_slot_date(ymd(2026, 4, 8)),
                encode_slot_date(ymd(2026, 4, 15)),
            )
        };
        let sources = [
            (vec![storage_slot(1), storage_slot(2)], vec![-11.0, -22.0]),
            (vec![storage_slot(2), storage_slot(1)], vec![-22.0, -11.0]),
        ];
        let targets = [vec![transit(1), transit(2)], vec![transit(2), transit(1)]];

        for (source, coefficients) in &sources {
            for target in &targets {
                let rebind = rebind_via_index(source, target, ymd(2026, 4, 1)).unwrap();

                let rebound = rebind_cut(&owned_cut(coefficients.clone()), &rebind);

                for (slot, coefficient) in target.iter().zip(&rebound) {
                    let expected = if slot.entity_id == 1 {
                        -11.0_f64
                    } else {
                        -22.0
                    };
                    assert_eq!(coefficient.to_bits(), expected.to_bits());
                }
            }
        }
    }

    /// Given a source whose receiver storage slot was inactive at the source
    /// boundary (`was_active = false`), when `build_rebind` runs on a live
    /// post-boundary transit target, then it still resolves to
    /// `FillFromStorage` at that slot: the identity key ignores `was_active`.
    #[test]
    fn transit_bucket_fill_reads_an_inactive_source_storage_slot() {
        let source = vec![EntitySlot::storage(2, false)];
        let target = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 8)),
            encode_slot_date(ymd(2026, 4, 15)),
        )];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        assert_eq!(rebind, vec![RebindOp::FillFromStorage(0)]);
    }

    /// Given a target manifest with two transit buckets for one downstream
    /// hydro at lags 1 and 2 whose arrival intervals are disjoint, and a
    /// source carrying only the lag-2 interval AT A DIFFERENT subindex, when
    /// `build_rebind` runs, then the lag-2 target draws the source
    /// coefficient and the lag-1 target resolves to `Zero` — the join
    /// discriminates by interval alone, with `subindex` playing no part.
    #[test]
    fn transit_bucket_join_ignores_subindex() {
        let lag1 = (ymd(2026, 4, 1), ymd(2026, 4, 8));
        let lag2 = (ymd(2026, 4, 8), ymd(2026, 4, 15));
        let source = vec![transit_bucket_slot_over(
            2,
            7,
            encode_slot_date(lag2.0),
            encode_slot_date(lag2.1),
        )];
        let target = vec![
            transit_bucket_slot_over(2, 1, encode_slot_date(lag1.0), encode_slot_date(lag1.1)),
            transit_bucket_slot_over(2, 2, encode_slot_date(lag2.0), encode_slot_date(lag2.1)),
        ];

        let rebind = rebind_via_index(&source, &target, lag1.0).unwrap();

        assert_eq!(
            rebind,
            vec![RebindOp::Zero, RebindOp::Blend(vec![(0, 1.0)])],
            "the lag-1 target has no overlapping source interval and zeroes; the lag-2 target \
             draws the source's coefficient by interval overlap alone, its differing subindex \
             (7 on the source, 2 on the target) irrelevant"
        );
    }

    /// Given a target transit-bucket slot at the sentinel `interval_start`
    /// (pre-fan-out padding), when `build_rebind` runs, then it resolves to
    /// `Zero` regardless of `boundary_date`, and the reconciliation report
    /// excludes it from every tally — the structural-pad exclusion, mirroring
    /// `anticipated_sentinel_interval_is_a_structural_pad`.
    #[test]
    fn transit_bucket_sentinel_interval_is_a_structural_pad() {
        let source = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 1)),
            encode_slot_date(ymd(2026, 5, 1)),
        )];
        let target = vec![transit_bucket_slot(2, 1)];
        let boundary_date = arbitrary_boundary_date();

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();
        assert_eq!(rebind, vec![RebindOp::Zero]);

        let report = report_via_index(&source, &target, &rebind);
        assert_eq!(
            report.transit_bucket.default_zero, 0,
            "a sentinel-interval Zero must be excluded from the default_zero tally"
        );
        assert_eq!(report.transit_bucket.copy, 0);
        assert_eq!(report.transit_bucket.fan_out, 0);
    }

    /// Given transit-bucket targets reaching every resolution branch — the
    /// sentinel pad, an in-study arrival, full and partial coverage, no
    /// overlap, a zero-hour arrival, and a receiver with no live source
    /// interval with and without priced storage — each sharing its identity
    /// with a source slot, when `build_rebind` runs, then no transit target
    /// resolves to `Copy` while the storage target beside them still does.
    #[test]
    fn transit_bucket_never_resolves_to_copy_on_any_branch() {
        let date = |month, day| encode_slot_date(ymd(2026, month, day));
        let source = vec![
            transit_bucket_slot_over(1, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot_over(2, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot_over(3, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot_over(4, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot_over(5, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot(6, 1),
            storage_slot(6),
            transit_bucket_slot(7, 1),
            transit_bucket_slot_over(8, 1, date(5, 1), date(6, 1)),
        ];
        let target = vec![
            transit_bucket_slot(1, 1),
            transit_bucket_slot_over(2, 1, date(3, 1), date(4, 1)),
            transit_bucket_slot_over(3, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot_over(4, 1, date(4, 1), date(6, 1)),
            transit_bucket_slot_over(5, 1, date(5, 1), date(6, 1)),
            transit_bucket_slot_over(6, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot_over(7, 1, date(4, 1), date(5, 1)),
            transit_bucket_slot_over(8, 1, date(5, 1), date(5, 1)),
            storage_slot(6),
        ];

        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();

        for (slot, op) in target.iter().zip(&rebind) {
            if slot.family() == Some(StateFamily::HydroTransitBucket) {
                assert!(
                    !matches!(op, RebindOp::Copy(_)),
                    "transit bucket {}/{} resolved to {op:?}",
                    slot.entity_id,
                    slot.subindex
                );
            }
        }
        assert_eq!(
            rebind,
            vec![
                RebindOp::Zero,
                RebindOp::Zero,
                RebindOp::Blend(vec![(2, 1.0)]),
                RebindOp::Renormalize(vec![(3, 1.0)]),
                RebindOp::Zero,
                RebindOp::FillFromStorage(6),
                RebindOp::Zero,
                RebindOp::Zero,
                RebindOp::Copy(6),
            ],
            "the fixture must keep reaching every transit resolution branch"
        );

        let report = report_via_index(&source, &target, &rebind);
        assert_eq!(report.transit_bucket.copy, 0);
        assert_eq!(report.storage.copy, 1);
    }

    /// Given a target slot whose `entity_type` is a byte no `StateFamily`
    /// variant defines, when `build_rebind` runs, then it still rejects by identity
    /// via `resolve_by_identity`, naming the target's own position and
    /// identity — unaffected by the forward-family dispatch this module adds.
    #[test]
    fn unrecognized_entity_type_rejects_by_identity() {
        let mut unrecognized = storage_slot(42);
        unrecognized.entity_type = 99;
        let source: Vec<EntitySlot> = vec![];
        let target = vec![unrecognized];

        let err = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap_err();

        let msg = err.to_string();
        assert!(
            msg.contains("entity_type=99"),
            "must name the unrecognized entity_type: {msg}"
        );
    }

    /// Given a target anticipated slot with `interval_start == SENTINEL`,
    /// when `build_rebind` runs, then it resolves to `Zero` — even when the
    /// source carries an identical sentinel-dated slot at the same identity,
    /// proving the sentinel case is dispatched purely on the interval.
    #[test]
    fn build_rebind_sentinel_anticipated_target_is_always_zero() {
        let source = vec![storage_slot(1), anticipated_slot(9, 0)];
        let target = vec![storage_slot(1), anticipated_slot(9, 0)];

        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();

        assert_eq!(rebind, vec![RebindOp::Copy(0), RebindOp::Zero]);
    }

    /// Given a source manifest with one monthly anticipated slot and a
    /// target ring slot whose interval lies fully inside that month, when
    /// `build_rebind` runs, then it resolves to `Blend` with a single term
    /// weighted `overlap/H_M`.
    #[test]
    fn build_rebind_dated_anticipated_target_fully_covered_yields_blend() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let boundary_date = ymd(2026, 3, 1);
        let target = vec![anticipated_slot_at(9, 100, 20_260_301).with_interval(
            encode_slot_date(boundary_date),
            encode_slot_date(ymd(2026, 4, 1)),
        )];

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        assert_eq!(
            rebind,
            vec![RebindOp::Blend(vec![(0, 1.0)])],
            "a monthly target fully inside one source month yields a single unit-weight term"
        );

        let cut = owned_cut(vec![42.5]);
        let coefficients = rebind_cut(&cut, &rebind);
        assert_eq!(
            coefficients[0].to_bits(),
            cut.coefficients[0].to_bits(),
            "a single unit-weight Blend term must reproduce the source coefficient \
             bit-for-bit, copy-equivalent"
        );
    }

    /// Given a target ring slot spanning one week fully inside a priced
    /// source month, when `build_rebind` runs, then it resolves to `Blend`
    /// with a fractional `overlap/H_M` weight.
    #[test]
    fn build_rebind_anticipated_partial_month_yields_blend_fractional_weight() {
        let source = vec![storage_slot(1), anticipated_slot_at(9, 0, 20_260_401)];
        let start_w = ymd(2026, 4, 8);
        let end_w = ymd(2026, 4, 15);
        let target = vec![
            storage_slot(1),
            anticipated_slot_at(9, 100, 20_260_401)
                .with_interval(encode_slot_date(start_w), encode_slot_date(end_w)),
        ];

        let rebind = rebind_via_index(&source, &target, start_w).unwrap();

        match &rebind[1] {
            RebindOp::Blend(terms) => {
                assert_eq!(terms.len(), 1);
                assert_eq!(terms[0].0, 1);
                let expected_weight = (7.0 * 24.0) / (30.0 * 24.0);
                assert!(
                    (terms[0].1 - expected_weight).abs() < expected_weight * 1e-9,
                    "weight {} != expected {expected_weight}",
                    terms[0].1
                );
            }
            other => panic!("expected Blend, got {other:?}"),
        }
    }

    /// Given a source anticipated slot whose OWN delivery interval is a
    /// 7-day stage (not a calendar month) and a target slot covering that
    /// same span, when `build_rebind` runs, then the fanned coefficient
    /// equals the source's own value (weight `1.0`) — reconstructing the
    /// source interval as its calendar month would give `7/30` of it.
    #[test]
    fn anticipated_source_interval_shorter_than_a_month_weights_by_its_own_hours() {
        let source_coeff = 42.0;
        let start = ymd(2026, 4, 1);
        let end = ymd(2026, 4, 8);
        let source = vec![
            anticipated_slot_at(9, 0, 20_260_401)
                .with_interval(encode_slot_date(start), encode_slot_date(end)),
        ];
        let target = vec![
            anticipated_slot_at(9, 100, 20_260_401)
                .with_interval(encode_slot_date(start), encode_slot_date(end)),
        ];

        let rebind = rebind_via_index(&source, &target, start).unwrap();

        assert_eq!(
            rebind,
            vec![RebindOp::Blend(vec![(0, 1.0)])],
            "a target fully covering a 7-day source stage weights 1.0, not 7/30"
        );

        let cut = owned_cut(vec![source_coeff]);
        assert_eq!(rebind_cut(&cut, &rebind), vec![source_coeff]);
    }

    /// Given a source anticipated slot whose `interval_start` is a raw,
    /// undecodable value, when `build_source_interval_index` runs, then it
    /// rejects, naming the slot's identity and the undecodable raw value.
    #[test]
    fn source_interval_index_rejects_an_undecodable_live_interval() {
        let source =
            vec![anticipated_slot_at(9, 0, 20_260_301).with_interval(20_261_301, 20_260_401)];

        let err = build_source_interval_index(&source).unwrap_err();

        let msg = err.to_string();
        assert!(msg.contains("entity_id=9"), "must name the entity: {msg}");
        assert!(
            msg.contains("20261301"),
            "must name the undecodable raw value: {msg}"
        );
    }

    /// Given a target ring slot whose interval straddles a priced month and
    /// an unpriced one, when `build_rebind` runs, then it resolves to
    /// `Renormalize` with a single covered term scaled to the full slot —
    /// never an implicit `0.0` deflation term for the uncovered days.
    #[test]
    fn build_rebind_anticipated_straddle_into_unpriced_yields_renormalize_no_zero_term() {
        let source_coeff = 300.0;
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let start_w = ymd(2026, 2, 26);
        let end_w = ymd(2026, 3, 5);
        let target = vec![
            anticipated_slot_at(9, 100, 20_260_301)
                .with_interval(encode_slot_date(start_w), encode_slot_date(end_w)),
        ];

        let rebind = rebind_via_index(&source, &target, start_w).unwrap();

        let h_w = f64::from(u32::try_from((end_w - start_w).num_days()).unwrap()) * 24.0;
        let h_m = 31.0 * 24.0;
        match &rebind[0] {
            RebindOp::Renormalize(terms) => {
                assert_eq!(
                    terms.len(),
                    1,
                    "no 0.0 deflation term for the uncovered (unpriced February) days"
                );
                let (pos, weight) = terms[0];
                assert_eq!(pos, 0);
                let expected_weight = h_w / h_m;
                assert!(
                    (weight - expected_weight).abs() < expected_weight * 1e-9,
                    "weight {weight} != expected {expected_weight}"
                );
            }
            other => panic!("expected Renormalize, got {other:?}"),
        }

        let cut = owned_cut(vec![source_coeff]);
        let coefficients = rebind_cut(&cut, &rebind);
        let expected_coeff = source_coeff * h_w / h_m;
        assert!(
            (coefficients[0] - expected_coeff).abs() < expected_coeff.abs() * 1e-9,
            "renormalized coefficient {} != expected {expected_coeff} (source · H_w/H_priced)",
            coefficients[0]
        );
    }

    /// Given a target ring slot whose interval falls in a month the source
    /// carries no anticipated slot for, when `build_rebind` runs, then it
    /// resolves to `Zero` — no covered month, nothing to reconcile to.
    #[test]
    fn build_rebind_anticipated_no_covered_month_yields_zero() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let start_w = ymd(2026, 5, 1);
        let end_w = ymd(2026, 5, 8);
        let target = vec![
            anticipated_slot_at(9, 100, 20_260_301)
                .with_interval(encode_slot_date(start_w), encode_slot_date(end_w)),
        ];

        let rebind = rebind_via_index(&source, &target, start_w).unwrap();

        assert_eq!(rebind, vec![RebindOp::Zero]);
    }

    /// Given a target anticipated slot whose fan-out weights come purely from
    /// its OWN `interval_start`/`interval_end` fields, when `build_rebind`
    /// runs, then its weight is that interval's overlap with the source month
    /// over the month's hours (`14/31`).
    #[test]
    fn anticipated_target_reads_its_own_manifest_interval() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let boundary_date = ymd(2026, 3, 1);
        let target = vec![anticipated_slot_at(9, 100, 20_260_301).with_interval(
            encode_slot_date(ymd(2026, 3, 1)),
            encode_slot_date(ymd(2026, 3, 15)),
        )];

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        let h_w = 14.0 * 24.0;
        let h_m = 31.0 * 24.0;
        match &rebind[0] {
            RebindOp::Blend(terms) => {
                assert_eq!(terms.len(), 1);
                assert_eq!(terms[0].0, 0);
                let expected_weight = h_w / h_m;
                assert!(
                    (terms[0].1 - expected_weight).abs() < expected_weight * 1e-9,
                    "weight {} != expected {expected_weight}",
                    terms[0].1
                );
            }
            other => panic!("expected Blend, got {other:?}"),
        }
    }

    /// Given a live anticipated target slot whose interval ENDS at the
    /// boundary date — an in-study delivery, discharged inside the current
    /// horizon (e.g. a `K = 0` sub-stage-lead thermal maturing at the
    /// terminal stage) — when `build_rebind` runs, then it resolves to
    /// `Zero`: the terminal boundary prices no within-horizon delivery. It
    /// must never reject (which would abort a legitimate load) and never fan
    /// out against the source months (which would wrongly `Blend`), even
    /// though the source carries a month whose date would overlap it if it
    /// were wrongly fanned out.
    #[test]
    fn anticipated_target_ending_at_the_boundary_date_zeroes() {
        let source = vec![storage_slot(1), anticipated_slot_at(9, 0, 20_260_301)];
        let boundary_date = ymd(2026, 4, 1);
        let target = vec![
            storage_slot(1),
            anticipated_slot_at(9, 0, 20_260_301).with_interval(
                encode_slot_date(ymd(2026, 3, 1)),
                encode_slot_date(boundary_date),
            ),
        ];

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        assert_eq!(rebind, vec![RebindOp::Copy(0), RebindOp::Zero]);
    }

    /// The predicate's other side: a live anticipated target slot whose
    /// interval reaches PAST the boundary date fans out against the
    /// overlapping source month, never zeroes.
    #[test]
    fn anticipated_target_reaching_past_the_boundary_date_fans_out() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let boundary_date = ymd(2026, 2, 1);
        let target = vec![anticipated_slot_at(9, 100, 20_260_301).with_interval(
            encode_slot_date(ymd(2026, 3, 1)),
            encode_slot_date(ymd(2026, 4, 1)),
        )];

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        assert!(
            matches!(rebind[0], RebindOp::Blend(_)),
            "an interval reaching past the boundary date must fan out, not zero: {:?}",
            rebind[0]
        );
    }

    /// Given a target anticipated slot at the sentinel `interval_start`
    /// (pre-fan-out padding), when `build_rebind` runs, then it resolves to
    /// `Zero` regardless of `boundary_date`, and the reconciliation report
    /// excludes it from every tally — the structural-pad exclusion.
    #[test]
    fn anticipated_sentinel_interval_is_a_structural_pad() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let target = vec![anticipated_slot(9, 100)];
        let boundary_date = arbitrary_boundary_date();

        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();
        assert_eq!(rebind, vec![RebindOp::Zero]);

        let report = report_via_index(&source, &target, &rebind);
        assert_eq!(
            report.anticipated.default_zero, 0,
            "a sentinel-interval Zero must be excluded from the default_zero tally"
        );
        assert_eq!(report.anticipated.copy, 0);
        assert_eq!(report.anticipated.fan_out, 0);
    }

    /// Given a target anticipated slot whose `interval_start` is a raw,
    /// undecodable value (never expected past `read_policy_checkpoint`'s own
    /// date validation, but not ruled out by the type system), when
    /// `build_rebind` runs, then it rejects, naming the slot's identity and
    /// the undecodable raw value.
    #[test]
    fn anticipated_undecodable_interval_rejects_naming_the_slot() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let target =
            vec![anticipated_slot_at(9, 100, 20_260_301).with_interval(20_261_301, 20_260_401)];

        let err = rebind_via_index(&source, &target, ymd(2026, 3, 1)).unwrap_err();

        let msg = err.to_string();
        assert!(msg.contains("entity_id=9"), "must name the entity: {msg}");
        assert!(
            msg.contains("subindex=100"),
            "must name the subindex: {msg}"
        );
        assert!(
            msg.contains("20261301"),
            "must name the undecodable raw value: {msg}"
        );
    }

    /// Given a source already shaped identically to the target (storage, lag,
    /// and a sentinel-dated anticipated slot), when `build_rebind` and
    /// `rebind_cut` run over the source cut, then every resulting coefficient
    /// is bit-identical to the source's own coefficient (`f64::to_bits`) — the
    /// superset property: reconciling a target-shaped source never regresses
    /// today's exact-match load. The sentinel-anticipated position stays
    /// `0.0` on both sides — a masked state dimension never holds a value —
    /// so the forced `Zero` output equals `source`'s own coefficient there.
    #[test]
    fn superset_target_shaped_source_reconciles_bit_identically() {
        let source = vec![
            storage_slot(1),
            inflow_lag_slot(1, 1),
            anticipated_slot(9, 0),
        ];
        let target = source.clone();
        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();
        let cut = owned_cut(vec![10.5, -3.25, 0.0]);

        let coefficients = rebind_cut(&cut, &rebind);

        assert_eq!(coefficients.len(), cut.coefficients.len());
        for (actual, expected) in coefficients.iter().zip(cut.coefficients.iter()) {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "reconciling a target-shaped source must reproduce its coefficients \
                 bit-for-bit: {actual} != {expected}"
            );
        }
    }

    /// Given a source carrying a DATED transit bucket and a DATED anticipated
    /// slot that no target op references (the target has neither family),
    /// when `dropped_source_positions` runs, then both positions are reported
    /// dropped, in ascending order: a dated forward-family slot prices a real
    /// interval the study does not model, so it is a genuine superset drop and
    /// not a structural pad (`is_structural_pad`).
    #[test]
    fn dropped_source_positions_reports_unreferenced_transit_and_anticipated_source_slots() {
        let source = vec![
            storage_slot(1),
            transit_bucket_slot_over(2, 1, 20_260_401, 20_260_501),
            anticipated_slot_at(9, 0, 20_260_401),
        ];
        let target = vec![storage_slot(1)];
        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();

        let dropped = dropped_source_positions(&source, &rebind);

        assert_eq!(dropped, vec![1, 2]);
    }

    /// A source position referenced only by a `Blend` or `Renormalize` term
    /// (never a `Copy`) is not reported dropped — `dropped_source_positions`
    /// counts every referencing op, not `Copy` alone; an unreferenced pad
    /// still is.
    #[test]
    fn dropped_source_positions_blend_and_renormalize_referenced_slots_are_not_dropped() {
        let source = vec![
            storage_slot(1),
            storage_slot(2),
            storage_slot(3),
            storage_slot(4),
        ];
        let rebind = vec![
            RebindOp::Blend(vec![(0, 0.5), (1, 0.5)]),
            RebindOp::Renormalize(vec![(2, 1.0)]),
        ];

        let dropped = dropped_source_positions(&source, &rebind);

        assert_eq!(
            dropped,
            vec![3],
            "positions 0/1 (Blend terms) and 2 (Renormalize term) are referenced; only 3 is \
             dropped"
        );
    }

    /// Given a source with one monthly anticipated slot and a target with two
    /// ring slots exactly tiling that month, when `build_reconciliation_report`
    /// runs over the resulting `Blend` ops, then the anticipated family's
    /// `fan_out` equals the target slot count, `straddling`/`default_zero` are
    /// `0`, and the coverage line renders the expected shape.
    #[test]
    fn build_reconciliation_report_full_coverage_fan_out_matches_target_slot_count() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_401)];
        let boundary_date = ymd(2026, 4, 1);
        let target = vec![
            anticipated_slot_at(9, 100, 20_260_401).with_interval(
                encode_slot_date(ymd(2026, 4, 1)),
                encode_slot_date(ymd(2026, 4, 16)),
            ),
            anticipated_slot_at(9, 101, 20_260_401).with_interval(
                encode_slot_date(ymd(2026, 4, 16)),
                encode_slot_date(ymd(2026, 5, 1)),
            ),
        ];
        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        let report = report_via_index(&source, &target, &rebind);

        assert_eq!(
            report.anticipated.fan_out, 2,
            "N target slots -> fan_out == N"
        );
        assert_eq!(
            report.anticipated.straddling, 0,
            "full coverage: no straddle"
        );
        assert_eq!(report.anticipated.default_zero, 0);
        assert_eq!(
            report.anticipated_coverage.source_interval_count, 1,
            "one source delivery interval (K = 1)"
        );

        let lines = report.detail_lines();
        assert!(
            lines.iter().any(|l| l
                == "anticipated: 1 source delivery intervals fanned to 2 target slots (0 \
                    straddling, overlap-blended), 0 months defaulted"),
            "coverage line must match the expected shape: {lines:?}"
        );
    }

    /// Given a target ring slot straddling a priced month and an unpriced one
    /// (a `Renormalize` op), when `build_reconciliation_report` runs, then the
    /// anticipated family's `straddling` includes that slot and it is also
    /// counted in `fan_out`.
    #[test]
    fn build_reconciliation_report_renormalize_counts_in_fan_out_and_straddling() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let boundary_date = ymd(2026, 2, 26);
        let target = vec![anticipated_slot_at(9, 100, 20_260_301).with_interval(
            encode_slot_date(ymd(2026, 2, 26)),
            encode_slot_date(ymd(2026, 3, 5)),
        )];
        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();
        assert!(
            matches!(rebind[0], RebindOp::Renormalize(_)),
            "fixture must straddle into unpriced time"
        );

        let report = report_via_index(&source, &target, &rebind);

        assert_eq!(
            report.anticipated.fan_out, 1,
            "Renormalize counts toward fan_out"
        );
        assert_eq!(report.anticipated.straddling, 1, "and toward straddling");
    }

    /// Given a target dated anticipated slot with no covered source month
    /// (`Zero`) and a sentinel anticipated slot (also `Zero`), when
    /// `build_reconciliation_report` runs, then the dated slot counts as
    /// `default_zero` while the sentinel slot is excluded — not a default.
    #[test]
    fn build_reconciliation_report_dated_zero_defaults_sentinel_zero_excluded() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let boundary_date = ymd(2026, 5, 1);
        let target = vec![
            anticipated_slot_at(9, 100, 20_260_301).with_interval(
                encode_slot_date(ymd(2026, 5, 1)),
                encode_slot_date(ymd(2026, 5, 8)),
            ),
            anticipated_slot(9, 101),
        ];
        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();
        assert_eq!(rebind, vec![RebindOp::Zero, RebindOp::Zero]);

        let report = report_via_index(&source, &target, &rebind);

        assert_eq!(
            report.anticipated.default_zero, 1,
            "only the dated no-covered-month Zero counts as a default"
        );
        assert_eq!(report.anticipated.fan_out, 0);
        assert_eq!(report.anticipated.copy, 0);
    }

    /// Given a target-shaped source (storage, lag, sentinel anticipated) that
    /// loads bit-identically, when `build_reconciliation_report` runs, then
    /// every family reports only `copy` (the sentinel-anticipated slot is
    /// excluded per its own classification, not counted as `copy` or
    /// `default_zero`), and `fan_out == 0` everywhere.
    #[test]
    fn build_reconciliation_report_target_shaped_superset_reports_copy_only() {
        let source = vec![
            storage_slot(1),
            inflow_lag_slot(1, 1),
            anticipated_slot(9, 0),
        ];
        let target = source.clone();
        let boundary_date = arbitrary_boundary_date();
        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();

        let report = report_via_index(&source, &target, &rebind);

        assert_eq!(report.storage.copy, 1);
        assert_eq!(report.inflow_lag.copy, 1);
        assert_eq!(
            report.anticipated.copy, 0,
            "sentinel Zero is excluded, not copy"
        );
        assert_eq!(
            report.anticipated.default_zero, 0,
            "sentinel Zero is excluded, not a default"
        );
        assert_eq!(report.anticipated.fan_out, 0);
        assert_eq!(report.transit_bucket.fan_out, 0);
        assert_eq!(report.other_identity.fan_out, 0);
    }

    /// Given a dated anticipated slot, when `slot_detail` reads it, then the
    /// `SlotDetail` carries the family, identity, and decoded `[start, end)`
    /// interval.
    #[test]
    fn dropped_slot_detail_carries_the_anticipated_interval() {
        let slot = anticipated_slot_at(33, 1, 20_320_101);

        let detail = slot_detail(&slot);

        assert_eq!(detail.family, "anticipated");
        assert_eq!(detail.entity_id, 33);
        assert_eq!(detail.subindex, 1);
        assert_eq!(detail.interval, Some((ymd(2032, 1, 1), ymd(2032, 2, 1))));
        assert_eq!(detail.reference_date, None);
    }

    /// Given an inflow-lag slot carrying a `reference_date`, when
    /// `slot_detail` reads it, then the `SlotDetail` carries the decoded
    /// `reference_date` and no interval.
    #[test]
    fn dropped_slot_detail_carries_the_inflow_lag_reference_date() {
        let slot = inflow_lag_slot(4, 2).with_reference_date(20_300_301);

        let detail = slot_detail(&slot);

        assert_eq!(detail.family, "inflow-lag");
        assert_eq!(detail.entity_id, 4);
        assert_eq!(detail.subindex, 2);
        assert_eq!(detail.reference_date, Some(ymd(2030, 3, 1)));
        assert_eq!(detail.interval, None);
    }

    /// Given a storage slot, when `slot_detail` reads it, then the
    /// `SlotDetail` carries neither an interval nor a reference date —
    /// storage populates no date field.
    #[test]
    fn dropped_slot_detail_for_storage_carries_no_date() {
        let slot = storage_slot(7);

        let detail = slot_detail(&slot);

        assert_eq!(detail.family, "storage");
        assert_eq!(detail.entity_id, 7);
        assert_eq!(detail.subindex, 0);
        assert_eq!(detail.interval, None);
        assert_eq!(detail.reference_date, None);
    }

    /// Given a target ring slot straddling a priced month and an unpriced one
    /// (the same `Renormalize` fixture as
    /// `build_reconciliation_report_renormalize_counts_in_fan_out_and_straddling`),
    /// when `build_reconciliation_report` runs, then `straddling_slots`
    /// carries that TARGET slot's own `[start, end)` span, never the source
    /// month it straddles into.
    #[test]
    fn straddling_slot_detail_carries_the_target_span() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_301)];
        let boundary_date = ymd(2026, 2, 26);
        let target = vec![anticipated_slot_at(9, 100, 20_260_301).with_interval(
            encode_slot_date(ymd(2026, 2, 26)),
            encode_slot_date(ymd(2026, 3, 5)),
        )];
        let rebind = rebind_via_index(&source, &target, boundary_date).unwrap();
        assert!(
            matches!(rebind[0], RebindOp::Renormalize(_)),
            "fixture must straddle into unpriced time"
        );

        let report = report_via_index(&source, &target, &rebind);

        assert_eq!(report.anticipated.straddling, 1);
        assert_eq!(report.straddling_slots.len(), 1);
        let detail = &report.straddling_slots[0];
        assert_eq!(detail.family, "anticipated");
        assert_eq!(detail.entity_id, 9);
        assert_eq!(detail.subindex, 100);
        assert_eq!(
            detail.interval,
            Some((ymd(2026, 2, 26), ymd(2026, 3, 5))),
            "the target slot's OWN span, not the source month it straddles into"
        );
    }

    /// Given a source pricing hydro 2's storage and a target holding hydro
    /// 2's post-boundary transit bucket, when `build_reconciliation_report`
    /// runs, then `filled_from_storage_slots` carries that TARGET bucket's own
    /// arrival interval.
    #[test]
    fn filled_slot_detail_carries_the_target_bucket_interval() {
        let source = vec![storage_slot(2)];
        let target = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 8)),
            encode_slot_date(ymd(2026, 4, 15)),
        )];
        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();
        assert_eq!(rebind, vec![RebindOp::FillFromStorage(0)]);

        let report = report_via_index(&source, &target, &rebind);

        assert_eq!(report.filled_from_storage_slots.len(), 1);
        let detail = &report.filled_from_storage_slots[0];
        assert_eq!(detail.family, "transit-bucket");
        assert_eq!(detail.entity_id, 2);
        assert_eq!(detail.interval, Some((ymd(2026, 4, 8), ymd(2026, 4, 15))));
    }

    fn filled_transit_report() -> BoundaryReconciliationReport {
        let source = vec![storage_slot(2)];
        let target = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 8)),
            encode_slot_date(ymd(2026, 4, 15)),
        )];
        let rebind = rebind_via_index(&source, &target, ymd(2026, 4, 1)).unwrap();
        report_via_index(&source, &target, &rebind)
    }

    /// Given a source pricing hydro 2's storage and a target holding hydro
    /// 2's post-boundary transit bucket, when the report is serialized, then
    /// the entry is `filled_from_storage` with the receiver's storage slot as
    /// its one source at weight `1.0`.
    #[test]
    fn transit_bucket_mapping_fill_names_the_receiver_storage() {
        let report = filled_transit_report();
        assert_eq!(
            report.transit_bucket_mapping[0].resolution,
            TransitBucketResolution::FilledFromStorage
        );

        let value = serde_json::to_value(&report).unwrap();
        let entry = &value["transit_bucket_mapping"][0];
        assert_eq!(entry["resolution"], "filled_from_storage");
        assert_eq!(entry["target"]["family"], "transit-bucket");
        assert_eq!(
            entry["target"]["interval"],
            serde_json::json!(["2026-04-08", "2026-04-15"])
        );
        let sources = entry["sources"].as_array().unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0]["slot"]["family"], "storage");
        assert_eq!(sources[0]["slot"]["entity_id"], 2);
        assert_eq!(sources[0]["slot"]["subindex"], 0);
        assert_eq!(sources[0]["weight"], 1.0);
    }

    /// Given a sentinel-interval transit-bucket target (a structural pad),
    /// when the report is built, then the mapping holds no entry for it.
    #[test]
    fn transit_bucket_mapping_skips_structural_pads() {
        let source = vec![transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 1)),
            encode_slot_date(ymd(2026, 5, 1)),
        )];
        let target = vec![transit_bucket_slot(2, 1)];
        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();
        assert_eq!(rebind, vec![RebindOp::Zero]);

        let report = report_via_index(&source, &target, &rebind);

        assert!(report.transit_bucket_mapping.is_empty());
    }

    /// Given a storage target resolved by `Copy`, when the report is built,
    /// then the mapping holds no entry for it.
    #[test]
    fn transit_bucket_mapping_skips_non_transit_targets() {
        let source = vec![storage_slot(1)];
        let target = vec![storage_slot(1)];
        let rebind = rebind_via_index(&source, &target, arbitrary_boundary_date()).unwrap();
        assert_eq!(rebind, vec![RebindOp::Copy(0)]);

        let report = report_via_index(&source, &target, &rebind);

        assert!(report.transit_bucket_mapping.is_empty());
    }

    /// Every resolution serializes as its `snake_case` name.
    #[test]
    fn transit_bucket_mapping_resolutions_serialize_in_snake_case() {
        let names = [
            TransitBucketResolution::FanOut,
            TransitBucketResolution::Straddling,
            TransitBucketResolution::FilledFromStorage,
            TransitBucketResolution::DefaultZero,
        ]
        .map(|resolution| serde_json::to_value(resolution).unwrap());

        assert_eq!(
            names,
            [
                "fan_out",
                "straddling",
                "filled_from_storage",
                "default_zero"
            ]
            .map(serde_json::Value::from)
        );
    }

    fn mapping_fixture() -> (Vec<EntitySlot>, Vec<EntitySlot>) {
        let transit = |hydro, lag, start: NaiveDate, end: NaiveDate| {
            transit_bucket_slot_over(hydro, lag, encode_slot_date(start), encode_slot_date(end))
        };
        let source = vec![
            storage_slot(1),
            storage_slot(2),
            transit(1, 1, ymd(2027, 1, 1), ymd(2027, 1, 8)),
            transit(1, 2, ymd(2027, 1, 8), ymd(2027, 1, 22)),
        ];
        let target = vec![
            storage_slot(1),
            transit(1, 1, ymd(2027, 1, 1), ymd(2027, 1, 11)),
            transit(1, 2, ymd(2027, 1, 4), ymd(2027, 1, 25)),
            transit(2, 1, ymd(2027, 1, 1), ymd(2027, 1, 8)),
            transit(3, 1, ymd(2027, 2, 1), ymd(2027, 2, 8)),
            transit_bucket_slot(1, 4),
        ];
        (source, target)
    }

    #[test]
    fn transit_bucket_mapping_pins_hand_derived_weights() {
        type Slot = (&'static str, i32, u32, Option<(NaiveDate, NaiveDate)>);
        type Entry<'a> = (Slot, TransitBucketResolution, &'a [(Slot, f64)]);
        let transit = |hydro, lag, start: NaiveDate, end: NaiveDate| -> Slot {
            ("transit-bucket", hydro, lag, Some((start, end)))
        };
        let slot_key = |d: &SlotDetail| (d.family, d.entity_id, d.subindex, d.interval);

        let (source, target) = mapping_fixture();
        let rebind = rebind_via_index(&source, &target, ymd(2027, 1, 1)).unwrap();
        assert_eq!(
            rebind,
            vec![
                RebindOp::Copy(0),
                RebindOp::Blend(vec![(2, 168.0 / 240.0), (3, 72.0 / 240.0)]),
                RebindOp::Renormalize(vec![(2, 96.0 / 432.0), (3, 336.0 / 432.0)]),
                RebindOp::FillFromStorage(1),
                RebindOp::Zero,
                RebindOp::Zero,
            ]
        );

        let first_week = transit(1, 1, ymd(2027, 1, 1), ymd(2027, 1, 8));
        let next_fortnight = transit(1, 2, ymd(2027, 1, 8), ymd(2027, 1, 22));
        let expected: [Entry; 4] = [
            (
                transit(1, 1, ymd(2027, 1, 1), ymd(2027, 1, 11)),
                TransitBucketResolution::FanOut,
                &[(first_week, 168.0 / 240.0), (next_fortnight, 72.0 / 240.0)],
            ),
            (
                transit(1, 2, ymd(2027, 1, 4), ymd(2027, 1, 25)),
                TransitBucketResolution::Straddling,
                &[(first_week, 96.0 / 432.0), (next_fortnight, 336.0 / 432.0)],
            ),
            (
                transit(2, 1, ymd(2027, 1, 1), ymd(2027, 1, 8)),
                TransitBucketResolution::FilledFromStorage,
                &[(("storage", 2, 0, None), 1.0)],
            ),
            (
                transit(3, 1, ymd(2027, 2, 1), ymd(2027, 2, 8)),
                TransitBucketResolution::DefaultZero,
                &[],
            ),
        ];

        let report = report_via_index(&source, &target, &rebind);
        let entries = &report.transit_bucket_mapping;
        assert_eq!(entries.len(), expected.len());
        for (i, (entry, (want_target, want_resolution, want_sources))) in
            entries.iter().zip(expected).enumerate()
        {
            assert_eq!(
                slot_key(&entry.target),
                want_target,
                "mapping entry {i}: target"
            );
            assert_eq!(
                entry.resolution, want_resolution,
                "mapping entry {i}: resolution"
            );
            assert_eq!(
                entry.sources.len(),
                want_sources.len(),
                "mapping entry {i}: source count"
            );
            for (j, (got, &(want_slot, want_weight))) in
                entry.sources.iter().zip(want_sources).enumerate()
            {
                assert_eq!(
                    slot_key(&got.slot),
                    want_slot,
                    "mapping entry {i} source {j}: slot"
                );
                assert_eq!(
                    got.weight.to_bits(),
                    want_weight.to_bits(),
                    "mapping entry {i} source {j}: weight {} != {want_weight}",
                    got.weight
                );
            }
        }
    }

    #[test]
    fn transit_bucket_mapping_rebuilds_the_applied_coefficients() {
        fn position_of(manifest: &[EntitySlot], detail: &SlotDetail) -> usize {
            manifest
                .iter()
                .position(|slot| {
                    let candidate = slot_detail(slot);
                    candidate.family == detail.family
                        && candidate.entity_id == detail.entity_id
                        && candidate.subindex == detail.subindex
                        && candidate.interval == detail.interval
                })
                .unwrap_or_else(|| panic!("mapping names a slot the manifest lacks: {detail:?}"))
        }

        let (source, target) = mapping_fixture();
        let rebind = rebind_via_index(&source, &target, ymd(2027, 1, 1)).unwrap();
        let report = report_via_index(&source, &target, &rebind);
        let cut = owned_cut(vec![-11.5, -7.25, -3.125, -1.0625]);
        let applied = rebind_cut(&cut, &rebind);

        assert_eq!(report.transit_bucket_mapping.len(), 4);
        for entry in &report.transit_bucket_mapping {
            let target_pos = position_of(&target, &entry.target);
            let listed: Vec<usize> = entry
                .sources
                .iter()
                .map(|s| position_of(&source, &s.slot))
                .collect();

            // a two-term f64 sum is commutative bit for bit; only this check sees a term reversal
            let op_positions: Vec<usize> = match &rebind[target_pos] {
                RebindOp::Copy(pos) | RebindOp::FillFromStorage(pos) => vec![*pos],
                RebindOp::Blend(terms) | RebindOp::Renormalize(terms) => {
                    terms.iter().map(|&(pos, _)| pos).collect()
                }
                RebindOp::Zero | RebindOp::Reject { .. } => Vec::new(),
            };
            assert_eq!(
                listed, op_positions,
                "target {target_pos}: mapped source positions must follow the op's term order"
            );

            let rebuilt: f64 = listed
                .iter()
                .zip(&entry.sources)
                .map(|(&pos, s)| cut.coefficients[pos] * s.weight)
                .sum();
            let actual = applied[target_pos];
            if entry.resolution == TransitBucketResolution::DefaultZero {
                // an empty f64 sum can be -0.0, which to_bits tells apart from 0.0
                assert!(
                    rebuilt == 0.0 && actual == 0.0,
                    "target {target_pos}: default_zero rebuilt {rebuilt}, applied {actual}"
                );
            } else {
                assert_eq!(
                    rebuilt.to_bits(),
                    actual.to_bits(),
                    "target {target_pos}: rebuilt {rebuilt}, applied {actual}"
                );
            }
        }
    }

    /// A source manifest's two dropped slots (a transit bucket and an
    /// anticipated slot the target models neither of) are declared in one
    /// order; a second manifest declares the SAME two slots at swapped
    /// positions. `dropped_source_slots` must reflect each manifest's own
    /// ascending source position — checked with TWO simultaneous differences
    /// so a content-derived order (e.g. sorted by entity id, which would
    /// coincidentally match both manifests here) cannot pass unnoticed — and
    /// the two reports' entry sets must be equal regardless of declaration
    /// order.
    #[test]
    fn dropped_slot_details_are_declaration_order_invariant() {
        let transit = transit_bucket_slot_over(
            2,
            1,
            encode_slot_date(ymd(2026, 4, 1)),
            encode_slot_date(ymd(2026, 5, 1)),
        );
        let anticipated = anticipated_slot_at(9, 0, 20_320_101);
        let target = vec![storage_slot(1)];
        let boundary_date = arbitrary_boundary_date();

        let source_a = vec![storage_slot(1), transit.clone(), anticipated.clone()];
        let rebind_a = rebind_via_index(&source_a, &target, boundary_date).unwrap();
        let report_a = report_via_index(&source_a, &target, &rebind_a);

        let source_b = vec![storage_slot(1), anticipated.clone(), transit.clone()];
        let rebind_b = rebind_via_index(&source_b, &target, boundary_date).unwrap();
        let report_b = report_via_index(&source_b, &target, &rebind_b);

        assert_eq!(report_a.dropped_source_slots.len(), 2);
        assert_eq!(report_b.dropped_source_slots.len(), 2);

        assert_eq!(
            report_a.dropped_source_slots[0].family, "transit-bucket",
            "manifest A declares transit (source position 1) before anticipated (position 2)"
        );
        assert_eq!(report_a.dropped_source_slots[1].family, "anticipated");

        assert_eq!(
            report_b.dropped_source_slots[0].family, "anticipated",
            "manifest B declares anticipated (position 1) before transit (position 2) — swapped \
             from A"
        );
        assert_eq!(report_b.dropped_source_slots[1].family, "transit-bucket");

        let entry_set = |report: &BoundaryReconciliationReport| {
            let mut entries: Vec<(&'static str, i32, u32)> = report
                .dropped_source_slots
                .iter()
                .map(|d| (d.family, d.entity_id, d.subindex))
                .collect();
            entries.sort_unstable();
            entries
        };
        assert_eq!(
            entry_set(&report_a),
            entry_set(&report_b),
            "the two reports must carry the same dropped entries regardless of declaration order"
        );
    }

    /// Given a report with seven dropped slots, when `detail_lines` renders,
    /// then it emits five `dropped:` lines and one `... and 2 more` line —
    /// the rendering cap.
    #[test]
    fn detail_lines_caps_dropped_entries_at_five_with_a_remainder_line() {
        let dropped_source_slots: Vec<SlotDetail> = (0..7)
            .map(|i| SlotDetail {
                family: "anticipated",
                entity_id: i,
                subindex: 0,
                interval: None,
                reference_date: None,
            })
            .collect();
        let report = BoundaryReconciliationReport {
            reconciled: true,
            dropped_source_slots,
            ..BoundaryReconciliationReport::default()
        };

        let lines = report.detail_lines();

        let dropped_lines: Vec<&String> = lines
            .iter()
            .filter(|l| l.starts_with("dropped: "))
            .collect();
        assert_eq!(
            dropped_lines.len(),
            5,
            "cap at five dropped lines: {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l == "... and 2 more"),
            "must state the remainder count: {lines:?}"
        );
    }

    /// Given a report with seven filled slots, when `detail_lines` renders,
    /// then it emits five `filled:` lines and one `... and 2 more` line, and
    /// the transit-bucket family line carries the count.
    #[test]
    fn detail_lines_caps_filled_entries_at_five_with_a_remainder_line() {
        let filled_from_storage_slots: Vec<SlotDetail> = (0..7)
            .map(|i| SlotDetail {
                family: "transit-bucket",
                entity_id: i,
                subindex: 0,
                interval: None,
                reference_date: None,
            })
            .collect();
        let report = BoundaryReconciliationReport {
            reconciled: true,
            transit_bucket: FamilyTally {
                filled_from_storage: 7,
                ..FamilyTally::default()
            },
            filled_from_storage_slots,
            ..BoundaryReconciliationReport::default()
        };

        let lines = report.detail_lines();

        let filled_lines: Vec<&String> =
            lines.iter().filter(|l| l.starts_with("filled: ")).collect();
        assert_eq!(filled_lines.len(), 5, "cap at five filled lines: {lines:?}");
        assert!(
            lines.iter().any(|l| l == "... and 2 more"),
            "must state the remainder count: {lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("transit-bucket:") && l.contains("FILLED=7")),
            "the family line must carry the filled count: {lines:?}"
        );
    }

    /// The default report (the shape `load_boundary_cuts` stores on its
    /// empty-manifest / dimension-only skip path) is `reconciled == false`,
    /// renders a dimension-only summary line, and carries no per-family detail.
    #[test]
    fn boundary_reconciliation_report_default_is_unreconciled_with_dimension_only_render() {
        let report = BoundaryReconciliationReport::default();

        assert!(!report.reconciled);
        assert!(
            report.summary_line().contains("dimension-only"),
            "must state a dimension-only load: {}",
            report.summary_line()
        );
        assert!(
            report.summary_line().ends_with("; no per-family tally"),
            "{}",
            report.summary_line()
        );
        assert!(
            report.detail_lines().is_empty(),
            "the skip path carries no per-family detail"
        );
    }

    #[test]
    fn par_order_differences_serialize_as_an_always_present_sorted_list() {
        let difference = |hydro_id, season, source_order, destination_order| ParOrderDifference {
            hydro_id,
            season,
            source_order,
            destination_order,
        };
        let report = BoundaryReconciliationReport {
            par_order_differences: vec![difference(1, 0, 4, 2), difference(3, 1, 3, 1)],
            ..BoundaryReconciliationReport::default()
        };

        let value = serde_json::to_value(&report).unwrap();

        let entries = value["par_order_differences"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["hydro_id"], 1);
        assert_eq!(entries[1]["hydro_id"], 3);
        for entry in entries {
            let mut keys: Vec<&str> = entry
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                ["destination_order", "hydro_id", "season", "source_order"]
            );
        }
        let default_value = serde_json::to_value(BoundaryReconciliationReport::default()).unwrap();
        assert_eq!(
            default_value["par_order_differences"],
            serde_json::json!([])
        );
    }

    #[test]
    fn destination_inflow_scheme_serializes_as_null_when_unset() {
        let value = serde_json::to_value(BoundaryReconciliationReport::default()).unwrap();

        assert_eq!(
            value.as_object().unwrap().get("destination_inflow_scheme"),
            Some(&serde_json::Value::Null)
        );
    }

    /// Given a report with seven PAR-order differences and scheme `OutOfSample`,
    /// when `par_order_difference_lines` renders, then it emits the header
    /// naming the count and the scheme, five entries in list order and a
    /// `... and 2 more` line, whether or not the report is reconciled.
    #[test]
    fn par_order_difference_lines_render_a_count_and_a_capped_sample() {
        let report = BoundaryReconciliationReport {
            par_order_differences: (1..=7)
                .map(|hydro_id| ParOrderDifference {
                    hydro_id,
                    season: 2,
                    source_order: 4,
                    destination_order: 3,
                })
                .collect(),
            destination_inflow_scheme: Some(RawSamplingScheme::OutOfSample),
            ..BoundaryReconciliationReport::default()
        };

        let mut expected = vec![
            "PAR order differs from the source at 7 hydro-season pair(s); cuts loaded unchanged \
             (destination inflow scheme: out_of_sample)"
                .to_string(),
        ];
        expected.extend((1..=5).map(|hydro_id| {
            format!("  Hydro (id={hydro_id}) season 2: source order 4, destination order 3")
        }));
        expected.push("... and 2 more".to_string());
        assert_eq!(report.par_order_difference_lines(&[]), expected);
    }

    #[test]
    fn par_order_difference_lines_cite_the_plant_by_name_and_id() {
        let report = BoundaryReconciliationReport {
            par_order_differences: vec![ParOrderDifference {
                hydro_id: 6,
                season: 2,
                source_order: 4,
                destination_order: 3,
            }],
            destination_inflow_scheme: Some(RawSamplingScheme::OutOfSample),
            ..BoundaryReconciliationReport::default()
        };
        let furnas = crate::test_support::builders::make_hydro(
            EntityId(6),
            crate::test_support::builders::HydroSpec {
                name: "FURNAS".to_string(),
                ..crate::test_support::builders::HydroSpec::default()
            },
        );

        assert_eq!(
            report.par_order_difference_lines(&[furnas])[1],
            r#"  Hydro "FURNAS" (id=6) season 2: source order 4, destination order 3"#
        );
    }

    #[test]
    fn par_order_difference_lines_are_empty_without_differences() {
        assert!(
            BoundaryReconciliationReport::default()
                .par_order_difference_lines(&[])
                .is_empty()
        );
    }

    /// Under the `external` scheme the lags are state and the cuts load unchanged, so the
    /// console carries no PAR-order line while the report keeps every difference.
    #[test]
    fn par_order_difference_lines_are_empty_under_the_external_scheme() {
        let report = BoundaryReconciliationReport {
            par_order_differences: vec![ParOrderDifference {
                hydro_id: 1,
                season: 0,
                source_order: 2,
                destination_order: 1,
            }],
            destination_inflow_scheme: Some(RawSamplingScheme::External),
            ..BoundaryReconciliationReport::default()
        };

        assert!(report.par_order_difference_lines(&[]).is_empty());
        assert_eq!(report.par_order_differences.len(), 1);
    }

    #[test]
    fn par_order_difference_lines_spell_the_scheme_as_serde_does() {
        let spelled = |scheme: Option<RawSamplingScheme>| {
            let report = BoundaryReconciliationReport {
                par_order_differences: vec![ParOrderDifference {
                    hydro_id: 1,
                    season: 0,
                    source_order: 2,
                    destination_order: 1,
                }],
                destination_inflow_scheme: scheme,
                ..BoundaryReconciliationReport::default()
            };
            report.par_order_difference_lines(&[]).remove(0)
        };

        for scheme in [
            RawSamplingScheme::InSample,
            RawSamplingScheme::OutOfSample,
            RawSamplingScheme::Historical,
        ] {
            let spelling = serde_json::to_value(scheme).unwrap();
            assert!(
                spelled(Some(scheme)).ends_with(&format!(
                    "(destination inflow scheme: {})",
                    spelling.as_str().unwrap()
                )),
                "{scheme:?}"
            );
        }
        assert!(spelled(None).ends_with("(destination inflow scheme: unknown)"));
    }

    /// `summary_line()`'s reconciled-path wording is a correctness contract for
    /// `novomodelo validate` (asserted byte-exact by `cli_validate.rs`).
    #[test]
    fn summary_line_reconciled_wording_is_byte_exact() {
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                copy: 2184,
                ..FamilyTally::default()
            },
            inflow_lag: FamilyTally {
                fan_out: 7,
                ..FamilyTally::default()
            },
            transit_bucket: FamilyTally {
                filled_from_storage: 3,
                dropped_source: 2,
                ..FamilyTally::default()
            },
            anticipated: FamilyTally {
                default_zero: 5,
                ..FamilyTally::default()
            },
            ..BoundaryReconciliationReport::default()
        };

        assert_eq!(
            report.summary_line(),
            "boundary reconciliation: 2184 copied, 7 mapped by date, 3 filled from storage, 5 \
             defaulted to 0.0"
        );
    }

    /// Given five families whose every `FamilyTally` field is distinct and
    /// non-zero, when `tally_totals` runs, then each field is the sum of that
    /// field alone across the families.
    #[test]
    fn tally_totals_sums_every_field_across_families() {
        let scaled = |k: usize| FamilyTally {
            copy: k,
            fan_out: 2 * k,
            straddling: 3 * k,
            filled_from_storage: 4 * k,
            default_zero: 5 * k,
            dropped_source: 6 * k,
        };
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: scaled(1),
            inflow_lag: scaled(10),
            transit_bucket: scaled(100),
            anticipated: scaled(1000),
            other_identity: scaled(10_000),
            ..BoundaryReconciliationReport::default()
        };

        let totals = report.tally_totals();

        assert_eq!(totals.copy, 11_111);
        assert_eq!(totals.fan_out, 22_222);
        assert_eq!(totals.straddling, 33_333);
        assert_eq!(totals.filled_from_storage, 44_444);
        assert_eq!(totals.default_zero, 55_555);
        assert_eq!(totals.dropped_source, 66_666);
    }

    /// Given a report whose `storage.dropped_source` is 2 and whose
    /// `anticipated.dropped_source` is 1, when `superset_summary` runs, then
    /// it names both dropping families with their counts, with no prefix,
    /// suffix, or trailing punctuation.
    #[test]
    fn superset_summary_names_every_dropping_family_with_its_count() {
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                dropped_source: 2,
                ..FamilyTally::default()
            },
            anticipated: FamilyTally {
                dropped_source: 1,
                ..FamilyTally::default()
            },
            ..BoundaryReconciliationReport::default()
        };

        assert_eq!(
            report.superset_summary().map(|summary| summary.to_string()),
            Some(
                "3 source slot(s) price entities this study does not model (storage: 2, \
                 anticipated: 1)"
                    .to_string()
            )
        );
    }

    /// A reconciled report whose every family's `dropped_source` is `0`
    /// carries no superset — `superset_summary` returns `None`.
    #[test]
    fn superset_summary_is_none_when_nothing_dropped() {
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                copy: 4,
                ..FamilyTally::default()
            },
            ..BoundaryReconciliationReport::default()
        };

        assert_eq!(report.superset_summary(), None);
    }

    /// Given a report dropping more in `anticipated` than in `storage`, when
    /// `superset_summary` runs, then `storage` still appears first — the
    /// structural-families-first ordering is [`Self::families`]'s
    /// declaration order, not a count sort.
    #[test]
    fn superset_summary_orders_storage_before_anticipated() {
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                dropped_source: 1,
                ..FamilyTally::default()
            },
            anticipated: FamilyTally {
                dropped_source: 5,
                ..FamilyTally::default()
            },
            ..BoundaryReconciliationReport::default()
        };

        assert_eq!(
            report.superset_summary().map(|summary| summary.to_string()),
            Some(
                "6 source slot(s) price entities this study does not model (storage: 1, \
                 anticipated: 5)"
                    .to_string()
            )
        );
    }

    /// The unreconciled default report ([`BoundaryReconciliationReport::default`],
    /// the shape `load_boundary_cuts` stores on its skip path) carries every
    /// tally at zero, so `superset_summary` returns `None` by construction.
    #[test]
    fn superset_summary_is_none_on_the_unreconciled_default_report() {
        assert_eq!(
            BoundaryReconciliationReport::default().superset_summary(),
            None
        );
    }

    fn dropped_slot(
        family: &'static str,
        entity_id: i32,
        interval: Option<(NaiveDate, NaiveDate)>,
    ) -> SlotDetail {
        SlotDetail {
            family,
            entity_id,
            subindex: 0,
            interval,
            reference_date: None,
        }
    }

    /// Given dropped `anticipated` slots of two source ids over two delivery months, when
    /// `dropped_source_line` runs, then each id appears once, ascending, with the span of the
    /// family's deliveries; with a dropped `storage` slot too, `storage` comes first and
    /// carries no span.
    #[test]
    fn dropped_source_line_names_the_source_ids_and_the_delivery_span() {
        let march = Some((ymd(2026, 3, 1), ymd(2026, 4, 1)));
        let april = Some((ymd(2026, 4, 1), ymd(2026, 5, 1)));
        let report = BoundaryReconciliationReport {
            reconciled: true,
            anticipated: FamilyTally {
                dropped_source: 4,
                ..FamilyTally::default()
            },
            dropped_source_slots: vec![
                dropped_slot("anticipated", 33, march),
                dropped_slot("anticipated", 71, march),
                dropped_slot("anticipated", 33, april),
                dropped_slot("anticipated", 71, april),
            ],
            ..BoundaryReconciliationReport::default()
        };

        assert_eq!(
            report.dropped_source_line(),
            Some(
                "4 source slot(s) price entities this study does not model (anticipated: 4); \
                 source-study ids: anticipated 33, 71 @ [2026-03-01, 2026-05-01)"
                    .to_string()
            )
        );

        let with_storage = BoundaryReconciliationReport {
            storage: FamilyTally {
                dropped_source: 1,
                ..FamilyTally::default()
            },
            dropped_source_slots: vec![
                dropped_slot("anticipated", 71, april),
                dropped_slot("anticipated", 33, march),
                dropped_slot("anticipated", 71, march),
                dropped_slot("anticipated", 33, april),
                dropped_slot("storage", 1, None),
            ],
            ..report
        };

        assert_eq!(
            with_storage.dropped_source_line(),
            Some(
                "5 source slot(s) price entities this study does not model (storage: 1, \
                 anticipated: 4); source-study ids: storage 1; anticipated 33, 71 @ \
                 [2026-03-01, 2026-05-01)"
                    .to_string()
            )
        );
    }

    #[test]
    fn dropped_source_line_is_none_when_nothing_dropped() {
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                copy: 4,
                ..FamilyTally::default()
            },
            ..BoundaryReconciliationReport::default()
        };

        assert_eq!(report.dropped_source_line(), None);
    }

    #[test]
    fn dropped_source_line_without_slot_details_is_the_superset_summary() {
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                dropped_source: 2,
                ..FamilyTally::default()
            },
            anticipated: FamilyTally {
                dropped_source: 1,
                ..FamilyTally::default()
            },
            ..BoundaryReconciliationReport::default()
        };

        assert!(report.dropped_source_line().is_some());
        assert_eq!(
            report.dropped_source_line(),
            report.superset_summary().map(|summary| summary.to_string())
        );
    }

    /// Given dropped `storage` and `anticipated` slots in unsorted order, when
    /// `dropped_source_detail` runs, then each family is one group in family order, with its
    /// ids sorted and deduplicated and the span of its dated slots, and the detail renders as
    /// `dropped_source_line` does.
    #[test]
    fn dropped_source_detail_groups_the_ids_per_family() {
        let march = Some((ymd(2026, 3, 1), ymd(2026, 4, 1)));
        let april = Some((ymd(2026, 4, 1), ymd(2026, 5, 1)));
        let report = BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                dropped_source: 1,
                ..FamilyTally::default()
            },
            anticipated: FamilyTally {
                dropped_source: 4,
                ..FamilyTally::default()
            },
            dropped_source_slots: vec![
                dropped_slot("anticipated", 71, april),
                dropped_slot("anticipated", 33, march),
                dropped_slot("anticipated", 71, march),
                dropped_slot("anticipated", 33, april),
                dropped_slot("storage", 1, None),
            ],
            ..BoundaryReconciliationReport::default()
        };

        let expected = DroppedSourceDetail {
            summary: SupersetSummary {
                total: 5,
                per_family: vec![
                    (Some(StateFamily::HydroStorage), 1),
                    (Some(StateFamily::AnticipatedThermalState), 4),
                ],
            },
            groups: vec![
                DroppedSourceGroup {
                    family: Some(StateFamily::HydroStorage),
                    ids: vec![1],
                    span: None,
                },
                DroppedSourceGroup {
                    family: Some(StateFamily::AnticipatedThermalState),
                    ids: vec![33, 71],
                    span: Some((ymd(2026, 3, 1), ymd(2026, 5, 1))),
                },
            ],
        };
        assert_eq!(report.dropped_source_detail(), Some(expected));
        assert_eq!(
            report
                .dropped_source_detail()
                .map(|detail| detail.to_string()),
            report.dropped_source_line()
        );
        assert_eq!(
            BoundaryReconciliationReport::default().dropped_source_detail(),
            None
        );
    }

    /// Given seven PAR-order differences, when `par_order_detail` runs, then the model carries
    /// the first five, the two beyond them and the scheme, and its lines are
    /// `par_order_difference_lines`.
    #[test]
    fn par_order_detail_caps_the_shown_pairs() {
        let report = BoundaryReconciliationReport {
            par_order_differences: (1..=7)
                .map(|hydro_id| ParOrderDifference {
                    hydro_id,
                    season: 2,
                    source_order: 4,
                    destination_order: 3,
                })
                .collect(),
            destination_inflow_scheme: Some(RawSamplingScheme::OutOfSample),
            ..BoundaryReconciliationReport::default()
        };

        let detail = report.par_order_detail(&[]).unwrap();
        assert_eq!(detail.total, 7);
        assert_eq!(detail.scheme, Some(RawSamplingScheme::OutOfSample));
        let shown: Vec<_> = detail
            .shown
            .iter()
            .map(|(hydro, difference)| (hydro.to_string(), *difference))
            .collect();
        let expected: Vec<_> = report.par_order_differences[..5]
            .iter()
            .map(|difference| (format!("Hydro (id={})", difference.hydro_id), *difference))
            .collect();
        assert_eq!(shown, expected);
        assert_eq!(detail.more, 2);
        assert_eq!(detail.lines(), report.par_order_difference_lines(&[]));
    }

    /// Under the `external` scheme the model carries no detail while the report keeps every
    /// difference; without differences there is none either.
    #[test]
    fn par_order_detail_is_none_under_the_external_scheme() {
        let report = BoundaryReconciliationReport {
            par_order_differences: vec![ParOrderDifference {
                hydro_id: 1,
                season: 0,
                source_order: 2,
                destination_order: 1,
            }],
            destination_inflow_scheme: Some(RawSamplingScheme::External),
            ..BoundaryReconciliationReport::default()
        };

        assert_eq!(report.par_order_detail(&[]), None);
        assert_eq!(report.par_order_differences.len(), 1);
        assert_eq!(
            BoundaryReconciliationReport::default().par_order_detail(&[]),
            None
        );
    }

    /// A single fixed window one whole week fully inside a priced source month
    /// (April, `H_M = 30·24`) folds to the hand-computed `(overlap/H_M)·value`
    /// at the source month's own position.
    #[test]
    fn build_boundary_fold_single_window_yields_hand_computed_factor() {
        let source = vec![storage_slot(1), anticipated_slot_at(9, 0, 20_260_401)];
        let k = 1;
        let value = 50.0;
        let windows = vec![fixed_window(9, ymd(2026, 4, 8), ymd(2026, 4, 15), value)];

        let fold = fold_via_index(&source, &windows);

        assert_eq!(fold.len(), 1);
        assert_eq!(fold[0].0, k);
        let expected = (7.0 * 24.0 / (30.0 * 24.0)) * value;
        assert!(
            (fold[0].1 - expected).abs() < expected * 1e-9,
            "factor {} != expected {expected}",
            fold[0].1
        );
    }

    /// A transit-bucket slot sharing the SAME `entity_id` and delivery span
    /// as an anticipated slot must never be folded in: the index's lookup
    /// key carries the family byte, so a transit slot (a different family,
    /// same id) is invisible to the anticipated fold — the guarantee that
    /// keeps a future transit-widened index from double-counting.
    #[test]
    fn boundary_fold_ignores_transit_slots_sharing_an_entity_id() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_401)];
        let windows = vec![fixed_window(9, ymd(2026, 4, 8), ymd(2026, 4, 15), 50.0)];
        let baseline = fold_via_index(&source, &windows);

        let mut with_transit = source.clone();
        with_transit.push(transit_bucket_slot(9, 1).with_interval(
            encode_slot_date(ymd(2026, 4, 1)),
            encode_slot_date(ymd(2026, 5, 1)),
        ));
        let with_transit_fold = fold_via_index(&with_transit, &windows);

        assert_eq!(
            baseline, with_transit_fold,
            "a transit slot sharing entity_id must never be folded into the anticipated intercept"
        );
    }

    /// A fixed window in a month the source carries no anticipated slot for
    /// contributes nothing — mirrors `RebindOp::Zero`, an empty fold.
    #[test]
    fn build_boundary_fold_no_overlapping_source_month_is_empty() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_401)];
        let windows = vec![fixed_window(9, ymd(2026, 5, 1), ymd(2026, 5, 8), 50.0)];

        let fold = fold_via_index(&source, &windows);

        assert_eq!(fold, vec![]);
    }

    /// A `value_mw == 0.0` window overlapping a source month contributes
    /// nothing, keeping the fold empty for the all-zero horizon-end stub.
    #[test]
    fn build_boundary_fold_zero_value_window_is_empty() {
        let source = vec![anticipated_slot_at(9, 0, 20_260_401)];
        let windows = vec![fixed_window(9, ymd(2026, 4, 8), ymd(2026, 4, 15), 0.0)];

        let fold = fold_via_index(&source, &windows);

        assert_eq!(fold, vec![]);
    }

    /// Two windows overlapping the one source month accumulate into a single
    /// emitted term at that source position — a per-position accumulation.
    #[test]
    fn build_boundary_fold_accumulates_windows_at_one_source_position() {
        let source = vec![storage_slot(1), anticipated_slot_at(9, 0, 20_260_401)];
        let k = 1;
        let value_a = 30.0;
        let value_b = 60.0;
        let windows = vec![
            fixed_window(9, ymd(2026, 4, 1), ymd(2026, 4, 8), value_a),
            fixed_window(9, ymd(2026, 4, 20), ymd(2026, 4, 27), value_b),
        ];

        let fold = fold_via_index(&source, &windows);

        assert_eq!(fold.len(), 1, "one source position -> one emitted term");
        assert_eq!(fold[0].0, k);
        let w = 7.0 * 24.0 / (30.0 * 24.0);
        let expected = w * value_a + w * value_b;
        assert!(
            (fold[0].1 - expected).abs() < expected * 1e-9,
            "factor {} != expected sum {expected}",
            fold[0].1
        );
    }

    /// Reordering the fixed windows (here across two plants at distinct source
    /// positions) never changes the emitted fold — the sole map use is a
    /// lookup, the accumulation a `source_pos`-indexed `Vec`.
    #[test]
    fn build_boundary_fold_is_order_invariant() {
        let source = vec![
            anticipated_slot_at(9, 0, 20_260_401),
            anticipated_slot_at(7, 0, 20_260_401),
        ];
        let w9 = fixed_window(9, ymd(2026, 4, 8), ymd(2026, 4, 15), 50.0);
        let w7 = fixed_window(7, ymd(2026, 4, 1), ymd(2026, 4, 8), 20.0);

        let fold_ab = fold_via_index(&source, &[w9.clone(), w7.clone()]);
        let fold_ba = fold_via_index(&source, &[w7, w9]);

        assert_eq!(fold_ab, fold_ba);
        assert_eq!(fold_ab.len(), 2);
        assert!(
            fold_ab[0].0 < fold_ab[1].0,
            "the fold is emitted ascending by source position"
        );
    }
}
