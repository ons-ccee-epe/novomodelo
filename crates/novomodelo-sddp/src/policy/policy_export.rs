//! Policy checkpoint export helpers.
//!
//! Shared conversion logic for extracting cuts, stored trial states and basis
//! data from a trained [`FutureCostFunction`] and its captured basis cache into
//! the `novomodelo-io` policy types needed by [`novomodelo_io::write_policy_checkpoint`].

// Rationale: harvested counts/indices are small non-negative values bounded far below FlatBuffers field widths; narrowing casts are pervasive.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::collections::{HashMap, HashSet};

use chrono::NaiveDate;
use novomodelo_core::commissioning::{commissioning_active, hydro_operating_active};
use novomodelo_core::temporal::SUB_PERIOD_TOLERANCE_DAYS;
use novomodelo_core::{Hydro, SeasonMap, Stage, System, Thermal};
use novomodelo_io::output::OutputError;
use novomodelo_io::output::policy::{
    BasisEntry, ENTITY_SLOT_DATE_SENTINEL, EntitySlot, GraphManifest, ManifestEdge, ManifestNode,
    PolicyBasisRecord, PolicyCutRecord, STAGE_CUTS_GRAPH_STAGE_ID_SENTINEL,
    STAGE_CUTS_NODE_ID_SENTINEL, STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
    STAGE_STATES_NODE_ID_SENTINEL, StageCutsPayload, StageStatesPayload, StateFamily,
    encode_slot_date,
};
use novomodelo_stochastic::season_cast::{
    SeasonPeriodWindow, nth_previous_occurrence, observation_occurrence_year, season_period_window,
};

use crate::SddpError;
use crate::cut::{FutureCostFunction, SlotOrigin};
use crate::lp::builder::delivery_ring::DeliveryRing;
use crate::lp::indexer::{
    AnticipatedPlants, CutSlot, CutStateProjection, LagPointMode, StateRegion, StateSpace,
    for_each_live_commitment_slot,
};
use crate::setup::{NodeGraph, extended_delivery_stages};
use crate::time_value::{DeliveryCalendar, WaterDeliveryBasis};
use crate::training::training::CheckpointBasisStore;
use crate::workspace::CapturedBasis;

/// The sentinel-or-dated `(interval_start, interval_end)` pair for a resolved
/// delivery `stage`: sentinel when `None`; otherwise the day-accurate
/// `YYYYMMDD` interval endpoints ([`encode_slot_date`]) of `start_date`/`end_date`.
fn slot_interval(stage: Option<&Stage>) -> (i32, i32) {
    stage.map_or(
        (ENTITY_SLOT_DATE_SENTINEL, ENTITY_SLOT_DATE_SENTINEL),
        |stage| {
            (
                encode_slot_date(stage.start_date),
                encode_slot_date(stage.end_date),
            )
        },
    )
}

/// The calendar walk does not track the kernel's slots across a resolution step,
/// so a stage sequence that crosses one is left undated.
fn crosses_resolution_step(map: &SeasonMap, stages: &[Stage]) -> bool {
    let span_days = |stage: &Stage| {
        let days = map.resolution_level_of(stage.season_id?)?;
        i64::try_from(days).ok()
    };
    stages.windows(2).any(|pair| {
        span_days(&pair[0])
            .zip(span_days(&pair[1]))
            .is_some_and(|(a, b)| (a - b).abs() > SUB_PERIOD_TOLERANCE_DAYS)
    })
}

fn study_stage_windows(map: &SeasonMap, stages: &[Stage]) -> Vec<SeasonPeriodWindow> {
    stages
        .iter()
        .filter(|stage| stage.id >= 0)
        .filter_map(|stage| {
            let def = map.seasons.iter().find(|d| Some(d.id) == stage.season_id)?;
            Some(season_period_window(map, def, stage))
        })
        .collect()
}

/// The earliest window of the period `window` belongs to. Study-stage windows of
/// one (season, occurrence year) are one period, as the lag kernel folds an ISO
/// week 53 onto week 52; a window outside the study is a period of its own.
fn first_window_of_period(
    map: &SeasonMap,
    study_windows: &[SeasonPeriodWindow],
    window: SeasonPeriodWindow,
) -> SeasonPeriodWindow {
    let key = |w: &SeasonPeriodWindow| {
        let season = map.season_for_date(w.start)?;
        Some((season, observation_occurrence_year(map, season, w.start)))
    };
    let own_key = key(&window);
    // DEBT(DEBT-005)
    let in_study = study_windows
        .iter()
        .any(|w| (w.start, w.end) == (window.start, window.end));
    if !in_study || own_key.is_none() {
        return window;
    }
    study_windows
        .iter()
        .filter(|w| key(w) == own_key)
        .fold(window, |first, w| {
            if w.start < first.start {
                w.clone()
            } else {
                first
            }
        })
}

/// Per-lag `reference_date` of a pool's inflow-lag slots: the start of the closed
/// seasonal period each lag holds, walked back over the season map from the
/// pool stage's own period (one period further under a `Carry` lag point, which
/// leaves that period open), a period being what [`first_window_of_period`]
/// dates. The sentinel where the calendar cannot place a lag, and for every lag
/// of every pool when the system's stages cross a resolution step.
fn lag_period_reference_dates(
    system: &System,
    projection: &CutStateProjection,
    stage_id: i32,
    depth: usize,
) -> Vec<i32> {
    // DEBT(DEBT-004)
    let carry = usize::from(projection.lag_point().mode() == LagPointMode::Carry);
    let periods = system
        .policy_graph()
        .season_map
        .as_ref()
        .filter(|map| !crosses_resolution_step(map, system.stages()))
        .and_then(|map| {
            let stage = system.stages().iter().find(|s| s.id == stage_id)?;
            let def = map.seasons.iter().find(|d| Some(d.id) == stage.season_id)?;
            Some((map, def, season_period_window(map, def, stage)))
        })
        .into_iter()
        .flat_map(|(map, anchor_def, anchor)| {
            let study_windows = study_stage_windows(map, system.stages());
            let anchor_start = anchor.start;
            let first = first_window_of_period(map, &study_windows, anchor);
            std::iter::successors(Some(first), move |current| {
                let def = if current.start == anchor_start {
                    anchor_def
                } else {
                    let season = map.season_for_date(current.start)?;
                    map.seasons.iter().find(|d| d.id == season)?
                };
                let previous = nth_previous_occurrence(map, def, current, 1)?;
                Some(first_window_of_period(map, &study_windows, previous))
            })
        })
        .skip(carry);
    periods
        .map(|window| encode_slot_date(window.start))
        .chain(std::iter::repeat(ENTITY_SLOT_DATE_SENTINEL))
        .take(depth)
        .collect()
}

/// Build the per-slot entity-identity manifest for one stage's cut pool: one
/// [`EntitySlot`] per enabled cut-state dimension of `projection`.
///
/// Slots are emitted in `projection`'s storage → lag → buckets →
/// commitment-hold order, so slot `j` describes the entity owning positional
/// coefficient `j` — the order a consumer matches the manifest against the cut
/// coefficients. Each slot is classified by the global [`StateSpace`] region of
/// the state dimension it projects ([`CutStateProjection::global_state_index`]),
/// never by re-deriving column arithmetic.
///
/// Each hydro-region slot's `was_active` comes from [`hydro_operating_active`].
/// The commitment-hold region is the in-study anticipated ring alone: every
/// post-study-targeted delivery is carried by a ring slot, never a separate
/// post-horizon lane.
///
/// A ring slot's `interval_start`/`interval_end` are the day-accurate
/// `YYYYMMDD` anchors of the physical delivery it holds at the pool's own
/// stage — live exactly when [`for_each_live_commitment_slot`] visits it
/// (the LP's own latch set: carry plus deposit), over `study_stages` extended
/// by the thermal post-study calendar (`DeliveryCalendar::thermal`); a
/// transit-bucket slot's arrival dates over the same study stages extended by
/// the water calendar (`DeliveryCalendar::water`). A slot the sweep does not
/// latch this stage, or whose target lands past its calendar, carries the
/// sentinel for both fields. With no post-study stages the walk is
/// byte-identical to a study-only one.
///
/// An inflow-lag slot's `reference_date` is the [`encode_slot_date`]-encoded
/// start of the closed seasonal period the lag holds, via
/// [`lag_period_reference_dates`]: 1-based lag `1` is the pool stage's own period
/// (the one before it under a `Carry` lag point) and each deeper lag steps one
/// period further back over the season calendar, pre-study periods included.
/// Consecutive study stages of one season occurrence (an ISO week 53 folded onto
/// week 52) are one period, dated by its first window. The sentinel when the
/// system has no season map, the pool stage no season, or the stage sequence
/// crosses a season-resolution step.
///
/// # Panics (debug builds only)
///
/// Panics if the built manifest length differs from `projection.n_slots()`.
#[must_use]
pub fn build_stage_entity_manifest(
    system: &System,
    global_layout: &StateSpace,
    anticipated_plants: &AnticipatedPlants,
    projection: &CutStateProjection,
    stage_id: i32,
) -> Vec<EntitySlot> {
    let thermal = DeliveryCalendar::thermal(system);
    let water = DeliveryCalendar::water(system, WaterDeliveryBasis::of(system));
    build_stage_entity_manifest_dated(
        system,
        global_layout,
        anticipated_plants,
        projection,
        stage_id,
        thermal.post_study_stages(),
        water.post_study_stages(),
    )
}

/// [`build_stage_entity_manifest`] over explicit per-kind post-study calendars:
/// ring slots date over `study ++ thermal_post_study`, bucket arrivals over
/// `study ++ water_post_study`.
pub(crate) fn build_stage_entity_manifest_dated(
    system: &System,
    global_layout: &StateSpace,
    anticipated_plants: &AnticipatedPlants,
    projection: &CutStateProjection,
    stage_id: i32,
    thermal_post_study: &[Stage],
    water_post_study: &[Stage],
) -> Vec<EntitySlot> {
    let n = global_layout.hydro_count;
    let hydros = system.hydros();
    let anticipated_thermals: Vec<&Thermal> =
        anticipated_plants.thermals_in(system.thermals()).collect();
    // Only `slot_lane_at`'s reverse decomposition is read here — the manifest
    // never emits ring rows/columns.
    let anticipated_ring = DeliveryRing::anticipated(global_layout);

    // Study stages in canonical index order — the space `AnticipatedResolution`'s
    // decider/depth and the bucket topology both index.
    let study_stages: Vec<&Stage> = system.stages().iter().filter(|s| s.id >= 0).collect();
    let current_stage_idx = study_stages.iter().position(|s| s.id == stage_id);
    let ring_stages = extended_delivery_stages(&study_stages, thermal_post_study);
    let arrival_stages = extended_delivery_stages(&study_stages, water_post_study);
    // `b_d^out(t)` arrives at stage `t + d`, never `t + 1 + d`.
    let bucket_arrival_stage =
        |lag: usize| current_stage_idx.and_then(|t| arrival_stages.get(t + lag).copied());

    let n_anticipated = global_layout.n_anticipated;
    let mut live_target = vec![None; n_anticipated * global_layout.k_max];
    if let Some(t) = current_stage_idx {
        for_each_live_commitment_slot(global_layout, t, |res, _| {
            live_target[res.slot * n_anticipated + res.plant] = Some(res.target);
        });
    }

    let anticipated_slot = |offset: usize| -> EntitySlot {
        let (slot_idx, plant_pos) = anticipated_ring.slot_lane_at(offset);
        let plant = anticipated_thermals[plant_pos];
        let resolved_stage = live_target[slot_idx * n_anticipated + plant_pos]
            .and_then(|m| ring_stages.get(m).copied());
        let (interval_start, interval_end) = slot_interval(resolved_stage);
        EntitySlot::anticipated(
            plant.id.0,
            slot_idx as u32,
            commissioning_active(plant.entry_stage_id, plant.exit_stage_id, stage_id),
        )
        .with_interval(interval_start, interval_end)
    };

    let operating_active = |hydro: &Hydro| {
        hydro_operating_active(
            hydro.filling.as_ref(),
            hydro.entry_stage_id,
            hydro.exit_stage_id,
            stage_id,
        )
    };

    let lag_dates =
        lag_period_reference_dates(system, projection, stage_id, global_layout.max_par_order);

    let mut manifest = Vec::with_capacity(projection.n_slots());
    for j in 0..projection.n_slots() {
        let (region, offset) =
            global_layout.classify(projection.global_state_index(CutSlot::new(j)));
        let slot = match region {
            StateRegion::Storage => {
                let hydro = &hydros[offset];
                EntitySlot::storage(hydro.id.0, operating_active(hydro))
            }
            StateRegion::Lag => {
                let lag = offset / n;
                let h = offset % n;
                let hydro = &hydros[h];
                EntitySlot::inflow_lag(hydro.id.0, (lag + 1) as u32, operating_active(hydro))
                    .with_reference_date(lag_dates[lag])
            }
            StateRegion::Buckets => {
                let (plant_idx, lag) = global_layout.transit_bucket_column_order[offset];
                let hydro = &hydros[plant_idx.get()];
                let (interval_start, interval_end) = slot_interval(bucket_arrival_stage(lag));
                EntitySlot::transit_bucket(hydro.id.0, lag as u32, operating_active(hydro))
                    .with_interval(interval_start, interval_end)
            }
            StateRegion::CommitmentHold => anticipated_slot(offset),
        };
        manifest.push(slot);
    }

    debug_assert_eq!(
        manifest.len(),
        projection.n_slots(),
        "manifest length must equal projection.n_slots()"
    );
    manifest
}

/// A boundary checkpoint manifest widened with canonical `HydroInflowLag`
/// slots, each cut's coefficient vector extended to match. The three fields are
/// mutually consistent: `state_dimension == manifest.len()`, and every
/// `coefficients` row has that same length.
#[derive(Debug)]
pub struct ReservedInflowLagLayout {
    /// Widened per-slot manifest: the original leading storage block, then the
    /// reserved lag block, then the original tail (buckets / commitment-hold).
    pub manifest: Vec<EntitySlot>,
    /// One extended coefficient vector per input cut, positionally aligned to
    /// [`Self::manifest`].
    pub coefficients: Vec<Vec<f64>>,
    /// `manifest.len()` — the widened state dimension the writer stamps on the
    /// pool.
    pub state_dimension: u32,
}

/// Reserve the canonical `HydroInflowLag` state slots in a boundary checkpoint
/// authored outside novomodelo (the DECOMP-bridge bootstrap), so novomodelo — never the
/// caller — owns the lag-block layout.
///
/// The caller supplies a `manifest` whose leading contiguous block is one
/// `HydroStorage` slot per hydro (the shape [`build_stage_entity_manifest`]
/// emits), each cut's storage-aligned `cut_coefficients`, and — separately —
/// each cut's inflow-lag coefficients keyed by hydro id
/// (`hydro_id -> [coef_by_depth]`, index `0` = lag depth 1). For
/// `inflow_lag_depth == N`, this inserts `N` `HydroInflowLag` slots per storage
/// hydro directly after the storage block, in the SAME lag-major
/// (`for lag { for hydro }`) order and 1-based `subindex` convention
/// [`build_stage_entity_manifest`]'s [`StateRegion::Lag`] arm produces, and
/// extends every cut's coefficient vector at the same positions — each keyed
/// value at its `(hydro_id, depth)` slot, `0.0` elsewhere. The widened manifest
/// then self-describes depth `N`, so
/// [`boundary_policy_required_lag_depth`](crate::boundary_policy_required_lag_depth)
/// reads `N` and the load path reserves the matching forward lag state. Each
/// lag slot inherits its owning storage slot's `was_active`, matching the
/// per-hydro `hydro_operating_active` flag stamped on both families.
///
/// # Errors
///
/// Returns [`SddpError::Validation`] if `inflow_lag_depth == 0`, the two
/// per-cut slices differ in length, the manifest's `HydroStorage` slots are not
/// a non-empty leading contiguous block, a cut's coefficient length does not
/// equal the manifest length, or a keyed lag coefficient names a hydro with no
/// storage slot or a depth beyond `N` (an unplaceable term — never silently
/// dropped, so every source `pi_qafl` term is placed or the write fails).
pub fn reserve_boundary_inflow_lag_slots<S: std::hash::BuildHasher>(
    manifest: &[EntitySlot],
    cut_coefficients: &[Vec<f64>],
    cut_inflow_lag_coefficients: &[HashMap<i32, Vec<f64>, S>],
    inflow_lag_depth: u32,
) -> Result<ReservedInflowLagLayout, SddpError> {
    if inflow_lag_depth == 0 {
        return Err(SddpError::Validation(
            "reserve_boundary_inflow_lag_slots called with inflow_lag_depth == 0; reserve lag \
             slots only for a positive declared depth"
                .to_string(),
        ));
    }
    if cut_coefficients.len() != cut_inflow_lag_coefficients.len() {
        return Err(SddpError::Validation(format!(
            "cut coefficient count {} does not match keyed inflow-lag count {}",
            cut_coefficients.len(),
            cut_inflow_lag_coefficients.len()
        )));
    }
    let n = inflow_lag_depth as usize;

    // The lag block spans exactly the storage hydros and inserts after them, so
    // they must be the non-empty leading contiguous block.
    let storage_count = manifest
        .iter()
        .take_while(|s| s.entity_type == StateFamily::HydroStorage.code())
        .count();
    if storage_count == 0 {
        return Err(SddpError::Validation(
            "boundary manifest carries no leading HydroStorage slot; cannot reserve inflow-lag \
             slots without the storage hydros to key them on"
                .to_string(),
        ));
    }
    if manifest[storage_count..]
        .iter()
        .any(|s| s.entity_type == StateFamily::HydroStorage.code())
    {
        return Err(SddpError::Validation(
            "boundary manifest interleaves HydroStorage slots with other entity types; the \
             canonical layout emits storage as a leading contiguous block"
                .to_string(),
        ));
    }
    let storage_slots = &manifest[..storage_count];
    let storage_ids: HashSet<i32> = storage_slots.iter().map(|s| s.entity_id).collect();

    // Reject an unplaceable keyed term BEFORE building, so it fails the write
    // rather than dropping.
    for (c, keyed) in cut_inflow_lag_coefficients.iter().enumerate() {
        for (&hydro_id, coeffs) in keyed {
            if !storage_ids.contains(&hydro_id) {
                return Err(SddpError::Validation(format!(
                    "cut {c} carries an inflow-lag coefficient for hydro {hydro_id}, which has no \
                     HydroStorage slot in the boundary manifest"
                )));
            }
            if coeffs.len() > n {
                return Err(SddpError::Validation(format!(
                    "cut {c} inflow-lag coefficient for hydro {hydro_id} has depth {} exceeding \
                     the reserved inflow_lag_depth {n}",
                    coeffs.len()
                )));
            }
        }
    }

    // Lag-major (`for lag { for hydro }`), matching `build_stage_entity_manifest`'s
    // `StateRegion::Lag` arm — `reserved_cut_coefficients` below must iterate
    // identically, or a coefficient lands on the wrong slot.
    let reserved_slots: Vec<EntitySlot> = (0..n)
        .flat_map(|lag| {
            storage_slots.iter().map(move |storage| {
                EntitySlot::inflow_lag(storage.entity_id, (lag + 1) as u32, storage.was_active)
            })
        })
        .collect();

    let reserved_cut_coefficients: Vec<Vec<f64>> = cut_inflow_lag_coefficients
        .iter()
        .map(|keyed| {
            (0..n)
                .flat_map(|lag| {
                    storage_slots.iter().map(move |storage| {
                        keyed
                            .get(&storage.entity_id)
                            .and_then(|per_depth| per_depth.get(lag))
                            .copied()
                            .unwrap_or(0.0)
                    })
                })
                .collect()
        })
        .collect();

    let (manifest, coefficients) = splice_reserved_state_block(
        manifest,
        storage_count,
        &reserved_slots,
        cut_coefficients,
        &reserved_cut_coefficients,
    )?;
    let state_dimension = manifest.len() as u32;
    Ok(ReservedInflowLagLayout {
        manifest,
        coefficients,
        state_dimension,
    })
}

/// Splice a reserved state block into a boundary manifest and every cut's
/// coefficient vector at `anchor_count` — after the leading anchor block, before
/// the tail — keeping both positionally aligned. Family-independent: the caller
/// builds `reserved_slots` and the per-cut `reserved_cut_coefficients` for its own
/// family, and this owns only the splice and the coefficient-alignment guard, so
/// a second boundary state family reuses it unchanged.
///
/// # Errors
///
/// Returns [`SddpError::Validation`] if a cut's coefficient length does not equal
/// the input manifest length (the two must be positionally aligned before
/// reserving).
fn splice_reserved_state_block(
    manifest: &[EntitySlot],
    anchor_count: usize,
    reserved_slots: &[EntitySlot],
    cut_coefficients: &[Vec<f64>],
    reserved_cut_coefficients: &[Vec<f64>],
) -> Result<(Vec<EntitySlot>, Vec<Vec<f64>>), SddpError> {
    let mut new_manifest = Vec::with_capacity(manifest.len() + reserved_slots.len());
    new_manifest.extend_from_slice(&manifest[..anchor_count]);
    new_manifest.extend_from_slice(reserved_slots);
    new_manifest.extend_from_slice(&manifest[anchor_count..]);

    let mut new_coefficients = Vec::with_capacity(cut_coefficients.len());
    for (coeffs, reserved) in cut_coefficients.iter().zip(reserved_cut_coefficients) {
        if coeffs.len() != manifest.len() {
            return Err(SddpError::Validation(format!(
                "cut has {} coefficients but the boundary manifest has {} slots; the two must be \
                 positionally aligned before reserving state slots",
                coeffs.len(),
                manifest.len()
            )));
        }
        let mut extended = Vec::with_capacity(coeffs.len() + reserved_slots.len());
        extended.extend_from_slice(&coeffs[..anchor_count]);
        extended.extend_from_slice(reserved);
        extended.extend_from_slice(&coeffs[anchor_count..]);
        new_coefficients.push(extended);
    }
    Ok((new_manifest, new_coefficients))
}

/// Whether the cut records of a checkpoint carry their slots' binding counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingCounters {
    /// Every record carries `active_count` and `last_active_iteration`.
    Carried,
    /// No record does.
    Omitted,
}

/// Build per-pool vectors of a [`PolicyCutRecord`] for every written slot of the
/// FCF pools, in slot order. A vacant slot below a pool's slot bound has no record.
///
/// Both active and inactive cuts are included so the checkpoint preserves the
/// full training history. Values are written as held in memory, in the run's
/// scaled units; the pool's `cost_scale_factor` names that scale. `counters`
/// says whether each record carries its slot's binding counters.
///
/// # Errors
///
/// [`OutputError::SerializationError`] naming the pool and slot whose generating
/// iteration does not fit the record's 32-bit field.
pub fn build_stage_cut_records(
    fcf: &FutureCostFunction,
    counters: BindingCounters,
) -> Result<Vec<Vec<PolicyCutRecord<'_>>>, OutputError> {
    let carried = counters == BindingCounters::Carried;
    fcf.pools
        .iter()
        .enumerate()
        .map(|(pool_id, pool)| {
            (0..pool.populated())
                .filter(|&slot| pool.role(slot).origin != SlotOrigin::Vacant)
                .map(|slot| {
                    let meta = pool.metadata(slot);
                    let iteration = u32::try_from(meta.iteration_generated).map_err(|_| {
                        OutputError::serialization(
                            "policy_checkpoint",
                            format!(
                                "pool {pool_id} slot {slot}: generating iteration {} does not \
                                 fit a 32-bit field",
                                meta.iteration_generated
                            ),
                        )
                    })?;
                    Ok(PolicyCutRecord {
                        slot_index: slot as u32,
                        iteration,
                        forward_pass_index: meta.forward_pass_index,
                        intercept: pool.intercept(slot),
                        coefficients: pool.coefficient_row(slot),
                        is_active: pool.is_active(slot),
                        scored: pool.role(slot).scored,
                        active_count: carried.then_some(meta.active_count),
                        last_active_iteration: carried.then_some(meta.last_active_iter),
                    })
                })
                .collect()
        })
        .collect()
}

/// Build [`StageCutsPayload`] references from pre-built records and per-pool
/// entity manifests, stamping the self-describing per-pool facts.
///
/// `stage_records` and `stage_manifests` must have been built from the same
/// `fcf` (via [`build_stage_cut_records`] and [`build_stage_entity_manifest`]
/// per pool), so each is indexed by the same pool index. `stage_manifests[t]` carries one slot
/// per cut-state dimension of pool `t`. Each pool's `cost_scale_factor` is the
/// study's single resolved factor, `graph_stage_id` is
/// `study_stage_ids[node_graph.pool_stage[pool]]`, `node_id` is the pool's
/// sole owning node id (see [`NodeGraph::sole_pool_owner`]), and
/// `priced_state_date` is [`encode_slot_date`] of
/// `study_stage_end_dates[node_graph.pool_stage[pool]]` — the pool's owning
/// stage's exclusive `end_date`, day-accurate: the instant the pool's priced
/// state leaves that stage, not the enclosing calendar month.
/// `study_stage_ids` and `study_stage_end_dates` share the same
/// `pool_stage` indirection and the same out-of-range sentinel fallback, so a
/// pool with a sentinel `graph_stage_id` also carries a sentinel
/// `priced_state_date`.
#[must_use]
pub fn build_stage_cuts_payloads<'a>(
    fcf: &FutureCostFunction,
    node_graph: &NodeGraph,
    study_stage_ids: &[i32],
    study_stage_end_dates: &[NaiveDate],
    cost_scale_factor: f64,
    stage_records: &'a [Vec<PolicyCutRecord<'a>>],
    stage_manifests: &'a [Vec<EntitySlot>],
) -> Vec<StageCutsPayload<'a>> {
    debug_assert_eq!(
        study_stage_ids.len(),
        study_stage_end_dates.len(),
        "study_stage_ids and study_stage_end_dates must be threaded 1:1"
    );
    fcf.pools
        .iter()
        .enumerate()
        .map(|(pool, pool_data)| {
            let pool_stage = node_graph.pool_stage[pool].0;
            StageCutsPayload {
                stage_id: pool as u32,
                state_dimension: fcf.state_dimension as u32,
                capacity: pool_data.capacity as u32,
                warm_start_count: pool_data.prefix_len() as u32,
                cuts: &stage_records[pool],
                populated_count: stage_records[pool].len() as u32,
                entity_manifest: &stage_manifests[pool],
                cost_scale_factor,
                node_id: node_graph
                    .sole_pool_owner(pool)
                    .map_or(STAGE_CUTS_NODE_ID_SENTINEL, |id| id.0),
                graph_stage_id: study_stage_ids
                    .get(pool_stage)
                    .copied()
                    .unwrap_or(STAGE_CUTS_GRAPH_STAGE_ID_SENTINEL),
                priced_state_date: study_stage_end_dates
                    .get(pool_stage)
                    .copied()
                    .map_or(STAGE_CUTS_PRICED_STATE_DATE_SENTINEL, encode_slot_date),
            }
        })
        .collect()
}

/// The `(column, row)` status bytes of every basis of `bases`, per node in its
/// order, via `to_discriminant_code`.
///
/// The canonical discriminant space (`0..=6`) is a strict superset of the `HiGHS`
/// code space (`0..=4`), so a checkpoint holding `HiGHS` codes decodes identically,
/// and a CLP-captured `Superbasic`/`Fixed`, which `to_highs_code` folds, survives
/// reload. Mirrored on load by `build_basis_cache_from_checkpoint`'s
/// `from_discriminant_code`.
#[must_use]
pub fn convert_basis_store(bases: &CheckpointBasisStore) -> Vec<Vec<(Vec<u8>, Vec<u8>)>> {
    bases
        .nodes
        .iter()
        .map(|entries| entries.iter().map(|(_, cb)| status_bytes(cb)).collect())
        .collect()
}

fn status_bytes(cb: &CapturedBasis) -> (Vec<u8>, Vec<u8>) {
    (
        cb.basis
            .col_status
            .iter()
            .map(|status| status.to_discriminant_code())
            .collect(),
        cb.basis
            .row_status
            .iter()
            .map(|status| status.to_discriminant_code())
            .collect(),
    )
}

/// `piece_row_slots` is [`CapturedBasis::cut_row_slots`], one slot per trailing
/// cut row of the captured basis itself, never its pool's populated count: the
/// root basis is captured in the last forward pass, before that iteration's
/// backward pass appends cuts to its pool.
fn basis_entry<'a>(
    node: usize,
    scenario: u32,
    cb: &'a CapturedBasis,
    column_status: &'a [u8],
    row_status: &'a [u8],
) -> BasisEntry<'a> {
    debug_assert_eq!(
        cb.cut_row_slots.len(),
        cb.basis.row_status.len() - cb.base_row_count,
        "node {node}: one stored slot per trailing cut row"
    );
    BasisEntry {
        scenario,
        column_status,
        row_status,
        piece_row_slots: &cb.cut_row_slots,
    }
}

/// One [`BasisEntry`] per stored `(scenario, node)` of `bases`, per node in
/// ascending scenario order, over `statuses` from [`convert_basis_store`].
#[must_use]
pub fn build_basis_store_entries<'a>(
    bases: &'a CheckpointBasisStore,
    statuses: &'a [Vec<(Vec<u8>, Vec<u8>)>],
) -> Vec<Vec<BasisEntry<'a>>> {
    bases
        .nodes
        .iter()
        .zip(statuses)
        .enumerate()
        .map(|(node, (entries, node_statuses))| {
            entries
                .iter()
                .zip(node_statuses)
                .map(|((scenario, cb), (column, row))| {
                    basis_entry(node, *scenario, cb, column, row)
                })
                .collect()
        })
        .collect()
}

/// One [`PolicyBasisRecord`] per node holding an entry of `node_entries`
/// (node-indexed), carrying the node position in `stage_id`.
///
/// # Errors
///
/// [`OutputError::SerializationError`] when `iteration` does not fit the
/// record's 32-bit field.
pub fn build_stage_basis_records<'a>(
    node_entries: &'a [Vec<BasisEntry<'a>>],
    iteration: u64,
) -> Result<Vec<PolicyBasisRecord<'a>>, OutputError> {
    let iteration = u32::try_from(iteration).map_err(|_| {
        OutputError::serialization(
            "policy_checkpoint",
            format!("basis iteration {iteration} does not fit a 32-bit field"),
        )
    })?;
    Ok(node_entries
        .iter()
        .enumerate()
        .filter(|(_, entries)| !entries.is_empty())
        .map(|(node, entries)| PolicyBasisRecord {
            stage_id: node as u32,
            iteration,
            entries,
        })
        .collect())
}

/// Build the value-function artifact's graph manifest from the runtime node
/// graph: one manifest node per canonical position carrying its declared id, its
/// stage id (resolved through `study_stage_ids`), and its pool id, plus the
/// flattened edge list. `pool_id` IS the node → pool map; leaf nodes sharing a
/// pool all name the same `pool_id`.
///
/// Single owner shared by the checkpoint writer and the full-FCF load-path
/// graph-identity check, so the two cannot derive a divergent manifest for the
/// same study.
#[must_use]
pub fn build_graph_manifest(node_graph: &NodeGraph, study_stage_ids: &[i32]) -> GraphManifest {
    let nodes = node_graph
        .nodes
        .iter_indexed()
        .map(|(pos, node)| ManifestNode {
            id: node_graph.node_ids[pos].0,
            stage_id: study_stage_ids.get(node.stage.0).copied().unwrap_or(-1),
            pool_id: node.pool_id as u32,
        })
        .collect();
    let edges = node_graph
        .successors
        .iter_indexed()
        .flat_map(|(pos, succs)| {
            let source_id = node_graph.node_ids[pos].0;
            succs.iter().map(move |succ| ManifestEdge {
                source_id,
                target_id: node_graph.node_ids[succ.child].0,
                probability: succ.probability,
            })
        })
        .collect();
    GraphManifest {
        n_pools: node_graph.n_pools as u32,
        nodes,
        edges,
    }
}

/// The trial points one pool stores, gathered in ascending slot order: the
/// owned rows a [`StageStatesPayload`] borrows.
#[derive(Debug, Clone)]
pub struct StoredPoolStates {
    /// Pool id.
    pub pool: usize,
    /// Slot of each stored row, strictly ascending.
    pub slots: Vec<u32>,
    /// The rows, `slots.len() * state_dimension` values, row-major.
    pub data: Vec<f64>,
}

/// One [`StoredPoolStates`] per pool that stores trial states, whether or not
/// it holds any yet; a pool without a store contributes none.
#[must_use]
pub fn collect_stored_pool_states(fcf: &FutureCostFunction) -> Vec<StoredPoolStates> {
    fcf.pools
        .iter()
        .enumerate()
        .filter(|(_, pool)| pool.stores_trial_states())
        .map(|(pool_id, pool)| {
            let mut slots = Vec::with_capacity(pool.stored_trial_states());
            let mut data = Vec::with_capacity(pool.stored_trial_states() * pool.state_dimension);
            for slot in 0..pool.populated() {
                if let Some(row) = pool.trial_state(slot) {
                    slots.push(slot as u32);
                    data.extend_from_slice(row);
                }
            }
            StoredPoolStates {
                pool: pool_id,
                slots,
                data,
            }
        })
        .collect()
}

/// One [`StageStatesPayload`] per entry of `stored`, keyed by pool id, with the
/// pool's sole owning node (or [`STAGE_STATES_NODE_ID_SENTINEL`] for a shared
/// pool) and the pool's own manifest, `stage_manifests[pool]`.
#[must_use]
pub fn build_pool_states_payloads<'a>(
    stored: &'a [StoredPoolStates],
    fcf: &FutureCostFunction,
    stage_manifests: &'a [Vec<EntitySlot>],
    node_graph: &NodeGraph,
) -> Vec<StageStatesPayload<'a>> {
    stored
        .iter()
        .map(|states| {
            let state_dimension = fcf.pools[states.pool].state_dimension;
            debug_assert_eq!(
                state_dimension,
                stage_manifests[states.pool].len(),
                "pool {}: the stored rows are at the pool manifest's dimension",
                states.pool
            );
            StageStatesPayload {
                stage_id: states.pool as u32,
                node_id: node_graph
                    .sole_pool_owner(states.pool)
                    .map_or(STAGE_STATES_NODE_ID_SENTINEL, |id| id.0),
                state_dimension: state_dimension as u32,
                count: states.slots.len() as u32,
                data: &states.data,
                entity_manifest: &stage_manifests[states.pool],
                slots: &states.slots,
            }
        })
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unreadable_literal
)]
mod tests {
    use super::{
        EntitySlot, HashMap, STAGE_STATES_NODE_ID_SENTINEL, StateFamily,
        build_stage_entity_manifest, build_stage_entity_manifest_dated,
        reserve_boundary_inflow_lag_slots,
    };
    use crate::lead_time::{AnticipatedResolution, DeliveryAxis, LeadTime};
    use crate::lp::indexer::{
        AnticipatedPlants, CutStateProjection, HydroSys, LagPointRule, StateSpace,
    };
    use crate::setup::{
        NodeGraph, NodeId, NodeOpenings, NodePos, NodeRuntime, NodeSuccessor, OpeningSource,
        StageIdx, extended_delivery_stages, year_month_day_anchor,
    };
    use crate::test_support::builders::{self, BusSpec, HydroSpec, StageSpec, ThermalSpec};
    use crate::test_support::{self, anticipated_slot};
    use crate::time_value::DeliveryCalendar;
    use novomodelo_core::commissioning::hydro_operating_active;
    use novomodelo_core::temporal::StageStateConfig;
    use novomodelo_core::test_support::{
        MonthlyLabels, monthly_quarterly_season_map, monthly_season_map, quarterly_season_map,
        sparse_ring_season_map,
    };
    use novomodelo_core::{
        AnticipatedConfig, Block, Bus, DeficitSegment, EntityId, HorizonGraph, Hydro,
        HydroPenalties, PostStudyStage, PostStudyStages, ResolvedPenalties, SeasonMap, Stage,
        System, SystemBuilder, Thermal, WaterBucketStages,
        resolved::{
            BoundsCountsSpec, BoundsDefaults, ContractBlockBounds, HydroBlockBounds,
            HydroStageBounds, LineBlockBounds, PumpingBlockBounds, ResolvedBounds,
            ThermalBlockBounds,
        },
    };
    use novomodelo_io::{ENTITY_SLOT_DATE_SENTINEL, encode_slot_date};
    use novomodelo_stochastic::season_cast::post_study_calendar_stages;

    const ALL_ENABLED: StageStateConfig = StageStateConfig {
        storage: true,
        inflow_lags: true,
    };
    const STORAGE_ONLY: StageStateConfig = StageStateConfig {
        storage: true,
        inflow_lags: false,
    };

    fn bounds_defaults() -> BoundsDefaults {
        BoundsDefaults {
            hydro: HydroStageBounds {
                min_storage_hm3: 0.0,
                max_storage_hm3: 100.0,
                filling_min_rate_m3s: 0.0,
                water_withdrawal_m3s: 0.0,
            },
            hydro_block: HydroBlockBounds {
                max_turbined_m3s: 50.0,
                max_generation_mw: 45.0,
                ..Default::default()
            },
            thermal_block: ThermalBlockBounds {
                min_generation_mw: 0.0,
                max_generation_mw: 100.0,
                cost_per_mwh: 0.0,
            },
            line_block: LineBlockBounds {
                direct_mw: 500.0,
                reverse_mw: 500.0,
            },
            pumping_block: PumpingBlockBounds {
                min_flow_m3s: 0.0,
                max_flow_m3s: 0.0,
            },
            contract_block: ContractBlockBounds {
                min_mw: 0.0,
                max_mw: 0.0,
                price_per_mwh: 0.0,
            },
        }
    }

    fn make_hydro(id: i32, entry: Option<i32>, exit: Option<i32>) -> Hydro {
        builders::make_hydro(
            EntityId(id),
            HydroSpec {
                name: format!("Hydro{id}"),
                bus_id: EntityId(1),
                entry_stage_id: entry,
                exit_stage_id: exit,
                max_storage_hm3: 100.0,
                max_turbined_m3s: 50.0,
                max_generation_mw: 45.0,
                penalties: HydroPenalties {
                    inflow_nonnegativity_cost: 1000.0,
                    ..HydroPenalties::uniform(0.0)
                },
                ..HydroSpec::default()
            },
        )
    }

    fn anticipated_thermal(id: i32, lead_stages: u32) -> Thermal {
        anticipated_thermal_cfg(id, AnticipatedConfig::LeadStages(lead_stages))
    }

    fn anticipated_thermal_cfg(id: i32, cfg: AnticipatedConfig) -> Thermal {
        builders::make_thermal(
            EntityId(id),
            ThermalSpec {
                name: format!("Thermal{id}"),
                bus_id: EntityId(1),
                cost_per_mwh: 50.0,
                max_generation_mw: 100.0,
                anticipated_config: Some(cfg),
                ..ThermalSpec::default()
            },
        )
    }

    fn make_bus() -> Bus {
        builders::make_bus(
            EntityId(1),
            BusSpec {
                name: "Bus1".to_string(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 1000.0,
                }],
                ..BusSpec::default()
            },
        )
    }

    fn make_stage() -> Stage {
        builders::make_stage(
            0,
            StageSpec {
                season_id: Some(0),
                blocks: vec![Block {
                    index: 0,
                    name: "SINGLE".to_string(),
                    duration_hours: 720.0,
                }],
                state_config: ALL_ENABLED,
                ..StageSpec::default()
            },
        )
    }

    /// `System` with 2 hydros and 1 anticipated thermal (`lead_stages = 2`),
    /// matching the `N=2, L=2, A=1, k_max=2` layout fixture. `hydros` carry the
    /// supplied commissioning windows so `was_active` can be exercised.
    /// `post_study_stages` threads straight to the builder — `None` for a
    /// fixture with no post-horizon lane.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
    )]
    fn system_2h_1ant(
        h1_window: (Option<i32>, Option<i32>),
        h2_window: (Option<i32>, Option<i32>),
        post_study_stages: Option<PostStudyStages>,
    ) -> System {
        test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![make_bus()])
                    .hydros(vec![
                        make_hydro(1, h1_window.0, h1_window.1),
                        make_hydro(2, h2_window.0, h2_window.1),
                    ])
                    .thermals(vec![anticipated_thermal(1, 2)])
                    .stages(vec![make_stage()])
                    .post_study_stages(post_study_stages.clone())
            },
            2,
            |system, bounds, penalties| {
                *penalties = ResolvedPenalties::empty();
                for t in 0..system.thermals().len() {
                    for s in 0..bounds.thermal_stage_axis_len() {
                        bounds.thermal_block_base_mut(t, s).cost_per_mwh = 0.0;
                    }
                }
            },
        )
    }

    /// A single post-study stage starting `start_date`, covering exactly one
    /// post-study delivery target on the anticipated ring.
    fn post_study_stages_from(start_date: chrono::NaiveDate) -> PostStudyStages {
        PostStudyStages {
            thermal_stages: vec![PostStudyStage {
                start_date,
                duration_hours: 720.0,
            }],
            thermal_bounds: Vec::new(),
            water_bucket_stages: WaterBucketStages::FromThermalStages,
        }
    }

    /// `system_2h_1ant`'s single anticipated plant (`LeadStages(2)`) resolved
    /// against its one-stage delivery axis (`n_decision = n_delivery = 1`) —
    /// `g = 0`, so attaching it is byte-neutral for every non-dating
    /// assertion, but [`for_each_live_commitment_slot`]'s ring sweep needs a
    /// real per-plant [`PointResolution`] to index into.
    fn single_plant_lead2_one_stage_resolution() -> AnticipatedResolution {
        AnticipatedResolution::resolve(
            &[LeadTime::Stages(2)],
            DeliveryAxis {
                study_stage_hours: &[720.0],
                post_study_stage_hours: &[],
            },
        )
    }

    /// The `N=2, L=2, A=1, k_max=2` global layout the fixture system maps onto.
    fn layout_2h_1ant() -> StateSpace {
        test_support::state_layout_with_transit_buckets_and_resolution(
            2,
            2,
            Vec::new(),
            vec![2],
            single_plant_lead2_one_stage_resolution(),
        )
    }

    /// The `N=2, L=2, B=2, A=1, k_max=2` global layout with two travel-time
    /// buckets, sharing [`layout_2h_1ant`]'s attached single-plant resolution.
    fn layout_2h_2buckets_1ant() -> StateSpace {
        test_support::state_layout_with_transit_buckets_and_resolution(
            2,
            2,
            vec![(HydroSys::new(0), 1), (HydroSys::new(1), 2)],
            vec![2],
            single_plant_lead2_one_stage_resolution(),
        )
    }

    /// All-enabled projection: length 8 (2 storage + 4 lag + 2 anticipated), with
    /// storage slots typed 0 (subindex 0), lag slots typed 1 in lag-major order
    /// (hydro-interleaved: subindex 1,1,2,2 for hydros 1,2,1,2), and anticipated
    /// slots typed 2 (plant id 1, ring subindex 0,1).
    #[test]
    fn all_enabled_classification_identity_and_subindex() {
        let system = system_2h_1ant((None, None), (None, None), None);
        let global = layout_2h_1ant();
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            0,
        );

        assert_eq!(manifest.len(), projection.n_slots());
        assert_eq!(manifest.len(), 8);

        assert_eq!(manifest[0].entity_type, StateFamily::HydroStorage.code());
        assert_eq!(manifest[0].entity_id, 1);
        assert_eq!(manifest[0].subindex, 0);
        assert_eq!(manifest[1].entity_type, StateFamily::HydroStorage.code());
        assert_eq!(manifest[1].entity_id, 2);
        assert_eq!(manifest[1].subindex, 0);

        // Lag block, lag-major: (lag0,h0),(lag0,h1),(lag1,h0),(lag1,h1).
        for (slot, (expected_id, expected_lag)) in
            [(2, (1, 1)), (3, (2, 1)), (4, (1, 2)), (5, (2, 2))]
        {
            assert_eq!(
                manifest[slot].entity_type,
                StateFamily::HydroInflowLag.code(),
                "slot {slot} must be an inflow-lag slot"
            );
            assert_eq!(
                manifest[slot].entity_id, expected_id,
                "slot {slot} hydro id"
            );
            assert_eq!(
                manifest[slot].subindex, expected_lag,
                "slot {slot} 1-based lag"
            );
        }

        // Anticipated block, slot-major (single plant, ring slots 0 and 1).
        assert_eq!(
            manifest[6].entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(manifest[6].entity_id, 1);
        assert_eq!(manifest[6].subindex, 0);
        assert_eq!(
            manifest[7].entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(manifest[7].entity_id, 1);
        assert_eq!(manifest[7].subindex, 1);
    }

    /// Bucket block classification (`N=2, L=2, B=2, A=1, k_max=2`): the two
    /// travel-time bucket slots sit between the lag block and the anticipated block,
    /// each carrying `entity_type == HydroTransitBucket`, `entity_id ==` the
    /// downstream hydro id (`transit_bucket_column_order[b].0` into `system.hydros()`), and
    /// `subindex ==` the maturity lag `d` (`transit_bucket_column_order[b].1`).
    #[test]
    fn bucket_slots_classify_as_transit_bucket_with_downstream_id_and_lag() {
        let system = system_2h_1ant((None, None), (None, None), None);
        let global = layout_2h_2buckets_1ant();
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            0,
        );

        assert_eq!(manifest.len(), projection.n_slots());
        assert_eq!(
            manifest.len(),
            10,
            "2 storage + 4 lag + 2 buckets + 2 anticipated"
        );

        for (slot, (expected_id, expected_lag)) in [(6, (1, 1)), (7, (2, 2))] {
            assert_eq!(
                manifest[slot].entity_type,
                StateFamily::HydroTransitBucket.code(),
                "slot {slot} must be a transit-bucket slot"
            );
            assert_eq!(
                manifest[slot].entity_id, expected_id,
                "slot {slot} downstream hydro id"
            );
            assert_eq!(
                manifest[slot].subindex, expected_lag,
                "slot {slot} maturity lag d"
            );
        }

        assert_eq!(
            manifest[5].entity_type,
            StateFamily::HydroInflowLag.code(),
            "buckets must follow the lag block"
        );
        assert_eq!(
            manifest[8].entity_type,
            StateFamily::AnticipatedThermalState.code(),
            "buckets must precede the anticipated block"
        );
    }

    /// A transit-bucket lag reaching a declared post-study stage dates onto
    /// that stage's own `[start, end)` interval, exactly as the anticipated
    /// ring does; a lag past the extended calendar stays sentinel in every
    /// date field. On this single-study-stage fixture lag 1
    /// (`t + lag == 1`) resolves to the declared post-study stage while lag 2
    /// (`t + lag == 2`) lands past it.
    #[test]
    fn transit_bucket_dates_onto_the_post_study_calendar_and_sentinels_past_it() {
        let post_study_start = chrono::NaiveDate::from_ymd_opt(2024, 2, 1).unwrap();
        let system = system_2h_1ant(
            (None, None),
            (None, None),
            Some(post_study_stages_from(post_study_start)),
        );
        let global = layout_2h_2buckets_1ant();
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            0,
        );
        let post_study_end = DeliveryCalendar::thermal(&system).post_study_stages()[0].end_date;

        assert_eq!(
            manifest[6].entity_type,
            StateFamily::HydroTransitBucket.code(),
            "slot 6 must be a transit-bucket slot"
        );
        assert_eq!(
            manifest[6].interval_start, 20_240_201,
            "lag 1 dates onto the declared post-study stage's own interval start"
        );
        assert_eq!(manifest[6].interval_end, encode_slot_date(post_study_end));

        assert_eq!(
            manifest[7].entity_type,
            StateFamily::HydroTransitBucket.code(),
            "slot 7 must be a transit-bucket slot"
        );
        for (field, name) in [
            (manifest[7].interval_start, "interval_start"),
            (manifest[7].interval_end, "interval_end"),
        ] {
            assert_eq!(
                field, ENTITY_SLOT_DATE_SENTINEL,
                "lag 2 lands past the extended calendar, so {name} must stay sentinel"
            );
        }
    }

    /// The ring half needs a layout whose resolution reaches a post-study
    /// delivery: `layout_2h_2buckets_1ant`'s has none, so it holds no live ring
    /// slot. Liveness there comes from the layout's lead of 1, not the
    /// system's.
    #[test]
    fn manifest_dates_ring_slots_from_thermal_and_buckets_from_water_calendar() {
        let thermal_post_study =
            post_study_calendar_stages(&post_study_stages_from_months(&[(2024, 3)]).thermal_stages);
        let water_post_study =
            post_study_calendar_stages(&post_study_stages_from_months(&[(2024, 5)]).thermal_stages);
        let system = system_2h_1ant((None, None), (None, None), None);
        let plants = AnticipatedPlants::build(system.thermals());

        let bucket_layout = layout_2h_2buckets_1ant();
        let bucket_manifest = build_stage_entity_manifest_dated(
            &system,
            &bucket_layout,
            &plants,
            &CutStateProjection::new(&bucket_layout, ALL_ENABLED),
            0,
            &thermal_post_study,
            &water_post_study,
        );
        assert_eq!(
            bucket_manifest[6].entity_type,
            StateFamily::HydroTransitBucket.code()
        );
        assert_eq!(
            bucket_manifest[6].interval_start,
            encode_slot_date(water_post_study[0].start_date),
            "a post-horizon bucket arrival dates onto the water calendar"
        );
        assert_eq!(
            bucket_manifest[6].interval_end,
            encode_slot_date(water_post_study[0].end_date)
        );

        let ring_layout = test_support::state_layout_with_transit_buckets_and_resolution(
            2,
            2,
            Vec::new(),
            vec![1],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(1)],
                DeliveryAxis {
                    study_stage_hours: &[720.0],
                    post_study_stage_hours: &[720.0],
                },
            ),
        );
        let ring_manifest = build_stage_entity_manifest_dated(
            &system,
            &ring_layout,
            &plants,
            &CutStateProjection::new(&ring_layout, ALL_ENABLED),
            0,
            &thermal_post_study,
            &water_post_study,
        );
        let ring_slot = &ring_manifest[6];
        assert_eq!(
            ring_slot.entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(
            ring_slot.interval_start,
            encode_slot_date(thermal_post_study[0].start_date),
            "a live post-study ring slot dates onto the thermal calendar"
        );
        assert_eq!(
            ring_slot.interval_end,
            encode_slot_date(thermal_post_study[0].end_date)
        );
    }

    /// Storage-only projection (`inflow_lags: false`): the lag block is dropped, so
    /// the manifest is length 4 (2 storage + 2 anticipated) and carries NO type-1
    /// (`HydroInflowLag`) slot. Anticipated state is always included.
    #[test]
    fn storage_only_drops_lag_slots() {
        let system = system_2h_1ant((None, None), (None, None), None);
        let global = layout_2h_1ant();
        let projection = CutStateProjection::new(&global, STORAGE_ONLY);

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            0,
        );

        assert_eq!(manifest.len(), projection.n_slots());
        assert_eq!(manifest.len(), 4);
        assert!(
            manifest
                .iter()
                .all(|s| s.entity_type != StateFamily::HydroInflowLag.code()),
            "storage-only manifest must contain no HydroInflowLag slot"
        );
        assert_eq!(manifest[0].entity_type, StateFamily::HydroStorage.code());
        assert_eq!(manifest[1].entity_type, StateFamily::HydroStorage.code());
        assert_eq!(
            manifest[2].entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[3].entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(manifest[3].subindex, 1);
    }

    /// A hydro dormant at the slot's stage (commissioning window `[2, 5)` queried at
    /// stage 1) yields `was_active == false` on every slot it owns, and that value
    /// equals the single-owner `hydro_operating_active` predicate. The second hydro
    /// (no window) stays active, isolating the per-entity flag.
    #[test]
    fn was_active_matches_hydro_operating_active_for_dormant_window() {
        let h1_window = (Some(2), Some(5));
        let system = system_2h_1ant(h1_window, (None, None), None);
        let global = layout_2h_1ant();
        let projection = CutStateProjection::new(&global, ALL_ENABLED);
        let stage_id = 1;

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            stage_id,
        );

        let expected_h1 = hydro_operating_active(None, h1_window.0, h1_window.1, stage_id);
        assert!(!expected_h1, "hydro 1 must be dormant at stage 1");

        // Hydro 1 owns storage slot 0 and lag slots 2, 4 (lag-major, h index 0).
        for slot in [0, 2, 4] {
            assert_eq!(manifest[slot].entity_id, 1, "slot {slot} must be hydro 1");
            assert_eq!(
                manifest[slot].was_active, expected_h1,
                "slot {slot} was_active must equal hydro_operating_active"
            );
        }
        // Hydro 2 has no window: active.
        for slot in [1, 3, 5] {
            assert_eq!(manifest[slot].entity_id, 2, "slot {slot} must be hydro 2");
            assert!(manifest[slot].was_active, "slot {slot} hydro 2 is active");
        }
    }

    // -- inflow-lag `reference_date` dating --

    /// A stage covering `[start, end)` at domain id `id`; `index` is overwritten
    /// by `SystemBuilder::build`'s canonical-order sort, so a placeholder value
    /// is fine. `id` may be negative (a pre-study stage).
    fn make_stage_dated(
        id: i32,
        start: chrono::NaiveDate,
        end: chrono::NaiveDate,
        season_id: Option<usize>,
    ) -> Stage {
        let mut stage = builders::make_stage(
            0,
            StageSpec {
                start_date: start,
                end_date: end,
                season_id,
                blocks: vec![Block {
                    index: 0,
                    name: "SINGLE".to_string(),
                    duration_hours: 720.0,
                }],
                state_config: ALL_ENABLED,
                ..StageSpec::default()
            },
        );
        stage.id = id;
        stage
    }

    /// The twelve-season monthly calendar whose season id is the month minus one.
    fn monthly_seasons() -> SeasonMap {
        monthly_season_map(MonthlyLabels::ZeroBased)
    }

    /// A storage+lag-only `System` (no anticipated thermals): one hydro per id of
    /// `hydro_ids`, in that declaration order, over `stages` (negative ids for
    /// pre-study stages included), carrying `season_map`.
    fn system_lag_only(
        hydro_ids: &[i32],
        stages: Vec<Stage>,
        season_map: Option<SeasonMap>,
    ) -> System {
        let n_stages = stages.len();
        let bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: hydro_ids.len(),
                n_thermals: 0,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages,
                k_max: 0,
            },
            &bounds_defaults(),
        );
        SystemBuilder::new()
            .buses(vec![make_bus()])
            .hydros(
                hydro_ids
                    .iter()
                    .map(|&id| make_hydro(id, None, None))
                    .collect(),
            )
            .stages(stages)
            .bounds(bounds)
            .policy_graph(HorizonGraph {
                season_map,
                ..HorizonGraph::default()
            })
            .build()
            .expect("valid lag-only system")
    }

    /// Three consecutive monthly study stages (ids 0, 1, 2) ending on the pool's
    /// own stage, 2031-11-01.
    fn three_monthly_stages_ending_nov_2031() -> Vec<Stage> {
        monthly_stages_ending(3, 2031, 11)
    }

    /// `(entity_id, subindex, reference_date)` of every inflow-lag slot of
    /// `stage_id`'s pool, in manifest order.
    fn inflow_lag_stamps(
        system: &System,
        global: &StateSpace,
        projection: &CutStateProjection,
        stage_id: i32,
    ) -> Vec<(i32, u32, i32)> {
        build_stage_entity_manifest(
            system,
            global,
            &AnticipatedPlants::build(system.thermals()),
            projection,
            stage_id,
        )
        .iter()
        .filter(|s| s.entity_type == StateFamily::HydroInflowLag.code())
        .map(|s| (s.entity_id, s.subindex, s.reference_date))
        .collect()
    }

    /// derived: the November 2031 period start, the pool stage's own period.
    #[test]
    fn inflow_lag_slot_lag_one_of_a_period_closing_pool_is_its_own_period() {
        let system = system_lag_only(
            &[1],
            three_monthly_stages_ending_nov_2031(),
            Some(monthly_seasons()),
        );
        let global = test_support::state_layout(1, 3);
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let stamps = inflow_lag_stamps(&system, &global, &projection, 2);

        assert_eq!(stamps[0], (1, 1, 20_311_101));
    }

    /// derived: November, October and September 2031 period starts, one
    /// monthly step back per lag.
    #[test]
    fn inflow_lag_slot_deeper_lags_step_back_one_seasonal_period_each() {
        let system = system_lag_only(
            &[1],
            three_monthly_stages_ending_nov_2031(),
            Some(monthly_seasons()),
        );
        let global = test_support::state_layout(1, 3);
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let stamps = inflow_lag_stamps(&system, &global, &projection, 2);

        assert_eq!(
            stamps,
            [(1, 1, 20_311_101), (1, 2, 20_311_001), (1, 3, 20_310_901)]
        );
    }

    /// derived: August 2031 period start, one monthly step back from the
    /// September 2031 pool stage, with no stage declared for August.
    #[test]
    fn inflow_lag_slot_reaching_a_pre_study_period_dates_from_the_season_calendar() {
        let system = system_lag_only(
            &[1],
            vec![make_stage_ym(0, 0, 2031, 9)],
            Some(monthly_seasons()),
        );
        let global = test_support::state_layout(1, 3);
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let stamps = inflow_lag_stamps(&system, &global, &projection, 0);

        assert_eq!(stamps[1], (1, 2, 20_310_801));
    }

    #[test]
    fn inflow_lag_slot_without_a_season_map_or_season_id_stays_sentinel() {
        let no_map = system_lag_only(&[1], vec![make_stage_ym(0, 0, 2031, 11)], None);
        let no_season_id = system_lag_only(
            &[1],
            vec![make_stage_dated(
                0,
                chrono::NaiveDate::from_ymd_opt(2031, 11, 1).unwrap(),
                chrono::NaiveDate::from_ymd_opt(2031, 12, 1).unwrap(),
                None,
            )],
            Some(monthly_seasons()),
        );
        let global = test_support::state_layout(1, 3);
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        for system in [no_map, no_season_id] {
            let stamps = inflow_lag_stamps(&system, &global, &projection, 0);

            assert_eq!(
                stamps,
                [
                    (1, 1, ENTITY_SLOT_DATE_SENTINEL),
                    (1, 2, ENTITY_SLOT_DATE_SENTINEL),
                    (1, 3, ENTITY_SLOT_DATE_SENTINEL),
                ]
            );
        }
    }

    /// A mid-month stage (2031-11-08..2031-11-15) stamps the November 2031
    /// period start, not its own start day.
    ///
    /// derived: November 2031 period start `2031-11-01`.
    #[test]
    fn inflow_lag_reference_date_is_the_period_start_not_the_stage_start() {
        let d = |day| chrono::NaiveDate::from_ymd_opt(2031, 11, day).unwrap();
        let stages = vec![make_stage_dated(0, d(8), d(15), Some(10))];
        let system = system_lag_only(&[1], stages, Some(monthly_seasons()));
        let global = test_support::state_layout(1, 1);
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let stamps = inflow_lag_stamps(&system, &global, &projection, 0);

        assert_eq!(stamps, [(1, 1, 20_311_101)]);
        assert_ne!(stamps[0].2, 20_311_108);
    }

    /// derived: a `Carry` pool leaves November 2031 open, so lag 1 is the
    /// October 2031 period start.
    #[test]
    fn inflow_lag_slot_lag_one_of_a_carry_pool_is_the_period_before_the_open_one() {
        let d = |day| chrono::NaiveDate::from_ymd_opt(2031, 11, day).unwrap();
        let stages = vec![make_stage_dated(0, d(8), d(15), Some(10))];
        let system = system_lag_only(&[1], stages, Some(monthly_seasons()));
        let global = test_support::state_layout(1, 1);
        let mut projection = CutStateProjection::new(&global, ALL_ENABLED);
        projection.lag_point_mut().install_rule(LagPointRule::Carry);

        let stamps = inflow_lag_stamps(&system, &global, &projection, 0);

        assert_eq!(stamps, [(1, 1, 20_311_001)]);
    }

    #[test]
    fn inflow_lag_reference_date_is_independent_of_hydro_declaration_order() {
        let global = test_support::state_layout(2, 2);
        let projection = CutStateProjection::new(&global, ALL_ENABLED);
        let stamps = |hydro_ids: &[i32]| {
            let system = system_lag_only(
                hydro_ids,
                three_monthly_stages_ending_nov_2031(),
                Some(monthly_seasons()),
            );
            inflow_lag_stamps(&system, &global, &projection, 2)
        };

        let forward = stamps(&[1, 2]);

        assert_eq!(forward, stamps(&[2, 1]));
        assert!(
            forward
                .iter()
                .any(|&(_, _, date)| date != ENTITY_SLOT_DATE_SENTINEL)
        );
    }

    mod inflow_lag_stamps_are_the_period_window_start_of_each_cycle {
        use super::{
            ALL_ENABLED, CutStateProjection, SeasonMap, System, inflow_lag_stamps,
            make_stage_dated, monthly_seasons, system_lag_only, test_support,
        };
        use chrono::NaiveDate;
        use novomodelo_core::test_support::{quarterly_season_map, weekly_season_map};

        type StageRow = (NaiveDate, NaiveDate, usize);

        fn d(year: i32, month: u32, day: u32) -> NaiveDate {
            NaiveDate::from_ymd_opt(year, month, day).unwrap()
        }

        /// One hydro over `stages`, whose ids are their row indices.
        fn season_mapped_system(map: SeasonMap, stages: &[StageRow]) -> System {
            let stages = (0_i32..)
                .zip(stages)
                .map(|(id, &(start, end, season_id))| {
                    make_stage_dated(id, start, end, Some(season_id))
                })
                .collect();
            system_lag_only(&[1], stages, Some(map))
        }

        /// The pool of `stages[pool_stage_idx]` stamps lags `1..=expected.len()`
        /// of hydro 1 with `expected`, in that order.
        fn assert_stamps(
            map: SeasonMap,
            stages: &[StageRow],
            pool_stage_idx: usize,
            expected: &[i32],
        ) {
            let system = season_mapped_system(map, stages);
            let global = test_support::state_layout(1, expected.len());
            let projection = CutStateProjection::new(&global, ALL_ENABLED);
            let pool_stage_id = i32::try_from(pool_stage_idx).unwrap();

            let stamps = inflow_lag_stamps(&system, &global, &projection, pool_stage_id);

            let want: Vec<_> = (1_u32..)
                .zip(expected)
                .map(|(lag, &date)| (1, lag, date))
                .collect();
            assert_eq!(stamps, want);
        }

        /// derived: weeks 52+53 of ISO 2020 are one season-51 period starting
        /// 2020-12-21 (fitting fold, par/aggregate.rs); 2021-01-04 opens ISO
        /// week 1 of 2021, season 0; the week before the period is 2020-12-14.
        #[test]
        fn weekly_53_week_iso_year() {
            let stages = [
                (d(2020, 12, 21), d(2020, 12, 28), 51),
                (d(2020, 12, 28), d(2021, 1, 4), 51),
                (d(2021, 1, 4), d(2021, 1, 11), 0),
            ];

            assert_stamps(
                weekly_season_map(),
                &stages,
                2,
                &[20_210_104, 20_201_221, 20_201_214],
            );
        }

        /// derived: the seed regime. Week 52 of ISO 2020 (2020-12-21) is a
        /// pre-study seed, a period of its own, and 2020-12-28 (week 53) is a
        /// study window alone.
        #[test]
        fn weekly_53_seed_regime() {
            let stages = [
                (d(2020, 12, 28), d(2021, 1, 4), 51),
                (d(2021, 1, 4), d(2021, 1, 11), 0),
            ];

            assert_stamps(
                weekly_season_map(),
                &stages,
                1,
                &[20_210_104, 20_201_228, 20_201_221],
            );
        }

        /// derived: ISO Mondays 7 days apart across the 2021/2022 year end;
        /// 2021-12-20 opens ISO week 51 (season 50), 2021-12-27 ISO week 52
        /// (season 51) and 2022-01-03 ISO week 1 of 2022 (season 0).
        #[test]
        fn weekly_52_week_iso_year() {
            let stages = [
                (d(2021, 12, 20), d(2021, 12, 27), 50),
                (d(2021, 12, 27), d(2022, 1, 3), 51),
                (d(2022, 1, 3), d(2022, 1, 10), 0),
            ];

            assert_stamps(
                weekly_season_map(),
                &stages,
                2,
                &[20_220_103, 20_211_227, 20_211_220],
            );
        }

        /// derived: quarter starts on the Custom bounds, Q4 2031 down to Q1
        /// 2031; the fourth stamp lies before the earliest declared stage.
        #[test]
        fn custom_quarterly() {
            let stages = [
                (d(2031, 4, 1), d(2031, 7, 1), 1),
                (d(2031, 7, 1), d(2031, 10, 1), 2),
                (d(2031, 10, 1), d(2032, 1, 1), 3),
            ];

            assert_stamps(
                quarterly_season_map(),
                &stages,
                2,
                &[20_311_001, 20_310_701, 20_310_401, 20_310_101],
            );
        }

        /// derived: mirrors `examples/deterministic/d28-decomp-weekly-monthly/stages.json`,
        /// four April weeks, a May week still declaring April, and a May month
        /// that overlaps it.
        fn d28_overlap_stages() -> [StageRow; 6] {
            [
                (d(2026, 4, 4), d(2026, 4, 11), 3),
                (d(2026, 4, 11), d(2026, 4, 18), 3),
                (d(2026, 4, 18), d(2026, 4, 25), 3),
                (d(2026, 4, 25), d(2026, 5, 2), 3),
                (d(2026, 5, 2), d(2026, 5, 9), 3),
                (d(2026, 5, 1), d(2026, 6, 1), 4),
            ]
        }

        /// derived: the May 2026 period start for the month stage, then the
        /// April 2026 one.
        #[test]
        fn d28_overlap_terminal_pool() {
            assert_stamps(
                monthly_seasons(),
                &d28_overlap_stages(),
                5,
                &[20_260_501, 20_260_401],
            );
        }

        /// derived: the April 2026 period start for the week closing April
        /// (it starts 04-25), then the March 2026 one.
        #[test]
        fn d28_overlap_april_closing_week() {
            assert_stamps(
                monthly_seasons(),
                &d28_overlap_stages(),
                3,
                &[20_260_401, 20_260_301],
            );
        }
    }

    /// derived: the Q4 2031 quarter start for the single-resolution quarterly row;
    /// every row whose stages cross a resolution step is the sentinel.
    #[test]
    fn inflow_lag_stamps_are_undated_across_a_season_resolution_step() {
        type Row = (i32, usize, i32, u32, u32);
        let stages = |rows: &[Row]| -> Vec<Stage> {
            rows.iter()
                .map(|&(id, season_id, year, month, months)| {
                    let start = chrono::NaiveDate::from_ymd_opt(year, month, 1).unwrap();
                    let end = start
                        .checked_add_months(chrono::Months::new(months))
                        .unwrap();
                    make_stage_dated(id, start, end, Some(season_id))
                })
                .collect()
        };
        let sentinel = ENTITY_SLOT_DATE_SENTINEL;
        let cases = [
            (
                monthly_quarterly_season_map(),
                stages(&[
                    (-1, 11, 2023, 12, 1),
                    (0, 0, 2024, 1, 1),
                    (1, 1, 2024, 2, 1),
                    (2, 2, 2024, 3, 1),
                    (3, 3, 2024, 4, 1),
                    (4, 4, 2024, 5, 1),
                    (5, 5, 2024, 6, 1),
                    (6, 12, 2024, 7, 3),
                    (7, 13, 2024, 10, 3),
                    (8, 14, 2025, 1, 3),
                    (9, 15, 2025, 4, 3),
                ]),
                vec![6, 9],
                vec![sentinel; 5],
            ),
            (
                sparse_ring_season_map(),
                stages(&[
                    (0, 0, 2026, 1, 1),
                    (1, 1, 2026, 2, 1),
                    (2, 2, 2026, 3, 1),
                    (3, 12, 2026, 4, 3),
                ]),
                vec![3],
                vec![sentinel; 2],
            ),
            (
                quarterly_season_map(),
                stages(&[(0, 1, 2031, 4, 3), (1, 2, 2031, 7, 3), (2, 3, 2031, 10, 3)]),
                vec![2],
                vec![20_311_001],
            ),
        ];

        for (map, stages, pools, expected) in cases {
            let system = system_lag_only(&[1], stages, Some(map));
            let global = test_support::state_layout(1, expected.len());
            let projection = CutStateProjection::new(&global, ALL_ENABLED);

            for pool in pools {
                let dates: Vec<i32> = inflow_lag_stamps(&system, &global, &projection, pool)
                    .iter()
                    .map(|&(_, _, date)| date)
                    .collect();

                assert_eq!(dates, expected, "pool {pool}");
            }
        }
    }

    /// A monthly stage (`index`/`id` shared) starting on the first of `year`/`month`.
    fn make_stage_ym(index: usize, id: i32, year: i32, month: u32) -> Stage {
        let start = chrono::NaiveDate::from_ymd_opt(year, month, 1).unwrap();
        let (end_year, end_month) = if month == 12 {
            (year + 1, 1)
        } else {
            (year, month + 1)
        };
        let mut stage = builders::make_stage(
            index,
            StageSpec {
                start_date: start,
                end_date: chrono::NaiveDate::from_ymd_opt(end_year, end_month, 1).unwrap(),
                season_id: Some((month - 1) as usize),
                blocks: vec![Block {
                    index: 0,
                    name: "SINGLE".to_string(),
                    duration_hours: 720.0,
                }],
                state_config: ALL_ENABLED,
                ..StageSpec::default()
            },
        );
        stage.id = id;
        stage
    }

    /// `System` with 1 hydro and 1 anticipated thermal carrying `cfg` over three
    /// consecutive monthly stages 2024-04, 2024-05, 2024-06 (ids 0, 1, 2).
    fn system_1h_1ant_3monthly(cfg: AnticipatedConfig) -> System {
        test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![make_bus()])
                    .hydros(vec![make_hydro(1, None, None)])
                    .thermals(vec![anticipated_thermal_cfg(1, cfg)])
                    .stages(vec![
                        make_stage_ym(0, 0, 2024, 4),
                        make_stage_ym(1, 1, 2024, 5),
                        make_stage_ym(2, 2, 2024, 6),
                    ])
            },
            2,
            |system, bounds, penalties| {
                *penalties = ResolvedPenalties::empty();
                for t in 0..system.thermals().len() {
                    for s in 0..bounds.thermal_stage_axis_len() {
                        bounds.thermal_block_base_mut(t, s).cost_per_mwh = 0.0;
                    }
                }
            },
        )
    }

    /// `System` with 1 hydro and two anticipated thermals of DIFFERENT
    /// `LeadStages` (id 1: ℓ=1, id 2: ℓ=2) over `n_stages` consecutive monthly
    /// stages starting 2024-04 (the first three match
    /// [`system_1h_1ant_3monthly`]'s own; stage 3, when present, starts
    /// 2024-07-01), sharing one `k_max=2` ring.
    fn system_1h_2ant_monthly(n_stages: usize) -> System {
        test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![make_bus()])
                    .hydros(vec![make_hydro(1, None, None)])
                    .thermals(vec![anticipated_thermal(1, 1), anticipated_thermal(2, 2)])
                    .stages(
                        (0..n_stages)
                            .map(|i| make_stage_ym(i, i as i32, 2024, 4 + i as u32))
                            .collect(),
                    )
            },
            2,
            |system, bounds, penalties| {
                *penalties = ResolvedPenalties::empty();
                for t in 0..system.thermals().len() {
                    for s in 0..bounds.thermal_stage_axis_len() {
                        bounds.thermal_block_base_mut(t, s).cost_per_mwh = 0.0;
                    }
                }
            },
        )
    }

    /// `System` with 1 hydro and 1 anticipated thermal (`LeadStages(3)`, so the
    /// ring is `k_max = 3`) over the same three monthly stages as
    /// [`system_1h_1ant_3monthly`], carrying `post_study`. The extended-calendar
    /// fixture: at the terminal stage the three ring slots' modular delivery
    /// targets fan across in-study, post-study, and past-extended.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
    )]
    fn system_1h_1ant_3monthly_lead3(post_study: PostStudyStages) -> System {
        test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![make_bus()])
                    .hydros(vec![make_hydro(1, None, None)])
                    .thermals(vec![anticipated_thermal(1, 3)])
                    .stages(vec![
                        make_stage_ym(0, 0, 2024, 4),
                        make_stage_ym(1, 1, 2024, 5),
                        make_stage_ym(2, 2, 2024, 6),
                    ])
                    .post_study_stages(Some(post_study.clone()))
            },
            3,
            |system, bounds, penalties| {
                *penalties = ResolvedPenalties::empty();
                for t in 0..system.thermals().len() {
                    for s in 0..bounds.thermal_stage_axis_len() {
                        bounds.thermal_block_base_mut(t, s).cost_per_mwh = 0.0;
                    }
                }
            },
        )
    }

    /// A post-study calendar of consecutive `(year, month)` monthly stages.
    fn post_study_stages_from_months(months: &[(i32, u32)]) -> PostStudyStages {
        PostStudyStages {
            thermal_stages: months
                .iter()
                .map(|&(year, month)| PostStudyStage {
                    start_date: chrono::NaiveDate::from_ymd_opt(year, month, 1).unwrap(),
                    duration_hours: 720.0,
                })
                .collect(),
            thermal_bounds: Vec::new(),
            water_bucket_stages: WaterBucketStages::FromThermalStages,
        }
    }

    /// `System` with 1 hydro and 1 anticipated thermal (`LeadStages(7)`) over
    /// four monthly study stages, carrying `post_study`: over a `DeliveryAxis`
    /// of `n_decision = 4`, [`AnticipatedResolution::resolve`]'s own ring
    /// depth (`k_max`) is bounded to 4, excising ring-axis targets `4..7`
    /// ([`PointResolution::ring_index`]) even though the plant's own lead
    /// reaches 7.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
    )]
    fn system_1h_1ant_4monthly_lead7(post_study: PostStudyStages) -> System {
        test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![make_bus()])
                    .hydros(vec![make_hydro(1, None, None)])
                    .thermals(vec![anticipated_thermal(1, 7)])
                    .stages(vec![
                        make_stage_ym(0, 0, 2024, 1),
                        make_stage_ym(1, 1, 2024, 2),
                        make_stage_ym(2, 2, 2024, 3),
                        make_stage_ym(3, 3, 2024, 4),
                    ])
                    .post_study_stages(Some(post_study.clone()))
            },
            7,
            |system, bounds, penalties| {
                *penalties = ResolvedPenalties::empty();
                for t in 0..system.thermals().len() {
                    for s in 0..bounds.thermal_stage_axis_len() {
                        bounds.thermal_block_base_mut(t, s).cost_per_mwh = 0.0;
                    }
                }
            },
        )
    }

    /// `System` with 1 hydro and 1 anticipated thermal (`LeadStages(1)`, so
    /// `k_max = 1`) over two study stages: a 14-day first stage, then a
    /// non-month-aligned 35-day (five-week) terminal stage starting
    /// 2026-01-15 — a real, day-accurate delivery span for a slot targeting
    /// it, not the enclosing calendar month.
    fn system_1h_1ant_short_then_five_week_terminal() -> System {
        let stage0_start = chrono::NaiveDate::from_ymd_opt(2026, 1, 1).unwrap();
        let stage0_end = chrono::NaiveDate::from_ymd_opt(2026, 1, 15).unwrap();
        let stage1_end = chrono::NaiveDate::from_ymd_opt(2026, 2, 19).unwrap();
        let stage = |index, id, start, end, season_id, duration_hours| {
            let mut stage = builders::make_stage(
                index,
                StageSpec {
                    start_date: start,
                    end_date: end,
                    season_id: Some(season_id),
                    blocks: vec![Block {
                        index: 0,
                        name: "SINGLE".to_string(),
                        duration_hours,
                    }],
                    state_config: ALL_ENABLED,
                    ..StageSpec::default()
                },
            );
            stage.id = id;
            stage
        };
        test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![make_bus()])
                    .hydros(vec![make_hydro(1, None, None)])
                    .thermals(vec![anticipated_thermal(1, 1)])
                    .stages(vec![
                        stage(0, 0, stage0_start, stage0_end, 0, 336.0),
                        stage(1, 1, stage0_end, stage1_end, 1, 840.0),
                    ])
            },
            1,
            |system, bounds, penalties| {
                *penalties = ResolvedPenalties::empty();
                for t in 0..system.thermals().len() {
                    for s in 0..bounds.thermal_stage_axis_len() {
                        bounds.thermal_block_base_mut(t, s).cost_per_mwh = 0.0;
                    }
                }
            },
        )
    }

    /// `n` consecutive monthly study stages (ids `0..n`), the last one ending
    /// `end_year`/`end_month` — the many-stage generalization of
    /// [`three_monthly_stages_ending_nov_2031`].
    fn monthly_stages_ending(n: usize, end_year: i32, end_month: u32) -> Vec<Stage> {
        let end_abs = end_year * 12 + (end_month as i32 - 1);
        (0..n)
            .map(|i| {
                let abs = end_abs - (n - 1 - i) as i32;
                let year = abs.div_euclid(12);
                let month = (abs.rem_euclid(12) + 1) as u32;
                make_stage_ym(i, i as i32, year, month)
            })
            .collect()
    }

    /// 64 consecutive monthly study stages ending 2031-11-01 (ids 0..63), 1
    /// hydro, and 1 anticipated thermal with `lead_stages = 2` (so
    /// `k_max = 2`), carrying `post_study` — the terminal-maturing-residue
    /// fixture.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
    )]
    fn system_1h_1ant_64monthly_lead2(post_study: Option<PostStudyStages>) -> System {
        test_support::build_with_resolved_tables(
            || {
                SystemBuilder::new()
                    .buses(vec![make_bus()])
                    .hydros(vec![make_hydro(1, None, None)])
                    .thermals(vec![anticipated_thermal(1, 2)])
                    .stages(monthly_stages_ending(64, 2031, 11))
                    .post_study_stages(post_study.clone())
            },
            2,
            |system, bounds, penalties| {
                *penalties = ResolvedPenalties::empty();
                for t in 0..system.thermals().len() {
                    for s in 0..bounds.thermal_stage_axis_len() {
                        bounds.thermal_block_base_mut(t, s).cost_per_mwh = 0.0;
                    }
                }
            },
        )
    }

    /// An `AnticipatedThermalState` ring slot's `interval_start` is the
    /// `YYYYMMDD` start date of its delivery stage — the next stage
    /// `m >= t_out` whose residue `m mod k_max` equals the slot, where
    /// `t_out` is the OUTGOING anchor (`current_stage_idx + 1`) — resolved
    /// through the attached `AnticipatedResolution`; storage/lag slots stay
    /// at the sentinel. At stage index 1 (`t_out = 2`) with `k_max = 2`, ring
    /// slot 0 (residue 0) matures at the outgoing instant itself (index 2,
    /// 2024-06); ring slot 1 (residue 1, the class matching `t_out`'s own
    /// predecessor) next recurs a full `k_max` stages out, at index 3 — past
    /// the 3-stage horizon, so it stays sentinel.
    #[test]
    fn anticipated_slot_delivery_anchor_matches_delivery_stage_year_month() {
        let system = system_1h_1ant_3monthly(AnticipatedConfig::LeadStages(2));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![2],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(2)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // stage_id 1 is the middle stage (2024-05), study index 1.
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            1,
        );

        // Layout N=1, L=1, A=1, k_max=2: storage j=0, lag j=1, anticipated j=2,3.
        assert_eq!(manifest.len(), 4);
        assert_eq!(manifest[0].entity_type, StateFamily::HydroStorage.code());
        assert_eq!(
            manifest[0].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "storage slot carries no delivery date"
        );
        assert_eq!(manifest[1].entity_type, StateFamily::HydroInflowLag.code());
        assert_eq!(
            manifest[1].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "inflow-lag slot carries no delivery date"
        );

        assert_eq!(
            manifest[2].entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start, 20240601,
            "ring slot 0 (residue 0) matures at the outgoing anchor itself (index 2, 2024-06)"
        );

        assert_eq!(
            manifest[3].entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(manifest[3].subindex, 1);
        assert_eq!(
            manifest[3].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ring slot 1 (residue 1) next recurs at index 3, past the 3-stage horizon"
        );
    }

    /// A ring slot whose delivery stage lands past the horizon reads the
    /// sentinel: at the terminal stage (index 2, outgoing anchor `t_out = 3`),
    /// ring slot 0 (residue 0, the class matching `t_out`'s own predecessor)
    /// next recurs at index 4 and ring slot 1 (residue 1) at index 3 — both
    /// past the 3-stage horizon, so both read the sentinel. Anchoring on the
    /// entering `current_stage_idx = 2` instead would wrongly mature ring
    /// slot 0 in-study at index 2 (2024-06), the terminal maturing-residue
    /// pitfall [`build_stage_entity_manifest`]'s rustdoc names.
    #[test]
    fn anticipated_slot_delivery_anchor_past_horizon_is_sentinel() {
        let system = system_1h_1ant_3monthly(AnticipatedConfig::LeadStages(2));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![2],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(2)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // stage_id 2 is the terminal stage (2024-06), study index 2.
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            2,
        );

        // Both ring slots' next occurrence (index 4 and index 3) lands past
        // the 3-stage horizon.
        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ring slot 0 next recurs at index 4, past the horizon"
        );
        assert_eq!(manifest[3].subindex, 1);
        assert_eq!(
            manifest[3].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ring slot 1 next recurs at index 3, past the horizon"
        );
    }

    /// A `LeadTime`-mode anticipated plant resolves its ring slots exactly
    /// like `LeadStages` (compare
    /// `anticipated_slot_delivery_anchor_matches_delivery_stage_year_month`):
    /// lead mode does not change which anchor gates the ring, only
    /// reachability (`anticipated_lead_stages`) and horizon truncation do.
    #[test]
    fn anticipated_slot_leadtime_mode_yields_real_anchor() {
        let system = system_1h_1ant_3monthly(AnticipatedConfig::LeadTime(720.0));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![2],
            AnticipatedResolution::resolve(
                &[LeadTime::Time(720.0)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            1,
        );

        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start, 20240601,
            "ring slot 0 (residue 0) matures at the outgoing anchor itself (index 2, 2024-06)"
        );
        assert_eq!(manifest[3].subindex, 1);
        assert_eq!(
            manifest[3].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ring slot 1 (residue 1) next recurs at index 3, past the 3-stage horizon"
        );
    }

    /// Leads `(1, 3)`, `k_max = 3`, 4 study stages, no post-study calendar:
    /// every anticipated slot's date must match the LP's own latch set
    /// (carry plus deposit), never a per-plant-lead-bounded rule,
    /// under which the ℓ=1 plant's slot 1 (a fresh deposit at stage 0) would
    /// read the sentinel instead of its real date.
    #[test]
    fn mixed_lead_manifest_dates_exactly_the_slots_the_lp_latches() {
        let system = system_1h_2ant_monthly(4);
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![1, 3],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(1), LeadTime::Stages(3)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 4],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // (stage_id, entity_id, subindex) -> expected interval_start; every
        // other anticipated slot must read the sentinel.
        let dated: [(i32, i32, u32, i32); 9] = [
            (0, 1, 1, 20240501),
            (0, 2, 0, 20240701),
            (0, 2, 1, 20240501),
            (0, 2, 2, 20240601),
            (1, 1, 2, 20240601),
            (1, 2, 0, 20240701),
            (1, 2, 2, 20240601),
            (2, 1, 0, 20240701),
            (2, 2, 0, 20240701),
        ];

        let anticipated_plants = AnticipatedPlants::build(system.thermals());
        for stage_id in 0..4i32 {
            let manifest = build_stage_entity_manifest(
                &system,
                &global,
                &anticipated_plants,
                &projection,
                stage_id,
            );
            for entity_id in [1, 2] {
                for subindex in 0..3u32 {
                    let expected = dated
                        .iter()
                        .find(|&&(s, e, i, _)| s == stage_id && e == entity_id && i == subindex)
                        .map_or(ENTITY_SLOT_DATE_SENTINEL, |&(_, _, _, date)| date);
                    let slot = manifest
                        .iter()
                        .find(|s| {
                            s.entity_type == StateFamily::AnticipatedThermalState.code()
                                && s.entity_id == entity_id
                                && s.subindex == subindex
                        })
                        .expect("every (entity_id, subindex) must own a manifest entry");
                    assert_eq!(
                        slot.interval_start, expected,
                        "stage {stage_id} entity {entity_id} slot {subindex}"
                    );
                }
            }
        }
    }

    /// A ring slot's liveness is derived from the LP's own reachability
    /// sweep ([`for_each_live_commitment_slot`]), never from the plant's own
    /// lead: with plants ℓ=1 and ℓ=2 sharing one `k_max=2` ring, at stage 0
    /// the ℓ=1 plant's only live residue is its own deposit (slot 1) — slot
    /// 0 stays sentinel even though it is inside the plant's nominal lead —
    /// while the ℓ=2 plant is live on both slots (its own deposit at slot 0,
    /// a carry at slot 1).
    #[test]
    fn anticipated_short_lead_slot_dates_the_residue_it_latches() {
        let system = system_1h_2ant_monthly(3);
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![1, 2],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(1), LeadTime::Stages(2)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            0,
        );

        // Layout N=1, L=1, A=2, k_max=2: storage j=0, lag j=1, anticipated j=2..6
        // (slot-major, plant-minor: [slot0,plant0][slot0,plant1][slot1,plant0][slot1,plant1]).
        assert_eq!(manifest[2].entity_id, 1, "slot0/plant0 = ℓ=1 plant");
        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ℓ=1 plant slot 0 is not latched by the LP at stage 0"
        );

        assert_eq!(manifest[3].entity_id, 2, "slot0/plant1 = ℓ=2 plant");
        assert_eq!(manifest[3].subindex, 0);
        assert_eq!(
            manifest[3].interval_start, 20240601,
            "ℓ=2 plant slot 0 is its own deposit, maturing at index 2 (2024-06)"
        );

        assert_eq!(manifest[4].entity_id, 1, "slot1/plant0 = ℓ=1 plant");
        assert_eq!(manifest[4].subindex, 1);
        assert_eq!(
            manifest[4].interval_start, 20240501,
            "ℓ=1 plant slot 1 is its own deposit, maturing at index 1 (2024-05)"
        );

        assert_eq!(manifest[5].entity_id, 2, "slot1/plant1 = ℓ=2 plant");
        assert_eq!(manifest[5].subindex, 1);
        assert_eq!(
            manifest[5].interval_start, 20240501,
            "ℓ=2 plant slot 1 is a carry, maturing at index 1 (2024-05)"
        );
    }

    /// A `LeadTime::Time` plant's ring slot whose target is inside the
    /// delivery window but not yet decided (`is_ready_at` false, a future
    /// `decider`) stays sentinel — distinct from horizon truncation
    /// (`anticipated_slot_leadtime_mode_yields_real_anchor` covers
    /// `target >= n_delivery`, filtered before `is_ready_at` ever runs).
    #[test]
    fn anticipated_leadtime_undecided_in_window_slot_stays_sentinel() {
        let system = system_1h_2ant_monthly(3);
        let resolution = AnticipatedResolution::resolve(
            &[LeadTime::Time(720.0), LeadTime::Stages(2)],
            DeliveryAxis {
                study_stage_hours: &[720.0; 3],
                post_study_stage_hours: &[],
            },
        );

        // Independent oracle over the Time-mode plant's own decider table
        // (never `for_each_live_commitment_slot`): target 2 sits inside the
        // delivery window but is decided only at stage 1, a future stage
        // relative to the queried stage 0; target 1 is a fresh deposit
        // exactly at stage 0.
        let point = &resolution.per_plant[0];
        assert_eq!(point.decider[2], Some(1));
        assert!(
            !point.is_ready_at(2, 0),
            "target 2 is not yet decided at stage 0"
        );
        assert_eq!(point.decider[1], Some(0));
        assert!(point.is_ready_at(1, 0), "target 1 is a deposit at stage 0");

        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![1, 2],
            resolution,
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            0,
        );

        // Layout N=1, L=1, A=2, k_max=2: anticipated j=2..6, slot-major/plant-minor.
        assert_eq!(manifest[2].entity_id, 1, "slot0/plant0 targets delivery 2");
        assert_eq!(
            manifest[2].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "delivery 2 is undecided at stage 0, not past the horizon"
        );
        assert_eq!(manifest[4].entity_id, 1, "slot1/plant0 targets delivery 1");
        assert_eq!(
            manifest[4].interval_start, 20240501,
            "delivery 1 is the plant's own deposit at stage 0"
        );
    }

    // -- Extended delivery calendar: ring slots targeting post-study stages --

    /// With a post-study calendar declared, an in-study ring slot whose modular
    /// delivery target lands on a post-study stage carries that stage's real
    /// interval — not the sentinel — while a target past the extended
    /// calendar stays sentinel. Layout `N=1, L=1, A=1, k_max=3` at the
    /// terminal stage index 2 (outgoing anchor `t_out = 3`): ring slot 0
    /// delivers at `m=3` (the post-study stage 2024-07), slot 1 at `m=4`
    /// (past the extended calendar), and slot 2 — the residue matching the
    /// terminal stage's own class, the "maturing residue" — recurs at `m=5`,
    /// also past the 1-stage-deep extended calendar: at the terminal stage
    /// the outgoing anchor is itself already one past the horizon, so no
    /// residue can resolve in-study.
    #[test]
    fn ring_slot_targeting_post_study_carries_a_real_anchor() {
        let start = chrono::NaiveDate::from_ymd_opt(2024, 7, 1).unwrap();
        let system = system_1h_1ant_3monthly_lead3(post_study_stages_from(start));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![3],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(3)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[720.0; 1],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // Terminal stage index 2 (2024-06).
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            2,
        );

        // storage j=0, lag j=1, anticipated ring slots j=2,3,4 (slot-major).
        assert_eq!(manifest.len(), 5);
        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start, 20240701,
            "ring slot 0 (m=3) targets the post-study stage 2024-07"
        );
        assert_eq!(manifest[3].subindex, 1);
        assert_eq!(
            manifest[3].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ring slot 1 (m=4) lands past the extended calendar"
        );
        assert_eq!(manifest[4].subindex, 2);
        assert_eq!(
            manifest[4].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ring slot 2 (m=5), the terminal maturing residue, lands past the extended calendar"
        );
    }

    // -- Manifest-carried intervals --

    /// A live anticipated slot's `interval_start`/`interval_end` are the
    /// resolved delivery stage's own `start_date`/`end_date` anchors, over
    /// the same fixture as
    /// [`anticipated_slot_delivery_anchor_matches_delivery_stage_year_month`].
    #[test]
    fn anticipated_slot_interval_matches_its_delivery_stage_span() {
        let system = system_1h_1ant_3monthly(AnticipatedConfig::LeadStages(2));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![2],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(2)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // stage_id 1 is the middle stage (2024-05), study index 1; ring slot 0
        // (residue 0) matures at the outgoing anchor itself (index 2, 2024-06).
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            1,
        );

        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start, 20240601,
            "interval_start is the delivery stage's own start_date anchor"
        );
        assert_eq!(
            manifest[2].interval_end, 20240701,
            "interval_end is the delivery stage's own exclusive end_date anchor"
        );
    }

    /// A non-month-aligned five-week (35-day) delivery stage's interval spans
    /// its own real 35 days, not the enclosing calendar month —
    /// `year_month_day_anchor`'s day-01 pin would collapse both endpoints to
    /// the first of their months instead.
    #[test]
    fn anticipated_slot_interval_on_a_five_week_stage_spans_thirty_five_days() {
        let system = system_1h_1ant_short_then_five_week_terminal();
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![1],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(1)],
                DeliveryAxis {
                    study_stage_hours: &[336.0, 840.0],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // stage_id 0's single ring slot matures at the outgoing anchor
        // (index 1), the five-week terminal stage.
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            0,
        );

        // Layout N=1, L=1, A=1, k_max=1: storage j=0, lag j=1, anticipated j=2.
        assert_eq!(manifest.len(), 3);
        assert_eq!(
            manifest[2].interval_start, 20260115,
            "interval_start is the terminal stage's real start day, not day-01"
        );
        assert_eq!(
            manifest[2].interval_end, 20260219,
            "interval_end is the terminal stage's real exclusive end day"
        );

        let start = chrono::NaiveDate::from_ymd_opt(2026, 1, 15).unwrap();
        let end = chrono::NaiveDate::from_ymd_opt(2026, 2, 19).unwrap();
        assert_eq!(
            (end - start).num_days(),
            35,
            "a non-month-aligned five-week stage's interval must span its real 35 days, not the \
             enclosing calendar month"
        );
    }

    /// Over a fixture whose ring reaches both in-study and post-study
    /// targets, every slot's `interval_start`/`interval_end` are either both
    /// live or both sentinel — `with_interval` always sets the pair together,
    /// and in-study deliveries carry a live interval too, not only
    /// post-study ones.
    #[test]
    fn anticipated_slot_dated_iff_intervalled() {
        let start = chrono::NaiveDate::from_ymd_opt(2024, 7, 1).unwrap();
        let system = system_1h_1ant_3monthly_lead3(post_study_stages_from(start));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![3],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(3)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[720.0; 1],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let mut saw_in_study_live = false;
        let mut saw_post_study_live = false;
        let anticipated_plants = AnticipatedPlants::build(system.thermals());
        for stage_id in 0..3i32 {
            let manifest = build_stage_entity_manifest(
                &system,
                &global,
                &anticipated_plants,
                &projection,
                stage_id,
            );
            for slot in &manifest {
                let start_live = slot.interval_start != ENTITY_SLOT_DATE_SENTINEL;
                let end_live = slot.interval_end != ENTITY_SLOT_DATE_SENTINEL;
                assert_eq!(
                    start_live, end_live,
                    "stage {stage_id} subindex {}: interval_start != SENTINEL must hold iff \
                     interval_end != SENTINEL",
                    slot.subindex
                );
                if start_live && slot.entity_type == StateFamily::AnticipatedThermalState.code() {
                    if slot.interval_start < 20_240_700 {
                        saw_in_study_live = true;
                    } else {
                        saw_post_study_live = true;
                    }
                }
            }
        }
        assert!(
            saw_in_study_live,
            "fixture must exercise a live in-study delivery"
        );
        assert!(
            saw_post_study_live,
            "fixture must exercise a live post-study delivery"
        );
    }

    // -- Re-anchoring onto the outgoing state: terminal maturing residue --

    /// The terminal pool's maturing residue — the ring slot whose subindex
    /// matches the terminal stage's own class — re-anchors onto its real
    /// post-study delivery instead of the in-study terminal month: over 64
    /// monthly stages ending 2031-11-01 with `lead_stages = 2` and a 2-stage
    /// post-study calendar, the terminal pool's subindex-1 slot dates onto
    /// 2032-01-01, not `20311101`.
    #[test]
    fn terminal_maturing_residue_dates_onto_its_post_study_delivery() {
        let post_study = post_study_stages_from_months(&[(2031, 12), (2032, 1)]);
        let system = system_1h_1ant_64monthly_lead2(Some(post_study));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![2],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(2)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 64],
                    post_study_stage_hours: &[720.0; 2],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // Terminal stage id 63 (2031-11), study index 63.
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            63,
        );

        // storage j=0, lag j=1, anticipated ring slots j=2 (subindex 0), j=3 (subindex 1).
        assert_eq!(manifest.len(), 4);
        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start, 20311201,
            "ring slot 0 matures at the outgoing anchor itself (2031-12)"
        );

        assert_eq!(manifest[3].subindex, 1);
        assert_ne!(
            manifest[3].interval_start, 20311101,
            "the maturing residue must not date onto the in-study terminal month"
        );
        assert_eq!(
            manifest[3].interval_start, 20320101,
            "the maturing residue re-anchors a full k_max stages past the horizon (2032-01)"
        );
    }

    /// Without a declared post-study calendar, the terminal pool's maturing
    /// residue reads the sentinel rather than the in-study terminal month:
    /// its re-anchored target has no stage in the un-extended calendar.
    #[test]
    fn terminal_maturing_residue_stays_sentinel_without_a_post_study_calendar() {
        let system = system_1h_1ant_64monthly_lead2(None);
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![2],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(2)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 64],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            63,
        );

        assert_eq!(manifest[3].subindex, 1);
        assert_eq!(
            manifest[3].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "the maturing residue's re-anchored target has no stage in the un-extended calendar"
        );
    }

    // -- General correspondence and reachability invariance --

    /// For every `(stage_id, slot_idx)` combination over a fixture whose ring
    /// reaches both in-study and post-study targets, a live anticipated
    /// slot's `interval_start` equals `encode_slot_date` of the `start_date`
    /// of the unique delivery `m` the LP itself would latch into that slot at
    /// that stage — an oracle independent of the code under test: the unique
    /// `m > t` with `m < n_delivery`, `resolution.is_ready_at(m, t)`, and
    /// `global.commitment_hold_in_study_offset(0, m)` landing on `slot_idx`,
    /// or the sentinel when no such `m` exists.
    #[test]
    fn anticipated_slot_date_matches_the_resolved_physical_delivery_stage() {
        let start = chrono::NaiveDate::from_ymd_opt(2024, 7, 1).unwrap();
        let system = system_1h_1ant_3monthly_lead3(post_study_stages_from(start));
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![3],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(3)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);
        let study_stages: Vec<&Stage> = system.stages().iter().filter(|s| s.id >= 0).collect();
        let thermal = DeliveryCalendar::thermal(&system);
        let delivery_stages = extended_delivery_stages(&study_stages, thermal.post_study_stages());
        let n_delivery = global.n_delivery();
        let resolution = &global.anticipated_resolution.per_plant[0];

        let anticipated_plants = AnticipatedPlants::build(system.thermals());
        for stage_id in 0..3i32 {
            let manifest = build_stage_entity_manifest(
                &system,
                &global,
                &anticipated_plants,
                &projection,
                stage_id,
            );
            let current_stage_idx = study_stages
                .iter()
                .position(|s| s.id == stage_id)
                .expect("stage_id must resolve to a study stage");

            for slot_idx in 0..global.k_max {
                let slot = manifest
                    .iter()
                    .find(|s| {
                        s.entity_type == StateFamily::AnticipatedThermalState.code()
                            && s.subindex == slot_idx as u32
                    })
                    .expect("every ring slot_idx must own a manifest entry");
                let expected = (current_stage_idx + 1..n_delivery)
                    .find(|&m| {
                        resolution.is_ready_at(m, current_stage_idx)
                            && global.commitment_hold_in_study_offset(0, m) == slot_idx
                    })
                    .map_or(ENTITY_SLOT_DATE_SENTINEL, |m| {
                        encode_slot_date(delivery_stages[m].start_date)
                    });
                assert_eq!(
                    slot.interval_start, expected,
                    "stage {stage_id} slot {slot_idx} must match the independent latch-set oracle"
                );
            }
        }
    }

    /// A slot the LP does not latch at a given stage stays sentinel-dated at
    /// that stage — and only that stage: for the ℓ=1 plant, slot 0 is
    /// sentinel at stage 0 (not yet decided) but dated at stage 1 (its own
    /// deposit), and slot 1 is dated at stage 0 (its own deposit) but
    /// sentinel from stage 1 on (past `n_delivery`) — never a fixed
    /// `slot_idx >= k_i` bound independent of the stage.
    #[test]
    fn anticipated_slots_the_lp_does_not_latch_stay_sentinel() {
        let system = system_1h_2ant_monthly(3);
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![1, 2],
            AnticipatedResolution::resolve(
                &[LeadTime::Stages(1), LeadTime::Stages(2)],
                DeliveryAxis {
                    study_stage_hours: &[720.0; 3],
                    post_study_stage_hours: &[],
                },
            ),
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // (stage_id, subindex) -> expected interval_start for the ℓ=1 plant
        // (entity id 1); every other combination stays sentinel.
        let dated: [(i32, u32, i32); 2] = [(0, 1, 20240501), (1, 0, 20240601)];

        let anticipated_plants = AnticipatedPlants::build(system.thermals());
        for stage_id in 0..3i32 {
            let manifest = build_stage_entity_manifest(
                &system,
                &global,
                &anticipated_plants,
                &projection,
                stage_id,
            );
            for subindex in 0..2u32 {
                let expected = dated
                    .iter()
                    .find(|&&(s, i, _)| s == stage_id && i == subindex)
                    .map_or(ENTITY_SLOT_DATE_SENTINEL, |&(_, _, date)| date);
                let slot = manifest
                    .iter()
                    .find(|s| {
                        s.entity_type == StateFamily::AnticipatedThermalState.code()
                            && s.entity_id == 1
                            && s.subindex == subindex
                    })
                    .expect("the ℓ=1 plant must own this subindex slot");
                assert_eq!(
                    slot.interval_start, expected,
                    "stage {stage_id} slot {subindex}"
                );
            }
        }
    }

    // -- Ring-axis excision: dating maps through `physical_target` --

    /// With a fixed post-horizon window (a `LeadStages(7)` lead over
    /// `n_decision = 4` study stages derives a resolved ring depth `k_max =
    /// 4`, excising ring-axis targets `4..7`), the terminal-stage ring slots
    /// whose ring-axis residue search lands in the excised window date at
    /// their REAL physical post-study stage — never the excised stub the raw
    /// ring-axis index alone would name.
    #[test]
    fn date_ring_slots_in_excised_space_maps_through_physical_target() {
        let post_study = post_study_stages_from_months(&[
            (2024, 5),
            (2024, 6),
            (2024, 7),
            (2024, 8),
            (2024, 9),
            (2024, 10),
        ]);
        let system = system_1h_1ant_4monthly_lead7(post_study);

        let resolution = AnticipatedResolution::resolve(
            &[LeadTime::Stages(7)],
            DeliveryAxis {
                study_stage_hours: &[720.0; 10][..4],
                post_study_stage_hours: &[720.0; 10][4..],
            },
        );
        assert_eq!(
            resolution.anchored_depth(),
            4,
            "a lead-7 plant over 4 study stages must derive ring depth k_max=4"
        );
        let point = &resolution.per_plant[0];
        assert_eq!(
            point.ring_index(4),
            None,
            "m=4 sits inside the excised window"
        );
        assert_eq!(
            point.ring_index(5),
            None,
            "m=5 sits inside the excised window"
        );
        assert_eq!(
            point.ring_index(6),
            None,
            "m=6 sits inside the excised window"
        );
        assert_eq!(
            point.physical_target(4),
            7,
            "ring index 4 maps past the window to m=7"
        );
        assert_eq!(point.physical_target(5), 8);
        assert_eq!(point.physical_target(6), 9);

        let k_max = resolution.anchored_depth();
        let global = test_support::state_layout_with_transit_buckets_and_resolution(
            1,
            1,
            Vec::new(),
            vec![k_max],
            resolution,
        );
        let projection = CutStateProjection::new(&global, ALL_ENABLED);

        // Terminal study stage (index 3, 2024-04).
        let manifest = build_stage_entity_manifest(
            &system,
            &global,
            &AnticipatedPlants::build(system.thermals()),
            &projection,
            3,
        );
        let study_stages: Vec<&Stage> = system.stages().iter().filter(|s| s.id >= 0).collect();
        let thermal = DeliveryCalendar::thermal(&system);
        let delivery_stages = extended_delivery_stages(&study_stages, thermal.post_study_stages());

        // Layout N=1, L=1, A=1, k_max=4: storage j=0, lag j=1, anticipated j=2..6.
        assert_eq!(manifest.len(), 6);

        assert_eq!(manifest[2].subindex, 0);
        assert_eq!(
            manifest[2].interval_start,
            encode_slot_date(delivery_stages[7].start_date),
            "ring slot 0 (ring index 4) dates at the real physical target m=7 (2024-08), not \
             the excised 2024-05 stub"
        );
        assert_eq!(
            manifest[2].interval_end,
            encode_slot_date(delivery_stages[7].end_date)
        );

        assert_eq!(manifest[3].subindex, 1);
        assert_eq!(
            manifest[3].interval_start,
            encode_slot_date(delivery_stages[8].start_date),
            "ring slot 1 (ring index 5) dates at the real physical target m=8 (2024-09), not \
             the excised 2024-06 stub"
        );
        assert_eq!(
            manifest[3].interval_end,
            encode_slot_date(delivery_stages[8].end_date)
        );

        assert_eq!(manifest[4].subindex, 2);
        assert_eq!(
            manifest[4].interval_start,
            encode_slot_date(delivery_stages[9].start_date),
            "ring slot 2 (ring index 6) dates at the real physical target m=9 (2024-10), not \
             the excised 2024-07 stub"
        );
        assert_eq!(
            manifest[4].interval_end,
            encode_slot_date(delivery_stages[9].end_date)
        );

        // Ring slot 3's ring-axis target r=7 (slot_idx 3 at outgoing anchor
        // t_out=4, k_max=4) sits at n_decision+g=7, past the excised window's
        // far edge, so physical_target shifts it to m=10 — one past the
        // 10-stage extended calendar (n_delivery=10) — sentinel, not the
        // in-study terminal anchor a raw ring-axis reading might suggest.
        assert_eq!(manifest[5].subindex, 3);
        assert_eq!(
            manifest[5].interval_start, ENTITY_SLOT_DATE_SENTINEL,
            "ring slot 3 (ring index 7) maps past the extended calendar (m=10 >= n_delivery=10)"
        );
    }

    // -- states payloads and basis records on a branching graph --

    /// A 7-node binary tree mirroring `setup::tests::
    /// node_native_binary_tree_loads_and_constructs_node_graph`'s fixture:
    /// nodes 0/1/2 are internal and each own their own pool (0/1/2); leaves
    /// 3/4/5/6 share pool 3. `n_pools == 4 < nodes.len() == 7`.
    fn binary_tree_node_graph() -> NodeGraph {
        let opening = NodeOpenings {
            source: OpeningSource::Generated,
            offset: 0,
            len: 1,
            q: 1.0,
        };
        let node = |stage: usize, pool_id: usize| NodeRuntime {
            stage: StageIdx(stage),
            pool_id,
            openings: opening,
        };
        let edge = |child: usize| NodeSuccessor {
            child: NodePos(child),
            probability: 0.5,
        };
        NodeGraph::new(
            vec![
                NodeId(0),
                NodeId(1),
                NodeId(2),
                NodeId(3),
                NodeId(4),
                NodeId(5),
                NodeId(6),
            ]
            .into(),
            vec![
                node(0, 0),
                node(1, 1),
                node(1, 2),
                node(2, 3),
                node(2, 3),
                node(2, 3),
                node(2, 3),
            ]
            .into(),
            vec![
                vec![edge(1), edge(2)],
                vec![edge(3), edge(4)],
                vec![edge(5), edge(6)],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ]
            .into(),
            4,
            vec![StageIdx(0), StageIdx(1), StageIdx(1), StageIdx(2)],
        )
    }

    /// A degenerate one-node-per-stage chain: `pool_stage[t] == StageIdx(t)`.
    fn chain_node_graph(n_stages: usize) -> NodeGraph {
        let opening = NodeOpenings {
            source: OpeningSource::Generated,
            offset: 0,
            len: 1,
            q: 1.0,
        };
        NodeGraph::new(
            (0..n_stages as i32).map(NodeId).collect(),
            (0..n_stages)
                .map(|t| NodeRuntime {
                    stage: StageIdx(t),
                    pool_id: t,
                    openings: opening,
                })
                .collect(),
            (0..n_stages)
                .map(|t| {
                    if t + 1 < n_stages {
                        vec![NodeSuccessor {
                            child: NodePos(t + 1),
                            probability: 1.0,
                        }]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            n_stages,
            (0..n_stages).map(StageIdx).collect(),
        )
    }

    /// A one-slot manifest tagging `pool_id` into `entity_id`, so a payload's
    /// manifest can be traced back to the pool it came from.
    fn manifest_for_pool(pool_id: usize) -> Vec<EntitySlot> {
        vec![EntitySlot::storage(
            100 + i32::try_from(pool_id).unwrap(),
            true,
        )]
    }

    /// The states payloads come from the pools' trial-state store: a pool
    /// without a store writes none, a storing pool writes one payload keyed by
    /// its pool id, with its stored slots in ascending order, its own manifest
    /// and its sole owner's node id, or the sentinel for the shared leaf pool.
    #[test]
    fn states_payloads_come_from_each_storing_pool_in_slot_order() {
        use super::{build_pool_states_payloads, collect_stored_pool_states};
        use crate::cut::FutureCostFunction;

        let node_graph = binary_tree_node_graph();
        let stage_manifests: Vec<Vec<EntitySlot>> =
            (0..node_graph.n_pools).map(manifest_for_pool).collect();
        let mut fcf = FutureCostFunction::new(4, 1, 2, 4, &[0; 4]);
        fcf.pools[1].enable_trial_states();
        fcf.pools[3].enable_trial_states();
        // Stride 2 from iteration 0: slot = 2 * iteration + pass.
        for (iteration, pass, slot, state) in [(1, 1, 3, 7.0), (0, 0, 0, 3.0), (0, 1, 1, 5.0)] {
            fcf.pools[1].add_cut(NodeId(1), iteration, pass, 0.0, &[1.0]);
            fcf.pools[1].set_trial_state_for_test(slot, &[state]);
        }
        fcf.pools[2].add_cut(NodeId(2), 0, 0, 0.0, &[1.0]);
        fcf.pools[3].add_cut(NodeId(3), 0, 0, 0.0, &[1.0]);
        fcf.pools[3].set_trial_state_for_test(0, &[9.0]);

        let stored = collect_stored_pool_states(&fcf);
        let payloads = build_pool_states_payloads(&stored, &fcf, &stage_manifests, &node_graph);

        let pools: Vec<u32> = payloads.iter().map(|p| p.stage_id).collect();
        assert_eq!(
            pools,
            [1, 3],
            "one payload per storing pool, keyed by pool id"
        );
        let pool_1 = &payloads[0];
        assert_eq!(pool_1.slots, [0, 1, 3], "stored slots in ascending order");
        assert_eq!(pool_1.data, [3.0, 5.0, 7.0], "each row follows its slot");
        assert_eq!((pool_1.count, pool_1.state_dimension), (3, 1));
        assert_eq!(pool_1.node_id, 1, "the pool's sole owning node");
        assert_eq!(pool_1.entity_manifest[0].entity_id, 101);
        let pool_3 = &payloads[1];
        assert_eq!(
            pool_3.node_id, STAGE_STATES_NODE_ID_SENTINEL,
            "the shared leaf pool has no sole owner"
        );
        assert_eq!(pool_3.entity_manifest[0].entity_id, 103);
    }

    #[test]
    fn build_stage_basis_records_writes_each_basis_own_trailing_cut_row_count() {
        use super::{build_basis_store_entries, build_stage_basis_records, convert_basis_store};
        use crate::cut::FutureCostFunction;
        use crate::training::training::CheckpointBasisStore;
        use crate::workspace::CapturedBasis;
        use novomodelo_solver::{Basis, BasisStatus};

        let node_graph = binary_tree_node_graph(); // 7 nodes; pools 0/1/2 + shared 3

        let mut fcf = FutureCostFunction::new(4, 1, 1, 10, &[0; 4]);
        fcf.add_cut(NodeId(0), 0, 0, 0, 0.0, &[0.0]);
        fcf.add_cut(NodeId(0), 1, 0, 0, 0.0, &[0.0]);
        fcf.add_cut(NodeId(0), 2, 0, 0, 0.0, &[0.0]);
        fcf.add_cut(NodeId(0), 3, 0, 0, 0.0, &[0.0]);
        fcf.add_cut(NodeId(0), 3, 1, 0, 0.0, &[0.0]);

        let base_row_count = 3;
        let captured = |cut_rows: usize| CapturedBasis {
            basis: Basis {
                col_status: Vec::new(),
                row_status: vec![BasisStatus::Basic; base_row_count + cut_rows],
            },
            base_row_count,
            cut_row_slots: (0..cut_rows as u32).collect(),
            node_id: NodeId(0),
        };
        let mut bases = CheckpointBasisStore {
            nodes: (0..7)
                .map(|node| {
                    [0_u32, 2]
                        .into_iter()
                        .map(|scenario| (scenario, captured(node + 3 + scenario as usize)))
                        .collect()
                })
                .collect(),
            complete: true,
        };
        bases.nodes[6].clear();

        let statuses = convert_basis_store(&bases);
        let entries = build_basis_store_entries(&bases, &statuses);
        let records = build_stage_basis_records(&entries, 1).unwrap();

        assert_eq!(
            records.iter().map(|rec| rec.stage_id).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5],
            "one record per node holding a basis, carrying the node ordinal, not per pool"
        );
        for rec in &records {
            let node = rec.stage_id as usize;
            let pool_populated = fcf.pools[node_graph.nodes[NodePos(node)].pool_id].populated();
            assert_eq!(
                rec.entries.iter().map(|e| e.scenario).collect::<Vec<_>>(),
                [0, 2],
                "node {node}: one entry per stored scenario, ascending"
            );
            for (entry, (_, cb)) in rec.entries.iter().zip(&bases.nodes[node]) {
                let own_cut_rows = cb.basis.row_status.len() - cb.base_row_count;
                assert_ne!(
                    own_cut_rows, pool_populated,
                    "fixture: node {node}'s basis must not carry its pool's cut count"
                );
                assert_eq!(
                    entry.piece_row_slots,
                    cb.cut_row_slots.as_slice(),
                    "node {node} scenario {}: piece_row_slots must be the basis's own {own_cut_rows} \
                     trailing cut rows, not its pool's {pool_populated} populated cuts",
                    entry.scenario
                );
            }
        }
    }

    #[test]
    fn exported_loaded_cut_keeps_its_generating_iteration() {
        use super::{BindingCounters, build_stage_cut_records};
        use crate::cut::{CutPool, FutureCostFunction};
        use novomodelo_io::OwnedPolicyCutRecord;

        let loaded = OwnedPolicyCutRecord {
            slot_index: 0,
            iteration: 5,
            forward_pass_index: 1,
            intercept: 3.0,
            coefficients: vec![1.0],
            is_active: true,
            scored: false,
            active_count: None,
            last_active_iteration: None,
        };
        let mut fcf = FutureCostFunction::new(1, 1, 2, 4, &[0]);
        fcf.pools[0] = CutPool::new_with_warm_start(1, 2, 4, &[loaded]);

        let records = build_stage_cut_records(&fcf, BindingCounters::Omitted).unwrap();

        assert_eq!(records[0][0].iteration, 5);
        assert!(!records[0][0].scored, "a loaded cut is written unscored");
    }

    /// A generating iteration past the record's 32-bit field is a named error
    /// naming the pool and slot, never a truncated record.
    #[test]
    fn a_generating_iteration_past_32_bits_is_refused_not_truncated() {
        use super::{BindingCounters, build_stage_cut_records};
        use crate::cut::FutureCostFunction;

        let mut fcf = FutureCostFunction::new(2, 1, 1, 4, &[0; 2]);
        fcf.pools[1].add_cut(NodeId(1), 0, 0, 0.0, &[1.0]);
        fcf.pools[1].add_cut(NodeId(1), 1, 0, 0.0, &[1.0]);
        fcf.pools[1].set_iteration_generated_for_test(1, u64::from(u32::MAX) + 1);

        let err = build_stage_cut_records(&fcf, BindingCounters::Omitted)
            .expect_err("the iteration must not be truncated");
        let msg = err.to_string();
        assert!(
            msg.contains("pool 1 slot 1") && msg.contains("4294967296"),
            "the error names the pool, the slot and the iteration: {msg}"
        );
    }

    #[test]
    fn a_never_written_slot_is_not_exported() {
        use super::{BindingCounters, build_stage_cut_records, build_stage_cuts_payloads};
        use crate::cut::{CutPool, FutureCostFunction};

        let mut pool = CutPool::new(4, 1, 2, 0);
        pool.add_cut(NodeId(0), 0, 0, -5.0, &[0.0]);
        pool.add_cut(NodeId(0), 1, 0, -1.0, &[0.0]);
        pool.add_cut(NodeId(0), 1, 1, -3.0, &[0.0]);
        let mut fcf = FutureCostFunction::new(1, 1, 2, 4, &[0]);
        fcf.pools[0] = pool;
        let node_graph = chain_node_graph(1);

        let stage_records = build_stage_cut_records(&fcf, BindingCounters::Omitted).unwrap();
        let stage_manifests: Vec<Vec<EntitySlot>> = vec![Vec::new()];
        let payloads = build_stage_cuts_payloads(
            &fcf,
            &node_graph,
            &[0],
            &[chrono::NaiveDate::from_ymd_opt(2030, 1, 1).unwrap()],
            1_000_000.0,
            &stage_records,
            &stage_manifests,
        );

        let slots: Vec<u32> = stage_records[0].iter().map(|r| r.slot_index).collect();
        assert_eq!(slots, vec![0, 2, 3]);
        assert_eq!(payloads[0].populated_count, 3);
    }

    /// The K-fan study's checkpoint, written by its layout after two cuts went
    /// into every pool that takes cuts and the first of each bound, with
    /// `budget` the only possible reader of binding activity; returned with the
    /// setup it was written from.
    fn checkpoint_with_a_bound_cut(
        budget: Option<u32>,
    ) -> (
        crate::setup::StudySetup,
        novomodelo_io::output::policy::PolicyCheckpoint,
    ) {
        use crate::cut::SlotOrigin;
        use crate::policy::orchestration::{CheckpointLayout, CheckpointParams, CheckpointState};
        use crate::training::training::CheckpointBasisStore;

        let mut setup = test_support::k_fan_setup(2, 1, 4).setup;
        let system = test_support::k_fan_system(2, false);
        setup.inputs.cut_management.budget = budget;
        for pool in setup.fcf.pools.iter_mut().filter(|p| p.visit_stride > 0) {
            let coefficients = vec![1.0; pool.state_dimension];
            pool.add_cut(NodeId(0), 0, 0, -1.0, &coefficients);
            pool.add_cut(NodeId(0), 1, 0, -2.0, &coefficients);
            let first = (0..pool.populated())
                .find(|&slot| pool.role(slot).origin != SlotOrigin::Vacant)
                .unwrap();
            pool.record_binding(first, 3, 1);
        }

        let out = tempfile::tempdir().unwrap();
        let policy_dir = out.path().join("policy");
        std::fs::create_dir_all(&policy_dir).unwrap();
        CheckpointLayout::new(
            &setup,
            &system,
            CheckpointParams {
                max_iterations: 4,
                forward_passes: 1,
                seed: 0,
            },
        )
        .write(
            &policy_dir,
            &setup.fcf,
            &setup.inputs.node_graph,
            CheckpointState {
                iterations: 1,
                final_lb: 0.0,
                final_ub: 0.0,
                bases: &CheckpointBasisStore::default(),
                lower_bound_history: &[0.0],
            },
        )
        .unwrap();
        let checkpoint = novomodelo_io::read_policy_checkpoint(&policy_dir).unwrap();
        (setup, checkpoint)
    }

    /// A written record's counters and its slot's in-memory ones.
    struct PieceCounters {
        written: (Option<u64>, Option<u64>),
        held: (u64, u64),
    }

    fn piece_counters(
        setup: &crate::setup::StudySetup,
        checkpoint: &novomodelo_io::output::policy::PolicyCheckpoint,
    ) -> Vec<PieceCounters> {
        assert_eq!(checkpoint.stage_cuts.len(), setup.fcf.pools.len());
        setup
            .fcf
            .pools
            .iter()
            .zip(&checkpoint.stage_cuts)
            .flat_map(|(pool, written)| {
                written.cuts.iter().map(|record| {
                    let meta = pool.metadata(record.slot_index as usize);
                    PieceCounters {
                        written: (record.active_count, record.last_active_iteration),
                        held: (meta.active_count, meta.last_active_iter),
                    }
                })
            })
            .collect()
    }

    #[test]
    fn a_layout_with_a_budget_writes_both_counters_on_every_piece() {
        let (setup, checkpoint) = checkpoint_with_a_bound_cut(Some(1));
        assert!(checkpoint.metadata.producer.activity_counters);
        let pieces = piece_counters(&setup, &checkpoint);
        for piece in &pieces {
            assert_eq!(piece.written, (Some(piece.held.0), Some(piece.held.1)));
        }
        assert!(
            pieces.iter().any(|piece| piece.held.0 > 0),
            "some written piece must have bound"
        );
    }

    #[test]
    fn a_layout_without_a_reader_writes_no_counter() {
        let (setup, checkpoint) = checkpoint_with_a_bound_cut(None);
        assert!(!checkpoint.metadata.producer.activity_counters);
        let pieces = piece_counters(&setup, &checkpoint);
        assert!(pieces.iter().all(|piece| piece.written == (None, None)));
        assert!(
            pieces.iter().any(|piece| piece.held.0 > 0),
            "a piece that bound must still be written without counters"
        );
    }

    // -- build_stage_cuts_payloads: priced_state_date stamping --

    #[test]
    fn stage_cuts_payload_stamps_owning_stage_end_date() {
        use super::{BindingCounters, build_stage_cut_records, build_stage_cuts_payloads};
        use crate::cut::FutureCostFunction;

        let node_graph = chain_node_graph(3);
        let fcf = FutureCostFunction::new(3, 1, 1, 10, &[0; 3]);
        let stage_records = build_stage_cut_records(&fcf, BindingCounters::Omitted).unwrap();
        let stage_manifests: Vec<Vec<EntitySlot>> = vec![Vec::new(); 3];
        let study_stage_ids = vec![0, 1, 2];
        let study_stage_end_dates = vec![
            chrono::NaiveDate::from_ymd_opt(2031, 10, 1).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2031, 12, 1).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2032, 1, 1).unwrap(),
        ];

        let payloads = build_stage_cuts_payloads(
            &fcf,
            &node_graph,
            &study_stage_ids,
            &study_stage_end_dates,
            1_000_000.0,
            &stage_records,
            &stage_manifests,
        );

        assert_eq!(payloads[0].priced_state_date, 20_311_001);
        assert_eq!(
            payloads[1].priced_state_date, 20_311_201,
            "pool 1's priced_state_date must be its owning stage's exclusive end_date, \
             YYYYMMDD-encoded"
        );
        assert_eq!(payloads[2].priced_state_date, 20_320_101);
    }

    /// On a branching graph, pool 2's own ordinal is stage-shaped `2`, but its
    /// OWNING stage is 1 (`pool_stage[2] == StageIdx(1)`, shared with pool 1's
    /// owner). Reading `study_stage_end_dates[2]` instead of
    /// `study_stage_end_dates[pool_stage[2]]` is the forbidden pool-ordinal path
    /// this test distinguishes.
    #[test]
    fn stage_cuts_payload_priced_date_resolves_through_pool_stage_on_branching_graph() {
        use super::{BindingCounters, build_stage_cut_records, build_stage_cuts_payloads};
        use crate::cut::FutureCostFunction;

        let node_graph = binary_tree_node_graph(); // 4 pools; pool_stage = [0, 1, 1, 2]
        let fcf = FutureCostFunction::new(4, 1, 1, 10, &[0; 4]);
        let stage_records = build_stage_cut_records(&fcf, BindingCounters::Omitted).unwrap();
        let stage_manifests: Vec<Vec<EntitySlot>> = vec![Vec::new(); 4];
        let study_stage_ids = vec![0, 1, 2];
        let study_stage_end_dates = vec![
            chrono::NaiveDate::from_ymd_opt(2030, 1, 1).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2030, 2, 1).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2030, 3, 1).unwrap(),
        ];

        let payloads = build_stage_cuts_payloads(
            &fcf,
            &node_graph,
            &study_stage_ids,
            &study_stage_end_dates,
            1_000_000.0,
            &stage_records,
            &stage_manifests,
        );

        assert_eq!(
            payloads.len(),
            4,
            "one payload per pool; n_pools (4) > n_stages (3)"
        );
        assert_eq!(
            payloads[0].priced_state_date, 20_300_101,
            "pool 0 owns stage 0"
        );
        assert_eq!(
            payloads[1].priced_state_date, 20_300_201,
            "pool 1 owns stage 1"
        );
        assert_eq!(
            payloads[2].priced_state_date, 20_300_201,
            "pool 2 owns stage 1, not stage 2 — its own pool ordinal must not be read"
        );
        assert_eq!(
            payloads[3].priced_state_date, 20_300_301,
            "the shared leaf pool 3 owns the terminal stage 2"
        );
    }

    #[test]
    fn stage_cuts_payload_unresolvable_pool_stage_keeps_both_sentinels() {
        use super::{
            BindingCounters, STAGE_CUTS_GRAPH_STAGE_ID_SENTINEL,
            STAGE_CUTS_PRICED_STATE_DATE_SENTINEL, build_stage_cut_records,
            build_stage_cuts_payloads,
        };
        use crate::cut::FutureCostFunction;

        let node_graph = NodeGraph::new(
            vec![NodeId(0)].into(),
            vec![NodeRuntime {
                stage: StageIdx(5),
                pool_id: 0,
                openings: NodeOpenings {
                    source: OpeningSource::Generated,
                    offset: 0,
                    len: 1,
                    q: 1.0,
                },
            }]
            .into(),
            vec![Vec::new()].into(),
            1,
            vec![StageIdx(5)],
        );
        let fcf = FutureCostFunction::new(1, 1, 1, 10, &[0]);
        let stage_records = build_stage_cut_records(&fcf, BindingCounters::Omitted).unwrap();
        let stage_manifests: Vec<Vec<EntitySlot>> = vec![Vec::new(); 1];
        let study_stage_ids = vec![0, 1]; // len 2; pool_stage[0] == 5 is out of range
        let study_stage_end_dates = vec![
            chrono::NaiveDate::from_ymd_opt(2030, 1, 1).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2030, 2, 1).unwrap(),
        ];

        let payloads = build_stage_cuts_payloads(
            &fcf,
            &node_graph,
            &study_stage_ids,
            &study_stage_end_dates,
            1_000_000.0,
            &stage_records,
            &stage_manifests,
        );

        assert_eq!(
            payloads[0].graph_stage_id, STAGE_CUTS_GRAPH_STAGE_ID_SENTINEL,
            "an out-of-range pool_stage must fall back to the graph_stage_id sentinel"
        );
        assert_eq!(
            payloads[0].priced_state_date, STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
            "the two sentinel fallbacks must agree: an out-of-range pool_stage keeps \
             priced_state_date at its sentinel too"
        );
    }

    /// A weekly stage's exclusive `end_date` (2031-11-10, not month-aligned)
    /// must stamp `priced_state_date` at its own day — `year_month_day_anchor`
    /// would truncate it to `20311101`, colliding it with a sibling weekly
    /// pool ending earlier in the same month.
    #[test]
    fn stage_cuts_payload_priced_state_date_keeps_the_stage_end_day() {
        use super::{BindingCounters, build_stage_cut_records, build_stage_cuts_payloads};
        use crate::cut::FutureCostFunction;

        let node_graph = chain_node_graph(1);
        let fcf = FutureCostFunction::new(1, 1, 1, 10, &[0; 1]);
        let stage_records = build_stage_cut_records(&fcf, BindingCounters::Omitted).unwrap();
        let stage_manifests: Vec<Vec<EntitySlot>> = vec![Vec::new(); 1];
        let study_stage_ids = vec![0];
        let study_stage_end_dates = vec![chrono::NaiveDate::from_ymd_opt(2031, 11, 10).unwrap()];

        let payloads = build_stage_cuts_payloads(
            &fcf,
            &node_graph,
            &study_stage_ids,
            &study_stage_end_dates,
            1_000_000.0,
            &stage_records,
            &stage_manifests,
        );

        assert_eq!(
            payloads[0].priced_state_date, 20_311_110,
            "a weekly stage's exclusive end_date must keep its own day, not truncate to day 01"
        );
    }

    #[test]
    fn year_month_day_anchor_same_month_dates_are_equal() {
        let weekly_stage_start = chrono::NaiveDate::from_ymd_opt(2026, 9, 5).unwrap();
        let monthly_stage_start = chrono::NaiveDate::from_ymd_opt(2026, 9, 1).unwrap();

        assert_eq!(year_month_day_anchor(weekly_stage_start), 20260901);
        assert_eq!(year_month_day_anchor(monthly_stage_start), 20260901);
    }

    #[test]
    fn year_month_day_anchor_always_normalizes_to_day_01() {
        let dates = [
            chrono::NaiveDate::from_ymd_opt(2024, 1, 15).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2025, 6, 30).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2026, 12, 1).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2027, 2, 28).unwrap(),
        ];

        for date in dates {
            assert_eq!(year_month_day_anchor(date) % 100, 1);
        }
    }

    // ── reserve_boundary_inflow_lag_slots ────────────────────────────────────

    /// A depth-2 reservation over a 2-storage manifest inserts the lag block in
    /// canonical lag-major / 1-based-subindex order immediately after storage,
    /// preserving the trailing (anticipated) slots, and places each keyed
    /// `pi_qafl` at its `(hydro, depth)` position with `0.0` elsewhere.
    #[test]
    fn reserve_inserts_canonical_lag_block_after_storage_and_places_coefficients() {
        // storage(h1), storage(h2), anticipated(t9)
        let manifest = vec![
            EntitySlot::storage(1, true),
            EntitySlot::storage(2, false),
            anticipated_slot(9, 0),
        ];
        // One cut: storage coeffs [s1, s2, a9]; lag coeffs keyed by hydro.
        let cut_coefficients = vec![vec![10.0, 20.0, 99.0]];
        let mut keyed: HashMap<i32, Vec<f64>> = HashMap::new();
        keyed.insert(1, vec![1.1, 1.2]); // hydro 1: depth1=1.1, depth2=1.2
        keyed.insert(2, vec![2.1]); // hydro 2: depth1=2.1, depth2 defaults 0.0
        let cut_lag = vec![keyed];

        let out = reserve_boundary_inflow_lag_slots(&manifest, &cut_coefficients, &cut_lag, 2)
            .expect("reservation succeeds");

        // Manifest: 2 storage + (2 hydros × 2 depths) lag + 1 anticipated = 7.
        assert_eq!(out.state_dimension, 7);
        assert_eq!(out.manifest.len(), 7);
        assert_eq!(
            out.manifest[0].entity_type,
            StateFamily::HydroStorage.code()
        );
        assert_eq!(
            out.manifest[1].entity_type,
            StateFamily::HydroStorage.code()
        );

        // Lag block, lag-major: (h1,d1),(h2,d1),(h1,d2),(h2,d2); subindex = depth.
        let expected_lag = [(1, 1u32, true), (2, 1, false), (1, 2, true), (2, 2, false)];
        for (i, (id, subindex, active)) in expected_lag.into_iter().enumerate() {
            let slot = &out.manifest[2 + i];
            assert_eq!(slot.entity_type, StateFamily::HydroInflowLag.code());
            assert_eq!(slot.entity_id, id, "lag slot {i} hydro id");
            assert_eq!(slot.subindex, subindex, "lag slot {i} 1-based depth");
            assert_eq!(
                slot.was_active, active,
                "lag slot {i} inherits storage was_active"
            );
            assert_eq!(slot.interval_start, ENTITY_SLOT_DATE_SENTINEL);
        }

        // Trailing anticipated slot survives unchanged, now at index 6.
        assert_eq!(
            out.manifest[6].entity_type,
            StateFamily::AnticipatedThermalState.code()
        );
        assert_eq!(out.manifest[6].entity_id, 9);

        // Coefficients: storage[..2] ++ lag_block ++ tail; lag block in the same
        // lag-major order: (h1,d1)=1.1,(h2,d1)=2.1,(h1,d2)=1.2,(h2,d2)=0.0.
        assert_eq!(out.coefficients.len(), 1);
        assert_eq!(
            out.coefficients[0],
            vec![10.0, 20.0, 1.1, 2.1, 1.2, 0.0, 99.0]
        );
    }

    /// The written lag slots' `(entity_type, entity_id, subindex)` identity is
    /// exactly what `boundary_cut_lag_depth`/reconciliation match on: the
    /// deepest `HydroInflowLag` subindex equals the declared depth.
    #[test]
    fn reserve_self_describes_the_declared_depth() {
        let manifest = vec![EntitySlot::storage(1, true), EntitySlot::storage(2, true)];
        let cut_coefficients = vec![vec![1.0, 2.0]];
        let cut_lag = vec![HashMap::new()];

        let out = reserve_boundary_inflow_lag_slots(&manifest, &cut_coefficients, &cut_lag, 12)
            .expect("reservation succeeds");

        let max_lag_subindex = out
            .manifest
            .iter()
            .filter(|s| s.entity_type == StateFamily::HydroInflowLag.code())
            .map(|s| s.subindex)
            .max()
            .expect("lag slots exist");
        assert_eq!(max_lag_subindex, 12);
        // 2 storage + 2 hydros × 12 depths = 26.
        assert_eq!(out.state_dimension, 26);
    }

    /// A keyed `pi_qafl` for a hydro with no storage slot is unplaceable — the
    /// write fails rather than silently dropping the term.
    #[test]
    fn reserve_rejects_coefficient_for_unknown_hydro() {
        let manifest = vec![EntitySlot::storage(1, true)];
        let cut_coefficients = vec![vec![1.0]];
        let mut keyed: HashMap<i32, Vec<f64>> = HashMap::new();
        keyed.insert(7, vec![0.5]); // hydro 7 has no storage slot
        let cut_lag = vec![keyed];

        let err = reserve_boundary_inflow_lag_slots(&manifest, &cut_coefficients, &cut_lag, 2)
            .expect_err("unplaceable term must reject");
        assert!(
            format!("{err}").contains("hydro 7"),
            "error names the unplaceable hydro: {err}"
        );
    }

    /// A keyed coefficient vector deeper than the declared depth is unplaceable.
    #[test]
    fn reserve_rejects_depth_beyond_declared() {
        let manifest = vec![EntitySlot::storage(1, true)];
        let cut_coefficients = vec![vec![1.0]];
        let mut keyed: HashMap<i32, Vec<f64>> = HashMap::new();
        keyed.insert(1, vec![0.1, 0.2, 0.3]); // depth 3 > N=2
        let cut_lag = vec![keyed];

        let err = reserve_boundary_inflow_lag_slots(&manifest, &cut_coefficients, &cut_lag, 2)
            .expect_err("depth beyond N must reject");
        assert!(format!("{err}").contains("exceeding"), "{err}");
    }

    /// A manifest with no leading storage block cannot key lag slots.
    #[test]
    fn reserve_rejects_manifest_without_leading_storage() {
        let manifest = vec![anticipated_slot(9, 0)];
        let cut_coefficients = vec![vec![1.0]];
        let cut_lag = vec![HashMap::new()];

        let err = reserve_boundary_inflow_lag_slots(&manifest, &cut_coefficients, &cut_lag, 1)
            .expect_err("no leading storage must reject");
        assert!(format!("{err}").contains("HydroStorage"), "{err}");
    }

    /// A coefficient vector whose length disagrees with the manifest cannot be
    /// positionally aligned for insertion.
    #[test]
    fn reserve_rejects_coefficient_manifest_length_mismatch() {
        let manifest = vec![EntitySlot::storage(1, true), EntitySlot::storage(2, true)];
        let cut_coefficients = vec![vec![1.0]]; // len 1, manifest len 2
        let cut_lag = vec![HashMap::new()];

        let err = reserve_boundary_inflow_lag_slots(&manifest, &cut_coefficients, &cut_lag, 1)
            .expect_err("length mismatch must reject");
        assert!(format!("{err}").contains("positionally aligned"), "{err}");
    }

    /// `inflow_lag_depth == 0` is a misuse: the caller reserves only for a
    /// positive depth (the absent/zero case is the byte-identical no-op path).
    #[test]
    fn reserve_rejects_zero_depth() {
        let manifest = vec![EntitySlot::storage(1, true)];
        let cut_coefficients = vec![vec![1.0]];
        let cut_lag = vec![HashMap::new()];

        assert!(
            reserve_boundary_inflow_lag_slots(&manifest, &cut_coefficients, &cut_lag, 0).is_err()
        );
    }
}
