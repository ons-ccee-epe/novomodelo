//! Resolves the stage-LP builder's study inputs once, in setup:
//! [`resolve_lp_build_inputs`] is the single derivation of every
//! [`LpBuildInputs`] field.

use std::collections::{BTreeMap, HashMap, HashSet};

use novomodelo_core::scenario::LoadModel;
use novomodelo_core::{EntityId, Hydro, ResolvedBounds, System, TailraceFlowInfluence};
#[cfg(any(test, feature = "test-support"))]
use novomodelo_core::{Stage, StageId};
#[cfg(any(test, feature = "test-support"))]
use novomodelo_stochastic::normal::precompute::PrecomputedNormal;
#[cfg(any(test, feature = "test-support"))]
use novomodelo_stochastic::par::precompute::PrecomputedPar;

use crate::block_clock::BlockClock;
#[cfg(any(test, feature = "test-support"))]
use crate::error::SddpError;
#[cfg(any(test, feature = "test-support"))]
use crate::hydro_models::EvaporationModelSet;
use crate::hydro_models::{ProductionModelSet, ResolvedProductionModel};
#[cfg(any(test, feature = "test-support"))]
use crate::inflow_method::InflowNonNegativityMethod;
use crate::lp::builder::{LpBuildInputs, ResolvedTailraceLateral, has_filling_target};
#[cfg(any(test, feature = "test-support"))]
use crate::lp::builder::{StageTemplates, build_stage_templates};
#[cfg(any(test, feature = "test-support"))]
use crate::lp::indexer::StateSpace;
use crate::lp::indexer::{EntityPositions, HydroCellIndex, HydroSys, StudyDimensions};
use crate::policy::resolved_generic_coefficients::ResolvedGenericCoefficients;
use crate::resolved_parameters::ResolvedParameters;
use crate::time_value::TimeValue;
#[cfg(any(test, feature = "test-support"))]
use crate::time_value::{DeliveryCalendar, WaterDeliveryBasis};

use super::filling_seeds_hm3;

/// Per-stage filling targets `(hydro_idx, stage_id) → V_target` \[hm³\]: the seed
/// plus the `ζ·rate` accumulated over the Filling stages so far, each stored value
/// clipped at its stage's `min_storage_hm3` (never the running sum), none anchored
/// at `entry_stage_id − 1`; inputs read by stage index, `BTreeMap` for canonical order.
pub(crate) fn build_filling_v_target(
    hydros: &[Hydro],
    bounds: &ResolvedBounds,
    seeds_hm3: &[f64],
    study_stage_ids: &[i32],
    stage_zetas: &[f64],
) -> BTreeMap<(usize, i32), f64> {
    debug_assert_eq!(seeds_hm3.len(), hydros.len());
    let mut v_target: BTreeMap<(usize, i32), f64> = BTreeMap::new();
    for (h_idx, hydro) in hydros.iter().enumerate() {
        let mut filled_hm3 = seeds_hm3[h_idx];
        for (stage_idx, &stage_id) in study_stage_ids.iter().enumerate() {
            if !has_filling_target(hydro, stage_id) {
                continue;
            }
            let stage_bounds = bounds.hydro_bounds(h_idx, stage_idx);
            filled_hm3 += stage_zetas[stage_idx] * stage_bounds.filling_min_rate_m3s;
            v_target.insert(
                (h_idx, stage_id),
                filled_hm3.min(stage_bounds.min_storage_hm3),
            );
        }
    }
    v_target
}

/// [`build_filling_v_target`] over `system`'s own study stages and filling seeds.
fn resolve_filling_v_target(system: &System) -> BTreeMap<(usize, i32), f64> {
    let study_stages: Vec<_> = system.stages().iter().filter(|s| s.id >= 0).collect();
    let study_stage_ids: Vec<i32> = study_stages.iter().map(|s| s.id).collect();
    let stage_zetas: Vec<f64> = study_stages
        .iter()
        .map(|s| BlockClock::new(s).zeta())
        .collect();
    let seeds_hm3: Vec<f64> = filling_seeds_hm3(system)
        .into_iter()
        .map(|seed| seed.unwrap_or(0.0))
        .collect();
    build_filling_v_target(
        system.hydros(),
        system.bounds(),
        &seeds_hm3,
        &study_stage_ids,
        &stage_zetas,
    )
}

/// Declared load-balance rows for buses outside `load_ids`: the load models of
/// the loads that are not noise members, then the rows of the load series as
/// zero-deviation models, in series order. A member bus has no row here: its
/// template row is `0` and every solve patches it through `StageSolvePrep`'s
/// load patch.
///
/// The series rows are synthesized into this resolved view only, never in the
/// `System`, the io layer or the postcard wire format, which keep the series as
/// its own table. A load declared in both the series and the load models, or a
/// noise member in the series, is refused by the io layer; here it fails a
/// debug assertion.
fn resolve_deterministic_load_models(system: &System, load_ids: &[EntityId]) -> Vec<LoadModel> {
    let member_ids: HashSet<EntityId> = load_ids.iter().copied().collect();
    let mut models: Vec<LoadModel> = system
        .load_models()
        .iter()
        .filter(|lm| !member_ids.contains(&lm.load_id))
        .cloned()
        .collect();
    models.extend(system.load_series().iter().map(|row| LoadModel {
        load_id: row.load_id,
        stage_id: row.stage_id,
        mean_mw: row.value_mw,
        std_mw: 0.0,
    }));
    debug_assert_eq!(
        first_repeated_load_stage(&models),
        None,
        "a load is declared twice for one stage in the load models and the load series (load id, stage id)"
    );
    debug_assert_eq!(
        system
            .load_series()
            .iter()
            .map(|row| row.load_id)
            .find(|id| member_ids.contains(id)),
        None,
        "a load noise member is declared in the load series"
    );
    models
}

fn first_repeated_load_stage(models: &[LoadModel]) -> Option<(EntityId, i32)> {
    let mut seen = HashSet::with_capacity(models.len());
    models
        .iter()
        .map(|lm| (lm.load_id, lm.stage_id))
        .find(|key| !seen.insert(*key))
}

/// The bus-slice position of the bus each of `load_ids` is served at, in
/// `load_ids`' own (`EntityId`-sorted) order.
fn resolve_load_bus_indices(
    system: &System,
    positions: &EntityPositions,
    load_ids: &[EntityId],
) -> Vec<usize> {
    load_ids
        .iter()
        .filter_map(|id| {
            let load = system.load(*id);
            debug_assert!(
                load.is_some(),
                "load noise member {id} names no declared load"
            );
            positions.bus(load?.bus_id)
        })
        .collect()
}

/// Target hydro ID → system indices of hydros diverting to it, in
/// hydro-slice order.
fn resolve_diversion_upstream(hydros: &[Hydro]) -> HashMap<EntityId, Vec<usize>> {
    let mut diversion_upstream: HashMap<EntityId, Vec<usize>> = HashMap::new();
    for (h_idx, hydro) in hydros.iter().enumerate() {
        if let Some(ref div) = hydro.diversion {
            diversion_upstream
                .entry(div.downstream_id)
                .or_default()
                .push(h_idx);
        }
    }
    diversion_upstream
}

/// Each hydro's tailrace-flow terms with influencing plants resolved to
/// system indices, one record per hydro in slice order.
///
/// An id naming no hydro is skipped: the loader refuses it before setup.
pub(crate) fn resolve_tailrace_lateral(hydros: &[Hydro]) -> Vec<ResolvedTailraceLateral> {
    // The slice is ordered by (operational_start_date, id), not by id alone.
    let index_of: HashMap<EntityId, usize> = hydros
        .iter()
        .enumerate()
        .map(|(h_idx, hydro)| (hydro.id, h_idx))
        .collect();
    let resolve = |influences: &[TailraceFlowInfluence]| -> Vec<(HydroSys, f64)> {
        let resolved: Vec<(HydroSys, f64)> = influences
            .iter()
            .filter_map(|influence| {
                index_of
                    .get(&influence.hydro_id)
                    .map(|&h_idx| (HydroSys::new(h_idx), influence.factor))
            })
            .collect();
        debug_assert_eq!(
            resolved.len(),
            influences.len(),
            "a tailrace influence names no hydro"
        );
        resolved
    };
    hydros
        .iter()
        .map(|hydro| {
            let flow = &hydro.tailrace_flow;
            ResolvedTailraceLateral {
                own_outflow_factor: flow.own_outflow_factor,
                outflow: resolve(&flow.outflow_influences),
                incremental_inflow: resolve(&flow.incremental_inflow_influences),
            }
        })
        .collect()
}

/// Per-stage hydro productivities (MW per m³/s), over `(0..n_study) ×
/// (0..n_hydros)`; FPHA hydros carry `0.0`.
fn resolve_hydro_productivities_per_stage(
    n_study: usize,
    n_hydros: usize,
    production_models: &ProductionModelSet,
) -> Vec<Vec<f64>> {
    (0..n_study)
        .map(|s| {
            (0..n_hydros)
                .map(|h| match production_models.model(h, s) {
                    ResolvedProductionModel::ConstantProductivity { productivity } => *productivity,
                    ResolvedProductionModel::Fpha { .. } => 0.0,
                })
                .collect()
        })
        .collect()
}

/// Resolve every [`LpBuildInputs`] field once, so the stage-LP builder
/// consumes already-resolved input instead of re-deriving it per stage.
/// `load_ids` is the stochastic owner's load-noise membership list (the
/// caller's single authority — this function resolves no membership of its
/// own). `study_dims`/`time_value`/`hydro_cell_index`/`resolved_parameters`/
/// `resolved_generic_coefficients` are borrowed through unchanged, from the
/// same `resolve_stage_data` step that built them.
pub(crate) fn resolve_lp_build_inputs<'a>(
    system: &System,
    load_ids: &[EntityId],
    production_models: &ProductionModelSet,
    study_dims: &'a StudyDimensions,
    time_value: &'a TimeValue,
    hydro_cell_index: &'a HydroCellIndex,
    resolved_parameters: &'a ResolvedParameters,
    resolved_generic_coefficients: &'a ResolvedGenericCoefficients,
) -> LpBuildInputs<'a> {
    let n_study = system.stages().iter().filter(|s| s.id >= 0).count();
    let positions = EntityPositions::build(system);
    LpBuildInputs {
        load_bus_indices: resolve_load_bus_indices(system, &positions, load_ids),
        positions,
        filling_v_target: resolve_filling_v_target(system),
        deterministic_load_models: resolve_deterministic_load_models(system, load_ids),
        diversion_upstream: resolve_diversion_upstream(system.hydros()),
        tailrace_lateral: resolve_tailrace_lateral(system.hydros()),
        hydro_productivities_per_stage: resolve_hydro_productivities_per_stage(
            n_study,
            system.hydros().len(),
            production_models,
        ),
        study_dims,
        time_value,
        hydro_cell_index,
        resolved_parameters,
        resolved_generic_coefficients,
    }
}

/// The in-sample load-noise membership list, for a caller with no stochastic
/// context to resolve it from directly ([`build_stage_templates_resolving_layout`]).
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn resolve_in_sample_load_ids(system: &System) -> Vec<EntityId> {
    system.load_noise_member_ids(novomodelo_core::scenario::SamplingScheme::InSample)
}

/// Test/integration-only convenience wrapper over [`build_stage_templates`]:
/// resolves the state layout and bucket topology from `system`/`par_lp`
/// through the same setup entry point production uses
/// ([`super::resolve_state_and_topology`]), then delegates. Production
/// (`StudySetup`) always threads its own already-resolved
/// `StateSpace`/`per_stage_mask` directly through `build_stage_templates`
/// instead — this wrapper exists so test call sites that build templates from
/// a bare system do not each need to resolve the layout themselves.
///
/// # Errors
///
/// Propagates [`super::resolve_state_and_topology`]'s `LeadTime` fan-out
/// rejection; [`SddpError::Validation`] on a generic-constraint coefficient or
/// bound that references an unresolved parameter or resolves to a non-finite
/// value; [`SddpError::LpIndexOverflow`] when a stage LP does not fit the solver's
/// `i32` indices.
#[cfg(any(test, feature = "test-support"))]
pub fn build_stage_templates_resolving_layout(
    system: &System,
    inflow_method: InflowNonNegativityMethod,
    par_lp: &PrecomputedPar,
    normal_lp: &PrecomputedNormal,
    production_models: &ProductionModelSet,
    evaporation_models: &EvaporationModelSet,
    resolved_parameters: &ResolvedParameters,
) -> Result<StageTemplates, SddpError> {
    let thermal = DeliveryCalendar::thermal(system);
    let basis = WaterDeliveryBasis::of(system);
    let water = DeliveryCalendar::water(system, basis);
    let (topology, layout) =
        super::resolve_state_and_topology(system, &thermal, &water, basis, par_lp, None, false)?;
    let hydro_cell_index = HydroCellIndex::build(system.hydros());
    let stages: Vec<Stage> = system
        .stages()
        .iter()
        .filter(|s| s.id >= 0)
        .cloned()
        .collect();
    let (downstream_par_order, _) = super::resolve_stage_lag_transitions(
        &stages,
        par_lp,
        system.policy_graph().season_map.as_ref(),
    );
    let study_dims = super::build_study_dimensions(
        system,
        inflow_method,
        layout.anticipated_plants.clone(),
        downstream_par_order,
    );
    let time_value = TimeValue::from_system(system, &study_dims.anticipated_plants, thermal);
    let study_stage_ids: Vec<StageId> = stages.iter().map(|s| StageId(s.id)).collect();
    let stage_block_counts: Vec<usize> = stages.iter().map(|s| s.blocks.len()).collect();
    let resolved_generic_coefficients = ResolvedGenericCoefficients::build(
        system.generic_constraints(),
        resolved_parameters,
        &study_stage_ids,
        &stage_block_counts,
    )
    .map_err(|e| SddpError::Validation(e.to_string()))?;
    let inputs = resolve_lp_build_inputs(
        system,
        &resolve_in_sample_load_ids(system),
        production_models,
        &study_dims,
        &time_value,
        &hydro_cell_index,
        resolved_parameters,
        &resolved_generic_coefficients,
    );
    debug_assert_eq!(
        normal_lp.n_entities(),
        inputs.load_bus_indices.len(),
        "load noise model and LP disagree on the stochastic load buses"
    );
    build_stage_templates(
        system,
        par_lp,
        production_models,
        evaporation_models,
        &layout.state,
        &topology,
        inputs,
    )
}

/// The [`StateSpace`] [`build_stage_templates_resolving_layout`] builds its
/// templates against.
///
/// # Errors
///
/// As [`build_stage_templates_resolving_layout`].
#[cfg(any(test, feature = "test-support"))]
pub fn resolved_state_layout(
    system: &System,
    par_lp: &PrecomputedPar,
) -> Result<StateSpace, SddpError> {
    let thermal = DeliveryCalendar::thermal(system);
    let basis = WaterDeliveryBasis::of(system);
    let water = DeliveryCalendar::water(system, basis);
    let (_, layout) =
        super::resolve_state_and_topology(system, &thermal, &water, basis, par_lp, None, false)?;
    Ok(layout.state)
}

#[cfg(test)]
mod tests {
    use chrono::NaiveDate;
    use std::collections::BTreeMap;

    use novomodelo_core::entities::hydro::HydroPenalties;
    use novomodelo_core::scenario::{LoadModel, LoadSeriesRow, SamplingScheme};
    use novomodelo_core::test_support::{LoadSpec, make_load};
    use novomodelo_core::{
        EntityId, ExternalLoadRow, FillingConfig, Hydro, HydroStorage, InitialConditions,
        ResolvedBounds, System, SystemBuilder, TailraceFlow, TailraceFlowInfluence,
    };

    use super::{
        build_filling_v_target, resolve_deterministic_load_models, resolve_filling_v_target,
        resolve_load_bus_indices, resolve_tailrace_lateral,
    };
    use crate::block_clock::{BlockClock, M3S_TO_HM3};
    use crate::lp::builder::ResolvedTailraceLateral;
    use crate::lp::indexer::{EntityPositions, HydroSys};
    use crate::test_support::build_with_resolved_tables;
    use crate::test_support::builders::{self, BusSpec, HydroSpec, StageSpec};

    // Deliberately non-binding, not an install capacity: the mirror group copies
    // this value and every cell column bound sums against it, so a realistic
    // number caps the cells below what `vtarget_bounds`-derived resolved
    // bounds resolve to.
    const FIXTURE_NONBINDING_MAX_TURBINED_M3S: f64 = 1_000_000.0;

    /// A single non-cascade hydro carrying a `FillingConfig`
    /// (`start_stage_id`/`entry_stage_id`), used by the `build_filling_v_target`
    /// tests. All other fields are inert.
    fn vtarget_filling_hydro(id: i32, start: i32, entry: i32) -> Hydro {
        builders::make_hydro(
            EntityId(id),
            HydroSpec {
                name: format!("H{id}"),
                bus_id: EntityId(1),
                entry_stage_id: Some(entry),
                max_storage_hm3: 100.0,
                max_turbined_m3s: FIXTURE_NONBINDING_MAX_TURBINED_M3S,
                max_generation_mw: 1_000_000.0,
                filling: Some(FillingConfig {
                    start_stage_id: start,
                    filling_min_rate_m3s: 0.0,
                }),
                penalties: HydroPenalties::uniform(0.0),
                ..HydroSpec::default()
            },
        )
    }

    /// A `ResolvedBounds` table for one hydro across `n_stages` stages, with every
    /// stage's `min_storage_hm3` and `filling_min_rate_m3s` set to the given values.
    fn vtarget_bounds(n_stages: usize, min_storage: f64, rate: f64) -> ResolvedBounds {
        let probe = SystemBuilder::new()
            .hydros(vec![builders::make_hydro(
                EntityId(0),
                HydroSpec {
                    max_storage_hm3: 200.0,
                    max_turbined_m3s: 100.0,
                    max_generation_mw: 250.0,
                    ..HydroSpec::default()
                },
            )])
            .stages(
                (0..n_stages)
                    .map(|s| builders::make_stage(s, StageSpec::default()))
                    .collect(),
            )
            .build()
            .expect("probe system builds");
        let (mut bounds, _) = crate::test_support::resolved_tables(&probe);
        for stage_idx in 0..n_stages {
            let hb = bounds.hydro_bounds_mut(0, stage_idx);
            hb.min_storage_hm3 = min_storage;
            hb.filling_min_rate_m3s = rate;
        }
        bounds
    }

    // ζ of a 720 h stage, in hm³ per m³/s.
    const ZETA_720H: f64 = 720.0 * M3S_TO_HM3;

    fn study_ids(n_stages: usize) -> Vec<i32> {
        (0..n_stages)
            .map(|i| i32::try_from(i).expect("small stage count"))
            .collect()
    }

    fn targets_720h(
        hydros: &[Hydro],
        bounds: &ResolvedBounds,
        seed: f64,
    ) -> BTreeMap<(usize, i32), f64> {
        let n_stages = bounds.n_stages();
        build_filling_v_target(
            hydros,
            bounds,
            &[seed],
            &study_ids(n_stages),
            &vec![ZETA_720H; n_stages],
        )
    }

    fn assert_targets(v_target: &BTreeMap<(usize, i32), f64>, expected: &[(i32, f64)]) {
        assert_eq!(
            v_target.len(),
            expected.len(),
            "one target per Filling stage, got {v_target:?}"
        );
        for &(stage_id, want) in expected {
            let got = v_target[&(0, stage_id)];
            assert!(
                (got - want).abs() < 1e-9,
                "V_target[{stage_id}] = {got}, want {want}"
            );
        }
    }

    /// Filling ids {2, 3}: one and two stages of `ζ·rate` from the seed, not
    /// `60 − ζ·rate` at id 2.
    #[test]
    fn build_filling_v_target_forward_from_seed_ac_values() {
        let hydros = vec![vtarget_filling_hydro(1, 2, 4)];
        let v_target = targets_720h(&hydros, &vtarget_bounds(5, 60.0, 5.0), 0.0);

        let step = ZETA_720H * 5.0;
        assert_targets(&v_target, &[(2, step), (3, 2.0 * step)]);
    }

    #[test]
    fn build_filling_v_target_reaches_min_storage_early_when_over_provisioned() {
        let rate = 12.0;
        let step = ZETA_720H * rate;
        let min_storage = 2.0 * step;
        let hydros = vec![vtarget_filling_hydro(1, 1, 4)];
        let v_target = targets_720h(&hydros, &vtarget_bounds(5, min_storage, rate), 0.0);

        assert_targets(&v_target, &[(1, step), (2, min_storage), (3, min_storage)]);
    }

    #[test]
    fn build_filling_v_target_flat_at_seed_when_rate_is_zero() {
        let seed = 10.0;
        let hydros = vec![vtarget_filling_hydro(1, 1, 4)];
        let v_target = targets_720h(&hydros, &vtarget_bounds(5, 60.0, 0.0), seed);

        assert_targets(&v_target, &[(1, seed), (2, seed), (3, seed)]);
    }

    #[test]
    fn build_filling_v_target_reaches_min_storage_at_the_last_stage_when_the_schedule_fills_exactly()
     {
        let (seed, min_storage, n_filling) = (6.0, 60.0, 4.0);
        let rate = (min_storage - seed) / (n_filling * ZETA_720H);
        let hydros = vec![vtarget_filling_hydro(1, 0, 4)];
        let v_target = targets_720h(&hydros, &vtarget_bounds(5, min_storage, rate), seed);

        assert_eq!(v_target.len(), 4, "Filling ids 0..=3");
        for (k, stage_id) in (1..=4).zip(0..4) {
            let want = min_storage - (n_filling - f64::from(k)) * ZETA_720H * rate;
            let got = v_target[&(0, stage_id)];
            assert!(
                (got - want).abs() <= 1e-12 * min_storage,
                "V_target[{stage_id}] = {got}, want {want}"
            );
        }
    }

    /// A lower `min_storage_hm3` at the middle stage clips that target only:
    /// `(15, 20, 45)`. Clipping the running sum would give `(15, 20, 35)`.
    #[test]
    fn build_filling_v_target_clips_each_stage_not_the_running_sum() {
        let n_stages = 4;
        let hydros = vec![vtarget_filling_hydro(1, 0, 3)];
        let mut bounds = vtarget_bounds(n_stages, 60.0, 15.0);
        bounds.hydro_bounds_mut(0, 1).min_storage_hm3 = 20.0;
        let v_target = build_filling_v_target(
            &hydros,
            &bounds,
            &[0.0],
            &study_ids(n_stages),
            &vec![1.0; n_stages],
        );

        assert_targets(&v_target, &[(0, 15.0), (1, 20.0), (2, 45.0)]);
    }

    #[test]
    fn build_filling_v_target_covers_every_filling_stage_when_entry_is_past_the_case() {
        let hydros = vec![vtarget_filling_hydro(1, 0, 5)];
        let v_target = targets_720h(&hydros, &vtarget_bounds(3, 60.0, 5.0), 0.0);

        let step = ZETA_720H * 5.0;
        assert_targets(&v_target, &[(0, step), (1, 2.0 * step), (2, 3.0 * step)]);
        assert!(
            v_target[&(0, 2)] < 60.0,
            "the case ends short of the dead volume"
        );
    }

    /// Gapped ids `[0, 2, 4, 6]`: ζ is read by stage index, not id.
    #[test]
    fn build_filling_v_target_covers_gapped_stage_ids() {
        let hours = [720.0, 168.0, 744.0, 720.0];
        let zetas: Vec<f64> = hours.iter().map(|h| h * M3S_TO_HM3).collect();
        let hydros = vec![vtarget_filling_hydro(1, 0, 6)];
        let bounds = vtarget_bounds(hours.len(), 60.0, 5.0);
        let v_target = build_filling_v_target(&hydros, &bounds, &[0.0], &[0, 2, 4, 6], &zetas);

        let at_0 = zetas[0] * 5.0;
        let at_2 = at_0 + zetas[1] * 5.0;
        let at_4 = at_2 + zetas[2] * 5.0;
        assert_targets(&v_target, &[(0, at_0), (2, at_2), (4, at_4)]);
    }

    #[test]
    fn build_filling_v_target_is_invariant_to_hydro_declaration_order() {
        let n_stages = 3;
        let seed_of = |id: i32| f64::from(id) * 4.0;
        let rate_of = |id: i32| f64::from(id) + 1.0;
        let system_for = |hydro_order: [i32; 3], seed_order: [i32; 3]| {
            build_with_resolved_tables(
                || {
                    SystemBuilder::new()
                        .buses(vec![builders::make_bus(EntityId(1), BusSpec::default())])
                        .stages(
                            (0..n_stages)
                                .map(|s| builders::make_stage(s, StageSpec::default()))
                                .collect(),
                        )
                        .hydros(
                            hydro_order
                                .iter()
                                .map(|&id| {
                                    let mut hydro = vtarget_filling_hydro(id, 0, 3);
                                    hydro.min_storage_hm3 = 60.0;
                                    if let Some(filling) = hydro.filling.as_mut() {
                                        filling.filling_min_rate_m3s = rate_of(id);
                                    }
                                    hydro
                                })
                                .collect(),
                        )
                        .initial_conditions(InitialConditions {
                            filling_storage: seed_order
                                .iter()
                                .map(|&id| HydroStorage {
                                    hydro_id: EntityId(id),
                                    value_hm3: seed_of(id),
                                })
                                .collect(),
                            ..InitialConditions::default()
                        })
                },
                |_, _, _| {},
            )
        };
        let first = system_for([3, 1, 2], [2, 3, 1]);
        let second = system_for([2, 3, 1], [1, 2, 3]);

        let v_target = resolve_filling_v_target(&first);
        assert_eq!(v_target, resolve_filling_v_target(&second));
        for (h_idx, hydro) in first.hydros().iter().enumerate() {
            let zeta = BlockClock::new(&first.stages()[0]).zeta();
            let want = seed_of(hydro.id.0) + zeta * rate_of(hydro.id.0);
            let got = v_target[&(h_idx, 0)];
            assert!(
                (got - want).abs() < 1e-9,
                "hydro {} V_target[0] = {got}, want {want}",
                hydro.id.0
            );
        }
    }

    /// A non-filling hydro (no `FillingConfig`) yields an EMPTY map — the
    /// parity-neutrality contract for the precompute itself.
    #[test]
    fn build_filling_v_target_empty_for_non_filling() {
        let n_stages = 3;
        let mut h = vtarget_filling_hydro(1, 1, 2);
        h.filling = None;
        h.entry_stage_id = None;
        let v_target = targets_720h(&[h], &vtarget_bounds(n_stages, 50.0, 5.0), 0.0);
        assert!(
            v_target.is_empty(),
            "non-filling hydro ⇒ empty V_target map"
        );
    }

    #[test]
    fn resolve_tailrace_lateral_maps_ids_to_system_indices() {
        let mut hydros: Vec<Hydro> = [10, 20, 30]
            .into_iter()
            .map(|id| vtarget_filling_hydro(id, 1, 2))
            .collect();
        hydros[2].tailrace_flow = TailraceFlow {
            own_outflow_factor: 1.03,
            outflow_influences: vec![TailraceFlowInfluence {
                hydro_id: EntityId(10),
                factor: 1.17,
            }],
            incremental_inflow_influences: vec![TailraceFlowInfluence {
                hydro_id: EntityId(20),
                factor: 0.07,
            }],
        };

        let resolved = resolve_tailrace_lateral(&hydros);

        assert_eq!(
            resolved,
            vec![
                ResolvedTailraceLateral::undeclared(),
                ResolvedTailraceLateral::undeclared(),
                ResolvedTailraceLateral {
                    own_outflow_factor: 1.03,
                    outflow: vec![(HydroSys::new(0), 1.17)],
                    incremental_inflow: vec![(HydroSys::new(1), 0.07)],
                },
            ]
        );
    }

    #[test]
    fn resolve_tailrace_lateral_finds_hydros_ordered_by_start_date_before_id() {
        let mut hydros: Vec<Hydro> = [30, 10, 20]
            .into_iter()
            .map(|id| vtarget_filling_hydro(id, 1, 2))
            .collect();
        hydros[0].operational_start_date = NaiveDate::from_ymd_opt(2020, 1, 1).unwrap();
        hydros[2].tailrace_flow = TailraceFlow {
            own_outflow_factor: 1.0,
            outflow_influences: vec![
                TailraceFlowInfluence {
                    hydro_id: EntityId(10),
                    factor: 0.5,
                },
                TailraceFlowInfluence {
                    hydro_id: EntityId(30),
                    factor: 0.25,
                },
            ],
            incremental_inflow_influences: Vec::new(),
        };

        let resolved = resolve_tailrace_lateral(&hydros);

        assert_eq!(
            resolved[2].outflow,
            vec![(HydroSys::new(1), 0.5), (HydroSys::new(0), 0.25)]
        );
    }

    #[test]
    fn a_load_resolves_to_the_position_of_its_bus_not_of_its_own_id() {
        let system = SystemBuilder::new()
            .buses(
                [1, 2, 5]
                    .into_iter()
                    .map(|id| builders::make_bus(EntityId(id), BusSpec::default()))
                    .collect(),
            )
            .loads(vec![make_load(LoadSpec {
                id: 5,
                name: "L5".into(),
                bus_id: 2,
            })])
            .build()
            .expect("valid system");
        let positions = EntityPositions::build(&system);

        let indices = resolve_load_bus_indices(&system, &positions, &[EntityId(5)]);

        assert_eq!(indices, [positions.bus(EntityId(2)).unwrap()]);
        assert_ne!(indices, [positions.bus(EntityId(5)).unwrap()]);
    }

    fn model(load_id: i32, stage_id: i32, mean_mw: f64, std_mw: f64) -> LoadModel {
        LoadModel {
            load_id: EntityId(load_id),
            stage_id,
            mean_mw,
            std_mw,
        }
    }

    fn series_row(load_id: i32, stage_id: i32, value_mw: f64) -> LoadSeriesRow {
        LoadSeriesRow {
            load_id: EntityId(load_id),
            stage_id,
            value_mw,
        }
    }

    /// Loads `1..=n_loads`, each at the bus of its own id, over the given declarations.
    fn system_with_loads(
        n_loads: i32,
        load_models: Vec<LoadModel>,
        load_series: Vec<LoadSeriesRow>,
        external_loads: Vec<ExternalLoadRow>,
    ) -> System {
        SystemBuilder::new()
            .buses(
                (1..=n_loads)
                    .map(|id| builders::make_bus(EntityId(id), BusSpec::default()))
                    .collect(),
            )
            .loads(
                (1..=n_loads)
                    .map(|id| {
                        make_load(LoadSpec {
                            id,
                            name: format!("L{id}"),
                            bus_id: id,
                        })
                    })
                    .collect(),
            )
            .load_models(load_models)
            .load_series(load_series)
            .external_load_scenarios(external_loads)
            .build()
            .expect("valid system")
    }

    /// Values whose f64 bits a recomputation would change.
    const FRACTIONAL_MW: [f64; 5] = [0.1 + 0.2, 123.456_789_012_345_67, 1e-9 + 1.0, 7.77, 55.5];

    #[test]
    fn deterministic_load_models_chain_the_series_after_the_models() {
        let [a0, a1, b0, b1, c0] = FRACTIONAL_MW;
        let system = system_with_loads(
            4,
            vec![
                model(2, 0, b0, 0.0),
                model(2, 1, b1, 0.0),
                model(4, 0, 66.6, 6.0),
                model(4, 1, 66.6, 6.0),
            ],
            vec![
                series_row(1, 0, a0),
                series_row(1, 1, a1),
                series_row(3, 0, c0),
            ],
            Vec::new(),
        );
        let members = system.load_noise_member_ids(SamplingScheme::InSample);
        assert_eq!(members, [EntityId(4)]);

        let resolved = resolve_deterministic_load_models(&system, &members);

        let keys: Vec<(i32, i32)> = resolved
            .iter()
            .map(|lm| (lm.load_id.0, lm.stage_id))
            .collect();
        assert_eq!(
            keys,
            [(2, 0), (2, 1), (1, 0), (1, 1), (3, 0)],
            "B's models, then the series rows of A and C: no D, no C at stage 1"
        );
        assert_eq!(resolved[..2], system.load_models()[..2]);
        for (row, expected) in resolved[2..].iter().zip([a0, a1, c0]) {
            assert_eq!(row.mean_mw.to_bits(), expected.to_bits(), "{row:?}");
            assert_eq!(row.std_mw.to_bits(), 0.0_f64.to_bits(), "{row:?}");
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "declared twice for one stage")]
    fn deterministic_load_models_panic_on_a_load_in_series_and_model() {
        let system = system_with_loads(
            1,
            vec![model(1, 0, 10.0, 0.0)],
            vec![series_row(1, 0, 10.0)],
            Vec::new(),
        );

        resolve_deterministic_load_models(&system, &[]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "noise member is declared in the load series")]
    fn deterministic_load_models_panic_on_a_series_noise_member() {
        let system = system_with_loads(1, Vec::new(), vec![series_row(1, 0, 10.0)], Vec::new());

        resolve_deterministic_load_models(&system, &[EntityId(1)]);
    }

    /// A zero-deviation load with an external scenario is an `External` noise member only:
    /// training (`InSample`) resolves its rows from the model, with or without a series load.
    #[test]
    fn deterministic_load_models_keep_the_external_load_on_the_model_path() {
        let [l0, l1, s0, s1, _] = FRACTIONAL_MW;
        let external_loads = || {
            (0..2)
                .map(|scenario_id| ExternalLoadRow {
                    stage_id: 0,
                    scenario_id,
                    load_id: EntityId(1),
                    value_mw: 100.0 + 50.0 * f64::from(scenario_id),
                })
                .collect()
        };
        for with_series in [false, true] {
            let series = if with_series {
                vec![series_row(2, 0, s0), series_row(2, 1, s1)]
            } else {
                Vec::new()
            };
            let system = system_with_loads(
                2,
                vec![model(1, 0, l0, 0.0), model(1, 1, l1, 0.0)],
                series,
                external_loads(),
            );

            let training = system.load_noise_member_ids(SamplingScheme::InSample);
            assert!(training.is_empty(), "with_series = {with_series}");
            assert_eq!(
                system.load_noise_member_ids(SamplingScheme::External),
                [EntityId(1)],
                "with_series = {with_series}"
            );
            let resolved = resolve_deterministic_load_models(&system, &training);

            assert_eq!(
                resolved[..2],
                *system.load_models(),
                "L comes from its model"
            );
            let series_means: Vec<u64> = resolved[2..]
                .iter()
                .map(|lm| lm.mean_mw.to_bits())
                .collect();
            let expected: Vec<u64> = if with_series {
                vec![s0.to_bits(), s1.to_bits()]
            } else {
                Vec::new()
            };
            assert_eq!(series_means, expected, "with_series = {with_series}");
        }
    }
}
