//! Layer 5 — Semantic validation: hydro, thermal, stage, penalty, and scenario rules.
//!
//! Validates all domain-specific business rules after Layers 2-4 have
//! ensured schema correctness, referential integrity, and dimensional
//! consistency.
//!
//! ## Bound-precedence law
//!
//! Every block-eligible bound column resolves via a four-layer precedence
//! law. See [`resolve_bounds`](crate::resolution::resolve_bounds) for the full
//! law and [the per-column applicability table](crate::constraints::bounds).
//!
//! ## Layer 5a rules (hydro and thermal domain) — `validate_semantic_hydro_thermal`
//!
//! The Layer 5a rules are the `semantic.5a.*` and `travel_time.*` entries of [`RULES`](crate::validation::rules::RULES).
//!
//! A hydro unit group bounds row's `block_id` range and duplicate-row keying
//! are covered by [`SEMANTIC_BOUND_ROW_BLOCK_OUT_OF_RANGE`] and
//! [`SEMANTIC_BOUND_ROW_DUPLICATE`]; a row referencing a non-existent
//! unit group id is checked by `check_bounds_references` (Layer 3), not
//! here. Hydro unit group turbined-bound sign (`min_turbined_m3s >= 0` and
//! `max_turbined_m3s >= 0`, the retired `semantic.5a.42`) is validated at the PARSE
//! layer (`system/hydros.rs`'s `validate_unit_groups`, `LoadError::SchemaError`),
//! not the semantic layer.
//!
//! [`SEMANTIC_BOUND_ROW_BLOCK_OUT_OF_RANGE`]: super::rules::SEMANTIC_BOUND_ROW_BLOCK_OUT_OF_RANGE
//! [`SEMANTIC_BOUND_ROW_DUPLICATE`]: super::rules::SEMANTIC_BOUND_ROW_DUPLICATE
//!
//! ## Layer 5b rules (stages, penalties, and scenario domain) — `validate_semantic_stages_penalties_scenarios`
//!
//! The Layer 5b rules are the `semantic.5b.*` entries of
//! [`RULES`](crate::validation::rules::RULES). The standardized-library width assertion is
//! checked at study setup, once the standardized external libraries exist, and has no
//! entry there.

use super::{ValidationContext, schema::ParsedData};

pub use block_bounds::{BlockBoundsDiagnostic, BoundFamily, BoundSubject};
pub use bus_deficit_overrides::BusDeficitOverridesDiagnostic;
pub use constraints::ConstraintsDiagnostic;
pub use correlation::CorrelationDiagnostic;
pub use hydro::HydroDiagnostic;
pub use inflow_seeding::InflowSeedingDiagnostic;
pub use post_study_calendar::PostStudyCalendarDiagnostic;
pub use post_study_format::PostStudyFormatDiagnostic;
pub use pumping::PumpingDiagnostic;
pub use scenarios::ScenariosDiagnostic;
pub use season::SeasonDiagnostic;
pub use sobol::SobolDiagnostic;
pub use stages::StagesDiagnostic;
pub use thermal::ThermalDiagnostic;
pub use travel_time::TravelTimeDiagnostic;

mod block_bounds;
mod bus_deficit_overrides;
mod constraints;
mod correlation;
mod hydro;
mod inflow_seeding;
mod post_study_calendar;
mod post_study_format;
mod pumping;
mod scenarios;
mod season;
mod sobol;
mod stages;
mod thermal;
mod travel_time;

pub(crate) fn validate_semantic_hydro_thermal(data: &ParsedData, ctx: &mut ValidationContext) {
    hydro::check_cascade_acyclic(data, ctx);
    hydro::check_hydro_bounds(data, ctx);
    hydro::check_stage_storage_bounds_inverted(data, ctx);
    hydro::check_diversion_requires_channel(data, ctx);
    hydro::check_lifecycle_consistency(data, ctx);
    hydro::check_lifecycle_consistency_remaining(data, ctx);
    hydro::check_filling_config(data, ctx);
    hydro::check_filling_guards(data, ctx);
    hydro::check_initial_storage_range(data, ctx);
    hydro::check_initial_storage_array(data, ctx);
    hydro::check_initial_storage_first_stage_bounds(data, ctx);
    hydro::check_rising_hard_storage_floor(data, ctx);
    hydro::check_prefilling_min_outflow_override(data, ctx);
    hydro::check_geometry_monotonicity(data, ctx);
    hydro::check_evaporation_geometry_coverage(data, ctx);
    hydro::check_fpha_geometry_coverage(data, ctx);
    hydro::check_fpha_constraints(data, ctx);
    hydro::check_tailrace_flow_effect(data, ctx);
    hydro::check_hydro_unit_groups(data, ctx);
    thermal::check_thermal_generation_bounds(data, ctx);
    thermal::check_anticipated_thermals(data, ctx);
    thermal::check_anticipated_cadence_transition(data, ctx);
    post_study_format::check_post_study_format(data, ctx);
    thermal::check_post_study_stages(data, ctx);
    thermal::check_anticipated_decision_target_is_anticipated(data, ctx);
    thermal::warn_thermal_generation_on_anticipated_thermal(data, ctx);
    constraints::check_per_block_storage_interior_reference(data, ctx);
    constraints::check_productivity_tag_pairing(data, ctx);
    constraints::check_stage_volume_constraints(data, ctx);
    block_bounds::check_bound_block_id_range(data, ctx);
    block_bounds::check_bound_stage_id_range(data, ctx);
    block_bounds::check_duplicate_bound_rows(data, ctx);
    block_bounds::check_block_id_on_ineligible_column(data, ctx);
    block_bounds::check_block_id_on_anticipated_thermal(data, ctx);
    block_bounds::check_bound_raises_declared_capacity(data, ctx);
    block_bounds::check_bound_widens_reservoir_range(data, ctx);
    block_bounds::check_group_bound_raises_declared_capacity(data, ctx);
    bus_deficit_overrides::check_override_key_completeness(data, ctx);
    bus_deficit_overrides::check_override_curves(data, ctx);
    pumping::check_pumping_semantics(data, ctx);
    pumping::check_pumping_operating_window(data, ctx);
    travel_time::validate_travel_time(data, ctx);
    inflow_seeding::validate_inflow_seeding(data, ctx);
}

/// Layer 5b. Every violation is collected into `ctx` before returning — no rule
/// short-circuits another.
pub(crate) fn validate_semantic_stages_penalties_scenarios(
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    stages::check_stage_structure(data, ctx);
    stages::check_node_graph(data, ctx);
    stages::check_num_openings_declaration(data, ctx);
    stages::check_edge_discount_override_under_nodes(data, ctx);
    stages::check_nodes_and_noise_openings(data, ctx);
    stages::check_sampling_method_meaningfulness(data, ctx);
    stages::check_inflow_lags_vs_par_order(data, ctx);
    stages::check_study_stage_blocks(data, ctx);
    sobol::check_sobol_power_of_2(data, ctx);
    scenarios::check_penalty_ordering(data, ctx);
    scenarios::check_filling_sufficiency(data, ctx);
    scenarios::check_fpha_price_dominance(data, ctx);
    scenarios::check_fpha_precomputed_plane_at_zero_turbining(data, ctx);
    scenarios::check_scenario_models(data, ctx);
    scenarios::check_par_stationarity(data, ctx);
    correlation::check_correlation_matrices(data, ctx);
    correlation::check_correlation_same_type(data, ctx);
    scenarios::check_external_scheme_has_files(data, ctx);
    scenarios::check_external_library_coherence(data, ctx);
    scenarios::check_load_factor_consistency(data, ctx);
    scenarios::check_estimation_prerequisites(data, ctx);
    scenarios::check_estimation_history_years(data, ctx);
    season::check_season_id_consistency(data, ctx);
    season::check_observation_season_alignment(data, ctx);
}

// ── Tolerances ────────────────────────────────────────────────────────────────

const PROB_TOLERANCE: f64 = 1e-6;

const CORR_TOLERANCE: f64 = 1e-9;

/// Absorbs binary rounding when declared group maxima sum to the plant's value in
/// decimal but not in binary (0.1 + 0.2 > 0.3); a plant declaring no groups is
/// already exact and is admitted by the strict `>` in `check_hydro_unit_groups`.
const ENVELOPE_TOLERANCE: f64 = 1e-9;

/// `ENVELOPE_TOLERANCE` scaled to `value`'s own magnitude, floored at `1.0` so a
/// near-zero declared/required value doesn't collapse the tolerance to zero.
///
/// Consumers deciding whether a plant-level bound is already covered by its
/// unit groups use this same tolerance, so every plant value these checks
/// admit stays inert downstream.
#[must_use]
pub fn envelope_tolerance(value: f64) -> f64 {
    ENVELOPE_TOLERANCE * value.abs().max(1.0)
}

/// `true` when `[range_min, range_max]` contains `[inner_min, inner_max]`, each
/// inner endpoint widened outward by its own [`envelope_tolerance`]; `false`
/// when any argument is NaN.
#[must_use]
pub fn range_covers(range_min: f64, range_max: f64, inner_min: f64, inner_max: f64) -> bool {
    range_min <= inner_min + envelope_tolerance(inner_min)
        && range_max >= inner_max - envelope_tolerance(inner_max)
}

#[cfg(test)]
mod tests {
    use super::{envelope_tolerance, range_covers};

    #[test]
    fn range_covers_accepts_an_inner_range_inside() {
        assert!(range_covers(0.0, 10.0, 2.0, 8.0));
    }

    #[test]
    fn range_covers_accepts_equal_ranges() {
        assert!(range_covers(878.0, 879.0, 878.0, 879.0));
    }

    #[test]
    fn range_covers_rejects_an_inner_minimum_below() {
        assert!(!range_covers(878.0, 879.0, 867.547_302, 867.547_302));
    }

    #[test]
    fn range_covers_rejects_an_inner_maximum_above() {
        assert!(!range_covers(100.0, 2000.0, 100.0, 2500.0));
    }

    #[test]
    fn range_covers_accepts_the_tolerance_boundary() {
        assert!(range_covers(
            100.0 + envelope_tolerance(100.0),
            2000.0,
            100.0,
            2000.0
        ));
        assert!(range_covers(
            100.0,
            2000.0 - envelope_tolerance(2000.0),
            100.0,
            2000.0
        ));
    }

    #[test]
    fn range_covers_rejects_just_past_the_tolerance() {
        assert!(!range_covers(
            (100.0 + envelope_tolerance(100.0)).next_up(),
            2000.0,
            100.0,
            2000.0
        ));
        assert!(!range_covers(
            100.0,
            (2000.0 - envelope_tolerance(2000.0)).next_down(),
            100.0,
            2000.0
        ));
    }

    #[test]
    fn range_covers_rejects_nan() {
        let nan = f64::NAN;
        assert!(!range_covers(nan, 10.0, 2.0, 8.0));
        assert!(!range_covers(0.0, nan, 2.0, 8.0));
        assert!(!range_covers(0.0, 10.0, nan, 8.0));
        assert!(!range_covers(0.0, 10.0, 2.0, nan));
    }
}
