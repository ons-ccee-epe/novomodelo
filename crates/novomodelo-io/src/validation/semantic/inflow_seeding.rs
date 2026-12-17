//! Layer 5a — inflow lag-slot seeding validation (load-time coverage gates).
//!
//! Validates the record/conditioning coverage the load-time PAR seed
//! derivation ([`novomodelo_stochastic::derive_inflow_seeds`]) needs to fill the
//! lag chain and the mid-period accumulator, plus the annual-component
//! monthly-exclusive restriction.
//!
//! Its rules are the `SEMANTIC_INFLOW_SEED_*` entries of [`RULES`](crate::validation::rules::RULES).

use std::collections::HashMap;
use std::fmt;

use chrono::NaiveDate;
use novomodelo_core::{
    EntityId, EntityLabel, Hydro, SeasonCycleType, SeasonMap, Stage, hydro_label,
};
use novomodelo_stochastic::par::{lag_state_depth, precompute_stage_lag_transitions};
use novomodelo_stochastic::season_cast::season_period_window;
use novomodelo_stochastic::{DerivedInflowSeeds, derive_inflow_seeds};

use super::super::{
    ValidationContext,
    referential::EntityLocator,
    rules::{self, ValidationRule},
    schema::{BoundaryFormat, ParsedData},
};
use crate::config::InflowNonNegativityMethod;

// ── InflowSeedingDiagnostic ───────────────────────────────────────────────────

/// A finding of the inflow lag-slot seeding checks; the variants carry the values its
/// message is built from, and the `Display` text is the English rendering. A `legacy_format`
/// field is `true` when the case reads its boundary values from the legacy
/// `initial_conditions.json` file set and `false` for `boundary_conditions.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum InflowSeedingDiagnostic {
    /// A file holds realized inflows below zero.
    NegativeRecord {
        /// Name of the inflow field in the file.
        field: String,
        /// Number of negative values.
        count: usize,
        /// The most negative value, in m³/s.
        worst_value_m3s: f64,
        /// The hydro of the most negative value.
        worst_hydro: EntityLabel,
        /// The configured inflow non-negativity method.
        method: InflowNonNegativityMethod,
    },
    /// An inflow annual component is supplied under a season cycle other than monthly.
    AnnualComponentNotMonthly {
        /// Number of annual component rows.
        annual_component_row_count: usize,
        /// The season cycle of the study.
        cycle_type: SeasonCycleType,
    },
    /// A lag slot the terminal boundary reads is not fully covered.
    ReadSlotUncovered {
        /// Lag slot, 1-based.
        slot: usize,
        /// The hydros whose slot is not fully covered, in declaration order.
        hydros: Vec<EntityLabel>,
        /// Whether the case reads the legacy boundary file set.
        legacy_format: bool,
    },
    /// A lag slot the terminal boundary never reads is not fully covered.
    UnreadSlotUncovered {
        /// Lag slot, 1-based.
        slot: usize,
        /// The hydros whose slot is not fully covered, in declaration order.
        hydros: Vec<EntityLabel>,
    },
    /// A conditioning window extends past the study start.
    ConditioningPastStudyStart {
        /// The hydro.
        hydro: EntityLabel,
        /// Inclusive window start.
        window_start: NaiveDate,
        /// Exclusive window end.
        window_end: NaiveDate,
        /// Start of the first study stage.
        study_start: NaiveDate,
        /// Whether the case reads the legacy boundary file set.
        legacy_format: bool,
    },
    /// The in-progress period is covered only partially by the conditioning window.
    PartialCurrentPeriod {
        /// The hydro.
        hydro: EntityLabel,
        /// Inclusive start of the in-progress period.
        period_start: NaiveDate,
        /// Exclusive end of the in-progress period, the study start.
        period_end: NaiveDate,
        /// Covered fraction of the period, strictly between 0 and 1.
        coverage: f64,
        /// Whether the case reads the legacy boundary file set.
        legacy_format: bool,
    },
    /// The first study stage's season cannot be resolved, so the lag seeds are zero.
    FirstSeasonUnresolved {
        /// The hydros seeded to zero, in declaration order.
        hydros: Vec<EntityLabel>,
        /// Whether the case reads the legacy boundary file set.
        legacy_format: bool,
    },
}

impl InflowSeedingDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::NegativeRecord { .. } => &rules::SEMANTIC_INFLOW_SEED_NEGATIVE_RECORD,
            Self::AnnualComponentNotMonthly { .. } => {
                &rules::SEMANTIC_INFLOW_SEED_ANNUAL_COMPONENT_NOT_MONTHLY
            }
            Self::ReadSlotUncovered { .. } => &rules::SEMANTIC_INFLOW_SEED_READ_SLOT_UNCOVERED,
            Self::UnreadSlotUncovered { .. } => &rules::SEMANTIC_INFLOW_SEED_UNREAD_SLOT_UNCOVERED,
            Self::ConditioningPastStudyStart { .. } => {
                &rules::SEMANTIC_INFLOW_SEED_CONDITIONING_PAST_STUDY_START
            }
            Self::PartialCurrentPeriod { .. } => {
                &rules::SEMANTIC_INFLOW_SEED_PARTIAL_CURRENT_PERIOD
            }
            Self::FirstSeasonUnresolved { .. } => {
                &rules::SEMANTIC_INFLOW_SEED_FIRST_SEASON_UNRESOLVED
            }
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::test_support::date;

        let hydro = |name: &str, id: i32| EntityLabel::hydro(name, EntityId(id));

        vec![
            (
                "NegativeRecord",
                Self::NegativeRecord {
                    field: "inflow_history".to_string(),
                    count: 2,
                    worst_value_m3s: -30.0,
                    worst_hydro: hydro("ITAIPU", 2),
                    method: InflowNonNegativityMethod::TruncationWithPenalty,
                },
            ),
            (
                "AnnualComponentNotMonthly",
                Self::AnnualComponentNotMonthly {
                    annual_component_row_count: 12,
                    cycle_type: SeasonCycleType::Weekly,
                },
            ),
            (
                "ReadSlotUncovered",
                Self::ReadSlotUncovered {
                    slot: 3,
                    hydros: vec![hydro("FURNAS", 1), hydro("LAJES", 7)],
                    legacy_format: false,
                },
            ),
            (
                "UnreadSlotUncovered",
                Self::UnreadSlotUncovered {
                    slot: 11,
                    hydros: vec![hydro("FURNAS", 1), hydro("LAJES", 7)],
                },
            ),
            (
                "ConditioningPastStudyStart",
                Self::ConditioningPastStudyStart {
                    hydro: hydro("FURNAS", 1),
                    window_start: date(2025, 12, 1),
                    window_end: date(2026, 2, 1),
                    study_start: date(2026, 1, 1),
                    legacy_format: false,
                },
            ),
            (
                "PartialCurrentPeriod",
                Self::PartialCurrentPeriod {
                    hydro: hydro("FURNAS", 1),
                    period_start: date(2026, 1, 1),
                    period_end: date(2026, 1, 15),
                    coverage: 0.5,
                    legacy_format: false,
                },
            ),
            (
                "FirstSeasonUnresolved",
                Self::FirstSeasonUnresolved {
                    hydros: vec![hydro("FURNAS", 1), hydro("LAJES", 7)],
                    legacy_format: false,
                },
            ),
        ]
    }
}

fn recent_inflows_key(legacy_format: bool) -> &'static str {
    if legacy_format {
        "recent_observations"
    } else {
        "recent_inflows"
    }
}

fn join_labels(labels: &[EntityLabel]) -> String {
    labels
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

impl fmt::Display for InflowSeedingDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NegativeRecord {
                field,
                count,
                worst_value_m3s,
                worst_hydro,
                method,
            } => write!(
                f,
                "{count} {field} value(s) are negative (most negative {worst_value_m3s} m³/s at \
                 {worst_hydro}); accepted as incremental inflow, and the inflow \
                 non-negativity method {}",
                negative_inflow_treatment(*method)
            ),
            Self::AnnualComponentNotMonthly {
                annual_component_row_count,
                cycle_type,
            } => {
                let cycle = match cycle_type {
                    SeasonCycleType::Monthly => "Monthly",
                    SeasonCycleType::Weekly => "Weekly",
                    SeasonCycleType::Custom => "Custom",
                };
                write!(
                    f,
                    "the study supplies {annual_component_row_count} inflow annual component row(s) under a {cycle} season \
                     cycle; PAR(p)-A (the annual/long-memory extension) is monthly-exclusive by design \
                     — declare a Monthly season cycle or remove the annual component"
                )
            }
            Self::ReadSlotUncovered {
                slot,
                hydros,
                legacy_format,
            } => write!(
                f,
                "slot {slot} lag seed requires full coverage (coverage == 1.0) at load time but \
                 is not fully covered for: {}; supply \
                 inflow_history/{} windows spanning slot {slot}'s season occurrence",
                join_labels(hydros),
                recent_inflows_key(*legacy_format)
            ),
            Self::UnreadSlotUncovered { slot, hydros } => write!(
                f,
                "slot {slot} lag seed is not fully covered for: {}; slot {slot} exceeds \
                 max(max_AR_order, L_state - n_fin) and is never read at the terminal \
                 boundary, so the partial or zero seed there is harmless",
                join_labels(hydros)
            ),
            Self::ConditioningPastStudyStart {
                hydro,
                window_start,
                window_end,
                study_start,
                legacy_format,
            } => write!(
                f,
                "{hydro}: {} window [{window_start}, {window_end}) extends past the study start \
                 {study_start}, into the solved study itself; a conditioning window must stay \
                 entirely pre-study",
                recent_inflows_key(*legacy_format)
            ),
            Self::PartialCurrentPeriod {
                hydro,
                period_start,
                period_end,
                coverage,
                legacy_format,
            } => write!(
                f,
                "{hydro}: the in-progress period [{period_start}, {period_end}) is covered only a fraction \
                 {coverage} of the way by inflow_history/{}; the accumulator seed \
                 reflects this partial period",
                recent_inflows_key(*legacy_format)
            ),
            Self::FirstSeasonUnresolved {
                hydros,
                legacy_format,
            } => write!(
                f,
                "{}: initial inflow lags seed to 0 — no resolvable season; provide \
                 season_map/season_id or {}",
                join_labels(hydros),
                recent_inflows_key(*legacy_format)
            ),
        }
    }
}

pub(super) fn validate_inflow_seeding(data: &ParsedData, ctx: &mut ValidationContext) {
    warn_unresolvable_first_stage_season(data, ctx);
    check_conditioning_window_bound(data, ctx);
    if let (Some(season_map), Some(first_stage)) = (
        data.stages.policy_graph.season_map.as_ref(),
        first_study_stage(data),
    ) {
        let l_state = max_seed_lag_depth(data);
        let seeds = derive_inflow_seeds(
            &data.inflow_history,
            &data.initial_conditions.recent_observations,
            &data.hydros,
            first_stage,
            season_map,
            l_state,
        );
        check_inprogress_partial_coverage(data, ctx, season_map, first_stage, &seeds);
        check_slot_coverage(data, ctx, &seeds, l_state);
    }
    report_negative_realized_inflows(data, ctx);
    check_annual_component_monthly_only(data, ctx);
}

/// Reports realized inflows below zero. One warning per file, naming the
/// count and the worst offender — a handful of lossy reaches is legitimate
/// incremental inflow, a sign-flipped series is not, and only the magnitude
/// separates them.
fn report_negative_realized_inflows(data: &ParsedData, ctx: &mut ValidationContext) {
    let method = data.config.modeling.inflow_non_negativity.method;
    let format = data.boundary_format;
    let mut report = |negatives: Vec<(i32, f64)>, file: &str, field: &str| {
        let Some((worst_hydro, worst_value)) =
            negatives.iter().copied().min_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return;
        };
        ctx.record(
            file,
            None::<String>,
            InflowSeedingDiagnostic::NegativeRecord {
                field: field.to_string(),
                count: negatives.len(),
                worst_value_m3s: worst_value,
                worst_hydro: hydro_label(&data.hydros, EntityId(worst_hydro)),
                method,
            },
        );
    };

    report(
        data.inflow_history
            .iter()
            .filter(|row| row.value_m3s < 0.0)
            .map(|row| (row.hydro_id.0, row.value_m3s))
            .collect(),
        "scenarios/inflow_history.parquet",
        "inflow_history",
    );
    report(
        data.initial_conditions
            .recent_observations
            .iter()
            .filter(|entry| entry.value_m3s < 0.0)
            .map(|entry| (entry.hydro_id.0, entry.value_m3s))
            .collect(),
        format.plant_values_file(),
        format.recent_inflows_key(),
    );
}

fn negative_inflow_treatment(method: InflowNonNegativityMethod) -> &'static str {
    match method {
        InflowNonNegativityMethod::None => {
            "`none` adds no water to a negative inflow, so a stage may become infeasible"
        }
        InflowNonNegativityMethod::Truncation => {
            "`truncation` lifts a negative inflow to zero at no cost"
        }
        InflowNonNegativityMethod::Penalty => {
            "`penalty` lets the LP add water to a negative inflow at \
             penalties.json hydro.inflow_nonnegativity_cost"
        }
        InflowNonNegativityMethod::TruncationWithPenalty => {
            "`truncation_with_penalty` lets the LP lift a negative inflow up to zero at \
             penalties.json hydro.inflow_nonnegativity_cost"
        }
    }
}

/// Rejects a study supplying an inflow annual component
/// (`inflow_annual_components` non-empty) under a non-`Monthly` season cycle.
/// PAR(p)-A is monthly-exclusive by design — a permanent restriction.
fn check_annual_component_monthly_only(data: &ParsedData, ctx: &mut ValidationContext) {
    if data.inflow_annual_components.is_empty() {
        return;
    }

    let Some(season_map) = data.stages.policy_graph.season_map.as_ref() else {
        return;
    };

    if season_map.cycle_type == SeasonCycleType::Monthly {
        return;
    }

    ctx.record(
        "scenarios/inflow_annual_component.parquet",
        None::<String>,
        InflowSeedingDiagnostic::AnnualComponentNotMonthly {
            annual_component_row_count: data.inflow_annual_components.len(),
            cycle_type: season_map.cycle_type,
        },
    );
}

fn first_study_stage(data: &ParsedData) -> Option<&Stage> {
    data.stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .min_by_key(|s| s.id)
}

/// Mirrors `InflowModel::ar_order` per (hydro, stage).
fn classical_max_ar_order(data: &ParsedData) -> usize {
    let mut counts: HashMap<(EntityId, i32), usize> = HashMap::new();
    for row in &data.inflow_ar_coefficients {
        *counts.entry((row.hydro_id, row.stage_id)).or_insert(0) += 1;
    }
    counts.values().copied().max().unwrap_or(0)
}

/// `L_state` for the study in `data`, by [`lag_state_depth`]: the study's own PAR
/// lags only, since a loaded boundary policy's deeper lags come from its boundary
/// cuts, not from seeds.
fn max_seed_lag_depth(data: &ParsedData) -> usize {
    lag_state_depth(
        classical_max_ar_order(data),
        !data.inflow_annual_components.is_empty(),
    )
}

/// Pass all stages (including pre-study) to `precompute_stage_lag_transitions`
/// so its lookahead resolves correctly.
fn finalizing_period_count(data: &ParsedData) -> usize {
    let Some(season_map) = &data.stages.policy_graph.season_map else {
        return 0;
    };
    let transitions = precompute_stage_lag_transitions(&data.stages.stages, season_map, 0);
    data.stages
        .stages
        .iter()
        .zip(&transitions)
        .filter(|(stage, transition)| stage.id >= 0 && transition.finalize_period)
        .count()
}

/// PAR lag-slot coverage. Slots `1..=max(max_AR_order, L_state -
/// n_fin)` must have `coverage == 1.0` (a gap errors, naming the slot and the
/// affected hydros); slots beyond that are provably never read by the
/// terminal boundary, so a gap there is advisory only.
///
/// Skipped on the pure estimation path (`inflow_ar_coefficients` empty, PD-2)
/// — that path has no load-time-knowable AR order and is already guarded by
/// the record-coverage rules gating estimation itself.
#[allow(clippy::float_cmp)] // cast's whole-day-hours arithmetic keeps a full-coverage ratio bit-exact
fn check_slot_coverage(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    seeds: &DerivedInflowSeeds,
    l_state: usize,
) {
    if data.inflow_ar_coefficients.is_empty() || seeds.resolved_lags == 0 {
        return;
    }
    let max_ar_order = classical_max_ar_order(data);
    let n_fin = finalizing_period_count(data);
    let full_coverage_upper = max_ar_order.max(l_state.saturating_sub(n_fin));

    let legacy_format = matches!(data.boundary_format, BoundaryFormat::Legacy(_));
    for k in 1..=seeds.resolved_lags {
        let gapped: Vec<EntityLabel> = data
            .hydros
            .iter()
            .enumerate()
            .filter(|&(pos, _)| seeds.lag_coverage[pos * l_state + (k - 1)] != 1.0)
            .map(|(_, hydro)| hydro.label())
            .collect();
        if gapped.is_empty() {
            continue;
        }

        if k <= full_coverage_upper {
            ctx.record(
                "scenarios/inflow_history.parquet",
                None::<String>,
                InflowSeedingDiagnostic::ReadSlotUncovered {
                    slot: k,
                    hydros: gapped,
                    legacy_format,
                },
            );
        } else {
            ctx.record(
                "scenarios/inflow_history.parquet",
                None::<String>,
                InflowSeedingDiagnostic::UnreadSlotUncovered {
                    slot: k,
                    hydros: gapped,
                },
            );
        }
    }
}

/// Rejects `recent_observations` (`recent_inflows` in the current format)
/// extending past study start (mirrors `travel_time.rs` defluence ban).
fn check_conditioning_window_bound(data: &ParsedData, ctx: &mut ValidationContext) {
    let Some(study_start) = first_study_stage(data).map(|s| s.start_date) else {
        return;
    };
    let format = data.boundary_format;
    let legacy_format = matches!(format, BoundaryFormat::Legacy(_));
    for obs in &data.initial_conditions.recent_observations {
        if obs.end_date <= study_start {
            continue;
        }
        let label = hydro_label(&data.hydros, obs.hydro_id);
        ctx.record_at(
            format.plant_values_file(),
            EntityLocator::Labelled {
                label: label.clone(),
            },
            InflowSeedingDiagnostic::ConditioningPastStudyStart {
                hydro: label,
                window_start: obs.start_date,
                window_end: obs.end_date,
                study_start,
                legacy_format,
            },
        );
    }
}

/// The in-progress period `[period_start, study_start)` covered
/// strictly between 0 and 1 is legitimate (that is the accumulator's
/// purpose) but worth a per-hydro advisory naming the fraction; full or zero
/// coverage is silent.
fn check_inprogress_partial_coverage(
    data: &ParsedData,
    ctx: &mut ValidationContext,
    season_map: &SeasonMap,
    first_stage: &Stage,
    seeds: &DerivedInflowSeeds,
) {
    let Some(season_id) = first_stage.season_id else {
        return;
    };
    let Some(season_def) = season_map.seasons.iter().find(|s| s.id == season_id) else {
        return;
    };

    let in_progress = season_period_window(season_map, season_def, first_stage);
    let legacy_format = matches!(data.boundary_format, BoundaryFormat::Legacy(_));

    for (hydro, &coverage) in data.hydros.iter().zip(&seeds.weight) {
        if !(coverage > 0.0 && coverage < 1.0) {
            continue;
        }
        let label = hydro.label();
        ctx.record_at(
            "scenarios/inflow_history.parquet",
            EntityLocator::Labelled {
                label: label.clone(),
            },
            InflowSeedingDiagnostic::PartialCurrentPeriod {
                hydro: label,
                period_start: in_progress.start,
                period_end: first_stage.start_date,
                coverage,
                legacy_format,
            },
        );
    }
}

/// Warns when the first stage's season is unresolvable
/// (mirrors `derive_inflow_seeds` zero-seed path). Distinct from Layer 5b's
/// schema validity check.
fn warn_unresolvable_first_stage_season(data: &ParsedData, ctx: &mut ValidationContext) {
    if max_seed_lag_depth(data) == 0 || data.hydros.is_empty() {
        return;
    }
    let Some(first_stage) = first_study_stage(data) else {
        return;
    };

    let unresolvable = match (&data.stages.policy_graph.season_map, first_stage.season_id) {
        (Some(season_map), Some(season_id)) => {
            !season_map.seasons.iter().any(|s| s.id == season_id)
        }
        _ => true,
    };
    if !unresolvable {
        return;
    }

    let format = data.boundary_format;
    ctx.record(
        format.plant_values_file(),
        None::<String>,
        InflowSeedingDiagnostic::FirstSeasonUnresolved {
            hydros: data.hydros.iter().map(Hydro::label).collect(),
            legacy_format: matches!(format, BoundaryFormat::Legacy(_)),
        },
    );
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::cast_precision_loss
)]
mod tests {
    use super::*;
    use crate::scenarios::InflowAnnualComponentRow;
    use crate::test_support::*;
    use crate::validation::ErrorKind;
    use crate::validation::schema::BoundaryFormat;
    use novomodelo_core::test_support::{MonthlyLabels, monthly_season_map, single_block};
    use novomodelo_core::{RecentObservation, SeasonMap};

    fn history_row(
        hydro_id: i32,
        start: chrono::NaiveDate,
        end: chrono::NaiveDate,
    ) -> crate::InflowHistoryRow {
        crate::InflowHistoryRow {
            hydro_id: EntityId::from(hydro_id),
            start_date: start,
            end_date: end,
            value_m3s: 500.0,
        }
    }

    // ── Rows 1-2: slot coverage ────────────────────────────────────────────

    /// PD-2: a pure estimation-path case (`inflow_ar_coefficients` absent,
    /// only an annual component) must skip slot-coverage entirely, even with
    /// a badly under-covered record that would otherwise error on every slot.
    #[test]
    fn test_estimation_path_without_ar_coefficients_skips_slot_coverage() {
        let mut stages = make_stages_with_seasons(3, true);
        stages.stages[0].season_id = Some(0);
        let mut data = make_data_estimation(
            vec![make_hydro(1, None)],
            stages,
            vec![history_row(1, date(1999, 12, 20), date(2000, 1, 1))],
        );
        data.inflow_annual_components = vec![annual_component_row(1)];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "the estimation path (inflow_ar_coefficients empty) must skip \
             slot-coverage checks entirely, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn test_sixty_stage_monthly_order_six_full_coverage_no_error() {
        let mut stages = make_stages_with_seasons(60, true);
        stages.stages[0].season_id = Some(0);
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.inflow_ar_coefficients = (1..=6).map(|lag| make_ar_row(1, 0, lag)).collect();
        data.inflow_history = vec![history_row(1, date(1999, 7, 1), date(2000, 1, 1))];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "full coverage of slots 1..=6 must not error, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn test_ar_slot_gap_errors_naming_slot_and_hydro() {
        let mut stages = make_stages_with_seasons(60, true);
        stages.stages[0].season_id = Some(0);
        let mut data = make_data(
            vec![make_hydro(1, None), make_hydro(7, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.hydros[0].name = "ITAIPU".to_string();
        data.hydros[1].name = "FURNAS".to_string();
        data.inflow_ar_coefficients = (1..=6).map(|lag| make_ar_row(1, 0, lag)).collect();
        data.inflow_history = vec![
            history_row(1, date(1999, 7, 1), date(2000, 1, 1)),
            history_row(7, date(1999, 7, 1), date(1999, 10, 1)),
            history_row(7, date(1999, 11, 1), date(2000, 1, 1)),
        ];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"slot 3 lag seed requires full coverage (coverage == 1.0) at load time but is not fully covered for: Hydro "FURNAS" (id=7); supply inflow_history/recent_observations windows spanning slot 3's season occurrence"#,
        );

        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("slot 3")
                    && e.message().contains(r#"Hydro "FURNAS" (id=7)"#)),
            "expected a slot-3 gap naming Hydro 7, got: {errors:?}"
        );
        assert!(
            !errors
                .iter()
                .any(|e| e.message().contains("slot") && e.message().contains("ITAIPU")),
            "hydro 1's full coverage must not error, got: {errors:?}"
        );
    }

    /// The six-stage weekly-into-monthly layout (April via W1-W5, May via M2)
    /// finalizes exactly 2 season periods (`n_fin = 2`); with a classical AR
    /// order dominated by `L_state - n_fin` and an annual component present,
    /// `L_state = 12`.
    fn weekly_monthly_two_month_stages() -> crate::stages::StagesData {
        use novomodelo_core::HorizonGraph;
        use novomodelo_core::temporal::PolicyGraphType;

        let season_map = monthly_season_map(MonthlyLabels::OneBased);

        let make =
            |index: usize, start: chrono::NaiveDate, end: chrono::NaiveDate, season_id: usize| {
                let mut stage = make_stage(i32::try_from(index).unwrap());
                stage.index = index;
                stage.start_date = start;
                stage.end_date = end;
                stage.season_id = Some(season_id);
                stage.blocks = single_block("SINGLE", (end - start).num_days() as f64 * 24.0);
                stage
            };

        let stages = vec![
            make(0, date(2026, 3, 28), date(2026, 4, 4), 3),
            make(1, date(2026, 4, 4), date(2026, 4, 11), 3),
            make(2, date(2026, 4, 11), date(2026, 4, 18), 3),
            make(3, date(2026, 4, 18), date(2026, 4, 25), 3),
            make(4, date(2026, 4, 25), date(2026, 5, 2), 3),
            make(5, date(2026, 5, 2), date(2026, 6, 1), 4),
        ];

        crate::stages::StagesData {
            openings_declared: std::collections::HashSet::new(),
            post_study: crate::stages::PostStudyCalendars::default(),
            stages,
            policy_graph: HorizonGraph {
                stage_discount_rate_overrides: std::collections::BTreeMap::new(),
                graph_type: PolicyGraphType::FiniteHorizon,
                annual_discount_rate: 0.06,
                transitions: vec![],
                nodes: Vec::new(),
                season_map: Some(season_map),
            },
        }
    }

    fn annual_component_row(hydro_id: i32) -> InflowAnnualComponentRow {
        InflowAnnualComponentRow {
            hydro_id: EntityId::from(hydro_id),
            stage_id: 0,
            annual_coefficient: -0.25,
            annual_mean_m3s: 1500.0,
            annual_std_m3s: 300.0,
        }
    }

    #[test]
    fn test_eleven_month_record_l_state_12_n_fin_2_slot12_info_no_error() {
        let stages = weekly_monthly_two_month_stages();
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.inflow_ar_coefficients = vec![make_ar_row(1, 0, 1)];
        data.inflow_annual_components = vec![annual_component_row(1)];
        data.inflow_history = vec![history_row(1, date(2025, 5, 1), date(2026, 4, 1))];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"slot 12 lag seed is not fully covered for: Hydro "FURNAS" (id=1); slot 12 exceeds max(max_AR_order, L_state - n_fin) and is never read at the terminal boundary, so the partial or zero seed there is harmless"#,
        );

        assert!(
            !ctx.has_errors(),
            "an 11-month record covering slots 1..=11 must not error, got: {:?}",
            ctx.errors()
        );
        assert!(
            ctx.warnings()
                .iter()
                .any(|w| w.kind() == ErrorKind::ModelQuality && w.message().contains("slot 12")),
            "expected a slot-12 zero-fill info diagnostic, got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn test_nine_month_record_errors_naming_slot_10_and_hydros() {
        let stages = weekly_monthly_two_month_stages();
        let mut data = make_data(
            vec![make_hydro(1, None), make_hydro(2, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.hydros[1].name = "ITAIPU".to_string();
        data.inflow_ar_coefficients = vec![make_ar_row(1, 0, 1), make_ar_row(2, 0, 1)];
        data.inflow_annual_components = vec![annual_component_row(1)];
        data.inflow_history = vec![
            history_row(1, date(2025, 7, 1), date(2026, 4, 1)),
            history_row(2, date(2025, 7, 1), date(2026, 4, 1)),
        ];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("slot 10")
                    && e.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                    && e.message().contains(r#"Hydro "ITAIPU" (id=2)"#)),
            "expected a slot-10 gap naming both hydros, got: {errors:?}"
        );
        assert_message(
            &ctx,
            "slot 11 lag seed is not fully covered for: Hydro \"FURNAS\" (id=1), Hydro \"ITAIPU\" \
             (id=2); slot 11 exceeds max(max_AR_order, L_state - n_fin) and is never read at the \
             terminal boundary, so the partial or zero seed there is harmless",
        );
    }

    // ── Row 3: conditioning-window bound ───────────────────────────────────

    #[test]
    fn test_conditioning_window_extending_past_study_start_errors() {
        let data_stages = make_stages(vec![0, 1, 2]);
        let mut hydro = make_hydro(1, None);
        hydro.name = "FURNAS".to_string();
        let mut data = make_data(vec![hydro], vec![], vec![], data_stages, vec![], vec![]);
        data.initial_conditions.recent_observations = vec![RecentObservation {
            hydro_id: EntityId::from(1),
            start_date: date(2023, 12, 20),
            end_date: date(2024, 1, 10),
            value_m3s: 200.0,
        }];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        let errors = ctx.errors();
        assert!(
            errors.iter().any(|e| e.kind() == ErrorKind::InvalidValue
                && e.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                && e.message().contains("study")),
            "a conditioning window extending past study_start must error, got: {errors:?}"
        );
    }

    #[test]
    fn test_conditioning_window_ending_at_study_start_no_error() {
        let data_stages = make_stages(vec![0, 1, 2]);
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            data_stages,
            vec![],
            vec![],
        );
        data.initial_conditions.recent_observations = vec![RecentObservation {
            hydro_id: EntityId::from(1),
            start_date: date(2023, 12, 1),
            end_date: date(2024, 1, 1),
            value_m3s: 200.0,
        }];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        assert!(
            !ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::InvalidValue),
            "a fully pre-study window ending exactly at study_start must not error, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn current_format_conditioning_diagnostics_name_boundary_file() {
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2]),
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.initial_conditions.recent_observations = vec![RecentObservation {
            hydro_id: EntityId::from(1),
            start_date: date(2023, 12, 20),
            end_date: date(2024, 1, 10),
            value_m3s: -4.0,
        }];
        let mut legacy = ValidationContext::new();
        validate_inflow_seeding(&data, &mut legacy);
        crate::test_support::assert_message(
            &legacy,
            r#"Hydro "FURNAS" (id=1): recent_observations window [2023-12-20, 2024-01-10) extends past the study start 2024-01-01, into the solved study itself; a conditioning window must stay entirely pre-study"#,
        );
        assert!(
            legacy
                .errors()
                .iter()
                .chain(legacy.warnings().iter())
                .all(|e| {
                    e.file.to_string_lossy() == "initial_conditions.json"
                        && e.message().contains("recent_observations")
                }),
            "control: legacy wording, got: {:?}",
            legacy.errors()
        );

        data.boundary_format = BoundaryFormat::Current;
        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"1 recent_inflows value(s) are negative (most negative -4 m³/s at Hydro "FURNAS" (id=1)); accepted as incremental inflow, and the inflow non-negativity method `truncation_with_penalty` lets the LP lift a negative inflow up to zero at penalties.json hydro.inflow_nonnegativity_cost"#,
        );
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): recent_inflows window [2023-12-20, 2024-01-10) extends past the study start 2024-01-01, into the solved study itself; a conditioning window must stay entirely pre-study"#,
        );

        let (errors, warnings) = (ctx.errors(), ctx.warnings());
        assert_eq!(errors.len(), 1, "got: {errors:?}");
        assert_eq!(warnings.len(), 1, "got: {warnings:?}");
        for entry in errors.into_iter().chain(warnings) {
            assert_eq!(entry.file.to_string_lossy(), "boundary_conditions.json");
            assert!(
                entry.message().contains("recent_inflows")
                    && !entry.message().contains("recent_observations"),
                "got: {}",
                entry.message()
            );
        }
    }

    #[test]
    fn current_format_lag_seed_diagnostics_name_recent_inflows() {
        let mut stages = make_stages_with_seasons(60, true);
        stages.stages[0].season_id = Some(0);
        let mut data = make_data(
            vec![make_hydro(7, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.inflow_ar_coefficients = (1..=6).map(|lag| make_ar_row(7, 0, lag)).collect();
        data.inflow_history = vec![
            history_row(7, date(1999, 7, 1), date(1999, 10, 1)),
            history_row(7, date(1999, 11, 1), date(2000, 1, 1)),
        ];
        let slot_gap = |ctx: &ValidationContext| {
            let errors = ctx.errors();
            let gaps: Vec<_> = errors
                .iter()
                .filter(|e| e.message().contains("slot 3"))
                .collect();
            assert_eq!(gaps.len(), 1, "got: {errors:?}");
            assert_eq!(
                gaps[0].file.to_string_lossy(),
                "scenarios/inflow_history.parquet"
            );
            gaps[0].message().clone()
        };

        let mut legacy = ValidationContext::new();
        validate_inflow_seeding(&data, &mut legacy);
        assert!(slot_gap(&legacy).ends_with(
            "supply inflow_history/recent_observations windows spanning slot 3's season occurrence"
        ),);

        data.boundary_format = BoundaryFormat::Current;
        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);
        assert!(slot_gap(&ctx).ends_with(
            "supply inflow_history/recent_inflows windows spanning slot 3's season occurrence"
        ),);
    }

    #[test]
    fn current_format_unresolvable_season_warning_names_boundary_file() {
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2]),
            vec![],
            vec![],
        );
        data.inflow_ar_coefficients = vec![make_ar_row(1, 0, 1)];
        data.boundary_format = BoundaryFormat::Current;

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        let warnings = ctx.warnings();
        assert_eq!(warnings.len(), 1, "got: {warnings:?}");
        assert_eq!(
            warnings[0].file.to_string_lossy(),
            "boundary_conditions.json"
        );
        assert!(
            warnings[0]
                .message()
                .ends_with("provide season_map/season_id or recent_inflows"),
            "got: {}",
            warnings[0].message()
        );
    }

    // ── Row 4: in-progress partial-coverage advisory ───────────────────────

    #[test]
    fn test_partial_inprogress_coverage_emits_single_warning_with_fraction() {
        let mut stages = make_stages(vec![0, 1, 2]);
        stages.stages[0].start_date = date(2026, 4, 11);
        stages.stages[0].end_date = date(2026, 5, 2);
        stages.stages[0].season_id = Some(3);
        stages.policy_graph.season_map = Some(monthly_season_map(MonthlyLabels::ZeroBased));
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.inflow_history = vec![history_row(1, date(2026, 4, 1), date(2026, 4, 11))];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        let expected_fraction = 10.0 * 24.0 / (30.0 * 24.0);
        let matches: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::ModelQuality
                    && w.entity.as_deref() == Some("Hydro \"FURNAS\" (id=1)")
                    && w.message().contains(&format!("{expected_fraction}"))
            })
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "expected exactly one in-progress partial-coverage warning naming the fraction, got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn test_full_coverage_record_no_diagnostics() {
        let stages = make_stages_with_seasons(3, true);
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.inflow_ar_coefficients = vec![make_ar_row(1, 0, 1), make_ar_row(1, 0, 2)];
        data.inflow_history = vec![history_row(1, date(1999, 11, 1), date(2000, 1, 1))];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        assert!(!ctx.has_errors(), "got: {:?}", ctx.errors());
        assert!(ctx.warnings().is_empty(), "got: {:?}", ctx.warnings());
    }

    // ── Row 5 (PD-1): unresolvable first-stage season ──────────────────────

    #[test]
    fn test_unresolvable_first_stage_season_emits_zero_fill_warning() {
        let stages = make_stages(vec![0, 1, 2]); // no season_map, no season_id
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.hydros[0].name = "FURNAS".to_string();
        data.inflow_ar_coefficients = vec![make_ar_row(1, 0, 1)];

        let mut ctx = ValidationContext::new();
        validate_inflow_seeding(&data, &mut ctx);

        assert!(
            ctx.warnings()
                .iter()
                .any(|w| w.kind() == ErrorKind::ModelQuality
                    && w.message().contains("no resolvable season")
                    && w.message().contains("Hydro \"FURNAS\" (id=1)")),
            "expected the unresolvable-season zero-fill warning, got: {:?}",
            ctx.warnings()
        );
    }

    // ── Row 6: non-monthly annual component reject ─────────────────────────

    fn season_map_with_cycle(cycle: SeasonCycleType) -> SeasonMap {
        use novomodelo_core::temporal::SeasonDefinition;
        SeasonMap {
            cycle_type: cycle,
            seasons: vec![SeasonDefinition {
                id: 0,
                label: "S0".to_string(),
                month_start: 1,
                day_start: None,
                month_end: None,
                day_end: None,
            }],
        }
    }

    fn par_cycle_data(season_map: SeasonMap) -> ParsedData {
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages(vec![0, 1, 2]),
            vec![],
            vec![],
        );
        data.stages.stages[0].season_id = Some(0);
        data.stages.policy_graph.season_map = Some(season_map);
        data
    }

    #[test]
    fn test_annual_component_non_monthly_rejects_from_inflow_seeding() {
        let mut data = par_cycle_data(season_map_with_cycle(SeasonCycleType::Weekly));
        data.inflow_annual_components = vec![annual_component_row(1)];

        let mut ctx = ValidationContext::new();
        check_annual_component_monthly_only(&data, &mut ctx);

        assert!(
            ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("monthly-exclusive")),
            "expected a monthly-exclusive reject from inflow_seeding, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn test_weekly_cycle_with_annual_component_rejects_naming_monthly_exclusive() {
        let mut data = par_cycle_data(season_map_with_cycle(SeasonCycleType::Weekly));
        data.inflow_annual_components = vec![annual_component_row(1)];

        let mut ctx = ValidationContext::new();
        check_annual_component_monthly_only(&data, &mut ctx);

        let errors = ctx.errors();
        assert_eq!(errors.len(), 1, "exactly one reject, got: {errors:?}");
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("Weekly")
                    && e.message().contains("monthly-exclusive")),
            "expected a Weekly PAR(p)-A monthly-exclusive reject, got: {errors:?}"
        );
    }

    #[test]
    fn test_monthly_cycle_with_annual_component_no_reject() {
        let mut data = par_cycle_data(monthly_season_map(MonthlyLabels::ZeroBased));
        data.inflow_annual_components = vec![annual_component_row(1)];

        let mut ctx = ValidationContext::new();
        check_annual_component_monthly_only(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a Monthly-cycle study with an annual component must not reject, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn test_weekly_cycle_without_annual_component_no_reject() {
        let data = par_cycle_data(season_map_with_cycle(SeasonCycleType::Weekly));

        let mut ctx = ValidationContext::new();
        check_annual_component_monthly_only(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a Weekly-cycle study with no annual component must not reject, got: {:?}",
            ctx.errors()
        );
    }

    // ── Row 7: negative realized inflows ──────────────────────────────────

    fn negative_inflow_data() -> ParsedData {
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            make_stages_with_seasons(3, true),
            vec![],
            vec![],
        );
        data.inflow_history = vec![
            crate::InflowHistoryRow {
                hydro_id: EntityId::from(1),
                start_date: date(1999, 11, 1),
                end_date: date(1999, 12, 1),
                value_m3s: -12.0,
            },
            crate::InflowHistoryRow {
                hydro_id: EntityId::from(2),
                start_date: date(1999, 12, 1),
                end_date: date(2000, 1, 1),
                value_m3s: -30.0,
            },
        ];
        data.initial_conditions.recent_observations = vec![RecentObservation {
            hydro_id: EntityId::from(1),
            start_date: date(2000, 1, 1),
            end_date: date(2000, 1, 8),
            value_m3s: -4.0,
        }];
        data
    }

    #[test]
    fn test_negative_realized_inflows_warn_once_per_file_naming_the_worst() {
        let data = negative_inflow_data();

        let mut ctx = ValidationContext::new();
        report_negative_realized_inflows(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "negative incremental inflow must warn, never reject, got: {:?}",
            ctx.errors()
        );
        let warnings = ctx.warnings();
        assert_eq!(
            warnings.len(),
            2,
            "one warning per file, not per row, got: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.kind() == ErrorKind::ModelQuality
                && w.file.ends_with("inflow_history.parquet")
                && w.message().contains('2')
                && w.message().contains("-30")
                && w.message().contains("Hydro (id=2)")),
            "expected the history warning to name the count and the worst offender, got: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.kind() == ErrorKind::ModelQuality
                && w.file.ends_with("initial_conditions.json")
                && w.message().contains("-4")
                && w.message().contains("(id=1)")),
            "expected the observation warning to name its own worst offender, got: {warnings:?}"
        );
    }

    #[test]
    fn test_negative_realized_inflow_warning_states_the_configured_method() {
        let cases = [
            (InflowNonNegativityMethod::None, "`none` adds no water"),
            (
                InflowNonNegativityMethod::Truncation,
                "`truncation` lifts a negative inflow to zero at no cost",
            ),
            (
                InflowNonNegativityMethod::Penalty,
                "`penalty` lets the LP add water to a negative inflow",
            ),
            (
                InflowNonNegativityMethod::TruncationWithPenalty,
                "`truncation_with_penalty` lets the LP lift a negative inflow up to zero",
            ),
        ];
        for (method, expected) in cases {
            let mut data = negative_inflow_data();
            data.config.modeling.inflow_non_negativity.method = method;

            let mut ctx = ValidationContext::new();
            report_negative_realized_inflows(&data, &mut ctx);

            let warnings = ctx.warnings();
            assert_eq!(warnings.len(), 2, "{method:?}: {warnings:?}");
            assert!(
                warnings.iter().all(|w| w.message().contains(expected)),
                "{method:?} must state its treatment, got: {warnings:?}"
            );
        }
    }

    #[test]
    fn test_non_negative_realized_inflows_produce_no_warning() {
        let mut data = negative_inflow_data();
        for row in &mut data.inflow_history {
            row.value_m3s = 500.0;
        }
        data.initial_conditions.recent_observations[0].value_m3s = 0.0;

        let mut ctx = ValidationContext::new();
        report_negative_realized_inflows(&data, &mut ctx);

        assert!(
            ctx.warnings().is_empty(),
            "no negative value must produce no warning, got: {:?}",
            ctx.warnings()
        );
    }

    fn order_six_data() -> ParsedData {
        let stages = make_stages_with_seasons(60, true);
        let mut data = make_data(
            vec![make_hydro(1, None)],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.inflow_ar_coefficients = (1..=6).map(|lag| make_ar_row(1, 0, lag)).collect();
        data
    }

    #[test]
    fn test_seed_lag_depth_is_the_classical_ar_order() {
        assert_eq!(max_seed_lag_depth(&order_six_data()), 6);
    }

    #[test]
    fn inflow_seeding_display_matches_the_pre_migration_text() {
        use super::InflowSeedingDiagnostic as D;

        let hydro = |name: &str, id: i32| EntityLabel::hydro(name, EntityId(id));
        let negative = |field: &str, method| D::NegativeRecord {
            field: field.to_string(),
            count: 2,
            worst_value_m3s: -30.0,
            worst_hydro: hydro("ITAIPU", 2),
            method,
        };
        let table: Vec<(D, &str, &str)> = vec![
            (
                negative("inflow_history", InflowNonNegativityMethod::None),
                "semantic.5a.34a",
                "2 inflow_history value(s) are negative (most negative -30 m³/s at Hydro \"ITAIPU\" (id=2)); accepted as incremental inflow, and the inflow non-negativity method `none` adds no water to a negative inflow, so a stage may become infeasible",
            ),
            (
                negative("inflow_history", InflowNonNegativityMethod::Truncation),
                "semantic.5a.34a",
                "2 inflow_history value(s) are negative (most negative -30 m³/s at Hydro \"ITAIPU\" (id=2)); accepted as incremental inflow, and the inflow non-negativity method `truncation` lifts a negative inflow to zero at no cost",
            ),
            (
                negative("recent_observations", InflowNonNegativityMethod::Penalty),
                "semantic.5a.34a",
                "2 recent_observations value(s) are negative (most negative -30 m³/s at Hydro \"ITAIPU\" (id=2)); accepted as incremental inflow, and the inflow non-negativity method `penalty` lets the LP add water to a negative inflow at penalties.json hydro.inflow_nonnegativity_cost",
            ),
            (
                negative(
                    "inflow_history",
                    InflowNonNegativityMethod::TruncationWithPenalty,
                ),
                "semantic.5a.34a",
                "2 inflow_history value(s) are negative (most negative -30 m³/s at Hydro \"ITAIPU\" (id=2)); accepted as incremental inflow, and the inflow non-negativity method `truncation_with_penalty` lets the LP lift a negative inflow up to zero at penalties.json hydro.inflow_nonnegativity_cost",
            ),
            (
                D::AnnualComponentNotMonthly {
                    annual_component_row_count: 12,
                    cycle_type: SeasonCycleType::Weekly,
                },
                "semantic.5a.29",
                "the study supplies 12 inflow annual component row(s) under a Weekly season cycle; PAR(p)-A (the annual/long-memory extension) is monthly-exclusive by design — declare a Monthly season cycle or remove the annual component",
            ),
            (
                D::AnnualComponentNotMonthly {
                    annual_component_row_count: 1,
                    cycle_type: SeasonCycleType::Custom,
                },
                "semantic.5a.29",
                "the study supplies 1 inflow annual component row(s) under a Custom season cycle; PAR(p)-A (the annual/long-memory extension) is monthly-exclusive by design — declare a Monthly season cycle or remove the annual component",
            ),
            (
                D::ReadSlotUncovered {
                    slot: 3,
                    hydros: vec![hydro("FURNAS", 1), hydro("LAJES", 7)],
                    legacy_format: false,
                },
                "semantic.5a.30",
                "slot 3 lag seed requires full coverage (coverage == 1.0) at load time but is not fully covered for: Hydro \"FURNAS\" (id=1), Hydro \"LAJES\" (id=7); supply inflow_history/recent_inflows windows spanning slot 3's season occurrence",
            ),
            (
                D::ReadSlotUncovered {
                    slot: 3,
                    hydros: vec![hydro("LAJES", 7)],
                    legacy_format: true,
                },
                "semantic.5a.30",
                "slot 3 lag seed requires full coverage (coverage == 1.0) at load time but is not fully covered for: Hydro \"LAJES\" (id=7); supply inflow_history/recent_observations windows spanning slot 3's season occurrence",
            ),
            (
                D::UnreadSlotUncovered {
                    slot: 11,
                    hydros: vec![hydro("FURNAS", 1), hydro("LAJES", 7)],
                },
                "semantic.5a.31",
                "slot 11 lag seed is not fully covered for: Hydro \"FURNAS\" (id=1), Hydro \"LAJES\" (id=7); slot 11 exceeds max(max_AR_order, L_state - n_fin) and is never read at the terminal boundary, so the partial or zero seed there is harmless",
            ),
            (
                D::ConditioningPastStudyStart {
                    hydro: hydro("FURNAS", 1),
                    window_start: date(2025, 12, 1),
                    window_end: date(2026, 2, 1),
                    study_start: date(2026, 1, 1),
                    legacy_format: false,
                },
                "semantic.5a.32",
                "Hydro \"FURNAS\" (id=1): recent_inflows window [2025-12-01, 2026-02-01) extends past the study start 2026-01-01, into the solved study itself; a conditioning window must stay entirely pre-study",
            ),
            (
                D::ConditioningPastStudyStart {
                    hydro: hydro("FURNAS", 1),
                    window_start: date(2025, 12, 1),
                    window_end: date(2026, 2, 1),
                    study_start: date(2026, 1, 1),
                    legacy_format: true,
                },
                "semantic.5a.32",
                "Hydro \"FURNAS\" (id=1): recent_observations window [2025-12-01, 2026-02-01) extends past the study start 2026-01-01, into the solved study itself; a conditioning window must stay entirely pre-study",
            ),
            (
                D::PartialCurrentPeriod {
                    hydro: hydro("FURNAS", 1),
                    period_start: date(2026, 1, 1),
                    period_end: date(2026, 1, 15),
                    coverage: 0.5,
                    legacy_format: false,
                },
                "semantic.5a.33",
                "Hydro \"FURNAS\" (id=1): the in-progress period [2026-01-01, 2026-01-15) is covered only a fraction 0.5 of the way by inflow_history/recent_inflows; the accumulator seed reflects this partial period",
            ),
            (
                D::PartialCurrentPeriod {
                    hydro: hydro("FURNAS", 1),
                    period_start: date(2026, 1, 1),
                    period_end: date(2026, 1, 15),
                    coverage: 0.5,
                    legacy_format: true,
                },
                "semantic.5a.33",
                "Hydro \"FURNAS\" (id=1): the in-progress period [2026-01-01, 2026-01-15) is covered only a fraction 0.5 of the way by inflow_history/recent_observations; the accumulator seed reflects this partial period",
            ),
            (
                D::FirstSeasonUnresolved {
                    hydros: vec![hydro("FURNAS", 1), hydro("LAJES", 7)],
                    legacy_format: false,
                },
                "semantic.5a.34",
                "Hydro \"FURNAS\" (id=1), Hydro \"LAJES\" (id=7): initial inflow lags seed to 0 — no resolvable season; provide season_map/season_id or recent_inflows",
            ),
            (
                D::FirstSeasonUnresolved {
                    hydros: vec![hydro("FURNAS", 1)],
                    legacy_format: true,
                },
                "semantic.5a.34",
                "Hydro \"FURNAS\" (id=1): initial inflow lags seed to 0 — no resolvable season; provide season_map/season_id or recent_observations",
            ),
        ];

        for (diagnostic, id, text) in &table {
            assert_eq!(diagnostic.rule().id, *id, "{diagnostic:?}");
            assert_eq!(&diagnostic.to_string(), text, "{diagnostic:?}");
        }
        for (name, sample) in D::samples() {
            assert!(
                table.iter().any(|(diagnostic, _, _)| *diagnostic == sample),
                "sample {name} has no row in the oracle table"
            );
        }
    }
}
