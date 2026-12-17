//! Layer 5a — water travel-time arc validation (config-time gates only).
//!
//! Validates `Hydro::travel_time_hours` and its `InitialConditions::past_defluences`
//! history before the arc is sized into any solver-side state. Runtime
//! conservation checks and recourse-feasibility rows live downstream, not here.
//!
//! Its rules are the `travel_time.*` entries of [`RULES`](crate::validation::rules::RULES).

use std::fmt;

use chrono::NaiveDate;
use novomodelo_core::{
    BlockMode, EntityId, EntityLabel, Hydro, Stage, hydro_label, window_period_reach_depth,
    window_reaches_any_period,
};

use super::super::{
    ValidationContext,
    referential::EntityLocator,
    rules::{self, ValidationRule},
    schema::ParsedData,
};

/// Below this `max_t(t_v/h_t)` ratio, cross-stage transport carries a
/// mass-fraction small enough to treat as negligible.
const NEGLIGIBLE_RATIO_THRESHOLD: f64 = 0.01;

// ── TravelTimeDiagnostic ──────────────────────────────────────────────────────

/// A finding of the water travel-time checks; the variants carry the values its message is
/// built from, and the `Display` text is the English rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum TravelTimeDiagnostic {
    /// A hydro's `travel_time_hours` is not finite or is negative.
    NotFiniteOrNegative {
        /// The hydro.
        hydro: EntityLabel,
        /// The declared `travel_time_hours`.
        travel_time_hours: f64,
    },
    /// A hydro declares `travel_time_hours` of zero, which creates no arc.
    ZeroTreatedAsUndeclared {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A hydro's `travel_time_hours` is negligible against every study stage length.
    Negligible {
        /// The hydro.
        hydro: EntityLabel,
        /// The declared `travel_time_hours`.
        travel_time_hours: f64,
        /// The largest ratio of `travel_time_hours` to a study stage length.
        max_ratio: f64,
        /// The ratio below which the arc is negligible.
        threshold: f64,
    },
    /// A hydro's `travel_time_hours` exceeds the study horizon remaining from a stage.
    BeyondHorizon {
        /// The hydro.
        hydro: EntityLabel,
        /// The declared `travel_time_hours`.
        travel_time_hours: f64,
        /// First stage from which the arc is inert.
        stage: usize,
    },
    /// A declared arc's `past_defluences` windows leave part of its transit span uncovered.
    DefluencesUncovered {
        /// The hydro.
        hydro: EntityLabel,
        /// The declared `travel_time_hours`.
        travel_time_hours: f64,
        /// The first study stage's start date.
        study_start: NaiveDate,
        /// Hours before the study start the windows cover.
        covered_hours: f64,
    },
    /// A `past_defluences` window ends after the study start.
    DefluenceFutureDated {
        /// The hydro.
        hydro: EntityLabel,
        /// Window `start_date`.
        window_start: NaiveDate,
        /// Window `end_date`.
        window_end: NaiveDate,
        /// The first study stage's start date.
        study_start: NaiveDate,
    },
    /// Arcs with different `travel_time_hours` feed one downstream plant under a
    /// chronological stage.
    HeterogeneousConfluence {
        /// The downstream hydro.
        downstream: EntityLabel,
        /// Each arc into the downstream plant: its hydro and `travel_time_hours`.
        arcs: Vec<(EntityLabel, f64)>,
    },
    /// A declared arc releases while its downstream hydro has not reached `Operating`.
    DownstreamNotOperating {
        /// The downstream hydro.
        downstream: EntityLabel,
        /// The hydro declaring the arc.
        hydro: EntityLabel,
        /// The arc's `travel_time_hours`.
        travel_time_hours: f64,
        /// Stage at which the release anchors.
        anchor_stage: usize,
        /// Last stage of the arrival window.
        window_end_stage: usize,
    },
}

impl TravelTimeDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::NotFiniteOrNegative { .. } => &rules::TRAVEL_TIME_INVALID,
            Self::ZeroTreatedAsUndeclared { .. } => &rules::TRAVEL_TIME_ZERO,
            Self::Negligible { .. } => &rules::TRAVEL_TIME_NEGLIGIBLE,
            Self::BeyondHorizon { .. } => &rules::TRAVEL_TIME_BEYOND_HORIZON,
            Self::DefluencesUncovered { .. } => &rules::TRAVEL_TIME_DEFLUENCES_UNCOVERED,
            Self::DefluenceFutureDated { .. } => &rules::TRAVEL_TIME_DEFLUENCE_FUTURE_DATED,
            Self::HeterogeneousConfluence { .. } => &rules::TRAVEL_TIME_HETEROGENEOUS_CONFLUENCE,
            Self::DownstreamNotOperating { .. } => &rules::TRAVEL_TIME_DOWNSTREAM_NOT_OPERATING,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::test_support::date;

        let furnas = || EntityLabel::hydro("FURNAS", EntityId(3));
        vec![
            (
                "NotFiniteOrNegative",
                Self::NotFiniteOrNegative {
                    hydro: furnas(),
                    travel_time_hours: -1.5,
                },
            ),
            (
                "ZeroTreatedAsUndeclared",
                Self::ZeroTreatedAsUndeclared { hydro: furnas() },
            ),
            (
                "Negligible",
                Self::Negligible {
                    hydro: furnas(),
                    travel_time_hours: 2.5,
                    max_ratio: 0.003_472_222,
                    threshold: NEGLIGIBLE_RATIO_THRESHOLD,
                },
            ),
            (
                "BeyondHorizon",
                Self::BeyondHorizon {
                    hydro: furnas(),
                    travel_time_hours: 2000.0,
                    stage: 1,
                },
            ),
            (
                "DefluencesUncovered",
                Self::DefluencesUncovered {
                    hydro: furnas(),
                    travel_time_hours: 72.0,
                    study_start: date(2024, 1, 1),
                    covered_hours: 48.0,
                },
            ),
            (
                "DefluenceFutureDated",
                Self::DefluenceFutureDated {
                    hydro: furnas(),
                    window_start: date(2023, 12, 25),
                    window_end: date(2024, 1, 8),
                    study_start: date(2024, 1, 1),
                },
            ),
            (
                "HeterogeneousConfluence",
                Self::HeterogeneousConfluence {
                    downstream: EntityLabel::hydro("ITAIPU", EntityId(9)),
                    arcs: vec![
                        (furnas(), 24.0),
                        (EntityLabel::hydro("TUCURUI", EntityId(4)), 48.5),
                    ],
                },
            ),
            (
                "DownstreamNotOperating",
                Self::DownstreamNotOperating {
                    downstream: EntityLabel::hydro("ITAIPU", EntityId(9)),
                    hydro: furnas(),
                    travel_time_hours: 72.0,
                    anchor_stage: 0,
                    window_end_stage: 1,
                },
            ),
        ]
    }
}

impl fmt::Display for TravelTimeDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFiniteOrNegative {
                hydro,
                travel_time_hours,
            } => write!(
                f,
                "{hydro}: travel_time_hours must be finite and >= 0.0, got {travel_time_hours}"
            ),
            Self::ZeroTreatedAsUndeclared { hydro } => write!(
                f,
                "{hydro}: travel_time_hours == 0.0 is treated as undeclared \
                 (instantaneous transfer); no cross-stage arc is created"
            ),
            Self::Negligible {
                hydro,
                travel_time_hours,
                max_ratio,
                threshold,
            } => write!(
                f,
                "{hydro}: travel_time_hours ({travel_time_hours}) is negligible relative to every study \
                 stage length (max t_v/h_t = {max_ratio:.4} < {threshold}); \
                 consider not declaring this arc"
            ),
            Self::BeyondHorizon {
                hydro,
                travel_time_hours,
                stage,
            } => write!(
                f,
                "{hydro}: travel_time_hours ({travel_time_hours}) exceeds the remaining study horizon \
                 from stage {stage}; the arc is economically inert from stage {stage} onward"
            ),
            Self::DefluencesUncovered {
                hydro,
                travel_time_hours,
                study_start,
                covered_hours,
            } => write!(
                f,
                "{hydro}: declared arc (travel_time_hours={travel_time_hours}) requires past_defluences \
                 windows covering (0, {travel_time_hours}] hours before the study start {study_start}; coverage reaches \
                 only {covered_hours} hour(s), leaving ({covered_hours}, {travel_time_hours}] uncovered — supply contiguous \
                 pre-study release windows ending at {study_start} and reaching {travel_time_hours} hours back"
            ),
            Self::DefluenceFutureDated {
                hydro,
                window_start,
                window_end,
                study_start,
            } => write!(
                f,
                "{hydro}: past_defluences window [{window_start}, {window_end}) ends after the study \
                 start {study_start}; a defluence window must be entirely pre-study"
            ),
            Self::HeterogeneousConfluence { downstream, arcs } => {
                let arc_desc = arcs
                    .iter()
                    .map(|(hydro, t)| format!("{hydro} (travel_time_hours={t})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    f,
                    "{downstream}: chronological confluence with heterogeneous travel \
                     times is unsupported in v1 — {} declared arcs feed this downstream plant with \
                     differing travel_time_hours ({arc_desc}); align the arcs' travel_time_hours or \
                     keep every study stage in Parallel mode",
                    arcs.len()
                )
            }
            Self::DownstreamNotOperating {
                downstream,
                hydro,
                travel_time_hours,
                anchor_stage,
                window_end_stage,
            } => write!(
                f,
                "{downstream}: declared arc from {hydro} (travel_time_hours={travel_time_hours}) releases at \
                 stage {anchor_stage} (arrival window [stage {anchor_stage}, stage {window_end_stage}]) while \
                 {downstream} has not reached Operating status there (PreFilling/Filling, or \
                 before entry_stage_id); a same-stage short-circuit cannot carry a delayed \
                 delivery into an absent balance row"
            ),
        }
    }
}

pub(super) fn validate_travel_time(data: &ParsedData, ctx: &mut ValidationContext) {
    let study_durations = study_stage_durations(data);
    let start_0 = study_start_date(data);

    for hydro in &data.hydros {
        let Some(t) = hydro.travel_time_hours else {
            continue;
        };
        let label = hydro.label();

        if !t.is_finite() || t < 0.0 {
            ctx.record_at(
                "system/hydros.json",
                EntityLocator::Labelled {
                    label: label.clone(),
                },
                TravelTimeDiagnostic::NotFiniteOrNegative {
                    hydro: label,
                    travel_time_hours: t,
                },
            );
            continue;
        }

        if t == 0.0 {
            ctx.record_at(
                "system/hydros.json",
                EntityLocator::Labelled {
                    label: label.clone(),
                },
                TravelTimeDiagnostic::ZeroTreatedAsUndeclared { hydro: label },
            );
            continue;
        }

        check_negligible_ratio(&label, t, &study_durations, ctx);
        check_horizon_inertness(&label, t, &study_durations, ctx);
        if let Some(start_0) = start_0 {
            check_defluence_coverage(hydro, t, start_0, data, ctx);
        }
    }

    check_chronological_confluence_heterogeneous_travel_time(data, ctx);
    check_recourse_downstream_not_operating(data, &study_durations, ctx);
}

/// Whether `hydro` has not reached full commissioning at `stage_id` for a
/// reason OTHER than having exited: still in its own pre-`start_stage_id`
/// sub-phase, still `Filling` (short of `entry_stage_id`), or (a non-filling
/// hydro) still short of `entry_stage_id`. A hydro past its `exit_stage_id`
/// (which always exceeds `entry_stage_id`, `check_lifecycle_consistency`)
/// returns `false` here: a delivery maturing after the exit is carried on to
/// the next operating plant downstream, not rejected (a filling hydro never
/// carries `exit_stage_id`, `check_filling_guards` guard 5).
fn hydro_not_yet_entered(hydro: &Hydro, stage_id: i32) -> bool {
    if let Some(filling) = &hydro.filling
        && filling.start_stage_id > 0
        && stage_id < filling.start_stage_id
    {
        return true;
    }
    hydro.entry_stage_id.is_some_and(|entry| stage_id < entry)
}

/// Deepest future stage a release anchored at `anchor` reaches on the study
/// stage clock: the same [`window_period_reach_depth`] sweep
/// [`check_horizon_inertness`] already reuses, restricted to `anchor`'s own
/// remaining calendar so a horizon-truncated arrival never overstates depth.
fn arrival_depth(t: f64, anchor: usize, study_durations: &[f64]) -> usize {
    let future = &study_durations[anchor..];
    window_period_reach_depth(t, future[0], future)
}

/// Rejects a declared arc that releases while its downstream has not
/// yet entered — the `PreFilling` short-circuit is same-stage and cannot
/// carry a delayed delivery into an absent balance row, and a `Filling`
/// downstream's sufficiency budget does not model bucket-borne arrivals.
/// Checking only the release (anchor) stage suffices: a
/// downstream's phase never reverts to non-Operating except via
/// `exit_stage_id`, which [`hydro_not_yet_entered`] excludes.
fn check_recourse_downstream_not_operating(
    data: &ParsedData,
    study_durations: &[f64],
    ctx: &mut ValidationContext,
) {
    for hydro in &data.hydros {
        if !hydro.declares_travel_time_arc() {
            continue;
        }
        let (Some(downstream_id), Some(t)) = (hydro.downstream_id, hydro.travel_time_hours) else {
            continue;
        };
        let Some(downstream) = data.hydros.iter().find(|h| h.id == downstream_id) else {
            continue;
        };

        for anchor in 0..study_durations.len() {
            let anchor_id = i32::try_from(anchor).unwrap_or(i32::MAX);
            if !hydro_not_yet_entered(downstream, anchor_id) {
                continue;
            }
            let window_end = anchor + arrival_depth(t, anchor, study_durations);
            ctx.record_at(
                "system/hydros.json",
                EntityLocator::Labelled {
                    label: downstream.label(),
                },
                TravelTimeDiagnostic::DownstreamNotOperating {
                    downstream: downstream.label(),
                    hydro: hydro.label(),
                    travel_time_hours: t,
                    anchor_stage: anchor,
                    window_end_stage: window_end,
                },
            );
            break;
        }
    }
}

/// Rejects a superset of the true heterogeneous-confluence cases (any
/// chronological study stage, not only the ones whose per-stage-pair spread
/// resolution actually disagrees) — this infrastructure crate has no access
/// to that downstream, per-arc computation and must not reproduce it.
fn check_chronological_confluence_heterogeneous_travel_time(
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    let any_chronological = data
        .stages
        .stages
        .iter()
        .any(|s| s.id >= 0 && s.block_mode == BlockMode::Chronological);
    if !any_chronological {
        return;
    }

    let mut by_downstream: Vec<(EntityId, Vec<(i32, f64)>)> = Vec::new();
    for hydro in &data.hydros {
        let Some(t) = hydro
            .travel_time_hours
            .filter(|&t| t.is_finite() && t > 0.0)
        else {
            continue;
        };
        let Some(downstream_id) = hydro.downstream_id else {
            continue;
        };
        match by_downstream
            .iter_mut()
            .find(|(id, _)| *id == downstream_id)
        {
            Some((_, arcs)) => arcs.push((hydro.id.0, t)),
            None => by_downstream.push((downstream_id, vec![(hydro.id.0, t)])),
        }
    }

    for (downstream_id, arcs) in by_downstream {
        if arcs.len() < 2 {
            continue;
        }
        let first_t = arcs[0].1;
        if arcs.iter().all(|&(_, t)| (t - first_t).abs() < 1e-9) {
            continue;
        }
        let downstream = hydro_label(&data.hydros, downstream_id);
        let arcs = arcs
            .into_iter()
            .map(|(id, t)| (hydro_label(&data.hydros, EntityId(id)), t))
            .collect();
        ctx.record_at(
            "system/hydros.json",
            EntityLocator::Labelled {
                label: downstream.clone(),
            },
            TravelTimeDiagnostic::HeterogeneousConfluence { downstream, arcs },
        );
    }
}

/// Study-stage (`id >= 0`) durations in canonical (ascending `id`) order,
/// each summed from its blocks (blocks sum to the stage duration).
pub(super) fn study_stage_durations(data: &ParsedData) -> Vec<f64> {
    data.stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(Stage::total_hours)
        .collect()
}

/// The first study stage's start date (`id >= 0`, lowest `id`; stages are
/// canonical-sorted ascending). `None` when the study declares no study stages.
fn study_start_date(data: &ParsedData) -> Option<NaiveDate> {
    data.stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .min_by_key(|s| s.id)
        .map(|s| s.start_date)
}

/// A `max_t(t_v/h_t)` below [`NEGLIGIBLE_RATIO_THRESHOLD`] is an advisory
/// ("consider not declaring"), never a silent fold.
fn check_negligible_ratio(
    label: &EntityLabel,
    t: f64,
    study_durations: &[f64],
    ctx: &mut ValidationContext,
) {
    if study_durations.is_empty() {
        return;
    }
    let max_ratio = study_durations
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &h| acc.max(t / h));
    if max_ratio >= NEGLIGIBLE_RATIO_THRESHOLD {
        return;
    }
    ctx.record_at(
        "system/hydros.json",
        EntityLocator::Labelled {
            label: label.clone(),
        },
        TravelTimeDiagnostic::Negligible {
            hydro: label.clone(),
            travel_time_hours: t,
            max_ratio,
            threshold: NEGLIGIBLE_RATIO_THRESHOLD,
        },
    );
}

/// A `t_v` exceeding the remaining study horizon at some stage — the
/// arc's release never arrives before the horizon ends from that stage
/// onward. Routed through [`window_reaches_any_period`] (sharing the same
/// overlap sweep [`arrival_depth`] reuses via [`window_period_reach_depth`])
/// rather than a hand-rolled remaining-hours sum, so a future change to the
/// arrival window's definition cannot silently diverge this check from the
/// rest of the feature. Sizing stays safe (depth is capped by `n_stages -
/// t`), so this is an advisory, never an error.
fn check_horizon_inertness(
    label: &EntityLabel,
    t: f64,
    study_durations: &[f64],
    ctx: &mut ValidationContext,
) {
    for stage_t in 0..study_durations.len() {
        let future = &study_durations[stage_t..];
        if window_reaches_any_period(t, future[0], future) {
            continue;
        }
        ctx.record_at(
            "system/hydros.json",
            EntityLocator::Labelled {
                label: label.clone(),
            },
            TravelTimeDiagnostic::BeyondHorizon {
                hydro: label.clone(),
                travel_time_hours: t,
                stage: stage_t,
            },
        );
        return;
    }
}

/// Tolerance for the coverage sweep. Window offsets are whole-day multiples of
/// 24 hours (day-resolution dates), so contiguity and reach compare exactly;
/// the slack only absorbs a fractional `travel_time_hours`.
const COVERAGE_EPS: f64 = 1e-6;

/// Hours of wall clock between `date` and `start_0`, positive when `date`
/// precedes `start_0`.
// Rationale: pre-study spans are on the order of years (<1e6 hours), far under
// f64's exact-integer range (2^52); a checked conversion buys nothing.
#[allow(clippy::cast_precision_loss)]
fn hours_before(start_0: NaiveDate, date: NaiveDate) -> f64 {
    (start_0 - date).num_hours() as f64
}

/// A declared arc's `past_defluences` windows must cover the in-transit
/// span `(0, t_v]` hours before the first study stage's start (`start_0`).
///
/// Each window `[start_date, end_date)` maps to the hours-before-`start_0`
/// interval `[e_off, s_off)` with `e_off = start_0 − end_date` and
/// `s_off = start_0 − start_date`. Sweeping the windows most-recent-first, the
/// newest must end at `start_0` (`e_off == 0`) and the run must stay contiguous
/// (each next `e_off` at the prior `s_off`, windows being non-overlapping per
/// the loader) until it reaches `s_off ≥ t`. A gap or missing history leaves
/// part of `(0, t_v]` uncovered — a hard error naming the uncovered span, never
/// a silent zero-seed. A window ending after `start_0` is future-dated: it
/// cannot seed pre-study transit and is rejected outright.
fn check_defluence_coverage(
    hydro: &Hydro,
    t: f64,
    start_0: NaiveDate,
    data: &ParsedData,
    ctx: &mut ValidationContext,
) {
    if hydro.downstream_id.is_none() {
        return;
    }
    let hydro_id = hydro.id.0;
    let label = hydro.label();
    let seed_file = data.boundary_format.plant_values_file();

    let mut windows: Vec<(f64, f64)> = Vec::new();
    for w in data
        .initial_conditions
        .past_defluences
        .iter()
        .filter(|e| e.hydro_id.0 == hydro_id)
    {
        if w.end_date > start_0 {
            ctx.record_at(
                seed_file,
                EntityLocator::Labelled {
                    label: label.clone(),
                },
                TravelTimeDiagnostic::DefluenceFutureDated {
                    hydro: label,
                    window_start: w.start_date,
                    window_end: w.end_date,
                    study_start: start_0,
                },
            );
            return;
        }
        windows.push((
            hours_before(start_0, w.end_date),
            hours_before(start_0, w.start_date),
        ));
    }

    windows.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut covered = 0.0_f64;
    for (e_off, s_off) in windows {
        if e_off > covered + COVERAGE_EPS {
            break;
        }
        covered = covered.max(s_off);
    }

    if covered + COVERAGE_EPS >= t {
        return;
    }

    ctx.record_at(
        seed_file,
        EntityLocator::Labelled {
            label: label.clone(),
        },
        TravelTimeDiagnostic::DefluencesUncovered {
            hydro: label,
            travel_time_hours: t,
            study_start: start_0,
            covered_hours: covered,
        },
    );
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
mod tests {
    use super::*;
    use crate::stages::{PostStudyCalendars, StagesData};
    use crate::test_support::*;
    use crate::validation::ErrorKind;
    use crate::validation::schema::BoundaryFormat;
    use novomodelo_core::entities::Hydro;
    use novomodelo_core::temporal::{Block, PolicyGraphType, Stage};
    use novomodelo_core::{EntityId, HorizonGraph, HydroPastDefluence};

    fn make_hydro_with_travel_time(id: i32, downstream_id: i32, t: Option<f64>) -> Hydro {
        let mut h = make_hydro(id, Some(downstream_id));
        h.travel_time_hours = t;
        h
    }

    /// One study stage (`id`) carrying a single block of `duration_hours`.
    fn make_study_stage(id: i32, duration_hours: f64) -> Stage {
        let mut stage = make_stage(id);
        stage.blocks = vec![Block {
            index: 0,
            name: "FLAT".to_string(),
            duration_hours,
        }];
        stage
    }

    /// `n_study` study stages of `study_duration_hours` each, preceded by
    /// `n_pre_study` pre-study stages of `pre_study_duration_hours` each
    /// (`id = -1` most recent through `id = -n_pre_study` oldest).
    fn make_stages_with_pre_study(
        n_study: i32,
        study_duration_hours: f64,
        n_pre_study: i32,
        pre_study_duration_hours_per_period: f64,
    ) -> StagesData {
        let mut stages: Vec<Stage> = Vec::new();
        for id in (1..=n_pre_study).rev() {
            let mut stage = make_stage(-id);
            let days = (pre_study_duration_hours_per_period / 24.0).round() as i64;
            stage.start_date = chrono::NaiveDate::from_ymd_opt(2023, 1, 1).unwrap();
            stage.end_date = stage.start_date + chrono::Duration::days(days);
            stages.push(stage);
        }
        for id in 0..n_study {
            stages.push(make_study_stage(id, study_duration_hours));
        }
        StagesData {
            openings_declared: std::collections::HashSet::new(),
            post_study: PostStudyCalendars::default(),
            stages,
            policy_graph: HorizonGraph {
                stage_discount_rate_overrides: std::collections::BTreeMap::new(),
                graph_type: PolicyGraphType::FiniteHorizon,
                annual_discount_rate: 0.06,
                transitions: vec![],
                nodes: Vec::new(),
                season_map: None,
            },
        }
    }

    /// The default study start date every `make_study_stage` carries (via
    /// `make_stage`): the anchor `check_defluence_coverage` measures against.
    fn study_start() -> NaiveDate {
        chrono::NaiveDate::from_ymd_opt(2024, 1, 1).unwrap()
    }

    /// A single past-defluence window `[start, end)` at 100 m³/s.
    fn defluence_window(hydro_id: i32, start: NaiveDate, end: NaiveDate) -> HydroPastDefluence {
        HydroPastDefluence {
            hydro_id: EntityId::from(hydro_id),
            start_date: start,
            end_date: end,
            value_m3s: 100.0,
        }
    }

    /// One window ending at [`study_start`] and reaching `t` hours back — enough
    /// to cover `(0, t]` so the non-row-5 tests never trip the coverage gate.
    fn covering_defluences(hydro_id: i32, t: f64) -> Vec<HydroPastDefluence> {
        let days = (t / 24.0).ceil().max(1.0) as i64;
        vec![defluence_window(
            hydro_id,
            study_start() - chrono::Duration::days(days),
            study_start(),
        )]
    }

    // ── Row 1: negative / non-finite ──────────────────────────────────────────

    #[test]
    fn test_negative_travel_time_hard_errors_naming_hydro() {
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(-5.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): travel_time_hours must be finite and >= 0.0, got -5"#,
        );

        assert!(ctx.has_errors(), "negative travel_time_hours must error");
        let errors = ctx.errors();
        assert!(
            errors.iter().any(|e| e.kind() == ErrorKind::InvalidValue
                && e.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                && e.message().contains("travel_time_hours")),
            "error must name the offending hydro, got: {errors:?}"
        );
    }

    #[test]
    fn test_nan_travel_time_hard_errors() {
        let mut hydro = make_hydro_with_travel_time(3, 4, Some(f64::NAN));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=3): travel_time_hours must be finite and >= 0.0, got NaN"#,
        );

        assert!(ctx.has_errors(), "NaN travel_time_hours must error");
        assert!(
            ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::InvalidValue
                    && e.message().contains(r#"Hydro "FURNAS" (id=3)"#)),
        );
    }

    #[test]
    fn test_positive_travel_time_no_row1_error() {
        let hydro = make_hydro_with_travel_time(1, 2, Some(48.0));
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 48.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a well-formed declared arc must not hard-error, got: {:?}",
            ctx.errors()
        );
    }

    // ── Row 2: zero == undeclared, advisory only ────────────────────────────────

    #[test]
    fn test_zero_travel_time_is_advisory_not_error() {
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(0.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 0, 720.0);
        let data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): travel_time_hours == 0.0 is treated as undeclared (instantaneous transfer); no cross-stage arc is created"#,
        );

        assert!(
            !ctx.has_errors(),
            "travel_time_hours == 0.0 is not an error"
        );
        assert!(
            ctx.warnings()
                .iter()
                .any(|w| w.kind() == ErrorKind::ModelQuality
                    && w.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                    && w.message().contains("undeclared")),
            "expected an advisory naming the hydro, got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn test_none_travel_time_no_diagnostics() {
        let hydro = make_hydro_with_travel_time(1, 2, None);
        let stages = make_stages_with_pre_study(3, 720.0, 0, 720.0);
        let data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(!ctx.has_errors());
        assert!(
            ctx.warnings().is_empty(),
            "None travel_time_hours (today's instantaneous model) must be silent"
        );
    }

    // ── Row 3: negligible ratio advisory ─────────────────────────────────────

    #[test]
    fn test_negligible_ratio_emits_advisory() {
        // t_v/h_t = 6/720 ~= 0.0083 < 0.01 threshold.
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(6.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 1, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 6.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): travel_time_hours (6) is negligible relative to every study stage length (max t_v/h_t = 0.0083 < 0.01); consider not declaring this arc"#,
        );

        assert!(!ctx.has_errors());
        assert!(
            ctx.warnings()
                .iter()
                .any(|w| w.message().contains("negligible")
                    && w.message().contains(r#"Hydro "FURNAS" (id=1)"#)),
            "expected a negligible-ratio advisory, got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn test_non_negligible_ratio_no_advisory() {
        // t_v/h_t = 360/720 = 0.5, well above the threshold.
        let hydro = make_hydro_with_travel_time(1, 2, Some(360.0));
        let stages = make_stages_with_pre_study(3, 720.0, 1, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 360.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.warnings()
                .iter()
                .any(|w| w.message().contains("negligible")),
            "a non-negligible ratio must not advise, got: {:?}",
            ctx.warnings()
        );
    }

    // ── Row 4: horizon-inertness advisory ─────────────────────────────────────

    #[test]
    fn test_travel_time_exceeds_tail_horizon_emits_advisory() {
        // 3 monthly (720h) study stages; t_v = 1500h exceeds the last stage's
        // remaining horizon (720h at stage 2, 1440h at stage 1) but not stage
        // 0's (2160h) — inert from stage 1 onward.
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(1500.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 1500.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=1): travel_time_hours (1500) exceeds the remaining study horizon from stage 1; the arc is economically inert from stage 1 onward"#,
        );

        assert!(!ctx.has_errors());
        assert!(
            ctx.warnings()
                .iter()
                .any(|w| w.message().contains("economically inert")
                    && w.message().contains("stage 1")),
            "expected the first-onset inert-stage advisory, got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn test_travel_time_within_horizon_no_inertness_advisory() {
        let hydro = make_hydro_with_travel_time(1, 2, Some(48.0));
        let stages = make_stages_with_pre_study(3, 720.0, 1, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 48.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.warnings()
                .iter()
                .any(|w| w.message().contains("economically inert")),
            "a short travel time within every stage's reach must not advise, got: {:?}",
            ctx.warnings()
        );
    }

    // ── Row 5: past_defluences windowed coverage of (0, t_v] ──────────────────

    #[test]
    fn test_sufficient_coverage_no_row5_diagnostics() {
        // t_v = 48h; one window [2023-12-30, 2024-01-01) ending at start_0 covers
        // the full 48h span back from start_0.
        let hydro = make_hydro_with_travel_time(1, 2, Some(48.0));
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = vec![defluence_window(
            1,
            chrono::NaiveDate::from_ymd_opt(2023, 12, 30).unwrap(),
            study_start(),
        )];

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "full coverage must not error: {:?}",
            ctx.errors()
        );
        assert!(
            !ctx.warnings()
                .iter()
                .any(|w| w.message().contains("past_defluences")),
            "full coverage must not advise, got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn test_undercoverage_hard_errors_naming_span() {
        // t_v = 48h but the only window [2023-12-31, 2024-01-01) covers just 24h,
        // leaving (24, 48] uncovered.
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(48.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = vec![defluence_window(
            1,
            chrono::NaiveDate::from_ymd_opt(2023, 12, 31).unwrap(),
            study_start(),
        )];

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(ctx.has_errors(), "under-coverage must hard-error");
        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                    && e.message().contains("48")
                    && e.message().contains("uncovered")),
            "error must name the hydro, t_v, and the uncovered span, got: {errors:?}"
        );
    }

    #[test]
    fn test_no_windows_hard_errors() {
        // A declared arc with an empty past_defluences leaves (0, 48] fully
        // uncovered — a hard error, never a silent zero-seed (no fallback).
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(48.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(ctx.has_errors(), "no windows must hard-error");
        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                    && e.message().contains("uncovered")),
            "error must name the hydro and the uncovered span, got: {errors:?}"
        );
    }

    #[test]
    fn test_future_dated_window_invalid_value() {
        // A window whose end_date (2024-01-05) is after start_0 (2024-01-01)
        // cannot seed pre-study transit.
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(48.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = vec![defluence_window(
            1,
            chrono::NaiveDate::from_ymd_opt(2023, 12, 30).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2024, 1, 5).unwrap(),
        )];

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(ctx.has_errors(), "a future-dated window must hard-error");
        let errors = ctx.errors();
        assert!(
            errors.iter().any(|e| e.kind() == ErrorKind::InvalidValue
                && e.message().contains(r#"Hydro "FURNAS" (id=1)"#)
                && e.message().contains("after the study start")),
            "error must flag the future-dated window naming the hydro, got: {errors:?}"
        );
    }

    #[test]
    fn current_format_defluence_diagnostics_name_boundary_file() {
        let mut hydro = make_hydro_with_travel_time(1, 2, Some(48.0));
        hydro.name = "FURNAS".to_string();
        let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
        let mut data = make_data(vec![hydro], vec![], vec![], stages, vec![], vec![]);
        let mut legacy = ValidationContext::new();
        validate_travel_time(&data, &mut legacy);
        assert_eq!(
            legacy.errors()[0].file.to_string_lossy(),
            "initial_conditions.json"
        );
        data.boundary_format = BoundaryFormat::Current;

        let mut uncovered = ValidationContext::new();
        validate_travel_time(&data, &mut uncovered);
        crate::test_support::assert_message(
            &uncovered,
            r#"Hydro "FURNAS" (id=1): declared arc (travel_time_hours=48) requires past_defluences windows covering (0, 48] hours before the study start 2024-01-01; coverage reaches only 0 hour(s), leaving (0, 48] uncovered — supply contiguous pre-study release windows ending at 2024-01-01 and reaching 48 hours back"#,
        );
        let errors = uncovered.errors();
        assert_eq!(errors.len(), 1, "got: {errors:?}");
        assert_eq!(errors[0].file.to_string_lossy(), "boundary_conditions.json");
        assert!(errors[0].message().contains("past_defluences"));

        data.initial_conditions.past_defluences = vec![defluence_window(
            1,
            chrono::NaiveDate::from_ymd_opt(2023, 12, 30).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2024, 1, 5).unwrap(),
        )];
        let mut future = ValidationContext::new();
        validate_travel_time(&data, &mut future);
        crate::test_support::assert_message(
            &future,
            r#"Hydro "FURNAS" (id=1): past_defluences window [2023-12-30, 2024-01-05) ends after the study start 2024-01-01; a defluence window must be entirely pre-study"#,
        );
        let errors = future.errors();
        assert_eq!(errors.len(), 1, "got: {errors:?}");
        assert_eq!(errors[0].file.to_string_lossy(), "boundary_conditions.json");
        assert!(errors[0].message().contains("past_defluences"));
    }

    // ── Row 6: chronological confluence with heterogeneous travel time ───────

    /// Hydro 1 and hydro 2 both feed downstream hydro 3 with `travel_time_hours`
    /// `t1`/`t2`; the middle study stage runs `Chronological` when
    /// `chronological` is `true` (else every stage stays the default `Parallel`).
    fn confluence_data(t1: f64, t2: f64, chronological: bool) -> ParsedData {
        let hydro1 = make_hydro_with_travel_time(1, 3, Some(t1));
        let hydro2 = make_hydro_with_travel_time(2, 3, Some(t2));
        let hydro3 = make_hydro(3, None);
        let mut stages = make_stages_with_pre_study(3, 720.0, 1, 720.0);
        if chronological {
            stages
                .stages
                .iter_mut()
                .find(|s| s.id == 1)
                .unwrap()
                .block_mode = BlockMode::Chronological;
        }
        let mut data = make_data(
            vec![hydro1, hydro2, hydro3],
            vec![],
            vec![],
            stages,
            vec![],
            vec![],
        );
        data.initial_conditions.past_defluences = vec![
            covering_defluences(1, t1).remove(0),
            covering_defluences(2, t2).remove(0),
        ];
        data
    }

    #[test]
    fn test_chronological_confluence_heterogeneous_travel_time_hard_errors() {
        let mut data = confluence_data(48.0, 96.0, true);
        data.hydros[0].name = "ITAIPU".to_string();
        data.hydros[1].name = "TUCURUI".to_string();
        data.hydros[2].name = "FURNAS".to_string();

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "FURNAS" (id=3): chronological confluence with heterogeneous travel times is unsupported in v1 — 2 declared arcs feed this downstream plant with differing travel_time_hours (Hydro "ITAIPU" (id=1) (travel_time_hours=48), Hydro "TUCURUI" (id=2) (travel_time_hours=96)); align the arcs' travel_time_hours or keep every study stage in Parallel mode"#,
        );

        assert!(
            ctx.has_errors(),
            "chronological confluence with differing travel_time_hours must hard-error"
        );
        let errors = ctx.errors();
        assert!(
            errors.iter().any(|e| e.kind() == ErrorKind::NotImplemented
                && e.message().contains(r#"Hydro "FURNAS" (id=3)"#)
                && e.message().contains("chronological confluence")),
            "error must name the downstream plant and the condition, got: {errors:?}"
        );
    }

    #[test]
    fn test_chronological_confluence_equal_travel_time_no_row6_error() {
        let data = confluence_data(48.0, 48.0, true);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::NotImplemented),
            "equal travel_time_hours confluence must not be rejected, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn test_parallel_confluence_heterogeneous_travel_time_no_row6_error() {
        let data = confluence_data(48.0, 96.0, false);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::NotImplemented),
            "a parallel-mode confluence must not be rejected, got: {:?}",
            ctx.errors()
        );
    }

    // ── Row 12: downstream not yet Operating at release -- reject ────────────

    /// A declared arc into a downstream hydro that has not yet reached
    /// `entry_stage_id` at the release (anchor) stage hard-errors, naming the
    /// downstream plant and the offending stage.
    #[test]
    fn test_row12_downstream_not_yet_entered_hard_errors_naming_plant_and_stage() {
        let mut up = make_hydro_with_travel_time(1, 2, Some(48.0));
        up.name = "FURNAS".to_string();
        let mut down = make_hydro(2, None);
        down.name = "ITAIPU".to_string();
        down.entry_stage_id = Some(3);
        let stages = make_stages_with_pre_study(4, 720.0, 1, 720.0);
        let mut data = make_data(vec![up, down], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 48.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);
        crate::test_support::assert_message(
            &ctx,
            r#"Hydro "ITAIPU" (id=2): declared arc from Hydro "FURNAS" (id=1) (travel_time_hours=48) releases at stage 0 (arrival window [stage 0, stage 1]) while Hydro "ITAIPU" (id=2) has not reached Operating status there (PreFilling/Filling, or before entry_stage_id); a same-stage short-circuit cannot carry a delayed delivery into an absent balance row"#,
        );

        assert!(
            ctx.has_errors(),
            "a release into a not-yet-entered downstream must hard-error"
        );
        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains(r#"Hydro "ITAIPU" (id=2)"#)
                    && e.message().contains("stage 0")),
            "error must name the downstream plant and the offending stage, got: {errors:?}"
        );
    }

    /// The same arc into a downstream hydro that is Operating for the whole
    /// horizon (no `entry_stage_id`) must never trigger row 12.
    #[test]
    fn test_row12_operating_downstream_no_error() {
        let up = make_hydro_with_travel_time(1, 2, Some(48.0));
        let down = make_hydro(2, None);
        let stages = make_stages_with_pre_study(4, 720.0, 1, 720.0);
        let mut data = make_data(vec![up, down], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 48.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "an always-Operating downstream must never hard-error, got: {:?}",
            ctx.errors()
        );
    }

    /// Topology of the `exited_plant_transit` deck: the middle plant exits
    /// inside the arrival window of the upstream release.
    #[test]
    fn downstream_exit_inside_an_arrival_window_is_accepted_without_a_warning() {
        let up = make_hydro_with_travel_time(1, 2, Some(360.0));
        let mut mid = make_hydro(2, Some(3));
        mid.exit_stage_id = Some(1);
        let down = make_hydro(3, None);
        let stages = make_stages_with_pre_study(2, 720.0, 1, 720.0);
        let mut data = make_data(vec![up, mid, down], vec![], vec![], stages, vec![], vec![]);
        data.initial_conditions.past_defluences = covering_defluences(1, 360.0);

        let mut ctx = ValidationContext::new();
        validate_travel_time(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "a downstream exit inside the arrival window must not hard-error, got: {:?}",
            ctx.errors()
        );
        assert!(
            !ctx.warnings()
                .iter()
                .any(|w| w.message().contains("exit_stage_id")),
            "a downstream exit inside the arrival window must not warn, got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn travel_time_display_matches_the_pre_migration_text() {
        use super::TravelTimeDiagnostic as D;

        let furnas = || EntityLabel::hydro("FURNAS", EntityId(3));
        let itaipu = || EntityLabel::hydro("ITAIPU", EntityId(9));
        let table: Vec<(D, &str, &str)> = vec![
            (
                D::NotFiniteOrNegative {
                    hydro: furnas(),
                    travel_time_hours: -1.5,
                },
                "travel_time.1",
                r#"Hydro "FURNAS" (id=3): travel_time_hours must be finite and >= 0.0, got -1.5"#,
            ),
            (
                D::NotFiniteOrNegative {
                    hydro: furnas(),
                    travel_time_hours: f64::NAN,
                },
                "travel_time.1",
                r#"Hydro "FURNAS" (id=3): travel_time_hours must be finite and >= 0.0, got NaN"#,
            ),
            (
                D::ZeroTreatedAsUndeclared { hydro: furnas() },
                "travel_time.2",
                r#"Hydro "FURNAS" (id=3): travel_time_hours == 0.0 is treated as undeclared (instantaneous transfer); no cross-stage arc is created"#,
            ),
            (
                D::Negligible {
                    hydro: furnas(),
                    travel_time_hours: 2.5,
                    max_ratio: 0.003_472_222,
                    threshold: 0.01,
                },
                "travel_time.3",
                r#"Hydro "FURNAS" (id=3): travel_time_hours (2.5) is negligible relative to every study stage length (max t_v/h_t = 0.0035 < 0.01); consider not declaring this arc"#,
            ),
            (
                D::BeyondHorizon {
                    hydro: furnas(),
                    travel_time_hours: 2000.0,
                    stage: 1,
                },
                "travel_time.4",
                r#"Hydro "FURNAS" (id=3): travel_time_hours (2000) exceeds the remaining study horizon from stage 1; the arc is economically inert from stage 1 onward"#,
            ),
            (
                D::DefluencesUncovered {
                    hydro: furnas(),
                    travel_time_hours: 72.0,
                    study_start: date(2024, 1, 1),
                    covered_hours: 48.0,
                },
                "travel_time.5",
                r#"Hydro "FURNAS" (id=3): declared arc (travel_time_hours=72) requires past_defluences windows covering (0, 72] hours before the study start 2024-01-01; coverage reaches only 48 hour(s), leaving (48, 72] uncovered — supply contiguous pre-study release windows ending at 2024-01-01 and reaching 72 hours back"#,
            ),
            (
                D::DefluenceFutureDated {
                    hydro: furnas(),
                    window_start: date(2023, 12, 25),
                    window_end: date(2024, 1, 8),
                    study_start: date(2024, 1, 1),
                },
                "travel_time.5b",
                r#"Hydro "FURNAS" (id=3): past_defluences window [2023-12-25, 2024-01-08) ends after the study start 2024-01-01; a defluence window must be entirely pre-study"#,
            ),
            (
                D::HeterogeneousConfluence {
                    downstream: itaipu(),
                    arcs: vec![
                        (furnas(), 24.0),
                        (EntityLabel::hydro("TUCURUI", EntityId(4)), 48.5),
                    ],
                },
                "travel_time.6",
                r#"Hydro "ITAIPU" (id=9): chronological confluence with heterogeneous travel times is unsupported in v1 — 2 declared arcs feed this downstream plant with differing travel_time_hours (Hydro "FURNAS" (id=3) (travel_time_hours=24), Hydro "TUCURUI" (id=4) (travel_time_hours=48.5)); align the arcs' travel_time_hours or keep every study stage in Parallel mode"#,
            ),
            (
                D::DownstreamNotOperating {
                    downstream: itaipu(),
                    hydro: furnas(),
                    travel_time_hours: 72.0,
                    anchor_stage: 0,
                    window_end_stage: 1,
                },
                "travel_time.12",
                r#"Hydro "ITAIPU" (id=9): declared arc from Hydro "FURNAS" (id=3) (travel_time_hours=72) releases at stage 0 (arrival window [stage 0, stage 1]) while Hydro "ITAIPU" (id=9) has not reached Operating status there (PreFilling/Filling, or before entry_stage_id); a same-stage short-circuit cannot carry a delayed delivery into an absent balance row"#,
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

    #[test]
    fn travel_time_findings_carry_their_entity_locator() {
        let arc_from_hydro_1 = |t: f64, past_defluences: Vec<HydroPastDefluence>| {
            let stages = make_stages_with_pre_study(3, 720.0, 2, 720.0);
            let mut data = make_data(
                vec![make_hydro_with_travel_time(1, 2, Some(t))],
                vec![],
                vec![],
                stages,
                vec![],
                vec![],
            );
            data.initial_conditions.past_defluences = past_defluences;
            data
        };
        let future_window = vec![defluence_window(
            1,
            chrono::NaiveDate::from_ymd_opt(2023, 12, 30).unwrap(),
            chrono::NaiveDate::from_ymd_opt(2024, 1, 5).unwrap(),
        )];
        let mut not_yet_entered = make_hydro(2, None);
        not_yet_entered.entry_stage_id = Some(3);
        let mut into_not_yet_entered = make_data(
            vec![
                make_hydro_with_travel_time(1, 2, Some(48.0)),
                not_yet_entered,
            ],
            vec![],
            vec![],
            make_stages_with_pre_study(4, 720.0, 1, 720.0),
            vec![],
            vec![],
        );
        into_not_yet_entered.initial_conditions.past_defluences = covering_defluences(1, 48.0);

        let cases = vec![
            (arc_from_hydro_1(-5.0, vec![]), 1),
            (arc_from_hydro_1(0.0, vec![]), 1),
            (arc_from_hydro_1(6.0, covering_defluences(1, 6.0)), 1),
            (arc_from_hydro_1(1500.0, covering_defluences(1, 1500.0)), 1),
            (arc_from_hydro_1(48.0, vec![]), 1),
            (arc_from_hydro_1(48.0, future_window), 1),
            (into_not_yet_entered, 2),
            (confluence_data(48.0, 96.0, true), 3),
        ];
        for (data, id) in cases {
            let mut ctx = ValidationContext::new();
            validate_travel_time(&data, &mut ctx);
            let entries: Vec<_> = ctx.errors().into_iter().chain(ctx.warnings()).collect();
            let locator = EntityLocator::Labelled {
                label: hydro_label(&data.hydros, EntityId(id)),
            };

            assert!(!entries.is_empty(), "no finding recorded for hydro {id}");
            for entry in entries {
                assert_eq!(entry.locator(), Some(&locator), "{entry:?}");
                assert_eq!(
                    entry.entity.as_deref(),
                    Some(locator.to_string().as_str()),
                    "{entry:?}"
                );
            }
        }
    }
}
