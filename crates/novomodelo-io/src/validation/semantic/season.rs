//! Layer 5b — season-domain semantic validation.

use std::collections::{HashMap, HashSet};
use std::fmt;

use super::super::{
    ValidationContext,
    referential::EntityLocator,
    rules::{self, ValidationRule},
    schema::ParsedData,
};
use crate::scenarios::estimation::estimation_samples;

use novomodelo_core::temporal::{SUB_PERIOD_TOLERANCE_DAYS, SeasonCycles};
use novomodelo_core::{EntityId, EntityLabel, SeasonDefinition, SeasonMap, Stage, hydro_label};
use novomodelo_stochastic::season_cast::{observation_occurrence_year, season_period_window};

// ── SeasonDiagnostic ──────────────────────────────────────────────────────────

/// A finding of the season semantic checks; the variants carry the values its message is
/// built from, and the `Display` text is the English rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum SeasonDiagnostic {
    /// A stage's `season_id` is not a defined season.
    StageSeasonUndefined {
        /// Stage id.
        stage_id: i32,
        /// `season_id` of the stage.
        season_id: usize,
        /// Defined season ids, ascending.
        valid_season_ids: Vec<usize>,
    },
    /// The stages sharing a season have durations that do not fit the season.
    SeasonDurationSpread {
        /// Season id.
        season_id: usize,
        /// `(stage id, duration in days)` of every stage sharing the season, ascending.
        stage_days: Vec<(i32, i64)>,
        /// Ids of the stages that fit neither the season period nor a slice of it, ascending.
        offenders: Vec<i32>,
        /// Whether the season definitions layer several resolution levels.
        multi_resolution: bool,
        /// Tolerance on the season period, in days.
        tolerance_days: i64,
    },
    /// A hydro has several observations in one season of one year.
    HistoryFinerThanSeason {
        /// The hydro.
        hydro: EntityLabel,
        /// Number of observations.
        observation_count: usize,
        /// Season id.
        season_id: usize,
        /// Occurrence year.
        year: i32,
    },
    /// A hydro has no observation in one season of an interior year.
    HistoryCoarserThanSeason {
        /// The hydro.
        hydro: EntityLabel,
        /// Season id.
        season_id: usize,
        /// Occurrence year.
        year: i32,
    },
    /// A season has no inflow observation to estimate from.
    SeasonWithoutObservations {
        /// Season id.
        season_id: usize,
        /// Season label.
        label: String,
    },
    /// A defined season is referenced by no stage.
    SeasonUnreferenced {
        /// Season id.
        season_id: usize,
    },
}

impl SeasonDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::StageSeasonUndefined { .. } => &rules::SEMANTIC_STAGE_SEASON_UNDEFINED,
            Self::SeasonDurationSpread { .. } => &rules::SEMANTIC_SEASON_DURATION_SPREAD,
            Self::HistoryFinerThanSeason { .. } => &rules::SEMANTIC_HISTORY_FINER_THAN_SEASON,
            Self::HistoryCoarserThanSeason { .. } => &rules::SEMANTIC_HISTORY_COARSER_THAN_SEASON,
            Self::SeasonWithoutObservations { .. } => &rules::SEMANTIC_SEASON_WITHOUT_OBSERVATIONS,
            Self::SeasonUnreferenced { .. } => &rules::SEMANTIC_SEASON_UNREFERENCED,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "StageSeasonUndefined",
                Self::StageSeasonUndefined {
                    stage_id: 4,
                    season_id: 9,
                    valid_season_ids: vec![0, 1, 2],
                },
            ),
            (
                "SeasonDurationSpread",
                Self::SeasonDurationSpread {
                    season_id: 2,
                    stage_days: vec![(1, 45), (2, 30), (10, 31)],
                    offenders: vec![1],
                    multi_resolution: false,
                    tolerance_days: 7,
                },
            ),
            (
                "HistoryFinerThanSeason",
                Self::HistoryFinerThanSeason {
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    observation_count: 2,
                    season_id: 5,
                    year: 2015,
                },
            ),
            (
                "HistoryCoarserThanSeason",
                Self::HistoryCoarserThanSeason {
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    season_id: 5,
                    year: 2015,
                },
            ),
            (
                "SeasonWithoutObservations",
                Self::SeasonWithoutObservations {
                    season_id: 2,
                    label: "Wet".to_string(),
                },
            ),
            (
                "SeasonUnreferenced",
                Self::SeasonUnreferenced { season_id: 6 },
            ),
        ]
    }
}

impl fmt::Display for SeasonDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StageSeasonUndefined {
                stage_id,
                season_id,
                valid_season_ids,
            } => write!(
                f,
                "stage {stage_id} has season_id {season_id} which is not defined in \
                 season_definitions; valid season IDs are {valid_season_ids:?}"
            ),
            Self::SeasonDurationSpread {
                season_id,
                stage_days,
                offenders,
                multi_resolution,
                tolerance_days,
            } => {
                let mut details: Vec<String> = stage_days
                    .iter()
                    .map(|(stage_id, days)| format!("stage {stage_id} ({days}d)"))
                    .collect();
                details.sort_unstable();
                let details = details.join(", ");
                let offenders = match offenders.as_slice() {
                    [only] => format!("stage {only} is neither"),
                    many => format!(
                        "stages {} are neither",
                        many.iter()
                            .map(i32::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                };
                let level_note = if *multi_resolution {
                    " (season_definitions layers multiple resolution levels; verify \
                      each stage's declared season_id matches its intended level)"
                } else {
                    ""
                };
                write!(
                    f,
                    "stages sharing season_id {season_id} have incompatible durations: {details}; \
                     each stage must span its season's period (within \
                     {tolerance_days} days) or be a slice that overlaps it and is \
                     at least {tolerance_days} days shorter; {offenders}{level_note}"
                )
            }
            Self::HistoryFinerThanSeason {
                hydro,
                observation_count,
                season_id,
                year,
            } => write!(
                f,
                "{hydro} has {observation_count} observations for season {season_id} year {year} \
                 in inflow_history.parquet; these will be aggregated to season \
                 resolution during PAR estimation"
            ),
            Self::HistoryCoarserThanSeason {
                hydro,
                season_id,
                year,
            } => write!(
                f,
                "{hydro} has no observations for season {season_id} year {year} \
                 in inflow_history.parquet, suggesting coarser-than-season \
                 observation resolution; coarser-than-season observations \
                 cannot be disaggregated and are not supported"
            ),
            Self::SeasonWithoutObservations { season_id, label } => write!(
                f,
                "season {season_id} ('{label}') has no inflow observations in \
                 inflow_history.parquet; PAR estimation for this season will have \
                 no data unless all stages use External scenarios"
            ),
            Self::SeasonUnreferenced { season_id } => write!(
                f,
                "season {season_id} is defined in season_definitions but not referenced by any \
                 stage; this season will have no PAR parameters"
            ),
        }
    }
}

// ── Season ID range coverage and resolution consistency ───────────────────────

/// Validates stage `season_id` references and duration consistency.
pub(super) fn check_season_id_consistency(data: &ParsedData, ctx: &mut ValidationContext) {
    let Some(season_map) = &data.stages.policy_graph.season_map else {
        return;
    };

    let valid_ids: HashSet<usize> = season_map.seasons.iter().map(|s| s.id).collect();
    let mut sorted_valid_ids: Vec<usize> = valid_ids.iter().copied().collect();
    sorted_valid_ids.sort_unstable();

    for stage in &data.stages.stages {
        let Some(sid) = stage.season_id else {
            continue;
        };
        if !valid_ids.contains(&sid) {
            ctx.record_at(
                "stages.json",
                EntityLocator::Entity {
                    entity_type: "Stage",
                    id: stage.id,
                },
                SeasonDiagnostic::StageSeasonUndefined {
                    stage_id: stage.id,
                    season_id: sid,
                    valid_season_ids: sorted_valid_ids.clone(),
                },
            );
        }
    }

    let mut season_groups: HashMap<usize, Vec<&Stage>> = HashMap::new();
    for stage in &data.stages.stages {
        if let Some(sid) = stage.season_id {
            season_groups.entry(sid).or_default().push(stage);
        }
    }

    let mut sorted_season_ids: Vec<usize> = season_groups.keys().copied().collect();
    sorted_season_ids.sort_unstable();

    let cycles = season_map
        .is_multi_resolution()
        .then(|| SeasonCycles::new(season_map));

    for sid in sorted_season_ids {
        let members = &season_groups[&sid];
        if members.len() < 2 {
            continue;
        }
        let durations: Vec<i64> = members.iter().map(|s| stage_days(s)).collect();
        let min_d = durations.iter().copied().min().unwrap_or(0);
        let max_d = durations.iter().copied().max().unwrap_or(0);
        if max_d - min_d <= SUB_PERIOD_TOLERANCE_DAYS {
            continue;
        }
        let Some(def) = season_map.seasons.iter().find(|s| s.id == sid) else {
            continue;
        };
        let finer_spans = cycles
            .as_ref()
            .map_or_else(Vec::new, |c| finer_level_spans(season_map, c, sid));
        let mut offenders: Vec<i32> = members
            .iter()
            .filter(|s| !fits_its_season_occurrence(s, def, season_map, &finer_spans))
            .map(|s| s.id)
            .collect();
        if offenders.is_empty() {
            continue;
        }
        offenders.sort_unstable();
        let mut stage_durations: Vec<(i32, i64)> =
            members.iter().map(|s| (s.id, stage_days(s))).collect();
        stage_durations.sort_unstable();
        ctx.record_at(
            "stages.json",
            EntityLocator::Season { id: sid },
            SeasonDiagnostic::SeasonDurationSpread {
                season_id: sid,
                stage_days: stage_durations,
                offenders,
                multi_resolution: season_map.is_multi_resolution(),
                tolerance_days: SUB_PERIOD_TOLERANCE_DAYS,
            },
        );
    }

    check_season_observation_coverage(data, season_map, ctx);
    check_season_contiguity(data, season_map, ctx);
}

fn stage_days(stage: &Stage) -> i64 {
    (stage.end_date - stage.start_date).num_days()
}

fn finer_level_spans(season_map: &SeasonMap, cycles: &SeasonCycles, sid: usize) -> Vec<i64> {
    let Some(level) = cycles.group_of(sid) else {
        return Vec::new();
    };
    season_map
        .seasons
        .iter()
        .filter(|s| cycles.group_of(s.id).is_some_and(|l| l < level))
        .filter_map(|s| season_map.resolution_level_of(s.id))
        .filter_map(|span| i64::try_from(span).ok())
        .collect()
}

// mutation-equivalent: {"function": "fits_its_season_occurrence", "mutation": "replace + with - in fits_its_season_occurrence", "ordinal": 1, "reason": "the first disjunct already accepts every days within the tolerance of period, so the slice disjunct decides only days below period - tolerance, where days + tolerance <= period and days - tolerance <= period are both true; above period + tolerance both are false"}
/// A slice never has a finer level's length: such a stage names the wrong level of a layered map.
fn fits_its_season_occurrence(
    stage: &Stage,
    def: &SeasonDefinition,
    season_map: &SeasonMap,
    finer_spans: &[i64],
) -> bool {
    let window = season_period_window(season_map, def, stage);
    if stage.start_date >= window.end || stage.end_date <= window.start {
        return false;
    }
    let period = (window.end - window.start).num_days();
    let days = stage_days(stage);
    (days - period).abs() <= SUB_PERIOD_TOLERANCE_DAYS
        || (days + SUB_PERIOD_TOLERANCE_DAYS <= period
            && !finer_spans
                .iter()
                .any(|&span| (days - span).abs() <= SUB_PERIOD_TOLERANCE_DAYS))
}

// ── Shared stage-index lookup ─────────────────────────────────────────────────

/// Stages sorted by id (matches date order; `partition_point` relies on it).
pub(super) fn build_stage_index(
    data: &ParsedData,
) -> Vec<(chrono::NaiveDate, chrono::NaiveDate, usize)> {
    data.stages
        .stages
        .iter()
        .filter_map(|s| s.season_id.map(|sid| (s.start_date, s.end_date, sid)))
        .collect()
}

/// Resolves the stage-index position containing `date`, or `None` if outside every window.
fn resolve_stage_position(
    stage_index: &[(chrono::NaiveDate, chrono::NaiveDate, usize)],
    date: chrono::NaiveDate,
) -> Option<usize> {
    let pos = stage_index.partition_point(|(start, _, _)| *start <= date);
    if pos == 0 {
        return None;
    }
    let (_, end_date, _) = stage_index[pos - 1];
    (date < end_date).then_some(pos - 1)
}

/// Looks up the season whose stage window contains `date`.
fn season_id_for_date(
    stage_index: &[(chrono::NaiveDate, chrono::NaiveDate, usize)],
    date: chrono::NaiveDate,
) -> Option<usize> {
    resolve_stage_position(stage_index, date).map(|p| stage_index[p].2)
}

/// The season estimation fits `date` under, including history outside the study
/// horizon.
pub(super) fn estimation_season_for_date(
    stage_index: &[(chrono::NaiveDate, chrono::NaiveDate, usize)],
    season_map: &SeasonMap,
    date: chrono::NaiveDate,
) -> Option<usize> {
    season_id_for_date(stage_index, date).or_else(|| season_map.season_for_date(date))
}

/// Whether PAR estimation runs (must agree with [`crate::scenarios::estimation::EstimationPath::resolve`]).
pub(super) fn estimation_active(data: &ParsedData) -> bool {
    let has_history = !data.inflow_history.is_empty();
    let has_stats = !data.inflow_seasonal_stats.is_empty();
    let has_ar = !data.inflow_ar_coefficients.is_empty();
    has_history && !(has_stats && has_ar)
}

// ── Observation-to-season alignment ───────────────────────────────────────────

/// Warns on finer-than-season observations (auto-aggregated), errors on coarser-than-season (cannot disaggregate).
pub(super) fn check_observation_season_alignment(data: &ParsedData, ctx: &mut ValidationContext) {
    if !estimation_active(data) {
        return;
    }

    let Some(season_map) = &data.stages.policy_graph.season_map else {
        return;
    };

    let stage_index = build_stage_index(data);

    let mut counts: HashMap<(i32, usize, i32), usize> = HashMap::new();
    for row in &data.inflow_history {
        if let Some(sid) = estimation_season_for_date(&stage_index, season_map, row.start_date) {
            let year = observation_occurrence_year(season_map, sid, row.start_date);
            *counts.entry((row.hydro_id.0, sid, year)).or_insert(0) += 1;
        }
    }

    let mut finer_violations: Vec<(i32, usize, i32, usize)> = counts
        .iter()
        .filter(|&(_, &n)| n > 1)
        .map(|(&(hid, sid, yr), &n)| (hid, sid, yr, n))
        .collect();
    finer_violations.sort_unstable();
    for (hid, sid, yr, count) in finer_violations {
        let label = hydro_label(&data.hydros, EntityId(hid));
        ctx.record_at(
            "scenarios/inflow_history.parquet",
            EntityLocator::Labelled {
                label: label.clone(),
            },
            SeasonDiagnostic::HistoryFinerThanSeason {
                hydro: label,
                observation_count: count,
                season_id: sid,
                year: yr,
            },
        );
    }

    let defined_season_ids: Vec<usize> = season_map.seasons.iter().map(|s| s.id).collect();

    let mut hydro_years: HashMap<i32, HashSet<i32>> = HashMap::new();
    for &(hid, _sid, yr) in counts.keys() {
        hydro_years.entry(hid).or_default().insert(yr);
    }

    // Boundary years (each hydro's first and last with any observation) are
    // skipped: partial coverage there is expected (history often starts mid-year),
    // so a missing season is not a coarser-than-season signal. Only interior years
    // are checked; a hydro with <3 years has none.
    let mut coarser_violations: Vec<(i32, usize, i32)> = Vec::new();
    for (&hid, years) in &hydro_years {
        let min_yr = years.iter().copied().min().unwrap_or(0);
        let max_yr = years.iter().copied().max().unwrap_or(0);
        for &yr in years {
            if yr == min_yr || yr == max_yr {
                continue;
            }
            for &sid in &defined_season_ids {
                if !counts.contains_key(&(hid, sid, yr)) {
                    coarser_violations.push((hid, sid, yr));
                }
            }
        }
    }
    coarser_violations.sort_unstable();
    for (hid, sid, yr) in coarser_violations {
        let label = hydro_label(&data.hydros, EntityId(hid));
        ctx.record_at(
            "scenarios/inflow_history.parquet",
            EntityLocator::Labelled {
                label: label.clone(),
            },
            SeasonDiagnostic::HistoryCoarserThanSeason {
                hydro: label,
                season_id: sid,
                year: yr,
            },
        );
    }
}

/// Warns when a season has none of the samples estimation fits from
/// ([`estimation_samples`]) and the inflow scheme is not External.
pub(super) fn check_season_observation_coverage(
    data: &ParsedData,
    season_map: &SeasonMap,
    ctx: &mut ValidationContext,
) {
    use novomodelo_core::scenario::SamplingScheme;
    use std::path::Path;

    if !estimation_active(data) {
        return;
    }

    let Ok(training_source) = data
        .config
        .training_scenario_source(Path::new("config.json"))
    else {
        return;
    };
    if training_source.inflow_scheme == SamplingScheme::External {
        return;
    }

    let stage_index = build_stage_index(data);
    // An unaggregatable history fails estimation itself, with its own error.
    let Ok((samples, _skipped_partial)) = estimation_samples(
        &data.inflow_history,
        &data.stages.stages,
        Some(season_map),
        data.config.estimation.history_years,
    ) else {
        return;
    };

    let mut season_obs_count: HashMap<usize, usize> = HashMap::new();
    for (_, start_date, _) in samples {
        if let Some(sid) = estimation_season_for_date(&stage_index, season_map, start_date) {
            *season_obs_count.entry(sid).or_insert(0) += 1;
        }
    }

    for season in season_map
        .seasons
        .iter()
        .filter(|s| season_obs_count.get(&s.id).copied().unwrap_or(0) == 0)
    {
        ctx.record_at(
            "stages.json",
            EntityLocator::Season { id: season.id },
            SeasonDiagnostic::SeasonWithoutObservations {
                season_id: season.id,
                label: season.label.clone(),
            },
        );
    }
}

/// Warns when a defined season is unreferenced by any stage.
pub(super) fn check_season_contiguity(
    data: &ParsedData,
    season_map: &SeasonMap,
    ctx: &mut ValidationContext,
) {
    let referenced_ids: HashSet<usize> = data
        .stages
        .stages
        .iter()
        .filter_map(|s| s.season_id)
        .collect();
    let defined_ids: HashSet<usize> = season_map.seasons.iter().map(|s| s.id).collect();
    let mut unreferenced: Vec<usize> = defined_ids.difference(&referenced_ids).copied().collect();
    unreferenced.sort_unstable();
    for sid in unreferenced {
        ctx.record_at(
            "stages.json",
            EntityLocator::Season { id: sid },
            SeasonDiagnostic::SeasonUnreferenced { season_id: sid },
        );
    }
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
    use super::super::validate_semantic_stages_penalties_scenarios;
    use super::*;
    use crate::test_support::*;
    use crate::{
        config::HistoricalYearRange,
        scenarios::{InflowArCoefficientRow, InflowHistoryRow, InflowSeasonalStatsRow},
        stages::{PostStudyCalendars, StagesData},
        validation::{ErrorKind, ValidationContext},
    };
    use novomodelo_core::test_support::{
        MonthlyLabels, monthly_quarterly_season_map, monthly_season_map, quarterly_season_map,
        weeks_naming_june_then_months,
    };
    use novomodelo_core::{
        EntityId, HorizonGraph,
        temporal::{PolicyGraphType, SeasonCycleType, SeasonDefinition, SeasonMap, Stage},
    };

    // ── Local helpers ─────────────────────────────────────────────────────────

    /// Independent oracle for [`resolve_stage_position`]; kept duplicate so a regression cannot corrupt the reference.
    fn resolve_stage_position_reference(
        stage_index: &[(chrono::NaiveDate, chrono::NaiveDate, usize)],
        date: chrono::NaiveDate,
    ) -> Option<usize> {
        let pos = stage_index.partition_point(|(start, _, _)| *start <= date);
        if pos == 0 {
            return None;
        }
        let (_, end_date, _) = stage_index[pos - 1];
        (date < end_date).then_some(pos - 1)
    }

    /// An `InflowHistoryRow` covering all of `month`.
    fn month_row(year: i32, month: u32) -> InflowHistoryRow {
        let start_date = chrono::NaiveDate::from_ymd_opt(year, month, 1).unwrap();
        InflowHistoryRow {
            hydro_id: EntityId::from(1),
            start_date,
            end_date: start_date
                .checked_add_months(chrono::Months::new(1))
                .unwrap(),
            value_m3s: 100.0,
        }
    }

    /// Full-month rows for every month of `first_year` and the two years after,
    /// except the months `skip` rejects.
    fn three_years_of_month_rows(
        first_year: i32,
        skip: impl Fn(usize) -> bool,
    ) -> Vec<InflowHistoryRow> {
        (0..36usize)
            .filter(|&i| !skip(i))
            .map(|i| month_row(first_year + (i / 12) as i32, (i % 12) as u32 + 1))
            .collect()
    }

    /// Build a windowed `InflowHistoryRow` covering `[date, date + 1 day)`.
    fn history_row(
        hydro_id: EntityId,
        date: chrono::NaiveDate,
        value_m3s: f64,
    ) -> InflowHistoryRow {
        InflowHistoryRow {
            hydro_id,
            start_date: date,
            end_date: date.succ_opt().unwrap(),
            value_m3s,
        }
    }

    /// Build a `StagesData` for `SEMANTIC_SEASON_DURATION_SPREAD` tests on a Monthly map whose
    /// `month_start` is each season's position among the sorted ids.
    fn make_stages_for_resolution_check(
        stage_specs: Vec<(i32, chrono::NaiveDate, chrono::NaiveDate, usize)>,
    ) -> StagesData {
        let season_ids: std::collections::BTreeSet<usize> =
            stage_specs.iter().map(|&(_, _, _, sid)| sid).collect();
        let seasons: Vec<SeasonDefinition> = season_ids
            .iter()
            .enumerate()
            .map(|(pos, &id)| SeasonDefinition {
                id,
                label: format!("Season{id}"),
                month_start: (pos % 12 + 1) as u32,
                day_start: None,
                month_end: None,
                day_end: None,
            })
            .collect();
        let season_map = SeasonMap {
            cycle_type: SeasonCycleType::Monthly,
            seasons,
        };
        stages_data_on_map(season_map, stage_specs)
    }

    /// Build a `StagesData` of `(id, start, end, season_id)` stages on `season_map`.
    fn stages_data_on_map(
        season_map: SeasonMap,
        stage_specs: Vec<(i32, chrono::NaiveDate, chrono::NaiveDate, usize)>,
    ) -> StagesData {
        let stages = stage_specs
            .into_iter()
            .enumerate()
            .map(|(index, (id, start_date, end_date, season_id))| {
                let mut stage = make_stage(id);
                stage.index = index;
                stage.start_date = start_date;
                stage.end_date = end_date;
                stage.season_id = Some(season_id);
                stage.blocks = vec![];
                stage
            })
            .collect();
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
                season_map: Some(season_map),
            },
        }
    }

    /// Build a `StagesData` where each stage has `season_id = Some(i % num_seasons)`.
    /// The policy graph contains a `SeasonMap` with `num_seasons` seasons (IDs 0..num_seasons).
    fn make_stages_with_explicit_season_map(num_stages: usize, num_seasons: usize) -> StagesData {
        let seasons = (0..num_seasons)
            .map(|i| SeasonDefinition {
                id: i,
                label: format!("Season{i}"),
                month_start: (i % 12 + 1) as u32,
                day_start: None,
                month_end: None,
                day_end: None,
            })
            .collect();
        let season_map = SeasonMap {
            cycle_type: SeasonCycleType::Monthly,
            seasons,
        };
        let stages = (0..num_stages)
            .map(|i| {
                let mut stage = make_stage(i as i32);
                stage.index = i;
                stage.start_date = chrono::NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
                stage.end_date = chrono::NaiveDate::from_ymd_opt(2024, 2, 1).unwrap();
                stage.season_id = Some(i % num_seasons);
                stage.blocks = vec![];
                stage
            })
            .collect();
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
                season_map: Some(season_map),
            },
        }
    }

    // ── Season ID range coverage ─────────────────────────────────────────────

    /// Given a monthly study with 12 seasons (IDs 0-11) and 12 stages each
    /// referencing seasons 0-11, no errors are emitted by `SEMANTIC_STAGE_SEASON_UNDEFINED`.
    #[test]
    fn test_season_id_range_coverage_valid_monthly() {
        let stages = make_stages_with_explicit_season_map(12, 12);
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            stages,
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);

        let undefined_season_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.file == std::path::Path::new("stages.json")
                    && e.message().contains("season_definitions")
            })
            .collect();
        assert!(
            undefined_season_errors.is_empty(),
            "all valid season_ids should produce no SEMANTIC_STAGE_SEASON_UNDEFINED errors; got: {:?}",
            ctx.errors()
        );
    }

    /// Given a study where stage 5 has `season_id = 15` but `season_definitions`
    /// only defines seasons 0-11, one `BusinessRuleViolation` is emitted
    /// mentioning stage 5, season_id 15, and the valid range.
    #[test]
    fn test_season_id_range_coverage_undefined_season() {
        let mut stages = make_stages_with_explicit_season_map(12, 12);
        stages.stages[5].season_id = Some(15);

        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            stages,
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None,
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);

        let undefined_season_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("stage 5")
                    && e.message().contains("season_id 15")
            })
            .collect();
        assert_eq!(
            undefined_season_errors.len(),
            1,
            "expected exactly one SEMANTIC_STAGE_SEASON_UNDEFINED error for stage 5 / season_id 15; got: {:?}",
            ctx.errors()
        );
        // The error message must include the valid range.
        assert!(
            undefined_season_errors[0]
                .message()
                .contains("season_definitions"),
            "error message should mention season_definitions; got: {}",
            undefined_season_errors[0].message()
        );
    }

    /// Given a study with `season_map = None` (no `season_definitions`),
    /// the season_id consistency check is skipped — no errors from `SEMANTIC_STAGE_SEASON_UNDEFINED`.
    #[test]
    fn test_season_id_range_coverage_no_season_map() {
        // Build stages with season_ids but no SeasonMap.
        let mut stages = make_stages_5b(vec![0, 1, 2]);
        stages.stages[0].season_id = Some(0);
        stages.stages[1].season_id = Some(1);
        stages.stages[2].season_id = Some(99); // would be invalid if season_map were present

        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            stages,
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None,
        );
        let mut ctx = ValidationContext::new();
        // Call the function directly to isolate `SEMANTIC_STAGE_SEASON_UNDEFINED` from other rules.
        check_season_id_consistency(&data, &mut ctx);

        assert!(
            !ctx.has_errors(),
            "no season_map means SEMANTIC_STAGE_SEASON_UNDEFINED should be skipped entirely; got: {:?}",
            ctx.errors()
        );
    }

    /// Given a study where two stages reference undefined season IDs, two
    /// `BusinessRuleViolation` errors are emitted — one per offending stage.
    #[test]
    fn test_season_id_range_coverage_multiple_violations() {
        let mut stages = make_stages_with_explicit_season_map(12, 12);
        stages.stages[3].season_id = Some(20);
        stages.stages[7].season_id = Some(55);

        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            stages,
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None,
        );
        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let undefined_season_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("season_definitions")
            })
            .collect();
        assert_eq!(
            undefined_season_errors.len(),
            2,
            "expected two SEMANTIC_STAGE_SEASON_UNDEFINED errors (one per offending stage); got: {:?}",
            ctx.errors()
        );
        let has_stage3 = undefined_season_errors
            .iter()
            .any(|e| e.message().contains("stage 3") && e.message().contains("season_id 20"));
        let has_stage7 = undefined_season_errors
            .iter()
            .any(|e| e.message().contains("stage 7") && e.message().contains("season_id 55"));
        assert!(has_stage3, "expected an error for stage 3 / season_id 20");
        assert!(has_stage7, "expected an error for stage 7 / season_id 55");
    }

    // ── Resolution consistency ───────────────────────────────────────────────

    /// Given a monthly study where all stages for each season_id have
    /// durations between 28 and 31 days, no errors are emitted by `SEMANTIC_SEASON_DURATION_SPREAD`.
    #[test]
    fn test_resolution_consistency_monthly_valid() {
        use chrono::NaiveDate;
        // 12 monthly stages; each stage's season_id matches its month index.
        // Durations vary between 28 and 31 days — well within the 7-day band.
        let specs = vec![
            (
                0,
                NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                0,
            ), // 31d
            (
                1,
                NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
                1,
            ), // 29d (leap)
            (
                2,
                NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                2,
            ), // 31d
            (
                3,
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 5, 1).unwrap(),
                3,
            ), // 30d
            (
                4,
                NaiveDate::from_ymd_opt(2024, 5, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 6, 1).unwrap(),
                4,
            ), // 31d
            (
                5,
                NaiveDate::from_ymd_opt(2024, 6, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                5,
            ), // 30d
            (
                6,
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 8, 1).unwrap(),
                6,
            ), // 31d
            (
                7,
                NaiveDate::from_ymd_opt(2024, 8, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 9, 1).unwrap(),
                7,
            ), // 31d
            (
                8,
                NaiveDate::from_ymd_opt(2024, 9, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                8,
            ), // 30d
            (
                9,
                NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 11, 1).unwrap(),
                9,
            ), // 31d
            (
                10,
                NaiveDate::from_ymd_opt(2024, 11, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 12, 1).unwrap(),
                10,
            ), // 30d
            (
                11,
                NaiveDate::from_ymd_opt(2024, 12, 1).unwrap(),
                NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
                11,
            ), // 31d
        ];
        let duration_spread_errors = duration_errors(make_stages_for_resolution_check(specs));
        assert!(
            duration_spread_errors.is_empty(),
            "monthly study with 28-31d stages should produce no SEMANTIC_SEASON_DURATION_SPREAD errors; \
             got: {duration_spread_errors:?}"
        );
    }

    /// Given a study where season_id 0 (January) is shared by a 30-day January
    /// stage and a 91-day stage lying outside January, one
    /// `BusinessRuleViolation` is emitted mentioning season_id 0 and listing
    /// both stages with their durations.
    #[test]
    fn test_resolution_consistency_mixed_monthly_quarterly() {
        use chrono::NaiveDate;
        // season_id 0: one monthly stage (30d) and one quarterly stage (91d).
        let specs = vec![
            (
                0,
                NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 1, 31).unwrap(),
                0,
            ), // 30d monthly
            (
                1,
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                0,
            ), // 91d quarterly
        ];
        let duration_spread_errors = duration_errors(make_stages_for_resolution_check(specs));
        assert_eq!(
            duration_spread_errors.len(),
            1,
            "expected exactly one SEMANTIC_SEASON_DURATION_SPREAD error for season_id 0; got: {duration_spread_errors:?}"
        );
        let msg = &duration_spread_errors[0];
        assert!(
            msg.contains("season_id 0"),
            "error message must mention season_id 0; got: {msg}"
        );
        assert!(
            msg.contains("stage 0") && msg.contains("stage 1"),
            "error message must list both conflicting stage IDs; got: {msg}"
        );
        assert!(
            msg.contains("30d") && msg.contains("91d"),
            "error message must include durations; got: {msg}"
        );
    }

    /// Given disjoint monthly (0-11) and quarterly (12-15) season_ids with no
    /// mixing, no errors are emitted by `SEMANTIC_SEASON_DURATION_SPREAD`.
    #[test]
    fn test_resolution_consistency_disjoint_resolutions() {
        use chrono::NaiveDate;
        // Monthly stages: season_ids 0-11, one stage each.
        let monthly: Vec<(i32, chrono::NaiveDate, chrono::NaiveDate, usize)> = vec![
            (
                0,
                NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                0,
            ),
            (
                1,
                NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
                1,
            ),
            (
                2,
                NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                2,
            ),
            (
                3,
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 5, 1).unwrap(),
                3,
            ),
            (
                4,
                NaiveDate::from_ymd_opt(2024, 5, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 6, 1).unwrap(),
                4,
            ),
            (
                5,
                NaiveDate::from_ymd_opt(2024, 6, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                5,
            ),
            (
                6,
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 8, 1).unwrap(),
                6,
            ),
            (
                7,
                NaiveDate::from_ymd_opt(2024, 8, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 9, 1).unwrap(),
                7,
            ),
            (
                8,
                NaiveDate::from_ymd_opt(2024, 9, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                8,
            ),
            (
                9,
                NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 11, 1).unwrap(),
                9,
            ),
            (
                10,
                NaiveDate::from_ymd_opt(2024, 11, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 12, 1).unwrap(),
                10,
            ),
            (
                11,
                NaiveDate::from_ymd_opt(2024, 12, 1).unwrap(),
                NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
                11,
            ),
        ];
        // Quarterly stages: season_ids 12-15, one stage each.
        let quarterly: Vec<(i32, chrono::NaiveDate, chrono::NaiveDate, usize)> = vec![
            (
                12,
                NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                12,
            ), // 91d
            (
                13,
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                13,
            ), // 91d
            (
                14,
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                14,
            ), // 92d
            (
                15,
                NaiveDate::from_ymd_opt(2024, 10, 1).unwrap(),
                NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
                15,
            ), // 92d
        ];
        let specs: Vec<_> = monthly.into_iter().chain(quarterly).collect();
        let duration_spread_errors = duration_errors(make_stages_for_resolution_check(specs));
        assert!(
            duration_spread_errors.is_empty(),
            "disjoint monthly (0-11) and quarterly (12-15) season_ids should produce no \
             SEMANTIC_SEASON_DURATION_SPREAD errors; got: {duration_spread_errors:?}"
        );
    }

    /// Given a study where season_id 3 (January on this map) is shared by a
    /// 7-day January week and a 30-day stage lying outside January, one
    /// `BusinessRuleViolation` is emitted for season_id 3.
    #[test]
    fn test_resolution_consistency_weekly_vs_monthly() {
        use chrono::NaiveDate;
        // season_id 3: one weekly stage (7d) and one monthly stage (30d).
        let specs = vec![
            (
                0,
                NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 1, 8).unwrap(),
                3,
            ), // 7d weekly
            (
                1,
                NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 3, 2).unwrap(),
                3,
            ), // 30d monthly
        ];
        let duration_spread_errors = duration_errors(make_stages_for_resolution_check(specs));
        assert_eq!(
            duration_spread_errors.len(),
            1,
            "expected exactly one SEMANTIC_SEASON_DURATION_SPREAD error for season_id 3; got: {duration_spread_errors:?}"
        );
        let msg = &duration_spread_errors[0];
        assert!(
            msg.contains("season_id 3"),
            "error message must mention season_id 3; got: {msg}"
        );
        assert!(
            msg.contains("7d") && msg.contains("30d"),
            "error message must include both stage durations; got: {msg}"
        );
    }

    /// Given a `Custom` multi-resolution `season_map` (monthly + quarterly
    /// definitions, `d30-multi-resolution-monthly-quarterly`-shaped) where two
    /// stages mistakenly share quarterly `season_id` 12 despite incompatible
    /// durations, the `SEMANTIC_SEASON_DURATION_SPREAD` error names the mismatch AND notes the
    /// season_map layers multiple resolution levels.
    #[test]
    fn test_resolution_consistency_multi_resolution_map_notes_layering() {
        let mut seasons: Vec<SeasonDefinition> = (0..12)
            .map(|i| SeasonDefinition {
                id: i,
                label: format!("Month{}", i + 1),
                month_start: (i as u32) + 1,
                day_start: Some(1),
                month_end: Some((i as u32) + 1),
                day_end: Some(31),
            })
            .collect();
        seasons.push(SeasonDefinition {
            id: 12,
            label: "Q3".to_string(),
            month_start: 7,
            day_start: Some(1),
            month_end: Some(9),
            day_end: Some(30),
        });
        let season_map = SeasonMap {
            cycle_type: SeasonCycleType::Custom,
            seasons,
        };
        assert!(
            season_map.is_multi_resolution(),
            "precondition: Q3 overlaps the monthly definitions"
        );

        let specs = vec![
            (0, date(2024, 7, 1), date(2024, 10, 1), 12), // 92d quarterly
            (1, date(2024, 1, 1), date(2024, 1, 31), 12), // 30d, mistakenly labeled season_id 12
        ];
        let duration_spread_errors = duration_errors_on_map(season_map, specs);
        assert_eq!(
            duration_spread_errors.len(),
            1,
            "expected exactly one SEMANTIC_SEASON_DURATION_SPREAD error for season_id 12; got: {duration_spread_errors:?}"
        );
        let msg = &duration_spread_errors[0];
        assert!(
            msg.contains("layers multiple resolution levels"),
            "a multi-resolution season_map must be noted in the message; got: {msg}"
        );
    }

    fn duration_errors_on_map(
        season_map: SeasonMap,
        specs: Vec<(i32, chrono::NaiveDate, chrono::NaiveDate, usize)>,
    ) -> Vec<String> {
        duration_errors(stages_data_on_map(season_map, specs))
    }

    fn duration_errors(stages: StagesData) -> Vec<String> {
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            stages,
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None,
        );
        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);
        ctx.errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("incompatible durations")
            })
            .map(|e| e.message().clone())
            .collect()
    }

    /// Given weeks naming June 2026, a July stage, then calendar months through
    /// November 2027, so that June 2027 is one 30-day stage of the season the
    /// June weeks name, no `SEMANTIC_SEASON_DURATION_SPREAD` error is emitted.
    #[test]
    fn test_resolution_consistency_accepts_the_reported_weeks_then_months_calendar() {
        let specs: Vec<_> = weeks_naming_june_then_months()
            .into_iter()
            .zip(0..)
            .map(|((start, end, season), id)| (id, start, end, season))
            .collect();
        assert_eq!(specs.len(), 22);
        let errors = duration_errors(make_stages_for_resolution_check(specs));
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    /// Given a week of April 2026 and April 2027 as one stage, both naming
    /// April, no `SEMANTIC_SEASON_DURATION_SPREAD` error is emitted.
    #[test]
    fn test_resolution_consistency_accepts_a_week_and_its_month_a_year_later() {
        let specs = vec![
            (0, date(2026, 4, 4), date(2026, 4, 11), 3),
            (1, date(2027, 4, 1), date(2027, 5, 1), 3),
        ];
        let errors = duration_errors_on_map(monthly_season_map(MonthlyLabels::OneBased), specs);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    /// Given three slices of June 2026 of 7, 7 and 16 days, all naming June, no
    /// `SEMANTIC_SEASON_DURATION_SPREAD` error is emitted.
    #[test]
    fn test_resolution_consistency_accepts_slices_of_unequal_length() {
        let specs = vec![
            (0, date(2026, 6, 1), date(2026, 6, 8), 5),
            (1, date(2026, 6, 8), date(2026, 6, 15), 5),
            (2, date(2026, 6, 15), date(2026, 7, 1), 5),
        ];
        let errors = duration_errors_on_map(monthly_season_map(MonthlyLabels::OneBased), specs);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    /// Given a quarterly-only map, a January stage and a first-quarter stage
    /// both naming Q1, no `SEMANTIC_SEASON_DURATION_SPREAD` error is emitted.
    #[test]
    fn test_resolution_consistency_accepts_a_month_naming_a_quarter_on_a_quarterly_map() {
        let specs = vec![
            (0, date(2026, 1, 1), date(2026, 2, 1), 0),
            (1, date(2027, 1, 1), date(2027, 4, 1), 0),
        ];
        let errors = duration_errors_on_map(quarterly_season_map(), specs);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    /// Given a monthly-plus-quarterly map, four weeks of June 2026 and June 2027
    /// as one stage, all naming June, no `SEMANTIC_SEASON_DURATION_SPREAD` error is emitted.
    #[test]
    fn test_resolution_consistency_accepts_weeks_and_month_on_a_layered_map() {
        let specs = vec![
            (0, date(2026, 6, 1), date(2026, 6, 8), 5),
            (1, date(2026, 6, 8), date(2026, 6, 15), 5),
            (2, date(2026, 6, 15), date(2026, 6, 22), 5),
            (3, date(2026, 6, 22), date(2026, 6, 29), 5),
            (4, date(2027, 6, 1), date(2027, 7, 1), 5),
        ];
        let errors = duration_errors_on_map(monthly_quarterly_season_map(), specs);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    /// Given a monthly-plus-quarterly map, a January stage naming Q1 and a
    /// first-quarter stage naming Q1, one error names the January stage and the
    /// layering.
    #[test]
    fn test_resolution_consistency_refuses_a_month_naming_a_quarter_on_a_layered_map() {
        let specs = vec![
            (0, date(2026, 1, 1), date(2026, 2, 1), 14),
            (1, date(2027, 1, 1), date(2027, 4, 1), 14),
        ];
        let errors = duration_errors_on_map(monthly_quarterly_season_map(), specs);
        assert_eq!(errors.len(), 1, "got: {errors:?}");
        assert!(errors[0].contains("season_id 14"), "got: {errors:?}");
        assert!(errors[0].contains("stage 0 is neither"), "got: {errors:?}");
        assert!(
            errors[0].contains("layers multiple resolution levels"),
            "got: {errors:?}"
        );
    }

    /// Given a 92-day stage naming January and January 2027, one error names
    /// the 92-day stage.
    #[test]
    fn test_resolution_consistency_refuses_a_stage_longer_than_its_season_period() {
        let specs = vec![
            (0, date(2026, 1, 1), date(2026, 4, 3), 0),
            (1, date(2027, 1, 1), date(2027, 2, 1), 0),
        ];
        let errors = duration_errors_on_map(monthly_season_map(MonthlyLabels::OneBased), specs);
        assert_eq!(errors.len(), 1, "got: {errors:?}");
        assert!(errors[0].contains("season_id 0"), "got: {errors:?}");
        assert!(errors[0].contains("stage 0 is neither"), "got: {errors:?}");
    }

    /// Given a January stage and two 7-day stages lying outside January, all
    /// naming January, one error names both short stages in ascending id order.
    #[test]
    fn test_resolution_consistency_refuses_every_stage_outside_the_season_occurrence() {
        let specs = vec![
            (0, date(2026, 1, 1), date(2026, 2, 1), 0),
            (10, date(2026, 3, 1), date(2026, 3, 8), 0),
            (2, date(2026, 5, 1), date(2026, 5, 8), 0),
        ];
        let errors = duration_errors_on_map(monthly_season_map(MonthlyLabels::OneBased), specs);
        assert_eq!(errors.len(), 1, "got: {errors:?}");
        assert!(
            errors[0].contains("stages 2, 10 are neither"),
            "got: {errors:?}"
        );
    }

    /// Given a 30-day April stage and a 31-day July stage, both naming April,
    /// no `SEMANTIC_SEASON_DURATION_SPREAD` error is emitted: durations within the tolerance
    /// pass without a check of where the stages lie.
    #[test]
    fn test_resolution_consistency_accepts_stages_of_similar_length_wherever_they_lie() {
        let specs = vec![
            (0, date(2026, 4, 1), date(2026, 5, 1), 3),
            (1, date(2026, 7, 1), date(2026, 8, 1), 3),
        ];
        let errors = duration_errors_on_map(monthly_season_map(MonthlyLabels::OneBased), specs);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    /// Given a monthly-plus-quarterly map and a 22-day and an 8-day slice of
    /// June, both naming June, no `SEMANTIC_SEASON_DURATION_SPREAD` error is emitted: months are the
    /// finest level, so no finer level exists to mistake a 22-day slice for.
    #[test]
    fn test_resolution_consistency_accepts_a_slice_of_a_month_as_long_as_another_month() {
        let specs = vec![
            (0, date(2026, 6, 1), date(2026, 6, 23), 5),
            (1, date(2026, 6, 23), date(2026, 7, 1), 5),
        ];
        let errors = duration_errors_on_map(monthly_quarterly_season_map(), specs);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    /// Given a monthly-plus-quarterly map, a 14-day slice of the first quarter
    /// and the first quarter of 2027, both naming Q1, no `SEMANTIC_SEASON_DURATION_SPREAD` error is
    /// emitted: a slice far shorter than a month does not name the month level.
    #[test]
    fn test_resolution_consistency_accepts_a_slice_of_a_quarter_shorter_than_any_month() {
        let specs = vec![
            (0, date(2026, 1, 1), date(2026, 1, 15), 14),
            (1, date(2027, 1, 1), date(2027, 4, 1), 14),
        ];
        let errors = duration_errors_on_map(monthly_quarterly_season_map(), specs);
        assert!(errors.is_empty(), "got: {errors:?}");
    }

    // ── Observation coverage ─────────────────────────────────────────────────

    /// Given a monthly study with 12 seasons and observations present for all
    /// 12 seasons (one per month over 3 years), no warnings are emitted by
    /// `SEMANTIC_SEASON_WITHOUT_OBSERVATIONS`.
    #[test]
    fn test_observation_coverage_all_seasons_have_obs() {
        // 3 years × 12 months = 36 stages; 3 observations per season (one per year).
        let stages = make_stages_with_seasons(36, /*with_season_map=*/ true);
        let history = three_years_of_month_rows(2000, |_| false);
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let no_observation_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::ModelQuality
                    && w.message().contains("has no inflow observations")
            })
            .collect();
        assert!(
            no_observation_warnings.is_empty(),
            "all seasons with observations should produce no SEMANTIC_SEASON_WITHOUT_OBSERVATIONS warnings; \
             got: {no_observation_warnings:?}"
        );
    }

    #[test]
    fn observation_coverage_counts_history_before_the_study() {
        let stages = make_stages_with_seasons(12, /*with_season_map=*/ true);
        let history = three_years_of_month_rows(1990, |_| false);
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let no_observation_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| w.message().contains("has no inflow observations"))
            .collect();
        assert!(
            no_observation_warnings.is_empty(),
            "{no_observation_warnings:?}"
        );
    }

    #[test]
    fn observation_coverage_counts_only_the_history_years() {
        let stages = make_stages_with_seasons(36, /*with_season_map=*/ true);
        let history = three_years_of_month_rows(2000, |i| i % 12 == 5 && i >= 12);
        let mut data = make_data_estimation(vec![make_hydro(1, None)], stages, history);
        data.config.estimation.history_years = Some(HistoricalYearRange {
            from: 2001,
            to: 2002,
        });

        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let no_observation_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| w.message().contains("has no inflow observations"))
            .collect();
        assert_eq!(
            no_observation_warnings.len(),
            1,
            "{no_observation_warnings:?}"
        );
        assert!(no_observation_warnings[0].message().contains("season 5"));
    }

    #[test]
    fn observation_coverage_warns_for_a_season_whose_rows_cover_it_only_partly() {
        use chrono::Datelike;

        let stages = make_stages_with_seasons(36, /*with_season_map=*/ true);
        let mut history = three_years_of_month_rows(2000, |_| false);
        for row in history.iter_mut().filter(|row| row.start_date.month() == 6) {
            row.end_date = row.start_date.with_day(16).unwrap();
        }
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let no_observation_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| w.message().contains("has no inflow observations"))
            .collect();
        assert_eq!(
            no_observation_warnings.len(),
            1,
            "{no_observation_warnings:?}"
        );
        assert!(no_observation_warnings[0].message().contains("season 5"));
    }

    /// Given a study where season 5 has zero observations in inflow_history and
    /// the inflow scheme is InSample (not External), a `ModelQuality` warning is
    /// emitted for season 5 mentioning zero observations.
    #[test]
    fn test_observation_coverage_season_missing_obs_non_external() {
        // Build 3 years of monthly stages with season_map (seasons 0..11).
        let stages = make_stages_with_seasons(36, /*with_season_map=*/ true);
        // Provide observations for all seasons EXCEPT season 5 (month index 5 = June).
        let history = three_years_of_month_rows(2000, |i| i % 12 == 5);
        // config defaults to InSample (minimal_config has no scenario_source).
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let no_observation_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::ModelQuality
                    && w.message().contains("has no inflow observations")
            })
            .collect();
        assert_eq!(
            no_observation_warnings.len(),
            1,
            "expected exactly one SEMANTIC_SEASON_WITHOUT_OBSERVATIONS warning for season 5; got: {no_observation_warnings:?}"
        );
        let msg = &no_observation_warnings[0].message();
        assert!(
            msg.contains("season 5"),
            "warning message must mention season 5; got: {msg}"
        );
    }

    /// Given a study where season 5 has zero observations but the inflow scheme
    /// is External, no warning is emitted by `SEMANTIC_SEASON_WITHOUT_OBSERVATIONS`.
    #[test]
    fn test_observation_coverage_season_missing_obs_external() {
        let stages = make_stages_with_seasons(36, /*with_season_map=*/ true);
        // Same history as above: no observations for season 5 (June).
        let history = three_years_of_month_rows(2000, |i| i % 12 == 5);
        let mut data = make_data_estimation(vec![make_hydro(1, None)], stages, history);
        data.config = config_with_training_external_inflow();

        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let no_observation_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::ModelQuality
                    && w.message().contains("has no inflow observations")
            })
            .collect();
        assert!(
            no_observation_warnings.is_empty(),
            "External inflow scheme should suppress SEMANTIC_SEASON_WITHOUT_OBSERVATIONS warnings; \
             got: {no_observation_warnings:?}"
        );
    }

    // ── Contiguity ────────────────────────────────────────────────────────────

    /// Given a study where all defined seasons (0-11) are referenced by at
    /// least one stage, no warnings are emitted by `SEMANTIC_SEASON_UNREFERENCED`.
    #[test]
    fn test_contiguity_no_gaps() {
        // 12 stages each referencing a distinct season 0..11.
        let stages = make_stages_with_explicit_season_map(12, 12);
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            stages,
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None,
        );
        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let unreferenced_season_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::ModelQuality
                    && w.message().contains("not referenced by any stage")
            })
            .collect();
        assert!(
            unreferenced_season_warnings.is_empty(),
            "no gaps should produce no SEMANTIC_SEASON_UNREFERENCED warnings; got: {unreferenced_season_warnings:?}"
        );
    }

    /// Given stages referencing seasons {0, 1, 2, 4, 5} with season 3 defined
    /// but unreferenced, a `ModelQuality` warning is emitted for season 3.
    #[test]
    fn test_contiguity_gap_detected() {
        // Build a SeasonMap with 6 seasons (0..5) and 5 stages referencing
        // seasons {0, 1, 2, 4, 5} — leaving season 3 unreferenced.
        let seasons: Vec<SeasonDefinition> = (0..6)
            .map(|i| SeasonDefinition {
                id: i,
                label: format!("Season{i}"),
                month_start: (i % 12 + 1) as u32,
                day_start: None,
                month_end: None,
                day_end: None,
            })
            .collect();
        let season_map = SeasonMap {
            cycle_type: SeasonCycleType::Monthly,
            seasons,
        };
        // 5 stages: reference seasons 0, 1, 2, 4, 5 (skipping 3).
        let referenced = [0usize, 1, 2, 4, 5];
        let stages_vec: Vec<Stage> = referenced
            .iter()
            .enumerate()
            .map(|(idx, &sid)| {
                let mut stage = make_stage(idx as i32);
                stage.index = idx;
                stage.start_date = chrono::NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
                stage.end_date = chrono::NaiveDate::from_ymd_opt(2024, 2, 1).unwrap();
                stage.season_id = Some(sid);
                stage.blocks = vec![];
                stage
            })
            .collect();
        let stages = StagesData {
            openings_declared: std::collections::HashSet::new(),
            post_study: PostStudyCalendars::default(),
            stages: stages_vec,
            policy_graph: HorizonGraph {
                stage_discount_rate_overrides: std::collections::BTreeMap::new(),
                graph_type: PolicyGraphType::FiniteHorizon,
                annual_discount_rate: 0.06,
                transitions: vec![],
                nodes: Vec::new(),
                season_map: Some(season_map),
            },
        };
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            stages,
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None,
        );
        let mut ctx = ValidationContext::new();
        check_season_id_consistency(&data, &mut ctx);

        let unreferenced_season_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::ModelQuality
                    && w.message().contains("not referenced by any stage")
            })
            .collect();
        assert_eq!(
            unreferenced_season_warnings.len(),
            1,
            "expected exactly one SEMANTIC_SEASON_UNREFERENCED warning for season 3; got: {unreferenced_season_warnings:?}"
        );
        let msg = &unreferenced_season_warnings[0].message();
        assert!(
            msg.contains("season 3"),
            "warning message must mention season 3; got: {msg}"
        );
    }

    // ── Observation-to-season alignment ───────────────────────────────────────

    /// Given a monthly study with one observation per hydro per month per year,
    /// no errors and no alignment warnings are emitted.
    #[test]
    fn test_observation_alignment_valid_monthly() {
        // 36 stages = 3 years × 12 months, season_map present.
        let stages = make_stages_with_seasons(36, /*with_season_map=*/ true);
        // Exactly one obs per (hydro 1, season, year): 36 observations total.
        let history = make_history_rows(1, 36);
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        let alignment_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.kind() == ErrorKind::BusinessRuleViolation)
            .collect();
        assert!(
            alignment_errors.is_empty(),
            "valid monthly observations should produce no alignment errors; \
             got: {alignment_errors:?}"
        );
        let finer_history_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::BusinessRuleViolation && w.message().contains("aggregated")
            })
            .collect();
        assert!(
            finer_history_warnings.is_empty(),
            "valid monthly observations should produce no aggregation warnings; \
             got: {finer_history_warnings:?}"
        );
    }

    /// Given a monthly study where hydro 1 has 2 observations for season 0
    /// (January) year 2020, a warning (not an error) is emitted for the
    /// duplicated season.
    #[test]
    fn test_observation_alignment_duplicate_obs() {
        // Season 0 (January 2020) has two observations — finer-than-season.
        let mut history = vec![
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2020, 1, 5).unwrap(),
                100.0,
            ),
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2020, 1, 20).unwrap(),
                200.0,
            ),
        ];
        // Add one observation per month for February–December 2020.
        for month in 2u32..=12 {
            history.push(history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2020, month, 15).unwrap(),
                f64::from(month) * 10.0,
            ));
        }
        // Build 12 stages covering January 2020 – December 2020, season_map present.
        let mut stages_2020 = make_stages_with_seasons(12, /*with_season_map=*/ true);
        // Override stage dates to cover year 2020.
        for (i, stage) in stages_2020.stages.iter_mut().enumerate() {
            let month = (i % 12) as u32 + 1;
            stage.start_date = chrono::NaiveDate::from_ymd_opt(2020, month, 1).unwrap();
            let (end_year, end_month) = if month == 12 {
                (2021, 1u32)
            } else {
                (2020, month + 1)
            };
            stage.end_date = chrono::NaiveDate::from_ymd_opt(end_year, end_month, 1).unwrap();
        }
        let mut data = make_data_estimation(vec![make_hydro(1, None)], stages_2020, history);
        data.hydros[0].name = "FURNAS".to_string();

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        // Must produce no errors — finer-than-season is a warning, not an error.
        assert!(
            ctx.errors().is_empty(),
            "finer-than-season observations must not produce errors; got: {:?}",
            ctx.errors()
        );

        // Must produce exactly one warning stating observations will be aggregated.
        let finer_history_warnings: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.kind() == ErrorKind::BusinessRuleViolation
                    && w.message().contains("will be aggregated")
            })
            .collect();
        assert_eq!(
            finer_history_warnings.len(),
            1,
            "expected exactly one SEMANTIC_HISTORY_FINER_THAN_SEASON aggregation warning; got: {finer_history_warnings:?}"
        );
        let msg = &finer_history_warnings[0].message();
        assert!(
            msg.contains("Hydro \"FURNAS\" (id=1)"),
            "warning must mention hydro 1; got: {msg}"
        );
        assert!(
            msg.contains("season 0"),
            "warning must mention season 0; got: {msg}"
        );
        assert!(
            msg.contains("year 2020"),
            "warning must mention year 2020; got: {msg}"
        );
        assert!(
            msg.contains(" 2 ") || msg.contains("has 2 observations"),
            "warning must mention count 2; got: {msg}"
        );
        assert_eq!(
            finer_history_warnings[0].entity,
            Some("Hydro \"FURNAS\" (id=1)".to_string()),
            "entity context must be 'Hydro 1'; got: {:?}",
            finer_history_warnings[0].entity
        );
    }

    /// Given quarterly observations (1 obs per quarter) with a monthly SeasonMap,
    /// a `BusinessRuleViolation` error is emitted for coarser-than-season
    /// observations that cannot be disaggregated.
    ///
    /// The coarser-than-season check only applies to interior years (not the
    /// first or last calendar year a hydro has observations). Three calendar
    /// years are used so 2019 is an interior year. Only 2019 gets the quarterly
    /// (coarse) pattern; boundary years 2018 and 2020 get one full-month
    /// observation each.
    #[test]
    fn test_observation_alignment_coarser_than_season() {
        // Build 12 monthly stages covering 2020, season_map present (12 seasons).
        let mut stages_2020 = make_stages_with_seasons(12, /*with_season_map=*/ true);
        for (i, stage) in stages_2020.stages.iter_mut().enumerate() {
            let month = (i % 12) as u32 + 1;
            stage.start_date = chrono::NaiveDate::from_ymd_opt(2020, month, 1).unwrap();
            let (end_year, end_month) = if month == 12 {
                (2021, 1u32)
            } else {
                (2020, month + 1)
            };
            stage.end_date = chrono::NaiveDate::from_ymd_opt(end_year, end_month, 1).unwrap();
        }

        // History spans 2018-2020 so that 2019 is an interior year.
        let history = vec![
            // Boundary year 2018 — one observation, not checked.
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2018, 1, 15).unwrap(),
                50.0,
            ),
            // Interior year 2019 — quarterly (coarse), should trigger error.
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2019, 2, 15).unwrap(),
                100.0,
            ),
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2019, 5, 15).unwrap(),
                200.0,
            ),
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2019, 8, 15).unwrap(),
                300.0,
            ),
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2019, 11, 15).unwrap(),
                400.0,
            ),
            // Boundary year 2020 — one observation, not checked.
            history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2020, 1, 15).unwrap(),
                50.0,
            ),
        ];
        let data = make_data_estimation(vec![make_hydro(1, None)], stages_2020, history);

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        // Must produce at least one coarser-than-season error.
        let coarser_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("coarser-than-season")
            })
            .collect();
        assert!(
            !coarser_errors.is_empty(),
            "coarser-than-season observations must produce at least one \
             BusinessRuleViolation error; got none"
        );
        // All errors must mention "cannot be disaggregated".
        for e in &coarser_errors {
            assert!(
                e.message().contains("cannot be disaggregated"),
                "error message must mention 'cannot be disaggregated'; got: {}",
                e.message()
            );
        }
    }

    /// Given a study where `season_map` is `None`, the alignment check is skipped entirely.
    #[test]
    fn test_observation_alignment_no_season_map() {
        // No season_map → the alignment check must not run.
        let stages = make_stages_with_seasons(12, /*with_season_map=*/ false);
        let history = make_history_rows(1, 12);
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        assert!(
            ctx.errors().is_empty(),
            "the alignment check must be skipped when season_map is None; got errors: {:?}",
            ctx.errors()
        );
    }

    /// Given estimation inactive (both stats and AR coefficients present),
    /// the alignment check is skipped.
    #[test]
    fn test_observation_alignment_estimation_inactive() {
        let stages = make_stages_with_seasons(12, /*with_season_map=*/ true);
        let history = make_history_rows(1, 12);
        let mut data = make_data_estimation(vec![make_hydro(1, None)], stages, history);
        // Supply both stats and AR coefficients to deactivate estimation.
        data.inflow_seasonal_stats = vec![InflowSeasonalStatsRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            mean_m3s: 100.0,
            std_m3s: 10.0,
        }];
        data.inflow_ar_coefficients = vec![InflowArCoefficientRow {
            hydro_id: EntityId::from(1),
            stage_id: 0,
            lag: 1,
            coefficient: 0.5,
        }];

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        assert!(
            ctx.errors().is_empty(),
            "the alignment check must be skipped when estimation is inactive; got errors: {:?}",
            ctx.errors()
        );
    }

    /// `resolve_stage_position` (the shared helper behind `season_id_for_date`,
    /// `check_season_observation_coverage`, and
    /// `scenarios::check_estimation_prerequisites`) must resolve every history
    /// row's stage position identically to the independent
    /// `resolve_stage_position_reference` oracle; `estimation_active` must
    /// match the inline `has_history && !(has_stats && has_ar)` predicate.
    #[test]
    fn shared_stage_index_helper_matches_pre_share_inline_builds() {
        let stages = make_stages_with_seasons(12, /*with_season_map=*/ true);
        let history = make_history_rows(1, 12);
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let has_history = !data.inflow_history.is_empty();
        let has_stats = !data.inflow_seasonal_stats.is_empty();
        let has_ar = !data.inflow_ar_coefficients.is_empty();
        assert_eq!(
            estimation_active(&data),
            has_history && !(has_stats && has_ar),
            "estimation_active must match the inline predicate all three sites computed"
        );
        assert!(
            estimation_active(&data),
            "fixture must have estimation active"
        );

        let stage_index = build_stage_index(&data);
        for row in &data.inflow_history {
            let resolved = resolve_stage_position(&stage_index, row.start_date);
            assert_eq!(
                resolved,
                resolve_stage_position_reference(&stage_index, row.start_date),
                "resolved stage position for {:?} must match the pre-share inline build",
                row.start_date
            );
            assert_eq!(
                season_id_for_date(&stage_index, row.start_date),
                resolved.map(|p| stage_index[p].2),
                "season_id_for_date must derive its result from the shared position"
            );
        }
    }

    /// Given a monthly study where inflow history runs from April 1990 through
    /// September 2020, the boundary years 1990 and 2020 are partial (missing
    /// Jan-Mar 1990 and Oct-Dec 2020 respectively). The coarser-than-season
    /// check must produce no errors for those years.
    #[test]
    fn test_observation_alignment_partial_boundary_years_no_error() {
        let stages = make_stages_with_seasons(12, /*with_season_map=*/ true);

        // Build history: April 1990 – September 2020 (inclusive).
        let mut history: Vec<InflowHistoryRow> = Vec::new();

        // Partial first year: April–December 1990.
        for month in 4u32..=12 {
            history.push(history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(1990, month, 15).unwrap(),
                100.0,
            ));
        }
        // Complete interior years: 1991 through 2019.
        for year in 1991i32..=2019 {
            for month in 1u32..=12 {
                history.push(history_row(
                    EntityId::from(1),
                    chrono::NaiveDate::from_ymd_opt(year, month, 15).unwrap(),
                    100.0,
                ));
            }
        }
        // Partial last year: January–September 2020.
        for month in 1u32..=9 {
            history.push(history_row(
                EntityId::from(1),
                chrono::NaiveDate::from_ymd_opt(2020, month, 15).unwrap(),
                100.0,
            ));
        }

        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        let coarser_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("coarser-than-season")
            })
            .collect();
        assert!(
            coarser_errors.is_empty(),
            "partial boundary years must not produce coarser-than-season errors; \
             got: {coarser_errors:?}"
        );
    }

    /// Given a monthly study (12 seasons) where inflow history spans complete
    /// calendar years (1991-2019) but season 6 (July) is missing for the
    /// interior year 2005, a coarser-than-season error IS produced for that
    /// missing `(hydro, season, year)` group.
    #[test]
    fn test_observation_alignment_missing_interior_season_produces_error() {
        let stages = make_stages_with_seasons(12, /*with_season_map=*/ true);

        // Build history: 1991-2019, all months, except July 2005 (season 6).
        let mut history: Vec<InflowHistoryRow> = Vec::new();
        for year in 1991i32..=2019 {
            for month in 1u32..=12 {
                // Skip July 2005 to simulate a missing interior-year season.
                if year == 2005 && month == 7 {
                    continue;
                }
                history.push(history_row(
                    EntityId::from(1),
                    chrono::NaiveDate::from_ymd_opt(year, month, 15).unwrap(),
                    100.0,
                ));
            }
        }

        let mut data = make_data_estimation(vec![make_hydro(1, None)], stages, history);
        data.hydros[0].name = "FURNAS".to_string();

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        let coarser_errors: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("coarser-than-season")
            })
            .collect();
        assert!(
            !coarser_errors.is_empty(),
            "a missing season in an interior year must produce a coarser-than-season error"
        );
        // The error must specifically reference hydro 1, season 6, year 2005.
        let target = coarser_errors.iter().find(|e| {
            e.message().contains("Hydro \"FURNAS\" (id=1)")
                && e.message().contains("season 6")
                && e.message().contains("year 2005")
        });
        assert_eq!(
            target.and_then(|e| e.entity.as_deref()),
            Some(r#"Hydro "FURNAS" (id=1)"#),
            "expected an error for hydro 1 season 6 year 2005; got: {coarser_errors:?}"
        );
    }

    #[test]
    fn test_observation_alignment_counts_weekly_history_by_iso_week_numbering_year() {
        use novomodelo_core::test_support::weekly_season_map;

        let mut stages = make_stages_with_seasons(0, /*with_season_map=*/ false);
        stages.policy_graph.season_map = Some(weekly_season_map());
        let last_monday = chrono::NaiveDate::from_ymd_opt(2017, 12, 25).unwrap();
        let history: Vec<InflowHistoryRow> = chrono::NaiveDate::from_ymd_opt(2013, 12, 30)
            .unwrap()
            .iter_weeks()
            .take_while(|monday| *monday <= last_monday)
            .map(|monday| history_row(EntityId::from(1), monday, 100.0))
            .collect();
        let data = make_data_estimation(vec![make_hydro(1, None)], stages, history);

        let mut ctx = ValidationContext::new();
        check_observation_season_alignment(&data, &mut ctx);

        let missing_week_1: Vec<_> = ctx
            .errors()
            .into_iter()
            .filter(|e| e.message().contains("season 0 year 2015"))
            .collect();
        assert!(
            missing_week_1.is_empty(),
            "ISO 2015-W01 starts on 2014-12-29 and must count toward 2015; got: {missing_week_1:?}"
        );
        let week_53_fold: Vec<_> = ctx
            .warnings()
            .into_iter()
            .filter(|w| {
                w.message()
                    .contains("has 2 observations for season 51 year 2015")
            })
            .collect();
        assert_eq!(
            week_53_fold.len(),
            1,
            "ISO 2015-W52 and W53 must share one season-51 bucket; got: {:?}",
            ctx.warnings()
        );
    }

    #[test]
    fn season_display_matches_the_pre_migration_text() {
        use super::SeasonDiagnostic as D;

        let table: Vec<(D, &str, &str)> = vec![
            (
                D::StageSeasonUndefined {
                    stage_id: 4,
                    season_id: 9,
                    valid_season_ids: vec![0, 1, 2],
                },
                "semantic.5b.27",
                "stage 4 has season_id 9 which is not defined in season_definitions; valid season IDs are [0, 1, 2]",
            ),
            (
                D::SeasonDurationSpread {
                    season_id: 2,
                    stage_days: vec![(1, 45), (2, 30), (10, 31)],
                    offenders: vec![1],
                    multi_resolution: false,
                    tolerance_days: 7,
                },
                "semantic.5b.29",
                "stages sharing season_id 2 have incompatible durations: stage 1 (45d), stage 10 (31d), stage 2 (30d); each stage must span its season's period (within 7 days) or be a slice that overlaps it and is at least 7 days shorter; stage 1 is neither",
            ),
            (
                D::SeasonDurationSpread {
                    season_id: 3,
                    stage_days: vec![(5, 7), (6, 31)],
                    offenders: vec![5, 6],
                    multi_resolution: true,
                    tolerance_days: 7,
                },
                "semantic.5b.29",
                "stages sharing season_id 3 have incompatible durations: stage 5 (7d), stage 6 (31d); each stage must span its season's period (within 7 days) or be a slice that overlaps it and is at least 7 days shorter; stages 5, 6 are neither (season_definitions layers multiple resolution levels; verify each stage's declared season_id matches its intended level)",
            ),
            (
                D::HistoryFinerThanSeason {
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    observation_count: 2,
                    season_id: 5,
                    year: 2015,
                },
                "semantic.5b.31.1",
                "Hydro \"LAJES\" (id=3) has 2 observations for season 5 year 2015 in inflow_history.parquet; these will be aggregated to season resolution during PAR estimation",
            ),
            (
                D::HistoryCoarserThanSeason {
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    season_id: 5,
                    year: 2015,
                },
                "semantic.5b.31.2",
                "Hydro \"LAJES\" (id=3) has no observations for season 5 year 2015 in inflow_history.parquet, suggesting coarser-than-season observation resolution; coarser-than-season observations cannot be disaggregated and are not supported",
            ),
            (
                D::SeasonWithoutObservations {
                    season_id: 2,
                    label: "Wet".to_string(),
                },
                "semantic.5b.28",
                "season 2 ('Wet') has no inflow observations in inflow_history.parquet; PAR estimation for this season will have no data unless all stages use External scenarios",
            ),
            (
                D::SeasonUnreferenced { season_id: 6 },
                "semantic.5b.30",
                "season 6 is defined in season_definitions but not referenced by any stage; this season will have no PAR parameters",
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
    fn season_findings_carry_their_entity_locator() {
        use chrono::NaiveDate;

        let mut undefined = make_stages_with_explicit_season_map(3, 4);
        undefined.stages[1].season_id = Some(15);
        let spread = make_stages_for_resolution_check(vec![
            (
                0,
                NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 1, 31).unwrap(),
                0,
            ),
            (
                1,
                NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(),
                0,
            ),
        ]);

        let mut ctx = ValidationContext::new();
        for stages in [undefined, spread] {
            let data = make_data_5b(
                vec![make_hydro_ordered_penalties(1)],
                stages,
                vec![make_bus_with_deficit(1, 10.0)],
                vec![],
                vec![],
                None,
            );
            check_season_id_consistency(&data, &mut ctx);
        }
        let entries: Vec<_> = ctx.errors().into_iter().chain(ctx.warnings()).collect();

        for (locator, entity) in [
            (
                EntityLocator::Entity {
                    entity_type: "Stage",
                    id: 1,
                },
                "Stage 1",
            ),
            (EntityLocator::Season { id: 3 }, "Season 3"),
            (EntityLocator::Season { id: 0 }, "Season 0"),
        ] {
            assert_eq!(locator.to_string(), entity);
            assert!(
                entries
                    .iter()
                    .any(|e| e.locator() == Some(&locator) && e.entity.as_deref() == Some(entity)),
                "no finding carries {locator:?} with entity {entity:?}, got: {:?}",
                entries
                    .iter()
                    .map(|e| (&e.entity, e.locator()))
                    .collect::<Vec<_>>()
            );
        }
    }
}
