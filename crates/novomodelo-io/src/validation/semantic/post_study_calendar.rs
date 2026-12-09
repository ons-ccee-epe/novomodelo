//! Layer 5a — post-study calendar well-formedness, shared by every post-study calendar key.

use std::fmt;

use chrono::NaiveDate;
use novomodelo_core::PostStudyStage;
use novomodelo_core::temporal::{
    Block, BlockMode, NoiseMethod, ScenarioSourceConfig, Stage, StageRiskConfig, StageStateConfig,
};

use super::super::{
    ValidationContext,
    rules::{self, ValidationRule},
};
use crate::validation::schema::BoundaryFormat;

// ── PostStudyCalendarDiagnostic ───────────────────────────────────────────────

/// A finding of the post-study calendar well-formedness check; the variants carry the values
/// its message is built from, and the `Display` text is the English rendering. A
/// `legacy_format` field is `true` when the calendar is read from the legacy
/// `post_study_stages.json` file and `false` when it is read from `stages.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum PostStudyCalendarDiagnostic {
    /// A post-study stage whose duration rounds to a non-positive whole-day span.
    StageSpanNotPositive {
        /// The stage's `start_date`.
        start_date: NaiveDate,
        /// The stage's `duration_hours`.
        duration_hours: f64,
    },
    /// The first post-study stage does not start at the study horizon end.
    FirstStageNotAtStudyEnd {
        /// The first post-study stage's `start_date`.
        first_start: NaiveDate,
        /// The date the study horizon ends.
        study_end: NaiveDate,
    },
    /// A post-study calendar is declared on a study with no study stages.
    CalendarWithoutStudyStages {
        /// Whether the calendar is read from the legacy file.
        legacy_format: bool,
    },
    /// A post-study stage does not end where the next one starts.
    StagesNotContiguous {
        /// `start_date` of the stage.
        start_date: NaiveDate,
        /// The date the stage ends.
        end_date: NaiveDate,
        /// `start_date` of the next stage.
        next_start_date: NaiveDate,
    },
}

impl PostStudyCalendarDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::StageSpanNotPositive { .. }
            | Self::FirstStageNotAtStudyEnd { .. }
            | Self::CalendarWithoutStudyStages { .. }
            | Self::StagesNotContiguous { .. } => &rules::POST_STUDY_BOUNDARY_INCONSISTENT,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::test_support::date;

        vec![
            (
                "StageSpanNotPositive",
                Self::StageSpanNotPositive {
                    start_date: date(2024, 2, 1),
                    duration_hours: 0.5,
                },
            ),
            (
                "FirstStageNotAtStudyEnd",
                Self::FirstStageNotAtStudyEnd {
                    first_start: date(2024, 2, 1),
                    study_end: date(2024, 1, 1),
                },
            ),
            (
                "CalendarWithoutStudyStages",
                Self::CalendarWithoutStudyStages {
                    legacy_format: false,
                },
            ),
            (
                "StagesNotContiguous",
                Self::StagesNotContiguous {
                    start_date: date(2024, 2, 1),
                    end_date: date(2024, 2, 15),
                    next_start_date: date(2024, 3, 1),
                },
            ),
        ]
    }
}

impl fmt::Display for PostStudyCalendarDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StageSpanNotPositive {
                start_date,
                duration_hours,
            } => write!(
                f,
                "post-study stage starting {start_date} has duration_hours {duration_hours} that rounds to a \
                 non-positive whole-day span; declare a duration of at least a day."
            ),
            Self::FirstStageNotAtStudyEnd {
                first_start,
                study_end,
            } => write!(
                f,
                "first post-study stage starts {first_start} but the study horizon ends {study_end}; the \
                 post-study calendar must begin exactly at the study horizon end."
            ),
            Self::CalendarWithoutStudyStages { legacy_format } => {
                let declaration = if *legacy_format {
                    "post_study_stages.json is declared"
                } else {
                    "stages.json declares a post-study calendar"
                };
                write!(
                    f,
                    "{declaration} but the study has no study stages to anchor the post-study \
                     calendar against."
                )
            }
            Self::StagesNotContiguous {
                start_date,
                end_date,
                next_start_date,
            } => write!(
                f,
                "post-study stages are not date-contiguous: the stage starting {start_date} ends {end_date} \
                 but the next stage starts {next_start_date}; each stage must end exactly where the next \
                 begins."
            ),
        }
    }
}

/// Build a post-study calendar as `Stage`s (each `end_date` is
/// [`PostStudyStage::end_date`] — the whole-day alignment
/// [`StageCalendar`](novomodelo_stochastic::season_cast::StageCalendar) coverage
/// needs, mirroring the pre-study duration→days round in `travel_time`),
/// enforcing invariant (a). `format` names the file of every diagnostic and `key`,
/// the calendar key the user wrote, its field path. Returns the stages and whether
/// they are well-formed; a non-well-formed calendar suppresses the coverage pass so its
/// errors are not noise on a broken calendar.
pub(super) fn build_post_study_calendar(
    stages: &[PostStudyStage],
    format: BoundaryFormat,
    key: &str,
    study_end: Option<NaiveDate>,
    ctx: &mut ValidationContext,
) -> (Vec<Stage>, bool) {
    let file = format.post_study_calendar_file();
    let mut calendar_stages: Vec<Stage> = Vec::with_capacity(stages.len());
    let mut well_formed = true;

    for (i, stage) in stages.iter().enumerate() {
        match stage.end_date() {
            Some(end_date) if end_date > stage.start_date => {
                calendar_stages.push(make_calendar_stage(
                    i,
                    stage.start_date,
                    end_date,
                    stage.duration_hours,
                ));
            }
            _ => {
                ctx.record(
                    file,
                    Some(format!("{key}[{i}]")),
                    PostStudyCalendarDiagnostic::StageSpanNotPositive {
                        start_date: stage.start_date,
                        duration_hours: stage.duration_hours,
                    },
                );
                well_formed = false;
            }
        }
    }

    match (calendar_stages.first(), study_end) {
        (Some(first), Some(end)) if first.start_date != end => {
            ctx.record(
                file,
                Some(format!("{key}[0].start_date")),
                PostStudyCalendarDiagnostic::FirstStageNotAtStudyEnd {
                    first_start: first.start_date,
                    study_end: end,
                },
            );
            well_formed = false;
        }
        (Some(_), None) => {
            ctx.record(
                file,
                Some(key),
                PostStudyCalendarDiagnostic::CalendarWithoutStudyStages {
                    legacy_format: matches!(format, BoundaryFormat::Legacy(_)),
                },
            );
            well_formed = false;
        }
        _ => {}
    }

    for pair in calendar_stages.windows(2) {
        if pair[0].end_date != pair[1].start_date {
            ctx.record(
                file,
                Some(format!("{key} start_date={}", pair[1].start_date)),
                PostStudyCalendarDiagnostic::StagesNotContiguous {
                    start_date: pair[0].start_date,
                    end_date: pair[0].end_date,
                    next_start_date: pair[1].start_date,
                },
            );
            well_formed = false;
        }
    }

    (calendar_stages, well_formed)
}

/// Synthesize a `Stage` carrying only the fields
/// [`StageCalendar`](novomodelo_stochastic::season_cast::StageCalendar) reads
/// (`start_date`, `end_date`, `blocks`); the rest are inert placeholders.
fn make_calendar_stage(
    index: usize,
    start_date: NaiveDate,
    end_date: NaiveDate,
    duration_hours: f64,
) -> Stage {
    Stage {
        index,
        id: i32::try_from(index).unwrap_or(i32::MAX),
        start_date,
        end_date,
        season_id: None,
        blocks: vec![Block {
            index: 0,
            name: "post_study".to_string(),
            duration_hours,
        }],
        block_mode: BlockMode::Parallel,
        state_config: StageStateConfig {
            storage: true,
            inflow_lags: false,
        },
        risk_config: StageRiskConfig::Expectation,
        scenario_config: ScenarioSourceConfig {
            branching_factor: 1,
            noise_method: NoiseMethod::Saa,
        },
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use chrono::{NaiveDate, TimeDelta};
    use novomodelo_core::PostStudyStage;

    use super::build_post_study_calendar;
    use crate::legacy::post_study_stages::PostStudyFormat;
    use crate::validation::ValidationContext;
    use crate::validation::schema::BoundaryFormat;

    #[test]
    fn field_paths_name_the_given_key() {
        let start = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
        let stages = [
            PostStudyStage {
                start_date: start,
                duration_hours: 168.0,
            },
            PostStudyStage {
                start_date: start + TimeDelta::days(14),
                duration_hours: 168.0,
            },
            PostStudyStage {
                start_date: start + TimeDelta::days(28),
                duration_hours: 1.0,
            },
        ];
        let mut ctx = ValidationContext::new();

        let (_, well_formed) = build_post_study_calendar(
            &stages,
            BoundaryFormat::Current,
            "post_study_water_stages",
            Some(start - TimeDelta::days(1)),
            &mut ctx,
        );
        build_post_study_calendar(
            &stages[..1],
            BoundaryFormat::Current,
            "post_study_water_stages",
            None,
            &mut ctx,
        );

        assert!(!well_formed);
        let errors = ctx.errors();
        assert_eq!(errors.len(), 4, "got: {errors:?}");
        for entry in errors {
            assert_eq!(entry.file.to_str(), Some("stages.json"), "{entry:?}");
            let entity = entry.entity.as_deref().unwrap();
            assert!(
                entity.starts_with("post_study_water_stages"),
                "field path must name the given key, got: {entity}"
            );
        }
    }

    #[test]
    fn anchorless_calendar_message_follows_the_format() {
        let start = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
        let stages = [PostStudyStage {
            start_date: start,
            duration_hours: 168.0,
        }];
        let message = |format: BoundaryFormat| {
            let mut ctx = ValidationContext::new();
            build_post_study_calendar(&stages, format, "key", None, &mut ctx);
            ctx.errors()[0].message().clone()
        };

        assert_eq!(
            message(BoundaryFormat::Legacy(PostStudyFormat::Absent)),
            "post_study_stages.json is declared but the study has no study stages to anchor \
             the post-study calendar against."
        );
        assert_eq!(
            message(BoundaryFormat::Current),
            "stages.json declares a post-study calendar but the study has no study stages to \
             anchor the post-study calendar against."
        );
    }

    #[test]
    fn post_study_calendar_display_matches_the_pre_migration_text() {
        use super::PostStudyCalendarDiagnostic as D;
        use crate::test_support::date;

        let table: Vec<(D, &str, &str)> = vec![
            (
                D::StageSpanNotPositive {
                    start_date: date(2024, 2, 1),
                    duration_hours: 0.5,
                },
                "semantic.5a.47",
                "post-study stage starting 2024-02-01 has duration_hours 0.5 that rounds to a non-positive whole-day span; declare a duration of at least a day.",
            ),
            (
                D::FirstStageNotAtStudyEnd {
                    first_start: date(2024, 2, 1),
                    study_end: date(2024, 1, 1),
                },
                "semantic.5a.47",
                "first post-study stage starts 2024-02-01 but the study horizon ends 2024-01-01; the post-study calendar must begin exactly at the study horizon end.",
            ),
            (
                D::CalendarWithoutStudyStages {
                    legacy_format: true,
                },
                "semantic.5a.47",
                "post_study_stages.json is declared but the study has no study stages to anchor the post-study calendar against.",
            ),
            (
                D::CalendarWithoutStudyStages {
                    legacy_format: false,
                },
                "semantic.5a.47",
                "stages.json declares a post-study calendar but the study has no study stages to anchor the post-study calendar against.",
            ),
            (
                D::StagesNotContiguous {
                    start_date: date(2024, 2, 1),
                    end_date: date(2024, 2, 15),
                    next_start_date: date(2024, 3, 1),
                },
                "semantic.5a.47",
                "post-study stages are not date-contiguous: the stage starting 2024-02-01 ends 2024-02-15 but the next stage starts 2024-03-01; each stage must end exactly where the next begins.",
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
