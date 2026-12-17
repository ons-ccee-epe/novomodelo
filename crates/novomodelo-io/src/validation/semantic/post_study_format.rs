//! Layer 5a — format rules for `post_study_stages.json`.

use std::fmt;

#[cfg(any(test, feature = "test-support"))]
use novomodelo_core::EntityId;
use novomodelo_core::{
    EntityLabel, Hydro, WaterBucketStages, deepest_uncovered_travel_time_arc, hydro_label,
};

use super::super::{
    ValidationContext,
    rules::{self, ValidationRule},
    schema::{BoundaryFormat, ParsedData},
};
use super::post_study_calendar::build_post_study_calendar;
use crate::legacy::post_study_stages::PostStudyFormat;

// ── PostStudyFormatDiagnostic ─────────────────────────────────────────────────

/// A finding of the post-study format checks; the variants carry the values its message is
/// built from, and the `Display` text is the English rendering. A `file` field names the
/// file declaring the calendar and a `key` field the calendar key the user wrote.
#[derive(Debug, Clone, PartialEq)]
pub enum PostStudyFormatDiagnostic {
    /// The case declares a travel-time arc but no water calendar.
    TravelTimeArcWithoutWaterCalendar,
    /// A `post_study_stages.json` declares only one of `thermal_stages` and `thermal_bounds`.
    ThermalPairIncomplete {
        /// The declared key of the pair.
        present: String,
        /// The omitted key of the pair.
        missing: String,
    },
    /// `stages.json` declares a `post_study_*` list beside the legacy boundary file set.
    CalendarsWithLegacyFileSet,
    /// A thermal calendar is declared but no thermal is anticipated.
    ThermalCalendarUnused {
        /// File declaring the calendar.
        file: String,
        /// The thermal calendar key.
        key: String,
    },
    /// A travel-time arc is declared but the water calendar is omitted.
    WaterCalendarMissing {
        /// File that omits the calendar.
        file: String,
        /// The water calendar key.
        key: String,
        /// Lowest-id hydro declaring a travel-time arc.
        hydro: EntityLabel,
    },
    /// A water calendar is declared but no hydro declares a travel-time arc.
    WaterCalendarUnused {
        /// File declaring the calendar.
        file: String,
        /// The water calendar key.
        key: String,
    },
    /// The water calendar is shorter than the deepest travel-time arc.
    WaterCalendarShort {
        /// The water calendar key.
        key: String,
        /// Total hours of the water calendar.
        declared_hours: f64,
        /// Hydro declaring the arc.
        hydro: EntityLabel,
        /// The arc's `travel_time_hours`.
        travel_time_hours: f64,
    },
}

impl PostStudyFormatDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::TravelTimeArcWithoutWaterCalendar => &rules::POST_STUDY_FILE_MISSING,
            Self::ThermalPairIncomplete { .. } => &rules::POST_STUDY_THERMAL_PAIR_INCOMPLETE,
            Self::CalendarsWithLegacyFileSet => &rules::POST_STUDY_CALENDARS_WITH_LEGACY_FILES,
            Self::ThermalCalendarUnused { .. } => &rules::POST_STUDY_THERMAL_CALENDAR_UNUSED,
            Self::WaterCalendarMissing { .. } => &rules::POST_STUDY_WATER_CALENDAR_MISSING,
            Self::WaterCalendarUnused { .. } => &rules::POST_STUDY_WATER_CALENDAR_UNUSED,
            Self::WaterCalendarShort { .. } => &rules::POST_STUDY_WATER_CALENDAR_SHORT,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "TravelTimeArcWithoutWaterCalendar",
                Self::TravelTimeArcWithoutWaterCalendar,
            ),
            (
                "ThermalPairIncomplete",
                Self::ThermalPairIncomplete {
                    present: "thermal_stages".to_owned(),
                    missing: "thermal_bounds".to_owned(),
                },
            ),
            (
                "CalendarsWithLegacyFileSet",
                Self::CalendarsWithLegacyFileSet,
            ),
            (
                "ThermalCalendarUnused",
                Self::ThermalCalendarUnused {
                    file: "stages.json".to_owned(),
                    key: "post_study_thermal_stages".to_owned(),
                },
            ),
            (
                "WaterCalendarMissing",
                Self::WaterCalendarMissing {
                    file: "stages.json".to_owned(),
                    key: "post_study_water_stages".to_owned(),
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                },
            ),
            (
                "WaterCalendarUnused",
                Self::WaterCalendarUnused {
                    file: "stages.json".to_owned(),
                    key: "post_study_water_stages".to_owned(),
                },
            ),
            (
                "WaterCalendarShort",
                Self::WaterCalendarShort {
                    key: "post_study_water_stages".to_owned(),
                    declared_hours: 48.0,
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    travel_time_hours: 72.5,
                },
            ),
        ]
    }
}

impl fmt::Display for PostStudyFormatDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TravelTimeArcWithoutWaterCalendar => f.write_str(
                "the case declares a travel-time arc without a water calendar, so the thermal \
                 calendar is padded to cover the travel time; this fallback is deprecated and \
                 'boundary_conditions.json' refuses it: when converting the case, declare \
                 `post_study_water_stages` in 'stages.json' (the thermal calendar extended with \
                 copies of its last stage gives the same results)",
            ),
            Self::ThermalPairIncomplete { present, missing } => write!(
                f,
                "post_study_stages.json declares `{present}` without `{missing}`; \
                 `thermal_stages` and `thermal_bounds` must be declared together (an empty \
                 list counts as declared)."
            ),
            Self::CalendarsWithLegacyFileSet => f.write_str(
                "stages.json declares a post_study_* list, but the case reads its boundary data from \
                 the deprecated initial_conditions.json file set, which ignores it; move the \
                 boundary data to boundary_conditions.json or remove the list.",
            ),
            Self::ThermalCalendarUnused { file, key } => write!(
                f,
                "{file} declares `{key}` but no thermal is anticipated; the key has no \
                 effect without an anticipated thermal."
            ),
            Self::WaterCalendarMissing { file, key, hydro } => write!(
                f,
                "{file} omits `{key}` but {hydro} declares a travel-time arc; declare a \
                 water calendar covering its travel_time_hours."
            ),
            Self::WaterCalendarUnused { file, key } => write!(
                f,
                "{file} declares `{key}` but no hydro declares a travel-time arc; the key \
                 has no effect without a travel-time arc."
            ),
            Self::WaterCalendarShort {
                key,
                declared_hours,
                hydro,
                travel_time_hours,
            } => write!(
                f,
                "`{key}` covers {declared_hours} h but {hydro} declares a travel-time arc of {travel_time_hours} h; \
                 extend the water calendar to at least {travel_time_hours} h."
            ),
        }
    }
}

/// [`rules::POST_STUDY_FILE_MISSING`]: a deck with a travel-time arc and no file.
/// [`rules::POST_STUDY_THERMAL_PAIR_INCOMPLETE`]: a file declaring only one of
/// `thermal_stages` and `thermal_bounds`. [`rules::POST_STUDY_WATER_CALENDAR_MISSING`] and
/// [`rules::POST_STUDY_WATER_CALENDAR_SHORT`]: a file, or `stages.json` in the current
/// boundary format, that omits the water calendar, or declares one too short, on a deck
/// with a travel-time arc. [`rules::POST_STUDY_WATER_CALENDAR_UNUSED`] and
/// [`rules::POST_STUDY_THERMAL_CALENDAR_UNUSED`]: a water calendar on a deck with no
/// travel-time arc, or a thermal calendar on a deck with no anticipated thermal.
/// [`rules::POST_STUDY_CALENDARS_WITH_LEGACY_FILES`]: a `post_study_*` list in
/// `stages.json` beside the deprecated `initial_conditions.json` file set, which ignores it.
pub(super) fn check_post_study_format(data: &ParsedData, ctx: &mut ValidationContext) {
    match data.boundary_format {
        BoundaryFormat::Legacy(PostStudyFormat::Absent)
            if data.hydros.iter().any(Hydro::declares_travel_time_arc) =>
        {
            ctx.record(
                "post_study_stages.json",
                None::<String>,
                PostStudyFormatDiagnostic::TravelTimeArcWithoutWaterCalendar,
            );
        }
        BoundaryFormat::Legacy(PostStudyFormat::Present {
            thermal_stages,
            thermal_bounds,
            ..
        }) if thermal_stages != thermal_bounds => {
            let (present, missing) = if thermal_stages {
                ("thermal_stages", "thermal_bounds")
            } else {
                ("thermal_bounds", "thermal_stages")
            };
            ctx.record(
                "post_study_stages.json",
                Some(missing),
                PostStudyFormatDiagnostic::ThermalPairIncomplete {
                    present: present.to_owned(),
                    missing: missing.to_owned(),
                },
            );
        }
        _ => {}
    }

    if matches!(data.boundary_format, BoundaryFormat::Legacy(_))
        && (data.stages.post_study.thermal.is_some() || data.stages.post_study.water.is_some())
    {
        ctx.record(
            BoundaryFormat::Current.post_study_calendar_file(),
            None::<String>,
            PostStudyFormatDiagnostic::CalendarsWithLegacyFileSet,
        );
    }

    let (format, declared_thermal, declared_water) = match data.boundary_format {
        format @ BoundaryFormat::Legacy(PostStudyFormat::Present {
            thermal_stages,
            water_bucket_stages,
            ..
        }) => (format, thermal_stages, water_bucket_stages),
        format @ BoundaryFormat::Current => (
            format,
            data.stages.post_study.thermal.is_some(),
            data.stages.post_study.water.is_some(),
        ),
        _ => return,
    };

    check_water_calendar(data, format, declared_water, ctx);
    if declared_thermal
        && !data
            .thermals
            .iter()
            .any(|thermal| thermal.anticipated_config.is_some())
    {
        let file = format.post_study_calendar_file();
        let thermal_key = format.thermal_calendar_key();
        ctx.record(
            file,
            Some(thermal_key),
            PostStudyFormatDiagnostic::ThermalCalendarUnused {
                file: file.to_owned(),
                key: thermal_key.to_owned(),
            },
        );
    }
}

fn check_water_calendar(
    data: &ParsedData,
    format: BoundaryFormat,
    declared: bool,
    ctx: &mut ValidationContext,
) {
    let file = format.post_study_calendar_file();
    let water_key = format.water_calendar_key();
    if !declared {
        if let Some(hydro) = data
            .hydros
            .iter()
            .filter(|hydro| hydro.declares_travel_time_arc())
            .min_by_key(|hydro| hydro.id)
        {
            ctx.record(
                file,
                Some(water_key),
                PostStudyFormatDiagnostic::WaterCalendarMissing {
                    file: file.to_owned(),
                    key: water_key.to_owned(),
                    hydro: hydro.label(),
                },
            );
        }
        return;
    }

    if !data.hydros.iter().any(Hydro::declares_travel_time_arc) {
        ctx.record(
            file,
            Some(water_key),
            PostStudyFormatDiagnostic::WaterCalendarUnused {
                file: file.to_owned(),
                key: water_key.to_owned(),
            },
        );
    }

    let Some(WaterBucketStages::Declared(water_stages)) = data
        .post_study_stages
        .as_ref()
        .map(|stages| &stages.water_bucket_stages)
    else {
        return;
    };

    let study_end = data
        .stages
        .stages
        .iter()
        .rfind(|stage| stage.id >= 0)
        .map(|stage| stage.end_date);
    build_post_study_calendar(water_stages, format, water_key, study_end, ctx);

    if let Some(arc) = deepest_uncovered_travel_time_arc(&data.hydros, water_stages) {
        ctx.record(
            file,
            Some(water_key),
            PostStudyFormatDiagnostic::WaterCalendarShort {
                key: water_key.to_owned(),
                declared_hours: arc.declared_hours,
                hydro: hydro_label(&data.hydros, arc.hydro_id),
                travel_time_hours: arc.travel_time_hours,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::{EntityId, EntityLabel};

    #[test]
    fn post_study_format_display_matches_the_pre_migration_text() {
        use super::PostStudyFormatDiagnostic as D;

        let table: Vec<(D, &str, &str)> = vec![
            (
                D::TravelTimeArcWithoutWaterCalendar,
                "semantic.5a.59",
                "the case declares a travel-time arc without a water calendar, so the thermal calendar is padded to cover the travel time; this fallback is deprecated and 'boundary_conditions.json' refuses it: when converting the case, declare `post_study_water_stages` in 'stages.json' (the thermal calendar extended with copies of its last stage gives the same results)",
            ),
            (
                D::ThermalPairIncomplete {
                    present: "thermal_stages".to_owned(),
                    missing: "thermal_bounds".to_owned(),
                },
                "semantic.5a.63",
                "post_study_stages.json declares `thermal_stages` without `thermal_bounds`; `thermal_stages` and `thermal_bounds` must be declared together (an empty list counts as declared).",
            ),
            (
                D::ThermalPairIncomplete {
                    present: "thermal_bounds".to_owned(),
                    missing: "thermal_stages".to_owned(),
                },
                "semantic.5a.63",
                "post_study_stages.json declares `thermal_bounds` without `thermal_stages`; `thermal_stages` and `thermal_bounds` must be declared together (an empty list counts as declared).",
            ),
            (
                D::CalendarsWithLegacyFileSet,
                "semantic.5a.71",
                "stages.json declares a post_study_* list, but the case reads its boundary data from the deprecated initial_conditions.json file set, which ignores it; move the boundary data to boundary_conditions.json or remove the list.",
            ),
            (
                D::ThermalCalendarUnused {
                    file: "stages.json".to_owned(),
                    key: "post_study_thermal_stages".to_owned(),
                },
                "semantic.5a.65",
                "stages.json declares `post_study_thermal_stages` but no thermal is anticipated; the key has no effect without an anticipated thermal.",
            ),
            (
                D::WaterCalendarMissing {
                    file: "stages.json".to_owned(),
                    key: "post_study_water_stages".to_owned(),
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                },
                "semantic.5a.61",
                "stages.json omits `post_study_water_stages` but Hydro \"LAJES\" (id=3) declares a travel-time arc; declare a water calendar covering its travel_time_hours.",
            ),
            (
                D::WaterCalendarUnused {
                    file: "stages.json".to_owned(),
                    key: "post_study_water_stages".to_owned(),
                },
                "semantic.5a.64",
                "stages.json declares `post_study_water_stages` but no hydro declares a travel-time arc; the key has no effect without a travel-time arc.",
            ),
            (
                D::WaterCalendarShort {
                    key: "post_study_water_stages".to_owned(),
                    declared_hours: 48.0,
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    travel_time_hours: 72.5,
                },
                "semantic.5a.62",
                "`post_study_water_stages` covers 48 h but Hydro \"LAJES\" (id=3) declares a travel-time arc of 72.5 h; extend the water calendar to at least 72.5 h.",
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
