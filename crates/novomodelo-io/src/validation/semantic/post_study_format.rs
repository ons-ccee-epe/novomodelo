//! Layer 5a — format rules for `post_study_stages.json`.

use novomodelo_core::{Hydro, WaterBucketStages, deepest_uncovered_travel_time_arc, hydro_label};

use super::super::{
    ValidationContext, rules,
    schema::{BoundaryFormat, ParsedData},
};
use super::post_study_calendar::build_post_study_calendar;
use crate::legacy::post_study_stages::PostStudyFormat;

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
            ctx.emit(
                &rules::POST_STUDY_FILE_MISSING,
                "post_study_stages.json",
                None::<String>,
                "the case declares a travel-time arc without a water calendar, so the thermal \
                 calendar is padded to cover the travel time; this fallback is deprecated and \
                 'boundary_conditions.json' refuses it: when converting the case, declare \
                 `post_study_water_stages` in 'stages.json' (the thermal calendar extended with \
                 copies of its last stage gives the same results)",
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
            ctx.emit(
                &rules::POST_STUDY_THERMAL_PAIR_INCOMPLETE,
                "post_study_stages.json",
                Some(missing),
                format!(
                    "post_study_stages.json declares `{present}` without `{missing}`; \
                     `thermal_stages` and `thermal_bounds` must be declared together (an empty \
                     list counts as declared)."
                ),
            );
        }
        _ => {}
    }

    if matches!(data.boundary_format, BoundaryFormat::Legacy(_))
        && (data.stages.post_study.thermal.is_some() || data.stages.post_study.water.is_some())
    {
        ctx.emit(
            &rules::POST_STUDY_CALENDARS_WITH_LEGACY_FILES,
            BoundaryFormat::Current.post_study_calendar_file(),
            None::<String>,
            "stages.json declares a post_study_* list, but the case reads its boundary data from \
             the deprecated initial_conditions.json file set, which ignores it; move the \
             boundary data to boundary_conditions.json or remove the list.",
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
        ctx.emit(
            &rules::POST_STUDY_THERMAL_CALENDAR_UNUSED,
            file,
            Some(thermal_key),
            format!(
                "{file} declares `{thermal_key}` but no thermal is anticipated; the key has no \
                 effect without an anticipated thermal."
            ),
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
            ctx.emit(
                &rules::POST_STUDY_WATER_CALENDAR_MISSING,
                file,
                Some(water_key),
                format!(
                    "{file} omits `{water_key}` but {} declares a travel-time arc; declare a \
                     water calendar covering its travel_time_hours.",
                    hydro.label()
                ),
            );
        }
        return;
    }

    if !data.hydros.iter().any(Hydro::declares_travel_time_arc) {
        ctx.emit(
            &rules::POST_STUDY_WATER_CALENDAR_UNUSED,
            file,
            Some(water_key),
            format!(
                "{file} declares `{water_key}` but no hydro declares a travel-time arc; the key \
                 has no effect without a travel-time arc."
            ),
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
        ctx.emit(
            &rules::POST_STUDY_WATER_CALENDAR_SHORT,
            file,
            Some(water_key),
            format!(
                "`{water_key}` covers {} h but {} declares a travel-time arc of {} h; \
                 extend the water calendar to at least {} h.",
                arc.declared_hours,
                hydro_label(&data.hydros, arc.hydro_id),
                arc.travel_time_hours,
                arc.travel_time_hours
            ),
        );
    }
}
