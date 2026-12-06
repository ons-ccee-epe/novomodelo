//! One-hydro PAR(2) decks on the d28 base for the lag-calendar tests: a [`CalendarFixture`] names
//! the season cycle, the pre-study and study stages, and the observations; [`write_calendar_deck`]
//! writes the deck, and [`write_source_checkpoint`] writes one of its pools as a boundary source.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;

use chrono::NaiveDate;

use novomodelo_core::test_support::quarterly_season_map;
use novomodelo_io::test_support::{piece_defaults, stage_cuts_payload_defaults};
use novomodelo_io::{
    EntitySlot, GraphManifest, ManifestNode, PolicyCutRecord, ProducerBlock, StageCutsPayload,
    StateFamily, encode_slot_date, write_policy_checkpoint,
};
use novomodelo_sddp::BoundaryStateRequirements;
use novomodelo_sddp::policy::orchestration::build_season_manifest;
use novomodelo_sddp::policy_export::build_stage_entity_manifest;
use novomodelo_sddp::test_support::{checkpoint_metadata, producer_block};

use crate::common::parquet_fixtures::write_seasonal_stats;
use crate::common::{copy_toy_case, edit_json, fresh_system_and_setup_with_boundary};

pub(crate) const D28_DECK: &str = "../../examples/deterministic/d28-decomp-weekly-monthly";
pub(crate) const D30_DECK: &str =
    "../../examples/deterministic/d30-multi-resolution-monthly-quarterly";

pub(crate) const SIMULATED_SCENARIOS: u32 = 6;
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Stages and observations are `(start, end, season_id)` and `(start, end, value_m3s)` rows;
/// pre-study stages take the ids `-n..=-1` in order, study stages `0..`. `trailing_month` is a
/// further study stage after `stages`.
pub(crate) struct CalendarFixture {
    pub(crate) name: &'static str,
    pub(crate) season_definitions: fn() -> serde_json::Value,
    pub(crate) pre_study: &'static [(&'static str, &'static str, usize)],
    pub(crate) stages: &'static [(&'static str, &'static str, usize)],
    pub(crate) observations: &'static [(&'static str, &'static str, f64)],
    pub(crate) trailing_month: Option<(&'static str, &'static str, usize)>,
}

impl CalendarFixture {
    pub(crate) fn study_stages(&self) -> Vec<(&'static str, &'static str, usize)> {
        self.stages
            .iter()
            .copied()
            .chain(self.trailing_month)
            .collect()
    }
}

fn monthly_season_definitions() -> serde_json::Value {
    let seasons: Vec<serde_json::Value> = MONTHS
        .iter()
        .enumerate()
        .map(|(id, label)| serde_json::json!({"id": id, "month_start": id + 1, "label": label}))
        .collect();
    serde_json::json!({"cycle_type": "monthly", "seasons": seasons})
}

fn weekly_season_definitions() -> serde_json::Value {
    let seasons: Vec<serde_json::Value> = (0..52)
        .map(|id| serde_json::json!({"id": id, "month_start": 1, "label": format!("W{}", id + 1)}))
        .collect();
    serde_json::json!({"cycle_type": "weekly", "seasons": seasons})
}

fn quarterly_season_definitions() -> serde_json::Value {
    let seasons: Vec<serde_json::Value> = quarterly_season_map()
        .seasons
        .iter()
        .map(|s| {
            serde_json::json!({
                "id": s.id,
                "month_start": s.month_start,
                "day_start": s.day_start,
                "month_end": s.month_end,
                "day_end": s.day_end,
                "label": s.label,
            })
        })
        .collect();
    serde_json::json!({"cycle_type": "custom", "seasons": seasons})
}

const RV_PRE_STUDY: &[(&str, &str, usize)] = &[
    ("2024-09-01", "2024-10-01", 8),
    ("2024-10-01", "2024-11-01", 9),
];
const RV_OBSERVATIONS: &[(&str, &str, f64)] = &[
    ("2024-09-01", "2024-10-01", 80.0),
    ("2024-10-01", "2024-11-01", 90.0),
];

/// The terminal stage is the partial December after a week that straddles the turn of the month.
pub(crate) const RV0: CalendarFixture = CalendarFixture {
    name: "rv0",
    season_definitions: monthly_season_definitions,
    pre_study: RV_PRE_STUDY,
    stages: &[
        ("2024-11-01", "2024-11-08", 10),
        ("2024-11-08", "2024-11-15", 10),
        ("2024-11-15", "2024-11-22", 10),
        ("2024-11-22", "2024-11-29", 10),
        ("2024-11-29", "2024-12-06", 10),
        ("2024-12-06", "2025-01-01", 11),
    ],
    observations: RV_OBSERVATIONS,
    trailing_month: None,
};

/// [`RV0`] entering the study one week later, with the week before it observed.
pub(crate) const RV1: CalendarFixture = CalendarFixture {
    name: "rv1",
    season_definitions: monthly_season_definitions,
    pre_study: RV_PRE_STUDY,
    stages: &[
        ("2024-11-08", "2024-11-15", 10),
        ("2024-11-15", "2024-11-22", 10),
        ("2024-11-22", "2024-11-29", 10),
        ("2024-11-29", "2024-12-06", 10),
        ("2024-12-06", "2025-01-01", 11),
    ],
    observations: &[
        ("2024-09-01", "2024-10-01", 80.0),
        ("2024-10-01", "2024-11-01", 90.0),
        ("2024-11-01", "2024-11-08", 120.0),
    ],
    trailing_month: None,
};

const C_PRE_STUDY: &[(&str, &str, usize)] = &[
    ("2025-01-01", "2025-02-01", 0),
    ("2025-02-01", "2025-03-01", 1),
];
const C_OBSERVATIONS: &[(&str, &str, f64)] = &[
    ("2025-01-01", "2025-02-01", 95.0),
    ("2025-02-01", "2025-03-01", 85.0),
];

/// derived: weeks plus a full month. The March weeks end on 1 April, where the month stage starts.
pub(crate) const C3: CalendarFixture = CalendarFixture {
    name: "c3",
    season_definitions: monthly_season_definitions,
    pre_study: C_PRE_STUDY,
    stages: &[
        ("2025-03-01", "2025-03-08", 2),
        ("2025-03-08", "2025-03-15", 2),
        ("2025-03-15", "2025-03-22", 2),
        ("2025-03-22", "2025-03-29", 2),
        ("2025-03-29", "2025-04-01", 2),
        ("2025-04-01", "2025-05-01", 3),
    ],
    observations: C_OBSERVATIONS,
    trailing_month: None,
};

/// derived: weeks only, ending on day 1. The five March weeks of [`C3`] with the study boundary
/// on 1 April.
pub(crate) const C6: CalendarFixture = CalendarFixture {
    name: "c6",
    season_definitions: monthly_season_definitions,
    pre_study: C_PRE_STUDY,
    stages: &[
        ("2025-03-01", "2025-03-08", 2),
        ("2025-03-08", "2025-03-15", 2),
        ("2025-03-15", "2025-03-22", 2),
        ("2025-03-22", "2025-03-29", 2),
        ("2025-03-29", "2025-04-01", 2),
    ],
    observations: C_OBSERVATIONS,
    trailing_month: None,
};

/// [`RV0`] and January 2025. No partial period follows the calendar, so the extra stage's incoming
/// lags are its terminal lag state.
pub(crate) const RV0_EXTRA: CalendarFixture = CalendarFixture {
    name: "rv0_extra",
    trailing_month: Some(("2025-01-01", "2025-02-01", 0)),
    ..RV0
};

/// [`RV1`] and January 2025.
pub(crate) const RV1_EXTRA: CalendarFixture = CalendarFixture {
    name: "rv1_extra",
    trailing_month: Some(("2025-01-01", "2025-02-01", 0)),
    ..RV1
};

/// [`C3`] and May 2025.
pub(crate) const C3_EXTRA: CalendarFixture = CalendarFixture {
    name: "c3_extra",
    trailing_month: Some(("2025-05-01", "2025-06-01", 4)),
    ..C3
};

/// [`C6`] and April 2025.
pub(crate) const C6_EXTRA: CalendarFixture = CalendarFixture {
    name: "c6_extra",
    trailing_month: Some(("2025-04-01", "2025-05-01", 3)),
    ..C6
};

pub(crate) const CASE_B: CalendarFixture = CalendarFixture {
    name: "case_b",
    season_definitions: monthly_season_definitions,
    pre_study: &[
        ("2023-12-01", "2024-01-01", 11),
        ("2024-01-01", "2024-02-01", 0),
    ],
    stages: &[
        ("2024-02-01", "2024-02-08", 1),
        ("2024-02-08", "2024-02-15", 1),
        ("2024-02-15", "2024-02-22", 1),
        ("2024-02-22", "2024-03-01", 1),
        ("2024-03-01", "2024-04-01", 2),
    ],
    observations: &[
        ("2023-12-01", "2024-01-01", 90.0),
        ("2024-01-01", "2024-02-01", 95.0),
    ],
    trailing_month: None,
};

/// derived: ISO week 53 of 2020 (28 December) folds into season 51, so weeks 52 and 53 are one
/// period; PAR(2) seeds two pre-study weeks, hence the second observation.
pub(crate) const WEEKLY_53: CalendarFixture = CalendarFixture {
    name: "weekly_53",
    season_definitions: weekly_season_definitions,
    pre_study: &[("2020-12-07", "2020-12-14", 49)],
    stages: &[
        ("2020-12-14", "2020-12-21", 50),
        ("2020-12-21", "2020-12-28", 51),
        ("2020-12-28", "2021-01-04", 51),
        ("2021-01-04", "2021-01-11", 0),
    ],
    observations: &[
        ("2020-11-30", "2020-12-07", 65.0),
        ("2020-12-07", "2020-12-14", 70.0),
    ],
    trailing_month: None,
};

/// derived: PAR(2) seeds two pre-study quarters, Q4 and Q3 of 2030.
pub(crate) const CUSTOM_QUARTERLY: CalendarFixture = CalendarFixture {
    name: "custom_quarterly",
    season_definitions: quarterly_season_definitions,
    pre_study: &[("2030-10-01", "2031-01-01", 3)],
    stages: &[
        ("2031-01-01", "2031-04-01", 0),
        ("2031-04-01", "2031-07-01", 1),
        ("2031-07-01", "2031-10-01", 2),
        ("2031-10-01", "2032-01-01", 3),
    ],
    observations: &[
        ("2030-07-01", "2030-10-01", 70.0),
        ("2030-10-01", "2031-01-01", 75.0),
    ],
    trailing_month: None,
};

/// derived: [`RV0`]'s dates on the weekly cycle, each id `SeasonMap::season_for_date` of the stage
/// start, which is its ISO week less one.
pub(crate) const RV0_WEEKLY_CYCLE: CalendarFixture = CalendarFixture {
    name: "rv0_weekly_cycle",
    season_definitions: weekly_season_definitions,
    pre_study: &[
        ("2024-09-01", "2024-10-01", 34),
        ("2024-10-01", "2024-11-01", 39),
    ],
    stages: &[
        ("2024-11-01", "2024-11-08", 43),
        ("2024-11-08", "2024-11-15", 44),
        ("2024-11-15", "2024-11-22", 45),
        ("2024-11-22", "2024-11-29", 46),
        ("2024-11-29", "2024-12-06", 47),
        ("2024-12-06", "2025-01-01", 48),
    ],
    observations: RV_OBSERVATIONS,
    trailing_month: None,
};

/// Q3 and Q4 2024 on the custom quarterly cycle, after Q1 and Q2 2024.
pub(crate) const QUARTERLY_STAGES: CalendarFixture = CalendarFixture {
    name: "quarterly_stages",
    season_definitions: quarterly_season_definitions,
    pre_study: &[
        ("2024-01-01", "2024-04-01", 0),
        ("2024-04-01", "2024-07-01", 1),
    ],
    stages: &[
        ("2024-07-01", "2024-10-01", 2),
        ("2024-10-01", "2025-01-01", 3),
    ],
    observations: &[
        ("2024-01-01", "2024-04-01", 70.0),
        ("2024-04-01", "2024-07-01", 75.0),
    ],
    trailing_month: None,
};

/// derived: [`RV0`] one month earlier, each season id the month of its stage start: weeks from 1
/// October, the week of 29 October straddling the turn of the month, and the partial November
/// after it.
pub(crate) const RV0_ONE_MONTH_EARLY: CalendarFixture = CalendarFixture {
    name: "rv0_one_month_early",
    season_definitions: monthly_season_definitions,
    pre_study: &[
        ("2024-08-01", "2024-09-01", 7),
        ("2024-09-01", "2024-10-01", 8),
    ],
    stages: &[
        ("2024-10-01", "2024-10-08", 9),
        ("2024-10-08", "2024-10-15", 9),
        ("2024-10-15", "2024-10-22", 9),
        ("2024-10-22", "2024-10-29", 9),
        ("2024-10-29", "2024-11-05", 9),
        ("2024-11-05", "2024-12-01", 10),
    ],
    observations: &[
        ("2024-08-01", "2024-09-01", 80.0),
        ("2024-09-01", "2024-10-01", 90.0),
    ],
    trailing_month: None,
};

/// A monthly source for [`RV0`]: its December 2024 pool is priced at the boundary where the
/// destination ends.
pub(crate) const SOURCE_FOR_RV0: CalendarFixture = CalendarFixture {
    name: "source_for_rv0",
    season_definitions: monthly_season_definitions,
    pre_study: &[
        ("2024-08-01", "2024-09-01", 7),
        ("2024-09-01", "2024-10-01", 8),
    ],
    stages: &[
        ("2024-10-01", "2024-11-01", 9),
        ("2024-11-01", "2024-12-01", 10),
        ("2024-12-01", "2025-01-01", 11),
        ("2025-01-01", "2025-02-01", 0),
    ],
    observations: &[
        ("2024-08-01", "2024-09-01", 70.0),
        ("2024-09-01", "2024-10-01", 80.0),
    ],
    trailing_month: None,
};

/// A monthly PAR(2) source for [`CASE_B`]: its March 2024 pool is priced at the boundary where the
/// destination ends.
pub(crate) const SOURCE_FOR_CASE_B: CalendarFixture = CalendarFixture {
    name: "source_for_case_b",
    season_definitions: monthly_season_definitions,
    pre_study: &[
        ("2023-11-01", "2023-12-01", 10),
        ("2023-12-01", "2024-01-01", 11),
    ],
    stages: &[
        ("2024-01-01", "2024-02-01", 0),
        ("2024-02-01", "2024-03-01", 1),
        ("2024-03-01", "2024-04-01", 2),
        ("2024-04-01", "2024-05-01", 3),
    ],
    observations: &[
        ("2023-11-01", "2023-12-01", 85.0),
        ("2023-12-01", "2024-01-01", 90.0),
    ],
    trailing_month: None,
};

const RV0_EXTERNAL_WEEKS_M3S: [f64; 5] = [45.0, 55.0, 60.0, 50.0, 65.0];
const RV0_EXTERNAL_DECEMBER_M3S: [f64; 3] = [20.0, 130.0, 160.0];

const SOURCE_INTERCEPT: f64 = 10_000.0;
const SOURCE_LAG_SLOPES: [f64; 3] = [-3.0, -1.0, -0.5];

fn int32(values: impl IntoIterator<Item = i32>) -> Arc<Int32Array> {
    Arc::new(Int32Array::from(values.into_iter().collect::<Vec<_>>()))
}

fn float64(values: impl IntoIterator<Item = f64>) -> Arc<Float64Array> {
    Arc::new(Float64Array::from(values.into_iter().collect::<Vec<_>>()))
}

fn write_parquet(dest: &Path, fields: Vec<Field>, columns: Vec<arrow::array::ArrayRef>) {
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("valid RecordBatch");
    let file = std::fs::File::create(dest).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("ArrowWriter");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");
}

fn write_ar_coefficients(dest: &Path, stage_ids: &[i32]) {
    let rows: Vec<(i32, i32, f64)> = stage_ids
        .iter()
        .flat_map(|&s| [(s, 1, 0.5), (s, 2, 0.2)])
        .collect();
    write_parquet(
        dest,
        vec![
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("lag", DataType::Int32, false),
            Field::new("coefficient", DataType::Float64, false),
        ],
        vec![
            int32(rows.iter().map(|_| 0)),
            int32(rows.iter().map(|r| r.0)),
            int32(rows.iter().map(|r| r.1)),
            float64(rows.iter().map(|r| r.2)),
        ],
    );
}

fn days_between(start: &str, end: &str) -> i64 {
    (NaiveDate::parse_from_str(end, "%Y-%m-%d").unwrap()
        - NaiveDate::parse_from_str(start, "%Y-%m-%d").unwrap())
    .num_days()
}

/// The d28 system with the fixture's calendar: the study's own PAR(2), `ψ = (0.5, 0.2)` in every
/// season, with the lags in the state.
pub(crate) fn write_calendar_deck(fixture: &CalendarFixture, dir: &Path) {
    write_deck(fixture, dir, None::<fn(&Path)>);
}

/// [`write_calendar_deck`] with PAR order 0 and no lags in the state: the inflow is the external
/// scenarios `write_scenarios` writes to the path it is given.
pub(crate) fn write_calendar_deck_external(
    fixture: &CalendarFixture,
    dir: &Path,
    write_scenarios: impl FnOnce(&Path),
) {
    write_deck(fixture, dir, Some(write_scenarios));
}

/// External inflow of [`RV0`]: one value per week, three for the partial December.
pub(crate) fn write_rv0_external_scenarios(dest: &Path) {
    let december_stage = RV0.stages.len() - 1;
    let mut rows: Vec<(i32, i32, f64)> = RV0_EXTERNAL_WEEKS_M3S
        .iter()
        .enumerate()
        .map(|(t, &q)| (i32::try_from(t).unwrap(), 0, q))
        .collect();
    rows.extend(RV0_EXTERNAL_DECEMBER_M3S.iter().enumerate().map(|(s, &q)| {
        (
            i32::try_from(december_stage).unwrap(),
            i32::try_from(s).unwrap(),
            q,
        )
    }));
    write_parquet(
        dest,
        vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("value_m3s", DataType::Float64, false),
        ],
        vec![
            int32(rows.iter().map(|r| r.0)),
            int32(rows.iter().map(|r| r.1)),
            int32(rows.iter().map(|_| 0)),
            float64(rows.iter().map(|r| r.2)),
        ],
    );
}

fn write_deck(
    fixture: &CalendarFixture,
    dir: &Path,
    external_scenarios: Option<impl FnOnce(&Path)>,
) {
    copy_toy_case(&Path::new(env!("CARGO_MANIFEST_DIR")).join(D28_DECK), dir);
    let own_lags = external_scenarios.is_none();

    let study = fixture.study_stages();
    let stages: Vec<serde_json::Value> = study
        .iter()
        .enumerate()
        .map(|(id, &(start, end, season))| {
            serde_json::json!({
                "id": id,
                "start_date": start,
                "end_date": end,
                "season_id": season,
                "blocks": [{
                    "id": 0,
                    "name": "SINGLE",
                    "hours": (days_between(start, end) * 24) as f64,
                }],
                "state_variables": {"storage": true, "inflow_lags": own_lags},
                "num_openings": 1,
                "sampling_method": "saa",
            })
        })
        .collect();
    let pre_study_ids: Vec<i32> = (-i32::try_from(fixture.pre_study.len()).unwrap()..0).collect();
    let pre_study: Vec<serde_json::Value> = pre_study_ids
        .iter()
        .zip(fixture.pre_study)
        .map(|(&id, &(start, end, season))| {
            serde_json::json!({
                "id": id, "start_date": start, "end_date": end, "season_id": season
            })
        })
        .collect();
    edit_json(&dir.join("stages.json"), |deck| {
        deck["season_definitions"] = (fixture.season_definitions)();
        deck["stages"] = serde_json::Value::Array(stages);
        if own_lags {
            deck["pre_study_stages"] = serde_json::Value::Array(pre_study);
        }
    });
    edit_json(&dir.join("boundary_conditions.json"), |bc| {
        let hydro = bc["hydros"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|h| h["hydro_id"] == 0)
            .unwrap();
        hydro["recent_inflows"] = fixture
            .observations
            .iter()
            .map(|&(start, end, q)| {
                serde_json::json!({"start_date": start, "end_date": end, "value_m3s": q})
            })
            .collect();
    });
    edit_json(&dir.join("config.json"), |config| {
        config["training"]["stopping_rules"] =
            serde_json::json!([{"type": "iteration_limit", "limit": 2}]);
        config["simulation"]["selection"]["num_scenarios"] = SIMULATED_SCENARIOS.into();
        if own_lags {
            config["training"]["scenario_source"]
                .as_object_mut()
                .unwrap()
                .remove("inflow");
        }
    });

    let scenarios = dir.join("scenarios");
    let study_ids: Vec<i32> = (0..study.len())
        .map(|t| i32::try_from(t).unwrap())
        .collect();
    let stats_path = scenarios.join("inflow_seasonal_stats.parquet");
    let stats = |ids: &[i32]| -> Vec<(i32, i32, f64, f64)> {
        ids.iter().map(|&s| (0, s, 60.0, 15.0)).collect()
    };
    if let Some(write_scenarios) = external_scenarios {
        write_seasonal_stats(
            &stats_path,
            "hydro_id",
            "mean_m3s",
            "std_m3s",
            &stats(&study_ids),
        );
        write_scenarios(&scenarios.join("external_inflow_scenarios.parquet"));
    } else {
        std::fs::remove_file(scenarios.join("external_inflow_scenarios.parquet"))
            .expect("drop the external scenarios");
        let ids: Vec<i32> = pre_study_ids.into_iter().chain(study_ids).collect();
        write_seasonal_stats(&stats_path, "hydro_id", "mean_m3s", "std_m3s", &stats(&ids));
        write_ar_coefficients(&scenarios.join("inflow_ar_coefficients.parquet"), &ids);
    }
}

/// Writes pool `pool_stage_index` of `source`, priced at `priced`, as a one-cut boundary checkpoint
/// in `dir` through the production manifest and checkpoint writers, and returns its manifest. The
/// source study carries `depth` inflow lags; the cut holds [`SOURCE_INTERCEPT`] and the first
/// `depth` of [`SOURCE_LAG_SLOPES`] on lags `1..=depth`, `0.0` elsewhere.
pub(crate) fn write_source_checkpoint(
    source: &CalendarFixture,
    pool_stage_index: usize,
    dir: &Path,
    priced: NaiveDate,
    depth: u32,
) -> Vec<EntitySlot> {
    write_restamped_source_checkpoint(
        source,
        pool_stage_index,
        dir,
        priced,
        depth,
        <[EntitySlot]>::to_vec,
    )
}

/// [`write_source_checkpoint`] writing, and returning, `restamp` of the production manifest.
pub(crate) fn write_restamped_source_checkpoint(
    source: &CalendarFixture,
    pool_stage_index: usize,
    dir: &Path,
    priced: NaiveDate,
    depth: u32,
    restamp: impl FnOnce(&[EntitySlot]) -> Vec<EntitySlot>,
) -> Vec<EntitySlot> {
    let deck = tempfile::tempdir().expect("tempdir");
    write_calendar_deck(source, deck.path());
    let (system, setup) = fresh_system_and_setup_with_boundary(
        deck.path(),
        BoundaryStateRequirements::present(depth),
        |_| {},
    );

    let stage_id = system
        .stages()
        .iter()
        .filter(|stage| stage.id >= 0)
        .nth(pool_stage_index)
        .expect("a study stage")
        .id;
    let ctx = setup.training_ctx();
    let manifest = build_stage_entity_manifest(
        &system,
        ctx.state,
        &ctx.study_dims.anticipated_plants,
        &ctx.cut_state_layouts[pool_stage_index],
        stage_id,
    );
    assert_eq!(
        manifest.len(),
        setup.fcf.state_dimension,
        "{}: the pool's cut-state projection is the whole state",
        source.name
    );
    let manifest = restamp(&manifest);
    let coefficients: Vec<f64> = manifest
        .iter()
        .map(|slot| match slot.family() {
            Some(StateFamily::HydroInflowLag) => SOURCE_LAG_SLOPES[(slot.subindex - 1) as usize],
            _ => 0.0,
        })
        .collect();

    let cost_scale_factor = setup.inputs.stage_data.stage_templates.cost_scale_factor;
    let cuts = [PolicyCutRecord {
        slot_index: 0,
        iteration: 0,
        intercept: SOURCE_INTERCEPT,
        coefficients: &coefficients,
        is_active: true,
        ..piece_defaults()
    }];
    let payload = StageCutsPayload {
        stage_id: 0,
        state_dimension: u32::try_from(setup.fcf.state_dimension).expect("fits u32"),
        capacity: 1,
        cuts: &cuts,
        populated_count: 1,
        entity_manifest: &manifest,
        cost_scale_factor,
        node_id: 100,
        priced_state_date: encode_slot_date(priced),
        ..stage_cuts_payload_defaults()
    };
    let mut metadata = checkpoint_metadata(
        1,
        GraphManifest {
            n_pools: 1,
            nodes: vec![ManifestNode {
                id: 100,
                stage_id: 0,
                pool_id: 0,
            }],
            edges: vec![],
        },
        ProducerBlock {
            cost_scale_factor: Some(cost_scale_factor),
            ..producer_block()
        },
    );
    metadata.season_manifest = build_season_manifest(&system).to_season_manifest();
    write_policy_checkpoint(dir, &[payload], &[], &metadata, &[]).expect("write checkpoint");
    manifest
}
