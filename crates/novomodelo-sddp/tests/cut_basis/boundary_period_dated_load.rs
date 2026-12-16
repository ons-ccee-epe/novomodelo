//! A weekly destination loads a monthly source's boundary policy through `reconcile_boundary_policy`:
//! the source's lag slots are dated by the production manifest writer, the destination's by its own
//! terminal manifest, and every lag slot copies across with no date rewrite and no season-manifest
//! swap. A destination whose lags name another past, or another season cycle, is still refused.
//! Dating is value-neutral: an undated and a period-dated source load bit-identical cuts, and a lag
//! that reaches before the study is compared like any other.

use std::path::Path;

use chrono::NaiveDate;

use novomodelo_core::SeasonMap;
use novomodelo_core::test_support::{
    MonthlyLabels, monthly_season_map, quarterly_season_map, weekly_season_map,
};
use novomodelo_io::config::{BoundaryPolicy, BoundaryRowSet, RawSamplingScheme};
use novomodelo_io::{ENTITY_SLOT_DATE_SENTINEL, EntitySlot, StateFamily, load_case};
use novomodelo_sddp::{
    BoundaryReconciliation, ParOrderDifference, SddpError, reconcile_boundary_policy,
};

use crate::common::fresh_system_and_setup_with;
use crate::lag_calendar_fixtures::{
    CASE_B, CalendarFixture, QUARTERLY_STAGES, RV0, RV0_ONE_MONTH_EARLY, RV0_WEEKLY_CYCLE,
    SOURCE_FOR_CASE_B, SOURCE_FOR_RV0, write_calendar_deck, write_calendar_deck_external,
    write_restamped_source_checkpoint, write_rv0_external_scenarios, write_source_checkpoint,
};

/// derived: the Dec and Nov 2024 period starts, the two closed periods the lags of a December
/// pool name.
const RV0_STAMPS: [i32; 2] = [20_241_201, 20_241_101];
/// derived: the Mar and Feb 2024 period starts, the two closed periods the lags of a March pool
/// name.
const CASE_B_STAMPS: [i32; 2] = [20_240_301, 20_240_201];
/// derived: the Nov and Oct 2024 period starts, the two closed periods the lags of a destination
/// whose terminal stage is the partial November name.
const ONE_MONTH_EARLY_STAMPS: [i32; 2] = [20_241_101, 20_241_001];
/// derived: the loaded lag coefficients copy the source's slopes on lags 1 and 2.
const COPIED_SLOPES: [f64; 2] = [-3.0, -1.0];
/// derived: the Dec, Nov and Oct 2024 period starts, the three closed periods the lags of a December
/// pool name; October precedes the study of the destination.
const RV0_STAMPS_DEPTH_3: [i32; 3] = [20_241_201, 20_241_101, 20_241_001];
/// derived: the Sep 2024 period start, the period before the October a lag 3 of the destination
/// names.
const SEPTEMBER_2024: i32 = 20_240_901;
/// derived: the loaded lag coefficients copy the source's slopes on lags 1 to 3.
const COPIED_SLOPES_DEPTH_3: [f64; 3] = [-3.0, -1.0, -0.5];

fn lag_position(manifest: &[EntitySlot], lag: u32) -> usize {
    manifest
        .iter()
        .position(|slot| slot.family() == Some(StateFamily::HydroInflowLag) && slot.subindex == lag)
        .unwrap_or_else(|| panic!("the manifest has no lag {lag} slot"))
}

fn lag_stamps(manifest: &[EntitySlot]) -> Vec<i32> {
    let mut lags: Vec<&EntitySlot> = manifest
        .iter()
        .filter(|slot| slot.family() == Some(StateFamily::HydroInflowLag))
        .collect();
    lags.sort_by_key(|slot| slot.subindex);
    lags.iter().map(|slot| slot.reference_date).collect()
}

fn with_inflow_lag_dates(manifest: &[EntitySlot], date_of: impl Fn(u32) -> i32) -> Vec<EntitySlot> {
    manifest
        .iter()
        .map(|slot| match slot.family() {
            Some(StateFamily::HydroInflowLag) => {
                slot.clone().with_reference_date(date_of(slot.subindex))
            }
            _ => slot.clone(),
        })
        .collect()
}

struct MonthlyLoad {
    source: Vec<EntitySlot>,
    terminal: Vec<EntitySlot>,
    result: Result<BoundaryReconciliation, SddpError>,
}

fn load_monthly_source(
    source: &CalendarFixture,
    source_pool: usize,
    priced: NaiveDate,
    destination: &CalendarFixture,
) -> MonthlyLoad {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = write_source_checkpoint(source, source_pool, source_dir.path(), priced, 2);
    load_checkpoint(source_dir.path(), source, |case| {
        write_calendar_deck(destination, case);
    })
}

fn load_checkpoint(
    source_dir: &Path,
    source: Vec<EntitySlot>,
    write_destination: impl FnOnce(&Path),
) -> MonthlyLoad {
    let case = tempfile::tempdir().expect("tempdir");
    write_destination(case.path());
    let boundary = BoundaryPolicy {
        path: source_dir.to_str().expect("utf-8 path").to_string(),
        strict: false,
        cut_set: BoundaryRowSet::Active,
    };
    let (system, setup) = fresh_system_and_setup_with(case.path(), |config| {
        config.policy.boundary = Some(boundary.clone());
    });
    let terminal = setup.build_terminal_entity_manifest(&system);
    let result = reconcile_boundary_policy(&setup, &system, &boundary, case.path());
    MonthlyLoad {
        source,
        terminal,
        result,
    }
}

fn rv0_boundary() -> NaiveDate {
    NaiveDate::from_ymd_opt(2025, 1, 1).unwrap()
}

fn load_against_rv0_source(destination: &CalendarFixture) -> MonthlyLoad {
    load_monthly_source(&SOURCE_FOR_RV0, 2, rv0_boundary(), destination)
}

fn load_against_rv0_source_with_order_zero() -> MonthlyLoad {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = write_source_checkpoint(&SOURCE_FOR_RV0, 2, source_dir.path(), rv0_boundary(), 2);
    load_checkpoint(source_dir.path(), source, |case| {
        write_calendar_deck_external(&RV0, case, write_rv0_external_scenarios);
    })
}

fn assert_monthly_source_loads(load: MonthlyLoad, destination: &CalendarFixture, stamps: [i32; 2]) {
    let name = destination.name;
    let source_stamps = lag_stamps(&load.source);
    assert_eq!(source_stamps, stamps, "{name}: source lag stamps");
    assert!(
        !source_stamps.contains(&ENTITY_SLOT_DATE_SENTINEL),
        "{name}: an undated source would copy by identity"
    );
    assert_eq!(
        lag_stamps(&load.terminal),
        stamps,
        "{name}: destination lag stamps"
    );

    let loaded = load
        .result
        .unwrap_or_else(|err| panic!("{name}: the monthly source must load: {err}"));

    let tally = loaded.cuts.report().inflow_lag;
    assert_eq!(tally.copy, 2, "{name}: lag slots copied");
    assert_eq!(tally.dropped_source, 0, "{name}: source lag slots dropped");
    assert_eq!(loaded.cuts.len(), 1, "{name}: loaded cuts");
    let coefficients = &loaded.cuts[0].coefficients;
    for (lag, slope) in (1..=2).zip(COPIED_SLOPES) {
        assert_eq!(
            coefficients[lag_position(&load.terminal, lag)],
            slope,
            "{name}: loaded lag {lag} coefficient"
        );
    }
}

fn assert_season_ids_follow_start_dates(fixture: &CalendarFixture, map: &SeasonMap) {
    for &(start, _, season) in fixture.pre_study.iter().chain(fixture.stages) {
        let start_date = NaiveDate::parse_from_str(start, "%Y-%m-%d").unwrap();
        assert_eq!(
            map.season_for_date(start_date),
            Some(season),
            "{}: the season id of the stage starting {start}",
            fixture.name
        );
    }
}

fn assert_refused_by_cycle(destination: &CalendarFixture, cycles: &str) {
    let message = load_against_rv0_source(destination)
        .result
        .expect_err("a different season cycle must be refused")
        .to_string();
    let expected = format!("season cycle mismatch ({cycles})");
    assert!(
        message.contains(&expected),
        "{}: expected `{expected}`: {message}",
        destination.name
    );
}

#[test]
fn rv0_destination_loads_a_monthly_source_dated_by_period() {
    assert_monthly_source_loads(load_against_rv0_source(&RV0), &RV0, RV0_STAMPS);
}

/// derived: the monthly cycle's ids run `0..=11` in calendar order, so a season's dense ordinal is
/// its id (`season_dense_index`): November is 10 and December 11. The study stages reach those two
/// only, the four November weeks and the week starting 29 November by its start date, then the
/// partial December; the pre-study seasons 8 and 9 are not reached. The source is PAR(2) at every
/// season it models, the destination order 0 on external scenarios.
#[test]
fn rv0_on_external_scenarios_with_par_order_zero_loads_a_monthly_par2_source_and_records_each_order_difference()
 {
    let loaded = load_against_rv0_source_with_order_zero()
        .result
        .unwrap_or_else(|err| panic!("the order-zero destination must load: {err}"));
    let report = loaded.cuts.report();

    assert_eq!(report.inflow_lag.copy, 2, "lag slots copied");
    let difference = |season| ParOrderDifference {
        hydro_id: 0,
        season,
        source_order: 2,
        destination_order: 0,
    };
    assert_eq!(
        report.par_order_differences,
        [difference(10), difference(11)]
    );
    assert_eq!(
        report.destination_inflow_scheme,
        Some(RawSamplingScheme::External)
    );

    let json = serde_json::to_value(report).expect("the report serializes");
    assert_eq!(json["destination_inflow_scheme"], "external");
    assert_eq!(
        json["par_order_differences"].as_array().map(Vec::len),
        Some(2)
    );
}

#[test]
fn case_b_destination_loads_a_monthly_par2_source_dated_by_period() {
    let load = load_monthly_source(
        &SOURCE_FOR_CASE_B,
        2,
        NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
        &CASE_B,
    );
    assert_monthly_source_loads(load, &CASE_B, CASE_B_STAMPS);
}

#[test]
fn weekly_cycle_destination_rejects_a_monthly_source_by_cycle() {
    assert_season_ids_follow_start_dates(&RV0_WEEKLY_CYCLE, &weekly_season_map());
    assert_refused_by_cycle(&RV0_WEEKLY_CYCLE, "study is weekly, source is monthly");
}

#[test]
fn quarterly_destination_rejects_a_monthly_source_by_cycle() {
    assert_season_ids_follow_start_dates(&QUARTERLY_STAGES, &quarterly_season_map());
    assert_refused_by_cycle(&QUARTERLY_STAGES, "study is custom, source is monthly");
}

/// derived: pool 2 of [`SOURCE_FOR_RV0`] is December 2024, its stamps `[20_241_201, 20_241_101]`
/// (calendar walk). It is priced at 2024-12-01, the destination's boundary, so
/// `select_boundary_pool` accepts it, deliberately inconsistent with its own window (ends
/// 2025-01-01): the checkpoint's priced date agrees with the study but its lags name a different
/// past, which `resolve_inflow_lag` refuses once date-based selection has passed. Priced at its own
/// 2025-01-01 the selection refuses first.
#[test]
fn destination_one_month_earlier_rejects_naming_both_periods() {
    assert_season_ids_follow_start_dates(
        &RV0_ONE_MONTH_EARLY,
        &monthly_season_map(MonthlyLabels::OneBased),
    );

    let unselected = load_against_rv0_source(&RV0_ONE_MONTH_EARLY)
        .result
        .expect_err(
            "a pool priced at 2025-01-01 is not the boundary pool of a study ending 2024-12-01",
        )
        .to_string();
    assert!(
        unselected.contains("no pool is priced at the study's boundary date"),
        "expected the pool-selection refusal: {unselected}"
    );

    let priced = NaiveDate::from_ymd_opt(2024, 12, 1).unwrap();
    let load = load_monthly_source(&SOURCE_FOR_RV0, 2, priced, &RV0_ONE_MONTH_EARLY);
    assert_eq!(
        lag_stamps(&load.terminal),
        ONE_MONTH_EARLY_STAMPS,
        "destination lag stamps"
    );
    assert_eq!(lag_stamps(&load.source), RV0_STAMPS, "source lag stamps");

    let message = load
        .result
        .expect_err("a destination whose lags name another past must be refused")
        .to_string();
    let mut rest = message.as_str();
    for needle in [
        r#"Hydro "H0" (id=0)"#,
        "lag depth 1",
        "references a different past",
        "boundary 2024-12-01, current 2024-11-01",
    ] {
        let at = rest
            .find(needle)
            .unwrap_or_else(|| panic!("expected `{needle}` in order: {message}"));
        rest = &rest[at + needle.len()..];
    }
    for absent in ["lag-depth-incompatible", "season cycle mismatch"] {
        assert!(
            !message.contains(absent),
            "unexpected `{absent}`: {message}"
        );
    }
}

#[test]
fn destination_with_season_id_disagreeing_with_start_date_is_refused_at_load() {
    let mislabelled = CalendarFixture {
        name: "rv0_terminal_labelled_november",
        stages: &[
            ("2024-11-01", "2024-11-08", 10),
            ("2024-11-08", "2024-11-15", 10),
            ("2024-11-15", "2024-11-22", 10),
            ("2024-11-22", "2024-11-29", 10),
            ("2024-11-29", "2024-12-06", 10),
            ("2024-12-06", "2025-01-01", 10),
        ],
        ..RV0
    };
    let case = tempfile::tempdir().expect("tempdir");
    write_calendar_deck(&mislabelled, case.path());

    let Err(error) = load_case(case.path()) else {
        panic!("a season_id disagreeing with the start date must be refused at load");
    };
    let message = error.to_string();
    for expected in ["declares season_id 10", "resolves to season_id 11"] {
        assert!(
            message.contains(expected),
            "expected `{expected}`: {message}"
        );
    }
}

#[test]
fn rv0_load_is_identical_from_undated_and_period_dated_sources() {
    let dated_dir = tempfile::tempdir().expect("tempdir");
    let dated_source =
        write_source_checkpoint(&SOURCE_FOR_RV0, 2, dated_dir.path(), rv0_boundary(), 3);
    assert_eq!(
        lag_stamps(&dated_source),
        RV0_STAMPS_DEPTH_3,
        "dated source lag stamps"
    );

    let undated_dir = tempfile::tempdir().expect("tempdir");
    let undated_source = write_restamped_source_checkpoint(
        &SOURCE_FOR_RV0,
        2,
        undated_dir.path(),
        rv0_boundary(),
        3,
        |manifest| with_inflow_lag_dates(manifest, |_| ENTITY_SLOT_DATE_SENTINEL),
    );
    assert_eq!(
        lag_stamps(&undated_source),
        [ENTITY_SLOT_DATE_SENTINEL; 3],
        "undated source lag stamps"
    );

    let mut loaded = Vec::new();
    for (name, load) in [
        (
            "dated",
            load_checkpoint(dated_dir.path(), dated_source, |case| {
                write_calendar_deck(&RV0, case);
            }),
        ),
        (
            "undated",
            load_checkpoint(undated_dir.path(), undated_source, |case| {
                write_calendar_deck(&RV0, case);
            }),
        ),
    ] {
        assert_eq!(
            lag_stamps(&load.terminal),
            RV0_STAMPS_DEPTH_3,
            "{name}: destination lag stamps"
        );
        let cuts = load
            .result
            .unwrap_or_else(|err| panic!("{name}: the source must load: {err}"))
            .cuts;
        assert_eq!(cuts.report().inflow_lag.copy, 3, "{name}: lag slots copied");
        assert_eq!(cuts.len(), 1, "{name}: loaded cuts");
        for (lag, slope) in (1..=3).zip(COPIED_SLOPES_DEPTH_3) {
            assert_eq!(
                cuts[0].coefficients[lag_position(&load.terminal, lag)],
                slope,
                "{name}: loaded lag {lag} coefficient"
            );
        }
        loaded.push(cuts);
    }

    let (dated, undated) = (&loaded[0][0], &loaded[1][0]);
    assert_eq!(
        dated.intercept.to_bits(),
        undated.intercept.to_bits(),
        "intercept: {} != {}",
        dated.intercept,
        undated.intercept
    );
    assert_eq!(dated.coefficients.len(), undated.coefficients.len());
    for (index, (d, u)) in dated
        .coefficients
        .iter()
        .zip(&undated.coefficients)
        .enumerate()
    {
        assert_eq!(d.to_bits(), u.to_bits(), "coefficient {index}: {d} != {u}");
    }
}

#[test]
fn rv0_load_rejects_a_source_differing_only_in_a_pre_study_lag_period() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shifted = write_restamped_source_checkpoint(
        &SOURCE_FOR_RV0,
        2,
        dir.path(),
        rv0_boundary(),
        3,
        |manifest| {
            with_inflow_lag_dates(manifest, |lag| match lag {
                3 => SEPTEMBER_2024,
                _ => RV0_STAMPS_DEPTH_3[(lag - 1) as usize],
            })
        },
    );
    assert_eq!(
        lag_stamps(&shifted),
        [RV0_STAMPS_DEPTH_3[0], RV0_STAMPS_DEPTH_3[1], SEPTEMBER_2024],
        "shifted source lag stamps"
    );

    let load = load_checkpoint(dir.path(), shifted, |case| {
        write_calendar_deck(&RV0, case);
    });
    assert_eq!(
        lag_stamps(&load.terminal),
        RV0_STAMPS_DEPTH_3,
        "destination lag stamps"
    );
    let message = load
        .result
        .expect_err("a source whose lag 3 names another period must be refused")
        .to_string();
    for expected in [
        "lag depth 3",
        "references a different past",
        "boundary 2024-09-01, current 2024-10-01",
    ] {
        assert!(
            message.contains(expected),
            "expected `{expected}`: {message}"
        );
    }
}
