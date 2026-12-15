//! The period a lag slot is stamped with is the period whose content the lag kernel holds in that
//! slot, on every calendar fixture.
//!
//! The kernel is linear in its inputs, so one run per source period `P` (marker `1.0` on every
//! input whose own period is `P`, `0.0` elsewhere) gives `P`'s share of each slot. The runs use the
//! production seeding, the transition table setup installs and the production lag kernel; the
//! stamps come from the production manifest writer. The expected window is read off the stamp, never
//! rebuilt from the calendar.
//!
//! derived: for slot `k` of pool `t`, stamped with the start of period `W`, the share of source
//! period `P` is `Σ_{i : own(i) = P} ov(i, W) / Σ_i ov(i, W)`, the inputs `i` being the study stages
//! `0..=t` and a daily conditioning series before the first stage, and `ov` the days an input
//! overlaps `W`. Study stages of one season occurrence that follow each other back to back (the
//! ISO week 53 folded onto week 52) are one period: the kernel closes the lag once, at the last.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use chrono::{Datelike, NaiveDate, TimeDelta};

use novomodelo_core::{RecentObservation, SeasonMap, Stage, System};
use novomodelo_io::{ENTITY_SLOT_DATE_SENTINEL, EntitySlot, StateFamily, decode_slot_date};
use novomodelo_sddp::policy_export::build_stage_entity_manifest;
use novomodelo_sddp::{BoundaryStateRequirements, StudySetup};
use novomodelo_stochastic::derive_inflow_seeds;
use novomodelo_stochastic::par::lag_kernel::{
    DownstreamLagAccum, LagMajor, PrimaryLagAccum, advance_lag_chain,
};
use novomodelo_stochastic::season_cast::{SeasonPeriodWindow, season_period_window};

use crate::common::{copy_toy_case, fresh_system_and_setup_with_boundary};
use crate::lag_calendar_fixtures::{
    C3, C6, CASE_B, CUSTOM_QUARTERLY, CalendarFixture, D28_DECK, D30_DECK, QUARTERLY_STAGES, RV0,
    RV0_ONE_MONTH_EARLY, RV0_WEEKLY_CYCLE, RV1, SOURCE_FOR_CASE_B, SOURCE_FOR_RV0, WEEKLY_53,
    write_calendar_deck,
};

const BOUNDARY_LAG_DEPTH: u32 = 3;
const MULTI_RESOLUTION_LAG_DEPTH: u32 = 5;
const LONGEST_PERIOD_DAYS: i64 = 92;
const FIDELITY_FACTOR: f64 = 100.0;

#[derive(Clone, Copy)]
struct Input {
    start: NaiveDate,
    end: NaiveDate,
    own: NaiveDate,
}

struct Shares {
    by_period: BTreeMap<NaiveDate, f64>,
    terms: usize,
}

struct Study<'a> {
    system: &'a System,
    setup: &'a StudySetup,
    map: &'a SeasonMap,
    stages: Vec<&'a Stage>,
    depth: usize,
    daily: Vec<Input>,
    stage_inputs: Vec<Input>,
}

/// derived: the period a stamp names. It starts at the season window containing `day`. When that
/// window is a study stage's own, the period runs on over every study stage window that follows
/// it back to back with the same season id and ISO year, and ends where the last of them ends.
fn window_containing(map: &SeasonMap, stages: &[&Stage], day: NaiveDate) -> SeasonPeriodWindow {
    let window_of = |stage: &Stage, season_id: usize| {
        let season = map
            .seasons
            .iter()
            .find(|s| s.id == season_id)
            .expect("season");
        season_period_window(map, season, stage)
    };
    let id = map
        .season_for_date(day)
        .unwrap_or_else(|| panic!("{day} is in no season"));
    let probe = Stage {
        start_date: day,
        end_date: day + TimeDelta::days(1),
        season_id: Some(id),
        ..stages[0].clone()
    };
    let mut window = window_of(&probe, id);
    let study: Vec<SeasonPeriodWindow> = stages
        .iter()
        .map(|stage| window_of(stage, stage.season_id.expect("a study stage has a season")))
        .collect();
    if study
        .iter()
        .any(|w| (w.start, w.end) == (window.start, window.end))
    {
        while let Some(next) = study.iter().find(|w| {
            w.start == window.end
                && map.season_for_date(w.start) == Some(id)
                && w.start.iso_week().year() == window.start.iso_week().year()
        }) {
            window.end = next.end;
            window.hours += next.hours;
        }
    }
    window
}

fn overlap_days(input: &Input, window: &SeasonPeriodWindow) -> i64 {
    (input.end.min(window.end) - input.start.max(window.start))
        .num_days()
        .max(0)
}

fn expected_shares(inputs: &[Input], window: &SeasonPeriodWindow) -> Shares {
    let mut days: BTreeMap<NaiveDate, i64> = BTreeMap::new();
    let mut total = 0_i64;
    let mut terms = 0;
    for input in inputs {
        let overlap = overlap_days(input, window);
        if overlap > 0 {
            *days.entry(input.own).or_default() += overlap;
            total += overlap;
            terms += 1;
        }
    }
    let by_period = days
        .into_iter()
        .map(|(period, overlap)| (period, overlap as f64 / total as f64))
        .collect();
    Shares { by_period, terms }
}

impl Shares {
    fn of(&self, period: NaiveDate) -> f64 {
        self.by_period.get(&period).copied().unwrap_or(0.0)
    }
}

/// hybrid: the derived core is the share identity of [`expected_shares`]; the kernel's response
/// differs from it by rounding only, bounded by `(n + 2)·ε` with `ε = f64::EPSILON` and `n` the
/// inputs overlapping the window. Every weight reaching a slot is one division of exact integer
/// hours (the seed coverage, the stage accumulate and spillover weights); the seed's accumulator
/// adds two more roundings (`weighted/overlap`, then the product with the coverage); the markers
/// are `0.0` and `1.0`, so no product rounds. A sum of `n` non-negative terms carries a relative
/// error of at most `(n − 1)·u` plus its terms' own, with `u = ε/2`: at most `(n + 2)·u` in the
/// numerator and `n·u` in the denominator. The kernel's final division and the oracle's own add
/// `2u`, and a share is at most 1, so the absolute error is at most `(2n + 4)·u = (n + 2)·ε`. The
/// daily seeds enter through one cast, so counting each day over-counts the terms.
fn rounding_bound(terms: usize) -> f64 {
    (terms as f64 + 2.0) * f64::EPSILON
}

impl<'a> Study<'a> {
    fn new(system: &'a System, setup: &'a StudySetup) -> Self {
        let map = system
            .policy_graph()
            .season_map
            .as_ref()
            .expect("the deck has a season map");
        assert_eq!(system.hydros().len(), 1, "one hydro");
        let stages: Vec<&Stage> = system.stages().iter().filter(|s| s.id >= 0).collect();
        let depth = setup.stage_state().max_par_order;
        let first = stages[0];

        let span = (i64::try_from(depth).unwrap() + 2) * LONGEST_PERIOD_DAYS;
        let daily = (1..=span)
            .rev()
            .map(|back| first.start_date - TimeDelta::days(back))
            .map(|day| Input {
                start: day,
                end: day + TimeDelta::days(1),
                own: window_containing(map, &stages, day).start,
            })
            .collect();
        let stage_inputs = stages
            .iter()
            .map(|stage| {
                let id = stage.season_id.expect("a study stage has a season");
                let season = map.seasons.iter().find(|s| s.id == id).expect("season");
                Input {
                    start: stage.start_date,
                    end: stage.end_date,
                    own: season_period_window(map, season, stage).start,
                }
            })
            .collect();

        Self {
            system,
            setup,
            map,
            stages,
            depth,
            daily,
            stage_inputs,
        }
    }

    fn lag_slots(&self, pool: usize) -> Vec<EntitySlot> {
        let ctx = self.setup.training_ctx();
        build_stage_entity_manifest(
            self.system,
            ctx.state,
            &ctx.study_dims.anticipated_plants,
            &ctx.cut_state_layouts[pool],
            self.stages[pool].id,
        )
        .into_iter()
        .filter(|slot| slot.family() == Some(StateFamily::HydroInflowLag))
        .collect()
    }

    fn stamps(&self, pool: usize) -> Vec<i32> {
        let hydro_id = self.system.hydros()[0].id.0;
        let manifest = self.lag_slots(pool);
        let mut lags: Vec<&EntitySlot> = manifest
            .iter()
            .filter(|slot| slot.entity_id == hydro_id)
            .collect();
        lags.sort_by_key(|slot| slot.subindex);
        assert!(
            lags.iter()
                .map(|slot| slot.subindex)
                .eq(1..=u32::try_from(self.depth).unwrap()),
            "pool {pool}: the manifest holds the lag slots {:?}, expected 1..={}",
            lags.iter().map(|slot| slot.subindex).collect::<Vec<_>>(),
            self.depth
        );
        lags.iter().map(|slot| slot.reference_date).collect()
    }

    fn inputs(&self, pool: usize) -> Vec<Input> {
        self.daily
            .iter()
            .chain(&self.stage_inputs[..=pool])
            .copied()
            .collect()
    }

    fn periods(&self, pool: usize) -> BTreeSet<NaiveDate> {
        self.inputs(pool).iter().map(|input| input.own).collect()
    }

    fn response(&self, pool: usize, period: NaiveDate) -> Vec<f64> {
        let marker = |input: &Input| f64::from(u8::from(input.own == period));
        let hydros = self.system.hydros();
        let conditioning: Vec<RecentObservation> = self
            .daily
            .iter()
            .map(|day| RecentObservation {
                hydro_id: hydros[0].id,
                start_date: day.start,
                end_date: day.end,
                value_m3s: marker(day),
            })
            .collect();
        let seeds = derive_inflow_seeds(
            &[],
            &conditioning,
            hydros,
            self.stages[0],
            self.map,
            self.depth,
        );
        let mut lag_state = seeds.lag_values;
        let mut accumulator = seeds.accum;
        let mut weight_accum = seeds.weight;
        let mut downstream_weight = 0.0;
        let mut n_completed = 0;
        let transitions = self.setup.stage_ctx().stage_lag_transitions;
        for (transition, input) in transitions.iter().zip(&self.stage_inputs).take(pool + 1) {
            let incoming = lag_state.clone();
            advance_lag_chain(
                LagMajor {
                    entity_count: 1,
                    max_order: self.depth,
                },
                &mut lag_state,
                &incoming,
                &[marker(input)],
                transition,
                &mut PrimaryLagAccum {
                    accumulator: &mut accumulator,
                    weight_accum: &mut weight_accum,
                },
                &mut DownstreamLagAccum {
                    accumulator: &mut [],
                    weight_accum: &mut downstream_weight,
                    completed_lags: &mut [],
                    n_completed: &mut n_completed,
                    par_order: 0,
                },
            );
        }
        lag_state
    }
}

fn with_study(deck: impl FnOnce(&Path), depth: u32, check: impl FnOnce(&Study)) {
    let case = tempfile::tempdir().expect("tempdir");
    deck(case.path());
    let (system, setup) = fresh_system_and_setup_with_boundary(
        case.path(),
        BoundaryStateRequirements::present(depth),
        |_| {},
    );
    check(&Study::new(&system, &setup));
}

fn copy_shipped_deck(deck: &str) -> impl FnOnce(&Path) + '_ {
    move |case| copy_toy_case(&Path::new(env!("CARGO_MANIFEST_DIR")).join(deck), case)
}

fn named_window(study: &Study, at: &str, stamp: i32) -> SeasonPeriodWindow {
    assert_ne!(stamp, ENTITY_SLOT_DATE_SENTINEL, "{at}: an undated lag");
    let named = decode_slot_date(stamp).unwrap_or_else(|| panic!("{at}: not a date"));
    let window = window_containing(study.map, &study.stages, named);
    assert_eq!(
        window.start, named,
        "{at}: the stamp is not the start of a season window; the window containing it starts {}",
        window.start
    );
    window
}

fn assert_slots_hold_their_named_period(study: &Study, fixture: &str) {
    let transitions = study.setup.stage_ctx().stage_lag_transitions;
    assert_eq!(
        transitions.len(),
        study.stages.len(),
        "{fixture}: one transition per study stage"
    );
    for (s, transition) in transitions.iter().enumerate() {
        assert!(
            !transition.accumulate_downstream && !transition.rebuild_from_downstream,
            "{fixture}: stage {s} feeds the downstream ring, which the marker runs leave inert"
        );
    }

    for pool in 0..study.stages.len() {
        let inputs = study.inputs(pool);
        let responses: BTreeMap<NaiveDate, Vec<f64>> = study
            .periods(pool)
            .into_iter()
            .map(|period| (period, study.response(pool, period)))
            .collect();
        for (index, &stamp) in study.stamps(pool).iter().enumerate() {
            let k = index + 1;
            let at = format!("{fixture} pool {pool} lag {k} (stamp {stamp})");
            let window = named_window(study, &at, stamp);
            let named = window.start;
            let shares = expected_shares(&inputs, &window);
            assert!(
                shares.terms > 0,
                "{at}: no input overlaps the window {named}..{}; the synthetic span is too short",
                window.end
            );

            let bound = rounding_bound(shares.terms);
            for (&period, response) in &responses {
                let got = response[index];
                let want = shares.of(period);
                assert!(
                    (got - want).abs() <= bound,
                    "{at}, window {named}..{}: source period {period} holds {got} of the slot, \
                     the share of its days in the window is {want}",
                    window.end
                );
            }

            let before = window_containing(study.map, &study.stages, named - TimeDelta::days(1));
            let before_shares = expected_shares(&inputs, &before);
            assert!(
                responses.iter().any(|(&period, response)| {
                    (response[index] - before_shares.of(period)).abs() > FIDELITY_FACTOR * bound
                }),
                "{at}, window {named}..{}: the window before ({}..{}) gives the same shares, so \
                 a stamp one period late would pass",
                window.end,
                before.start,
                before.end
            );
        }
    }
}

fn assert_slots_are_undated(study: &Study, fixture: &str) {
    for pool in 0..study.stages.len() {
        for (index, &stamp) in study.stamps(pool).iter().enumerate() {
            assert_eq!(
                stamp,
                ENTITY_SLOT_DATE_SENTINEL,
                "{fixture} pool {pool} lag {}: a calendar across a season-resolution step is \
                 undated",
                index + 1
            );
        }
    }
}

/// derived: the terminal stage of the rv0 calendar closes December from the 26 days of its own
/// stage and the 5 December days of the week that starts on 29 November, so lag 1 holds December
/// `26/31` and the November week's source period `5/31`, and lags 2 and 3 are the months before.
fn assert_rv0_terminal_pool(study: &Study) {
    let terminal = study.stages.len() - 1;
    assert_eq!(
        study.stamps(terminal),
        [20_241_201, 20_241_101, 20_241_001],
        "rv0 terminal pool stamps"
    );
    let december = NaiveDate::from_ymd_opt(2024, 12, 1).unwrap();
    let november = NaiveDate::from_ymd_opt(2024, 11, 1).unwrap();
    let window = window_containing(study.map, &study.stages, december);
    let bound = rounding_bound(expected_shares(&study.inputs(terminal), &window).terms);
    for (period, want) in [(december, 26.0 / 31.0), (november, 5.0 / 31.0)] {
        let got = study.response(terminal, period)[0];
        assert!(
            (got - want).abs() <= bound,
            "rv0 terminal pool lag 1: source period {period} holds {got}, expected {want}"
        );
    }
}

fn exact_shares_hold(fixture: &CalendarFixture) {
    with_study(
        |case| write_calendar_deck(fixture, case),
        BOUNDARY_LAG_DEPTH,
        |study| assert_slots_hold_their_named_period(study, fixture.name),
    );
}

mod inflow_lag_stamp_is_the_window_the_kernel_finalized_for_that_slot {
    use super::{
        BOUNDARY_LAG_DEPTH, C3, C6, CASE_B, CUSTOM_QUARTERLY, D28_DECK, D30_DECK,
        MULTI_RESOLUTION_LAG_DEPTH, QUARTERLY_STAGES, RV0, RV0_ONE_MONTH_EARLY, RV0_WEEKLY_CYCLE,
        RV1, SOURCE_FOR_CASE_B, SOURCE_FOR_RV0, WEEKLY_53, assert_rv0_terminal_pool,
        assert_slots_are_undated, assert_slots_hold_their_named_period, copy_shipped_deck,
        exact_shares_hold, named_window, with_study, write_calendar_deck,
    };

    #[test]
    fn rv0() {
        with_study(
            |case| write_calendar_deck(&RV0, case),
            BOUNDARY_LAG_DEPTH,
            |study| {
                assert_slots_hold_their_named_period(study, RV0.name);
                assert_rv0_terminal_pool(study);
            },
        );
    }

    #[test]
    fn rv1() {
        exact_shares_hold(&RV1);
    }

    #[test]
    fn c3() {
        exact_shares_hold(&C3);
    }

    #[test]
    fn c6() {
        exact_shares_hold(&C6);
    }

    #[test]
    fn case_b() {
        exact_shares_hold(&CASE_B);
    }

    #[test]
    fn weekly_53() {
        exact_shares_hold(&WEEKLY_53);
    }

    #[test]
    fn custom_quarterly() {
        exact_shares_hold(&CUSTOM_QUARTERLY);
    }

    #[test]
    fn rv0_weekly_cycle() {
        exact_shares_hold(&RV0_WEEKLY_CYCLE);
    }

    #[test]
    fn quarterly_stages() {
        exact_shares_hold(&QUARTERLY_STAGES);
    }

    #[test]
    fn rv0_one_month_early() {
        exact_shares_hold(&RV0_ONE_MONTH_EARLY);
    }

    #[test]
    fn source_for_rv0() {
        exact_shares_hold(&SOURCE_FOR_RV0);
    }

    #[test]
    fn source_for_case_b() {
        exact_shares_hold(&SOURCE_FOR_CASE_B);
    }

    /// Overlapping weekly and monthly stages are a stated limitation of the dating, so no slot
    /// value is asserted. The shipped deck sets `inflow_lags: false` on every stage, so only the
    /// terminal pool, whose lag slots the boundary requirement reserves, carries any; each of its
    /// stamps names a season window.
    ///
    /// derived: the terminal stage is May 2026 and its lags are the months before it, so the
    /// calendar walk May, April, March 2026 gives the stamps. The kernel's chain differs: it holds
    /// a one-day period between May and April.
    #[test]
    fn d28() {
        with_study(copy_shipped_deck(D28_DECK), BOUNDARY_LAG_DEPTH, |study| {
            let carrying: Vec<usize> = (0..study.stages.len())
                .filter(|&pool| !study.lag_slots(pool).is_empty())
                .collect();
            let terminal = study.stages.len() - 1;
            assert_eq!(carrying, [terminal], "d28: the pools that carry lag slots");
            let stamps = study.stamps(terminal);
            for (index, &stamp) in stamps.iter().enumerate() {
                let at = format!("d28 pool {terminal} lag {} (stamp {stamp})", index + 1);
                named_window(study, &at, stamp);
            }
            // DEBT(DEBT-006)
            assert_eq!(
                stamps,
                [20_260_501, 20_260_401, 20_260_301],
                "d28 pool {terminal} stamps"
            );
        });
    }

    #[test]
    fn d30() {
        with_study(
            copy_shipped_deck(D30_DECK),
            MULTI_RESOLUTION_LAG_DEPTH,
            |study| assert_slots_are_undated(study, "d30"),
        );
    }
}
