//! The terminal stage of an rv0-shaped calendar (four November weeks, the week 29/11–06/12
//! straddling the turn of the month, and the rest of December) prices its boundary cut at the
//! civil-month means of the inflow, day-weighted, for both lag-state sources a short-term study
//! can have: its own PAR(2) lags and an order-0 external study whose lag state only the boundary
//! requirement widens.
//!
//! derived: with `Q_0..Q_3` the November weeks, `Q_4` the straddling week and `Q_5` the rest of
//! December, the cut `θ ≥ α + β_0·lag_0 + β_1·lag_1` is evaluated at
//! `lag_0 = (5·Q_4 + 26·Q_5)/31` (December) and `lag_1 = (7·(Q_0 + … + Q_3) + 2·Q_4)/30`
//! (November), so the terminal stage's simulated future cost is `(α + β·Φ)·cost_scale`.
//!
//! derived: the same holds on every calendar for the lags a simulation reports. Incoming lag `l`
//! of stage `t` is the `(l + 1)`-th most recent period closed before `t`, and its value is
//! `Σ_i overlap_days(i, P)·value_i / days(P)` over the pieces `i` that cover the period `P`: the
//! study stages at their simulated inflow and the observations. A full month after the calendar
//! makes the lags of its stage the calendar's terminal lag state.

use std::collections::BTreeMap;
use std::path::Path;

use chrono::{NaiveDate, TimeDelta};

use novomodelo_core::Stage;
use novomodelo_sddp::indexer::LagPointMode;
use novomodelo_sddp::test_support::template_structure::state_lag_dims;
use novomodelo_sddp::{
    BoundaryStateRequirements, DEFAULT_COST_SCALE_FACTOR, SimulationScenarioResult, StudySetup,
};
use novomodelo_stochastic::season_cast::{SeasonPeriodWindow, season_period_window};

use crate::common::{
    edit_json, fresh_system_and_setup_with, fresh_system_and_setup_with_boundary,
    inject_synthetic_boundary_cut, run_simulation,
};
use crate::lag_calendar_fixtures::{
    C3_EXTRA, C6_EXTRA, CalendarFixture, RV0, RV0_EXTRA, RV1_EXTRA, SIMULATED_SCENARIOS,
    write_calendar_deck, write_calendar_deck_external, write_rv0_external_scenarios,
};

const BOUNDARY_LAG_DEPTH: u32 = 2;
const INTERCEPT: f64 = 10_000.0;
const SLOPES: [f64; BOUNDARY_LAG_DEPTH as usize] = [-3.0, -1.0];
const TOLERANCE: f64 = 1e-7;

const TERMINAL: usize = RV0.stages.len() - 1;
/// Openings of the partial December, so that Φ varies across the simulated scenarios.
const TERMINAL_OPENINGS: u32 = 3;
/// Openings of every stage of the period-mean regression, so that the stages of one period rarely
/// draw the same noise: with one opening they all do, and any weighting of them gives their value.
const OPENINGS_PER_STAGE: u32 = 5;
/// Days of the straddling week in November and in December.
const STRADDLE_NOVEMBER_DAYS: f64 = 2.0;
const STRADDLE_DECEMBER_DAYS: f64 = 5.0;
const WEEK_DAYS: f64 = 7.0;
const NOVEMBER_DAYS: f64 = 30.0;
const DECEMBER_DAYS: f64 = 31.0;
const PARTIAL_DECEMBER_DAYS: f64 = 26.0;

#[derive(Clone, Copy, Debug)]
enum LagSource {
    /// The study's own PAR(2), `ψ = (0.5, 0.2)` in every season: lags in the state.
    OwnPar2,
    /// External scenarios, PAR order 0, `inflow_lags: false`: only the boundary widens the
    /// lag state, as in a DECOMP-derived short-term study under a NEWAVE-derived policy.
    ExternalOrderZero,
}

/// The rv0 study with its lag state at [`BOUNDARY_LAG_DEPTH`] and one boundary cut whose
/// slopes are [`SLOPES`] on hydro 0's lags.
fn rv0_study_with_boundary(source: LagSource, case: &Path, boundary: &Path) -> StudySetup {
    match source {
        LagSource::OwnPar2 => write_calendar_deck(&RV0, case),
        LagSource::ExternalOrderZero => {
            write_calendar_deck_external(&RV0, case, write_rv0_external_scenarios);
        }
    }
    edit_json(&case.join("stages.json"), |deck| {
        deck["stages"][TERMINAL]["num_openings"] = TERMINAL_OPENINGS.into();
    });
    let (_, mut setup) = fresh_system_and_setup_with_boundary(
        case,
        BoundaryStateRequirements::present(BOUNDARY_LAG_DEPTH),
        |_| {},
    );
    let state = setup.stage_state();
    assert_eq!(state.hydro_count, 1, "{source:?}: one hydro");
    assert_eq!(
        state.max_par_order, BOUNDARY_LAG_DEPTH as usize,
        "{source:?}: the lag state holds the boundary's depth"
    );
    let lags = state_lag_dims(state);
    let mut coefficients = vec![0.0; setup.fcf.state_dimension];
    for (l, &slope) in SLOPES.iter().enumerate() {
        coefficients[lags.start + l * state.hydro_count] = slope;
    }
    inject_synthetic_boundary_cut(&mut setup, boundary, INTERCEPT, &coefficients);
    setup
}

/// The stage's realized incremental inflow of hydro 0.
fn inflow(scenario: &SimulationScenarioResult, stage: usize) -> f64 {
    scenario.stages[stage]
        .hydros
        .iter()
        .find(|h| h.hydro_id == 0)
        .expect("hydro 0 is reported")
        .incremental_inflow_m3s
}

fn terminal_future_cost(scenario: &SimulationScenarioResult) -> f64 {
    let costs = &scenario.stages[TERMINAL].costs;
    costs
        .iter()
        .find(|c| c.block_id.is_none())
        .or_else(|| costs.first())
        .expect("the terminal stage reports its costs")
        .future_cost
}

/// derived: the lags `[December, November]` of an rv0-shaped calendar from its stage inflows `q`,
/// as the module documentation gives them.
fn rv0_terminal_lags(q: &[f64]) -> [f64; 2] {
    let november =
        (WEEK_DAYS * q[..4].iter().sum::<f64>() + STRADDLE_NOVEMBER_DAYS * q[4]) / NOVEMBER_DAYS;
    let december =
        (STRADDLE_DECEMBER_DAYS * q[4] + PARTIAL_DECEMBER_DAYS * q[TERMINAL]) / DECEMBER_DAYS;
    [december, november]
}

fn assert_terminal_cut_at_civil_month_means(source: LagSource) {
    let case = tempfile::tempdir().expect("tempdir");
    let boundary = tempfile::tempdir().expect("tempdir");
    let mut setup = rv0_study_with_boundary(source, case.path(), boundary.path());

    let par_order = setup.training_ctx().stochastic.par().max_order();
    match source {
        LagSource::OwnPar2 => assert_eq!(par_order, 2, "{source:?}: PAR order"),
        LagSource::ExternalOrderZero => assert_eq!(par_order, 0, "{source:?}: PAR order"),
    }
    let terminal_point = setup.training_ctx().cut_state_layouts[TERMINAL].lag_point();
    assert_eq!(
        terminal_point.mode(),
        LagPointMode::Closing,
        "{source:?}: the partial December closes December"
    );

    let scenarios = run_simulation(&mut setup, 1);
    assert_eq!(scenarios.len(), SIMULATED_SCENARIOS as usize);

    let mut december_draws = Vec::new();
    for scenario in &scenarios {
        let q: Vec<f64> = (0..RV0.stages.len()).map(|t| inflow(scenario, t)).collect();
        let [december, november] = rv0_terminal_lags(&q);
        let civil = INTERCEPT + SLOPES[0] * december + SLOPES[1] * november;
        let got = terminal_future_cost(scenario) / DEFAULT_COST_SCALE_FACTOR;

        // Alternative readings of the December lag the test must tell apart.
        let partial_only = INTERCEPT + SLOPES[0] * q[TERMINAL] + SLOPES[1] * november;
        let whole_straddle_in_december = INTERCEPT
            + SLOPES[0] * (WEEK_DAYS * q[4] + PARTIAL_DECEMBER_DAYS * q[TERMINAL])
                / (WEEK_DAYS + PARTIAL_DECEMBER_DAYS)
            + SLOPES[1] * november;

        eprintln!(
            "{source:?} scenario {}: Q = {q:?}; nov = {november:.6}, dec = {december:.6}; \
             θ = {got:.9}, civil = {civil:.9}, partial-only = {partial_only:.9}, \
             whole-straddle = {whole_straddle_in_december:.9}",
            scenario.scenario_id
        );
        assert!(
            (got - civil).abs() <= TOLERANCE * civil.abs(),
            "{source:?} scenario {}: terminal θ = {got}, the civil-month closed form is {civil} \
             (partial-only {partial_only}, whole straddle in December \
             {whole_straddle_in_december})",
            scenario.scenario_id
        );
        for (name, alias) in [
            ("partial-only", partial_only),
            ("whole-straddle", whole_straddle_in_december),
        ] {
            assert!(
                (alias - civil).abs() > 1e2 * TOLERANCE * civil.abs(),
                "{source:?} scenario {}: the {name} reading {alias} is within tolerance of the \
                 civil form {civil}, so the check could hold vacuously",
                scenario.scenario_id
            );
        }
        december_draws.push(q[TERMINAL]);
    }
    december_draws.sort_by(f64::total_cmp);
    december_draws.dedup();
    assert!(
        december_draws.len() >= 2,
        "{source:?}: every scenario drew the same December inflow, so Φ never varied"
    );
}

#[test]
fn rv0_terminal_cut_reads_civil_month_lags_from_its_own_par2() {
    assert_terminal_cut_at_civil_month_means(LagSource::OwnPar2);
}

#[test]
fn rv0_terminal_cut_reads_civil_month_lags_widened_by_the_boundary_on_external_scenarios() {
    assert_terminal_cut_at_civil_month_means(LagSource::ExternalOrderZero);
}

#[derive(Clone, Copy)]
struct Piece {
    start: NaiveDate,
    end: NaiveDate,
    value_m3s: f64,
}

struct PeriodMean {
    want: f64,
    bound: f64,
    terms: usize,
    latest: f64,
}

fn gamma(k: usize) -> f64 {
    let ku = k as f64 * (f64::EPSILON / 2.0);
    ku / (1.0 - ku)
}

/// hybrid: the derived core is the day-weighted mean of [`period_mean`]; the kernel's value
/// differs from it by rounding only, bounded by `γ_{3n+6}·Σ|d_i·q_i|/D`, with
/// `γ_k = k·u/(1 − k·u)`, `u = f64::EPSILON/2`, `n` the pieces overlapping the period, `d_i` their
/// overlap days, `q_i` their values and `D` the period's days. Each observation is one piece, as in
/// every fixture.
/// - Every kernel weight is one division of exact integer hours, so the sum of `n` weights, which
///   is 1 for a covered period, carries `γ_n`.
/// - A stage's term `q·w` rounds twice; a seeded term (the cast mean times the coverage) four
///   times. With the `n − 1` additions the numerator carries `γ_{n+3}` of `Σ|q_i|·d_i/D`.
/// - The reciprocal of the weight sum and the final product round twice more, giving the mean
///   `γ_{n+3} + γ_{n+2} + γ_{n+3}·γ_{n+2} ≤ γ_{2n+5}` of that sum, which bounds the mean itself.
/// - An independent evaluation of the mean with at most `n + 1` roundings per term (the oracle's
///   `n` products, `n − 1` additions and a division; the closed form of [`rv0_terminal_lags`])
///   adds `γ_{n+1}`.
fn rounding_bound(terms: usize, abs_weighted: f64) -> f64 {
    gamma(3 * terms + 6) * abs_weighted
}

/// derived: the mean of `window` over `pieces`, or `None` when they do not cover all its days;
/// the kernel's mean of a partly covered period is that of the covered part.
fn period_mean(pieces: &[Piece], window: &SeasonPeriodWindow) -> Option<PeriodMean> {
    let period_days = (window.end - window.start).num_days();
    let (mut weighted, mut abs_weighted) = (0.0, 0.0);
    let (mut covered, mut terms, mut latest) = (0, 0, 0.0);
    for piece in pieces {
        let days = (piece.end.min(window.end) - piece.start.max(window.start))
            .num_days()
            .max(0);
        if days > 0 {
            let term = days as f64 * piece.value_m3s;
            weighted += term;
            abs_weighted += term.abs();
            covered += days;
            terms += 1;
            latest = piece.value_m3s;
        }
    }
    (covered == period_days).then(|| PeriodMean {
        want: weighted / period_days as f64,
        bound: rounding_bound(terms, abs_weighted / period_days as f64),
        terms,
        latest,
    })
}

fn incoming_lag(scenario: &SimulationScenarioResult, stage: usize, lag_index: u32) -> f64 {
    scenario.stages[stage]
        .inflow_lags
        .iter()
        .find(|lag| lag.hydro_id == 0 && lag.lag_index == lag_index)
        .expect("hydro 0 reports the lag")
        .inflow_m3s
}

type ClosedForm = fn(&[f64]) -> [f64; 2];

/// Every incoming lag of every stage after the first, in every simulated scenario, is the mean of
/// the closed period it holds over the scenario's own stage inflows and the observations.
/// `terminal_closed_form` is the closed form of the last stage's lags, most recent first.
fn assert_incoming_lags_are_period_means(
    fixture: &CalendarFixture,
    terminal_closed_form: Option<ClosedForm>,
) {
    let case = tempfile::tempdir().expect("tempdir");
    write_calendar_deck(fixture, case.path());
    edit_json(&case.path().join("stages.json"), |deck| {
        for stage in deck["stages"].as_array_mut().expect("stages") {
            stage["num_openings"] = OPENINGS_PER_STAGE.into();
        }
    });
    let (system, mut setup) = fresh_system_and_setup_with(case.path(), |_| {});

    let map = system
        .policy_graph()
        .season_map
        .as_ref()
        .expect("the deck has a season map");
    let stages: Vec<&Stage> = system.stages().iter().filter(|s| s.id >= 0).collect();
    let n_stages = stages.len();
    let depth = setup.stage_state().max_par_order;
    let closes_period: Vec<bool> = setup
        .stage_ctx()
        .stage_lag_transitions
        .iter()
        .map(|transition| transition.finalize_period)
        .collect();
    assert_eq!(
        closes_period.len(),
        n_stages,
        "{}: one transition per stage",
        fixture.name
    );

    let window_of = |stage: &Stage| {
        let season = map
            .seasons
            .iter()
            .find(|s| Some(s.id) == stage.season_id)
            .expect("a season");
        season_period_window(map, season, stage)
    };
    let study_windows: Vec<SeasonPeriodWindow> = stages.iter().map(|s| window_of(s)).collect();
    let finalized: Vec<(usize, &SeasonPeriodWindow)> = closes_period
        .iter()
        .zip(&study_windows)
        .enumerate()
        .filter_map(|(s, (&closes, window))| closes.then_some((s, window)))
        .collect();
    let mut seeded: Vec<SeasonPeriodWindow> = Vec::new();
    let mut before = study_windows[0].start;
    for _ in 0..depth {
        let day = before - TimeDelta::days(1);
        let id = map
            .season_for_date(day)
            .unwrap_or_else(|| panic!("{day} is in no season"));
        let probe = Stage {
            start_date: day,
            end_date: day + TimeDelta::days(1),
            season_id: Some(id),
            ..stages[0].clone()
        };
        let window = window_of(&probe);
        before = window.start;
        seeded.push(window);
    }

    let observations: Vec<Piece> = fixture
        .observations
        .iter()
        .map(|&(start, end, value_m3s)| Piece {
            start: start.parse().expect("a date"),
            end: end.parse().expect("a date"),
            value_m3s,
        })
        .collect();

    let scenarios = run_simulation(&mut setup, 1);
    assert_eq!(scenarios.len(), SIMULATED_SCENARIOS as usize);

    let mut compared_at_last_stage = 0;
    let mut latest_only_leaves_the_mean: BTreeMap<(usize, usize), bool> = BTreeMap::new();
    for scenario in &scenarios {
        let q: Vec<f64> = (0..n_stages).map(|t| inflow(scenario, t)).collect();
        let pieces: Vec<Piece> = observations
            .iter()
            .copied()
            .chain(stages.iter().zip(&q).map(|(stage, &value_m3s)| Piece {
                start: stage.start_date,
                end: stage.end_date,
                value_m3s,
            }))
            .collect();
        for t in 1..n_stages {
            let closed = finalized
                .iter()
                .filter(|&&(s, _)| s < t)
                .rev()
                .map(|&(_, window)| window)
                .chain(&seeded)
                .take(depth);
            for (l, window) in closed.enumerate() {
                let Some(mean) = period_mean(&pieces, window) else {
                    continue;
                };
                let lag_index = u32::try_from(l).expect("a lag index");
                let got = incoming_lag(scenario, t, lag_index);
                let at = format!(
                    "{} scenario {} stage {t} lag {l} (period {}..{})",
                    fixture.name, scenario.scenario_id, window.start, window.end
                );
                assert!(
                    (got - mean.want).abs() <= mean.bound,
                    "{at}: the simulated lag is {got}, the day-weighted mean is {} (bound {})",
                    mean.want,
                    mean.bound
                );
                if mean.terms >= 2 {
                    *latest_only_leaves_the_mean.entry((t, l)).or_default() |=
                        (mean.latest - mean.want).abs() > 1e2 * mean.bound;
                }
                if t == n_stages - 1 {
                    compared_at_last_stage += 1;
                    if let Some(closed_form) = terminal_closed_form {
                        let civil = closed_form(&q)[l];
                        assert!(
                            (got - civil).abs() <= mean.bound,
                            "{at}: the simulated lag is {got}, the closed form is {civil} \
                             (bound {})",
                            mean.bound
                        );
                    }
                }
            }
        }
    }
    for ((t, l), leaves) in latest_only_leaves_the_mean {
        assert!(
            leaves,
            "{}: stage {t} lag {l}: in no scenario does the latest piece alone leave the mean, \
             so the check could hold vacuously",
            fixture.name
        );
    }
    assert_eq!(
        compared_at_last_stage,
        scenarios.len() * depth,
        "{}: the last stage's lags are the calendar's terminal lag state, every one compared",
        fixture.name
    );
}

mod simulated_inflow_lags_are_day_weighted_period_means {
    use super::{
        C3_EXTRA, C6_EXTRA, RV0_EXTRA, RV1_EXTRA, assert_incoming_lags_are_period_means,
        rv0_terminal_lags,
    };

    #[test]
    fn rv0() {
        assert_incoming_lags_are_period_means(&RV0_EXTRA, Some(rv0_terminal_lags));
    }

    #[test]
    fn rv1() {
        assert_incoming_lags_are_period_means(&RV1_EXTRA, None);
    }

    #[test]
    fn c3() {
        assert_incoming_lags_are_period_means(&C3_EXTRA, None);
    }

    #[test]
    fn c6() {
        assert_incoming_lags_are_period_means(&C6_EXTRA, None);
    }
}
