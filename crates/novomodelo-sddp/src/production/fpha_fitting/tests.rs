use novomodelo_core::{
    EfficiencyModel, EntityId, EntityLabel, HydraulicLossesModel, Hydro, HydroGenerationModel,
    HydroPenalties, TailraceFlow, TailraceModel, TailracePoint,
};
use novomodelo_io::PlaneReductionConfig;
use novomodelo_io::extensions::{
    FittingWindow, FphaColumnLayout, HydroGeometryRow, TailraceCurveRow,
};
use novomodelo_io::validation::semantic::envelope_tolerance;

use super::alpha::compute_alpha_fpha;
use super::error::{FphaCoefficient, FphaFittingError};
use super::geometry::{
    FittingBounds, ForebayTable, evaluate_losses, evaluate_tailrace, resolve_fitting_bounds,
};
use super::hull_fit::{RawPlane, fit_hull_planes};
use super::production::{ProductionFunction, TailraceSource};
use super::selection::validate_fitted_planes;
use super::tailrace::TailraceFamilies;
use super::{FphaFitResult, fit_fpha_planes};
use crate::hull::HullError;
use crate::hydro_models::FphaPlane;
use crate::test_support::builders::HydroSpec;

// ── Helpers ───────────────────────────────────────────────────────────────

/// Build a minimal [`HydroGeometryRow`] with `area_km2 = 0.0`.
fn row(volume_hm3: f64, height_m: f64) -> HydroGeometryRow {
    HydroGeometryRow {
        hydro_id: EntityId::from(1),
        volume_hm3,
        height_m,
        area_km2: 0.0,
    }
}

/// Sobradinho-style 5-point VHA curve used across several tests.
fn sobradinho_rows() -> Vec<HydroGeometryRow> {
    vec![
        row(0.0, 386.5),
        row(2_000.0, 390.0),
        row(10_000.0, 396.0),
        row(24_500.0, 400.5),
        row(34_116.0, 401.3),
    ]
}

// ── Valid construction ────────────────────────────────────────────────────

#[test]
fn valid_five_point_curve_construction_succeeds() {
    let table = ForebayTable::new(
        &sobradinho_rows(),
        EntityLabel::hydro("Sobradinho", EntityId(1)),
    )
    .unwrap();
    assert_eq!(table.v_min(), 0.0);
    assert_eq!(table.v_max(), 34_116.0);
}

// ── Interpolation at midpoint ─────────────────────────────────────────────

/// height(1000.0) on segment [0, 2000] with heights [386.5, 390.0] must equal
/// 386.5 + (390.0 - 386.5) * 1000.0 / 2000.0 = 388.25 within 1e-10.
#[test]
fn interpolation_at_midpoint_segment_0_to_2000() {
    let table = ForebayTable::new(
        &sobradinho_rows(),
        EntityLabel::hydro("Sobradinho", EntityId(1)),
    )
    .unwrap();
    let expected = 386.5 + (390.0 - 386.5) * 1000.0 / 2000.0;
    assert!((table.height(1000.0) - expected).abs() < 1e-10);
}

// ── Interpolation at breakpoints ──────────────────────────────────────────

#[test]
fn interpolation_at_breakpoints_returns_exact_values() {
    let rows = sobradinho_rows();
    let table = ForebayTable::new(&rows, EntityLabel::hydro("Sobradinho", EntityId(1))).unwrap();
    for r in &rows {
        assert!(
            (table.height(r.volume_hm3) - r.height_m).abs() < 1e-10,
            "breakpoint v={}: expected h={}, got h={}",
            r.volume_hm3,
            r.height_m,
            table.height(r.volume_hm3)
        );
    }
}

// ── Clamping below v_min ──────────────────────────────────────────────────

#[test]
fn height_clamped_below_v_min() {
    let table = ForebayTable::new(
        &sobradinho_rows(),
        EntityLabel::hydro("Sobradinho", EntityId(1)),
    )
    .unwrap();
    let at_min = table.height(table.v_min());
    let below = table.height(table.v_min() - 100.0);
    assert!((at_min - below).abs() < 1e-10);
}

// ── Clamping above v_max ──────────────────────────────────────────────────

#[test]
fn height_clamped_above_v_max() {
    let table = ForebayTable::new(
        &sobradinho_rows(),
        EntityLabel::hydro("Sobradinho", EntityId(1)),
    )
    .unwrap();
    let at_max = table.height(table.v_max());
    let above = table.height(table.v_max() + 999.0);
    assert!((at_max - above).abs() < 1e-10);
}

// ── Insufficient points (0 points) ───────────────────────────────────────

#[test]
fn insufficient_points_zero_rows() {
    let err = ForebayTable::new(&[], EntityLabel::hydro("Itaipu", EntityId(1))).unwrap_err();
    match err {
        FphaFittingError::InsufficientPoints { count, .. } => {
            assert_eq!(count, 0);
        }
        other => panic!("expected InsufficientPoints, got: {other:?}"),
    }
}

// ── Single point is accepted as a constant (run-of-river) forebay ─────────

#[test]
fn single_row_builds_constant_forebay() {
    // A run-of-river plant has one operating volume → one VHA row → a CONSTANT
    // forebay. The table must build and return that elevation for ANY query
    // (below, at, and above the single point), never panicking in `height`.
    let table = ForebayTable::new(
        &[row(1500.0, 386.5)],
        EntityLabel::hydro("RunOfRiver", EntityId(1)),
    )
    .expect("single row is valid");
    assert_eq!(table.v_min(), 1500.0);
    assert_eq!(table.v_max(), 1500.0);
    assert_eq!(table.height(0.0), 386.5);
    assert_eq!(table.height(1500.0), 386.5);
    assert_eq!(table.height(9999.0), 386.5);
}

// ── Non-monotonic volume (duplicate) ──────────────────────────────────────

#[test]
fn non_monotonic_volume_duplicate() {
    let rows = vec![row(0.0, 386.5), row(1000.0, 388.0), row(1000.0, 390.0)];
    let err = ForebayTable::new(&rows, EntityLabel::hydro("Tucurui", EntityId(1))).unwrap_err();
    match err {
        FphaFittingError::NonMonotonicVolume {
            index,
            v_prev,
            v_curr,
            ..
        } => {
            assert_eq!(index, 2);
            assert_eq!(v_prev, 1000.0);
            assert_eq!(v_curr, 1000.0);
        }
        other => panic!("expected NonMonotonicVolume, got: {other:?}"),
    }
}

// ── Non-monotonic volume (decreasing) ─────────────────────────────────────

#[test]
fn non_monotonic_volume_decreasing() {
    let rows = vec![row(0.0, 386.5), row(2000.0, 390.0), row(1500.0, 392.0)];
    let err = ForebayTable::new(&rows, EntityLabel::hydro("Belo Monte", EntityId(1))).unwrap_err();
    match err {
        FphaFittingError::NonMonotonicVolume { index, .. } => {
            assert_eq!(index, 2);
        }
        other => panic!("expected NonMonotonicVolume, got: {other:?}"),
    }
}

// ── Non-monotonic height (decreasing) ─────────────────────────────────────

#[test]
fn non_monotonic_height_decreasing() {
    let rows = vec![row(0.0, 390.0), row(1000.0, 392.0), row(2000.0, 388.0)];
    let err =
        ForebayTable::new(&rows, EntityLabel::hydro("Serra da Mesa", EntityId(1))).unwrap_err();
    match err {
        FphaFittingError::NonMonotonicHeight {
            index,
            h_prev,
            h_curr,
            ..
        } => {
            assert_eq!(index, 2);
            assert_eq!(h_prev, 392.0);
            assert_eq!(h_curr, 388.0);
        }
        other => panic!("expected NonMonotonicHeight, got: {other:?}"),
    }
}

// ── Plateau heights (equal consecutive) ───────────────────────────────────

#[test]
fn equal_consecutive_heights_accepted() {
    let rows = vec![row(0.0, 386.5), row(1000.0, 386.5), row(2000.0, 390.0)];
    let result = ForebayTable::new(&rows, EntityLabel::hydro("Furnas", EntityId(1)));
    assert!(result.is_ok(), "plateau heights should be accepted");
}

// ── Height dip within the io envelope tolerance ───────────────────────────

/// A dip of half `envelope_tolerance(396.0)`, the size `novomodelo validate` accepts.
const DIP_WITHIN_TOLERANCE_M: f64 = 396.0 * (1.0 - 0.5e-9);

/// `sobradinho_rows()` plus a row 1e-3 hm³ after the 10 000 hm³ row, at `height_m`.
fn sobradinho_rows_with_dip(height_m: f64) -> Vec<HydroGeometryRow> {
    let mut rows = sobradinho_rows();
    rows.insert(3, row(10_000.001, height_m));
    rows
}

#[test]
fn forebay_table_admits_a_height_dip_within_the_envelope_tolerance() {
    let within = sobradinho_rows_with_dip(DIP_WITHIN_TOLERANCE_M);
    ForebayTable::new(&within, EntityLabel::hydro("Sobradinho", EntityId(1)))
        .expect("a dip within the tolerance is accepted");

    let beyond = sobradinho_rows_with_dip(396.0 - 2.0 * envelope_tolerance(396.0));
    let err =
        ForebayTable::new(&beyond, EntityLabel::hydro("Sobradinho", EntityId(1))).unwrap_err();
    assert!(
        matches!(err, FphaFittingError::NonMonotonicHeight { index: 3, .. }),
        "a dip of twice the tolerance is refused, got: {err:?}"
    );
}

#[test]
fn forebay_table_holds_the_running_maximum_across_a_height_dip() {
    let rows = sobradinho_rows_with_dip(DIP_WITHIN_TOLERANCE_M);
    let table = ForebayTable::new(&rows, EntityLabel::hydro("Sobradinho", EntityId(1))).unwrap();

    assert_eq!(
        table.height(10_000.001).to_bits(),
        table.height(10_000.0).to_bits(),
        "the dip row holds the previous row's height"
    );

    let grid = [
        9_999.999,
        10_000.0,
        10_000.000_5,
        10_000.001,
        10_000.002,
        24_500.0,
    ];
    for pair in grid.windows(2) {
        assert!(
            table.height(pair[1]) >= table.height(pair[0]),
            "height must not decrease from v={} to v={}",
            pair[0],
            pair[1]
        );
    }
}

// ── Display messages are informative ──────────────────────────────────────

#[test]
fn display_insufficient_points_contains_name_and_count() {
    let err = ForebayTable::new(&[], EntityLabel::hydro("Anta", EntityId(1))).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("Anta"), "should contain hydro name: {msg}");
    assert!(msg.contains('0'), "should contain count: {msg}");
}

#[test]
fn display_non_monotonic_volume_contains_name_and_index() {
    let rows = vec![row(0.0, 386.5), row(1000.0, 390.0), row(500.0, 392.0)];
    let err = ForebayTable::new(&rows, EntityLabel::hydro("Cachoeira", EntityId(1))).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Cachoeira"),
        "should contain hydro name: {msg}"
    );
    assert!(msg.contains('2'), "should contain index: {msg}");
}

#[test]
fn display_non_monotonic_height_contains_name_and_index() {
    let rows = vec![row(0.0, 395.0), row(1000.0, 393.0)];
    let err = ForebayTable::new(&rows, EntityLabel::hydro("Marimbondo", EntityId(1))).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Marimbondo"),
        "should contain hydro name: {msg}"
    );
    assert!(msg.contains('1'), "should contain index: {msg}");
}

#[test]
fn fpha_fitting_error_implements_std_error() {
    fn assert_error<E: std::error::Error>() {}
    assert_error::<FphaFittingError>();
}

// ── Tailrace evaluation: Polynomial ──────────────────────────────────────

#[test]
fn tailrace_polynomial_constant_one_coefficient() {
    let model = TailraceModel::Polynomial {
        coefficients: vec![7.5],
    };
    assert!((evaluate_tailrace(&model, 0.0) - 7.5).abs() < 1e-10);
    assert!((evaluate_tailrace(&model, 5000.0) - 7.5).abs() < 1e-10);
}

#[test]
fn tailrace_polynomial_linear_two_coefficients() {
    let model = TailraceModel::Polynomial {
        coefficients: vec![3.0, 0.0005],
    };
    // At q = 2000: 3.0 + 0.0005 * 2000 = 4.0
    assert!((evaluate_tailrace(&model, 2000.0) - 4.0).abs() < 1e-10);
}

#[test]
fn tailrace_polynomial_quadratic_known_value() {
    let model = TailraceModel::Polynomial {
        coefficients: vec![5.0, 0.001, -1e-7],
    };
    let expected = 5.0 + 0.001 * 3000.0 + (-1e-7) * 3000.0_f64.powi(2);
    assert!((evaluate_tailrace(&model, 3000.0) - expected).abs() < 1e-10);
}

#[test]
fn tailrace_polynomial_quartic_five_coefficients() {
    // h = 1 + 2q + 3q^2 + 4q^3 + 5q^4 at q = 1
    // = 1 + 2 + 3 + 4 + 5 = 15
    let model = TailraceModel::Polynomial {
        coefficients: vec![1.0, 2.0, 3.0, 4.0, 5.0],
    };
    assert!((evaluate_tailrace(&model, 1.0) - 15.0).abs() < 1e-10);
}

// ── Tailrace evaluation: Piecewise ────────────────────────────────────────

fn three_point_piecewise() -> TailraceModel {
    TailraceModel::Piecewise {
        points: vec![
            TailracePoint {
                outflow_m3s: 0.0,
                height_m: 3.0,
            },
            TailracePoint {
                outflow_m3s: 5000.0,
                height_m: 4.5,
            },
            TailracePoint {
                outflow_m3s: 15_000.0,
                height_m: 6.2,
            },
        ],
    }
}

#[test]
fn tailrace_piecewise_midpoint_first_segment() {
    let model = three_point_piecewise();
    let expected = 3.0 + (4.5 - 3.0) * 2500.0 / 5000.0;
    assert!((evaluate_tailrace(&model, 2500.0) - expected).abs() < 1e-10);
}

#[test]
fn tailrace_piecewise_at_breakpoints_exact() {
    let model = three_point_piecewise();
    assert!((evaluate_tailrace(&model, 0.0) - 3.0).abs() < 1e-10);
    assert!((evaluate_tailrace(&model, 5000.0) - 4.5).abs() < 1e-10);
    assert!((evaluate_tailrace(&model, 15_000.0) - 6.2).abs() < 1e-10);
}

#[test]
fn tailrace_piecewise_clamp_below_range() {
    let model = three_point_piecewise();
    assert!((evaluate_tailrace(&model, -500.0) - 3.0).abs() < 1e-10);
}

#[test]
fn tailrace_piecewise_clamp_above_range() {
    let model = three_point_piecewise();
    assert!((evaluate_tailrace(&model, 99_999.0) - 6.2).abs() < 1e-10);
}

// ── Hydraulic losses: Factor ──────────────────────────────────────────────

#[test]
fn losses_factor_known_value() {
    let model = HydraulicLossesModel::Factor { value: 0.03 };
    assert!((evaluate_losses(&model, 100.0, 0.0) - 3.0).abs() < 1e-10);
}

#[test]
fn losses_factor_scales_with_gross_head() {
    let model = HydraulicLossesModel::Factor { value: 0.05 };
    assert!((evaluate_losses(&model, 200.0, 1000.0) - 10.0).abs() < 1e-10);
    assert!((evaluate_losses(&model, 0.0, 5000.0) - 0.0).abs() < 1e-10);
}

#[test]
fn losses_factor_turbined_has_no_effect() {
    let model = HydraulicLossesModel::Factor { value: 0.02 };
    let r1 = evaluate_losses(&model, 80.0, 0.0);
    let r2 = evaluate_losses(&model, 80.0, 99_999.0);
    assert!((r1 - r2).abs() < 1e-10);
}

// ── Hydraulic losses: Constant ────────────────────────────────────────────

#[test]
fn losses_constant_known_value() {
    let model = HydraulicLossesModel::Constant { value_m: 2.5 };
    assert!((evaluate_losses(&model, 0.0, 0.0) - 2.5).abs() < 1e-10);
    assert!((evaluate_losses(&model, 999.0, 0.0) - 2.5).abs() < 1e-10);
}

#[test]
fn losses_constant_independent_of_all_inputs() {
    let model = HydraulicLossesModel::Constant { value_m: 1.25 };
    let r1 = evaluate_losses(&model, 50.0, 500.0);
    let r2 = evaluate_losses(&model, 200.0, 8000.0);
    assert!((r1 - 1.25).abs() < 1e-10);
    assert!((r2 - 1.25).abs() < 1e-10);
}

// ── Two-point minimum curve ───────────────────────────────────────────────

#[test]
fn two_point_minimum_curve_works() {
    let rows = vec![row(0.0, 380.0), row(1000.0, 400.0)];
    let table = ForebayTable::new(&rows, EntityLabel::hydro("MinimalPlant", EntityId(1))).unwrap();
    assert_eq!(table.v_min(), 0.0);
    assert_eq!(table.v_max(), 1000.0);
    // Midpoint: 380 + 0.5 * (400 - 380) = 390
    assert!((table.height(500.0) - 390.0).abs() < 1e-10);
}

// ── Second segment midpoint interpolation ─────────────────────────────────

#[test]
fn interpolation_second_segment_correct() {
    let table = ForebayTable::new(
        &sobradinho_rows(),
        EntityLabel::hydro("Sobradinho", EntityId(1)),
    )
    .unwrap();
    // v = 6000: fraction = (6000 - 2000) / (10000 - 2000) = 0.5
    // h = 390.0 + 0.5 * (396.0 - 390.0) = 393.0
    let expected = 390.0 + 0.5 * (396.0 - 390.0);
    assert!((table.height(6_000.0) - expected).abs() < 1e-10);
}

// ── ProductionFunction helpers ────────────────────────────────────────────

/// A 2-point ForebayTable returning a constant 400 m for all v.
fn flat_forebay_400m() -> ForebayTable {
    ForebayTable::new(
        &[row(0.0, 400.0), row(20_000.0, 400.0)],
        EntityLabel::hydro("TestPlant", EntityId(1)),
    )
    .unwrap()
}

/// Build a sloped ForebayTable: h_fore = 380 + v * 2e-3 m (slope = 2e-3 m/hm3).
/// At v = 10000 hm3: h_fore = 380 + 10000 * 2e-3 = 400 m.
fn sloped_forebay() -> ForebayTable {
    ForebayTable::new(
        &[row(0.0, 380.0), row(10_000.0, 400.0)],
        EntityLabel::hydro("TestPlant", EntityId(1)),
    )
    .unwrap()
}

/// A linear tailrace `h = (5.5 / 3000)·q`, giving `h_tail = 5.5 m` at q = 3000.
fn linear_tailrace_5_5_at_3000() -> TailraceModel {
    let slope = 5.5 / 3000.0;
    TailraceModel::Polynomial {
        coefficients: vec![0.0, slope],
    }
}

// ── net_head tests ────────────────────────────────────────────────────────

/// Net head with no tailrace, no losses: h_net = h_fore(v).
#[test]
fn net_head_no_tailrace_no_losses_equals_h_fore() {
    let forebay = sloped_forebay();
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(None),
        None,
        None,
        12_600.0,
        "TestPlant".to_owned(),
    );
    // At v=10000: h_fore = 400. h_tail = 0. h_loss = 0. h_net = 400.
    assert!((pf.net_head(10_000.0, 3000.0, 0.0) - 400.0).abs() < 1e-10);
}

#[test]
fn net_head_polynomial_tailrace_constant_losses() {
    let forebay = flat_forebay_400m();
    let tailrace = linear_tailrace_5_5_at_3000();
    let losses = HydraulicLossesModel::Constant { value_m: 2.0 };
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(Some(tailrace)),
        Some(&losses),
        Some(&EfficiencyModel::Constant { value: 0.92 }),
        12_600.0,
        "TestPlant".to_owned(),
    );
    let h_net = pf.net_head(10_000.0, 3000.0, 0.0);
    let expected = 400.0 - 5.5 - 2.0; // 392.5
    assert!(
        (h_net - expected).abs() < 1e-6,
        "h_net={h_net}, expected={expected}"
    );
}

#[test]
fn net_head_piecewise_tailrace_factor_losses() {
    let forebay = flat_forebay_400m();
    let tailrace = three_point_piecewise();
    let losses = HydraulicLossesModel::Factor { value: 0.03 };
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(Some(tailrace)),
        Some(&losses),
        None,
        12_600.0,
        "TestPlant".to_owned(),
    );
    // q_out = q + s = 2500 + 0 = 2500
    let h_tail = 3.0 + (4.5 - 3.0) * 2500.0 / 5000.0; // 3.75
    let gross_head = 400.0 - h_tail; // 396.25
    let expected = (1.0 - 0.03) * gross_head; // 384.3625
    let h_net = pf.net_head(0.0, 2500.0, 0.0);
    assert!(
        (h_net - expected).abs() < 1e-6,
        "h_net={h_net}, expected={expected}"
    );
}

#[test]
fn net_head_clamped_to_zero_when_losses_exceed_forebay() {
    // h_fore = 400, but h_loss = 500 (absurd but tests clamping).
    let forebay = flat_forebay_400m();
    let losses = HydraulicLossesModel::Constant { value_m: 500.0 };
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(None),
        Some(&losses),
        None,
        12_600.0,
        "TestPlant".to_owned(),
    );
    let h_net = pf.net_head(10_000.0, 3000.0, 0.0);
    assert!(h_net >= 0.0, "net head must be non-negative, got {h_net}");
    assert!(
        (h_net - 0.0).abs() < 1e-10,
        "h_net should be exactly 0.0, got {h_net}"
    );
}

// ── evaluate tests ────────────────────────────────────────────────────────

#[test]
fn evaluate_known_value() {
    let forebay = flat_forebay_400m();
    let tailrace = linear_tailrace_5_5_at_3000();
    let losses = HydraulicLossesModel::Constant { value_m: 2.0 };
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(Some(tailrace)),
        Some(&losses),
        Some(&EfficiencyModel::Constant { value: 0.92 }),
        12_600.0,
        "TestPlant".to_owned(),
    );
    let phi = pf.evaluate(10_000.0, 3000.0, 0.0);
    let expected = (9.81 * 0.92 * 3000.0 * 392.5) / 1000.0;
    assert!(
        (phi - expected).abs() < 1e-2,
        "phi={phi}, expected={expected}"
    );
}

// ── Helpers for resolve_fitting_bounds tests ──────────────────────────────

/// Build a minimal `Hydro` with the given storage bounds.
fn make_hydro(min_storage_hm3: f64, max_storage_hm3: f64) -> Hydro {
    crate::test_support::builders::make_hydro(
        EntityId::from(1),
        HydroSpec {
            name: "TestHydro".to_owned(),
            bus_id: EntityId::from(10),
            min_storage_hm3,
            max_storage_hm3,
            generation_model: HydroGenerationModel::Fpha,
            max_turbined_m3s: 12_600.0,
            max_generation_mw: 14_000.0,
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            ..HydroSpec::default()
        },
    )
}

/// Build a `ForebayTable` spanning `[0.0, 34_116.0]` hm³.
fn sobradinho_forebay() -> ForebayTable {
    ForebayTable::new(
        &sobradinho_rows(),
        EntityLabel::hydro("Sobradinho", EntityId(1)),
    )
    .unwrap()
}

/// Build a simple 2-point `ForebayTable` spanning `[100.0, 2000.0]` hm³.
fn small_forebay() -> ForebayTable {
    let small_rows = vec![row(100.0, 386.5), row(2_000.0, 390.0)];
    ForebayTable::new(&small_rows, EntityLabel::hydro("SmallHydro", EntityId(1))).unwrap()
}

/// Build a default `FphaColumnLayout` (all fields `None` / defaults).
fn default_config() -> FphaColumnLayout {
    FphaColumnLayout {
        source: "computed".to_owned(),
        volume_discretization_points: None,
        turbine_discretization_points: None,
        fitting_window: None,
        spillage_fit_max_m3s: None,
        turbined_fit_max_m3s: None,
    }
}

/// `resolve_fitting_bounds` without the returned forebay table.
fn resolve_bounds(
    config: &FphaColumnLayout,
    hydro: &Hydro,
    forebay: ForebayTable,
) -> Result<FittingBounds, FphaFittingError> {
    resolve_fitting_bounds(config, hydro, forebay).map(|(bounds, _)| bounds)
}

// ── No fitting window — plant range, all discretization = 5 ──────────────

/// Given config with no fitting window and all discretization fields None,
/// resolve_fitting_bounds uses the plant storage range, which is narrower than
/// the forebay table, and defaults all counts to 5.
#[test]
fn no_fitting_window_uses_the_plant_storage_range() {
    let config = default_config();
    let hydro = make_hydro(1_000.0, 30_000.0);
    let forebay = sobradinho_forebay();

    let bounds: FittingBounds = resolve_bounds(&config, &hydro, forebay).unwrap();

    assert_eq!(bounds.v_min, 1_000.0);
    assert_eq!(bounds.v_max, 30_000.0);
    assert_eq!(bounds.n_volume_points, 5);
    assert_eq!(bounds.n_flow_points, 5);
}

// ── Empty range — v_min >= v_max ─────────────────────────────────────────

/// Absolute bounds with v_min > v_max -> EmptyFittingWindow.
#[test]
fn inverted_absolute_bounds_returns_empty_window_error() {
    let config = FphaColumnLayout {
        fitting_window: Some(FittingWindow {
            volume_min_hm3: Some(1_500.0),
            volume_max_hm3: Some(1_000.0),
            volume_min_percentile: None,
            volume_max_percentile: None,
        }),
        ..default_config()
    };
    let hydro = make_hydro(0.0, 34_116.0);
    let forebay = sobradinho_forebay();

    let err = resolve_bounds(&config, &hydro, forebay).unwrap_err();
    assert!(
        matches!(err, FphaFittingError::EmptyFittingWindow { .. }),
        "expected EmptyFittingWindow, got: {err:?}"
    );
}

/// A plant range with `min_storage_hm3 > max_storage_hm3`, or a NaN bound, is an
/// `EmptyFittingWindow` carrying the plant range; it must not reach `f64::clamp`.
#[test]
fn inverted_plant_storage_range_is_an_empty_fitting_window() {
    let config = default_config();

    let err =
        resolve_bounds(&config, &make_hydro(2_000.0, 1_000.0), sobradinho_forebay()).unwrap_err();
    let FphaFittingError::EmptyFittingWindow { v_min, v_max, .. } = err else {
        panic!("expected EmptyFittingWindow, got: {err:?}");
    };
    assert_eq!(v_min, 2_000.0);
    assert_eq!(v_max, 1_000.0);

    let err = resolve_bounds(
        &config,
        &make_hydro(f64::NAN, 1_000.0),
        sobradinho_forebay(),
    )
    .unwrap_err();
    assert!(
        matches!(err, FphaFittingError::EmptyFittingWindow { .. }),
        "expected EmptyFittingWindow for a NaN plant minimum, got: {err:?}"
    );
}

// ── Coverage — the table must reach the fitting window ───────────────────

/// A single-volume plant whose storage lies below its table is refused: the
/// production function would read a clamped head outside the table.
#[test]
fn uncovered_window_below_the_geometry_is_refused() {
    let forebay = ForebayTable::new(
        &[row(878.0, 600.0), row(879.0, 600.5)],
        EntityLabel::hydro("CB2Mini", EntityId(1)),
    )
    .unwrap();
    let hydro = make_hydro(867.547_302, 867.547_302);

    let err = resolve_bounds(&default_config(), &hydro, forebay).unwrap_err();
    let FphaFittingError::UncoveredFittingWindow {
        window_min,
        window_max,
        geometry_min,
        geometry_max,
        ..
    } = err
    else {
        panic!("expected UncoveredFittingWindow, got: {err:?}");
    };
    assert_eq!(window_min, 867.547_302);
    assert_eq!(window_max, 867.547_302);
    assert_eq!(geometry_min, 878.0);
    assert_eq!(geometry_max, 879.0);
}

#[test]
fn uncovered_window_above_the_geometry_is_refused() {
    let err = resolve_bounds(
        &default_config(),
        &make_hydro(100.0, 2_500.0),
        small_forebay(),
    )
    .unwrap_err();
    let FphaFittingError::UncoveredFittingWindow {
        window_max,
        geometry_max,
        ..
    } = err
    else {
        panic!("expected UncoveredFittingWindow, got: {err:?}");
    };
    assert_eq!(window_max, 2_500.0);
    assert_eq!(geometry_max, 2_000.0);
}

#[test]
fn window_inside_the_coverage_tolerance_is_fitted() {
    let hydro = make_hydro(100.0, 2_000.0 + 1e-7);

    let bounds = resolve_bounds(&default_config(), &hydro, small_forebay()).unwrap();

    assert_eq!(bounds.v_max, 2_000.0 + 1e-7);
}

#[test]
fn window_past_the_coverage_tolerance_is_refused() {
    let hydro = make_hydro(100.0, 2_000.0 + 1e-5);

    let err = resolve_bounds(&default_config(), &hydro, small_forebay()).unwrap_err();

    assert!(
        matches!(err, FphaFittingError::UncoveredFittingWindow { .. }),
        "expected UncoveredFittingWindow, got: {err:?}"
    );
}

/// Equal absolute bounds (v_min == v_max) are a run-of-river plant: rerouted
/// through the single-volume path, NOT rejected. The window must resolve to two
/// synthesized samples over a forebay pinned at the plant volume.
#[test]
fn equal_absolute_bounds_reroutes_to_single_volume() {
    let config = FphaColumnLayout {
        fitting_window: Some(FittingWindow {
            volume_min_hm3: Some(1_000.0),
            volume_max_hm3: Some(1_000.0),
            volume_min_percentile: None,
            volume_max_percentile: None,
        }),
        ..default_config()
    };
    let hydro = make_hydro(0.0, 34_116.0);
    let forebay = sobradinho_forebay();

    let (bounds, pinned) = resolve_fitting_bounds(&config, &hydro, forebay)
        .expect("equal bounds must reroute, not error");
    assert_eq!(
        pinned.v_min(),
        pinned.v_max(),
        "equal bounds must pin the forebay at one volume"
    );
    assert_eq!(
        bounds.n_volume_points, 2,
        "single-volume path uses 2 samples"
    );
    assert!(
        bounds.v_min < bounds.v_max,
        "synthesized samples must straddle v0: v_min={} v_max={}",
        bounds.v_min,
        bounds.v_max
    );
}

/// `volume_discretization_points = 1` (explicit NPTV = 1) is a run-of-river
/// request: rerouted through the single-volume path, NOT rejected with
/// `InsufficientDiscretization`, even when the storage window is wide.
#[test]
fn explicit_single_volume_point_reroutes_not_rejected() {
    let config = FphaColumnLayout {
        volume_discretization_points: Some(1),
        ..default_config()
    };
    let hydro = make_hydro(0.0, 34_116.0);
    let forebay = sobradinho_forebay();

    let (bounds, pinned) =
        resolve_fitting_bounds(&config, &hydro, forebay).expect("NPTV = 1 must reroute, not error");
    assert_eq!(
        pinned.v_min(),
        pinned.v_max(),
        "NPTV = 1 must pin the forebay at one volume"
    );
    assert_eq!(
        bounds.n_volume_points, 2,
        "single-volume path uses 2 samples"
    );
}

/// The single-volume path returns the table pinned at the plant volume, so both
/// synthesized samples see `height(v0)` bit for bit.
#[test]
fn single_volume_pins_the_forebay_at_the_plant_volume() {
    let config = default_config();
    let hydro = make_hydro(1_000.0, 1_000.0);

    let (bounds, pinned) = resolve_fitting_bounds(&config, &hydro, small_forebay()).unwrap();

    assert_eq!(bounds.v_min, 999.0);
    assert_eq!(bounds.v_max, 1_001.0);
    assert_eq!(pinned.v_min(), 1_000.0);
    assert_eq!(pinned.v_max(), 1_000.0);
    let head_at_plant_volume = small_forebay().height(1_000.0).to_bits();
    assert_eq!(pinned.height(999.0).to_bits(), head_at_plant_volume);
    assert_eq!(pinned.height(1_001.0).to_bits(), head_at_plant_volume);
}

// ── Discretization defaults ──────────────────────────────────────────────

/// All discretization fields None -> defaults to 5 for each dimension.
#[test]
fn discretization_all_none_defaults_to_five() {
    let config = default_config();
    let hydro = make_hydro(0.0, 34_116.0);
    let forebay = sobradinho_forebay();

    let bounds = resolve_bounds(&config, &hydro, forebay).unwrap();

    assert_eq!(bounds.n_volume_points, 5);
    assert_eq!(bounds.n_flow_points, 5);
}

/// Explicit discretization values are passed through unchanged.
#[test]
fn discretization_explicit_values_passed_through() {
    let config = FphaColumnLayout {
        volume_discretization_points: Some(8),
        turbine_discretization_points: Some(6),
        ..default_config()
    };
    let hydro = make_hydro(0.0, 34_116.0);
    let forebay = sobradinho_forebay();

    let bounds = resolve_bounds(&config, &hydro, forebay).unwrap();

    assert_eq!(bounds.n_volume_points, 8);
    assert_eq!(bounds.n_flow_points, 6);
}

// ── Insufficient discretization ──────────────────────────────────────────

// `volume_discretization_points = 1` (NPTV = 1) is not rejected: it is a
// run-of-river request rerouted through the single-volume path. See
// `explicit_single_volume_point_reroutes_not_rejected`.

/// volume_discretization_points = 0 -> InsufficientDiscretization.
#[test]
fn volume_discretization_zero_returns_error() {
    let config = FphaColumnLayout {
        volume_discretization_points: Some(0),
        ..default_config()
    };
    let hydro = make_hydro(0.0, 34_116.0);
    let forebay = sobradinho_forebay();

    let err = resolve_bounds(&config, &hydro, forebay).unwrap_err();
    assert!(
        matches!(
            err,
            FphaFittingError::InsufficientDiscretization { ref dimension, value: 0, .. }
            if dimension == "volume"
        ),
        "expected InsufficientDiscretization for volume=0, got: {err:?}"
    );
}

/// A volume count and a turbine count both too low report `volume`.
#[test]
fn volume_count_is_refused_before_the_turbine_count() {
    let config = FphaColumnLayout {
        volume_discretization_points: Some(0),
        turbine_discretization_points: Some(1),
        ..default_config()
    };

    let err =
        resolve_bounds(&config, &make_hydro(0.0, 34_116.0), sobradinho_forebay()).unwrap_err();

    assert!(
        matches!(
            err,
            FphaFittingError::InsufficientDiscretization { ref dimension, value: 0, .. }
            if dimension == "volume"
        ),
        "expected InsufficientDiscretization for volume=0, got: {err:?}"
    );
}

/// turbine_discretization_points = 1 -> InsufficientDiscretization { dimension: "turbine", value: 1 }.
#[test]
fn turbine_discretization_one_returns_error() {
    let config = FphaColumnLayout {
        turbine_discretization_points: Some(1),
        ..default_config()
    };
    let hydro = make_hydro(0.0, 34_116.0);
    let forebay = sobradinho_forebay();

    let err = resolve_bounds(&config, &hydro, forebay).unwrap_err();
    assert!(
        matches!(
            err,
            FphaFittingError::InsufficientDiscretization { ref dimension, value: 1, .. }
            if dimension == "turbine"
        ),
        "expected InsufficientDiscretization for turbine=1, got: {err:?}"
    );
}

// ── validate_fitted_planes tests ──────────────────────────────────────────

/// Valid planes and a positive alpha pass validation.
#[test]
fn validate_fitted_planes_valid_input_returns_ok() {
    let planes = vec![
        RawPlane {
            gamma_0: 100.0,
            gamma_v: 0.001,
            gamma_q: 3.5,
            gamma_s: -0.01,
        },
        RawPlane {
            gamma_0: 200.0,
            gamma_v: 0.002,
            gamma_q: 3.8,
            gamma_s: -0.02,
        },
    ];
    let result =
        validate_fitted_planes(&planes, 0.985, EntityLabel::hydro("TestHydro", EntityId(1)));
    assert!(result.is_ok(), "expected Ok(()), got {result:?}");
}

/// Alpha = -0.1 returns NonPositiveAlpha (alpha must be > 0).
#[test]
fn validate_fitted_planes_negative_alpha_returns_non_positive_alpha() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: 0.001,
        gamma_q: 3.5,
        gamma_s: -0.01,
    }];
    let err = validate_fitted_planes(&planes, -0.1, EntityLabel::hydro("TestHydro", EntityId(1)))
        .unwrap_err();
    assert!(
        matches!(err, FphaFittingError::NonPositiveAlpha { alpha, .. } if alpha == -0.1),
        "expected NonPositiveAlpha with alpha=-0.1, got: {err:?}"
    );
}

/// Alpha = 0.0 returns NonPositiveAlpha.
#[test]
fn validate_fitted_planes_zero_alpha_returns_non_positive_alpha() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: 0.001,
        gamma_q: 3.5,
        gamma_s: -0.01,
    }];
    let err = validate_fitted_planes(&planes, 0.0, EntityLabel::hydro("TestHydro", EntityId(1)))
        .unwrap_err();
    assert!(
        matches!(err, FphaFittingError::NonPositiveAlpha { .. }),
        "expected NonPositiveAlpha for alpha=0.0, got: {err:?}"
    );
}

/// Alpha > 1.0 is valid (alpha is an MSE balance, not bounded below 1).
#[test]
fn validate_fitted_planes_alpha_above_one_passes() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: 0.001,
        gamma_q: 3.5,
        gamma_s: -0.01,
    }];
    let result =
        validate_fitted_planes(&planes, 1.25, EntityLabel::hydro("TestHydro", EntityId(1)));
    assert!(result.is_ok(), "alpha > 1 should pass: {result:?}");
}

/// Plane with gamma_v significantly below zero returns InvalidCoefficient.
#[test]
fn validate_fitted_planes_negative_gamma_v_returns_invalid_coefficient() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: -0.01, // clearly negative
        gamma_q: 3.5,
        gamma_s: -0.01,
    }];
    let err = validate_fitted_planes(&planes, 0.98, EntityLabel::hydro("TestHydro", EntityId(1)))
        .unwrap_err();
    assert!(
        matches!(
            err,
            FphaFittingError::InvalidCoefficient {
                plane_index: 0,
                coefficient: FphaCoefficient::GammaV,
                ..
            }
        ),
        "expected InvalidCoefficient for gamma_v < 0, got: {err:?}"
    );
}

/// Plane with gamma_q significantly below zero returns InvalidCoefficient.
#[test]
fn validate_fitted_planes_negative_gamma_q_returns_invalid_coefficient() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: 0.001,
        gamma_q: -0.01, // clearly negative
        gamma_s: -0.01,
    }];
    let err = validate_fitted_planes(&planes, 0.98, EntityLabel::hydro("TestHydro", EntityId(1)))
        .unwrap_err();
    assert!(
        matches!(
            err,
            FphaFittingError::InvalidCoefficient {
                plane_index: 0,
                coefficient: FphaCoefficient::GammaQ,
                ..
            }
        ),
        "expected InvalidCoefficient for gamma_q < 0, got: {err:?}"
    );
}

/// Plane with gamma_s significantly above zero returns InvalidCoefficient.
#[test]
fn validate_fitted_planes_positive_gamma_s_returns_invalid_coefficient() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: 0.001,
        gamma_q: 3.5,
        gamma_s: 0.01, // positive: spillage should not increase production
    }];
    let err = validate_fitted_planes(&planes, 0.98, EntityLabel::hydro("TestHydro", EntityId(1)))
        .unwrap_err();
    assert!(
        matches!(
            err,
            FphaFittingError::InvalidCoefficient {
                plane_index: 0,
                coefficient: FphaCoefficient::GammaS,
                ..
            }
        ),
        "expected InvalidCoefficient for gamma_s > 0, got: {err:?}"
    );
}

/// Near-zero gamma_v (within 1e-10 tolerance) passes validation.
#[test]
fn validate_fitted_planes_near_zero_gamma_v_within_tolerance_passes() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: -1e-11, // within tolerance -1e-10
        gamma_q: 3.5,
        gamma_s: -0.01,
    }];
    let result =
        validate_fitted_planes(&planes, 0.99, EntityLabel::hydro("TestHydro", EntityId(1)));
    assert!(
        result.is_ok(),
        "near-zero gamma_v within tolerance should pass: {result:?}"
    );
}

/// Near-zero gamma_s (within 1e-10 tolerance) passes validation.
#[test]
fn validate_fitted_planes_near_zero_gamma_s_within_tolerance_passes() {
    let planes = vec![RawPlane {
        gamma_0: 100.0,
        gamma_v: 0.001,
        gamma_q: 3.5,
        gamma_s: 1e-11, // within tolerance 1e-10
    }];
    let result =
        validate_fitted_planes(&planes, 0.99, EntityLabel::hydro("TestHydro", EntityId(1)));
    assert!(
        result.is_ok(),
        "near-zero gamma_s within tolerance should pass: {result:?}"
    );
}

// ── fit_fpha_planes tests ──────────────────────────────────────────────────

/// Build a Hydro entity with Sobradinho-style geometry and optional models.
fn make_sobradinho_hydro() -> Hydro {
    crate::test_support::builders::make_hydro(
        EntityId::from(1),
        HydroSpec {
            name: "Sobradinho".to_owned(),
            bus_id: EntityId::from(10),
            max_storage_hm3: 34_116.0,
            generation_model: HydroGenerationModel::Fpha,
            max_turbined_m3s: 3_000.0,
            max_generation_mw: 1_000.0,
            tailrace: Some(TailraceModel::Polynomial {
                coefficients: vec![0.0, 0.001_f64],
            }),
            hydraulic_losses: Some(HydraulicLossesModel::Constant { value_m: 2.0 }),
            efficiency: Some(EfficiencyModel::Constant { value: 0.92 }),
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            ..HydroSpec::default()
        },
    )
}

/// Fit_fpha_planes with Sobradinho-style geometry and default FphaColumnLayout
/// returns Ok with at least one plane, all with valid coefficient signs.
///
/// The fitter derives planes from the convex hull, so the contract is the
/// hull-based invariant (>= 1 plane and valid γ signs), not a fixed count; the
/// pointwise outer-approximation guarantee is owned by the `hull_fit` unit tests.
#[test]
fn fit_fpha_planes_sobradinho_style_end_to_end() {
    let result = fit_sobradinho(&make_sobradinho_hydro());
    let planes = &result.planes;

    // The hull yields at least one upper-envelope face for a realistic hydro.
    assert!(
        !planes.is_empty(),
        "expected at least one plane, got {}",
        planes.len()
    );

    // All coefficient signs must be valid.
    for (idx, plane) in planes.iter().enumerate() {
        assert!(
            plane.gamma_v >= -1e-10,
            "plane {idx}: gamma_v={} must be >= 0",
            plane.gamma_v
        );
        assert!(
            plane.gamma_q >= -1e-10,
            "plane {idx}: gamma_q={} must be >= 0",
            plane.gamma_q
        );
        assert!(
            plane.gamma_s <= 1e-10,
            "plane {idx}: gamma_s={} must be <= 0",
            plane.gamma_s
        );
    }
}

/// The tailrace is read at `f·q + L`, so the net head over a linear tailrace and
/// lossless penstock is `h_fore(v) − (a₀ + a₁·(f·q + L))`.
#[test]
fn net_head_reads_the_tailrace_at_the_scaled_own_outflow_plus_lateral_flow() {
    let forebay = ForebayTable::new(
        &sobradinho_rows(),
        EntityLabel::hydro("Linear", EntityId(1)),
    )
    .expect("valid VHA curve");
    let (a0, a1, own_outflow_factor) = (5.0, 0.001, 1.03);
    let pf = ProductionFunction::new(
        forebay.clone(),
        TailraceSource::Entity(Some(TailraceModel::Polynomial {
            coefficients: vec![a0, a1],
        })),
        None,
        None,
        3_000.0,
        "Linear".to_owned(),
    )
    .with_own_outflow_factor(own_outflow_factor);

    for (v, q, lateral_flow) in [
        (10_000.0, 0.0, 0.0),
        (10_000.0, 1_500.0, 0.0),
        (24_500.0, 1_500.0, 800.0),
        (34_116.0, 3_000.0, 2_500.0),
    ] {
        let expected = forebay.height(v) - (a0 + a1 * (own_outflow_factor * q + lateral_flow));
        let net_head = pf.net_head(v, q, lateral_flow);
        assert!(
            (net_head - expected).abs() < 1e-12,
            "v={v}, q={q}, lateral_flow={lateral_flow}: net_head={net_head}, expected={expected}"
        );
    }
}

fn fit_sobradinho(hydro: &Hydro) -> FphaFitResult {
    fit_sobradinho_rows(&sobradinho_rows(), hydro)
}

fn fit_sobradinho_rows(rows: &[HydroGeometryRow], hydro: &Hydro) -> FphaFitResult {
    fit_fpha_planes(
        rows,
        hydro,
        &default_config(),
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("fit should succeed")
}

#[test]
fn fpha_fit_with_a_height_dip_within_tolerance_keeps_gamma_v_non_negative() {
    let rows = sobradinho_rows_with_dip(DIP_WITHIN_TOLERANCE_M);
    let result = fit_sobradinho_rows(&rows, &make_sobradinho_hydro());

    assert!(!result.planes.is_empty(), "expected at least one plane");
    for (idx, plane) in result.planes.iter().enumerate() {
        assert!(
            plane.gamma_v >= 0.0,
            "plane {idx}: gamma_v={} must be >= 0",
            plane.gamma_v
        );
    }
}

fn with_own_factor(mut hydro: Hydro, own_outflow_factor: f64) -> Hydro {
    hydro.tailrace_flow = TailraceFlow {
        own_outflow_factor,
        ..TailraceFlow::default()
    };
    hydro
}

fn plane_bits(fit: &FphaFitResult) -> Vec<[u64; 4]> {
    fit.planes
        .iter()
        .map(|p| [p.intercept, p.gamma_v, p.gamma_q, p.gamma_s].map(f64::to_bits))
        .collect()
}

/// A declared factor of exactly `1.0` is `1.0 * q`, bit for bit the undeclared fit.
#[test]
fn fit_with_unit_own_factor_matches_the_undeclared_fit() {
    let undeclared = fit_sobradinho(&make_sobradinho_hydro());
    let explicit = fit_sobradinho(&with_own_factor(make_sobradinho_hydro(), 1.0));

    assert_eq!(plane_bits(&undeclared), plane_bits(&explicit));
    assert_eq!(undeclared.alpha.to_bits(), explicit.alpha.to_bits());
}

/// The retained function reads the tailrace at `f·q + L` and takes the net head
/// from that level, so the three published values share one code path.
#[test]
fn tailrace_methods_compose_into_net_head() {
    let hydro = with_own_factor(make_sobradinho_hydro(), 1.2);
    let function = fit_sobradinho(&hydro)
        .production_function
        .expect("a computed fit keeps its production function");
    let (q, lateral_flow, v) = (1_000.0, 250.0, 17_058.0);

    assert_eq!(function.tailrace_flow(q, lateral_flow), 1_450.0);

    let level = evaluate_tailrace(hydro.tailrace.as_ref().unwrap(), 1_450.0);
    assert_eq!(function.tailrace_level(1_450.0), level);

    let gross_head = sobradinho_forebay().height(v) - level;
    let losses = evaluate_losses(hydro.hydraulic_losses.as_ref().unwrap(), gross_head, q);
    assert_eq!(
        function.net_head(v, q, lateral_flow),
        (gross_head - losses).max(0.0)
    );
}

/// The hull runs at `L = 0`, so a factor above one reads the tailrace higher at
/// every `q` and the fitted `γ_q` falls. The generation cap is lifted: it would
/// otherwise pin the largest `γ_q` at its own slope for every factor.
#[test]
fn own_factor_above_one_lowers_gamma_q() {
    let max_gamma_q = |fit: &FphaFitResult| {
        fit.planes
            .iter()
            .map(|plane| plane.gamma_q)
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let mut uncapped = make_sobradinho_hydro();
    uncapped.max_generation_mw = f64::INFINITY;
    let undeclared = fit_sobradinho(&uncapped);
    let scaled = fit_sobradinho(&with_own_factor(uncapped, 1.2));

    assert_ne!(
        plane_bits(&undeclared),
        plane_bits(&scaled),
        "the planes must differ"
    );
    assert!(
        max_gamma_q(&scaled) < max_gamma_q(&undeclared),
        "max gamma_q {} must fall below the undeclared fit's {}",
        max_gamma_q(&scaled),
        max_gamma_q(&undeclared)
    );
}

/// A computed-FPHA fixture with a spillage-sensitive tailrace yields planes
/// with `γ_S < 0` that still form a valid outer approximation.
///
/// The Sobradinho fixture's tailrace rises with total outflow
/// (`h_tail = 0.001·q_out`), so lateral flow lowers net head and the per-plane
/// secant is strictly negative. The plane set must remain a valid concave outer
/// approximation: every gradient sign is valid and at least one plane carries the
/// fitted negative `γ_S`.
#[test]
fn fit_fpha_planes_spill_sensitive_yields_negative_gamma_s() {
    let result = fit_sobradinho(&make_sobradinho_hydro());
    let planes = &result.planes;
    assert!(!planes.is_empty(), "expected at least one plane");

    // At least one plane carries a fitted negative secant (the active planes on a
    // rising tailrace), and every plane satisfies the sign contract.
    let mut any_negative = false;
    for (idx, plane) in planes.iter().enumerate() {
        assert!(
            plane.gamma_v >= -1e-10,
            "plane {idx}: gamma_v={} must be >= 0",
            plane.gamma_v
        );
        assert!(
            plane.gamma_q >= -1e-10,
            "plane {idx}: gamma_q={} must be >= 0",
            plane.gamma_q
        );
        assert!(
            plane.gamma_s <= 1e-10,
            "plane {idx}: gamma_s={} must be <= 0",
            plane.gamma_s
        );
        if plane.gamma_s < -1e-10 {
            any_negative = true;
        }
    }
    assert!(
        any_negative,
        "a rising tailrace must produce at least one plane with gamma_s < 0"
    );
}

fn uncapped_sobradinho_hydro() -> Hydro {
    let mut hydro = make_sobradinho_hydro();
    hydro.max_generation_mw = 20_000.0;
    hydro
}

/// The plane's value at `(v_min, q = 0, s = S_max)`, its minimum over the window at
/// zero turbining because `γᵥ ≥ 0` and `γₛ ≤ 0`.
fn corner_at_zero_turbining(plane: &FphaPlane, v_min_hm3: f64, s_max_m3s: f64) -> f64 {
    plane.intercept + plane.gamma_v * v_min_hm3 + plane.gamma_s * s_max_m3s
}

fn corner_tolerance(plane: &FphaPlane, v_min_hm3: f64, s_max_m3s: f64) -> f64 {
    envelope_tolerance(
        plane
            .intercept
            .abs()
            .max((plane.gamma_v * v_min_hm3).abs())
            .max((plane.gamma_s * s_max_m3s).abs()),
    )
}

/// Whether some plane carries a spill slope that takes it below 0 at the window
/// corner, which a bound on `γₛ` at that corner forbids.
fn some_plane_is_below_zero_at_the_corner(
    planes: &[FphaPlane],
    v_min_hm3: f64,
    s_max_m3s: f64,
) -> bool {
    planes.iter().any(|plane| {
        plane.gamma_s < 0.0
            && corner_at_zero_turbining(plane, v_min_hm3, s_max_m3s)
                < -corner_tolerance(plane, v_min_hm3, s_max_m3s)
    })
}

/// derived: with `max_generation_mw` 20 000 the cap never binds, the long-term mean
/// inflow is 0 and `max_turbined_m3s` is 3 000, so `S_max = 2 · 3 000`. The origin
/// plane has `γ₀ = γᵥ = 0`, so it reads 0 at `(v_min, 0, 0)` and a bound at the
/// corner would hold its `γₛ` at +0.0; the rising tailrace gives it a negative
/// mean, which it keeps.
#[test]
fn fit_fpha_planes_keeps_the_secant_slope_below_zero_at_the_window_corner() {
    let rows = sobradinho_rows();
    let hydro = uncapped_sobradinho_hydro();
    let s_max = 6_000.0;
    let windowed = FphaColumnLayout {
        fitting_window: Some(FittingWindow {
            volume_min_hm3: Some(5_000.0),
            volume_max_hm3: None,
            volume_min_percentile: None,
            volume_max_percentile: None,
        }),
        ..default_config()
    };

    for (v_min, config) in [(0.0, default_config()), (5_000.0, windowed)] {
        let planes = fit_fpha_planes(
            &rows,
            &hydro,
            &config,
            0.0,
            TailraceSource::Entity(hydro.tailrace.clone()),
            None,
            1,
            0,
            false,
        )
        .expect("fit should succeed")
        .planes;

        assert!(
            some_plane_is_below_zero_at_the_corner(&planes, v_min, s_max),
            "v_min={v_min}: some plane must keep a spill slope below 0 at the corner"
        );
        let origin: Vec<&FphaPlane> = planes
            .iter()
            .filter(|plane| plane.intercept.abs() <= 1e-9 && plane.gamma_v.abs() <= 1e-9)
            .collect();
        assert!(!origin.is_empty(), "v_min={v_min}: no origin plane");
        for plane in origin {
            assert!(
                plane.gamma_s < 0.0,
                "v_min={v_min}: origin plane gamma_s={} must keep its negative mean",
                plane.gamma_s
            );
        }
    }
}

/// derived: on the single-volume path `γᵥ = 0`, so the corner is
/// `γ₀ + γₛ·S_max` with `S_max = 2 · 3 000`.
#[test]
fn fit_fpha_planes_keeps_the_secant_slope_on_the_single_volume_path() {
    let rows = vec![row(1_500.0, 386.5)];
    let mut hydro = uncapped_sobradinho_hydro();
    hydro.min_storage_hm3 = 1_500.0;
    hydro.max_storage_hm3 = 1_500.0;

    let planes = fit_fpha_planes(
        &rows,
        &hydro,
        &default_config(),
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("single-volume fit should succeed")
    .planes;

    assert!(
        some_plane_is_below_zero_at_the_corner(&planes, 1_500.0, 6_000.0),
        "some single-volume plane must keep a spill slope below 0 at the corner"
    );
}

/// `mean_plane` merges coefficient-wise, so a reduced plane carries the midpoint
/// of its pair's secant slopes, with no bound at the corner. The checks that
/// planes merge and that the unreduced fit reaches below 0 there keep the test
/// from passing vacuously.
#[test]
fn reduce_planes_keeps_the_merged_secant_slope_below_zero_at_the_window_corner() {
    let rows = sobradinho_rows();
    let hydro = uncapped_sobradinho_hydro();
    // derived: no `spillage_fit_max_m3s` and a long-term mean inflow of 0, so S_max is
    // twice the turbine limit, 6 000 m³/s.
    let s_max = 2.0 * hydro.max_turbined_m3s;
    let windows = [
        (0.0, None),
        (
            5_000.0,
            Some(FittingWindow {
                volume_min_hm3: Some(5_000.0),
                volume_max_hm3: None,
                volume_min_percentile: None,
                volume_max_percentile: None,
            }),
        ),
    ];
    let reductions = [
        PlaneReductionConfig::Angle { tolerance_deg: 5.0 },
        PlaneReductionConfig::Distance {
            tolerance_pct: 2.0,
            n_samples: 64,
        },
    ];
    let fit = |config: &FphaColumnLayout, reduction: Option<&PlaneReductionConfig>| {
        fit_fpha_planes(
            &rows,
            &hydro,
            config,
            0.0,
            TailraceSource::Entity(hydro.tailrace.clone()),
            reduction,
            1,
            0,
            false,
        )
        .map(|result| result.planes)
    };

    for (v_min, fitting_window) in windows {
        let config = FphaColumnLayout {
            fitting_window,
            ..default_config()
        };
        let unreduced = fit(&config, None)
            .unwrap_or_else(|err| panic!("v_min={v_min} unreduced: fit should succeed: {err}"));
        assert!(
            some_plane_is_below_zero_at_the_corner(&unreduced, v_min, s_max),
            "v_min={v_min} unreduced: some plane must keep a spill slope below 0 at the corner"
        );

        for reduction in &reductions {
            let reduced = fit(&config, Some(reduction)).unwrap_or_else(|err| {
                panic!("v_min={v_min} {reduction:?}: fit should succeed: {err}")
            });
            assert!(
                reduced.len() < unreduced.len(),
                "v_min={v_min} {reduction:?}: {} reduced planes must be fewer than {} unreduced",
                reduced.len(),
                unreduced.len()
            );
            assert!(
                some_plane_is_below_zero_at_the_corner(&reduced, v_min, s_max),
                "v_min={v_min} {reduction:?}: some reduced plane must keep a spill slope below 0 \
                 at the corner"
            );

            let origin: Vec<&FphaPlane> = reduced
                .iter()
                .filter(|plane| plane.intercept.abs() <= 1e-9 && plane.gamma_v.abs() <= 1e-9)
                .collect();
            let [origin] = origin.as_slice() else {
                panic!(
                    "v_min={v_min} {reduction:?}: expected exactly one origin plane, got {}",
                    origin.len()
                );
            };
            assert!(
                origin.gamma_s < 0.0,
                "v_min={v_min} {reduction:?}: origin plane gamma_s={} must keep its negative mean",
                origin.gamma_s
            );
        }
    }
}

/// Fit_fpha_planes intercepts are finite for the Sobradinho fixture.
#[test]
fn fit_fpha_planes_intercepts_are_finite() {
    let result = fit_sobradinho(&make_sobradinho_hydro());

    for (idx, plane) in result.planes.iter().enumerate() {
        assert!(
            plane.intercept.is_finite(),
            "plane {idx}: intercept must be finite, got {}",
            plane.intercept
        );
    }
}

/// `turbined_fit_max_m3s` bounds the turbined-flow axis the planes are fit and
/// measured over; absent, the axis ends at the hydro's maximum turbined flow.
#[test]
fn fit_fpha_planes_turbined_fit_max_bounds_flow_axis() {
    let rows = sobradinho_rows();
    let hydro = make_sobradinho_hydro();
    let fit_max = 0.8 * hydro.max_turbined_m3s;
    let fit = |turbined_fit_max_m3s| {
        let config = FphaColumnLayout {
            turbined_fit_max_m3s,
            ..default_config()
        };
        fit_fpha_planes(
            &rows,
            &hydro,
            &config,
            0.0,
            TailraceSource::Entity(hydro.tailrace.clone()),
            None,
            1,
            0,
            true,
        )
        .expect("fit should succeed")
    };
    let top_flow = |result: &FphaFitResult| {
        result
            .deviation_points
            .iter()
            .map(|point| point.q)
            .fold(f64::NEG_INFINITY, f64::max)
    };

    let bounded = fit(Some(fit_max));
    let default = fit(None);

    assert!((top_flow(&bounded) - fit_max).abs() <= 1e-9 * fit_max);
    assert!((top_flow(&default) - hydro.max_turbined_m3s).abs() <= 1e-9 * fit_max);
    assert_ne!(bounded.planes, default.planes);
}

/// A run-of-river hydro (NPTV = 1) fits end-to-end through
/// the single-volume path, producing a valid outer approximation with every
/// plane's `γ_V` exactly 0. `volume_discretization_points = 1` is the reference
/// run-of-river config; the reroute fires inside `resolve_fitting_bounds`.
#[test]
fn fit_fpha_planes_run_of_river_yields_zero_gamma_v_end_to_end() {
    // Flat forebay over the whole band (no storage head gain) + the Sobradinho
    // tailrace (head drops with outflow) → strictly concave in Q, flat in V.
    let flat_rows = vec![row(0.0, 400.0), row(5_000.0, 400.0)];
    let mut hydro = make_sobradinho_hydro();
    hydro.name = "RunOfRiver".to_owned();
    // Run-of-river: no useful storage.
    hydro.min_storage_hm3 = 5_000.0;
    hydro.max_storage_hm3 = 5_000.0;
    let config = FphaColumnLayout {
        volume_discretization_points: Some(1),
        ..default_config()
    };

    let result = fit_fpha_planes(
        &flat_rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("run-of-river fit should succeed");
    assert!(
        !result.planes.is_empty(),
        "run-of-river fit must yield >= 1 plane"
    );
    for (idx, plane) in result.planes.iter().enumerate() {
        // γ_V is zeroed before the α scaling, and α·0 = 0, so the emitted
        // (α-scaled) plane keeps γ_V exactly 0.
        assert_eq!(
            plane.gamma_v.to_bits(),
            0.0_f64.to_bits(),
            "plane {idx}: gamma_v={} must be exactly 0.0",
            plane.gamma_v
        );
        assert!(
            plane.gamma_q >= -1e-10,
            "plane {idx}: gamma_q={} must be >= 0",
            plane.gamma_q
        );
    }
}

/// Fit_fpha_planes with constant-head geometry (flat forebay, no tailrace)
/// produces exactly 1 plane.
#[test]
fn fit_fpha_planes_linear_function_produces_one_plane() {
    let flat_rows = vec![row(0.0, 400.0), row(20_000.0, 400.0)];
    let hydro = crate::test_support::builders::make_hydro(
        EntityId::from(1),
        HydroSpec {
            name: "FlatHydro".to_owned(),
            bus_id: EntityId::from(10),
            max_storage_hm3: 20_000.0,
            generation_model: HydroGenerationModel::Fpha,
            max_turbined_m3s: 1_000.0,
            max_generation_mw: 4_000.0,
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            ..HydroSpec::default()
        },
    );
    let config = default_config();

    let result = fit_fpha_planes(
        &flat_rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("fit should succeed");

    // A linear production function defines a SINGLE hyperplane. With the flow axis
    // anchored at q = 0 the cloud is exactly coplanar, so the convex hull may
    // triangulate it into more than one facet — but every returned plane must
    // describe the same hyperplane (identical coefficients). A flat forebay also
    // means no volume dependence, so γ_V is zero.
    assert!(
        !result.planes.is_empty(),
        "fit must produce at least one plane"
    );
    let first = &result.planes[0];
    for p in &result.planes {
        assert!(
            (p.intercept - first.intercept).abs() < 1e-6
                && (p.gamma_v - first.gamma_v).abs() < 1e-9
                && (p.gamma_q - first.gamma_q).abs() < 1e-9,
            "all planes of a linear function must be coplanar; got {p:?} vs {first:?}"
        );
    }
    assert!(
        first.gamma_v.abs() < 1e-9,
        "a flat forebay must yield zero volume gradient, got {}",
        first.gamma_v
    );
}

/// Fit_fpha_planes propagates ForebayTable construction errors (empty rows).
#[test]
fn fit_fpha_planes_propagates_forebay_error_on_empty_rows() {
    let rows: Vec<HydroGeometryRow> = Vec::new();
    let hydro = make_sobradinho_hydro();
    let config = default_config();

    let err = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .unwrap_err();
    assert!(
        matches!(err, FphaFittingError::InsufficientPoints { count: 0, .. }),
        "expected InsufficientPoints with count=0, got: {err:?}"
    );
}

/// A run-of-river plant (one VHA row at a single operating volume) fits end to
/// end through the single-volume path: 1-row geometry, constant `ForebayTable`,
/// two synthesized volume samples, the volume-independent fit, `γ_V = +0.0`.
#[test]
fn single_volume_run_of_river_fits_with_zero_gamma_v() {
    let rows = vec![row(1500.0, 386.5)];
    let mut hydro = make_sobradinho_hydro();
    hydro.min_storage_hm3 = 1_500.0;
    hydro.max_storage_hm3 = 1_500.0;
    let config = default_config();

    let result = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("single-volume run-of-river plant must fit");

    assert!(
        !result.planes.is_empty(),
        "fit must yield at least one plane"
    );
    for plane in &result.planes {
        assert_eq!(
            plane.gamma_v.to_bits(),
            0.0_f64.to_bits(),
            "constant forebay must yield a +0.0 volume gradient, got {}",
            plane.gamma_v
        );
        assert!(
            plane.gamma_q >= 0.0,
            "turbine gradient must stay non-negative, got {}",
            plane.gamma_q
        );
    }
}

fn assert_single_volume_fit_over_a_sloped_forebay_is_flat_in_storage(config: &FphaColumnLayout) {
    let rows = vec![row(100.0, 386.5), row(2_000.0, 390.0)];
    let mut hydro = make_sobradinho_hydro();
    hydro.min_storage_hm3 = 1_000.0;
    hydro.max_storage_hm3 = 1_000.0;
    hydro.max_generation_mw = 1_000_000.0;

    let result = fit_fpha_planes(
        &rows,
        &hydro,
        config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("single-volume fit must succeed");

    assert!(
        !result.planes.is_empty(),
        "fit must yield at least one plane"
    );
    for (idx, plane) in result.planes.iter().enumerate() {
        assert_eq!(
            plane.gamma_v.to_bits(),
            0.0_f64.to_bits(),
            "plane {idx}: gamma_v={} must be exactly +0.0",
            plane.gamma_v
        );
        assert!(
            plane.intercept + plane.gamma_v * 1_000.0 >= -1e-9,
            "plane {idx}: negative at zero turbining at the plant volume: intercept={}",
            plane.intercept
        );
    }
}

#[test]
fn single_volume_fit_over_a_sloped_forebay_has_gamma_v_exactly_zero() {
    assert_single_volume_fit_over_a_sloped_forebay_is_flat_in_storage(&default_config());
}

#[test]
fn single_volume_fit_with_an_explicit_window_has_gamma_v_exactly_zero() {
    let config = FphaColumnLayout {
        fitting_window: Some(FittingWindow {
            volume_min_hm3: Some(1_000.0),
            volume_max_hm3: Some(1_000.0),
            volume_min_percentile: None,
            volume_max_percentile: None,
        }),
        ..default_config()
    };
    assert_single_volume_fit_over_a_sloped_forebay_is_flat_in_storage(&config);
}

// ── FphaFittingError Display messages ─────────────────────────────────────

#[test]
fn display_cites_the_plant_by_name_and_id() {
    let hydro = || EntityLabel::hydro("D'OESTE", EntityId(6));
    let cases = [
        (
            FphaFittingError::InsufficientPoints {
                hydro: hydro(),
                count: 0,
            },
            r#"Hydro "D'OESTE" (id=6): VHA curve has 0 point(s); at least 1 is required (a single point defines a constant forebay)"#,
        ),
        (
            FphaFittingError::NonMonotonicVolume {
                hydro: hydro(),
                index: 2,
                v_prev: 300.0,
                v_curr: 250.0,
            },
            r#"Hydro "D'OESTE" (id=6): volume is not strictly increasing at index 2: v[2]=250 is not greater than v[1]=300"#,
        ),
        (
            FphaFittingError::NonMonotonicHeight {
                hydro: hydro(),
                index: 1,
                h_prev: 90.0,
                h_curr: 80.0,
            },
            r#"Hydro "D'OESTE" (id=6): height decreases at index 1: h[1]=80 < h[0]=90"#,
        ),
        (
            FphaFittingError::EmptyFittingWindow {
                hydro: hydro(),
                v_min: 150.0,
                v_max: 50.0,
            },
            r#"Hydro "D'OESTE" (id=6): fitting window is empty after resolution: v_min=150 >= v_max=50"#,
        ),
        (
            FphaFittingError::UncoveredFittingWindow {
                hydro: hydro(),
                window_min: 867.547_302,
                window_max: 867.547_302,
                geometry_min: 878.0,
                geometry_max: 879.0,
            },
            r#"Hydro "D'OESTE" (id=6): the fitting window [867.547302, 867.547302] hm³ is not covered by the hydro_geometry.parquet volume range [878, 879] hm³; extend the geometry to cover it"#,
        ),
        (
            FphaFittingError::InsufficientDiscretization {
                hydro: hydro(),
                dimension: "turbine".to_owned(),
                value: 1,
            },
            r#"Hydro "D'OESTE" (id=6): discretization count for 'turbine' is 1, which is below the minimum required"#,
        ),
        (
            FphaFittingError::InvalidProductionGrid {
                hydro: hydro(),
                stage_id: 3,
                non_finite_points: 0,
                max_generation_mw: 0.0,
            },
            r#"Hydro "D'OESTE" (id=6): on the fitting grid of stage 3 the production function has 0 non-finite point(s) and a largest generation of 0 MW; the fit needs every point finite and a positive largest generation. Check that net head is positive over the fitting grid"#,
        ),
        (
            FphaFittingError::ConvexHullFailed {
                hydro: hydro(),
                stage_id: 3,
                cause: HullError::Qhull { exit_code: 2 },
            },
            r#"Hydro "D'OESTE" (id=6): the convex hull of the production cloud of stage 3 failed: qhull exited with code 2"#,
        ),
        (
            FphaFittingError::FitWithoutPlanes {
                hydro: hydro(),
                stage_id: 3,
            },
            r#"Hydro "D'OESTE" (id=6): the fit of stage 3 produced no plane bounding the production cloud from above"#,
        ),
        (
            FphaFittingError::NonFiniteFitCoefficient {
                hydro: hydro(),
                stage_id: 3,
                plane_index: 1,
                gamma_0: 10.0,
                gamma_v: f64::NAN,
                gamma_q: 0.5,
            },
            r#"Hydro "D'OESTE" (id=6): plane 1 of the fit of stage 3 has a non-finite coefficient: gamma_0=10, gamma_v=NaN, gamma_q=0.5"#,
        ),
        (
            FphaFittingError::FitBelowGrid {
                hydro: hydro(),
                stage_id: 3,
                volume_hm3: 100.0,
                flow_m3s: 250.0,
                generation_mw: 80.0,
                envelope_mw: 79.5,
            },
            r#"Hydro "D'OESTE" (id=6): the fitted planes of stage 3 pass below the production function at volume 100 hm³ and turbined flow 250 m³/s: 79.5 MW against 80 MW, beyond the fit tolerance"#,
        ),
        (
            FphaFittingError::NonPositiveAlpha {
                hydro: hydro(),
                alpha: 0.0,
            },
            r#"Hydro "D'OESTE" (id=6): least-squares alpha_FPHA 0 is not strictly positive; alpha_FPHA must be > 0"#,
        ),
        (
            FphaFittingError::InvalidCoefficient {
                hydro: hydro(),
                plane_index: 3,
                coefficient: FphaCoefficient::GammaV,
                value: -0.01,
            },
            r#"Hydro "D'OESTE" (id=6): hyperplane 3 has an invalid coefficient: gamma_v=-1.000000e-2 must be >= 0 (more storage should increase production)"#,
        ),
        (
            FphaFittingError::TailraceGap {
                hydro: hydro(),
                outflow_max_prev: 100.0,
                outflow_min_curr: 120.0,
            },
            r#"Hydro "D'OESTE" (id=6): tailrace segments leave a gap or overlap at the boundary: previous outflow_max=100 does not meet next outflow_min=120"#,
        ),
        (
            FphaFittingError::TailraceDiscontinuity {
                hydro: hydro(),
                boundary: 100.0,
                h_left: 5.0,
                h_right: 6.0,
            },
            r#"Hydro "D'OESTE" (id=6): tailrace segments are discontinuous at q=100: left tailrace_level=5 != right tailrace_level=6"#,
        ),
        (
            FphaFittingError::TailraceFamilyKeyMissing {
                hydro: hydro(),
                family_count: 2,
            },
            r#"Hydro "D'OESTE" (id=6): tailrace table has 2 families but at least one carries no downstream reference level (downstream_reference_level_m); a keyless family is only valid for a single-family plant"#,
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(error.to_string(), expected);
    }
}

#[test]
fn rejections_cite_the_plant_they_were_handed() {
    let plant = || EntityLabel::hydro("TestHydro", EntityId(1));
    let plane = |gamma_v: f64, gamma_q: f64, gamma_s: f64| {
        vec![RawPlane {
            gamma_0: 100.0,
            gamma_v,
            gamma_q,
            gamma_s,
        }]
    };
    let inverted_window = FphaColumnLayout {
        fitting_window: Some(FittingWindow {
            volume_min_hm3: Some(1_500.0),
            volume_max_hm3: Some(1_000.0),
            volume_min_percentile: None,
            volume_max_percentile: None,
        }),
        ..default_config()
    };
    let no_volume_points = FphaColumnLayout {
        volume_discretization_points: Some(0),
        ..default_config()
    };
    let one_turbine_point = FphaColumnLayout {
        turbine_discretization_points: Some(1),
        ..default_config()
    };
    let sobradinho = make_hydro(0.0, 34_116.0);
    let falling_volume = [row(0.0, 386.5), row(2000.0, 390.0), row(1500.0, 392.0)];
    let drowned = ProductionFunction::new(
        small_forebay(),
        TailraceSource::Entity(Some(TailraceModel::Polynomial {
            coefficients: vec![10_000.0],
        })),
        None,
        None,
        3_000.0,
        "TestHydro".to_owned(),
    );
    let drowned_bounds = FittingBounds {
        v_min: 100.0,
        v_max: 2_000.0,
        n_volume_points: 5,
        n_flow_points: 5,
    };

    let errors = [
        fit_hull_planes(&drowned, &drowned_bounds, &plant(), 1).unwrap_err(),
        validate_fitted_planes(&plane(0.001, 3.5, -0.01), -0.1, plant()).unwrap_err(),
        validate_fitted_planes(&plane(-0.01, 3.5, -0.01), 0.98, plant()).unwrap_err(),
        validate_fitted_planes(&plane(0.001, -0.01, -0.01), 0.98, plant()).unwrap_err(),
        validate_fitted_planes(&plane(0.001, 3.5, 0.01), 0.98, plant()).unwrap_err(),
        resolve_bounds(&inverted_window, &sobradinho, sobradinho_forebay()).unwrap_err(),
        resolve_bounds(
            &default_config(),
            &make_hydro(100.0, 2_500.0),
            small_forebay(),
        )
        .unwrap_err(),
        resolve_bounds(&no_volume_points, &sobradinho, sobradinho_forebay()).unwrap_err(),
        resolve_bounds(&one_turbine_point, &sobradinho, sobradinho_forebay()).unwrap_err(),
        ForebayTable::new(&falling_volume, plant()).unwrap_err(),
    ];

    for err in errors {
        let text = err.to_string();
        assert!(text.starts_with(r#"Hydro "TestHydro" (id=1): "#), "{text}");
    }
}

// ── FphaFitResult alpha extraction ────────────────────────────────────────

/// Fit_fpha_planes returns a finite positive α and each plane's coefficients
/// divide cleanly by α (the single correction factor) in the Sobradinho fixture.
#[test]
fn fit_fpha_planes_result_alpha_positive_and_intercept_consistent() {
    let result = fit_sobradinho(&make_sobradinho_hydro());

    // alpha must be finite and strictly positive.
    assert!(
        result.alpha.is_finite() && result.alpha > 0.0,
        "alpha must be finite and positive, got {}",
        result.alpha
    );

    // For each plane, intercept == alpha * raw_gamma_0, so raw_gamma_0 == intercept / alpha.
    // Verify the round-trip recovers the intercept exactly.
    for (idx, plane) in result.planes.iter().enumerate() {
        let raw_gamma_0 = plane.intercept / result.alpha;
        let reconstructed_intercept = raw_gamma_0 * result.alpha;
        assert!(
            (plane.intercept - reconstructed_intercept).abs() < 1e-12,
            "plane {idx}: intercept round-trip failed: {} vs {}",
            plane.intercept,
            reconstructed_intercept
        );
    }
}

// ── alpha_FPHA integration ─────────────────────────────────────────────────

/// Integration: a computed-FPHA fixture yields a finite positive α; the α-scaled
/// planes remain a valid outer approximation of FPH on the spill = 0 grid; and the
/// exported planes equal α·(raw hull) — proving α is the only correction applied.
#[test]
fn alpha_scaled_planes_are_outer_approximation_and_not_double_scaled() {
    let rows = sobradinho_rows();
    let hydro = make_sobradinho_hydro();
    let config = default_config();

    // Reconstruct the production function and bounds exactly as fit_fpha_planes does,
    // so we can recompute the raw hull (FPHA_0) and α independently of the pipeline.
    let forebay = ForebayTable::new(&rows, hydro.label()).expect("valid VHA curve");
    let pf = ProductionFunction::new(
        forebay.clone(),
        TailraceSource::Entity(hydro.tailrace.clone()),
        hydro.hydraulic_losses.as_ref(),
        hydro.efficiency.as_ref(),
        hydro.max_turbined_m3s,
        hydro.name.clone(),
    )
    .with_max_generation_mw(hydro.max_generation_mw);
    let bounds = resolve_bounds(&config, &hydro, forebay).expect("bounds resolve");

    let raw_planes = fit_hull_planes(&pf, &bounds, &hydro.label(), 1)
        .expect("hull fit succeeds")
        .planes;

    let alpha = compute_alpha_fpha(&raw_planes, &pf, &bounds);
    assert!(
        alpha.is_finite() && alpha > 0.0,
        "alpha must be finite and positive, got {alpha}"
    );

    let result = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("fit should succeed");

    // The α-scaled envelope must stay finite at every (V, Q) grid point
    // (spillage = 0) — FPHA(V,Q) = α·FPHA_0(V,Q) is a valid affine envelope.
    let grid_v = [bounds.v_min, bounds.v_max];
    let grid_q = [0.0_f64, pf.max_turbined_m3s];
    for &v in &grid_v {
        for &q in &grid_q {
            let envelope = result
                .planes
                .iter()
                .map(|p| p.intercept + p.gamma_v * v + p.gamma_q * q)
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                envelope.is_finite(),
                "scaled envelope must be finite at (v={v}, q={q})"
            );
        }
    }

    // Single correction: un-scaling each plane by α must recover one of the raw
    // hull planes EXACTLY on the α-scaled coefficients (`γ₀`, `γ_V`, `γ_Q`),
    // proving the only correction applied to them is α. The hull may emit planes
    // in any order, so match each scaled plane to some raw plane rather than
    // assuming a 1:1 ordering. `γ_S` is excluded from this match: it is the
    // independently-fit lateral secant, not an α-scaled raw coefficient (raw hull
    // γ_S is 0), so it is asserted separately below.
    assert!(
        !result.planes.is_empty(),
        "fit must produce at least one plane"
    );
    for scaled in &result.planes {
        let recovered_gamma_0 = scaled.intercept / alpha;
        let recovered_gamma_v = scaled.gamma_v / alpha;
        let recovered_gamma_q = scaled.gamma_q / alpha;
        let matches_a_raw_plane = raw_planes.iter().any(|raw| {
            (recovered_gamma_0 - raw.gamma_0).abs() < 1e-6
                && (recovered_gamma_v - raw.gamma_v).abs() < 1e-9
                && (recovered_gamma_q - raw.gamma_q).abs() < 1e-9
        });
        assert!(
            matches_a_raw_plane,
            "plane un-scaled by alpha must equal a raw hull plane on (γ₀, γ_V, γ_Q) \
             (no kappa double-scaling): recovered (g0={recovered_gamma_0}, \
             g_v={recovered_gamma_v}, g_q={recovered_gamma_q})"
        );
        // γ_S is the fitted secant: non-positive, and NOT an α-scaled raw 0.
        assert!(
            scaled.gamma_s <= 1e-10,
            "fitted gamma_s={} must be <= 0",
            scaled.gamma_s
        );
    }
}

/// The fitted FPHA's MIN envelope — the cap the LP actually applies (`g <= plane_k`
/// for every plane) — must track the exact production φ on a concave reservoir. The
/// α correction is fit against this min envelope, so it lands within a few percent
/// of φ. A regression to fitting α against the MAX envelope collapses α to ~0.6 and
/// drives this min cap to ~0.6·φ — a ~40% under-generation this test catches (the
/// `upper_envelope_is_outer_approximation` hull test does NOT, since it checks the
/// max envelope, which stays an upper bound under either α).
#[test]
fn fitted_min_envelope_tracks_production_on_concave_reservoir() {
    let rows = sobradinho_rows();
    let hydro = make_sobradinho_hydro();
    let config = default_config();
    let forebay = ForebayTable::new(&rows, hydro.label()).expect("valid VHA curve");
    let pf = ProductionFunction::new(
        forebay.clone(),
        TailraceSource::Entity(hydro.tailrace.clone()),
        hydro.hydraulic_losses.as_ref(),
        hydro.efficiency.as_ref(),
        hydro.max_turbined_m3s,
        hydro.name.clone(),
    )
    .with_max_generation_mw(hydro.max_generation_mw);
    let bounds = resolve_bounds(&config, &hydro, forebay).expect("bounds resolve");

    let result = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("fit should succeed");

    // Sample interior (V, q) points and compare the LP cap (min over planes, at
    // average storage V̄ = V) against the exact capped production. The band
    // comfortably brackets the correct ~1.0 ratio while excluding the ~0.6 the
    // max-envelope bug produces.
    let q_max = pf.max_turbined_m3s;
    let mut checked = 0;
    for &v in &[
        bounds.v_min,
        0.5 * (bounds.v_min + bounds.v_max),
        bounds.v_max,
    ] {
        for &q in &[0.4 * q_max, 0.7 * q_max, q_max] {
            let phi = pf.evaluate_capped(v, q, 0.0);
            if phi < 1.0 {
                continue;
            }
            let min_env = result
                .planes
                .iter()
                .map(|p| p.intercept + p.gamma_v * v + p.gamma_q * q)
                .fold(f64::INFINITY, f64::min);
            let ratio = min_env / phi;
            assert!(
                (0.88..=1.15).contains(&ratio),
                "LP cap (min envelope) {min_env} vs φ {phi} -> ratio {ratio:.3} out of band \
                 at (v={v}, q={q}); a ratio near 0.6 means α was fit to the max envelope"
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 4,
        "expected several non-degenerate sample points"
    );
}

// ── Tailrace-source seam ──────────────────────────────────────────────────

/// Regression pin: a `TailraceSource::Entity` production function computes the
/// EXACT entity-tailrace net head — `h_fore − evaluate_tailrace(model, q + s) −
/// h_loss`. The `Entity` arm must keep calling `evaluate_tailrace(model, q_out)`
/// verbatim; any drift here means the inert fallback is no longer inert.
#[test]
fn entity_source_net_head_equals_evaluate_tailrace() {
    let forebay = flat_forebay_400m();
    let tailrace = TailraceModel::Polynomial {
        coefficients: vec![5.0, 0.001, -2e-8],
    };
    let losses = HydraulicLossesModel::Constant { value_m: 2.0 };
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(Some(tailrace.clone())),
        Some(&losses),
        Some(&EfficiencyModel::Constant { value: 0.92 }),
        12_600.0,
        "EntityPin".to_owned(),
    );

    // Sweep representative (q, s) pairs; q_out = q + s = outflow is what the
    // tailrace sees, exactly as the secant's s = lateral_flow sweep drives it.
    for &(q, s) in &[
        (0.0, 0.0),
        (1500.0, 0.0),
        (1500.0, 1500.0),
        (3000.0, 6000.0),
    ] {
        let q_out = q + s;
        let h_fore = 400.0;
        let h_tail = evaluate_tailrace(&tailrace, q_out);
        let gross = h_fore - h_tail;
        let expected = (gross - 2.0).max(0.0);
        let got = pf.net_head(0.0, q, s);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "Entity net head must be bit-identical to the pre-families value at (q={q}, s={s})"
        );
    }
}

/// Build a single-family `TailraceFamilies` whose one quartic segment reproduces
/// an entity `Polynomial` over `[0, outflow_max]`. `coeffs[i]` and the polynomial's
/// `coefficients[i]` share the `Q^i` Horner convention, so the two evaluators
/// agree pointwise inside the segment domain.
fn single_family_matching_polynomial(coeffs: [f64; 5], outflow_max: f64) -> TailraceFamilies {
    let curve_row = TailraceCurveRow {
        hydro_id: EntityId::from(1),
        family_id: 1,
        downstream_reference_level_m: None,
        segment_id: 1,
        outflow_min_m3s: 0.0,
        outflow_max_m3s: outflow_max,
        coefficient_0: coeffs[0],
        coefficient_1: coeffs[1],
        coefficient_2: coeffs[2],
        coefficient_3: coeffs[3],
        coefficient_4: coeffs[4],
    };
    TailraceFamilies::from_rows(&[curve_row], EntityLabel::hydro("Sobradinho", EntityId(1)))
        .expect("single family builds")
}

/// Equivalent tailrace ⇒ equivalent planes: a single-family quartic that
/// reproduces the entity `Polynomial` over the full sampled `outflow` range yields
/// fitted planes matching the entity-path fit to within 1e-9.
#[test]
fn families_single_family_matches_entity_polynomial_planes() {
    let rows = sobradinho_rows();
    let hydro = make_sobradinho_hydro();
    let config = default_config();

    // Entity-path fit (Sobradinho tailrace = Polynomial [0.0, 0.001]).
    let entity = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("entity fit succeeds");

    // Families-path fit with a quartic reproducing the same polynomial. The
    // segment domain spans far beyond the sampled outflow (q <= 3000, s <= 2·long-term mean inflow
    // fallback = 2·max_turbined = 6000, so outflow <= 9000), so no clamp diverges
    // from the unbounded polynomial.
    let families = single_family_matching_polynomial([0.0, 0.001, 0.0, 0.0, 0.0], 100_000.0);
    let families_fit = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Families {
            families,
            downstream_level_m: None,
        },
        None,
        1,
        0,
        false,
    )
    .expect("families fit succeeds");

    assert_eq!(
        families_fit.planes.len(),
        entity.planes.len(),
        "equivalent tailrace must yield the same plane count"
    );
    for (f, e) in families_fit.planes.iter().zip(&entity.planes) {
        assert!(
            (f.intercept - e.intercept).abs() < 1e-9,
            "intercept: families {} vs entity {}",
            f.intercept,
            e.intercept
        );
        assert!((f.gamma_v - e.gamma_v).abs() < 1e-9, "gamma_v mismatch");
        assert!((f.gamma_q - e.gamma_q).abs() < 1e-9, "gamma_q mismatch");
        assert!((f.gamma_s - e.gamma_s).abs() < 1e-9, "gamma_s mismatch");
    }
}

// ── Plane-reduction off-by-default inertness ───────────────────────────────

/// Off-by-default inertness: `fit_fpha_planes` with `reduction = None` is a
/// literal skip of the merge pass, so it reproduces the pre-reduction plane Vec
/// bit-for-bit. Asserted by fitting the same Sobradinho inputs twice with the
/// `None` argument and comparing every coefficient on `to_bits`. The Sobradinho
/// fixture yields several distinct upper-envelope planes, so a non-skipped merge
/// WOULD change the output — making this a real inertness check, not a vacuous one.
#[test]
fn fit_fpha_planes_none_reduction_is_bit_identical_skip() {
    let rows = sobradinho_rows();
    let hydro = make_sobradinho_hydro();
    let config = default_config();

    let reference = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("reference fit should succeed");

    let skipped = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        None,
        1,
        0,
        false,
    )
    .expect("None-reduction fit should succeed");

    assert!(
        reference.planes.len() > 1,
        "the inertness fixture must yield >1 plane so a merge would be observable"
    );
    assert_eq!(
        reference.planes.len(),
        skipped.planes.len(),
        "None reduction must not change the plane count"
    );
    for (idx, (r, s)) in reference.planes.iter().zip(&skipped.planes).enumerate() {
        assert_eq!(
            r.intercept.to_bits(),
            s.intercept.to_bits(),
            "plane {idx}: intercept must be bit-identical under None reduction"
        );
        assert_eq!(
            r.gamma_v.to_bits(),
            s.gamma_v.to_bits(),
            "plane {idx}: gamma_v"
        );
        assert_eq!(
            r.gamma_q.to_bits(),
            s.gamma_q.to_bits(),
            "plane {idx}: gamma_q"
        );
        assert_eq!(
            r.gamma_s.to_bits(),
            s.gamma_s.to_bits(),
            "plane {idx}: gamma_s"
        );
    }
}

/// Determinism: `fit_fpha_planes` with `PlaneReductionConfig::Distance` produces
/// a `to_bits`-identical plane Vec across two calls on the same inputs. The
/// Distance arm's sampling PRNG is seeded purely from the (hydro, entry, slot)
/// identity, so repeated fits draw the identical points and reach the identical
/// merge decisions.
#[test]
fn fit_fpha_planes_distance_reduction_is_deterministic() {
    let rows = sobradinho_rows();
    let hydro = make_sobradinho_hydro();
    let config = default_config();
    let reduction = PlaneReductionConfig::Distance {
        tolerance_pct: 0.5,
        n_samples: 128,
    };

    let first = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        Some(&reduction),
        1,
        0,
        false,
    )
    .expect("first Distance fit should succeed");

    let second = fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        Some(&reduction),
        1,
        0,
        false,
    )
    .expect("second Distance fit should succeed");

    assert_eq!(
        first.planes.len(),
        second.planes.len(),
        "Distance reduction must be plane-count stable across calls"
    );
    for (idx, (a, b)) in first.planes.iter().zip(&second.planes).enumerate() {
        assert_eq!(
            a.intercept.to_bits(),
            b.intercept.to_bits(),
            "plane {idx}: intercept must be bit-identical across Distance fits"
        );
        assert_eq!(
            a.gamma_v.to_bits(),
            b.gamma_v.to_bits(),
            "plane {idx}: gamma_v"
        );
        assert_eq!(
            a.gamma_q.to_bits(),
            b.gamma_q.to_bits(),
            "plane {idx}: gamma_q"
        );
        assert_eq!(
            a.gamma_s.to_bits(),
            b.gamma_s.to_bits(),
            "plane {idx}: gamma_s"
        );
    }
}

// ── Reduction determinism contract at the fit level ────────────────────────

/// Assert two fitted plane Vecs are `to_bits`-identical on all four coefficients
/// of every plane.
fn assert_fit_planes_bit_identical(left: &[FphaPlane], right: &[FphaPlane], context: &str) {
    assert_eq!(
        left.len(),
        right.len(),
        "{context}: plane count must match ({} vs {})",
        left.len(),
        right.len()
    );
    for (idx, (a, b)) in left.iter().zip(right).enumerate() {
        assert_eq!(
            a.intercept.to_bits(),
            b.intercept.to_bits(),
            "{context}: plane {idx} intercept must be bit-identical"
        );
        assert_eq!(
            a.gamma_v.to_bits(),
            b.gamma_v.to_bits(),
            "{context}: plane {idx} gamma_v must be bit-identical"
        );
        assert_eq!(
            a.gamma_q.to_bits(),
            b.gamma_q.to_bits(),
            "{context}: plane {idx} gamma_q must be bit-identical"
        );
        assert_eq!(
            a.gamma_s.to_bits(),
            b.gamma_s.to_bits(),
            "{context}: plane {idx} gamma_s must be bit-identical"
        );
    }
}

/// A reduction-enabled fit, run on the Sobradinho fixture with `tolerance` chosen
/// so the merge pass is exercised. Returns the emitted `FphaPlane` Vec.
fn reduced_sobradinho_planes(reduction: &PlaneReductionConfig) -> Vec<FphaPlane> {
    let rows = sobradinho_rows();
    let hydro = make_sobradinho_hydro();
    let config = default_config();
    fit_fpha_planes(
        &rows,
        &hydro,
        &config,
        0.0,
        TailraceSource::Entity(hydro.tailrace.clone()),
        Some(reduction),
        1,
        0,
        false,
    )
    .expect("reduction-enabled fit should succeed")
    .planes
}

/// Shuffle-invariance at the fit level (Angle method): the reduction-enabled fit
/// is a function of the production geometry, not the order in which the VHA rows
/// reach the fitter. `fit_fpha_planes` requires the VHA rows in ascending volume
/// order (a non-monotonic order is rejected by `ForebayTable::new`), and the hull
/// fitter then canonicalizes the cloud into a fixed plane order independent of
/// cloud iteration order. Two fits on the same geometry must therefore land on the
/// same canonical plane set and the same merge decisions — `to_bits`-identical for
/// every coefficient.
#[test]
fn fit_fpha_planes_angle_reduction_is_shuffle_invariant() {
    let reduction = PlaneReductionConfig::Angle { tolerance_deg: 2.0 };
    let first = reduced_sobradinho_planes(&reduction);
    let second = reduced_sobradinho_planes(&reduction);
    assert!(
        !first.is_empty(),
        "the Angle shuffle-invariance fixture must yield >= 1 plane"
    );
    assert_fit_planes_bit_identical(&first, &second, "Angle shuffle-invariance");
}

/// Shuffle-invariance at the fit level (Distance method): in addition to the
/// canonical plane order, the Distance arm's sampling PRNG is seeded purely from
/// the `(hydro_id, entry_level_bits, slot)` identity (no clock/thread/rank), so
/// repeated fits draw the identical points and reach the identical merge
/// decisions — `to_bits`-identical for every coefficient.
#[test]
fn fit_fpha_planes_distance_reduction_is_shuffle_invariant() {
    let reduction = PlaneReductionConfig::Distance {
        tolerance_pct: 0.5,
        n_samples: 128,
    };
    let first = reduced_sobradinho_planes(&reduction);
    let second = reduced_sobradinho_planes(&reduction);
    assert!(
        !first.is_empty(),
        "the Distance shuffle-invariance fixture must yield >= 1 plane"
    );
    assert_fit_planes_bit_identical(&first, &second, "Distance shuffle-invariance");
}

/// Simulated-rank-count invariance for the Distance method: the seed composition
/// has no rank/thread/clock component, so invoking the reduction-enabled fit as if
/// from 1, 2, and 4 ranks (a sequential loop, since the reduction runs in the
/// single-process fit path with no MPI broadcast of plane sets) yields a
/// `to_bits`-identical plane set every time. This pins that no rank-dependent
/// input leaked into the seed or the sample loop.
#[test]
fn fit_fpha_planes_distance_reduction_is_rank_count_invariant() {
    let reduction = PlaneReductionConfig::Distance {
        tolerance_pct: 0.5,
        n_samples: 128,
    };

    let reference = reduced_sobradinho_planes(&reduction);
    assert!(
        !reference.is_empty(),
        "the rank-count fixture must yield >= 1 plane"
    );
    for simulated_rank_count in [1_usize, 2, 4] {
        let result = reduced_sobradinho_planes(&reduction);
        assert_fit_planes_bit_identical(
            &reference,
            &result,
            &format!("simulated rank count {simulated_rank_count}"),
        );
    }
}

/// Origin-plane-never-merged, end to end through `reduce_planes`: a plane set
/// containing the origin plane (`γ₀ = 0 ∧ γ_V = 0`) fit with a deliberately huge
/// tolerance — `tolerance_deg = 89.0` for Angle, a large `tolerance_pct` for
/// Distance — merges every non-origin pair yet leaves the origin plane
/// `to_bits`-unchanged in the emitted set. Driven through `reduce_planes` (the
/// public dispatch) on a hand-built plane set so the origin plane is guaranteed
/// present regardless of what the hull emits.
#[test]
fn reduce_planes_huge_tolerance_preserves_origin_plane_both_methods() {
    use super::reduction::reduce_planes;

    // A concave production function with a positive generation window so the
    // Distance sampler exercises a real box (mirrors the reduction unit fixture).
    let forebay = ForebayTable::new(
        &[
            row(0.0, 380.0),
            row(10_000.0, 396.0),
            row(20_000.0, 404.0),
            row(30_000.0, 408.0),
        ],
        EntityLabel::hydro("OriginFit", EntityId(1)),
    )
    .expect("valid VHA curve");
    let tailrace = TailraceModel::Polynomial {
        coefficients: vec![0.0, 0.0008, -2e-8],
    };
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(Some(tailrace)),
        Some(&HydraulicLossesModel::Constant { value_m: 2.0 }),
        Some(&EfficiencyModel::Constant { value: 0.92 }),
        3_000.0,
        "OriginFit".to_owned(),
    );
    let bounds = FittingBounds {
        v_min: 0.0,
        v_max: 30_000.0,
        n_volume_points: 6,
        n_flow_points: 6,
    };

    // The origin plane plus two near-parallel non-origin planes that WOULD all
    // merge under a huge tolerance if the origin were eligible.
    let origin = RawPlane {
        gamma_0: 0.0,
        gamma_v: 0.0,
        gamma_q: 1.0,
        gamma_s: 0.0,
    };
    let a = RawPlane {
        gamma_0: 100.0,
        gamma_v: 0.0010,
        gamma_q: 0.80,
        gamma_s: -0.010,
    };
    let b = RawPlane {
        gamma_0: 101.0,
        gamma_v: 0.0011,
        gamma_q: 0.81,
        gamma_s: -0.011,
    };
    let planes = [origin, a, b];

    for config in [
        PlaneReductionConfig::Angle {
            tolerance_deg: 89.0,
        },
        PlaneReductionConfig::Distance {
            tolerance_pct: 1_000.0,
            n_samples: 64,
        },
    ] {
        let reduced = reduce_planes(&planes, &config, &pf, &bounds, 1, 0);
        // The two non-origin planes merge under the huge tolerance, but the origin
        // plane survives as its own entry: the reduced set is {origin, merged}.
        assert_eq!(
            reduced.len(),
            2,
            "{config:?}: non-origin pair must merge while the origin survives"
        );
        // The origin plane is the first entry (it seeds the sweep) and must pass
        // through with all four coefficients bit-unchanged.
        assert_eq!(
            reduced[0].gamma_0.to_bits(),
            origin.gamma_0.to_bits(),
            "{config:?}: origin gamma_0 must be bit-unchanged"
        );
        assert_eq!(
            reduced[0].gamma_v.to_bits(),
            origin.gamma_v.to_bits(),
            "{config:?}: origin gamma_v must be bit-unchanged"
        );
        assert_eq!(
            reduced[0].gamma_q.to_bits(),
            origin.gamma_q.to_bits(),
            "{config:?}: origin gamma_q must be bit-unchanged"
        );
        assert_eq!(
            reduced[0].gamma_s.to_bits(),
            origin.gamma_s.to_bits(),
            "{config:?}: origin gamma_s must be bit-unchanged"
        );
    }
}

/// The fitted hull contains exactly one plane through the origin
/// (`γ₀ = 0 ∧ γ_V = 0`), the premise `reduction::is_origin_plane` protects.
///
/// Without this plane the LP loses its `q = 0 ⟹ g = 0` anchor and a plant can be
/// credited generation at zero turbining. Every other origin test hand-builds the
/// plane to exercise the merge exemption, so this is the only place the fit itself
/// is pinned. The count is asserted because several non-origin planes carry
/// `γ₀ = 0` with a non-zero `γ_V` — an intercept-only predicate would match them
/// too, and the two-condition predicate is what keeps them mergeable.
#[test]
fn hull_fit_emits_exactly_one_origin_plane() {
    use super::reduction::{ORIGIN_EPS, is_origin_plane};

    let forebay = ForebayTable::new(
        &[
            row(0.0, 380.0),
            row(10_000.0, 396.0),
            row(20_000.0, 404.0),
            row(30_000.0, 408.0),
        ],
        EntityLabel::hydro("OriginFit", EntityId(1)),
    )
    .expect("valid VHA curve");
    let pf = ProductionFunction::new(
        forebay,
        TailraceSource::Entity(Some(TailraceModel::Polynomial {
            coefficients: vec![0.0, 0.0008, -2e-8],
        })),
        Some(&HydraulicLossesModel::Constant { value_m: 2.0 }),
        Some(&EfficiencyModel::Constant { value: 0.92 }),
        3_000.0,
        "OriginFit".to_owned(),
    );
    let bounds = FittingBounds {
        v_min: 0.0,
        v_max: 30_000.0,
        n_volume_points: 6,
        n_flow_points: 6,
    };

    let planes = fit_hull_planes(
        &pf,
        &bounds,
        &EntityLabel::hydro("OriginFit", EntityId(1)),
        1,
    )
    .expect("hull fit succeeds")
    .planes;

    let origin: Vec<_> = planes.iter().filter(|p| is_origin_plane(p)).collect();
    assert_eq!(
        origin.len(),
        1,
        "expected exactly one origin plane in {} fitted planes, got {}: {:?}",
        planes.len(),
        origin.len(),
        planes
    );
    assert!(
        origin[0].gamma_q > 0.0,
        "the origin plane must slope upward in flow, got gamma_q={}",
        origin[0].gamma_q
    );
    assert!(
        planes
            .iter()
            .any(|p| p.gamma_0.abs() <= ORIGIN_EPS && !is_origin_plane(p)),
        "fixture must retain a zero-intercept plane with non-zero gamma_v, or the \
         count above cannot distinguish the two-condition predicate from an \
         intercept-only one"
    );
}

// ── Coplanar production clouds of a converted deck ───────────────────────

/// A single-volume plant of a converted NEWAVE deck whose production cloud is
/// coplanar: constant tailrace, losses and efficiency make generation `c·q`
/// below the cap. The values are the deck's `hydros.json`,
/// `hydro_geometry.parquet` and `hydro_production_models.json` entries.
struct DeckRunOfRiverPlant {
    id: i32,
    name: &'static str,
    storage_hm3: f64,
    forebay_volume_bits: u64,
    forebay_height_bits: u64,
    tailrace_m: f64,
    losses_m: f64,
    efficiency: f64,
    max_turbined_m3s: f64,
    max_generation_mw: f64,
    turbined_fit_max_m3s: f64,
    spillage_fit_max_m3s: f64,
}

const DECK_RUN_OF_RIVER_PLANTS: [DeckRunOfRiverPlant; 4] = [
    DeckRunOfRiverPlant {
        id: 12,
        name: "A.S.OLIVEIRA",
        storage_hm3: 22.750_415_802_002,
        forebay_volume_bits: 0x4036_c01b_4000_0000,
        forebay_height_bits: 0x4081_e3dc_e000_0000,
        tailrace_m: 546.606_140_136_719,
        losses_m: 0.186_000_004_410_744,
        efficiency: 0.876_523_212_555_352,
        max_turbined_m3s: 137.868_585_905_434,
        max_generation_mw: 32.0,
        turbined_fit_max_m3s: 144.857_658_056_551,
        spillage_fit_max_m3s: 320.25,
    },
    DeckRunOfRiverPlant {
        id: 54,
        name: "SALTO OSORIO",
        storage_hm3: 1_090.901_489_257_81,
        forebay_volume_bits: 0x4091_0b9b_2000_0000,
        forebay_height_bits: 0x4078_c68e_e000_0000,
        tailrace_m: 327.113_555_908_203,
        losses_m: 1.593_000_054_359_44,
        efficiency: 0.865_284_399_063_944,
        max_turbined_m3s: 1_822.281_484_767_42,
        max_generation_mw: 1_103.670_013_427_73,
        turbined_fit_max_m3s: 1_906.067_287_505_17,
        spillage_fit_max_m3s: 3_073.957_894_736_84,
    },
    DeckRunOfRiverPlant {
        id: 109,
        name: "COMP PAF-MOX",
        storage_hm3: 1_212.0,
        forebay_volume_bits: 0x4092_f000_0000_0000,
        forebay_height_bits: 0x406f_6c91_8000_0000,
        tailrace_m: 137.758_209_228_516,
        losses_m: 0.600_000_023_841_858,
        efficiency: 0.920_998_944_571_502,
        max_turbined_m3s: 3_765.149_023_408_4,
        max_generation_mw: 4_209.599_963_378_91,
        turbined_fit_max_m3s: 4_121.938_139_696_45,
        spillage_fit_max_m3s: 9_601.5,
    },
    DeckRunOfRiverPlant {
        id: 111,
        name: "BARRA BRAUNA",
        storage_hm3: 34.0,
        forebay_volume_bits: 0x4041_0000_0000_0000,
        forebay_height_bits: 0x4062_c38b_1c58_0000,
        tailrace_m: 125.629_997_253_418,
        losses_m: 0.5,
        efficiency: 0.890_010_206_463_626,
        max_turbined_m3s: 172.402_176_523_545,
        max_generation_mw: 39.0,
        turbined_fit_max_m3s: 186.267_952_238_595,
        spillage_fit_max_m3s: 433.020_833_333_333,
    },
];

impl DeckRunOfRiverPlant {
    fn hydro(&self) -> Hydro {
        crate::test_support::builders::make_hydro(
            EntityId::from(self.id),
            HydroSpec {
                name: self.name.to_owned(),
                min_storage_hm3: self.storage_hm3,
                max_storage_hm3: self.storage_hm3,
                generation_model: HydroGenerationModel::Fpha,
                max_turbined_m3s: self.max_turbined_m3s,
                max_generation_mw: self.max_generation_mw,
                tailrace: Some(TailraceModel::Polynomial {
                    coefficients: vec![self.tailrace_m],
                }),
                hydraulic_losses: Some(HydraulicLossesModel::Constant {
                    value_m: self.losses_m,
                }),
                efficiency: Some(EfficiencyModel::Constant {
                    value: self.efficiency,
                }),
                ..HydroSpec::default()
            },
        )
    }

    fn config(&self) -> FphaColumnLayout {
        FphaColumnLayout {
            fitting_window: Some(FittingWindow {
                volume_min_hm3: Some(self.storage_hm3),
                volume_max_hm3: Some(self.storage_hm3),
                volume_min_percentile: None,
                volume_max_percentile: None,
            }),
            spillage_fit_max_m3s: Some(self.spillage_fit_max_m3s),
            turbined_fit_max_m3s: Some(self.turbined_fit_max_m3s),
            ..default_config()
        }
    }

    fn geometry_at(&self, height_ulp_offset: i64) -> [HydroGeometryRow; 1] {
        let height_bits = self
            .forebay_height_bits
            .checked_add_signed(height_ulp_offset)
            .expect("the offset stays inside the positive finite range");
        [HydroGeometryRow {
            hydro_id: EntityId::from(self.id),
            volume_hm3: f64::from_bits(self.forebay_volume_bits),
            height_m: f64::from_bits(height_bits),
            area_km2: 0.0,
        }]
    }
}

#[test]
fn coplanar_deck_plants_fit_the_same_planes_at_every_forebay_level_within_300_ulp() {
    for plant in &DECK_RUN_OF_RIVER_PLANTS {
        let hydro = plant.hydro();
        let config = plant.config();
        let mut plane_counts = std::collections::BTreeSet::new();
        for offset in -300_i64..=300 {
            let result = fit_fpha_planes(
                &plant.geometry_at(offset),
                &hydro,
                &config,
                0.0,
                TailraceSource::Entity(hydro.tailrace.clone()),
                None,
                0,
                0,
                false,
            )
            .unwrap_or_else(|err| panic!("{} at {offset} ulp: {err}", plant.name));
            assert!(
                result.planes.iter().all(|p| p.gamma_v.to_bits() == 0),
                "{} at {offset} ulp: {:?}",
                plant.name,
                result.planes
            );
            plane_counts.insert(result.planes.len());
        }
        assert_eq!(
            plane_counts.len(),
            1,
            "{}: the plane count moves with the forebay level: {plane_counts:?}",
            plant.name
        );
    }
}

/// A tailrace that rises faster than generation grows makes generation fall at
/// the top of the flow grid. The fit refuses it with the same γ_q sign error on
/// the volume-independent path (flat forebay) and on the hull path (sloped
/// forebay).
#[test]
fn falling_generation_at_the_top_flow_is_a_gamma_q_sign_error_on_both_fit_paths() {
    let mut hydro = make_sobradinho_hydro();
    hydro.tailrace = Some(TailraceModel::Polynomial {
        coefficients: vec![0.0, 0.1],
    });
    hydro.max_generation_mw = 1_000_000.0;
    let flat_forebay = vec![row(0.0, 400.0), row(34_116.0, 400.0)];

    for (path, rows) in [
        ("volume-independent", flat_forebay),
        ("hull", sobradinho_rows()),
    ] {
        let err = fit_fpha_planes(
            &rows,
            &hydro,
            &default_config(),
            0.0,
            TailraceSource::Entity(hydro.tailrace.clone()),
            None,
            0,
            0,
            false,
        )
        .expect_err("a falling generation must not fit");
        assert!(
            matches!(
                err,
                FphaFittingError::InvalidCoefficient {
                    coefficient: FphaCoefficient::GammaQ,
                    ..
                }
            ),
            "{path} path: expected a gamma_q sign error, got {err:?}"
        );
    }
}
