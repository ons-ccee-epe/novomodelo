//! FPHA fitting error type.

use std::fmt;

#[cfg(any(test, feature = "test-support"))]
use novomodelo_core::EntityId;
use novomodelo_core::EntityLabel;

use crate::hull::HullError;

/// A hyperplane coefficient whose sign the fitting checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FphaCoefficient {
    /// The storage coefficient `gamma_v`, which must be `>= 0`.
    GammaV,
    /// The turbined-flow coefficient `gamma_q`, which must be `>= 0`.
    GammaQ,
    /// The spillage coefficient `gamma_s`, which must be `<= 0`.
    GammaS,
}

impl FphaCoefficient {
    /// The coefficient's name: `gamma_v`, `gamma_q` or `gamma_s`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GammaV => "gamma_v",
            Self::GammaQ => "gamma_q",
            Self::GammaS => "gamma_s",
        }
    }
}

/// Errors that arise during FPHA fitting geometry validation or evaluation.
///
/// Every variant carries the rejected plant in its `hydro` field, written as
/// [`EntityLabel`] writes it.
#[derive(Debug, Clone)]
pub enum FphaFittingError {
    /// No VHA curve points were provided.
    ///
    /// A single point IS accepted (a constant run-of-river forebay yielding
    /// `γ_V = 0`); only the zero-row case reaches this variant.
    InsufficientPoints {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Number of points provided.
        count: usize,
    },

    /// `volume_hm3` is not strictly increasing between consecutive rows.
    ///
    /// Strict monotonicity maps each volume to a unique interpolation interval;
    /// duplicate volumes produce a zero-length segment and undefined derivatives.
    NonMonotonicVolume {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Row whose volume is not strictly greater than the previous row's.
        index: usize,
        /// Volume at the previous row (hm³).
        v_prev: f64,
        /// Volume at the current row (hm³); must satisfy `v_curr > v_prev`.
        v_curr: f64,
    },

    /// `height_m` falls between consecutive rows by more than
    /// `envelope_tolerance`.
    NonMonotonicHeight {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Row whose height is below the previous row's by more than the tolerance.
        index: usize,
        /// Height at the previous row (m).
        h_prev: f64,
        /// Height at the current row (m).
        h_curr: f64,
    },

    /// The resolved volume range is inverted (`v_max < v_min`), or the plant's
    /// storage range is inverted or NaN.
    ///
    /// A range that collapses to a single point (`v_min == v_max`) is NOT an
    /// error: it reroutes through the single-volume run-of-river path
    /// ([`resolve_fitting_bounds`](super::geometry::resolve_fitting_bounds)).
    EmptyFittingWindow {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Resolved lower bound (hm³).
        v_min: f64,
        /// Resolved upper bound (hm³).
        v_max: f64,
    },

    /// The `hydro_geometry.parquet` volume range does not cover the fitting window
    /// (all volumes in hm³).
    UncoveredFittingWindow {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Lower bound of the fitting window (hm³).
        window_min: f64,
        /// Upper bound of the fitting window (hm³).
        window_max: f64,
        /// Lowest volume of the geometry table (hm³).
        geometry_min: f64,
        /// Highest volume of the geometry table (hm³).
        geometry_max: f64,
    },

    /// A discretization count was too small to define a valid grid interval.
    ///
    /// `n_flow_points` must be `>= 2`; `n_volume_points` must be `>= 2` on the
    /// multi-volume path only — the single-volume path synthesizes its own two
    /// samples and is exempt.
    InsufficientDiscretization {
        /// The rejected plant.
        hydro: EntityLabel,
        /// `"volume"` or `"turbine"`.
        dimension: String,
        /// The provided value (< 2).
        value: usize,
    },

    /// The production function is unusable as fitting data at one stage: a grid
    /// point is not finite, or no grid point generates.
    InvalidProductionGrid {
        /// The rejected plant.
        hydro: EntityLabel,
        /// First study stage the fit covers.
        stage_id: i32,
        /// Grid points whose volume, flow or generation is not finite.
        non_finite_points: usize,
        /// Largest finite generation over the grid (MW); `-inf` when no point
        /// is finite.
        max_generation_mw: f64,
    },

    /// qhull could not take the convex hull of the production cloud.
    ConvexHullFailed {
        /// The rejected plant.
        hydro: EntityLabel,
        /// First study stage the fit covers.
        stage_id: i32,
        /// The hull failure, with qhull's exit code when qhull exited.
        cause: HullError,
    },

    /// The fit produced no plane bounding the production cloud from above.
    FitWithoutPlanes {
        /// The rejected plant.
        hydro: EntityLabel,
        /// First study stage the fit covers.
        stage_id: i32,
    },

    /// A fitted plane has a non-finite coefficient. The check runs before the
    /// sign checks of [`Self::InvalidCoefficient`], which a NaN passes.
    NonFiniteFitCoefficient {
        /// The rejected plant.
        hydro: EntityLabel,
        /// First study stage the fit covers.
        stage_id: i32,
        /// Index of the plane in the fitted set.
        plane_index: usize,
        /// Intercept (MW).
        gamma_0: f64,
        /// Storage coefficient (MW/hm³).
        gamma_v: f64,
        /// Turbined-flow coefficient (MW/(m³/s)).
        gamma_q: f64,
    },

    /// The fitted planes pass below a grid point of the production function by
    /// more than the tolerance, so the fit is not an outer approximation there.
    FitBelowGrid {
        /// The rejected plant.
        hydro: EntityLabel,
        /// First study stage the fit covers.
        stage_id: i32,
        /// Grid volume (hm³).
        volume_hm3: f64,
        /// Grid turbined flow (m³/s).
        flow_m3s: f64,
        /// Production function at the point (MW).
        generation_mw: f64,
        /// Lowest fitted plane at the point (MW).
        envelope_mw: f64,
    },

    /// The least-squares `α_FPHA` correction factor is not strictly positive.
    ///
    /// A non-positive `α` would flip every coefficient sign or collapse the
    /// envelope to zero, both physically invalid.
    NonPositiveAlpha {
        /// The rejected plant.
        hydro: EntityLabel,
        /// The computed `α_FPHA` value.
        alpha: f64,
    },

    /// A fitted hyperplane has a coefficient with the wrong sign.
    ///
    /// Physical planes satisfy `gamma_v ≥ 0`, `gamma_q ≥ 0`, `gamma_s ≤ 0`
    /// (spillage raises tailrace, reducing net head).
    InvalidCoefficient {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Index of the offending hyperplane in the selected set.
        plane_index: usize,
        /// The coefficient that failed.
        coefficient: FphaCoefficient,
        /// The coefficient's fitted value.
        value: f64,
    },

    /// Consecutive tailrace segments do not tile the outflow domain.
    ///
    /// Each segment's lower bound must meet the previous segment's upper bound; a
    /// gap leaves outflow values unowned, an overlap makes ownership ambiguous.
    TailraceGap {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Upper bound of the lower-indexed segment (m³/s).
        outflow_max_prev: f64,
        /// Lower bound of the higher-indexed segment (m³/s); must equal
        /// `outflow_max_prev` within tolerance.
        outflow_min_curr: f64,
    },

    /// Consecutive tailrace segments disagree at their shared boundary.
    ///
    /// The piecewise quartic must be C0-continuous: both segments must evaluate
    /// to the same elevation at the boundary they share.
    TailraceDiscontinuity {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Shared boundary outflow (m³/s).
        boundary: f64,
        /// Elevation from the lower-indexed segment at `boundary` (m).
        h_left: f64,
        /// Elevation from the higher-indexed segment at `boundary` (m).
        h_right: f64,
    },

    /// A multi-family tailrace table has a family with no downstream reference
    /// level.
    ///
    /// Every family must carry a level so the families can be ordered and
    /// bracketed; a `None` level is admissible only for a single-family plant. The
    /// owning check is
    /// [`TailraceFamilies::from_rows`](super::tailrace::TailraceFamilies::from_rows).
    TailraceFamilyKeyMissing {
        /// The rejected plant.
        hydro: EntityLabel,
        /// Number of families found (> 1 when this fires).
        family_count: usize,
    },
}

impl fmt::Display for FphaFittingError {
    // RATIONALE: one arm per variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientPoints { hydro, count } => write!(
                f,
                "{hydro}: VHA curve has {count} point(s); \
                 at least 1 is required (a single point defines a constant forebay)"
            ),
            Self::NonMonotonicVolume {
                hydro,
                index,
                v_prev,
                v_curr,
            } => write!(
                f,
                "{hydro}: volume is not strictly increasing at index {index}: \
                 v[{index}]={v_curr} is not greater than v[{}]={v_prev}",
                index - 1
            ),
            Self::NonMonotonicHeight {
                hydro,
                index,
                h_prev,
                h_curr,
            } => write!(
                f,
                "{hydro}: height decreases at index {index}: \
                 h[{index}]={h_curr} < h[{}]={h_prev}",
                index - 1
            ),
            Self::EmptyFittingWindow {
                hydro,
                v_min,
                v_max,
            } => write!(
                f,
                "{hydro}: fitting window is empty after resolution: \
                 v_min={v_min} >= v_max={v_max}"
            ),
            Self::UncoveredFittingWindow {
                hydro,
                window_min,
                window_max,
                geometry_min,
                geometry_max,
            } => write!(
                f,
                "{hydro}: the fitting window [{window_min}, {window_max}] hm³ is not \
                 covered by the hydro_geometry.parquet volume range [{geometry_min}, {geometry_max}] \
                 hm³; extend the geometry to cover it"
            ),
            Self::InsufficientDiscretization {
                hydro,
                dimension,
                value,
            } => write!(
                f,
                "{hydro}: discretization count for '{dimension}' is {value}, \
                 which is below the minimum required"
            ),
            Self::InvalidProductionGrid {
                hydro,
                stage_id,
                non_finite_points,
                max_generation_mw,
            } => write!(
                f,
                "{hydro}: on the fitting grid of stage {stage_id} the production function has \
                 {non_finite_points} non-finite point(s) and a largest generation of \
                 {max_generation_mw} MW; the fit needs every point finite and a positive \
                 largest generation. Check that net head is positive over the fitting grid"
            ),
            Self::ConvexHullFailed {
                hydro,
                stage_id,
                cause,
            } => write!(
                f,
                "{hydro}: the convex hull of the production cloud of stage {stage_id} failed: \
                 {cause}"
            ),
            Self::FitWithoutPlanes { hydro, stage_id } => write!(
                f,
                "{hydro}: the fit of stage {stage_id} produced no plane bounding the \
                 production cloud from above"
            ),
            Self::NonFiniteFitCoefficient {
                hydro,
                stage_id,
                plane_index,
                gamma_0,
                gamma_v,
                gamma_q,
            } => write!(
                f,
                "{hydro}: plane {plane_index} of the fit of stage {stage_id} has a non-finite \
                 coefficient: gamma_0={gamma_0}, gamma_v={gamma_v}, gamma_q={gamma_q}"
            ),
            Self::FitBelowGrid {
                hydro,
                stage_id,
                volume_hm3,
                flow_m3s,
                generation_mw,
                envelope_mw,
            } => write!(
                f,
                "{hydro}: the fitted planes of stage {stage_id} pass below the production \
                 function at volume {volume_hm3} hm³ and turbined flow {flow_m3s} m³/s: \
                 {envelope_mw} MW against {generation_mw} MW, beyond the fit tolerance"
            ),
            Self::NonPositiveAlpha { hydro, alpha } => write!(
                f,
                "{hydro}: least-squares alpha_FPHA {alpha} is not strictly positive; \
                 alpha_FPHA must be > 0"
            ),
            Self::InvalidCoefficient {
                hydro,
                plane_index,
                coefficient,
                value,
            } => {
                write!(
                    f,
                    "{hydro}: hyperplane {plane_index} has an invalid coefficient: "
                )?;
                match coefficient {
                    FphaCoefficient::GammaV => write!(
                        f,
                        "gamma_v={value:.6e} must be >= 0 (more storage should increase production)"
                    ),
                    FphaCoefficient::GammaQ => write!(
                        f,
                        "gamma_q={value:.6e} must be >= 0 (turbined flow should produce power)"
                    ),
                    FphaCoefficient::GammaS => write!(
                        f,
                        "gamma_s={value:.6e} must be <= 0 (spillage should not increase production)"
                    ),
                }
            }
            Self::TailraceGap {
                hydro,
                outflow_max_prev,
                outflow_min_curr,
            } => write!(
                f,
                "{hydro}: tailrace segments leave a gap or overlap at the \
                 boundary: previous outflow_max={outflow_max_prev} does not meet next outflow_min={outflow_min_curr}"
            ),
            Self::TailraceDiscontinuity {
                hydro,
                boundary,
                h_left,
                h_right,
            } => write!(
                f,
                "{hydro}: tailrace segments are discontinuous at q={boundary}: \
                 left tailrace_level={h_left} != right tailrace_level={h_right}"
            ),
            Self::TailraceFamilyKeyMissing {
                hydro,
                family_count,
            } => write!(
                f,
                "{hydro}: tailrace table has {family_count} families but at least \
                 one carries no downstream reference level (downstream_reference_level_m); a keyless family is \
                 only valid for a single-family plant"
            ),
        }
    }
}

impl std::error::Error for FphaFittingError {}

#[cfg(any(test, feature = "test-support"))]
impl FphaFittingError {
    /// One error per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        let hydro = || EntityLabel::hydro("Furnas", EntityId(6));
        vec![
            (
                "InsufficientPoints",
                Self::InsufficientPoints {
                    hydro: hydro(),
                    count: 0,
                },
            ),
            (
                "NonMonotonicVolume",
                Self::NonMonotonicVolume {
                    hydro: hydro(),
                    index: 2,
                    v_prev: 100.0,
                    v_curr: 90.0,
                },
            ),
            (
                "NonMonotonicHeight",
                Self::NonMonotonicHeight {
                    hydro: hydro(),
                    index: 2,
                    h_prev: 400.0,
                    h_curr: 399.0,
                },
            ),
            (
                "EmptyFittingWindow",
                Self::EmptyFittingWindow {
                    hydro: hydro(),
                    v_min: 100.0,
                    v_max: 50.0,
                },
            ),
            (
                "UncoveredFittingWindow",
                Self::UncoveredFittingWindow {
                    hydro: hydro(),
                    window_min: 0.0,
                    window_max: 200.0,
                    geometry_min: 10.0,
                    geometry_max: 150.0,
                },
            ),
            (
                "InsufficientDiscretization",
                Self::InsufficientDiscretization {
                    hydro: hydro(),
                    dimension: "volume".to_owned(),
                    value: 1,
                },
            ),
            (
                "InvalidProductionGrid",
                Self::InvalidProductionGrid {
                    hydro: hydro(),
                    stage_id: 3,
                    non_finite_points: 0,
                    max_generation_mw: 0.0,
                },
            ),
            (
                "ConvexHullFailed",
                Self::ConvexHullFailed {
                    hydro: hydro(),
                    stage_id: 3,
                    cause: HullError::Qhull { exit_code: 2 },
                },
            ),
            (
                "FitWithoutPlanes",
                Self::FitWithoutPlanes {
                    hydro: hydro(),
                    stage_id: 3,
                },
            ),
            (
                "NonFiniteFitCoefficient",
                Self::NonFiniteFitCoefficient {
                    hydro: hydro(),
                    stage_id: 3,
                    plane_index: 1,
                    gamma_0: 0.0,
                    gamma_v: f64::NAN,
                    gamma_q: 0.5,
                },
            ),
            (
                "FitBelowGrid",
                Self::FitBelowGrid {
                    hydro: hydro(),
                    stage_id: 3,
                    volume_hm3: 100.0,
                    flow_m3s: 250.0,
                    generation_mw: 80.0,
                    envelope_mw: 79.5,
                },
            ),
            (
                "NonPositiveAlpha",
                Self::NonPositiveAlpha {
                    hydro: hydro(),
                    alpha: -0.5,
                },
            ),
            (
                "InvalidCoefficient",
                Self::InvalidCoefficient {
                    hydro: hydro(),
                    plane_index: 2,
                    coefficient: FphaCoefficient::GammaV,
                    value: -0.01,
                },
            ),
            (
                "TailraceGap",
                Self::TailraceGap {
                    hydro: hydro(),
                    outflow_max_prev: 1000.0,
                    outflow_min_curr: 1200.0,
                },
            ),
            (
                "TailraceDiscontinuity",
                Self::TailraceDiscontinuity {
                    hydro: hydro(),
                    boundary: 800.0,
                    h_left: 100.0,
                    h_right: 101.5,
                },
            ),
            (
                "TailraceFamilyKeyMissing",
                Self::TailraceFamilyKeyMissing {
                    hydro: hydro(),
                    family_count: 2,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::{EntityId, EntityLabel};

    use super::{FphaCoefficient, FphaFittingError};
    use novomodelo_core::test_support::sample_coverage::assert_samples_in_declaration_order;

    #[test]
    fn every_fpha_fitting_error_variant_has_a_sample() {
        let samples = FphaFittingError::samples();
        assert_samples_in_declaration_order(include_str!("error.rs"), "FphaFittingError", &samples);
    }

    #[test]
    fn invalid_coefficient_display_cites_the_plant_label_and_the_rule() {
        let cases = [
            (
                FphaCoefficient::GammaV,
                -0.01,
                "gamma_v=-1.000000e-2 must be >= 0 (more storage should increase production)",
            ),
            (
                FphaCoefficient::GammaQ,
                -0.5,
                "gamma_q=-5.000000e-1 must be >= 0 (turbined flow should produce power)",
            ),
            (
                FphaCoefficient::GammaS,
                0.25,
                "gamma_s=2.500000e-1 must be <= 0 (spillage should not increase production)",
            ),
        ];
        for (coefficient, value, clause) in cases {
            let err = FphaFittingError::InvalidCoefficient {
                hydro: EntityLabel::hydro("Furnas", EntityId(6)),
                plane_index: 2,
                coefficient,
                value,
            };
            assert_eq!(
                err.to_string(),
                format!(
                    "Hydro \"Furnas\" (id=6): hyperplane 2 has an invalid coefficient: {clause}"
                )
            );
        }
    }
}
