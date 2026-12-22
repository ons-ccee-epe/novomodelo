//! Upper-envelope FPHA fitter: production cloud → hyperplanes.
//!
//! Evaluates the exact production function `generation(V, Q)` on the `(V, Q)`
//! grid (at spillage = 0 and lateral = 0) and fits planes
//! `generation = γ₀ + γ_V·V + γ_Q·Q` that bound the cloud from above. With
//! `S = max G` over the grid and the volume spread
//! `Δ = max_j (max_i G_ij − min_i G_ij)`, a cloud with `Δ ≤ τ·S`
//! ([`VOLUME_SPREAD_TOLERANCE`]) is fitted in the `(Q, generation)` plane by the
//! upper chain of the per-flow maxima, with `γ_V = +0.0`. Any other cloud is
//! fitted by the upper facets of its 3-D convex hull
//! ([`crate::hull::convex_hull_3d`]). A coplanar cloud, such as `G = c·Q`, has
//! no 3-D hull, so the routing is a correctness requirement, not an
//! optimisation. Both paths end in the same check of the fitted planes against
//! the grid.
//!
//! The grid axes come from the single grid-formula owner `super::grid::build_grid`
//! — the spillage axis it also produces is intentionally unused here, because
//! spillage is not a hull dimension (it is fixed at 0 in every cloud evaluation).

use novomodelo_core::EntityLabel;

use super::error::FphaFittingError;
use super::geometry::FittingBounds;
use super::grid::build_grid;
use super::production::ProductionFunction;
use crate::hull::{HullError, Hyperplane3d, convex_hull_3d};

/// An unscaled FPHA plane `generation = γ₀ + γ_V·V + γ_Q·Q (+ γ_S·s)`.
///
/// The single coefficient carrier the whole fitting pipeline threads: the hull
/// fitter emits it, the α correction scales it, the lateral secant writes its
/// `γ_S`, and validation reads its signs. The hull fitter sets `gamma_s = 0.0`:
/// the `γ_S` secant axis is a later refinement and spillage is not a hull
/// dimension. The intercept is NOT scaled by α — that scaling is applied by the
/// α correction before conversion to `super::FphaPlane`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_field_names)]
pub(crate) struct RawPlane {
    /// Intercept `γ₀` (NOT scaled by α).
    pub gamma_0: f64,
    /// Volume gradient `γ_V` [MW / hm³]. Non-negative for upper-envelope facets.
    pub gamma_v: f64,
    /// Turbined-flow gradient `γ_Q` [MW / (m³/s)]. Non-negative for upper-envelope facets.
    pub gamma_q: f64,
    /// Spillage gradient `γ_S` [MW / (m³/s)]. `0.0` from the hull fitter; written by the secant.
    pub gamma_s: f64,
}

impl RawPlane {
    /// Evaluates the plane at `(v, q, s)`.
    pub(crate) fn evaluate(&self, v: f64, q: f64, s: f64) -> f64 {
        self.gamma_0 + self.gamma_v * v + self.gamma_q * q + self.gamma_s * s
    }
}

/// `τ`: a cloud whose volume spread `Δ` is at most `τ·S` is fitted as
/// volume-independent.
///
/// qhull fails on a cloud that is coplanar up to rounding: in measured cases
/// every cloud whose generation varied with storage by up to about `5e-13·S`
/// failed, so the threshold sits far above that. The projection keeps the
/// planes above every grid point, and the fit then ignores at most `Δ` of
/// storage dependence.
pub(crate) const VOLUME_SPREAD_TOLERANCE: f64 = 1e-6;

/// `τ_col`: a middle point of the volume-independent chain at most
/// `τ_col·S` above the chord of its neighbours is dropped.
///
/// Rounding in the production function puts the points of a linear `G = c·Q`
/// about one ulp off their line, so an exact test would emit one plane per
/// grid flow.
const COLLINEAR_TOLERANCE: f64 = 1e-12;

/// Base of the post-fit tolerance `ε = ENVELOPE_BASE_TOLERANCE + (nQ − 2)·τ_col`,
/// relative to `S`.
///
/// Each point the chain drops can sit up to `τ_col·S` above the final
/// segment, and at most `nQ − 2` points are dropped, so `ε` admits every
/// correct chain whatever the flow count.
const ENVELOPE_BASE_TOLERANCE: f64 = 1e-9;

/// Tolerance on the facet normal's `generation` component used to select
/// upper-envelope facets and reject near-vertical facets.
///
/// A facet with `|nz| ≤ EPS_NZ` is a side wall (near-vertical in `generation`);
/// dividing by such an `nz` would blow up the converted coefficients, and the
/// facet carries no concave over-approximation information, so it is dropped.
const EPS_NZ: f64 = 1e-9;

/// The planes of one fit and the storage dependence the fit dropped.
#[derive(Debug)]
pub(crate) struct HullFit {
    /// Upper-envelope planes: ascending `Q` on the volume-independent path,
    /// canonical facet order on the 3-D path.
    pub planes: Vec<RawPlane>,
    /// `Δ/S` when the cloud was fitted as volume-independent with `0 < Δ`;
    /// `None` when `Δ = 0` or the 3-D path ran.
    pub volume_spread_ratio: Option<f64>,
}

/// Build the `(V, Q, generation)` production cloud at spillage = 0 and lateral = 0.
///
/// The flow axis starts at `q = 0` (where `generation = 0`), so the zero-flow
/// column is the region's lower closure — no synthetic closing point is added.
/// Every point of one flow column shares the bits of its `q`, which
/// [`flow_profile`] groups on.
///
/// # Contract
///
/// Spillage and lateral inflow are NOT cloud dimensions: every point is evaluated
/// at `s = 0` and the production function carries no lateral term. Re-introducing
/// a spillage grid axis would make the cloud 4-D and break the `convex_hull_3d`
/// contract.
fn build_cloud(pf: &ProductionFunction, bounds: &FittingBounds) -> Vec<[f64; 3]> {
    let grid = build_grid(pf, bounds);

    let mut cloud = Vec::with_capacity(grid.v_points.len() * grid.q_points.len());
    for &v in &grid.v_points {
        for &q in &grid.q_points {
            let generation = pf.evaluate_capped(v, q, 0.0);
            cloud.push([v, q, generation]);
        }
    }

    cloud
}

/// Count of cloud points with a non-finite coordinate, and the largest
/// generation among the finite ones (`-inf` when there is none).
fn grid_maximum(cloud: &[[f64; 3]]) -> (usize, f64) {
    let mut non_finite_points = 0;
    let mut max_generation = f64::NEG_INFINITY;
    for point in cloud {
        if point.iter().all(|c| c.is_finite()) {
            max_generation = max_generation.max(point[2]);
        } else {
            non_finite_points += 1;
        }
    }
    (non_finite_points, max_generation)
}

/// The per-flow maxima `(q_j, max_i G_ij)` in ascending `q`, and the volume
/// spread `Δ`.
struct FlowProfile {
    upper: Vec<[f64; 2]>,
    volume_spread: f64,
}

/// Group the cloud by the bits of `q` after a `total_cmp` sort on `(q, G)`, so
/// the profile, signed zeros included, does not depend on the cloud's order.
fn flow_profile(cloud: &[[f64; 3]]) -> FlowProfile {
    let mut points: Vec<[f64; 2]> = cloud.iter().map(|p| [p[1], p[2]]).collect();
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));

    let mut upper = Vec::new();
    let mut volume_spread = 0.0_f64;
    for column in points.chunk_by(|a, b| a[0].to_bits() == b[0].to_bits()) {
        let lowest = column[0];
        let highest = column[column.len() - 1];
        volume_spread = volume_spread.max(highest[1] - lowest[1]);
        upper.push(highest);
    }
    FlowProfile {
        upper,
        volume_spread,
    }
}

/// How far `b` lies above the chord from `a` to `c`, each point `[q, G]`.
fn height_above_chord(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    b[1] - (a[1] + (c[1] - a[1]) * ((b[0] - a[0]) / (c[0] - a[0])))
}

/// Fit the upper monotone chain of the per-flow maxima, starting at the origin.
///
/// A middle point at most `τ_col·S` above the chord of its neighbours is
/// dropped; the origin and the last point never are. Each chain segment becomes
/// one plane with `γ_V = +0.0`, `γ_Q` the segment slope and
/// `γ₀ = G_a − γ_Q·q_a`; the first plane's `γ₀` is `+0.0`, so it passes
/// through the origin. A segment with a negative slope is kept: a generation that
/// falls at the end of the grid then fails the `γ_Q` sign check as on the 3-D
/// path.
fn fit_flow_chain(upper: &[[f64; 2]], max_generation: f64) -> Vec<RawPlane> {
    let drop_height = COLLINEAR_TOLERANCE * max_generation;
    let mut chain: Vec<[f64; 2]> = Vec::with_capacity(upper.len() + 1);
    chain.push([0.0, 0.0]);
    for &point in upper.iter().filter(|p| p[0] > 0.0) {
        while let [.., a, b] = chain.as_slice() {
            if height_above_chord(*a, *b, point) > drop_height {
                break;
            }
            chain.pop();
        }
        chain.push(point);
    }

    chain
        .windows(2)
        .enumerate()
        .map(|(k, segment)| {
            let [q_a, g_a] = segment[0];
            let [q_b, g_b] = segment[1];
            let gamma_q = (g_b - g_a) / (q_b - q_a);
            RawPlane {
                gamma_0: if k == 0 { 0.0 } else { g_a - gamma_q * q_a },
                gamma_v: 0.0,
                gamma_q,
                gamma_s: 0.0,
            }
        })
        .collect()
}

/// Convert an upper-envelope facet to a plane `generation = γ₀ + γ_V·V + γ_Q·Q`.
///
/// # Sign contract
///
/// `convex_hull_3d` returns each facet as `nx·V + ny·Q + nz·generation + offset = 0`
/// with an OUTWARD unit normal. An upper-envelope facet — one that bounds the
/// cloud from above in the `generation` direction — has `nz > 0` (verified empirically
/// against a known concave cloud). Solving for `generation` divides through by `-nz`:
///
/// ```text
/// γ_V = -nx / nz,   γ_Q = -ny / nz,   γ₀ = -offset / nz
/// ```
///
/// The wrong-but-compiling alternative is to keep the LOWER-envelope facets
/// (`nz < 0`); those bound the cloud from below and yield a convex
/// under-approximation, the opposite of the concave over-approximation FPHA
/// requires. Dividing by `nz` (not `-nz`) flips every coefficient sign,
/// producing `γ_V ≤ 0` / `γ_Q ≤ 0` which violates the downstream sign
/// convention. For an upper facet `nx, ny ≤ 0` and `nz > 0`, so `γ_V, γ_Q ≥ 0`,
/// matching the `RawPlane` sign convention.
fn facet_to_plane(facet: &Hyperplane3d) -> RawPlane {
    let nz = facet.normal[2];
    RawPlane {
        gamma_0: -facet.offset / nz,
        gamma_v: -facet.normal[0] / nz,
        gamma_q: -facet.normal[1] / nz,
        gamma_s: 0.0,
    }
}

/// Fit the upper facets of the cloud's 3-D convex hull.
///
/// A facet is kept iff its outward normal has a POSITIVE `generation` component
/// (`nz > EPS_NZ`); lower facets and near-vertical side walls are dropped.
/// `Qt` triangulation splits each flat hull face into several facets sharing one
/// plane, so the planes are deduplicated on the exact bits of `(γ₀, γ_V, γ_Q)`,
/// first occurrence kept. Both steps preserve `convex_hull_3d`'s canonical facet
/// order, so the result is a function of the cloud set; a tolerance-based merge
/// here would be order-dependent.
///
/// # Errors
///
/// The [`HullError`] of `convex_hull_3d`, among them every non-zero qhull exit.
fn fit_hull_facets(cloud: &[[f64; 3]]) -> Result<Vec<RawPlane>, HullError> {
    let facets = convex_hull_3d(cloud)?;

    let mut planes: Vec<RawPlane> = facets
        .iter()
        .filter(|f| f.normal[2] > EPS_NZ)
        .map(facet_to_plane)
        .collect();

    let mut seen: Vec<(u64, u64, u64)> = Vec::with_capacity(planes.len());
    planes.retain(|p| {
        let key = (
            p.gamma_0.to_bits(),
            p.gamma_v.to_bits(),
            p.gamma_q.to_bits(),
        );
        if seen.contains(&key) {
            false
        } else {
            seen.push(key);
            true
        }
    });

    Ok(planes)
}

/// The post-fit tolerance `ε` relative to `S` for a grid with `n_flow_points`
/// flows.
fn envelope_tolerance(n_flow_points: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let droppable_points = n_flow_points.saturating_sub(2) as f64;
    ENVELOPE_BASE_TOLERANCE + droppable_points * COLLINEAR_TOLERANCE
}

/// Check a fitted plane set against the cloud it was fitted to: at least one
/// plane, every coefficient finite, and `min_k P_k(V_i, q_j) ≥ G_ij − ε·S` at
/// every grid point. It runs before the α correction and the plane reduction,
/// which by design stop covering every point.
///
/// # Errors
///
/// [`FphaFittingError::FitWithoutPlanes`], [`FphaFittingError::NonFiniteFitCoefficient`]
/// for the first such plane, or [`FphaFittingError::FitBelowGrid`] at the point
/// of largest shortfall (the first one on a tie, in cloud order).
fn check_fitted_planes(
    planes: &[RawPlane],
    cloud: &[[f64; 3]],
    max_generation: f64,
    n_flow_points: usize,
    hydro: &EntityLabel,
    stage_id: i32,
) -> Result<(), FphaFittingError> {
    if planes.is_empty() {
        return Err(FphaFittingError::FitWithoutPlanes {
            hydro: hydro.clone(),
            stage_id,
        });
    }

    if let Some((plane_index, plane)) = planes
        .iter()
        .enumerate()
        .find(|(_, p)| !(p.gamma_0.is_finite() && p.gamma_v.is_finite() && p.gamma_q.is_finite()))
    {
        return Err(FphaFittingError::NonFiniteFitCoefficient {
            hydro: hydro.clone(),
            stage_id,
            plane_index,
            gamma_0: plane.gamma_0,
            gamma_v: plane.gamma_v,
            gamma_q: plane.gamma_q,
        });
    }

    let tolerance = envelope_tolerance(n_flow_points) * max_generation;
    let mut worst: Option<(f64, [f64; 3], f64)> = None;
    for &[v, q, generation] in cloud {
        let envelope = planes
            .iter()
            .map(|p| p.evaluate(v, q, 0.0))
            .fold(f64::INFINITY, f64::min);
        let shortfall = (generation - tolerance) - envelope;
        if shortfall > 0.0 && worst.is_none_or(|(largest, ..)| shortfall > largest) {
            worst = Some((shortfall, [v, q, generation], envelope));
        }
    }

    match worst {
        None => Ok(()),
        Some((_, [volume_hm3, flow_m3s, generation_mw], envelope_mw)) => {
            Err(FphaFittingError::FitBelowGrid {
                hydro: hydro.clone(),
                stage_id,
                volume_hm3,
                flow_m3s,
                generation_mw,
                envelope_mw,
            })
        }
    }
}

/// Fit upper-envelope FPHA planes to the production cloud of `pf` over `bounds`.
///
/// # Errors
///
/// The errors of [`fit_production_cloud`].
pub(crate) fn fit_hull_planes(
    pf: &ProductionFunction,
    bounds: &FittingBounds,
    hydro: &EntityLabel,
    stage_id: i32,
) -> Result<HullFit, FphaFittingError> {
    fit_production_cloud(&build_cloud(pf, bounds), hydro, stage_id)
}

/// Fit upper-envelope planes to a `(V, Q, generation)` grid cloud.
///
/// Checks the grid, routes the cloud to the volume-independent chain when
/// `Δ ≤ τ·S` and to the 3-D hull otherwise (module docs), then checks the planes
/// against the grid ([`check_fitted_planes`]). The routing lives here so every
/// caller, tests included, takes the same path for the same cloud.
///
/// # Determinism
///
/// Both paths return a function of the cloud set: the chain reads a
/// `total_cmp`-sorted profile and runs in plain `f64` with no fused
/// multiply-add, and the hull path keeps `convex_hull_3d`'s canonical facet
/// order. The plane `Vec` is therefore independent of the grid's declaration
/// order.
///
/// # Errors
///
/// | Condition | Error variant |
/// |-----------|---------------|
/// | A grid point is not finite, or `S ≤ 0` | [`FphaFittingError::InvalidProductionGrid`] |
/// | The 3-D hull fails, any qhull exit included | [`FphaFittingError::ConvexHullFailed`] |
/// | The post-fit check fails | the variants of [`check_fitted_planes`] |
fn fit_production_cloud(
    cloud: &[[f64; 3]],
    hydro: &EntityLabel,
    stage_id: i32,
) -> Result<HullFit, FphaFittingError> {
    let (non_finite_points, max_generation) = grid_maximum(cloud);
    if non_finite_points > 0 || max_generation <= 0.0 {
        return Err(FphaFittingError::InvalidProductionGrid {
            hydro: hydro.clone(),
            stage_id,
            non_finite_points,
            max_generation_mw: max_generation,
        });
    }

    let profile = flow_profile(cloud);
    let (planes, volume_spread_ratio) = if profile.volume_spread
        <= VOLUME_SPREAD_TOLERANCE * max_generation
    {
        let spread = (profile.volume_spread > 0.0).then(|| profile.volume_spread / max_generation);
        (fit_flow_chain(&profile.upper, max_generation), spread)
    } else {
        let planes =
            fit_hull_facets(cloud).map_err(|cause| FphaFittingError::ConvexHullFailed {
                hydro: hydro.clone(),
                stage_id,
                cause,
            })?;
        (planes, None)
    };

    check_fitted_planes(
        &planes,
        cloud,
        max_generation,
        profile.upper.len(),
        hydro,
        stage_id,
    )?;

    Ok(HullFit {
        planes,
        volume_spread_ratio,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::similar_names
)]
mod tests {
    use novomodelo_core::{
        EfficiencyModel, EntityId, EntityLabel, HydraulicLossesModel, TailraceModel,
    };
    use novomodelo_io::extensions::HydroGeometryRow;
    use proptest::prelude::*;
    use proptest::test_runner::RngSeed;

    use super::super::error::FphaFittingError;
    use super::super::geometry::{FittingBounds, ForebayTable};
    use super::super::production::{ProductionFunction, TailraceSource};
    use super::super::rng::SplitMix64;
    use super::{
        HullFit, RawPlane, VOLUME_SPREAD_TOLERANCE, build_cloud, check_fitted_planes,
        envelope_tolerance, fit_hull_facets, fit_hull_planes, fit_production_cloud, grid_maximum,
    };
    use crate::hull::HullError;

    /// A 4-point VHA row.
    fn row(volume_hm3: f64, height_m: f64) -> HydroGeometryRow {
        HydroGeometryRow {
            hydro_id: EntityId::from(1),
            volume_hm3,
            height_m,
            area_km2: 0.0,
        }
    }

    /// Resolved fitting bounds for a 6×6 `(V, Q)` grid over `[0, 30_000]` hm³.
    fn test_bounds() -> FittingBounds {
        FittingBounds {
            v_min: 0.0,
            v_max: 30_000.0,
            n_volume_points: 6,
            n_flow_points: 6,
        }
    }

    /// The two synthesized samples `resolve_fitting_bounds` gives a run-of-river
    /// plant at `v0 = 15_000` hm³.
    fn single_volume_bounds() -> FittingBounds {
        FittingBounds {
            v_min: 14_998.0,
            v_max: 15_002.0,
            n_volume_points: 2,
            n_flow_points: 6,
        }
    }

    fn production_function(
        name: &str,
        rows: &[HydroGeometryRow],
        tailrace: Option<TailraceModel>,
        losses_and_efficiency: bool,
    ) -> ProductionFunction {
        let forebay = ForebayTable::new(rows, EntityLabel::hydro(name, EntityId(1)))
            .expect("valid VHA curve");
        ProductionFunction::new(
            forebay,
            TailraceSource::Entity(tailrace),
            losses_and_efficiency.then_some(&HydraulicLossesModel::Constant { value_m: 2.0 }),
            losses_and_efficiency.then_some(&EfficiencyModel::Constant { value: 0.92 }),
            3_000.0,
            name.to_owned(),
        )
    }

    fn falling_head_tailrace() -> TailraceModel {
        TailraceModel::Polynomial {
            coefficients: vec![0.0, 0.0008, -2e-8],
        }
    }

    /// Strictly concave in both `V` and `Q`: a rising-then-flattening forebay and a
    /// tailrace whose head drops with outflow give the upper hull several facets.
    fn concave_production_function() -> ProductionFunction {
        let rows = [
            row(0.0, 380.0),
            row(10_000.0, 396.0),
            row(20_000.0, 404.0),
            row(30_000.0, 408.0),
        ];
        production_function("Concave", &rows, Some(falling_head_tailrace()), true)
    }

    /// Varies with `V` and is linear in `Q`: a sloped forebay and no tailrace.
    fn sloped_production_function() -> ProductionFunction {
        let rows = [row(0.0, 380.0), row(30_000.0, 410.0)];
        production_function("Sloped", &rows, None, false)
    }

    /// `generation = c·q` whatever the volume: a flat forebay and no tailrace.
    fn flat_production_function() -> ProductionFunction {
        let rows = [row(0.0, 400.0), row(30_000.0, 400.0)];
        production_function("Flat", &rows, None, false)
    }

    /// The flat fixture with a forebay that rises `rise_m` over the volume range,
    /// so generation varies with storage by about `rise_m / 400` of its largest value.
    fn nearly_flat_production_function(rise_m: f64) -> ProductionFunction {
        let rows = [row(0.0, 400.0), row(30_000.0, 400.0 + rise_m)];
        production_function("NearlyFlat", &rows, None, false)
    }

    /// A flat forebay and a tailrace whose head drops with outflow: independent of
    /// `V` and strictly concave in `Q`.
    fn run_of_river_production_function() -> ProductionFunction {
        let rows = [row(0.0, 400.0), row(30_000.0, 400.0)];
        production_function("RunOfRiver", &rows, Some(falling_head_tailrace()), true)
    }

    fn label() -> EntityLabel {
        EntityLabel::hydro("Fixture", EntityId(1))
    }

    fn fit(pf: &ProductionFunction, bounds: &FittingBounds) -> HullFit {
        fit_hull_planes(pf, bounds, &label(), 0).expect("the fixture cloud fits")
    }

    /// The pointwise minimum of the planes, the envelope the LP applies.
    fn envelope(planes: &[RawPlane], v: f64, q: f64) -> f64 {
        planes
            .iter()
            .map(|p| p.evaluate(v, q, 0.0))
            .fold(f64::INFINITY, f64::min)
    }

    fn largest_generation(cloud: &[[f64; 3]]) -> f64 {
        cloud.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max)
    }

    fn assert_covers(planes: &[RawPlane], cloud: &[[f64; 3]]) {
        let tolerance = 1e-9 * largest_generation(cloud);
        for &[v, q, generation] in cloud {
            let lowest = envelope(planes, v, q);
            assert!(
                lowest >= generation - tolerance,
                "the planes pass below (v={v}, q={q}): {lowest} < {generation}"
            );
        }
    }

    fn plane_bits(planes: &[RawPlane]) -> Vec<[u64; 4]> {
        planes
            .iter()
            .map(|p| {
                [
                    p.gamma_0.to_bits(),
                    p.gamma_v.to_bits(),
                    p.gamma_q.to_bits(),
                    p.gamma_s.to_bits(),
                ]
            })
            .collect()
    }

    fn shuffled(cloud: &[[f64; 3]], seed: u64) -> Vec<[f64; 3]> {
        let mut rng = SplitMix64::new(seed);
        let mut points = cloud.to_vec();
        for i in (1..points.len()).rev() {
            #[allow(clippy::cast_possible_truncation)]
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            points.swap(i, j);
        }
        points
    }

    fn ulp_distance(a: f64, b: f64) -> u64 {
        assert!(a > 0.0 && b > 0.0, "ulp distance of positive values only");
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn upper_envelope_is_outer_approximation_on_concave_function() {
        let pf = concave_production_function();
        let bounds = test_bounds();
        let fitted = fit(&pf, &bounds);
        assert!(
            fitted.planes.len() > 1,
            "a concave cloud has several facets"
        );
        assert_covers(&fitted.planes, &build_cloud(&pf, &bounds));
        assert_eq!(fitted.volume_spread_ratio, None);
    }

    #[test]
    fn upper_envelope_planes_have_valid_coefficient_signs() {
        let planes = fit(&concave_production_function(), &test_bounds()).planes;
        for (idx, plane) in planes.iter().enumerate() {
            assert!(
                plane.gamma_v >= -1e-10,
                "plane {idx}: gamma_v={}",
                plane.gamma_v
            );
            assert!(
                plane.gamma_q >= -1e-10,
                "plane {idx}: gamma_q={}",
                plane.gamma_q
            );
            assert_eq!(plane.gamma_s.to_bits(), 0.0_f64.to_bits(), "plane {idx}");
        }
    }

    #[test]
    fn cloud_samples_grid_at_zero_spillage_with_zero_flow_floor() {
        let pf = concave_production_function();
        let bounds = test_bounds();
        let cloud = build_cloud(&pf, &bounds);

        assert_eq!(
            cloud.len(),
            bounds.n_volume_points * bounds.n_flow_points,
            "cloud must be exactly the grid nodes, with no appended point"
        );
        for &[v, q, generation] in &cloud {
            assert_eq!(
                generation,
                pf.evaluate_capped(v, q, 0.0),
                "cloud generation at (v={v}, q={q}) must be the capped value at spillage = 0"
            );
        }

        let zero_flow: Vec<_> = cloud.iter().filter(|p| p[1] == 0.0).collect();
        assert_eq!(zero_flow.len(), bounds.n_volume_points);
        for p in zero_flow {
            assert_eq!(p[2], 0.0, "production is zero at zero flow");
        }
    }

    #[test]
    fn capacity_ceiling_clips_cloud_and_yields_flat_cap_plane() {
        let cap = 5_000.0_f64;
        let pf = concave_production_function().with_max_generation_mw(cap);
        let bounds = test_bounds();

        let v_top = bounds.v_max;
        let q_top = pf.max_turbined_m3s;
        assert!(
            pf.evaluate(v_top, q_top, 0.0) > cap,
            "fixture must exceed the ceiling for this test to bite"
        );
        assert_eq!(pf.evaluate_capped(v_top, q_top, 0.0), cap);
        for &[_, _, generation] in &build_cloud(&pf, &bounds) {
            assert!(
                generation <= cap,
                "cloud generation {generation} exceeds the cap {cap}"
            );
        }

        let planes = fit(&pf, &bounds).planes;
        assert!(
            planes.iter().any(|p| p.gamma_v.abs() < 1e-6
                && p.gamma_q.abs() < 1e-6
                && (p.gamma_0 - cap).abs() < 1.0),
            "expected a flat generation <= cap plane near {cap}, got {planes:?}"
        );
    }

    #[test]
    fn the_hull_path_is_bit_identical_under_cloud_shuffles() {
        let cloud = build_cloud(&concave_production_function(), &test_bounds());
        let reference = fit_production_cloud(&cloud, &label(), 0).expect("valid hull");
        for seed in 1..=8 {
            let again =
                fit_production_cloud(&shuffled(&cloud, seed), &label(), 0).expect("valid hull");
            assert_eq!(
                plane_bits(&again.planes),
                plane_bits(&reference.planes),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn sloped_function_yields_outer_approximation_planes() {
        let pf = sloped_production_function();
        let bounds = test_bounds();
        let fitted = fit(&pf, &bounds);
        assert!(!fitted.planes.is_empty());
        assert_covers(&fitted.planes, &build_cloud(&pf, &bounds));
    }

    #[test]
    fn a_linear_volume_independent_cloud_fits_one_plane_through_the_origin() {
        let pf = flat_production_function();
        let bounds = test_bounds();
        let fitted = fit(&pf, &bounds);

        let [plane] = fitted.planes.as_slice() else {
            panic!("expected exactly one plane, got {:?}", fitted.planes);
        };
        assert_eq!(plane.gamma_0.to_bits(), 0.0_f64.to_bits());
        assert_eq!(plane.gamma_v.to_bits(), 0.0_f64.to_bits());
        let slope = pf.evaluate(bounds.v_min, 1.0, 0.0);
        assert!(
            ulp_distance(plane.gamma_q, slope) <= 4,
            "gamma_q={} is more than 4 ulp from c={slope}",
            plane.gamma_q
        );
        assert_eq!(fitted.volume_spread_ratio, None);
    }

    #[test]
    fn a_volume_independent_fit_has_positive_zero_gamma_v_on_every_plane() {
        let planes = fit(&run_of_river_production_function(), &single_volume_bounds()).planes;
        assert!(!planes.is_empty());
        for (idx, plane) in planes.iter().enumerate() {
            assert_eq!(plane.gamma_v.to_bits(), 0.0_f64.to_bits(), "plane {idx}");
            assert_eq!(plane.gamma_s.to_bits(), 0.0_f64.to_bits(), "plane {idx}");
        }
    }

    #[test]
    fn a_volume_independent_fit_lists_planes_in_ascending_flow_with_falling_slopes() {
        let pf = run_of_river_production_function();
        let bounds = single_volume_bounds();
        let planes = fit(&pf, &bounds).planes;

        assert_eq!(
            planes.len(),
            bounds.n_flow_points - 1,
            "a strictly concave profile keeps every grid flow as a chain vertex"
        );
        assert_eq!(planes[0].gamma_0.to_bits(), 0.0_f64.to_bits());
        for pair in planes.windows(2) {
            assert!(
                pair[1].gamma_q < pair[0].gamma_q,
                "slopes fall along the chain"
            );
        }
        assert_covers(&planes, &build_cloud(&pf, &bounds));
    }

    #[test]
    fn the_volume_independent_fit_is_bit_identical_under_row_and_column_shuffles() {
        let cloud = build_cloud(&run_of_river_production_function(), &test_bounds());
        let reference = fit_production_cloud(&cloud, &label(), 0).expect("valid fit");
        assert!(
            reference.planes.iter().all(|p| p.gamma_v.to_bits() == 0),
            "the fixture takes the volume-independent path"
        );
        for seed in 1..=16 {
            let again =
                fit_production_cloud(&shuffled(&cloud, seed), &label(), 0).expect("valid fit");
            assert_eq!(
                plane_bits(&again.planes),
                plane_bits(&reference.planes),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn the_volume_spread_routes_the_fit_and_reports_only_a_projected_nonzero_spread() {
        let bounds = test_bounds();

        let flat = fit(&nearly_flat_production_function(0.0), &bounds);
        assert_eq!(flat.volume_spread_ratio, None);
        assert!(flat.planes.iter().all(|p| p.gamma_v.to_bits() == 0));

        let half = fit(
            &nearly_flat_production_function(400.0 * VOLUME_SPREAD_TOLERANCE / 2.0),
            &bounds,
        );
        let ratio = half
            .volume_spread_ratio
            .expect("a spread within the tolerance is projected and reported");
        assert!(
            ratio > 0.0 && ratio <= VOLUME_SPREAD_TOLERANCE,
            "ratio {ratio}"
        );
        assert!(half.planes.iter().all(|p| p.gamma_v.to_bits() == 0));

        let double = fit(
            &nearly_flat_production_function(400.0 * VOLUME_SPREAD_TOLERANCE * 2.0),
            &bounds,
        );
        assert_eq!(double.volume_spread_ratio, None);
        assert!(
            double.planes.iter().any(|p| p.gamma_v > 0.0),
            "a spread beyond the tolerance takes the 3-D hull, which keeps gamma_v"
        );
    }

    #[test]
    fn a_coplanar_cloud_on_the_hull_path_fails_with_its_qhull_exit() {
        let cloud = build_cloud(&flat_production_function(), &test_bounds());
        match fit_hull_facets(&cloud) {
            Err(HullError::Qhull { exit_code }) => assert_ne!(exit_code, 0),
            other => panic!("expected a qhull exit, got {other:?}"),
        }
    }

    #[test]
    fn a_grid_without_positive_generation_is_an_invalid_production_grid() {
        let rows = [row(0.0, 400.0), row(30_000.0, 400.0)];
        let drowned = production_function(
            "Drowned",
            &rows,
            Some(TailraceModel::Polynomial {
                coefficients: vec![500.0],
            }),
            false,
        );
        match fit_hull_planes(&drowned, &test_bounds(), &label(), 7) {
            Err(FphaFittingError::InvalidProductionGrid {
                stage_id,
                non_finite_points,
                max_generation_mw,
                ..
            }) => {
                assert_eq!(stage_id, 7);
                assert_eq!(non_finite_points, 0);
                assert_eq!(max_generation_mw, 0.0);
            }
            other => panic!("expected InvalidProductionGrid, got {other:?}"),
        }
    }

    #[test]
    fn a_grid_with_non_finite_points_is_an_invalid_production_grid() {
        let cloud = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, f64::NAN],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, f64::INFINITY],
            [2.0, 1.0, 5.0],
        ];
        assert_eq!(grid_maximum(&cloud), (2, 5.0));
        match fit_production_cloud(&cloud, &label(), 2) {
            Err(FphaFittingError::InvalidProductionGrid {
                non_finite_points: 2,
                max_generation_mw,
                ..
            }) => assert_eq!(max_generation_mw, 5.0),
            other => panic!("expected InvalidProductionGrid, got {other:?}"),
        }
        assert_eq!(
            grid_maximum(&[[0.0, 0.0, f64::NAN]]),
            (1, f64::NEG_INFINITY)
        );
    }

    #[test]
    fn the_post_fit_check_names_each_failure() {
        let cloud = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 10.0],
            [0.0, 2.0, 20.0],
            [1.0, 2.0, 19.0],
        ];
        let flat = |gamma_0: f64| RawPlane {
            gamma_0,
            gamma_v: 0.0,
            gamma_q: 0.0,
            gamma_s: 0.0,
        };
        let check = |planes: &[RawPlane]| check_fitted_planes(planes, &cloud, 20.0, 3, &label(), 4);

        assert!(matches!(
            check(&[]),
            Err(FphaFittingError::FitWithoutPlanes { stage_id: 4, .. })
        ));
        assert!(matches!(
            check(&[flat(30.0), flat(f64::NAN)]),
            Err(FphaFittingError::NonFiniteFitCoefficient { plane_index: 1, .. })
        ));
        match check(&[flat(15.0)]) {
            Err(FphaFittingError::FitBelowGrid {
                volume_hm3,
                flow_m3s,
                generation_mw,
                envelope_mw,
                ..
            }) => {
                assert_eq!([volume_hm3, flow_m3s, generation_mw], [0.0, 2.0, 20.0]);
                assert_eq!(envelope_mw, 15.0);
            }
            other => panic!("expected FitBelowGrid at the largest shortfall, got {other:?}"),
        }
        let tolerance = envelope_tolerance(3) * 20.0;
        assert!(check(&[flat(20.0 - tolerance / 2.0)]).is_ok());
        assert!(check(&[flat(20.0 - 2.0 * tolerance)]).is_err());
    }

    /// The two paths agree on a volume-independent cloud whose generation cap
    /// binds between two grid flows, so the chain has a sloped, a kink and a flat
    /// segment.
    #[test]
    fn the_volume_independent_and_forced_hull_paths_agree_with_a_mid_grid_cap() {
        let flat = flat_production_function();
        let cap = flat.evaluate(0.0, 1_500.0, 0.0);
        let pf = flat.with_max_generation_mw(cap);
        let bounds = test_bounds();
        let cloud = build_cloud(&pf, &bounds);

        let chain = fit(&pf, &bounds).planes;
        assert_eq!(chain.len(), 3, "origin, kink and cap segments: {chain:?}");
        let hull = fit_hull_facets(&cloud).expect("the capped cloud is full-dimensional");

        let generation_scale = cap;
        let flow_scale = cap / pf.max_turbined_m3s;
        let volume_scale = cap / (bounds.v_max - bounds.v_min);
        let close = |a: f64, b: f64, scale: f64| {
            (a - b).abs() <= 8.0 * f64::EPSILON * scale.max(a.abs()).max(b.abs())
        };
        let same = |a: &RawPlane, b: &RawPlane| {
            close(a.gamma_0, b.gamma_0, generation_scale)
                && close(a.gamma_q, b.gamma_q, flow_scale)
                && close(a.gamma_v, b.gamma_v, volume_scale)
        };
        for plane in &chain {
            assert!(
                hull.iter().any(|h| same(plane, h)),
                "no hull plane within 8 ulp of {plane:?}: {hull:?}"
            );
        }
        for plane in &hull {
            assert!(
                chain.iter().any(|c| same(plane, c)),
                "no chain plane within 8 ulp of {plane:?}: {chain:?}"
            );
        }
    }

    #[test]
    fn a_linear_cloud_with_thousands_of_flows_fits_one_plane() {
        let n_flow = 5_000;
        let delta = 200.0 * f64::EPSILON;
        let cloud = linear_cloud(&[delta, -delta], n_flow, None);
        let fitted = fit_production_cloud(&cloud, &label(), 0).expect("valid fit");
        assert_eq!(fitted.planes.len(), 1, "{:?}", fitted.planes);
        assert!(fitted.volume_spread_ratio.is_some_and(|r| r > 0.0));
    }

    const SLOPE: f64 = 0.9;
    const FLOW_STEP: f64 = 50.0;

    /// `G_ij = min(c·q_j·(1 + δ_i), cap)` on volumes `100·i` and flows `50·j`.
    fn linear_cloud(deltas: &[f64], n_flow: usize, cap: Option<f64>) -> Vec<[f64; 3]> {
        let mut cloud = Vec::with_capacity(deltas.len() * n_flow);
        for (i, delta) in deltas.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let v = 100.0 * i as f64;
            for j in 0..n_flow {
                #[allow(clippy::cast_precision_loss)]
                let q = FLOW_STEP * j as f64;
                let generation = SLOPE * q * (1.0 + delta);
                cloud.push([v, q, cap.map_or(generation, |c| generation.min(c))]);
            }
        }
        cloud
    }

    fn volume_delta() -> impl Strategy<Value = f64> {
        prop_oneof![
            Just(0.0),
            (-200_i32..=200).prop_map(|k| f64::from(k) * f64::EPSILON),
            Just(VOLUME_SPREAD_TOLERANCE / 2.0),
            Just(-VOLUME_SPREAD_TOLERANCE / 2.0),
            Just(2.0 * VOLUME_SPREAD_TOLERANCE),
            Just(-2.0 * VOLUME_SPREAD_TOLERANCE),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            rng_seed: RngSeed::Fixed(2503),
            ..ProptestConfig::with_cases(256)
        })]

        /// Every perturbed linear cloud fits, the planes cover the grid, and the
        /// path and the reported spread follow `Δ` against `τ·S`.
        #[test]
        fn perturbed_linear_clouds_fit_on_the_path_their_volume_spread_selects(
            deltas in prop::collection::vec(volume_delta(), 2..=10),
            n_flow in 2_usize..=20,
            cap_fraction in prop::option::of(0.3_f64..1.2),
        ) {
            #[allow(clippy::cast_precision_loss)]
            let top = SLOPE * FLOW_STEP * (n_flow - 1) as f64;
            let cloud = linear_cloud(&deltas, n_flow, cap_fraction.map(|f| f * top));

            let largest = largest_generation(&cloud);
            let mut spread = 0.0_f64;
            for j in 0..n_flow {
                let column = cloud.iter().skip(j).step_by(n_flow).map(|p| p[2]);
                let (low, high) = column.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), g| {
                    (l.min(g), h.max(g))
                });
                spread = spread.max(high - low);
            }

            let fitted = fit_production_cloud(&cloud, &label(), 0);
            prop_assert!(fitted.is_ok(), "{fitted:?}");
            let fitted = fitted.unwrap();
            prop_assert!(!fitted.planes.is_empty());
            assert_covers(&fitted.planes, &cloud);

            if spread <= VOLUME_SPREAD_TOLERANCE * largest {
                prop_assert!(fitted.planes.iter().all(|p| p.gamma_v.to_bits() == 0));
                prop_assert_eq!(
                    fitted.volume_spread_ratio,
                    (spread > 0.0).then(|| spread / largest)
                );
            } else {
                prop_assert_eq!(fitted.volume_spread_ratio, None);
            }
        }
    }
}
