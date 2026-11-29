//! Integration tests validating Halton QMC statistical properties through the
//! full `generate_opening_tree` pipeline (`NoiseMethod::QmcHalton`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use novomodelo_core::{
    Hydro, SystemBuilder,
    scenario::{InflowModel, SamplingScheme},
    temporal::{NoiseMethod, ScenarioSourceConfig, Stage},
};
use novomodelo_stochastic::{
    ClassDimensions, ClassSchemes, NoisePointSpec, OpeningTreeInputs, build_stochastic_context,
    tree::qmc_halton::{HaltonPrecomputed, generate_qmc_halton, scrambled_halton_point},
};

mod common;
use common::{
    InflowModelSpec, StageSpec, correlated_correlation, deficit_bus, drawn_tree,
    identity_correlation, identity_correlation_model, make_inflow_model, make_stage, norm_cdf,
    normal_stratum_counts, quantile_clamp, single_block, sized_hydro,
};

// ---------------------------------------------------------------------------
// Helpers shared across tests
// ---------------------------------------------------------------------------

/// No blocks — for direct use with `generate_opening_tree`.
fn make_stage_halton(index: usize, id: i32, branching_factor: usize) -> Stage {
    make_stage(StageSpec {
        id,
        index: Some(index),
        season_id: Some(0),
        blocks: Vec::new(),
        scenario_config: ScenarioSourceConfig {
            branching_factor,
            noise_method: NoiseMethod::QmcHalton,
        },
        ..Default::default()
    })
}

/// One block — for use with `build_stochastic_context`.
fn make_stage_halton_with_block(index: usize, id: i32, branching_factor: usize) -> Stage {
    make_stage(StageSpec {
        id,
        index: Some(index),
        season_id: Some(0),
        blocks: single_block("SINGLE", 744.0),
        scenario_config: ScenarioSourceConfig {
            branching_factor,
            noise_method: NoiseMethod::QmcHalton,
        },
        ..Default::default()
    })
}

fn point_spec(seed: u64, scenario: usize, total: usize, dim: usize) -> NoisePointSpec {
    NoisePointSpec {
        sampling_seed: seed,
        iteration: 0,
        scenario: scenario as u32,
        stream_id: 0,
        total_scenarios: total as u32,
        dim,
    }
}

fn point_ctx(spec: &NoisePointSpec) -> HaltonPrecomputed {
    HaltonPrecomputed::new(spec.sampling_seed, spec.iteration, spec.stream_id, spec.dim)
}

/// An `n`-opening tree from the batch path and one from the per-scenario path,
/// both opening-major.
fn both_paths(seed: u64, n: usize, dim: usize) -> [Vec<f64>; 2] {
    let mut batch = vec![0.0_f64; n * dim];
    generate_qmc_halton(seed, 0, n, dim, &mut batch);
    let ctx = point_ctx(&point_spec(seed, 0, n, dim));
    let mut point = vec![0.0_f64; n * dim];
    for (scenario, out) in point.chunks_exact_mut(dim).enumerate() {
        scrambled_halton_point(&point_spec(seed, scenario, n, dim), &ctx, out);
    }
    [batch, point]
}

fn build_halton_context(
    hydros: Vec<Hydro>,
    n_openings: usize,
    base_seed: u64,
) -> novomodelo_stochastic::StochasticContext {
    let hydro_ids: Vec<i32> = {
        let mut ids: Vec<i32> = hydros.iter().map(|h| h.id.0).collect();
        ids.sort_unstable();
        ids
    };

    let stages = vec![
        make_stage_halton_with_block(0, 0, n_openings),
        make_stage_halton_with_block(1, 1, n_openings),
        make_stage_halton_with_block(2, 2, n_openings),
    ];

    let mut inflow_models: Vec<InflowModel> = Vec::new();
    for &hid in &hydro_ids {
        for &sid in &[0_i32, 1, 2] {
            inflow_models.push(make_inflow_model(InflowModelSpec {
                hydro_id: hid,
                stage_id: sid,
                ..Default::default()
            }));
        }
    }

    let system = SystemBuilder::new()
        .buses(vec![deficit_bus(0)])
        .hydros(hydros)
        .stages(stages)
        .inflow_models(inflow_models)
        .correlation(identity_correlation_model(&hydro_ids))
        .build()
        .expect("build_halton_context: system build must succeed");

    build_stochastic_context(
        &system,
        base_seed,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("build_halton_context: build_stochastic_context must succeed")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The 0.15 threshold is more generous than Sobol's 0.1 because the prime bases
/// (2, 3) produce slightly higher discrepancy than the Gray-code Sobol sequence
/// for small N.
#[test]
fn halton_2d_star_discrepancy() {
    let n = 64_usize;
    let stages = vec![make_stage_halton(0, 0, n)];
    let corr = identity_correlation(&[1, 2]);

    let dims = ClassDimensions {
        n_hydros: 2,
        n_load_buses: 0,
        n_ncs: 0,
    };
    let tree = drawn_tree(42, &stages, &corr, dims);

    assert_eq!(tree.n_stages(), 1);
    assert_eq!(tree.n_openings(0), n);

    let points: Vec<(f64, f64)> = (0..n)
        .map(|k| {
            let s = tree.opening(0, k);
            (norm_cdf(s[0]), norm_cdf(s[1]))
        })
        .collect();

    // D* = max over axis-aligned rectangles [0,u) x [0,v), evaluated at each point
    //      as the upper corner, of |#{points in [0,u) x [0,v)} / N - u*v|.
    let n_f = n as f64;
    let mut d_star = 0.0_f64;

    for &(ux, uy) in &points {
        let count = points
            .iter()
            .filter(|&&(px, py)| px < ux && py < uy)
            .count();
        let empirical = count as f64 / n_f;
        let discrepancy = (empirical - ux * uy).abs();
        d_star = d_star.max(discrepancy);
    }

    assert!(
        d_star < 0.15,
        "2D star discrepancy D*={d_star:.4} exceeds 0.15; \
         expected Halton QMC to achieve low discrepancy for N={n} in 2D"
    );
}

#[test]
fn halton_normal_statistics() {
    let n = 1000_usize;
    let dim = 1_usize;
    let stages = vec![make_stage_halton(0, 0, n)];
    let corr = identity_correlation(&[1]);

    let dims = ClassDimensions {
        n_hydros: dim,
        n_load_buses: 0,
        n_ncs: 0,
    };
    let tree = drawn_tree(42, &stages, &corr, dims);

    let values: Vec<f64> = (0..n).map(|o| tree.opening(0, o)[0]).collect();

    let n_f = n as f64;
    let mean = values.iter().sum::<f64>() / n_f;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n_f - 1.0);
    let std = variance.sqrt();

    assert!(
        mean.abs() < 0.15,
        "mean {mean:.4} too far from 0.0 (tolerance 0.15); \
         expected Halton QMC N(0,1) marginal"
    );
    assert!(
        (std - 1.0).abs() < 0.15,
        "std {std:.4} too far from 1.0 (tolerance 0.15); \
         expected Halton QMC N(0,1) marginal"
    );
}

#[test]
fn halton_correlation_applied() {
    let n = 256_usize;
    let rho = 0.8_f64;
    let stages = vec![make_stage_halton(0, 0, n)];
    let corr = correlated_correlation(&[1, 2], rho);

    let dims = ClassDimensions {
        n_hydros: 2,
        n_load_buses: 0,
        n_ncs: 0,
    };
    let tree = drawn_tree(54321, &stages, &corr, dims);

    let pairs: Vec<(f64, f64)> = (0..n)
        .map(|o| {
            let s = tree.opening(0, o);
            (s[0], s[1])
        })
        .collect();

    let n_f = n as f64;
    let mean_x = pairs.iter().map(|(x, _)| x).sum::<f64>() / n_f;
    let mean_y = pairs.iter().map(|(_, y)| y).sum::<f64>() / n_f;

    let cov_xy = pairs
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>()
        / (n_f - 1.0);
    let var_x = pairs.iter().map(|(x, _)| (x - mean_x).powi(2)).sum::<f64>() / (n_f - 1.0);
    let var_y = pairs.iter().map(|(_, y)| (y - mean_y).powi(2)).sum::<f64>() / (n_f - 1.0);

    let sample_corr = cov_xy / (var_x.sqrt() * var_y.sqrt());

    assert!(
        (sample_corr - rho).abs() < 0.15,
        "sample correlation {sample_corr:.4} too far from target {rho} (tolerance 0.15); \
         spectral correlation transform may not be applied correctly for Halton QMC"
    );
}

/// `build_stochastic_context` sorts entities by `EntityId` internally, so the
/// order hydros are supplied to `SystemBuilder` must not change the opening tree.
#[test]
fn halton_declaration_order_invariant() {
    let n_openings = 30_usize;

    let hydros_fwd = vec![sized_hydro(1), sized_hydro(2)];
    let hydros_rev = vec![sized_hydro(2), sized_hydro(1)];

    let ctx_fwd = build_halton_context(hydros_fwd, n_openings, 42);
    let ctx_rev = build_halton_context(hydros_rev, n_openings, 42);

    let tree_fwd = ctx_fwd.opening_tree();
    let tree_rev = ctx_rev.opening_tree();

    assert_eq!(
        tree_fwd.n_stages(),
        tree_rev.n_stages(),
        "n_stages must be identical regardless of entity insertion order"
    );

    for stage in 0..tree_fwd.n_stages() {
        assert_eq!(
            tree_fwd.n_openings(stage),
            tree_rev.n_openings(stage),
            "n_openings at stage={stage} must be identical regardless of insertion order"
        );
        for opening in 0..tree_fwd.n_openings(stage) {
            assert_eq!(
                tree_fwd.opening(stage, opening),
                tree_rev.opening(stage, opening),
                "opening tree data at stage={stage} opening={opening} must be bitwise \
                 identical regardless of entity insertion order"
            );
        }
    }
}

#[test]
fn halton_point_wise_consistency() {
    let n = 64_usize;
    let dim = 3_usize;

    let ctx = HaltonPrecomputed::new(77, 3, 1, dim);
    let mut outputs: Vec<Vec<f64>> = Vec::with_capacity(n);

    for scenario in 0..n {
        let spec = NoisePointSpec {
            sampling_seed: 77,
            iteration: 3,
            scenario: scenario as u32,
            stream_id: 1,
            total_scenarios: n as u32,
            dim,
        };
        let mut output = vec![0.0_f64; dim];
        scrambled_halton_point(&spec, &ctx, &mut output);

        for (d, &v) in output.iter().enumerate() {
            assert!(
                v.is_finite(),
                "non-finite value at scenario={scenario} dim={d}: {v}"
            );
        }

        outputs.push(output);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            assert_ne!(
                outputs[i], outputs[j],
                "scenarios {i} and {j} produced identical noise vectors — \
                 point-wise Halton is not scenario-distinct"
            );
        }
    }
}

#[test]
fn halton_no_opening_sits_at_the_quantile_clamp() {
    let clamp = quantile_clamp();
    for seed in 0..20_u64 {
        for (n, dim) in [
            (1, 10),
            (2, 10),
            (3, 3),
            (9, 3),
            (25, 4),
            (49, 4),
            (20, 10),
            (50, 10),
            (100, 10),
            (200, 10),
        ] {
            for (path, tree) in both_paths(seed, n, dim).iter().enumerate() {
                let lowest = tree.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(
                    lowest > clamp,
                    "seed={seed} n={n} dim={dim} path={path}: an opening sits at the clamp {clamp}"
                );
            }
        }
    }
}

/// Dimension `d` uses the `d`-th prime base, so its first `b^k` openings must
/// hit every stratum `[i/b^k, (i+1)/b^k)` exactly once.
#[test]
fn halton_first_b_pow_k_openings_fill_each_stratum_once() {
    for seed in 0..20_u64 {
        for (d, base) in [2_usize, 3, 5, 7, 11, 13].into_iter().enumerate() {
            let dim = d + 1;
            for k in 1..=2 {
                let m = base.pow(k);
                for (path, tree) in both_paths(seed, m, dim).iter().enumerate() {
                    let coords: Vec<f64> = tree.chunks_exact(dim).map(|o| o[d]).collect();
                    let counts = normal_stratum_counts(&coords, m);
                    assert!(
                        counts.iter().all(|&c| c == 1),
                        "seed={seed} base={base} k={k} path={path}: stratum counts {counts:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn halton_larger_tree_extends_smaller_tree() {
    for seed in 0..20_u64 {
        for (small, large, dim) in [(1, 2, 3), (9, 200, 3), (20, 100, 10), (50, 1000, 5)] {
            let small_paths = both_paths(seed, small, dim);
            let large_paths = both_paths(seed, large, dim);
            for (path, (s, l)) in small_paths.iter().zip(&large_paths).enumerate() {
                assert_eq!(
                    s[..],
                    l[..small * dim],
                    "seed={seed} small={small} large={large} dim={dim} path={path}"
                );
            }
        }
    }
}
