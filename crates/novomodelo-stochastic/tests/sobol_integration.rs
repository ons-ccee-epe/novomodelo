//! Integration tests validating Sobol QMC statistical properties through the
//! full `generate_opening_tree` pipeline (`NoiseMethod::QmcSobol`).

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
    tree::qmc_sobol::{SobolPrecomputed, generate_qmc_sobol, scrambled_sobol_point},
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
fn make_stage_sobol(index: usize, id: i32, branching_factor: usize) -> Stage {
    make_stage(StageSpec {
        id,
        index: Some(index),
        season_id: Some(0),
        blocks: Vec::new(),
        scenario_config: ScenarioSourceConfig {
            branching_factor,
            noise_method: NoiseMethod::QmcSobol,
        },
        ..Default::default()
    })
}

/// One block — for use with `build_stochastic_context`.
fn make_stage_sobol_with_block(index: usize, id: i32, branching_factor: usize) -> Stage {
    make_stage(StageSpec {
        id,
        index: Some(index),
        season_id: Some(0),
        blocks: single_block("SINGLE", 744.0),
        scenario_config: ScenarioSourceConfig {
            branching_factor,
            noise_method: NoiseMethod::QmcSobol,
        },
        ..Default::default()
    })
}

/// An `n`-opening tree from the batch path and one from the per-scenario path,
/// both opening-major.
fn both_paths(seed: u64, n: usize, dim: usize) -> [Vec<f64>; 2] {
    let mut batch = vec![0.0_f64; n * dim];
    generate_qmc_sobol(seed, 0, n, dim, &mut batch);
    let ctx = SobolPrecomputed::new(seed, 0, 0, dim);
    let mut point = vec![0.0_f64; n * dim];
    for (scenario, out) in point.chunks_exact_mut(dim).enumerate() {
        let spec = NoisePointSpec {
            sampling_seed: seed,
            iteration: 0,
            scenario: scenario as u32,
            stream_id: 0,
            total_scenarios: n as u32,
            dim,
        };
        scrambled_sobol_point(&spec, &ctx, out);
    }
    [batch, point]
}

fn build_sobol_context(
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
        make_stage_sobol_with_block(0, 0, n_openings),
        make_stage_sobol_with_block(1, 1, n_openings),
        make_stage_sobol_with_block(2, 2, n_openings),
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
        .expect("build_sobol_context: system build must succeed");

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
    .expect("build_sobol_context: build_stochastic_context must succeed")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn sobol_2d_star_discrepancy() {
    let n = 64_usize;
    let stages = vec![make_stage_sobol(0, 0, n)];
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
        d_star < 0.1,
        "2D star discrepancy D*={d_star:.4} exceeds 0.1; \
         expected Sobol QMC to achieve low discrepancy for N={n} in 2D"
    );
}

#[test]
fn sobol_normal_statistics() {
    let n = 256_usize;
    let dim = 1_usize;
    let stages = vec![make_stage_sobol(0, 0, n)];
    let corr = identity_correlation(&[1]);

    let dims = ClassDimensions {
        n_hydros: dim,
        n_load_buses: 0,
        n_ncs: 0,
    };
    let tree = drawn_tree(12345, &stages, &corr, dims);

    let values: Vec<f64> = (0..n).map(|o| tree.opening(0, o)[0]).collect();

    let n_f = n as f64;
    let mean = values.iter().sum::<f64>() / n_f;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n_f - 1.0);
    let std = variance.sqrt();

    assert!(
        mean.abs() < 0.15,
        "mean {mean:.4} too far from 0.0 (tolerance 0.15); \
         expected Sobol QMC N(0,1) marginal"
    );
    assert!(
        (std - 1.0).abs() < 0.15,
        "std {std:.4} too far from 1.0 (tolerance 0.15); \
         expected Sobol QMC N(0,1) marginal"
    );
}

#[test]
fn sobol_correlation_applied() {
    let n = 256_usize;
    let rho = 0.8_f64;
    let stages = vec![make_stage_sobol(0, 0, n)];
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
         spectral correlation transform may not be applied correctly for Sobol QMC"
    );
}

/// `build_stochastic_context` sorts entities by `EntityId` internally, so the
/// order hydros are supplied to `SystemBuilder` must not change the opening tree.
#[test]
fn sobol_declaration_order_invariant() {
    let n_openings = 30_usize;

    let hydros_fwd = vec![sized_hydro(1), sized_hydro(2)];
    let hydros_rev = vec![sized_hydro(2), sized_hydro(1)];

    let ctx_fwd = build_sobol_context(hydros_fwd, n_openings, 42);
    let ctx_rev = build_sobol_context(hydros_rev, n_openings, 42);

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
fn sobol_point_wise_consistency() {
    let n = 64_usize;
    let dim = 3_usize;

    let ctx = SobolPrecomputed::new(77, 3, 1, dim);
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
        scrambled_sobol_point(&spec, &ctx, &mut output);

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
                 point-wise Sobol is not scenario-distinct"
            );
        }
    }
}

#[test]
fn sobol_no_opening_sits_at_the_quantile_clamp() {
    let clamp = quantile_clamp();
    for seed in 0..20_u64 {
        for n in [1, 2, 20, 50, 64, 100, 200, 256] {
            for (path, tree) in both_paths(seed, n, 10).iter().enumerate() {
                let lowest = tree.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(
                    lowest > clamp,
                    "seed={seed} n={n} path={path}: an opening sits at the clamp {clamp}"
                );
            }
        }
    }
}

/// One-dimensional property only: the affine scrambling keeps each coordinate's
/// `2^k`-prefix stratified, but not the two-dimensional net.
#[test]
fn sobol_first_2_pow_k_openings_fill_each_stratum_once() {
    let dim = 8;
    for seed in 0..20_u64 {
        for k in 1..=7 {
            let m = 1_usize << k;
            for (path, tree) in both_paths(seed, m, dim).iter().enumerate() {
                for d in 0..dim {
                    let coords: Vec<f64> = tree.chunks_exact(dim).map(|o| o[d]).collect();
                    let counts = normal_stratum_counts(&coords, m);
                    assert!(
                        counts.iter().all(|&c| c == 1),
                        "seed={seed} dim={d} k={k} path={path}: stratum counts {counts:?}"
                    );
                }
            }
        }
    }
}
