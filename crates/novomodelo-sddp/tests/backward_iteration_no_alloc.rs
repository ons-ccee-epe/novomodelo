//! Pins one warm backward phase to zero Rust heap allocation on every thread, under each
//! backward scheduler and each inflow residual distribution, with the bracket slab on. The
//! noise-term tables are on under the normal residual and off under the lognormal one, whose
//! study reaches both kernel branches. Allocations inside the linked C++ solver are not counted.
//!
//! The counter is global, so this binary holds exactly one test.

#![cfg(feature = "test-support")]
#![allow(clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use novomodelo_io::config::{
    BackwardScheduler, InflowResidualDistribution, StoppingRuleConfig, TrainingSelection,
};
use novomodelo_sddp::test_support::with_backward_phase_probe;

mod common;
#[path = "common/counting_alloc.rs"]
mod counting_alloc;
use common::in_code_studies::{FphaLagOptions, fpha_lag_study_with};
use common::stored_cut_oracles::apply_oracle_config;
use common::{StubComm, build_setup_in_code_with_models};
use counting_alloc::CountingAllocator;

const THREADS: usize = 2;
const FORWARD_PASSES: u32 = 4;
const OPENINGS: usize = 3;
const MAX_WARM_UP_ITERATIONS: u32 = 5;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

fn count_alloc() {
    if ARMED.load(Ordering::Relaxed) {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator::new(count_alloc);

#[test]
fn a_warm_backward_iteration_allocates_nothing_on_any_thread() {
    for (distribution, reach_the_fallback, backward_scheduler) in [
        (InflowResidualDistribution::Normal, false),
        (InflowResidualDistribution::Lognormal3p, true),
    ]
    .into_iter()
    .flat_map(|(distribution, reach_the_fallback)| {
        [
            BackwardScheduler::ByScenario {},
            BackwardScheduler::ByNode { block_size: None },
        ]
        .map(|scheduler| (distribution, reach_the_fallback, scheduler))
    }) {
        let label = format!("{distribution:?} {backward_scheduler:?}");
        let (system, mut config, hydro_models) = fpha_lag_study_with(FphaLagOptions {
            openings: OPENINGS,
            reach_the_fallback,
            ..FphaLagOptions::default()
        });
        config.modeling.inflow_residual.distribution = distribution;
        apply_oracle_config(&mut config);
        config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
        config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
            limit: MAX_WARM_UP_ITERATIONS + 1,
        }]);
        let mut setup = build_setup_in_code_with_models(system, &config, hydro_models);

        let (warm_up_iterations, slab_misses, frozen_rows, observed) = with_backward_phase_probe(
            &mut setup,
            &StubComm,
            THREADS,
            backward_scheduler,
            |mut probe| {
                let mut warm_up_iterations = 0;
                while warm_up_iterations < u64::from(MAX_WARM_UP_ITERATIONS)
                    && probe.frozen_rows_past_root() == 0
                {
                    warm_up_iterations += 1;
                    probe
                        .run_iteration(warm_up_iterations)
                        .expect("a warm-up iteration must succeed");
                }
                let measured = warm_up_iterations + 1;
                probe
                    .run_forward_phase(measured)
                    .expect("the measured forward phase must succeed");
                ALLOC_COUNT.store(0, Ordering::Relaxed);
                ARMED.store(true, Ordering::Relaxed);
                let backward = probe.run_backward_phase(measured);
                ARMED.store(false, Ordering::Relaxed);
                backward.expect("the measured backward phase must succeed");
                (
                    warm_up_iterations,
                    probe.slab_misses(),
                    probe.frozen_rows_past_root(),
                    ALLOC_COUNT.load(Ordering::Relaxed),
                )
            },
        )
        .expect("the probe session must build");

        assert!(
            frozen_rows > 0,
            "{label}: no cut row is frozen at a pinned successor stage after {warm_up_iterations} warm-up iterations"
        );
        assert_eq!(slab_misses, 0, "{label}: slab misses");
        assert_eq!(
            observed, 0,
            "{label}: the warm backward phase allocated {observed} times"
        );
    }
}
