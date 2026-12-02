//! Pins the forward worker bodies to zero Rust heap allocation after warm-up, on two workers and
//! the `HiGHS` backend: `run_forward_worker` under sampled traversal and the node-visit loop of
//! `enumerated_stage_worker` under enumerated traversal. The counter counts only allocations made
//! on rayon worker threads, which run these bodies; the sampler and noise-table rebuild, the
//! returned `ForwardResult` and the rank-level aggregation run on the calling thread and are not
//! counted. Two workers are required: rayon folds a single workspace inline on the calling
//! thread, where the counter cannot see it. Allocations inside the linked C++ solver are not
//! counted.
//!
//! The counter is global, so this binary holds exactly one test.

#![cfg(feature = "test-support")]
#![allow(clippy::expect_used, clippy::panic)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use novomodelo_io::config::{BackwardScheduler, StoppingRuleConfig, TrainingSelection};
use novomodelo_sddp::test_support::{
    BackwardPhaseProbe, KFanFixture, k_fan_setup_enumerated, with_backward_phase_probe,
};

mod common;
use common::in_code_studies::{FphaLagOptions, fpha_lag_study_with};
use common::stored_cut_oracles::apply_oracle_config;
use common::{StubComm, build_setup_in_code_with_models};

const THREADS: usize = 2;
const FORWARD_PASSES: u32 = 4;
const OPENINGS: usize = 3;
const K_FAN_WIDTH: usize = 3;
const MAX_WARM_UP_ITERATIONS: u32 = 5;
const SAMPLED_MEASURED_PASSES: u32 = 2;
const MAX_ITERATIONS: u32 = MAX_WARM_UP_ITERATIONS + 1 + SAMPLED_MEASURED_PASSES;

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

fn count_alloc() {
    if ARMED.load(Ordering::Relaxed) && rayon::current_thread_index().is_some() {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: every method is a verbatim forward to `System`, which upholds
// `GlobalAlloc`'s contract on its own; this wrapper only adds a counter
// increment around the call.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_alloc();
        // SAFETY: `layout` is forwarded unchanged to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr`/`layout` are forwarded unchanged to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_alloc();
        // SAFETY: `ptr`/`layout`/`new_size` are forwarded unchanged to
        // `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn arm() {
    ALLOC_COUNT.store(0, Ordering::Relaxed);
    ARMED.store(true, Ordering::Relaxed);
}

fn disarm() -> usize {
    ARMED.store(false, Ordering::Relaxed);
    ALLOC_COUNT.load(Ordering::Relaxed)
}

/// Runs full iterations until a cut row is frozen past the root, then one more.
/// Returns the last iteration run.
fn warm_up(probe: &mut BackwardPhaseProbe<'_, StubComm>, leg: &str) -> u64 {
    let mut iteration = 0;
    while iteration < u64::from(MAX_WARM_UP_ITERATIONS) && probe.frozen_rows_past_root() == 0 {
        iteration += 1;
        probe
            .run_iteration(iteration)
            .unwrap_or_else(|e| panic!("{leg}: warm-up iteration {iteration} failed: {e}"));
    }
    assert!(
        probe.frozen_rows_past_root() > 0,
        "{leg}: no cut row is frozen at a pinned successor stage after {iteration} warm-up iterations"
    );
    iteration += 1;
    probe
        .run_iteration(iteration)
        .unwrap_or_else(|e| panic!("{leg}: warm-up iteration {iteration} failed: {e}"));
    iteration
}

fn measure_forward_pass(
    probe: &mut BackwardPhaseProbe<'_, StubComm>,
    leg: &str,
    iteration: u64,
) -> usize {
    arm();
    let result = probe.run_forward_pass_only(iteration);
    let observed = disarm();
    drop(result.unwrap_or_else(|e| panic!("{leg}: measured forward pass {iteration} failed: {e}")));
    observed
}

fn the_counter_sees_allocations_made_on_a_rayon_thread() -> usize {
    arm();
    rayon::scope(|scope| {
        scope.spawn(|_| {
            black_box(Vec::<u8>::with_capacity(64));
        });
    });
    disarm()
}

#[test]
fn the_forward_worker_bodies_allocate_nothing_after_warm_up() {
    let on_rayon_thread = the_counter_sees_allocations_made_on_a_rayon_thread();
    assert!(
        on_rayon_thread > 0,
        "the counter missed an allocation made on a rayon thread"
    );

    let (system, mut config, hydro_models) = fpha_lag_study_with(FphaLagOptions {
        openings: OPENINGS,
        ..FphaLagOptions::default()
    });
    apply_oracle_config(&mut config);
    config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
    config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
        limit: MAX_ITERATIONS,
    }]);
    let mut setup = build_setup_in_code_with_models(system, &config, hydro_models);
    let sampled = with_backward_phase_probe(
        &mut setup,
        &StubComm,
        THREADS,
        BackwardScheduler::default(),
        |mut probe| {
            let warmed = warm_up(&mut probe, "sampled");
            (1..=SAMPLED_MEASURED_PASSES)
                .map(|offset| {
                    let iteration = warmed + u64::from(offset);
                    (
                        iteration,
                        measure_forward_pass(&mut probe, "sampled", iteration),
                    )
                })
                .collect::<Vec<_>>()
        },
    )
    .expect("the sampled probe session must build");
    for (iteration, observed) in sampled {
        assert_eq!(
            observed, 0,
            "sampled worker body allocated {observed} times in iteration {iteration}"
        );
    }

    let KFanFixture { mut setup, .. } = k_fan_setup_enumerated(K_FAN_WIDTH, MAX_ITERATIONS);
    let (iteration, observed) = with_backward_phase_probe(
        &mut setup,
        &StubComm,
        THREADS,
        BackwardScheduler::default(),
        |mut probe| {
            let iteration = warm_up(&mut probe, "enumerated") + 1;
            (
                iteration,
                measure_forward_pass(&mut probe, "enumerated", iteration),
            )
        },
    )
    .expect("the enumerated probe session must build");
    assert_eq!(
        observed, 0,
        "enumerated worker body allocated {observed} times in iteration {iteration}"
    );
}
