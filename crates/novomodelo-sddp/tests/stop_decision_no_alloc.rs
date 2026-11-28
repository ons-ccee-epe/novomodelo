//! Pins the stop decision and the convergence monitor's per-iteration update to
//! zero heap allocation, for both stopping modes and a rule set holding every
//! configurable rule kind, and the monitor of a resumed run to the same bound.
//! It pins the cross-rank upper-bound aggregation of a sampled and of an
//! enumerated forward to the same bound from its second call on.

#![allow(clippy::expect_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use novomodelo_comm::LocalBackend;
use novomodelo_sddp::forward::{ForwardBound, ForwardGatherScratch, ForwardResult, sync_forward};
use novomodelo_sddp::{
    ConvergenceMonitor, MonitorState, StoppingMode, StoppingRule, StoppingRuleSet, SyncResult,
};

struct CountingAllocator;

thread_local! {
    // Per thread: the test harness allocates on its own thread while a test runs.
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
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

fn count_alloc() {
    ALLOC_COUNT.with(|count| count.set(count.get() + 1));
}

fn alloc_count() -> usize {
    ALLOC_COUNT.with(Cell::get)
}

fn reset_alloc_count() {
    ALLOC_COUNT.with(|count| count.set(0));
}

fn rule_set(mode: StoppingMode) -> StoppingRuleSet {
    StoppingRuleSet {
        rules: vec![
            StoppingRule::IterationLimit { limit: 64 },
            StoppingRule::TimeLimit { seconds: 3600.0 },
            StoppingRule::BoundStalling {
                tolerance: 1e-9,
                iterations: 5,
            },
            StoppingRule::Gap {
                tolerance: Some(1e-6),
                relative_tolerance: Some(1e-6),
            },
        ],
        mode,
    }
}

#[test]
fn stop_decision_and_convergence_update_allocate_nothing() {
    let any_set = rule_set(StoppingMode::Any);
    let all_set = rule_set(StoppingMode::All);
    let state = MonitorState {
        iteration: 10,
        wall_time_seconds: 1.0,
        lower_bound: 100.0,
        upper_bound: 110.0,
        lower_bound_history: (0..10).map(f64::from).collect(),
        shutdown_requested: false,
    };
    let sync = SyncResult {
        global_ub_mean: 110.0,
        global_ub_std: 5.0,
        ci_95_half_width: 2.0,
        sync_time_ms: 10,
    };
    let mut monitor = ConvergenceMonitor::with_iteration_budget(any_set.clone(), 64);

    reset_alloc_count();
    for i in 0..50 {
        black_box(any_set.evaluate(black_box(&state)));
        black_box(all_set.evaluate(black_box(&state)));
        black_box(monitor.update(100.0 + f64::from(i), &sync, 0.0));
    }

    assert_eq!(alloc_count(), 0, "the stop decision must not allocate");

    let recorded: Vec<f64> = (0..10).map(f64::from).collect();
    let mut resumed = ConvergenceMonitor::with_iteration_budget(any_set.clone(), 64);

    reset_alloc_count();
    resumed.resume_at(10, &recorded);
    for i in 0..40 {
        black_box(resumed.update(100.0 + f64::from(i), &sync, 0.0));
    }

    assert_eq!(alloc_count(), 0, "a resumed monitor must not allocate");
}

#[test]
fn upper_bound_aggregation_allocates_nothing_after_the_first_call() {
    let local = ForwardResult {
        scenario_costs: vec![100.0, 200.0, 150.0, 175.0, 125.0, 190.0, 160.0, 180.0],
        elapsed_ms: 0,
        lp_solves: 0,
        setup_time_ms: 0,
        load_imbalance_ms: 0,
        scheduling_overhead_ms: 0,
        stage_stats: Vec::new(),
    };
    let weights = [0.125_f64; 8];
    let mut scratch = ForwardGatherScratch::default();

    let sampled = sync_forward(
        &local,
        &LocalBackend,
        8,
        ForwardBound::Statistical {
            scratch: &mut scratch,
        },
    )
    .expect("the sampled warm-up call must succeed");
    let enumerated = sync_forward(
        &local,
        &LocalBackend,
        8,
        ForwardBound::Exact {
            path_weights: &weights,
            scratch: &mut scratch,
        },
    )
    .expect("the enumerated warm-up call must succeed");
    black_box((sampled.global_ub_mean, enumerated.global_ub_mean));

    reset_alloc_count();
    for _ in 0..50 {
        let sync = sync_forward(
            &local,
            &LocalBackend,
            8,
            ForwardBound::Statistical {
                scratch: &mut scratch,
            },
        )
        .expect("the sampled upper bound must aggregate");
        black_box(sync.global_ub_mean);
    }
    assert_eq!(
        alloc_count(),
        0,
        "the sampled upper bound must not allocate after its first call"
    );

    reset_alloc_count();
    for _ in 0..50 {
        let sync = sync_forward(
            &local,
            &LocalBackend,
            8,
            ForwardBound::Exact {
                path_weights: &weights,
                scratch: &mut scratch,
            },
        )
        .expect("the enumerated upper bound must aggregate");
        black_box(sync.global_ub_mean);
    }
    assert_eq!(
        alloc_count(),
        0,
        "the enumerated upper bound must not allocate after its first call"
    );
}
