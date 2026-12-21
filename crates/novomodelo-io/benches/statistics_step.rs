//! The statistics step over a raw simulation tree at production shape: 2000 scenarios of the
//! `hydros` family at 64 stages, 160 hydros and 3 blocks per stage, on 4 threads.
//!
//! - `statistics_step/simulation_tree`: wall time of `write_simulation_statistics` over a tree
//!   built once, outside the timing, and the peak resident memory (`VmHWM`) of each call, read
//!   after `/proc/self/clear_refs` resets it. The largest peak is printed to stderr after the
//!   group. Linux only.
//!
//! The wall time and the peak are the baseline for the engine's column tiling and result
//! buffers, and the peak is read against `WORKING_SET_BOUND_BYTES`, the 2 GiB working-set bound
//! of the step. The shape and the thread count are fixed so that two runs measure the same thing.

#![allow(missing_docs, clippy::expect_used, clippy::panic, clippy::print_stderr)]

use std::fs;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};
use novomodelo_core::SystemBuilder;
use novomodelo_io::test_support::output::simulation::make_hydro;
use novomodelo_io::test_support::raw_tree::{RawTreeBuilder, SyntheticTree, family_batch};
use novomodelo_io::test_support::{make_bus_with_deficit, make_stage_with_blocks};
use novomodelo_io::{StatisticsContext, StatisticsOutcome, write_simulation_statistics};
use tempfile::TempDir;

const SCENARIOS: i32 = 2000;
const STAGES: i32 = 64;
const HYDROS: i32 = 160;
const BLOCKS: usize = 3;
const THREADS: usize = 4;
const COMPLETED_AT: &str = "2026-01-17T13:15:00Z";
const CLEAR_REFS: &str = "/proc/self/clear_refs";
const STATUS: &str = "/proc/self/status";

fn reset_peak() {
    fs::write(CLEAR_REFS, "5").unwrap_or_else(|e| panic!("{CLEAR_REFS}: {e}"));
}

fn peak_kib() -> u64 {
    let status = fs::read_to_string(STATUS).unwrap_or_else(|e| panic!("{STATUS}: {e}"));
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|rest| rest.trim().strip_suffix("kB"))
        .and_then(|kib| kib.trim().parse().ok())
        .unwrap_or_else(|| panic!("{STATUS}: no VmHWM line"))
}

fn bench_statistics_step(c: &mut Criterion) {
    let system = SystemBuilder::new()
        .buses(vec![make_bus_with_deficit(1, 1000.0)])
        .hydros((1..=HYDROS).map(make_hydro).collect())
        .stages(
            (0..STAGES)
                .map(|id| make_stage_with_blocks(id, BLOCKS))
                .collect(),
        )
        .build()
        .expect("the synthetic system is valid");
    let context = StatisticsContext::new(&system);
    let threads = NonZeroUsize::new(THREADS).expect("a positive thread count");

    let dir = TempDir::new_in(env!("CARGO_TARGET_TMPDIR")).expect("a scratch directory");
    let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
    let summary: Vec<(i32, Option<f64>, f64)> = (0..SCENARIOS)
        .map(|scenario| (scenario, None, 10.0 + f64::from(scenario)))
        .collect();
    builder.write_summary(&summary);
    let hydros: Vec<i32> = (1..=HYDROS).collect();
    let blocks = i32::try_from(BLOCKS).expect("a small block count");
    for scenario in 0..SCENARIOS {
        let batch = family_batch(
            "hydros", "hydro_id", &hydros, STAGES, blocks, scenario, None,
        );
        builder.write_family("hydros", scenario, &batch);
    }

    let mut peak = 0;
    let mut group = c.benchmark_group("statistics_step");
    group.sample_size(10);
    group.bench_function("simulation_tree", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                reset_peak();
                let start = Instant::now();
                let outcome = write_simulation_statistics(
                    dir.path(),
                    &context,
                    COMPLETED_AT,
                    threads,
                    &|| false,
                )
                .expect("the statistics step succeeds");
                total += start.elapsed();
                assert_eq!(outcome, StatisticsOutcome::Complete);
                peak = peak.max(peak_kib());
            }
            total
        });
    });
    group.finish();
    eprintln!(
        "statistics_step: host={} threads={THREADS} scenarios={SCENARIOS} stages={STAGES} \
         hydros={HYDROS} blocks={BLOCKS} peak_rss_mib={}",
        gethostname::gethostname().to_string_lossy(),
        peak / 1024,
    );
}

criterion_group!(benches, bench_statistics_step);
criterion_main!(benches);
