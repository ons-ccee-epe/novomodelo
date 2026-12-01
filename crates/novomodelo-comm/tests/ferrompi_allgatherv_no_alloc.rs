//! Pins `FerrompiBackend::allgatherv` to zero Rust heap allocation after its first call,
//! on the real MPI world. Allocations inside the MPI library are not counted.
//!
//! The counter is global, so this binary holds exactly one test.

#![cfg(feature = "mpi")]
#![allow(clippy::expect_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use novomodelo_comm::{Communicator, FerrompiBackend, per_rank_counts, prefix_displs};

const MEASURED_CALLS: usize = 32;

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

fn count_alloc() {
    if ARMED.load(Ordering::Relaxed) {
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

fn block_of(rank: usize, len: usize) -> impl Iterator<Item = u64> {
    (0..len).map(move |i| (rank * 1000 + i) as u64)
}

#[test]
fn allgatherv_allocates_nothing_after_the_first_call() {
    let backend = FerrompiBackend::new().expect("MPI must initialize");
    let (rank, size) = (backend.rank(), backend.size());
    let counts = per_rank_counts(2 * size + 1, size);
    let displs = prefix_displs(&counts);
    let expected: Vec<u64> = (0..size).flat_map(|r| block_of(r, counts[r])).collect();
    let send: Vec<u64> = block_of(rank, counts[rank]).collect();
    let mut recv = vec![0_u64; expected.len()];

    backend
        .allgatherv(&send, &mut recv, &counts, &displs)
        .expect("the warm-up call must succeed");
    recv.fill(0);

    ALLOC_COUNT.store(0, Ordering::Relaxed);
    ARMED.store(true, Ordering::Relaxed);
    let measured = (0..MEASURED_CALLS)
        .try_for_each(|_| backend.allgatherv(&send, &mut recv, &counts, &displs));
    ARMED.store(false, Ordering::Relaxed);
    measured.expect("every measured call must succeed");

    assert_eq!(
        recv, expected,
        "the measured calls gather every rank's block"
    );
    let observed = ALLOC_COUNT.load(Ordering::Relaxed);
    assert_eq!(
        observed, 0,
        "{MEASURED_CALLS} warm allgatherv calls on {size} ranks allocated {observed} times"
    );
}
