//! Recording training's forward passes: the recorder receives one record per pass or path, the
//! recorded costs are the ones the upper bound read, recording changes no result, and the stage
//! kernel gives the same values to its forward and simulation callers. Each
//! `tests/forward_recording/*.rs` file is one gate of this binary.

#![cfg(feature = "test-support")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "forward_recording/bound.rs"]
mod bound;
mod common;
#[path = "forward_recording/neutrality.rs"]
mod neutrality;
#[path = "forward_recording/recorder.rs"]
mod recorder;
#[path = "forward_recording/stage_node_values.rs"]
mod stage_node_values;

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().copied().map(f64::to_bits).collect()
}
