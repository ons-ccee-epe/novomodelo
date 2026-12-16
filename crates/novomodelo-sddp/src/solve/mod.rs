//! Shared LP-solve seam used by the training passes (`forward`, `backward`) and
//! by `simulation`.
//!
//! - [`solver_phase`] — the SDDP phase enum, the backend-agnostic profile trait,
//!   and the per-phase solver-profile constants.
//! - `stage_solve` — the single unified per-stage LP-solve entry point
//!   (`run_stage_solve`). Kept as ONE file: fragmenting the
//!   invariant-enforcement seam would let a driver bypass it.
//! - `opening_solver` — the frozen-or-lazy dispatch over that solve, so the
//!   `dynamic` method is a mode of the shared solve and not a separate site.
//! - `stage_solve_prep` — the pin-and-bracket and opening-patch preparation every
//!   solve site routes through, so each patches the LP identically.
//! - `node_solve` — the per-node kernel (model load, prep, solve, stage cost,
//!   outgoing state) behind grouped model/policy/basis descriptors.
//! - `partition` — the deterministic static work partition every driver uses
//!   to split scenarios across workers.

pub(crate) mod node_solve;
pub(crate) mod opening_solver;
pub(crate) mod partition;
pub mod solver_phase;
pub(crate) mod stage_solve;
pub(crate) mod stage_solve_prep;

pub(crate) use opening_solver::{LazyInputs, StageOpeningSolver};
pub(crate) use partition::partition;
pub use solver_phase::Phase;
#[cfg(feature = "highs")]
pub use solver_phase::{BACKWARD_PROFILE, FORWARD_PROFILE, SIMULATION_PROFILE};
