//! Reasons a full-FCF checkpoint load refuses the study.

use std::fmt;
use std::num::NonZeroU64;

/// A cut pool as a dynamic-simulation refusal names it; `Display` is the English text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulatedPool {
    /// A pool of the loaded policy.
    Pool(usize),
    /// The pool installed from `policy.boundary`.
    Boundary,
}

impl fmt::Display for SimulatedPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pool(id) => write!(f, "pool {id}"),
            Self::Boundary => f.write_str("the policy.boundary pool"),
        }
    }
}

/// A full-FCF load failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum FullFcfLoadReason {
    /// Stored trial states for a pool the study does not have.
    TrialStatesForUnknownPool {
        /// The pool id.
        pool: usize,
    },
    /// Stored trial states whose length differs from the study's pool.
    TrialStateDimensionMismatch {
        /// The pool id.
        pool: usize,
        /// The stored state length.
        stored: u32,
        /// The study's state length for the pool.
        dimension: usize,
    },
    /// A resume whose forward-pass count differs from the checkpoint's.
    ResumeForwardPassesDiffer {
        /// `training.selection.forward_passes` of the resuming run.
        run_passes: u32,
        /// The forward-pass count the checkpoint was written with.
        stored_passes: u32,
    },
    /// A level1 resume from a checkpoint that holds no trial-state history.
    ResumeWithoutStateHistory,
    /// A level1 resume without a window from a checkpoint that holds a window of states.
    ResumeNeedsWholeStateHistory {
        /// The number of last iterations the checkpoint holds.
        stored: u64,
    },
    /// A level1 resume whose `lookback_iterations` exceeds the checkpoint's state window.
    ResumeStateWindowTooShort {
        /// The run's `lookback_iterations`.
        window: NonZeroU64,
        /// The number of last iterations the checkpoint holds.
        stored: u64,
    },
    /// A resume from a checkpoint without the binding counters the run reads.
    ResumeWithoutBindingCounters {
        /// The setting that reads the counters.
        reader: &'static str,
    },
    /// A resume from a checkpoint whose per-scenario bases are not whole.
    ResumeBasisStoreIncomplete,
    /// A dynamic run simulating every cut over a pool that holds inactive cuts.
    DynamicCutSetAllOverInactiveCuts {
        /// The first pool that holds inactive cuts.
        pool: SimulatedPool,
        /// The cuts the pool holds.
        held: usize,
        /// The pool's active cuts.
        active: usize,
    },
}

impl fmt::Display for FullFcfLoadReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TrialStatesForUnknownPool { pool } => write!(
                f,
                "pool {pool}: stored trial states for a pool the study does not have"
            ),
            Self::TrialStateDimensionMismatch {
                pool,
                stored,
                dimension,
            } => write!(
                f,
                "pool {pool}: stored trial states have {stored} values, the study's pool \
                 {dimension}"
            ),
            Self::ResumeForwardPassesDiffer {
                run_passes,
                stored_passes,
            } => write!(
                f,
                "resume needs the forward-pass count the checkpoint was written with: \
                 training.selection.forward_passes is {run_passes} here and {stored_passes} in \
                 the checkpoint; set it to {stored_passes} or continue with policy.mode = \
                 warm_start"
            ),
            Self::ResumeWithoutStateHistory => f.write_str(
                "resume needs the trial-state history of \
                 training.cut_selection.selection.method = level1; the checkpoint holds none (it \
                 was written by a run without level1 or exports.states); continue with \
                 policy.mode = warm_start or retrain",
            ),
            Self::ResumeNeedsWholeStateHistory { stored } => write!(
                f,
                "resume needs every trial state of the run under \
                 training.cut_selection.selection.method = level1 without lookback_iterations; \
                 the checkpoint holds those of the last {stored} iterations only; set \
                 lookback_iterations to at most {stored} or continue with policy.mode = warm_start"
            ),
            Self::ResumeStateWindowTooShort { window, stored } => write!(
                f,
                "resume needs the trial states of the last {window} iterations \
                 (training.cut_selection.selection.lookback_iterations = {window}); the \
                 checkpoint holds those of the last {stored} iterations only; set \
                 lookback_iterations to at most {stored} or continue with policy.mode = \
                 warm_start"
            ),
            Self::ResumeWithoutBindingCounters { reader } => write!(
                f,
                "resume needs the binding counters read by {reader}; the checkpoint holds none \
                 (it was written by a run without max_active_per_stage or the dynamic method); \
                 continue with policy.mode = warm_start or retrain"
            ),
            Self::ResumeBasisStoreIncomplete => f.write_str(
                "resume needs a whole checkpoint; the checkpoint's per-scenario bases are not \
                 whole (it was written when a run failed); resume from the last whole checkpoint \
                 or continue with policy.mode = warm_start",
            ),
            Self::DynamicCutSetAllOverInactiveCuts { pool, held, active } => write!(
                f,
                "training.cut_selection.selection.method = dynamic cannot simulate \
                 simulation.cut_set = all over this policy: {pool} holds {held} cuts of which \
                 {active} are active (it was written by a run that deactivates cuts), and a \
                 dynamic lazy solve reads only the active cuts; set simulation.cut_set = active \
                 or use the level1 method"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl FullFcfLoadReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "TrialStatesForUnknownPool",
                Self::TrialStatesForUnknownPool { pool: 3 },
            ),
            (
                "TrialStateDimensionMismatch",
                Self::TrialStateDimensionMismatch {
                    pool: 3,
                    stored: 7,
                    dimension: 9,
                },
            ),
            (
                "ResumeForwardPassesDiffer",
                Self::ResumeForwardPassesDiffer {
                    run_passes: 4,
                    stored_passes: 8,
                },
            ),
            ("ResumeWithoutStateHistory", Self::ResumeWithoutStateHistory),
            (
                "ResumeNeedsWholeStateHistory",
                Self::ResumeNeedsWholeStateHistory { stored: 5 },
            ),
            (
                "ResumeStateWindowTooShort",
                Self::ResumeStateWindowTooShort {
                    window: const { NonZeroU64::new(10).expect("10 is nonzero") },
                    stored: 5,
                },
            ),
            (
                "ResumeWithoutBindingCounters",
                Self::ResumeWithoutBindingCounters {
                    reader: "training.cut_selection.max_active_per_stage",
                },
            ),
            (
                "ResumeBasisStoreIncomplete",
                Self::ResumeBasisStoreIncomplete,
            ),
            (
                "DynamicCutSetAllOverInactiveCuts",
                Self::DynamicCutSetAllOverInactiveCuts {
                    pool: SimulatedPool::Pool(3),
                    held: 12,
                    active: 7,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::{FullFcfLoadReason, SimulatedPool};

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 9] = [
            (
                "TrialStatesForUnknownPool",
                "pool 3: stored trial states for a pool the study does not have",
            ),
            (
                "TrialStateDimensionMismatch",
                "pool 3: stored trial states have 7 values, the study's pool 9",
            ),
            (
                "ResumeForwardPassesDiffer",
                "resume needs the forward-pass count the checkpoint was written with: \
                 training.selection.forward_passes is 4 here and 8 in the checkpoint; set it to 8 \
                 or continue with policy.mode = warm_start",
            ),
            (
                "ResumeWithoutStateHistory",
                "resume needs the trial-state history of \
                 training.cut_selection.selection.method = level1; the checkpoint holds none (it \
                 was written by a run without level1 or exports.states); continue with \
                 policy.mode = warm_start or retrain",
            ),
            (
                "ResumeNeedsWholeStateHistory",
                "resume needs every trial state of the run under \
                 training.cut_selection.selection.method = level1 without lookback_iterations; \
                 the checkpoint holds those of the last 5 iterations only; set \
                 lookback_iterations to at most 5 or continue with policy.mode = warm_start",
            ),
            (
                "ResumeStateWindowTooShort",
                "resume needs the trial states of the last 10 iterations \
                 (training.cut_selection.selection.lookback_iterations = 10); the checkpoint \
                 holds those of the last 5 iterations only; set lookback_iterations to at most 5 \
                 or continue with policy.mode = warm_start",
            ),
            (
                "ResumeWithoutBindingCounters",
                "resume needs the binding counters read by \
                 training.cut_selection.max_active_per_stage; the checkpoint holds none (it was \
                 written by a run without max_active_per_stage or the dynamic method); continue \
                 with policy.mode = warm_start or retrain",
            ),
            (
                "ResumeBasisStoreIncomplete",
                "resume needs a whole checkpoint; the checkpoint's per-scenario bases are not \
                 whole (it was written when a run failed); resume from the last whole checkpoint \
                 or continue with policy.mode = warm_start",
            ),
            (
                "DynamicCutSetAllOverInactiveCuts",
                "training.cut_selection.selection.method = dynamic cannot simulate \
                 simulation.cut_set = all over this policy: pool 3 holds 12 cuts of which 7 are \
                 active (it was written by a run that deactivates cuts), and a dynamic lazy \
                 solve reads only the active cuts; set simulation.cut_set = active or use the \
                 level1 method",
            ),
        ];
        let samples = FullFcfLoadReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    #[test]
    fn simulated_pool_display_is_the_english_text() {
        assert_eq!(SimulatedPool::Pool(4).to_string(), "pool 4");
        assert_eq!(
            SimulatedPool::Boundary.to_string(),
            "the policy.boundary pool"
        );
    }
}
