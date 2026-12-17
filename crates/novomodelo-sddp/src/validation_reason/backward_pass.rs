//! Reasons the backward pass refuses to run.

use std::fmt;

/// A backward-pass failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum BackwardPassReason {
    /// MPI ranks that run with different local worker counts.
    NonUniformWorkerCount {
        /// This rank's local worker count.
        local_workers: u64,
        /// The smallest worker count across ranks.
        min: u64,
        /// The largest worker count across ranks.
        max: u64,
    },
    /// A pool routed more trial points in one iteration than its cut-receipt stride admits.
    VisitBoundOverflow {
        /// The cut pool's id.
        pool_id: usize,
        /// The trial points routed to the pool.
        routed: u64,
        /// The iteration that overflowed.
        iteration: u64,
        /// The pool's cut-receipt stride.
        stride: u64,
    },
}

impl fmt::Display for BackwardPassReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUniformWorkerCount {
                local_workers,
                min,
                max,
            } => write!(
                f,
                "non-uniform n_workers_local across MPI ranks: \
                 local={local_workers}, min={min}, max={max}; all ranks must \
                 run with the same --threads value"
            ),
            Self::VisitBoundOverflow {
                pool_id,
                routed,
                iteration,
                stride,
            } => write!(
                f,
                "visit-bound overflow: pool {pool_id} routed {routed} trial points at \
                 iteration {iteration}, exceeding its cut-receipt stride of {stride}. The \
                 stride is a statistical floor under sampled branching (pool_cut_stride), not \
                 a guarantee; a cut at forward_pass_index >= stride would address into the \
                 next iteration's slot block, corrupting slot identity. This iteration's \
                 realized branching exceeded the configured margin — the rejection is \
                 reproducible (seed-deterministic); raising forward_passes changes the margin \
                 for a future run, but this run's cuts cannot be admitted silently."
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl BackwardPassReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "NonUniformWorkerCount",
                Self::NonUniformWorkerCount {
                    local_workers: 2,
                    min: 1,
                    max: 4,
                },
            ),
            (
                "VisitBoundOverflow",
                Self::VisitBoundOverflow {
                    pool_id: 3,
                    routed: 9,
                    iteration: 5,
                    stride: 8,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::BackwardPassReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 2] = [
            (
                "NonUniformWorkerCount",
                "non-uniform n_workers_local across MPI ranks: local=2, min=1, max=4; all ranks \
                 must run with the same --threads value",
            ),
            (
                "VisitBoundOverflow",
                "visit-bound overflow: pool 3 routed 9 trial points at iteration 5, exceeding \
                 its cut-receipt stride of 8. The stride is a statistical floor under sampled \
                 branching (pool_cut_stride), not a guarantee; a cut at forward_pass_index >= \
                 stride would address into the next iteration's slot block, corrupting slot \
                 identity. This iteration's realized branching exceeded the configured margin \
                 — the rejection is reproducible (seed-deterministic); raising forward_passes \
                 changes the margin for a future run, but this run's cuts cannot be admitted \
                 silently.",
            ),
        ];
        let samples = BackwardPassReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
