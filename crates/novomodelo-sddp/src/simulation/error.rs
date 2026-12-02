//! Error type for the SDDP simulation execution phase.
//!
//! [`SimulationError`] is returned by the `fn simulate()` entry point; a
//! `From<SimulationError> for SddpError` conversion unifies it with `SddpError`.

use novomodelo_comm::CommError;
use novomodelo_stochastic::StochasticError;

/// Errors that can occur during simulation execution.
#[derive(Debug, thiserror::Error)]
pub enum SimulationError {
    /// LP infeasibility at a simulation stage. Signals a bug: recourse slack
    /// variables should always make the LP feasible, so this is an LP-construction
    /// defect or a degenerate system, not normal operation.
    #[error("LP infeasible at scenario {scenario_id}, stage {stage_id}: {solver_message}")]
    LpInfeasible {
        /// Global scenario index (0-based).
        scenario_id: u32,
        /// Declared `id` of the study stage.
        stage_id: u32,
        /// Solver-provided diagnostic message.
        solver_message: String,
    },

    /// LP solver returned an unexpected status (e.g., numerical difficulties,
    /// unbounded). Includes solver-specific diagnostics.
    #[error("solver error at scenario {scenario_id}, stage {stage_id}: {solver_message}")]
    SolverError {
        /// Global scenario index (0-based).
        scenario_id: u32,
        /// Declared `id` of the study stage.
        stage_id: u32,
        /// Solver-provided diagnostic message.
        solver_message: String,
    },

    /// A generic constraint's `active_when` condition or present bound side, evaluated for a
    /// simulation solve, is not finite, as where a divisor reads a load or capacity that is `0`.
    #[error(
        "generic constraint {constraint_id}: {location} evaluates to the non-finite value {value} at scenario {scenario_id}, stage {stage_id}, block {block}"
    )]
    NonFiniteGenericConstraint {
        /// 0-based scenario identifier.
        scenario_id: u32,
        /// Declared study stage id.
        stage_id: u32,
        /// Block index (0-based) of the row; `0` for a stage-level row.
        block: usize,
        /// The constraint's id.
        constraint_id: i32,
        /// `the lower bound`, `the upper bound` or `the active_when condition`.
        location: &'static str,
        /// The value; for a condition, the first non-finite side it read.
        value: f64,
    },

    /// A collective exchange across ranks failed during simulation aggregation.
    #[error("collective exchange across ranks failed during simulation aggregation: {0}")]
    Communication(#[from] CommError),

    /// Channel send failure — the receiving end (I/O thread) has dropped
    /// unexpectedly. Indicates a panic or crash in the output writer.
    #[error("simulation output channel closed unexpectedly")]
    ChannelClosed,

    /// Forward sampler construction or sampling failure.
    #[error("stochastic error: {0}")]
    Stochastic(#[from] StochasticError),

    /// Invalid configuration passed to `simulate`, e.g. frozen-template slice length
    /// does not match `num_stages`.
    #[error("invalid simulation configuration: {0}")]
    InvalidConfiguration(String),
}

#[cfg(test)]
mod tests {
    use super::SimulationError;
    use crate::SddpError;
    use novomodelo_comm::CommError;

    fn assert_send_sync_static<E: std::error::Error + Send + Sync + 'static>() {}

    fn collective_failure() -> SimulationError {
        CommError::CollectiveFailed {
            operation: "allgatherv",
            mpi_error_code: 1,
            message: "timed out".to_string(),
        }
        .into()
    }

    #[test]
    fn simulation_error_is_send_sync_static() {
        assert_send_sync_static::<SimulationError>();
    }

    #[test]
    fn simulation_error_lp_infeasible_display() {
        let err = SimulationError::LpInfeasible {
            scenario_id: 5,
            stage_id: 3,
            solver_message: "primal infeasible".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains('5'), "{msg}");
        assert!(msg.contains('3'), "{msg}");
        assert!(msg.contains("primal infeasible"), "{msg}");
    }

    #[test]
    fn simulation_error_solver_error_display() {
        let err = SimulationError::SolverError {
            scenario_id: 10,
            stage_id: 7,
            solver_message: "numerical difficulties".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("10"), "{msg}");
        assert!(msg.contains('7'), "{msg}");
        assert!(msg.contains("numerical difficulties"), "{msg}");
    }

    #[test]
    fn simulation_error_communication_display_names_the_collective_and_the_phase() {
        let msg = collective_failure().to_string();
        assert!(msg.contains("across ranks"), "{msg}");
        assert!(msg.contains("simulation aggregation"), "{msg}");
        assert!(msg.contains("allgatherv"), "{msg}");
        assert!(msg.contains("timed out"), "{msg}");
    }

    #[test]
    fn simulation_error_channel_closed_display() {
        let err = SimulationError::ChannelClosed;
        let msg = err.to_string();
        assert!(!msg.is_empty(), "ChannelClosed display must not be empty");
        assert!(
            msg.contains("channel") || msg.contains("closed"),
            "ChannelClosed display should mention channel or closed: {msg}"
        );
    }

    #[test]
    fn simulation_error_satisfies_std_error_trait() {
        let variants: Vec<SimulationError> = vec![
            SimulationError::LpInfeasible {
                scenario_id: 0,
                stage_id: 0,
                solver_message: "infeasible".to_string(),
            },
            SimulationError::SolverError {
                scenario_id: 0,
                stage_id: 0,
                solver_message: "error".to_string(),
            },
            SimulationError::NonFiniteGenericConstraint {
                scenario_id: 0,
                stage_id: 0,
                block: 0,
                constraint_id: 7,
                location: "the upper bound",
                value: f64::INFINITY,
            },
            collective_failure(),
            SimulationError::ChannelClosed,
        ];
        for err in &variants {
            let _: &dyn std::error::Error = err;
        }
    }

    #[test]
    fn from_simulation_error_to_sddp_error() {
        let variants: Vec<SimulationError> = vec![
            SimulationError::LpInfeasible {
                scenario_id: 1,
                stage_id: 2,
                solver_message: "primal infeasible".to_string(),
            },
            SimulationError::SolverError {
                scenario_id: 3,
                stage_id: 4,
                solver_message: "numerical issue".to_string(),
            },
            SimulationError::NonFiniteGenericConstraint {
                scenario_id: 5,
                stage_id: 6,
                block: 1,
                constraint_id: 7,
                location: "the active_when condition",
                value: f64::NAN,
            },
            collective_failure(),
            SimulationError::ChannelClosed,
        ];

        for variant in variants {
            let original_msg = variant.to_string();
            let sddp_err: SddpError = variant.into();
            assert!(
                matches!(sddp_err, SddpError::Simulation(_)),
                "expected SddpError::Simulation, got {sddp_err:?}"
            );
            let sddp_msg = sddp_err.to_string();
            assert!(
                sddp_msg.contains(original_msg.as_str()) || sddp_msg.contains("simulation"),
                "SddpError display '{sddp_msg}' should contain original message or 'simulation'"
            );
        }
    }

    #[test]
    fn sddp_error_simulation_variant_display() {
        let err = SddpError::Simulation(SimulationError::InvalidConfiguration("test".to_string()));
        assert_eq!(
            err.to_string(),
            "simulation error: invalid simulation configuration: test"
        );
    }
}
