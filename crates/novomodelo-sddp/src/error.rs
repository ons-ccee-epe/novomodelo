//! Error types for the `novomodelo-sddp` crate.

use novomodelo_comm::CommError;
use novomodelo_io::scenarios::estimation::EstimationError;
use novomodelo_io::{
    LoadError, OutputError, SOFTWARE_NAME, SOFTWARE_VERSION, policy_checkpoint_remedy,
};
use novomodelo_solver::SolverError;
use novomodelo_stochastic::StochasticError;

use crate::SimulationError;
use crate::fpha_fitting::FphaFittingError;
use crate::validation_reason::{ProductionModelReason, ValidationReason};

/// Unified error type for SDDP algorithm operations.
///
/// All fallible methods in `novomodelo-sddp` return `Result<T, SddpError>`.
/// The type is `Send + Sync + 'static` so it can be propagated across
/// thread boundaries and wrapped by `anyhow` or `Box<dyn Error>` in
/// application-level code.
///
/// # Examples
///
/// ```rust
/// use novomodelo_sddp::SddpError;
///
/// fn assert_send_sync_static<E: std::error::Error + Send + Sync + 'static>() {}
/// assert_send_sync_static::<SddpError>();
/// ```
#[derive(Debug, thiserror::Error)]
pub enum SddpError {
    /// An LP subproblem solve failed in the forward or backward pass.
    ///
    /// Wraps a [`novomodelo_solver::SolverError`] that persisted through all retries.
    #[error("solver error: {0}")]
    Solver(#[from] SolverError),

    /// A distributed communication operation failed.
    #[error("communication error: {0}")]
    Communication(#[from] CommError),

    /// Stochastic model construction or scenario generation failed.
    #[error("stochastic error: {0}")]
    Stochastic(#[from] StochasticError),

    /// Case directory loading or validation failed.
    #[error("I/O error: {0}")]
    Io(#[from] LoadError),

    /// SDDP configuration is invalid (semantic errors not caught by the
    /// upstream loading pipeline).
    #[error("configuration validation error: {0}")]
    Validation(#[from] ValidationReason),

    /// A stage LP is too large for the solver's `i32` row and offset indices.
    #[error("stage {stage_id} LP {dimension} {value} exceeds the solver's i32 index limit")]
    LpIndexOverflow {
        /// Domain id of the stage whose LP overflowed.
        stage_id: i32,
        /// The index that overflowed: `"row index"` or `"nonzero count"`.
        dimension: &'static str,
        /// The value that does not fit in an `i32`.
        value: usize,
    },

    /// Another rank failed the step this rank was in, so this rank stopped with it.
    #[error("another rank failed during {operation}")]
    PeerFailed {
        /// Collective that agreed the failure.
        operation: &'static str,
    },

    /// An LP subproblem was provably infeasible after all recourse actions —
    /// distinct from [`SddpError::Solver`] (numerical/timeout failure). A hard stop.
    #[error("infeasible subproblem at stage {stage}, iteration {iteration}, scenario {scenario}")]
    Infeasible {
        /// Stage index (0-based) at which infeasibility was detected.
        stage: usize,
        /// Iteration number (1-based) at which infeasibility was detected.
        iteration: u64,
        /// Scenario index (0-based) in the forward pass that triggered infeasibility.
        scenario: usize,
    },

    /// A generic constraint's `active_when` condition or present bound side, evaluated for one
    /// solve, is not finite, as where a divisor reads a load or capacity that is `0`.
    #[error(
        "generic constraint {constraint_id}: {location} evaluates to the non-finite value {value} at stage {stage}, block {block}, iteration {iteration}, scenario {scenario}"
    )]
    NonFiniteGenericConstraint {
        /// The constraint's id.
        constraint_id: i32,
        /// `the lower bound`, `the upper bound` or `the active_when condition`.
        location: &'static str,
        /// The value; for a condition, the first non-finite side it read.
        value: f64,
        /// Stage index (0-based).
        stage: usize,
        /// Block index (0-based) of the row; `0` for a stage-level row.
        block: usize,
        /// Iteration number (1-based); `0` for the lower-bound solve.
        iteration: u64,
        /// Scenario index (0-based) of the solve.
        scenario: usize,
    },

    /// A plant capacity a generic constraint reads has no setup value: the capacity reads and the
    /// setup tables were resolved from different inputs.
    #[error(
        "generic constraint {constraint_id} reads the capacity of hydro {hydro_id}, which has no setup value at stage {stage}, block {block}"
    )]
    UnresolvedGenericCapacity {
        /// The constraint's id.
        constraint_id: i32,
        /// The plant's id.
        hydro_id: i32,
        /// Stage index (0-based).
        stage: usize,
        /// Block index (0-based) of the row; `0` for a stage-level row.
        block: usize,
    },

    /// A simulation phase operation failed.
    #[error("simulation error: {0}")]
    Simulation(#[from] SimulationError),

    /// A reconstructed warm-start basis has fewer basic variables than the LP
    /// has rows, proving the stored basis was captured against a different LP
    /// shape. See
    /// [`enforce_basic_count_invariant`](crate::basis_reconstruct::enforce_basic_count_invariant).
    #[error(
        "stored basis was captured against a different LP shape: num_row={num_row} but \
         total_basic={total_basic} (col_basic={col_basic}, row_basic={row_basic}); a basic-count \
         deficit is unreachable for a stored basis matching this LP's column count and \
         base row count"
    )]
    BasisShapeMismatch {
        /// Row count of the LP the basis is being applied to.
        num_row: usize,
        /// `col_basic + row_basic` in the reconstructed basis.
        total_basic: usize,
        /// Basic columns in the reconstructed basis.
        col_basic: usize,
        /// Basic rows in the reconstructed basis.
        row_basic: usize,
    },

    /// A postcard-encoded payload's wire `version` does not match the current binary.
    #[error(
        "wire format version mismatch: encoded={encoded}, expected={expected}; \
         restart all ranks with the same binary"
    )]
    WireVersionMismatch {
        /// The version number found in the encoded payload.
        encoded: u32,
        /// The version number expected by the current binary.
        expected: u32,
    },

    /// A policy checkpoint was not written by this build: only checkpoints from
    /// the same software at the same version load.
    #[error(
        "policy was written by {writer}, but this is {SOFTWARE_NAME} {SOFTWARE_VERSION}; a \
         policy loads only in the software and version that wrote it: {remedy}",
        writer = describe_writer(.policy_software.as_deref(), .policy_version),
        remedy = policy_checkpoint_remedy()
    )]
    PolicySoftwareMismatch {
        /// The `software` the checkpoint's manifest records, if any.
        policy_software: Option<String>,
        /// The `software_version` the checkpoint's manifest records.
        policy_version: String,
    },

    /// A checkpoint written during training could not be committed.
    #[error("checkpoint write at iteration {iteration} failed: {source}")]
    CheckpointWrite {
        /// The iteration whose checkpoint failed.
        iteration: u64,
        /// The underlying write failure.
        #[source]
        source: OutputError,
    },

    /// A forward-pass export failed during training.
    #[error("forward-pass export error: {0}")]
    ForwardPassExport(#[from] ForwardPassExportError),
}

/// A forward-pass export failure during training.
#[derive(Debug, thiserror::Error)]
pub enum ForwardPassExportError {
    /// The export's receiver was dropped while a recorded pass was being sent.
    #[error(
        "forward-pass export receiver closed at iteration {iteration}, forward pass {forward_pass}"
    )]
    ReceiverClosed {
        /// The iteration whose recorded pass could not be sent.
        iteration: u64,
        /// The forward pass whose record could not be sent.
        forward_pass: u32,
    },

    /// A recorded forward pass could not be written.
    #[error("forward-pass export write failed at iteration {iteration}")]
    WriteFailed {
        /// The iteration whose export failed.
        iteration: u64,
        /// The underlying write failure.
        #[source]
        source: OutputError,
    },
}

// The budget is the Linux layout: `PathBuf` is 8 bytes larger on Windows.
#[cfg(not(windows))]
const _: () = assert!(std::mem::size_of::<SddpError>() <= 112);
#[cfg(not(windows))]
const _: () = assert!(std::mem::size_of::<crate::policy::full_fcf_load::FullFcfLoadError>() < 128);

fn describe_writer(software: Option<&str>, version: &str) -> String {
    match (software.filter(|name| !name.is_empty()), version) {
        (Some(name), "") => format!("{name}, which recorded no version"),
        (Some(name), version) => format!("{name} {version}"),
        (None, "") => "software that recorded no name or version".to_string(),
        (None, version) => format!("software that recorded no name, version {version}"),
    }
}

/// What a failure means to the person running the study.
///
/// Front ends derive their exit codes and exception classes from
/// [`SddpError::class`], so they cannot keep separate lists of which failures
/// refuse the user's data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorClass {
    /// The case data or configuration is refused.
    InvalidInput,
    /// A stored policy cannot be used by this build or with this case.
    IncompatiblePolicy,
    /// The operating system refused a read or write.
    Io,
    /// An LP solve failed.
    Solver,
    /// A software or environment fault.
    Internal,
}

impl SddpError {
    /// The [`ErrorClass`] of this error.
    #[must_use]
    pub fn class(&self) -> ErrorClass {
        match self {
            Self::Stochastic(err) | Self::Simulation(SimulationError::Stochastic(err)) => {
                stochastic_class(err)
            }
            Self::Validation(_)
            | Self::LpIndexOverflow { .. }
            | Self::NonFiniteGenericConstraint { .. }
            | Self::Simulation(SimulationError::NonFiniteGenericConstraint { .. })
            | Self::Io(
                LoadError::ParseError { .. }
                | LoadError::SchemaError { .. }
                | LoadError::ConstraintError { .. },
            ) => ErrorClass::InvalidInput,
            Self::PolicySoftwareMismatch { .. } => ErrorClass::IncompatiblePolicy,
            Self::Io(LoadError::IoError { .. }) => ErrorClass::Io,
            Self::CheckpointWrite { source, .. }
            | Self::ForwardPassExport(ForwardPassExportError::WriteFailed { source, .. }) => {
                output_class(source)
            }
            Self::Infeasible { .. }
            | Self::Solver(_)
            | Self::Simulation(
                SimulationError::LpInfeasible { .. } | SimulationError::SolverError { .. },
            ) => ErrorClass::Solver,
            Self::Communication(_)
            | Self::Simulation(
                SimulationError::Communication(_)
                | SimulationError::ChannelClosed
                | SimulationError::InvalidConfiguration(_),
            )
            | Self::PeerFailed { .. }
            | Self::WireVersionMismatch { .. }
            | Self::BasisShapeMismatch { .. }
            | Self::UnresolvedGenericCapacity { .. }
            | Self::ForwardPassExport(ForwardPassExportError::ReceiverClosed { .. }) => {
                ErrorClass::Internal
            }
        }
    }
}

fn output_class(err: &OutputError) -> ErrorClass {
    match err {
        OutputError::ForeignEntry { .. } => ErrorClass::InvalidInput,
        OutputError::IoError { .. } => ErrorClass::Io,
        OutputError::SerializationError { .. }
        | OutputError::SchemaError { .. }
        | OutputError::ManifestError { .. } => ErrorClass::Internal,
    }
}

fn stochastic_class(err: &StochasticError) -> ErrorClass {
    match err {
        StochasticError::InvalidParParameters { .. }
        | StochasticError::InvalidCorrelation { .. }
        | StochasticError::InsufficientData { .. }
        | StochasticError::UnsupportedNoiseMethod { .. }
        | StochasticError::DimensionExceedsCapacity { .. }
        | StochasticError::MissingScenarioSource { .. } => ErrorClass::InvalidInput,
    }
}

impl From<EstimationError> for SddpError {
    fn from(err: EstimationError) -> Self {
        match err {
            EstimationError::Load(load_err) => Self::Io(load_err),
            EstimationError::Stochastic(stoch_err) => Self::Stochastic(stoch_err),
            EstimationError::Validation(validation_err) => {
                Self::from(ValidationReason::Internal(validation_err.to_string()))
            }
        }
    }
}

impl From<FphaFittingError> for SddpError {
    fn from(err: FphaFittingError) -> Self {
        Self::from(ValidationReason::ProductionModel(
            ProductionModelReason::FphaFitting(err),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{ErrorClass, ForwardPassExportError, SddpError};
    use novomodelo_comm::CommError;
    use novomodelo_core::{EntityId, EntityLabel, ValidationError};
    use novomodelo_io::schema_reason::common::CommonReason;
    use novomodelo_io::{
        ConstraintReason, LoadError, OutputError, SOFTWARE_NAME, SOFTWARE_VERSION, SchemaReason,
    };
    use novomodelo_solver::SolverError;
    use novomodelo_stochastic::{
        InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason,
        StochasticError, UnsupportedNoiseMethodReason,
    };
    use std::path::PathBuf;

    use crate::SimulationError;
    use crate::fpha_fitting::FphaFittingError;
    use crate::validation_reason::{ProductionModelReason, ValidationReason};

    fn non_positive_voltage() -> LoadError {
        LoadError::SchemaError {
            path: PathBuf::from("system/buses.json"),
            field: "voltage".to_string(),
            reason: SchemaReason::Common(Box::new(CommonReason::MustBeFinitePositive {
                name: "voltage",
                value: -1.0,
            })),
        }
    }

    fn assert_send_sync_static<E: std::error::Error + Send + Sync + 'static>() {}

    #[test]
    fn sddp_error_is_send_sync_static() {
        assert_send_sync_static::<SddpError>();
    }

    #[test]
    fn internal_reason_converts_to_the_same_text() {
        let err = SddpError::from(ValidationReason::Internal("slot overflow".to_owned()));
        assert!(
            matches!(err, SddpError::Validation(ValidationReason::Internal(text)) if text == "slot overflow")
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn sddp_error_fits_the_size_budget() {
        let sddp = std::mem::size_of::<SddpError>();
        let full_fcf = std::mem::size_of::<crate::policy::full_fcf_load::FullFcfLoadError>();
        assert!(
            sddp <= 112,
            "SddpError is {sddp} bytes, over the 112-byte budget"
        );
        assert!(
            full_fcf < 128,
            "FullFcfLoadError is {full_fcf} bytes, at or over the 128-byte result_large_err bound"
        );
    }

    #[test]
    fn display_solver_variant_contains_solver_and_underlying_message() {
        let inner = SolverError::Infeasible;
        let err = SddpError::Solver(inner);
        let msg = err.to_string();
        assert!(msg.contains("solver"), "{msg}");
        assert!(msg.contains("infeasible"), "{msg}");
    }

    #[test]
    fn display_communication_variant_contains_message() {
        let err = SddpError::Communication(CommError::CollectiveFailed {
            operation: "allgatherv",
            mpi_error_code: 1,
            message: "timed out".to_string(),
        });
        let msg = err.to_string();
        assert!(msg.contains("communication"), "{msg}");
        assert!(msg.contains("allgatherv"), "{msg}");
    }

    #[test]
    fn display_stochastic_variant_contains_stochastic_and_underlying_message() {
        let inner = StochasticError::from(InsufficientDataReason::Internal(
            "hydro 7 has only 2 observations".to_owned(),
        ));
        let err = SddpError::Stochastic(inner);
        let msg = err.to_string();
        assert!(msg.contains("stochastic"), "{msg}");
        assert!(msg.contains("insufficient data"), "{msg}");
    }

    #[test]
    fn display_io_variant_contains_io_and_underlying_message() {
        let inner = LoadError::ConstraintError {
            reason: ConstraintReason::SystemBuild(vec![ValidationError::CascadeCycle {
                cycle_ids: vec![EntityId(1), EntityId(2)],
            }]),
        };
        let err = SddpError::Io(inner);
        let msg = err.to_string();
        assert!(
            msg.to_lowercase().contains("i/o") || msg.to_lowercase().contains("io"),
            "{msg}"
        );
        assert!(msg.contains("hydro cascade contains a cycle"), "{msg}");
    }

    #[test]
    fn display_validation_variant_contains_message() {
        let err = SddpError::Validation(ValidationReason::Internal(
            "forward_passes must be greater than zero".to_owned(),
        ));
        let msg = err.to_string();
        assert!(msg.contains("validation"), "{msg}");
        assert!(
            msg.contains("forward_passes must be greater than zero"),
            "{msg}"
        );
    }

    #[test]
    fn display_infeasible_variant_contains_stage_iteration_scenario() {
        let err = SddpError::Infeasible {
            stage: 5,
            iteration: 42,
            scenario: 3,
        };
        let msg = err.to_string();
        assert!(msg.contains('5'), "{msg}");
        assert!(msg.contains("42"), "{msg}");
        assert!(msg.contains('3'), "{msg}");
    }

    #[test]
    fn display_non_finite_generic_constraint_names_the_constraint_and_the_solve() {
        let err = SddpError::NonFiniteGenericConstraint {
            constraint_id: 7,
            location: "the upper bound",
            value: f64::INFINITY,
            stage: 2,
            block: 1,
            iteration: 3,
            scenario: 4,
        };
        assert_eq!(
            err.to_string(),
            "generic constraint 7: the upper bound evaluates to the non-finite value inf at \
             stage 2, block 1, iteration 3, scenario 4"
        );
    }

    #[test]
    fn display_unresolved_generic_capacity_names_the_constraint_the_plant_and_the_cell() {
        let err = SddpError::UnresolvedGenericCapacity {
            constraint_id: 7,
            hydro_id: 14,
            stage: 2,
            block: 1,
        };
        assert_eq!(
            err.to_string(),
            "generic constraint 7 reads the capacity of hydro 14, which has no setup value at \
             stage 2, block 1"
        );
    }

    #[test]
    fn display_policy_software_mismatch_names_both_writers() {
        let err = SddpError::PolicySoftwareMismatch {
            policy_software: Some("another-program".to_string()),
            policy_version: "0.0.1".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("another-program 0.0.1"), "{msg}");
        assert!(
            msg.contains(&format!("{SOFTWARE_NAME} {SOFTWARE_VERSION}")),
            "{msg}"
        );
    }

    #[test]
    fn display_policy_software_mismatch_without_a_recorded_name() {
        let err = SddpError::PolicySoftwareMismatch {
            policy_software: None,
            policy_version: "0.0.1".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("recorded no name, version 0.0.1"), "{msg}");
    }

    #[test]
    fn display_policy_software_mismatch_tells_the_user_to_rerun_the_producing_program() {
        let err = SddpError::PolicySoftwareMismatch {
            policy_software: Some("another-program".to_string()),
            policy_version: "0.0.1".to_string(),
        };
        assert_eq!(
            err.to_string(),
            format!(
                "policy was written by another-program 0.0.1, but this is {SOFTWARE_NAME} \
                 {SOFTWARE_VERSION}; a policy loads only in the software and version that \
                 wrote it: re-run the program that produced it with {SOFTWARE_NAME} \
                 {SOFTWARE_VERSION}; for a converted boundary policy, convert it again"
            )
        );
    }

    #[test]
    fn display_policy_software_mismatch_names_an_unrecorded_name_or_version() {
        let cases = [
            (
                Some("novomodelo"),
                "",
                "policy was written by novomodelo, which recorded no version, but this is ",
            ),
            (
                None,
                "",
                "policy was written by software that recorded no name or version, but this is ",
            ),
            (
                Some(""),
                "0.0.1",
                "policy was written by software that recorded no name, version 0.0.1, but this is ",
            ),
        ];
        for (software, version, expected_prefix) in cases {
            let msg = SddpError::PolicySoftwareMismatch {
                policy_software: software.map(str::to_string),
                policy_version: version.to_string(),
            }
            .to_string();
            assert!(msg.starts_with(expected_prefix), "{msg}");
            assert!(!msg.contains(" ,") && !msg.contains("by  "), "{msg}");
        }
    }

    #[test]
    fn from_solver_error() {
        let inner = SolverError::InternalError {
            message: "test".to_string(),
            error_code: Some(99),
        };
        let err: SddpError = inner.into();
        assert!(matches!(err, SddpError::Solver(_)));
    }

    #[test]
    fn from_stochastic_error() {
        let inner = StochasticError::from(InsufficientDataReason::Internal(
            "hydro 7 has only 2 observations".to_owned(),
        ));
        let err: SddpError = inner.into();
        assert!(matches!(err, SddpError::Stochastic(_)));
    }

    #[test]
    fn from_load_error() {
        let err: SddpError = non_positive_voltage().into();
        assert!(matches!(err, SddpError::Io(_)));
    }

    #[test]
    fn from_comm_error_wraps_directly() {
        let inner = CommError::InvalidCommunicator;
        let err: SddpError = inner.into();
        assert!(matches!(
            err,
            SddpError::Communication(CommError::InvalidCommunicator)
        ));
        let msg = err.to_string();
        assert!(msg.contains("MPI"), "{msg}");
    }

    #[test]
    fn from_fpha_fitting_error_wraps_as_validation() {
        let inner = FphaFittingError::InsufficientPoints {
            hydro: EntityLabel::hydro("Itaipu", EntityId(66)),
            count: 1,
        };
        let display_msg = inner.to_string();
        let err: SddpError = inner.into();
        assert!(
            matches!(
                err,
                SddpError::Validation(ValidationReason::ProductionModel(
                    ProductionModelReason::FphaFitting(ref wrapped)
                )) if wrapped.to_string() == display_msg
            ),
            "expected Validation wrapping the FphaFittingError display output, got {err:?}"
        );
    }

    #[test]
    fn sddp_error_satisfies_std_error_trait() {
        let variants: Vec<SddpError> = vec![
            SddpError::Solver(SolverError::Infeasible),
            SddpError::Communication(CommError::InvalidCommunicator),
            SddpError::Stochastic(StochasticError::from(InsufficientDataReason::Internal(
                "no data".to_owned(),
            ))),
            SddpError::Io(LoadError::ConstraintError {
                reason: ConstraintReason::SchemaPhaseIncomplete,
            }),
            SddpError::Validation(ValidationReason::Internal("bad config".to_owned())),
            SddpError::Infeasible {
                stage: 0,
                iteration: 1,
                scenario: 0,
            },
            SddpError::Simulation(SimulationError::ChannelClosed),
            SddpError::WireVersionMismatch {
                encoded: 0,
                expected: 1,
            },
            SddpError::PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.0.1".to_string(),
            },
        ];
        for err in &variants {
            let _: &dyn std::error::Error = err;
        }
    }

    #[test]
    fn all_variants_debug_non_empty() {
        let variants: Vec<SddpError> = vec![
            SddpError::Solver(SolverError::Unbounded),
            SddpError::Communication(CommError::InvalidCommunicator),
            SddpError::Stochastic(StochasticError::InvalidCorrelation {
                profile_name: "test".to_string(),
                reason: InvalidCorrelationReason::Internal("bad value".to_owned()),
            }),
            SddpError::Io(LoadError::ConstraintError {
                reason: ConstraintReason::SchemaPhaseIncomplete,
            }),
            SddpError::Validation(ValidationReason::Internal("test validation".to_owned())),
            SddpError::Infeasible {
                stage: 1,
                iteration: 2,
                scenario: 3,
            },
            SddpError::Simulation(SimulationError::ChannelClosed),
            SddpError::WireVersionMismatch {
                encoded: 0,
                expected: 1,
            },
            SddpError::PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.0.1".to_string(),
            },
            SddpError::ForwardPassExport(ForwardPassExportError::ReceiverClosed {
                iteration: 2,
                forward_pass: 3,
            }),
        ];
        for err in &variants {
            assert!(!format!("{err:?}").is_empty());
        }
    }

    #[test]
    fn stochastic_refusals_classify_as_invalid_input() {
        let refusals = [
            StochasticError::InvalidParParameters {
                hydro_id: 1,
                stage_id: 2,
                reason: InvalidParParametersReason::Internal("bad order".to_owned()),
            },
            StochasticError::InvalidCorrelation {
                profile_name: "test".to_string(),
                reason: InvalidCorrelationReason::Internal("bad value".to_owned()),
            },
            StochasticError::from(InsufficientDataReason::Internal("no data".to_owned())),
            StochasticError::UnsupportedNoiseMethod {
                method: "sobol".to_string(),
                stage_id: 0,
                reason: UnsupportedNoiseMethodReason::Internal("unsupported".to_owned()),
            },
            StochasticError::DimensionExceedsCapacity {
                dim: 10,
                max_dim: 4,
                method: "sobol".to_string(),
            },
            StochasticError::MissingScenarioSource {
                scheme: "historical".to_string(),
                reason: "no history".to_string(),
            },
        ];
        for refusal in refusals {
            let err = SddpError::Stochastic(refusal);
            assert_eq!(err.class(), ErrorClass::InvalidInput, "{err}");
        }
    }

    #[test]
    fn every_error_variant_has_its_class() {
        let table = [
            (
                SddpError::Stochastic(StochasticError::from(InsufficientDataReason::Internal(
                    "no data".to_owned(),
                ))),
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::Validation(ValidationReason::Internal("bad config".to_owned())),
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::LpIndexOverflow {
                    stage_id: 3,
                    dimension: "row index",
                    value: i32::MAX as usize + 1,
                },
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::Io(LoadError::json(
                    "config.json",
                    &serde::de::Error::custom("unexpected end of input"),
                )),
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::Io(non_positive_voltage()),
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::Io(LoadError::ConstraintError {
                    reason: ConstraintReason::SchemaPhaseIncomplete,
                }),
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::PolicySoftwareMismatch {
                    policy_software: None,
                    policy_version: "0.0.1".to_string(),
                },
                ErrorClass::IncompatiblePolicy,
            ),
            (
                SddpError::Io(LoadError::IoError {
                    path: PathBuf::from("system/hydros.json"),
                    source: std::io::Error::other("permission denied"),
                }),
                ErrorClass::Io,
            ),
            (
                SddpError::Infeasible {
                    stage: 0,
                    iteration: 1,
                    scenario: 0,
                },
                ErrorClass::Solver,
            ),
            (
                SddpError::NonFiniteGenericConstraint {
                    constraint_id: 7,
                    location: "the upper bound",
                    value: f64::INFINITY,
                    stage: 2,
                    block: 1,
                    iteration: 3,
                    scenario: 4,
                },
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::Solver(SolverError::Infeasible),
                ErrorClass::Solver,
            ),
            (
                SddpError::Communication(CommError::InvalidCommunicator),
                ErrorClass::Internal,
            ),
            (
                SddpError::Simulation(SimulationError::ChannelClosed),
                ErrorClass::Internal,
            ),
            (
                SddpError::WireVersionMismatch {
                    encoded: 0,
                    expected: 1,
                },
                ErrorClass::Internal,
            ),
            (
                SddpError::BasisShapeMismatch {
                    num_row: 10,
                    total_basic: 9,
                    col_basic: 4,
                    row_basic: 5,
                },
                ErrorClass::Internal,
            ),
            (
                SddpError::UnresolvedGenericCapacity {
                    constraint_id: 7,
                    hydro_id: 14,
                    stage: 2,
                    block: 1,
                },
                ErrorClass::Internal,
            ),
            (
                SddpError::CheckpointWrite {
                    iteration: 4,
                    source: OutputError::IoError {
                        path: PathBuf::from("out/policy.staging"),
                        source: std::io::Error::other("no space left on device"),
                    },
                },
                ErrorClass::Io,
            ),
            (
                SddpError::CheckpointWrite {
                    iteration: 4,
                    source: OutputError::ForeignEntry {
                        dir: PathBuf::from("out/policy"),
                        entry: PathBuf::from("out/policy/notes.txt"),
                    },
                },
                ErrorClass::InvalidInput,
            ),
            (
                SddpError::CheckpointWrite {
                    iteration: 4,
                    source: OutputError::SerializationError {
                        entity: "stage_cuts".to_string(),
                        message: "buffer too large".to_string(),
                    },
                },
                ErrorClass::Internal,
            ),
        ];
        for (err, class) in table {
            assert_eq!(err.class(), class, "{err}");
        }
    }

    #[test]
    fn simulation_errors_take_the_class_of_their_cause() {
        let table = [
            (
                SimulationError::LpInfeasible {
                    scenario_id: 5,
                    stage_id: 3,
                    solver_message: "primal infeasible".to_string(),
                },
                ErrorClass::Solver,
            ),
            (
                SimulationError::SolverError {
                    scenario_id: 10,
                    stage_id: 7,
                    solver_message: "numerical difficulties".to_string(),
                },
                ErrorClass::Solver,
            ),
            (
                SimulationError::Stochastic(StochasticError::from(
                    InsufficientDataReason::Internal("no data".to_owned()),
                )),
                ErrorClass::InvalidInput,
            ),
            (
                SimulationError::NonFiniteGenericConstraint {
                    scenario_id: 2,
                    stage_id: 1,
                    block: 0,
                    constraint_id: 7,
                    location: "the upper bound",
                    value: f64::INFINITY,
                },
                ErrorClass::InvalidInput,
            ),
            (
                SimulationError::Communication(CommError::InvalidCommunicator),
                ErrorClass::Internal,
            ),
            (SimulationError::ChannelClosed, ErrorClass::Internal),
            (
                SimulationError::InvalidConfiguration("slice length".to_string()),
                ErrorClass::Internal,
            ),
        ];
        for (err, class) in table {
            let err = SddpError::from(err);
            assert_eq!(err.class(), class, "{err}");
        }
    }

    #[test]
    fn display_forward_pass_export_names_the_iteration_and_the_forward_pass() {
        let err = SddpError::ForwardPassExport(ForwardPassExportError::ReceiverClosed {
            iteration: 7,
            forward_pass: 3,
        });
        assert_eq!(
            err.to_string(),
            "forward-pass export error: forward-pass export receiver closed at iteration 7, \
             forward pass 3"
        );
    }

    #[test]
    fn forward_pass_export_errors_take_the_class_of_their_cause() {
        let err = SddpError::from(ForwardPassExportError::ReceiverClosed {
            iteration: 4,
            forward_pass: 1,
        });
        assert_eq!(err.class(), ErrorClass::Internal, "{err}");
    }

    #[test]
    fn forward_pass_export_write_failures_take_the_class_of_their_source() {
        let table = [
            (
                OutputError::IoError {
                    path: PathBuf::from("out/training/forward_passes"),
                    source: std::io::Error::other("no space left on device"),
                },
                ErrorClass::Io,
            ),
            (
                OutputError::ForeignEntry {
                    dir: PathBuf::from("out/training/forward_passes"),
                    entry: PathBuf::from("out/training/forward_passes/notes.txt"),
                },
                ErrorClass::InvalidInput,
            ),
            (
                OutputError::SerializationError {
                    entity: "forward_passes".to_string(),
                    message: "iteration exceeds the column maximum".to_string(),
                },
                ErrorClass::Internal,
            ),
        ];
        for (source, class) in table {
            let err = SddpError::from(ForwardPassExportError::WriteFailed {
                iteration: 3,
                source,
            });
            assert_eq!(err.class(), class, "{err}");
        }
    }

    #[test]
    fn display_checkpoint_write_names_the_iteration_and_the_write_failure() {
        let err = SddpError::CheckpointWrite {
            iteration: 7,
            source: OutputError::IoError {
                path: PathBuf::from("out/policy.staging"),
                source: std::io::Error::other("no space left on device"),
            },
        };
        assert_eq!(
            err.to_string(),
            "checkpoint write at iteration 7 failed: I/O error accessing out/policy.staging: \
             no space left on device"
        );
    }

    #[test]
    fn lp_index_overflow_display_names_the_stage_the_dimension_and_the_value() {
        let err = SddpError::LpIndexOverflow {
            stage_id: 3,
            dimension: "nonzero count",
            value: i32::MAX as usize + 1,
        };
        assert_eq!(
            err.to_string(),
            "stage 3 LP nonzero count 2147483648 exceeds the solver's i32 index limit"
        );
    }
}
