//! English text of the library payloads.

use novomodelo_core::ValidationError;
use novomodelo_io::{ConstraintReason, ParseDetail, SchemaReason};
use novomodelo_sddp::validation_reason::{InflowResidualWarning, PolicyLoadWarning};
use novomodelo_sddp::{DroppedSourceDetail, ParOrderDetail, ValidationReason};
use novomodelo_stochastic::{
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason,
    UnsupportedNoiseMethodReason,
};

use super::PayloadText;
use super::en::En;

impl PayloadText for En {
    fn parse_detail(&self, detail: &ParseDetail) -> String {
        detail.to_string()
    }

    fn schema_reason(&self, reason: &SchemaReason) -> String {
        reason.to_string()
    }

    fn core_validation_error(&self, err: &ValidationError) -> String {
        err.to_string()
    }

    fn constraint_reason(&self, reason: &ConstraintReason) -> String {
        reason.to_string()
    }

    fn validation_reason(&self, reason: &ValidationReason) -> String {
        reason.to_string()
    }

    fn policy_load_warning(&self, warning: &PolicyLoadWarning) -> String {
        warning.to_string()
    }

    fn inflow_residual_warning(&self, warning: &InflowResidualWarning) -> String {
        warning.to_string()
    }

    fn boundary_dropped_detail(&self, detail: &DroppedSourceDetail) -> String {
        detail.to_string()
    }

    fn par_order_detail(&self, detail: &ParOrderDetail) -> Vec<String> {
        detail.lines()
    }

    fn invalid_correlation_reason(&self, reason: &InvalidCorrelationReason) -> String {
        reason.to_string()
    }

    fn invalid_par_parameters_reason(&self, reason: &InvalidParParametersReason) -> String {
        reason.to_string()
    }

    fn insufficient_data_reason(&self, reason: &InsufficientDataReason) -> String {
        reason.to_string()
    }

    fn unsupported_noise_method_reason(&self, reason: &UnsupportedNoiseMethodReason) -> String {
        reason.to_string()
    }
}
