//! English text of the library payloads.

use novomodelo_core::ValidationError;
use novomodelo_io::{ConstraintReason, ParseDetail, SchemaReason};
use novomodelo_sddp::ValidationReason;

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
}
