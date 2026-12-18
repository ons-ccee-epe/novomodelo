//! Typed reasons for a [`LoadError::ConstraintError`](crate::LoadError::ConstraintError).
//!
//! A [`ConstraintReason`] carries the values of one failure; its
//! [`Display`](std::fmt::Display) is the English text. A consumer that renders another language
//! matches the enum exhaustively.

use std::fmt;

use novomodelo_core::{EntityId, EntityLabel, ValidationError};

use crate::validation::ValidationEntry;

/// Why a load or estimation step raised a constraint error.
#[derive(Debug, Clone)]
pub enum ConstraintReason {
    /// Validation findings, one line each; built only by
    /// [`ValidationContext::into_result`](crate::validation::ValidationContext::into_result),
    /// never empty.
    Findings(Vec<ValidationEntry>),
    /// Schema validation failed without recording any finding. Internal; English in every
    /// locale.
    SchemaPhaseIncomplete,
    /// `SystemBuilder::build` rejected the assembled case.
    SystemBuild(Vec<ValidationError>),
    /// Partial estimation ran with no user inflow models to complete.
    EstimationStatsMissing,
    /// Hydros with estimated AR coefficients have no user-provided seasonal stats.
    EstimationStatsUncovered {
        /// The uncovered hydros, ascending.
        hydro_ids: Vec<EntityId>,
    },
    /// Deriving `residual_std_ratio` failed.
    ResidualDerivation(ResidualDerivationReason),
}

/// Why the periodic-ACF closure could not derive `residual_std_ratio`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidualDerivationReason {
    /// A model has AR order above zero or an annual component but its stage maps to no season.
    NoResolvableSeason {
        /// The hydro of the model.
        hydro: EntityLabel,
        /// The stage with no season.
        stage_id: i32,
    },
    /// The closure system has no solution for the hydro.
    SingularClosure {
        /// The hydro whose closure is singular.
        hydro: EntityLabel,
    },
    /// The derived ratio is non-finite: the coefficients imply a non-stationary process.
    NonFiniteResidualRatio {
        /// The hydro of the ratio.
        hydro: EntityLabel,
        /// The dense season ordinal of the ratio.
        season: usize,
    },
}

impl fmt::Display for ConstraintReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Findings(entries) => {
                let lines: Vec<String> = entries.iter().map(|e| e.line(e.message())).collect();
                f.write_str(&lines.join("\n"))
            }
            Self::SchemaPhaseIncomplete => {
                f.write_str("schema validation failed but no errors were collected")
            }
            Self::SystemBuild(errors) => {
                let lines: Vec<String> = errors.iter().map(ToString::to_string).collect();
                f.write_str(&lines.join("\n"))
            }
            Self::EstimationStatsMissing => f.write_str(
                "manifest indicates inflow_seasonal_stats.parquet is present \
                 but system.inflow_models() is empty; \
                 no user stats available for partial estimation",
            ),
            Self::EstimationStatsUncovered { hydro_ids } => {
                let ids: Vec<String> = hydro_ids.iter().map(ToString::to_string).collect();
                write!(
                    f,
                    "partial estimation: AR coefficients were estimated for hydro(s) \
                     [{ids}] but inflow_seasonal_stats.parquet has no entry for them; \
                     all hydros with estimated AR must have user-provided stats",
                    ids = ids.join(", ")
                )
            }
            Self::ResidualDerivation(reason) => fmt::Display::fmt(reason, f),
        }
    }
}

impl fmt::Display for ResidualDerivationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoResolvableSeason { hydro, stage_id } => write!(
                f,
                "{hydro} stage_id={stage_id} has AR order > 0 or an \
                 annual component but no resolvable season; cannot \
                 derive residual_std_ratio"
            ),
            Self::SingularClosure { hydro } => {
                write!(f, "residual_std_ratio closure is singular for {hydro}")
            }
            Self::NonFiniteResidualRatio { hydro, season } => write!(
                f,
                "derived residual_std_ratio is non-finite for {hydro} \
                 season={season}: the coefficients imply a non-stationary process \
                 (implied residual variance 1 - sum(psi*rho) is negative)"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ConstraintReason {
    /// One reason per variant, named by the variant; the residual-derivation variants are
    /// named `ResidualDerivation.<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::validation::ValidationContext;
        use crate::validation::diagnostic::StructuralDiagnostic;

        let mut findings = ValidationContext::new();
        findings.record(
            "system/hydros.json",
            Some("hydro_042"),
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        let mut samples = vec![
            (
                "Findings",
                Self::Findings(findings.errors().into_iter().cloned().collect()),
            ),
            ("SchemaPhaseIncomplete", Self::SchemaPhaseIncomplete),
            (
                "SystemBuild",
                Self::SystemBuild(vec![
                    ValidationError::DuplicateId {
                        entity_type: "Bus",
                        id: EntityId(1),
                    },
                    ValidationError::MissingUnitGroups {
                        hydro_id: EntityId(7),
                        hydro_name: "FURNAS".to_owned(),
                    },
                ]),
            ),
            ("EstimationStatsMissing", Self::EstimationStatsMissing),
            (
                "EstimationStatsUncovered",
                Self::EstimationStatsUncovered {
                    hydro_ids: vec![EntityId(1), EntityId(2)],
                },
            ),
        ];
        samples.extend(
            ResidualDerivationReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::ResidualDerivation(reason))),
        );
        samples
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ResidualDerivationReason {
    /// One reason per variant, named `ResidualDerivation.<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "ResidualDerivation.NoResolvableSeason",
                Self::NoResolvableSeason {
                    hydro: EntityLabel::hydro("LAJES", EntityId(7)),
                    stage_id: 3,
                },
            ),
            (
                "ResidualDerivation.SingularClosure",
                Self::SingularClosure {
                    hydro: EntityLabel::hydro("LAJES", EntityId(7)),
                },
            ),
            (
                "ResidualDerivation.NonFiniteResidualRatio",
                Self::NonFiniteResidualRatio {
                    hydro: EntityLabel::hydro("LAJES", EntityId(9)),
                    season: 2,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ConstraintReason::{
        self, EstimationStatsMissing, EstimationStatsUncovered, Findings, ResidualDerivation,
        SchemaPhaseIncomplete, SystemBuild,
    };
    use super::ResidualDerivationReason::{
        self, NoResolvableSeason, NonFiniteResidualRatio, SingularClosure,
    };
    use crate::validation::ValidationContext;
    use crate::validation::diagnostic::StructuralDiagnostic;
    use novomodelo_core::test_support::sample_coverage::assert_samples_cover;
    use novomodelo_core::{EntityId, EntityLabel, ValidationError};

    #[test]
    fn every_constraint_reason_variant_has_a_sample() {
        assert_samples_cover(
            include_str!("constraint_reason.rs"),
            "ConstraintReason",
            &ConstraintReason::samples(),
        );
        assert_samples_cover(
            include_str!("constraint_reason.rs"),
            "ResidualDerivationReason",
            &ResidualDerivationReason::samples(),
        );
    }

    #[test]
    fn display_matches_the_pre_migration_text() {
        let mut findings = ValidationContext::new();
        findings.record(
            "system/hydros.json",
            Some("hydro_042"),
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        let table: [(ConstraintReason, &str); 8] = [
            (
                Findings(findings.errors().into_iter().cloned().collect()),
                "[FileNotFound] system/hydros.json (hydro_042): required file \
                 'system/hydros.json' not found in case directory",
            ),
            (
                SchemaPhaseIncomplete,
                "schema validation failed but no errors were collected",
            ),
            (
                SystemBuild(vec![
                    ValidationError::DuplicateId {
                        entity_type: "Bus",
                        id: EntityId(1),
                    },
                    ValidationError::MissingUnitGroups {
                        hydro_id: EntityId(7),
                        hydro_name: "FURNAS".to_owned(),
                    },
                ]),
                "duplicate Bus id: 1\n\
                 Hydro \"FURNAS\" (id=7) declares no unit groups: at least one unit group is \
                 required",
            ),
            (
                EstimationStatsMissing,
                "manifest indicates inflow_seasonal_stats.parquet is present \
                 but system.inflow_models() is empty; \
                 no user stats available for partial estimation",
            ),
            (
                EstimationStatsUncovered {
                    hydro_ids: vec![EntityId(1), EntityId(2)],
                },
                "partial estimation: AR coefficients were estimated for hydro(s) \
                 [1, 2] but inflow_seasonal_stats.parquet has no entry for them; \
                 all hydros with estimated AR must have user-provided stats",
            ),
            (
                ResidualDerivation(NoResolvableSeason {
                    hydro: EntityLabel::hydro("LAJES", EntityId(7)),
                    stage_id: 3,
                }),
                "Hydro \"LAJES\" (id=7) stage_id=3 has AR order > 0 or an annual component \
                 but no resolvable season; cannot derive residual_std_ratio",
            ),
            (
                ResidualDerivation(SingularClosure {
                    hydro: EntityLabel::hydro("LAJES", EntityId(7)),
                }),
                "residual_std_ratio closure is singular for Hydro \"LAJES\" (id=7)",
            ),
            (
                ResidualDerivation(NonFiniteResidualRatio {
                    hydro: EntityLabel::hydro("LAJES", EntityId(9)),
                    season: 2,
                }),
                "derived residual_std_ratio is non-finite for Hydro \"LAJES\" (id=9) season=2: \
                 the coefficients imply a non-stationary process \
                 (implied residual variance 1 - sum(psi*rho) is negative)",
            ),
        ];

        for (reason, text) in &table {
            assert_eq!(&reason.to_string(), text, "{reason:?}");
        }
        for (name, sample) in ConstraintReason::samples() {
            assert!(
                table
                    .iter()
                    .any(|(reason, _)| format!("{reason:?}") == format!("{sample:?}")),
                "sample {name} has no row in the oracle table"
            );
        }
    }
}
