//! Typed reasons for case-file schema failures.
//!
//! A [`SchemaReason`] carries the values of one failure; its [`Display`](std::fmt::Display) is the
//! English text. A consumer that renders another language matches the enum exhaustively and the
//! families it holds. The text a deserializer authored is carried verbatim in
//! [`SchemaReason::Deserializer`] and stays in English.

use std::fmt;

use novomodelo_core::EntityLabel;

use crate::JsonSyntaxError;
use crate::stage_resolve::StageResolveError;

pub mod boundary;
pub mod column;
pub mod common;
pub mod config;
pub mod constraints;
pub mod expression;
pub mod hydro_physics;
pub mod hydros;
pub mod legacy;
pub mod penalties;
pub mod production;
pub mod scalar_parameters;
pub mod scenarios;
pub mod scenarios_external;
pub mod stages;
pub mod system;

use boundary::BoundaryReason;
use column::ColumnReason;
use common::CommonReason;
use config::ConfigReason;
use constraints::ConstraintsReason;
use expression::ExpressionFinding;
use hydro_physics::HydroPhysicsReason;
use hydros::HydrosReason;
use legacy::LegacyReason;
use penalties::PenaltiesReason;
use production::ProductionReason;
use scalar_parameters::ScalarParametersReason;
use scenarios::ScenariosReason;
use scenarios_external::ScenariosExternalReason;
use stages::StagesReason;
use system::SystemReason;

/// Why a case file failed schema validation.
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaReason {
    /// A reason shared by several file families.
    Common(Box<CommonReason>),
    /// A boundary-conditions file schema failure.
    Boundary(BoundaryReason),
    /// A column-set or column-type failure of an input Parquet file.
    Column(ColumnReason),
    /// A `config.json` schema failure.
    Config(ConfigReason),
    /// A generic-constraints file schema failure.
    Constraints(ConstraintsReason),
    /// A generic-constraint expression rejection.
    Expression(Box<ExpressionFinding>),
    /// A tailrace, reservoir-geometry or evaporation file schema failure.
    HydroPhysics(HydroPhysicsReason),
    /// A `hydros.json` schema failure.
    Hydros(HydrosReason),
    /// A windowed-history, post-study-stage or initial-condition file schema failure.
    Legacy(LegacyReason),
    /// A `penalties.json` or bus deficit-curve schema failure.
    Penalties(PenaltiesReason),
    /// A hydro production-model file schema failure.
    Production(ProductionReason),
    /// A scalar-parameters file schema failure.
    ScalarParameters(ScalarParametersReason),
    /// A stochastic-scenario file schema failure.
    Scenarios(ScenariosReason),
    /// An external-scenario file or `correlation.json` schema failure.
    ScenariosExternal(ScenariosExternalReason),
    /// A `stages.json` schema failure.
    Stages(StagesReason),
    /// A schema failure of a `system/` entity file.
    System(SystemReason),
    /// A failure of one entity's entry, cited by its name and id.
    Cited {
        /// The entity the failure is about.
        entity: EntityLabel,
        /// Why that entity's entry fails the schema check.
        reason: Box<SchemaReason>,
    },
    /// A `stage_id` that resolves to no declared study stage.
    StageResolve(StageResolveError),
    /// The deserializer's own message, kept verbatim.
    Deserializer(JsonSyntaxError),
}

const _: () = assert!(std::mem::size_of::<SchemaReason>() <= 64);

impl fmt::Display for SchemaReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Common(reason) => fmt::Display::fmt(reason, f),
            Self::Boundary(reason) => fmt::Display::fmt(reason, f),
            Self::Column(reason) => fmt::Display::fmt(reason, f),
            Self::Config(reason) => fmt::Display::fmt(reason, f),
            Self::Constraints(reason) => fmt::Display::fmt(reason, f),
            Self::Expression(finding) => fmt::Display::fmt(finding, f),
            Self::HydroPhysics(reason) => fmt::Display::fmt(reason, f),
            Self::Hydros(reason) => fmt::Display::fmt(reason, f),
            Self::Legacy(reason) => fmt::Display::fmt(reason, f),
            Self::Penalties(reason) => fmt::Display::fmt(reason, f),
            Self::Production(reason) => fmt::Display::fmt(reason, f),
            Self::ScalarParameters(reason) => fmt::Display::fmt(reason, f),
            Self::Scenarios(reason) => fmt::Display::fmt(reason, f),
            Self::ScenariosExternal(reason) => fmt::Display::fmt(reason, f),
            Self::Stages(reason) => fmt::Display::fmt(reason, f),
            Self::System(reason) => fmt::Display::fmt(reason, f),
            Self::Cited { entity, reason } => write!(f, "{entity}: {reason}"),
            Self::StageResolve(error) => fmt::Display::fmt(error, f),
            Self::Deserializer(error) => fmt::Display::fmt(error, f),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl SchemaReason {
    /// One reason per variant of every family, named by the variant, plus a `Deserializer`
    /// reason with a position and one without.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        let deserializer = [
            (
                "DeserializerWithPosition",
                serde_json::from_str::<u8>("\"x\"").err(),
            ),
            (
                "DeserializerWithoutPosition",
                serde_json::from_value::<u8>(serde_json::Value::String("x".to_owned())).err(),
            ),
        ]
        .into_iter()
        .filter_map(|(name, error)| {
            Some((
                name,
                Self::Deserializer(JsonSyntaxError::from_serde_json(&error?)),
            ))
        });

        CommonReason::samples()
            .into_iter()
            .map(|(name, reason)| (name, Self::Common(Box::new(reason))))
            .chain(
                BoundaryReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Boundary(reason))),
            )
            .chain(
                ColumnReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Column(reason))),
            )
            .chain(
                ConfigReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Config(reason))),
            )
            .chain(
                ConstraintsReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Constraints(reason))),
            )
            .chain(
                expression::ExpressionReason::samples()
                    .into_iter()
                    .map(|(name, reason)| {
                        let finding = ExpressionFinding {
                            fragment: Some("@vaz".to_owned()),
                            reason,
                        };
                        (name, Self::Expression(Box::new(finding)))
                    }),
            )
            .chain(
                HydroPhysicsReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::HydroPhysics(reason))),
            )
            .chain(
                HydrosReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Hydros(reason))),
            )
            .chain(
                LegacyReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Legacy(reason))),
            )
            .chain(
                PenaltiesReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Penalties(reason))),
            )
            .chain(
                ProductionReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Production(reason))),
            )
            .chain(
                ScalarParametersReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::ScalarParameters(reason))),
            )
            .chain(
                ScenariosReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Scenarios(reason))),
            )
            .chain(
                ScenariosExternalReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::ScenariosExternal(reason))),
            )
            .chain(
                StagesReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::Stages(reason))),
            )
            .chain(
                SystemReason::samples()
                    .into_iter()
                    .map(|(name, reason)| (name, Self::System(reason))),
            )
            .chain(std::iter::once((
                "Cited",
                Self::Cited {
                    entity: EntityLabel::hydro("LAJES", novomodelo_core::EntityId(124)),
                    reason: Box::new(Self::Common(Box::new(CommonReason::ValueNull))),
                },
            )))
            .chain(
                StageResolveError::samples()
                    .into_iter()
                    .map(|(name, error)| (name, Self::StageResolve(error))),
            )
            .chain(deserializer)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::test_support::sample_coverage::{
        assert_aggregate_samples_cover, assert_samples_cover,
    };

    use super::{
        SchemaReason, boundary::BoundaryReason, column::ColumnReason, common::CommonReason,
        config::ConfigReason, constraints::ConstraintsReason, expression::ExpressionReason,
        hydro_physics::HydroPhysicsReason, hydros::HydrosReason, legacy::LegacyReason,
        penalties::PenaltiesReason, production::ProductionReason,
        scalar_parameters::ScalarParametersReason, scenarios::ScenariosReason,
        scenarios_external::ScenariosExternalReason, stages::StagesReason, system::SystemReason,
    };

    #[test]
    fn every_schema_reason_variant_has_a_sample() {
        assert_aggregate_samples_cover(
            include_str!("mod.rs"),
            "SchemaReason",
            &SchemaReason::samples(),
            "names are leaf names under family arms, and the Deserializer samples are named for their position case",
        );
        assert_samples_cover(
            include_str!("common.rs"),
            "CommonReason",
            &CommonReason::samples(),
        );
        assert_samples_cover(
            include_str!("boundary.rs"),
            "BoundaryReason",
            &BoundaryReason::samples(),
        );
        assert_samples_cover(
            include_str!("column.rs"),
            "ColumnReason",
            &ColumnReason::samples(),
        );
        assert_samples_cover(
            include_str!("config.rs"),
            "ConfigReason",
            &ConfigReason::samples(),
        );
        assert_samples_cover(
            include_str!("constraints.rs"),
            "ConstraintsReason",
            &ConstraintsReason::samples(),
        );
        assert_samples_cover(
            include_str!("expression.rs"),
            "ExpressionReason",
            &ExpressionReason::samples(),
        );
        assert_samples_cover(
            include_str!("hydro_physics.rs"),
            "HydroPhysicsReason",
            &HydroPhysicsReason::samples(),
        );
        assert_samples_cover(
            include_str!("hydros.rs"),
            "HydrosReason",
            &HydrosReason::samples(),
        );
        assert_samples_cover(
            include_str!("legacy.rs"),
            "LegacyReason",
            &LegacyReason::samples(),
        );
        assert_samples_cover(
            include_str!("penalties.rs"),
            "PenaltiesReason",
            &PenaltiesReason::samples(),
        );
        assert_samples_cover(
            include_str!("production.rs"),
            "ProductionReason",
            &ProductionReason::samples(),
        );
        assert_samples_cover(
            include_str!("scalar_parameters.rs"),
            "ScalarParametersReason",
            &ScalarParametersReason::samples(),
        );
        assert_samples_cover(
            include_str!("scenarios.rs"),
            "ScenariosReason",
            &ScenariosReason::samples(),
        );
        assert_samples_cover(
            include_str!("scenarios_external.rs"),
            "ScenariosExternalReason",
            &ScenariosExternalReason::samples(),
        );
        assert_samples_cover(
            include_str!("stages.rs"),
            "StagesReason",
            &StagesReason::samples(),
        );
        assert_samples_cover(
            include_str!("system.rs"),
            "SystemReason",
            &SystemReason::samples(),
        );
    }

    #[test]
    fn schema_reason_fits_the_size_budget() {
        let size = std::mem::size_of::<SchemaReason>();
        assert!(
            size <= 64,
            "SchemaReason is {size} bytes, over the 64-byte budget"
        );
    }

    #[test]
    fn deserializer_samples_cover_both_positions() {
        let positions: Vec<_> = SchemaReason::samples()
            .into_iter()
            .filter_map(|(_, reason)| match reason {
                SchemaReason::Deserializer(error) => Some(error.position()),
                SchemaReason::Common(_)
                | SchemaReason::Boundary(_)
                | SchemaReason::Column(_)
                | SchemaReason::Config(_)
                | SchemaReason::Constraints(_)
                | SchemaReason::Expression(_)
                | SchemaReason::HydroPhysics(_)
                | SchemaReason::Hydros(_)
                | SchemaReason::Legacy(_)
                | SchemaReason::Penalties(_)
                | SchemaReason::Production(_)
                | SchemaReason::ScalarParameters(_)
                | SchemaReason::Scenarios(_)
                | SchemaReason::ScenariosExternal(_)
                | SchemaReason::Stages(_)
                | SchemaReason::System(_)
                | SchemaReason::Cited { .. }
                | SchemaReason::StageResolve(_) => None,
            })
            .collect();
        assert_eq!(positions.len(), 2);
        assert!(positions[0].is_some());
        assert!(positions[1].is_none());
    }
}
