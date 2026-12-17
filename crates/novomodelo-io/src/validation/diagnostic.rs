//! Typed validation findings.
//!
//! A [`Diagnostic`] carries the values of one finding and the [`ValidationRule`] it reports;
//! its [`Display`](std::fmt::Display) is the English text. A consumer that renders another
//! language matches the enum exhaustively and the families it holds, keyed to the rule ids.
//! A layer records one through [`ValidationContext::record`](super::ValidationContext::record).

use std::fmt;

use super::rules::ValidationRule;

pub use super::dimensional::DimensionalDiagnostic;
pub use super::productivity_resolution::ProductivityResolutionDiagnostic;
pub use super::referential::ReferentialDiagnostic;
pub use super::scalar_parameters::ScalarParametersDiagnostic;
pub use super::schema::SchemaDiagnostic;
pub use super::semantic::{
    BlockBoundsDiagnostic, BoundFamily, BoundSubject, BusDeficitOverridesDiagnostic,
    ConstraintsDiagnostic, CorrelationDiagnostic, HydroDiagnostic, InflowSeedingDiagnostic,
    PostStudyCalendarDiagnostic, PostStudyFormatDiagnostic, PumpingDiagnostic, ScenariosDiagnostic,
    SeasonDiagnostic, SobolDiagnostic, StagesDiagnostic, ThermalDiagnostic, TravelTimeDiagnostic,
};
pub use super::structural::StructuralDiagnostic;

/// A validation finding.
#[derive(Debug, Clone, PartialEq)]
pub enum Diagnostic {
    /// Layer 1: presence of case files.
    Structural(StructuralDiagnostic),
    /// Layer 2: schema conformance of case files.
    Schema(SchemaDiagnostic),
    /// Layer 4: dimensional consistency.
    Dimensional(DimensionalDiagnostic),
    /// Layer 6: productivity resolution.
    ProductivityResolution(ProductivityResolutionDiagnostic),
    /// Scalar-parameter cross-validation.
    ScalarParameters(ScalarParametersDiagnostic),
    /// Layer 3: referential integrity.
    Referential(ReferentialDiagnostic),
    /// Layer 5a: hydro semantics.
    Hydro(HydroDiagnostic),
    /// Layer 5b: stage-structure semantics.
    Stages(StagesDiagnostic),
    /// Layer 5b: season semantics.
    Season(SeasonDiagnostic),
    /// Layer 5a: thermal semantics.
    Thermal(ThermalDiagnostic),
    /// Layer 5a: pumping-station semantics.
    Pumping(PumpingDiagnostic),
    /// Layer 5a: bound-override semantics.
    BlockBounds(BlockBoundsDiagnostic),
    /// Layer 5a: bus deficit override semantics.
    BusDeficitOverrides(BusDeficitOverridesDiagnostic),
    /// Layer 5b: penalty, scenario and external-library semantics.
    Scenarios(ScenariosDiagnostic),
    /// Layer 5b: correlation semantics.
    Correlation(CorrelationDiagnostic),
    /// Layer 5b: Sobol noise-method semantics.
    Sobol(SobolDiagnostic),
    /// Layer 5a: inflow lag-slot seeding semantics.
    InflowSeeding(InflowSeedingDiagnostic),
    /// Layer 5a: post-study calendar well-formedness.
    PostStudyCalendar(PostStudyCalendarDiagnostic),
    /// Layer 5a: post-study format rules.
    PostStudyFormat(PostStudyFormatDiagnostic),
    /// Layer 5a: water travel-time arcs.
    TravelTime(TravelTimeDiagnostic),
    /// Layer 5a: generic-constraint semantics.
    Constraints(ConstraintsDiagnostic),
}

impl Diagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::Structural(diagnostic) => diagnostic.rule(),
            Self::Schema(diagnostic) => diagnostic.rule(),
            Self::Dimensional(diagnostic) => diagnostic.rule(),
            Self::ProductivityResolution(diagnostic) => diagnostic.rule(),
            Self::ScalarParameters(diagnostic) => diagnostic.rule(),
            Self::Referential(diagnostic) => diagnostic.rule(),
            Self::Hydro(diagnostic) => diagnostic.rule(),
            Self::Stages(diagnostic) => diagnostic.rule(),
            Self::Season(diagnostic) => diagnostic.rule(),
            Self::Thermal(diagnostic) => diagnostic.rule(),
            Self::Pumping(diagnostic) => diagnostic.rule(),
            Self::BlockBounds(diagnostic) => diagnostic.rule(),
            Self::BusDeficitOverrides(diagnostic) => diagnostic.rule(),
            Self::Scenarios(diagnostic) => diagnostic.rule(),
            Self::Correlation(diagnostic) => diagnostic.rule(),
            Self::Sobol(diagnostic) => diagnostic.rule(),
            Self::InflowSeeding(diagnostic) => diagnostic.rule(),
            Self::PostStudyCalendar(diagnostic) => diagnostic.rule(),
            Self::PostStudyFormat(diagnostic) => diagnostic.rule(),
            Self::TravelTime(diagnostic) => diagnostic.rule(),
            Self::Constraints(diagnostic) => diagnostic.rule(),
        }
    }

    /// Every family's samples, named `<family>.<Variant>`.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(String, Self)> {
        fn named<D: Into<Diagnostic>>(
            family: &str,
            samples: Vec<(&'static str, D)>,
        ) -> impl Iterator<Item = (String, Diagnostic)> {
            samples
                .into_iter()
                .map(move |(variant, sample)| (format!("{family}.{variant}"), sample.into()))
        }

        named("structural", StructuralDiagnostic::samples())
            .chain(named("schema", SchemaDiagnostic::samples()))
            .chain(named("dimensional", DimensionalDiagnostic::samples()))
            .chain(named(
                "productivity_resolution",
                ProductivityResolutionDiagnostic::samples(),
            ))
            .chain(named(
                "scalar_parameters",
                ScalarParametersDiagnostic::samples(),
            ))
            .chain(named("referential", ReferentialDiagnostic::samples()))
            .chain(named("hydro", HydroDiagnostic::samples()))
            .chain(named("stages", StagesDiagnostic::samples()))
            .chain(named("season", SeasonDiagnostic::samples()))
            .chain(named("thermal", ThermalDiagnostic::samples()))
            .chain(named("pumping", PumpingDiagnostic::samples()))
            .chain(named("block_bounds", BlockBoundsDiagnostic::samples()))
            .chain(named(
                "bus_deficit_overrides",
                BusDeficitOverridesDiagnostic::samples(),
            ))
            .chain(named("scenarios", ScenariosDiagnostic::samples()))
            .chain(named("correlation", CorrelationDiagnostic::samples()))
            .chain(named("sobol", SobolDiagnostic::samples()))
            .chain(named("inflow_seeding", InflowSeedingDiagnostic::samples()))
            .chain(named(
                "post_study_calendar",
                PostStudyCalendarDiagnostic::samples(),
            ))
            .chain(named(
                "post_study_format",
                PostStudyFormatDiagnostic::samples(),
            ))
            .chain(named("travel_time", TravelTimeDiagnostic::samples()))
            .chain(named("constraints", ConstraintsDiagnostic::samples()))
            .collect()
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Structural(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Schema(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Dimensional(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::ProductivityResolution(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::ScalarParameters(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Referential(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Hydro(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Stages(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Season(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Thermal(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Pumping(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::BlockBounds(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::BusDeficitOverrides(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Scenarios(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Correlation(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Sobol(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::InflowSeeding(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::PostStudyCalendar(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::PostStudyFormat(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::TravelTime(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Constraints(diagnostic) => fmt::Display::fmt(diagnostic, f),
        }
    }
}

impl From<StructuralDiagnostic> for Diagnostic {
    fn from(diagnostic: StructuralDiagnostic) -> Self {
        Self::Structural(diagnostic)
    }
}

impl From<SchemaDiagnostic> for Diagnostic {
    fn from(diagnostic: SchemaDiagnostic) -> Self {
        Self::Schema(diagnostic)
    }
}

impl From<DimensionalDiagnostic> for Diagnostic {
    fn from(diagnostic: DimensionalDiagnostic) -> Self {
        Self::Dimensional(diagnostic)
    }
}

impl From<ProductivityResolutionDiagnostic> for Diagnostic {
    fn from(diagnostic: ProductivityResolutionDiagnostic) -> Self {
        Self::ProductivityResolution(diagnostic)
    }
}

impl From<ScalarParametersDiagnostic> for Diagnostic {
    fn from(diagnostic: ScalarParametersDiagnostic) -> Self {
        Self::ScalarParameters(diagnostic)
    }
}

impl From<ReferentialDiagnostic> for Diagnostic {
    fn from(diagnostic: ReferentialDiagnostic) -> Self {
        Self::Referential(diagnostic)
    }
}

impl From<HydroDiagnostic> for Diagnostic {
    fn from(diagnostic: HydroDiagnostic) -> Self {
        Self::Hydro(diagnostic)
    }
}

impl From<StagesDiagnostic> for Diagnostic {
    fn from(diagnostic: StagesDiagnostic) -> Self {
        Self::Stages(diagnostic)
    }
}

impl From<SeasonDiagnostic> for Diagnostic {
    fn from(diagnostic: SeasonDiagnostic) -> Self {
        Self::Season(diagnostic)
    }
}

impl From<ThermalDiagnostic> for Diagnostic {
    fn from(diagnostic: ThermalDiagnostic) -> Self {
        Self::Thermal(diagnostic)
    }
}

impl From<PumpingDiagnostic> for Diagnostic {
    fn from(diagnostic: PumpingDiagnostic) -> Self {
        Self::Pumping(diagnostic)
    }
}

impl From<BlockBoundsDiagnostic> for Diagnostic {
    fn from(diagnostic: BlockBoundsDiagnostic) -> Self {
        Self::BlockBounds(diagnostic)
    }
}

impl From<BusDeficitOverridesDiagnostic> for Diagnostic {
    fn from(diagnostic: BusDeficitOverridesDiagnostic) -> Self {
        Self::BusDeficitOverrides(diagnostic)
    }
}

impl From<ScenariosDiagnostic> for Diagnostic {
    fn from(diagnostic: ScenariosDiagnostic) -> Self {
        Self::Scenarios(diagnostic)
    }
}

impl From<CorrelationDiagnostic> for Diagnostic {
    fn from(diagnostic: CorrelationDiagnostic) -> Self {
        Self::Correlation(diagnostic)
    }
}

impl From<SobolDiagnostic> for Diagnostic {
    fn from(diagnostic: SobolDiagnostic) -> Self {
        Self::Sobol(diagnostic)
    }
}

impl From<InflowSeedingDiagnostic> for Diagnostic {
    fn from(diagnostic: InflowSeedingDiagnostic) -> Self {
        Self::InflowSeeding(diagnostic)
    }
}

impl From<PostStudyCalendarDiagnostic> for Diagnostic {
    fn from(diagnostic: PostStudyCalendarDiagnostic) -> Self {
        Self::PostStudyCalendar(diagnostic)
    }
}

impl From<PostStudyFormatDiagnostic> for Diagnostic {
    fn from(diagnostic: PostStudyFormatDiagnostic) -> Self {
        Self::PostStudyFormat(diagnostic)
    }
}

impl From<TravelTimeDiagnostic> for Diagnostic {
    fn from(diagnostic: TravelTimeDiagnostic) -> Self {
        Self::TravelTime(diagnostic)
    }
}

impl From<ConstraintsDiagnostic> for Diagnostic {
    fn from(diagnostic: ConstraintsDiagnostic) -> Self {
        Self::Constraints(diagnostic)
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::test_support::sample_coverage::{
        assert_aggregate_samples_cover, assert_samples_cover,
    };

    use super::*;

    #[test]
    fn every_family_variant_has_a_sample() {
        let samples = Diagnostic::samples();
        assert_aggregate_samples_cover(
            include_str!("diagnostic.rs"),
            "Diagnostic",
            &samples,
            "names carry the snake_case family prefix before the leaf variant",
        );
        for (name, diagnostic) in &samples {
            let family = name.split('.').next().unwrap_or_default().replace('_', "");
            let debug = format!("{diagnostic:?}");
            let arm = debug.split('(').next().unwrap_or_default().to_lowercase();
            assert_eq!(family, arm, "sample `{name}` is in the arm `{arm}`");
        }
        assert_samples_cover(
            include_str!("structural.rs"),
            "StructuralDiagnostic",
            &StructuralDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("schema.rs"),
            "SchemaDiagnostic",
            &SchemaDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("dimensional.rs"),
            "DimensionalDiagnostic",
            &DimensionalDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("productivity_resolution.rs"),
            "ProductivityResolutionDiagnostic",
            &ProductivityResolutionDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("scalar_parameters.rs"),
            "ScalarParametersDiagnostic",
            &ScalarParametersDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("referential.rs"),
            "ReferentialDiagnostic",
            &ReferentialDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/hydro.rs"),
            "HydroDiagnostic",
            &HydroDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/stages.rs"),
            "StagesDiagnostic",
            &StagesDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/season.rs"),
            "SeasonDiagnostic",
            &SeasonDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/thermal.rs"),
            "ThermalDiagnostic",
            &ThermalDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/pumping.rs"),
            "PumpingDiagnostic",
            &PumpingDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/block_bounds.rs"),
            "BlockBoundsDiagnostic",
            &BlockBoundsDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/bus_deficit_overrides.rs"),
            "BusDeficitOverridesDiagnostic",
            &BusDeficitOverridesDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/scenarios.rs"),
            "ScenariosDiagnostic",
            &ScenariosDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/correlation.rs"),
            "CorrelationDiagnostic",
            &CorrelationDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/sobol.rs"),
            "SobolDiagnostic",
            &SobolDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/inflow_seeding.rs"),
            "InflowSeedingDiagnostic",
            &InflowSeedingDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/post_study_calendar.rs"),
            "PostStudyCalendarDiagnostic",
            &PostStudyCalendarDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/post_study_format.rs"),
            "PostStudyFormatDiagnostic",
            &PostStudyFormatDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/travel_time.rs"),
            "TravelTimeDiagnostic",
            &TravelTimeDiagnostic::samples(),
        );
        assert_samples_cover(
            include_str!("semantic/constraints.rs"),
            "ConstraintsDiagnostic",
            &ConstraintsDiagnostic::samples(),
        );
    }
}
