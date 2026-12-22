//! Reasons the hydro production-model builder refuses an FPHA configuration.

use std::fmt;

use novomodelo_core::EntityLabel;
use novomodelo_io::LoadError;

use crate::fpha_fitting::FphaFittingError;

/// A hydro production-model failure; `Display` is the English text.
#[derive(Debug)]
pub enum ProductionModelReason {
    /// A `source: "computed"` hydro whose stage range or season leaves a study stage without an FPHA
    /// configuration.
    ComputedStageUncovered {
        /// The hydro.
        hydro: EntityLabel,
        /// The uncovered study stage.
        stage: i32,
    },
    /// A `source: "computed"` hydro that lacks an input the fitting needs.
    ComputedPrerequisiteMissing {
        /// The hydro.
        hydro: EntityLabel,
        /// The first missing input.
        missing: ComputedPrerequisite,
    },
    /// A hydro with `generation_model: "fpha"` that has no `hydro_production_models.json` entry.
    FphaWithoutConfigEntry {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A precomputed-FPHA hydro with no hyperplane rows for a stage and no all-stage rows.
    NoHyperplaneRowsForStage {
        /// The hydro.
        hydro: EntityLabel,
        /// The stage without rows.
        stage: i32,
    },
    /// A hydro and stage whose hyperplanes all have `gamma_q <= 0`.
    NoPositiveTurbinedCoefficient {
        /// The hydro.
        hydro: EntityLabel,
        /// The stage whose planes are all flat in turbined flow.
        stage: i32,
    },
    /// A hyperplane row with `gamma_q < 0`.
    TurbinedCoefficientNegative {
        /// The hydro.
        hydro: EntityLabel,
        /// The offending plane.
        plane: i32,
        /// The stage the row serves.
        stage: i32,
        /// The negative `gamma_q`.
        gamma_q: f64,
    },
    /// A hyperplane row whose `kappa` is outside `(0, 1]`.
    CorrectionFactorOutOfRange {
        /// The hydro.
        hydro: EntityLabel,
        /// The offending plane.
        plane: i32,
        /// The stage the row serves.
        stage: i32,
        /// The out-of-range `kappa`.
        kappa: f64,
    },
    /// The `hydro_energy_productivity` table the productivity override rejects.
    ProductivityOverride(Box<LoadError>),
    /// The geometry or FPHA settings the computed FPHA fitting refuses.
    FphaFitting(FphaFittingError),
    /// A hydro whose downstream plant's forebay table failed to build, so its downstream level
    /// cannot be read.
    DownstreamForebayUnreadable {
        /// The hydro.
        hydro: EntityLabel,
        /// The error the downstream plant's forebay table raised.
        source: FphaFittingError,
    },
}

impl fmt::Display for ProductionModelReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ComputedStageUncovered { hydro, stage } => write!(
                f,
                "{hydro} has source: \"computed\" but no FphaColumnLayout covers stage {stage} \
                 in hydro_production_models.json"
            ),
            Self::ComputedPrerequisiteMissing { hydro, missing } => write!(
                f,
                "{hydro} has source: \"computed\" but is missing {missing}. Computed FPHA \
                 fitting requires tailrace, hydraulic_losses, efficiency, and geometry data."
            ),
            Self::FphaWithoutConfigEntry { hydro } => write!(
                f,
                "{hydro} has generation_model: \"fpha\" in hydros.json but no entry in \
                 hydro_production_models.json. Add an entry with source: \"precomputed\" to \
                 specify the hyperplane source."
            ),
            Self::NoHyperplaneRowsForStage { hydro, stage } => write!(
                f,
                "{hydro} is configured as FPHA but has no hyperplane rows in \
                 fpha_hyperplanes.parquet for stage {stage} (and no global all-stage rows)."
            ),
            Self::NoPositiveTurbinedCoefficient { hydro, stage } => write!(
                f,
                "{hydro} stage {stage}: no hyperplane has gamma_q > 0, so generation would not \
                 depend on turbined flow"
            ),
            Self::TurbinedCoefficientNegative {
                hydro,
                plane,
                stage,
                gamma_q,
            } => write!(
                f,
                "{hydro} plane {plane} stage {stage}: gamma_q must be >= 0 (more turbined flow \
                 must not decrease generation), got gamma_q = {gamma_q}"
            ),
            Self::CorrectionFactorOutOfRange {
                hydro,
                plane,
                stage,
                kappa,
            } => write!(
                f,
                "{hydro} plane {plane} stage {stage}: kappa must be in (0, 1] (correction \
                 factor range), got kappa = {kappa}"
            ),
            Self::ProductivityOverride(source) => fmt::Display::fmt(source, f),
            Self::FphaFitting(source) => fmt::Display::fmt(source, f),
            Self::DownstreamForebayUnreadable { hydro, source } => {
                write!(f, "{hydro} cannot read its downstream forebay: {source}")
            }
        }
    }
}

/// An input a `source: "computed"` hydro needs for the FPHA fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputedPrerequisite {
    /// The `tailrace` table.
    Tailrace,
    /// The `hydraulic_losses` entry.
    HydraulicLosses,
    /// The `efficiency` entry.
    Efficiency,
    /// At least one geometry row.
    GeometryData,
}

impl ComputedPrerequisite {
    /// The input word: `tailrace`, `hydraulic_losses`, `efficiency` or `geometry data`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tailrace => "tailrace",
            Self::HydraulicLosses => "hydraulic_losses",
            Self::Efficiency => "efficiency",
            Self::GeometryData => "geometry data",
        }
    }
}

impl fmt::Display for ComputedPrerequisite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ProductionModelReason {
    /// One reason per variant, named by the variant; `FphaFitting` and `DownstreamForebayUnreadable`
    /// add one per source sample, named `<Variant>::<SourceVariant>`.
    // RATIONALE: a literal table with one row per variant, so splitting would scatter the rows.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use std::path::PathBuf;

        use novomodelo_core::EntityId;
        use novomodelo_io::SchemaReason;
        use novomodelo_io::schema_reason::production::ProductionReason;

        let hydro = || EntityLabel::hydro("Furnas", EntityId(3));
        vec![
            (
                "ComputedStageUncovered",
                Self::ComputedStageUncovered {
                    hydro: hydro(),
                    stage: 5,
                },
            ),
            (
                "ComputedPrerequisiteMissing",
                Self::ComputedPrerequisiteMissing {
                    hydro: hydro(),
                    missing: ComputedPrerequisite::GeometryData,
                },
            ),
            (
                "FphaWithoutConfigEntry",
                Self::FphaWithoutConfigEntry { hydro: hydro() },
            ),
            (
                "NoHyperplaneRowsForStage",
                Self::NoHyperplaneRowsForStage {
                    hydro: hydro(),
                    stage: 5,
                },
            ),
            (
                "NoPositiveTurbinedCoefficient",
                Self::NoPositiveTurbinedCoefficient {
                    hydro: hydro(),
                    stage: 5,
                },
            ),
            (
                "TurbinedCoefficientNegative",
                Self::TurbinedCoefficientNegative {
                    hydro: hydro(),
                    plane: 2,
                    stage: 5,
                    gamma_q: -0.25,
                },
            ),
            (
                "CorrectionFactorOutOfRange",
                Self::CorrectionFactorOutOfRange {
                    hydro: hydro(),
                    plane: 2,
                    stage: 5,
                    kappa: 1.5,
                },
            ),
            (
                "ProductivityOverride",
                Self::ProductivityOverride(Box::new(LoadError::SchemaError {
                    path: PathBuf::from("<hydro_energy_productivity>"),
                    field: "hydro_energy_productivity.duplicate_entry".to_owned(),
                    reason: SchemaReason::Production(ProductionReason::DuplicateProductivityKey {
                        hydro_id: 3,
                        stage_id: None,
                    }),
                })),
            ),
        ]
        .into_iter()
        .chain(
            FphaFittingError::samples()
                .into_iter()
                .flat_map(|(_, source)| {
                    let (fitting_name, forebay_name) = match source {
                        FphaFittingError::InsufficientPoints { .. } => (
                            "FphaFitting::InsufficientPoints",
                            "DownstreamForebayUnreadable::InsufficientPoints",
                        ),
                        FphaFittingError::NonMonotonicVolume { .. } => (
                            "FphaFitting::NonMonotonicVolume",
                            "DownstreamForebayUnreadable::NonMonotonicVolume",
                        ),
                        FphaFittingError::NonMonotonicHeight { .. } => (
                            "FphaFitting::NonMonotonicHeight",
                            "DownstreamForebayUnreadable::NonMonotonicHeight",
                        ),
                        FphaFittingError::EmptyFittingWindow { .. } => (
                            "FphaFitting::EmptyFittingWindow",
                            "DownstreamForebayUnreadable::EmptyFittingWindow",
                        ),
                        FphaFittingError::UncoveredFittingWindow { .. } => (
                            "FphaFitting::UncoveredFittingWindow",
                            "DownstreamForebayUnreadable::UncoveredFittingWindow",
                        ),
                        FphaFittingError::InsufficientDiscretization { .. } => (
                            "FphaFitting::InsufficientDiscretization",
                            "DownstreamForebayUnreadable::InsufficientDiscretization",
                        ),
                        FphaFittingError::InvalidProductionGrid { .. } => (
                            "FphaFitting::InvalidProductionGrid",
                            "DownstreamForebayUnreadable::InvalidProductionGrid",
                        ),
                        FphaFittingError::ConvexHullFailed { .. } => (
                            "FphaFitting::ConvexHullFailed",
                            "DownstreamForebayUnreadable::ConvexHullFailed",
                        ),
                        FphaFittingError::FitWithoutPlanes { .. } => (
                            "FphaFitting::FitWithoutPlanes",
                            "DownstreamForebayUnreadable::FitWithoutPlanes",
                        ),
                        FphaFittingError::NonFiniteFitCoefficient { .. } => (
                            "FphaFitting::NonFiniteFitCoefficient",
                            "DownstreamForebayUnreadable::NonFiniteFitCoefficient",
                        ),
                        FphaFittingError::FitBelowGrid { .. } => (
                            "FphaFitting::FitBelowGrid",
                            "DownstreamForebayUnreadable::FitBelowGrid",
                        ),
                        FphaFittingError::NonPositiveAlpha { .. } => (
                            "FphaFitting::NonPositiveAlpha",
                            "DownstreamForebayUnreadable::NonPositiveAlpha",
                        ),
                        FphaFittingError::InvalidCoefficient { .. } => (
                            "FphaFitting::InvalidCoefficient",
                            "DownstreamForebayUnreadable::InvalidCoefficient",
                        ),
                        FphaFittingError::TailraceGap { .. } => (
                            "FphaFitting::TailraceGap",
                            "DownstreamForebayUnreadable::TailraceGap",
                        ),
                        FphaFittingError::TailraceDiscontinuity { .. } => (
                            "FphaFitting::TailraceDiscontinuity",
                            "DownstreamForebayUnreadable::TailraceDiscontinuity",
                        ),
                        FphaFittingError::TailraceFamilyKeyMissing { .. } => (
                            "FphaFitting::TailraceFamilyKeyMissing",
                            "DownstreamForebayUnreadable::TailraceFamilyKeyMissing",
                        ),
                    };
                    [
                        (fitting_name, Self::FphaFitting(source.clone())),
                        (
                            forebay_name,
                            Self::DownstreamForebayUnreadable {
                                hydro: hydro(),
                                source,
                            },
                        ),
                    ]
                }),
        )
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{ComputedPrerequisite, ProductionModelReason};

    // RATIONALE: one literal row per sample, so a new variant fails the length check.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 40] = [
            (
                "ComputedStageUncovered",
                "Hydro \"Furnas\" (id=3) has source: \"computed\" but no FphaColumnLayout \
                 covers stage 5 in hydro_production_models.json",
            ),
            (
                "ComputedPrerequisiteMissing",
                "Hydro \"Furnas\" (id=3) has source: \"computed\" but is missing geometry data. \
                 Computed FPHA fitting requires tailrace, hydraulic_losses, \
                 efficiency, and geometry data.",
            ),
            (
                "FphaWithoutConfigEntry",
                "Hydro \"Furnas\" (id=3) has generation_model: \"fpha\" in hydros.json \
                 but no entry in hydro_production_models.json. \
                 Add an entry with source: \"precomputed\" to specify the hyperplane source.",
            ),
            (
                "NoHyperplaneRowsForStage",
                "Hydro \"Furnas\" (id=3) is configured as FPHA but has no hyperplane rows \
                 in fpha_hyperplanes.parquet for stage 5 (and no global all-stage rows).",
            ),
            (
                "NoPositiveTurbinedCoefficient",
                "Hydro \"Furnas\" (id=3) stage 5: no hyperplane has gamma_q > 0, so generation \
                 would not depend on turbined flow",
            ),
            (
                "TurbinedCoefficientNegative",
                "Hydro \"Furnas\" (id=3) plane 2 stage 5: gamma_q must be >= 0 (more turbined flow \
                 must not decrease generation), got gamma_q = -0.25",
            ),
            (
                "CorrectionFactorOutOfRange",
                "Hydro \"Furnas\" (id=3) plane 2 stage 5: kappa must be in (0, 1] (correction \
                 factor range), got kappa = 1.5",
            ),
            (
                "ProductivityOverride",
                "schema error in <hydro_energy_productivity>, field \
                 hydro_energy_productivity.duplicate_entry: duplicate (hydro_id=3, \
                 stage_id=NULL) key",
            ),
            (
                "FphaFitting::InsufficientPoints",
                "Hydro \"Furnas\" (id=6): VHA curve has 0 point(s); at least 1 is required (a single \
                 point defines a constant forebay)",
            ),
            (
                "DownstreamForebayUnreadable::InsufficientPoints",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): VHA \
                 curve has 0 point(s); at least 1 is required (a single point defines a constant \
                 forebay)",
            ),
            (
                "FphaFitting::NonMonotonicVolume",
                "Hydro \"Furnas\" (id=6): volume is not strictly increasing at index 2: v[2]=90 is not \
                 greater than v[1]=100",
            ),
            (
                "DownstreamForebayUnreadable::NonMonotonicVolume",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): volume \
                 is not strictly increasing at index 2: v[2]=90 is not greater than v[1]=100",
            ),
            (
                "FphaFitting::NonMonotonicHeight",
                "Hydro \"Furnas\" (id=6): height decreases at index 2: h[2]=399 < h[1]=400",
            ),
            (
                "DownstreamForebayUnreadable::NonMonotonicHeight",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): height \
                 decreases at index 2: h[2]=399 < h[1]=400",
            ),
            (
                "FphaFitting::EmptyFittingWindow",
                "Hydro \"Furnas\" (id=6): fitting window is empty after resolution: v_min=100 >= \
                 v_max=50",
            ),
            (
                "DownstreamForebayUnreadable::EmptyFittingWindow",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): fitting \
                 window is empty after resolution: v_min=100 >= v_max=50",
            ),
            (
                "FphaFitting::UncoveredFittingWindow",
                "Hydro \"Furnas\" (id=6): the fitting window [0, 200] hm³ is not covered by the \
                 hydro_geometry.parquet volume range [10, 150] hm³; extend the geometry to \
                 cover it",
            ),
            (
                "DownstreamForebayUnreadable::UncoveredFittingWindow",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): the \
                 fitting window [0, 200] hm³ is not covered by the hydro_geometry.parquet volume \
                 range [10, 150] hm³; extend the geometry to cover it",
            ),
            (
                "FphaFitting::InsufficientDiscretization",
                "Hydro \"Furnas\" (id=6): discretization count for 'volume' is 1, which is below the \
                 minimum required",
            ),
            (
                "DownstreamForebayUnreadable::InsufficientDiscretization",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): \
                 discretization count for 'volume' is 1, which is below the minimum required",
            ),
            (
                "FphaFitting::InvalidProductionGrid",
                "Hydro \"Furnas\" (id=6): on the fitting grid of stage 3 the production \
                 function has 0 non-finite point(s) and a largest generation of 0 MW; the fit \
                 needs every point finite and a positive largest generation. Check that net \
                 head is positive over the fitting grid",
            ),
            (
                "DownstreamForebayUnreadable::InvalidProductionGrid",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" \
                 (id=6): on the fitting grid of stage 3 the production function has 0 \
                 non-finite point(s) and a largest generation of 0 MW; the fit needs every \
                 point finite and a positive largest generation. Check that net head is \
                 positive over the fitting grid",
            ),
            (
                "FphaFitting::ConvexHullFailed",
                "Hydro \"Furnas\" (id=6): the convex hull of the production cloud of stage 3 \
                 failed: qhull exited with code 2",
            ),
            (
                "DownstreamForebayUnreadable::ConvexHullFailed",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" \
                 (id=6): the convex hull of the production cloud of stage 3 failed: qhull \
                 exited with code 2",
            ),
            (
                "FphaFitting::FitWithoutPlanes",
                "Hydro \"Furnas\" (id=6): the fit of stage 3 produced no plane bounding the \
                 production cloud from above",
            ),
            (
                "DownstreamForebayUnreadable::FitWithoutPlanes",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" \
                 (id=6): the fit of stage 3 produced no plane bounding the production cloud \
                 from above",
            ),
            (
                "FphaFitting::NonFiniteFitCoefficient",
                "Hydro \"Furnas\" (id=6): plane 1 of the fit of stage 3 has a non-finite \
                 coefficient: gamma_0=0, gamma_v=NaN, gamma_q=0.5",
            ),
            (
                "DownstreamForebayUnreadable::NonFiniteFitCoefficient",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" \
                 (id=6): plane 1 of the fit of stage 3 has a non-finite coefficient: \
                 gamma_0=0, gamma_v=NaN, gamma_q=0.5",
            ),
            (
                "FphaFitting::FitBelowGrid",
                "Hydro \"Furnas\" (id=6): the fitted planes of stage 3 pass below the \
                 production function at volume 100 hm³ and turbined flow 250 m³/s: 79.5 MW \
                 against 80 MW, beyond the fit tolerance",
            ),
            (
                "DownstreamForebayUnreadable::FitBelowGrid",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" \
                 (id=6): the fitted planes of stage 3 pass below the production function at \
                 volume 100 hm³ and turbined flow 250 m³/s: 79.5 MW against 80 MW, beyond the \
                 fit tolerance",
            ),
            (
                "FphaFitting::NonPositiveAlpha",
                "Hydro \"Furnas\" (id=6): least-squares alpha_FPHA -0.5 is not strictly positive; \
                 alpha_FPHA must be > 0",
            ),
            (
                "DownstreamForebayUnreadable::NonPositiveAlpha",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): \
                 least-squares alpha_FPHA -0.5 is not strictly positive; alpha_FPHA must be > 0",
            ),
            (
                "FphaFitting::InvalidCoefficient",
                "Hydro \"Furnas\" (id=6): hyperplane 2 has an invalid coefficient: \
                 gamma_v=-1.000000e-2 must be >= 0 (more storage should increase production)",
            ),
            (
                "DownstreamForebayUnreadable::InvalidCoefficient",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): \
                 hyperplane 2 has an invalid coefficient: gamma_v=-1.000000e-2 must be >= 0 \
                 (more storage should increase production)",
            ),
            (
                "FphaFitting::TailraceGap",
                "Hydro \"Furnas\" (id=6): tailrace segments leave a gap or overlap at the boundary: \
                 previous outflow_max=1000 does not meet next outflow_min=1200",
            ),
            (
                "DownstreamForebayUnreadable::TailraceGap",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): \
                 tailrace segments leave a gap or overlap at the boundary: previous \
                 outflow_max=1000 does not meet next outflow_min=1200",
            ),
            (
                "FphaFitting::TailraceDiscontinuity",
                "Hydro \"Furnas\" (id=6): tailrace segments are discontinuous at q=800: left \
                 tailrace_level=100 != right tailrace_level=101.5",
            ),
            (
                "DownstreamForebayUnreadable::TailraceDiscontinuity",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): \
                 tailrace segments are discontinuous at q=800: left tailrace_level=100 != right \
                 tailrace_level=101.5",
            ),
            (
                "FphaFitting::TailraceFamilyKeyMissing",
                "Hydro \"Furnas\" (id=6): tailrace table has 2 families but at least one carries no \
                 downstream reference level (downstream_reference_level_m); a keyless family is \
                 only valid for a single-family plant",
            ),
            (
                "DownstreamForebayUnreadable::TailraceFamilyKeyMissing",
                "Hydro \"Furnas\" (id=3) cannot read its downstream forebay: Hydro \"Furnas\" (id=6): \
                 tailrace table has 2 families but at least one carries no downstream reference \
                 level (downstream_reference_level_m); a keyless family is only valid for a \
                 single-family plant",
            ),
        ];
        let samples = ProductionModelReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    #[test]
    fn discriminator_words_match_the_pre_migration_literals() {
        for (missing, word) in [
            (ComputedPrerequisite::Tailrace, "tailrace"),
            (ComputedPrerequisite::HydraulicLosses, "hydraulic_losses"),
            (ComputedPrerequisite::Efficiency, "efficiency"),
            (ComputedPrerequisite::GeometryData, "geometry data"),
        ] {
            assert_eq!(missing.as_str(), word);
        }
    }
}
