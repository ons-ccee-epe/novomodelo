//! Reasons the hydro production-model builder refuses an FPHA configuration.

use std::fmt;

use novomodelo_io::LoadError;

use crate::fpha_fitting::FphaFittingError;

/// A hydro production-model failure; `Display` is the English text.
#[derive(Debug)]
pub enum ProductionModelReason {
    /// A `source: "computed"` hydro whose stage range or season leaves a study stage without an FPHA
    /// configuration.
    ComputedStageUncovered {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The uncovered study stage.
        stage: i32,
    },
    /// A `source: "computed"` hydro that lacks an input the fitting needs.
    ComputedPrerequisiteMissing {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The first missing input.
        missing: ComputedPrerequisite,
    },
    /// A hydro with `generation_model: "fpha"` that has no `hydro_production_models.json` entry.
    FphaWithoutConfigEntry {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
    },
    /// A precomputed-FPHA hydro with no hyperplane rows for a stage and no all-stage rows.
    NoHyperplaneRowsForStage {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The stage without rows.
        stage: i32,
    },
    /// A hydro and stage whose hyperplanes all have `gamma_q <= 0`.
    NoPositiveTurbinedCoefficient {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The stage whose planes are all flat in turbined flow.
        stage: i32,
    },
    /// A hyperplane row with `gamma_q < 0`.
    TurbinedCoefficientNegative {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The offending plane.
        plane: i32,
        /// The stage the row serves.
        stage: i32,
        /// The negative `gamma_q`.
        gamma_q: f64,
    },
    /// A hyperplane row whose `kappa` is outside `(0, 1]`.
    CorrectionFactorOutOfRange {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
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
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The error the downstream plant's forebay table raised.
        source: FphaFittingError,
    },
}

impl fmt::Display for ProductionModelReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ComputedStageUncovered {
                hydro_name,
                hydro_id,
                stage,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) has source: \"computed\" but no \
                 FphaColumnLayout covers stage {stage} in hydro_production_models.json"
            ),
            Self::ComputedPrerequisiteMissing {
                hydro_name,
                hydro_id,
                missing,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) has source: \"computed\" but is missing \
                 {missing}. Computed FPHA fitting requires tailrace, hydraulic_losses, \
                 efficiency, and geometry data."
            ),
            Self::FphaWithoutConfigEntry {
                hydro_name,
                hydro_id,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) has generation_model: \"fpha\" in \
                 hydros.json but no entry in hydro_production_models.json. Add an entry with \
                 source: \"precomputed\" to specify the hyperplane source."
            ),
            Self::NoHyperplaneRowsForStage {
                hydro_name,
                hydro_id,
                stage,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) is configured as FPHA but has no hyperplane \
                 rows in fpha_hyperplanes.parquet for stage {stage} (and no global all-stage \
                 rows)."
            ),
            Self::NoPositiveTurbinedCoefficient {
                hydro_name,
                hydro_id,
                stage,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) stage {stage}: no hyperplane has gamma_q > \
                 0, so generation would not depend on turbined flow"
            ),
            Self::TurbinedCoefficientNegative {
                hydro_name,
                hydro_id,
                plane,
                stage,
                gamma_q,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) plane {plane} stage {stage}: gamma_q must \
                 be >= 0 (more turbined flow must not decrease generation), got gamma_q = \
                 {gamma_q}"
            ),
            Self::CorrectionFactorOutOfRange {
                hydro_name,
                hydro_id,
                plane,
                stage,
                kappa,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) plane {plane} stage {stage}: kappa must be \
                 in (0, 1] (correction factor range), got kappa = {kappa}"
            ),
            Self::ProductivityOverride(source) => fmt::Display::fmt(source, f),
            Self::FphaFitting(source) => fmt::Display::fmt(source, f),
            Self::DownstreamForebayUnreadable {
                hydro_name,
                hydro_id,
                source,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) cannot read its downstream forebay: {source}"
            ),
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
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use std::path::PathBuf;

        use novomodelo_io::SchemaReason;
        use novomodelo_io::schema_reason::production::ProductionReason;

        let hydro_name = || "Furnas".to_owned();
        vec![
            (
                "ComputedStageUncovered",
                Self::ComputedStageUncovered {
                    hydro_name: hydro_name(),
                    hydro_id: 3,
                    stage: 5,
                },
            ),
            (
                "ComputedPrerequisiteMissing",
                Self::ComputedPrerequisiteMissing {
                    hydro_name: hydro_name(),
                    hydro_id: 3,
                    missing: ComputedPrerequisite::GeometryData,
                },
            ),
            (
                "FphaWithoutConfigEntry",
                Self::FphaWithoutConfigEntry {
                    hydro_name: hydro_name(),
                    hydro_id: 3,
                },
            ),
            (
                "NoHyperplaneRowsForStage",
                Self::NoHyperplaneRowsForStage {
                    hydro_name: hydro_name(),
                    hydro_id: 3,
                    stage: 5,
                },
            ),
            (
                "NoPositiveTurbinedCoefficient",
                Self::NoPositiveTurbinedCoefficient {
                    hydro_name: hydro_name(),
                    hydro_id: 3,
                    stage: 5,
                },
            ),
            (
                "TurbinedCoefficientNegative",
                Self::TurbinedCoefficientNegative {
                    hydro_name: hydro_name(),
                    hydro_id: 3,
                    plane: 2,
                    stage: 5,
                    gamma_q: -0.25,
                },
            ),
            (
                "CorrectionFactorOutOfRange",
                Self::CorrectionFactorOutOfRange {
                    hydro_name: hydro_name(),
                    hydro_id: 3,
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
                        FphaFittingError::NonPositiveAlpha { .. } => (
                            "FphaFitting::NonPositiveAlpha",
                            "DownstreamForebayUnreadable::NonPositiveAlpha",
                        ),
                        FphaFittingError::NoHyperplanesProduced { .. } => (
                            "FphaFitting::NoHyperplanesProduced",
                            "DownstreamForebayUnreadable::NoHyperplanesProduced",
                        ),
                        FphaFittingError::DegenerateProductionCloud { .. } => (
                            "FphaFitting::DegenerateProductionCloud",
                            "DownstreamForebayUnreadable::DegenerateProductionCloud",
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
                                hydro_name: hydro_name(),
                                hydro_id: 3,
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
        let expected: [(&str, &str); 34] = [
            (
                "ComputedStageUncovered",
                "hydro Furnas (id=3) has source: \"computed\" but no FphaColumnLayout \
                 covers stage 5 in hydro_production_models.json",
            ),
            (
                "ComputedPrerequisiteMissing",
                "hydro Furnas (id=3) has source: \"computed\" but is missing geometry data. \
                 Computed FPHA fitting requires tailrace, hydraulic_losses, \
                 efficiency, and geometry data.",
            ),
            (
                "FphaWithoutConfigEntry",
                "hydro Furnas (id=3) has generation_model: \"fpha\" in hydros.json \
                 but no entry in hydro_production_models.json. \
                 Add an entry with source: \"precomputed\" to specify the hyperplane source.",
            ),
            (
                "NoHyperplaneRowsForStage",
                "hydro Furnas (id=3) is configured as FPHA but has no hyperplane rows \
                 in fpha_hyperplanes.parquet for stage 5 (and no global all-stage rows).",
            ),
            (
                "NoPositiveTurbinedCoefficient",
                "hydro Furnas (id=3) stage 5: no hyperplane has gamma_q > 0, so generation \
                 would not depend on turbined flow",
            ),
            (
                "TurbinedCoefficientNegative",
                "hydro Furnas (id=3) plane 2 stage 5: gamma_q must be >= 0 (more turbined flow \
                 must not decrease generation), got gamma_q = -0.25",
            ),
            (
                "CorrectionFactorOutOfRange",
                "hydro Furnas (id=3) plane 2 stage 5: kappa must be in (0, 1] (correction \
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
                "hydro 'Furnas': VHA curve has 0 point(s); at least 1 is required (a single \
                 point defines a constant forebay)",
            ),
            (
                "DownstreamForebayUnreadable::InsufficientPoints",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': VHA \
                 curve has 0 point(s); at least 1 is required (a single point defines a constant \
                 forebay)",
            ),
            (
                "FphaFitting::NonMonotonicVolume",
                "hydro 'Furnas': volume is not strictly increasing at index 2: v[2]=90 is not \
                 greater than v[1]=100",
            ),
            (
                "DownstreamForebayUnreadable::NonMonotonicVolume",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': volume \
                 is not strictly increasing at index 2: v[2]=90 is not greater than v[1]=100",
            ),
            (
                "FphaFitting::NonMonotonicHeight",
                "hydro 'Furnas': height decreases at index 2: h[2]=399 < h[1]=400",
            ),
            (
                "DownstreamForebayUnreadable::NonMonotonicHeight",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': height \
                 decreases at index 2: h[2]=399 < h[1]=400",
            ),
            (
                "FphaFitting::EmptyFittingWindow",
                "hydro 'Furnas': fitting window is empty after resolution: v_min=100 >= \
                 v_max=50",
            ),
            (
                "DownstreamForebayUnreadable::EmptyFittingWindow",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': fitting \
                 window is empty after resolution: v_min=100 >= v_max=50",
            ),
            (
                "FphaFitting::UncoveredFittingWindow",
                "hydro 'Furnas': the fitting window [0, 200] hm³ is not covered by the \
                 hydro_geometry.parquet volume range [10, 150] hm³; extend the geometry to \
                 cover it",
            ),
            (
                "DownstreamForebayUnreadable::UncoveredFittingWindow",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': the \
                 fitting window [0, 200] hm³ is not covered by the hydro_geometry.parquet volume \
                 range [10, 150] hm³; extend the geometry to cover it",
            ),
            (
                "FphaFitting::InsufficientDiscretization",
                "hydro 'Furnas': discretization count for 'volume' is 1, which is below the \
                 minimum required",
            ),
            (
                "DownstreamForebayUnreadable::InsufficientDiscretization",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': \
                 discretization count for 'volume' is 1, which is below the minimum required",
            ),
            (
                "FphaFitting::NonPositiveAlpha",
                "hydro 'Furnas': least-squares alpha_FPHA -0.5 is not strictly positive; \
                 alpha_FPHA must be > 0",
            ),
            (
                "DownstreamForebayUnreadable::NonPositiveAlpha",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': \
                 least-squares alpha_FPHA -0.5 is not strictly positive; alpha_FPHA must be > 0",
            ),
            (
                "FphaFitting::NoHyperplanesProduced",
                "hydro 'Furnas': fitting pipeline produced zero valid hyperplanes; check that \
                 net head is positive over the fitting grid",
            ),
            (
                "DownstreamForebayUnreadable::NoHyperplanesProduced",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': fitting \
                 pipeline produced zero valid hyperplanes; check that net head is positive over \
                 the fitting grid",
            ),
            (
                "FphaFitting::DegenerateProductionCloud",
                "hydro 'Furnas': production cloud is degenerate (collinear or coplanar); a 3-D \
                 convex hull needs at least 4 affinely-independent points",
            ),
            (
                "DownstreamForebayUnreadable::DegenerateProductionCloud",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': \
                 production cloud is degenerate (collinear or coplanar); a 3-D convex hull needs \
                 at least 4 affinely-independent points",
            ),
            (
                "FphaFitting::InvalidCoefficient",
                "hydro 'Furnas': hyperplane 2 has an invalid coefficient: \
                 gamma_v=-1.000000e-2 must be >= 0 (more storage should increase production)",
            ),
            (
                "DownstreamForebayUnreadable::InvalidCoefficient",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': \
                 hyperplane 2 has an invalid coefficient: gamma_v=-1.000000e-2 must be >= 0 \
                 (more storage should increase production)",
            ),
            (
                "FphaFitting::TailraceGap",
                "hydro 'Furnas': tailrace segments leave a gap or overlap at the boundary: \
                 previous outflow_max=1000 does not meet next outflow_min=1200",
            ),
            (
                "DownstreamForebayUnreadable::TailraceGap",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': \
                 tailrace segments leave a gap or overlap at the boundary: previous \
                 outflow_max=1000 does not meet next outflow_min=1200",
            ),
            (
                "FphaFitting::TailraceDiscontinuity",
                "hydro 'Furnas': tailrace segments are discontinuous at q=800: left \
                 tailrace_level=100 != right tailrace_level=101.5",
            ),
            (
                "DownstreamForebayUnreadable::TailraceDiscontinuity",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': \
                 tailrace segments are discontinuous at q=800: left tailrace_level=100 != right \
                 tailrace_level=101.5",
            ),
            (
                "FphaFitting::TailraceFamilyKeyMissing",
                "hydro 'Furnas': tailrace table has 2 families but at least one carries no \
                 downstream reference level (downstream_reference_level_m); a keyless family is \
                 only valid for a single-family plant",
            ),
            (
                "DownstreamForebayUnreadable::TailraceFamilyKeyMissing",
                "hydro Furnas (id=3) cannot read its downstream forebay: hydro 'Furnas': \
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
