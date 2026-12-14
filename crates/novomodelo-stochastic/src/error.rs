//! Error types for the `novomodelo-stochastic` crate.

use std::fmt;

/// Errors that can occur during stochastic model construction or scenario generation.
#[derive(Debug, thiserror::Error)]
pub enum StochasticError {
    /// PAR model parameters did not pass validation (e.g., AR order exceeds
    /// available observations or coefficient matrix is ill-conditioned).
    #[error("invalid PAR parameters for hydro {hydro_id} at stage {stage_id}: {reason}")]
    InvalidParParameters {
        /// Identifier of the hydro plant.
        hydro_id: i32,
        /// Stage index where validation failed.
        stage_id: i32,
        /// Why the parameters are invalid.
        reason: InvalidParParametersReason,
    },

    /// Correlation profile specification is invalid (e.g., entries outside [-1.0, 1.0]).
    #[error("invalid correlation profile '{profile_name}': {reason}")]
    InvalidCorrelation {
        /// Name of the correlation profile.
        profile_name: String,
        /// Why the profile is invalid.
        reason: InvalidCorrelationReason,
    },

    /// Required input data is missing or insufficient.
    #[error("insufficient data: {context}")]
    InsufficientData {
        /// Description of missing data.
        context: InsufficientDataReason,
    },

    /// Noise method requested for a given stage is not supported.
    #[error("unsupported noise method '{method}' at stage {stage_id}: {reason}")]
    UnsupportedNoiseMethod {
        /// Name of the noise method.
        method: String,
        /// Stage ID where method was requested.
        stage_id: i32,
        /// Why the method is unsupported.
        reason: UnsupportedNoiseMethodReason,
    },

    /// Noise dimension exceeds maximum supported by the method (e.g., Sobol limits).
    #[error("noise dimension {dim} exceeds maximum supported dimension {max_dim} for {method}")]
    DimensionExceedsCapacity {
        /// Requested noise dimension.
        dim: usize,
        /// Maximum supported dimension.
        max_dim: usize,
        /// Name of the noise method.
        method: String,
    },

    /// Required scenario source is absent for the requested sampling scheme.
    #[error("missing scenario source for scheme '{scheme}': {reason}")]
    MissingScenarioSource {
        /// Name of the sampling scheme.
        scheme: String,
        /// Error description.
        reason: String,
    },
}

/// Why PAR parameters are invalid; `Display` is the English text.
#[derive(Debug)]
pub enum InvalidParParametersReason {
    /// A parameter-validation failure a study author can fix.
    Validation(ParValidationReason),
    /// An internal invariant failure whose English text is kept in every locale.
    Internal(String),
}

/// A PAR parameter-validation failure.
#[derive(Debug)]
pub enum ParValidationReason {
    /// A model with a nonzero AR order and a zero standard deviation.
    ZeroStdWithArOrder {
        /// The model's AR order.
        ar_order: usize,
    },
}

/// Why a correlation profile is invalid; `Display` is the English text.
#[derive(Debug)]
pub enum InvalidCorrelationReason {
    /// A profile-resolution failure a study author can fix.
    Resolve(CorrelationResolveReason),
    /// An internal invariant failure whose English text is kept in every locale.
    Internal(String),
}

/// A correlation-profile resolution failure.
#[derive(Debug)]
pub enum CorrelationResolveReason {
    /// Several profiles exist and none is named `default`.
    AmbiguousDefaultProfile {
        /// The number of profiles in the model.
        profile_count: usize,
    },
    /// An entity listed in more than one group of a profile.
    EntityInSeveralGroups {
        /// The entity's id.
        entity_id: i32,
        /// The profile whose groups overlap.
        profile_name: String,
    },
    /// A group that lists no entities.
    GroupWithoutEntities {
        /// The group's name.
        group_name: String,
    },
}

impl fmt::Display for InvalidParParametersReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(reason) => fmt::Display::fmt(reason, f),
            Self::Internal(text) => f.write_str(text),
        }
    }
}

impl fmt::Display for ParValidationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroStdWithArOrder { ar_order } => write!(
                f,
                "zero standard deviation with ar_order={ar_order}: \
                 AR model requires nonzero variance to normalize coefficients"
            ),
        }
    }
}

impl std::error::Error for InvalidParParametersReason {}

impl std::error::Error for ParValidationReason {}

impl fmt::Display for InvalidCorrelationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resolve(reason) => fmt::Display::fmt(reason, f),
            Self::Internal(text) => f.write_str(text),
        }
    }
}

impl fmt::Display for CorrelationResolveReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AmbiguousDefaultProfile { profile_count } => write!(
                f,
                "no 'default' profile found and {profile_count} profiles exist; \
                 add a profile named 'default' or reduce to a single profile"
            ),
            Self::EntityInSeveralGroups {
                entity_id,
                profile_name,
            } => write!(
                f,
                "entity ID {entity_id} appears in more than one correlation group \
                 within profile '{profile_name}'; groups must be disjoint"
            ),
            Self::GroupWithoutEntities { group_name } => {
                write!(f, "correlation group '{group_name}' has no entities")
            }
        }
    }
}

impl std::error::Error for InvalidCorrelationReason {}

impl std::error::Error for CorrelationResolveReason {}

#[cfg(any(test, feature = "test-support"))]
impl InvalidParParametersReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        std::iter::once((
            "Internal",
            Self::Internal("internal invariant violated".to_owned()),
        ))
        .chain(
            ParValidationReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Validation(reason))),
        )
        .collect()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ParValidationReason {
    /// One reason per variant, named `Validation::<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "Validation::ZeroStdWithArOrder",
            Self::ZeroStdWithArOrder { ar_order: 2 },
        )]
    }
}

#[cfg(any(test, feature = "test-support"))]
impl InvalidCorrelationReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        std::iter::once((
            "Internal",
            Self::Internal("internal invariant violated".to_owned()),
        ))
        .chain(
            CorrelationResolveReason::samples()
                .into_iter()
                .map(|(_, reason)| {
                    let name = match reason {
                        CorrelationResolveReason::AmbiguousDefaultProfile { .. } => {
                            "Resolve::AmbiguousDefaultProfile"
                        }
                        CorrelationResolveReason::EntityInSeveralGroups { .. } => {
                            "Resolve::EntityInSeveralGroups"
                        }
                        CorrelationResolveReason::GroupWithoutEntities { .. } => {
                            "Resolve::GroupWithoutEntities"
                        }
                    };
                    (name, Self::Resolve(reason))
                }),
        )
        .collect()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl CorrelationResolveReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "AmbiguousDefaultProfile",
                Self::AmbiguousDefaultProfile { profile_count: 3 },
            ),
            (
                "EntityInSeveralGroups",
                Self::EntityInSeveralGroups {
                    entity_id: 7,
                    profile_name: "dry".to_owned(),
                },
            ),
            (
                "GroupWithoutEntities",
                Self::GroupWithoutEntities {
                    group_name: "south".to_owned(),
                },
            ),
        ]
    }
}

/// Why the input data cannot support the requested stochastic model; `Display` is the English text.
#[derive(Debug)]
pub enum InsufficientDataReason {
    /// A historical scenario library defect.
    HistoricalLibrary(HistoricalLibraryReason),
    /// An external scenario library defect.
    ExternalLibrary(ExternalLibraryReason),
    /// An observation date no season covers.
    SeasonAggregation(SeasonAggregationReason),
    /// Too few observations to estimate a model parameter.
    Estimation(EstimationReason),
    /// An opening-tree generation refusal.
    OpeningTree(OpeningTreeDataReason),
    /// An internal invariant failure whose English text is kept in every locale.
    Internal(String),
}

/// A historical scenario library defect.
#[derive(Debug)]
pub enum HistoricalLibraryReason {
    /// A study stage without a `season_id`.
    StageWithoutSeason {
        /// The stage's id.
        stage_id: i32,
        /// The stage's index.
        stage_index: usize,
    },
    /// No starting year has a complete historical window.
    NoCompleteWindow,
    /// A non-finite standardized innovation in the library.
    NonFiniteEta {
        /// The offending value.
        value: f64,
        /// The window's starting year.
        year: i32,
        /// The stage's id.
        stage_id: i32,
        /// The hydro's id.
        hydro_id: i32,
    },
}

/// An external scenario library defect.
#[derive(Debug)]
pub enum ExternalLibraryReason {
    /// An entity with no rows in the external file.
    EntityWithoutRows {
        /// The library's entity class, printed verbatim.
        class: String,
        /// The entity's id.
        entity_id: i32,
    },
    /// A study stage with no rows.
    StageWithoutRows {
        /// The library's entity class, printed verbatim.
        class: String,
        /// The stage's index.
        stage_index: usize,
    },
    /// A stage whose row count is not a whole number of scenarios.
    StageRowsNotMultipleOfEntities {
        /// The library's entity class, printed verbatim.
        class: String,
        /// The stage's row count.
        row_count: usize,
        /// The stage's index.
        stage_index: usize,
        /// The number of entities in the library.
        entity_count: usize,
    },
    /// A non-finite standardized innovation in the library.
    NonFiniteEta {
        /// The library's entity class, printed verbatim.
        class: String,
        /// The stage's index.
        stage_index: usize,
        /// The scenario's index.
        scenario: usize,
        /// The entity's index within the stage.
        entity_index: usize,
        /// The offending value.
        value: f64,
    },
}

/// A season-aggregation defect.
#[derive(Debug)]
pub enum SeasonAggregationReason {
    /// An observation date inside no stage range or season definition.
    DateWithoutSeason {
        /// The observation's date.
        date: chrono::NaiveDate,
        /// The observation's entity id.
        entity_id: i32,
    },
}

/// A parameter-estimation defect.
#[derive(Debug)]
pub enum EstimationReason {
    /// A season with too few observations for a standard deviation.
    TooFewSeasonObservations {
        /// The entity's id.
        entity_id: i32,
        /// The id of the stage the season maps to.
        stage_id: i32,
        /// The season's observation count.
        observation_count: usize,
    },
    /// An entity with too few observations for one rolling 12-month average.
    TooFewObservationsForAnnualAverage {
        /// The entity's id.
        entity_id: i32,
        /// The entity's observation count.
        observation_count: usize,
    },
    /// No seasonal statistics to estimate a correlation from.
    NoSeasonalStatsForCorrelation,
}

/// An opening-tree generation refusal for a data reason.
#[derive(Debug)]
pub enum OpeningTreeDataReason {
    /// A noise-group stage with more openings than the first stage of its group.
    GroupStageExceedsFirstStageOpenings {
        /// The oversized stage's id.
        stage_id: i32,
        /// The oversized stage's opening count.
        openings: usize,
        /// The id of the first stage of the noise group.
        first_stage_id: i32,
        /// The first stage's opening count.
        first_stage_openings: usize,
    },
}

/// Why a noise method is unsupported; `Display` is the English text.
#[derive(Debug)]
pub enum UnsupportedNoiseMethodReason {
    /// A method the opening-tree generator does not support.
    OpeningTree(OpeningTreeMethodReason),
    /// An internal invariant failure whose English text is kept in every locale.
    Internal(String),
}

/// A noise method the opening-tree generator does not support.
#[derive(Debug)]
pub enum OpeningTreeMethodReason {
    /// Selective sampling cannot be generated; a pre-built tree is required.
    SelectiveNotGenerated,
}

impl fmt::Display for InsufficientDataReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HistoricalLibrary(reason) => fmt::Display::fmt(reason, f),
            Self::ExternalLibrary(reason) => fmt::Display::fmt(reason, f),
            Self::SeasonAggregation(reason) => fmt::Display::fmt(reason, f),
            Self::Estimation(reason) => fmt::Display::fmt(reason, f),
            Self::OpeningTree(reason) => fmt::Display::fmt(reason, f),
            Self::Internal(text) => f.write_str(text),
        }
    }
}

impl fmt::Display for HistoricalLibraryReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StageWithoutSeason {
                stage_id,
                stage_index,
            } => write!(
                f,
                "V2.1: stage {stage_id} (index {stage_index}) has season_id: None; \
                 all study stages must have a season_id assigned"
            ),
            Self::NoCompleteWindow => f.write_str(
                "no valid historical windows found: ensure that inflow history covers \
                 the required seasons for at least one starting year",
            ),
            Self::NonFiniteEta {
                value,
                year,
                stage_id,
                hydro_id,
            } => write!(
                f,
                "V2.3: historical library contains non-finite eta {value} at window \
                 year {year}, stage id {stage_id}, hydro id {hydro_id}"
            ),
        }
    }
}

impl fmt::Display for ExternalLibraryReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EntityWithoutRows { class, entity_id } => write!(
                f,
                "V3.2: external {class} library missing data for {class} {entity_id}; \
                 entity has zero rows in the external file"
            ),
            Self::StageWithoutRows { class, stage_index } => write!(
                f,
                "V3.3: external {class} library has no rows for stage {stage_index}; \
                 every study stage must have at least one row"
            ),
            Self::StageRowsNotMultipleOfEntities {
                class,
                row_count,
                stage_index,
                entity_count,
            } => write!(
                f,
                "V3.4: external {class} library has {row_count} rows for stage \
                 {stage_index} which is not exactly divisible by {entity_count} \
                 entities; each stage must have a whole number of scenarios"
            ),
            Self::NonFiniteEta {
                class,
                stage_index,
                scenario,
                entity_index,
                value,
            } => write!(
                f,
                "V3.7: external {class} library contains non-finite eta at \
                 stage {stage_index}, scenario {scenario}, entity {entity_index} \
                 (value = {value})"
            ),
        }
    }
}

impl fmt::Display for SeasonAggregationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DateWithoutSeason { date, entity_id } => write!(
                f,
                "observation date {date} for entity {entity_id} \
                 does not match any stage date range or season definition"
            ),
        }
    }
}

impl fmt::Display for EstimationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewSeasonObservations {
                entity_id,
                stage_id,
                observation_count,
            } => write!(
                f,
                "entity {entity_id} season mapped to stage {stage_id} \
                 has {observation_count} observation(s); need at least 2 for std estimation"
            ),
            Self::TooFewObservationsForAnnualAverage {
                entity_id,
                observation_count,
            } => write!(
                f,
                "entity {entity_id} has {observation_count} observation(s); \
                 at least 13 are required to form one rolling 12-month average"
            ),
            Self::NoSeasonalStatsForCorrelation => f.write_str(
                "seasonal_stats is empty but hydro_ids is non-empty; \
                 cannot estimate correlation without seasonal statistics",
            ),
        }
    }
}

impl fmt::Display for OpeningTreeDataReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GroupStageExceedsFirstStageOpenings {
                stage_id,
                openings,
                first_stage_id,
                first_stage_openings,
            } => write!(
                f,
                "stage {stage_id} has {openings} openings but shares a noise group with \
                 stage {first_stage_id}, which has {first_stage_openings}; a stage cannot \
                 have more openings than the first stage of its noise group: lower \
                 num_openings of stage {stage_id} in stages.json to {first_stage_openings}"
            ),
        }
    }
}

impl fmt::Display for UnsupportedNoiseMethodReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpeningTree(reason) => fmt::Display::fmt(reason, f),
            Self::Internal(text) => f.write_str(text),
        }
    }
}

impl fmt::Display for OpeningTreeMethodReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SelectiveNotGenerated => f.write_str(
                "selective/representative sampling is not supported by the opening tree \
                 generator; provide a pre-built tree instead",
            ),
        }
    }
}

impl std::error::Error for InsufficientDataReason {}

impl std::error::Error for HistoricalLibraryReason {}

impl std::error::Error for ExternalLibraryReason {}

impl std::error::Error for SeasonAggregationReason {}

impl std::error::Error for EstimationReason {}

impl std::error::Error for OpeningTreeDataReason {}

impl std::error::Error for UnsupportedNoiseMethodReason {}

impl std::error::Error for OpeningTreeMethodReason {}

impl From<InsufficientDataReason> for StochasticError {
    fn from(reason: InsufficientDataReason) -> Self {
        Self::InsufficientData { context: reason }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl InsufficientDataReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        std::iter::once((
            "Internal",
            Self::Internal("internal invariant violated".to_owned()),
        ))
        .chain(
            HistoricalLibraryReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::HistoricalLibrary(reason))),
        )
        .chain(
            ExternalLibraryReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::ExternalLibrary(reason))),
        )
        .chain(
            SeasonAggregationReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::SeasonAggregation(reason))),
        )
        .chain(
            EstimationReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Estimation(reason))),
        )
        .chain(
            OpeningTreeDataReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::OpeningTree(reason))),
        )
        .collect()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl HistoricalLibraryReason {
    /// One reason per variant, named `HistoricalLibrary::<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "HistoricalLibrary::StageWithoutSeason",
                Self::StageWithoutSeason {
                    stage_id: 4,
                    stage_index: 3,
                },
            ),
            (
                "HistoricalLibrary::NoCompleteWindow",
                Self::NoCompleteWindow,
            ),
            (
                "HistoricalLibrary::NonFiniteEta",
                Self::NonFiniteEta {
                    value: f64::NAN,
                    year: 1999,
                    stage_id: 5,
                    hydro_id: 12,
                },
            ),
        ]
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ExternalLibraryReason {
    /// One reason per variant, named `ExternalLibrary::<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "ExternalLibrary::EntityWithoutRows",
                Self::EntityWithoutRows {
                    class: "inflow".to_owned(),
                    entity_id: 9,
                },
            ),
            (
                "ExternalLibrary::StageWithoutRows",
                Self::StageWithoutRows {
                    class: "load".to_owned(),
                    stage_index: 2,
                },
            ),
            (
                "ExternalLibrary::StageRowsNotMultipleOfEntities",
                Self::StageRowsNotMultipleOfEntities {
                    class: "ncs".to_owned(),
                    row_count: 7,
                    stage_index: 1,
                    entity_count: 3,
                },
            ),
            (
                "ExternalLibrary::NonFiniteEta",
                Self::NonFiniteEta {
                    class: "inflow".to_owned(),
                    stage_index: 2,
                    scenario: 5,
                    entity_index: 1,
                    value: f64::NEG_INFINITY,
                },
            ),
        ]
    }
}

#[cfg(any(test, feature = "test-support"))]
impl SeasonAggregationReason {
    /// One reason per variant, named `SeasonAggregation::<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "SeasonAggregation::DateWithoutSeason",
            Self::DateWithoutSeason {
                date: chrono::NaiveDate::default(),
                entity_id: 6,
            },
        )]
    }
}

#[cfg(any(test, feature = "test-support"))]
impl EstimationReason {
    /// One reason per variant, named `Estimation::<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "Estimation::TooFewSeasonObservations",
                Self::TooFewSeasonObservations {
                    entity_id: 8,
                    stage_id: 3,
                    observation_count: 1,
                },
            ),
            (
                "Estimation::TooFewObservationsForAnnualAverage",
                Self::TooFewObservationsForAnnualAverage {
                    entity_id: 4,
                    observation_count: 12,
                },
            ),
            (
                "Estimation::NoSeasonalStatsForCorrelation",
                Self::NoSeasonalStatsForCorrelation,
            ),
        ]
    }
}

#[cfg(any(test, feature = "test-support"))]
impl OpeningTreeDataReason {
    /// One reason per variant, named `OpeningTree::<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "OpeningTree::GroupStageExceedsFirstStageOpenings",
            Self::GroupStageExceedsFirstStageOpenings {
                stage_id: 3,
                openings: 9,
                first_stage_id: 1,
                first_stage_openings: 5,
            },
        )]
    }
}

#[cfg(any(test, feature = "test-support"))]
impl UnsupportedNoiseMethodReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        std::iter::once((
            "Internal",
            Self::Internal("internal invariant violated".to_owned()),
        ))
        .chain(
            OpeningTreeMethodReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::OpeningTree(reason))),
        )
        .collect()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl OpeningTreeMethodReason {
    /// One reason per variant, named `OpeningTree::<Variant>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "OpeningTree::SelectiveNotGenerated",
            Self::SelectiveNotGenerated,
        )]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        HistoricalLibraryReason, InsufficientDataReason, InvalidCorrelationReason,
        InvalidParParametersReason, StochasticError, UnsupportedNoiseMethodReason,
    };

    fn variant_names(source: &str, enum_name: &str) -> Vec<String> {
        let header = format!("pub enum {enum_name} {{");
        source
            .lines()
            .skip_while(|line| *line != header)
            .skip(1)
            .take_while(|line| *line != "}")
            .filter_map(|line| {
                let name = line.strip_prefix("    ")?;
                name.starts_with(|c: char| c.is_ascii_uppercase()).then(|| {
                    name.chars()
                        .take_while(char::is_ascii_alphanumeric)
                        .collect()
                })
            })
            .collect()
    }

    #[test]
    fn invalid_correlation_reason_display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 4] = [
            ("Internal", "internal invariant violated"),
            (
                "Resolve::AmbiguousDefaultProfile",
                "no 'default' profile found and 3 profiles exist; add a profile named \
                 'default' or reduce to a single profile",
            ),
            (
                "Resolve::EntityInSeveralGroups",
                "entity ID 7 appears in more than one correlation group within profile \
                 'dry'; groups must be disjoint",
            ),
            (
                "Resolve::GroupWithoutEntities",
                "correlation group 'south' has no entities",
            ),
        ];
        let samples = InvalidCorrelationReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    fn assert_declared_match_sampled(source: &str, enum_name: &str, sampled: &BTreeSet<&str>) {
        let declared = variant_names(source, enum_name);
        assert_eq!(
            &declared.iter().map(String::as_str).collect::<BTreeSet<_>>(),
            sampled,
            "`{enum_name}` variants and samples differ"
        );
    }

    fn sampled_leaves<'a, T>(samples: &'a [(&'static str, T)], family: &str) -> BTreeSet<&'a str> {
        samples
            .iter()
            .filter_map(|(name, _)| name.strip_prefix(family)?.strip_prefix("::"))
            .collect()
    }

    fn sampled_outer<'a, T>(samples: &'a [(&'static str, T)]) -> BTreeSet<&'a str> {
        samples
            .iter()
            .map(|(name, _)| name.split_once("::").map_or(*name, |(variant, _)| variant))
            .collect()
    }

    #[test]
    fn every_invalid_correlation_reason_variant_has_a_sample() {
        let source = include_str!("error.rs");
        let samples = InvalidCorrelationReason::samples();
        assert_declared_match_sampled(source, "InvalidCorrelationReason", &sampled_outer(&samples));
        assert_declared_match_sampled(
            source,
            "CorrelationResolveReason",
            &sampled_leaves(&samples, "Resolve"),
        );
    }

    #[test]
    fn insufficient_data_reason_display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 13] = [
            ("Internal", "internal invariant violated"),
            (
                "HistoricalLibrary::StageWithoutSeason",
                "V2.1: stage 4 (index 3) has season_id: None; all study stages must have a \
                 season_id assigned",
            ),
            (
                "HistoricalLibrary::NoCompleteWindow",
                "no valid historical windows found: ensure that inflow history covers the \
                 required seasons for at least one starting year",
            ),
            (
                "HistoricalLibrary::NonFiniteEta",
                "V2.3: historical library contains non-finite eta NaN at window year 1999, \
                 stage id 5, hydro id 12",
            ),
            (
                "ExternalLibrary::EntityWithoutRows",
                "V3.2: external inflow library missing data for inflow 9; entity has zero \
                 rows in the external file",
            ),
            (
                "ExternalLibrary::StageWithoutRows",
                "V3.3: external load library has no rows for stage 2; every study stage must \
                 have at least one row",
            ),
            (
                "ExternalLibrary::StageRowsNotMultipleOfEntities",
                "V3.4: external ncs library has 7 rows for stage 1 which is not exactly \
                 divisible by 3 entities; each stage must have a whole number of scenarios",
            ),
            (
                "ExternalLibrary::NonFiniteEta",
                "V3.7: external inflow library contains non-finite eta at stage 2, scenario 5, \
                 entity 1 (value = -inf)",
            ),
            (
                "SeasonAggregation::DateWithoutSeason",
                "observation date 1970-01-01 for entity 6 does not match any stage date range \
                 or season definition",
            ),
            (
                "Estimation::TooFewSeasonObservations",
                "entity 8 season mapped to stage 3 has 1 observation(s); need at least 2 for \
                 std estimation",
            ),
            (
                "Estimation::TooFewObservationsForAnnualAverage",
                "entity 4 has 12 observation(s); at least 13 are required to form one rolling \
                 12-month average",
            ),
            (
                "Estimation::NoSeasonalStatsForCorrelation",
                "seasonal_stats is empty but hydro_ids is non-empty; cannot estimate \
                 correlation without seasonal statistics",
            ),
            (
                "OpeningTree::GroupStageExceedsFirstStageOpenings",
                "stage 3 has 9 openings but shares a noise group with stage 1, which has 5; a \
                 stage cannot have more openings than the first stage of its noise group: \
                 lower num_openings of stage 3 in stages.json to 5",
            ),
        ];
        let samples = InsufficientDataReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    #[test]
    fn every_insufficient_data_reason_variant_has_a_sample() {
        let source = include_str!("error.rs");
        let samples = InsufficientDataReason::samples();
        assert_declared_match_sampled(source, "InsufficientDataReason", &sampled_outer(&samples));
        assert_declared_match_sampled(
            source,
            "HistoricalLibraryReason",
            &sampled_leaves(&samples, "HistoricalLibrary"),
        );
        assert_declared_match_sampled(
            source,
            "ExternalLibraryReason",
            &sampled_leaves(&samples, "ExternalLibrary"),
        );
        assert_declared_match_sampled(
            source,
            "SeasonAggregationReason",
            &sampled_leaves(&samples, "SeasonAggregation"),
        );
        assert_declared_match_sampled(
            source,
            "EstimationReason",
            &sampled_leaves(&samples, "Estimation"),
        );
        assert_declared_match_sampled(
            source,
            "OpeningTreeDataReason",
            &sampled_leaves(&samples, "OpeningTree"),
        );
    }

    #[test]
    fn unsupported_noise_method_reason_display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 2] = [
            ("Internal", "internal invariant violated"),
            (
                "OpeningTree::SelectiveNotGenerated",
                "selective/representative sampling is not supported by the opening tree \
                 generator; provide a pre-built tree instead",
            ),
        ];
        let samples = UnsupportedNoiseMethodReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    #[test]
    fn every_unsupported_noise_method_reason_variant_has_a_sample() {
        let source = include_str!("error.rs");
        let samples = UnsupportedNoiseMethodReason::samples();
        assert_declared_match_sampled(
            source,
            "UnsupportedNoiseMethodReason",
            &sampled_outer(&samples),
        );
        assert_declared_match_sampled(
            source,
            "OpeningTreeMethodReason",
            &sampled_leaves(&samples, "OpeningTree"),
        );
    }

    #[test]
    fn invalid_par_parameters_reason_display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 2] = [
            ("Internal", "internal invariant violated"),
            (
                "Validation::ZeroStdWithArOrder",
                "zero standard deviation with ar_order=2: AR model requires nonzero variance \
                 to normalize coefficients",
            ),
        ];
        let samples = InvalidParParametersReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    #[test]
    fn every_invalid_par_parameters_reason_variant_has_a_sample() {
        let source = include_str!("error.rs");
        let samples = InvalidParParametersReason::samples();
        assert_declared_match_sampled(
            source,
            "InvalidParParametersReason",
            &sampled_outer(&samples),
        );
        assert_declared_match_sampled(
            source,
            "ParValidationReason",
            &sampled_leaves(&samples, "Validation"),
        );
    }

    fn assert_std_error<E: std::error::Error + Send + Sync + 'static>(_: &E) {}

    fn assert_all_variants_debug(err: &StochasticError) {
        match err {
            StochasticError::InvalidParParameters { .. }
            | StochasticError::InvalidCorrelation { .. }
            | StochasticError::InsufficientData { .. }
            | StochasticError::UnsupportedNoiseMethod { .. }
            | StochasticError::DimensionExceedsCapacity { .. }
            | StochasticError::MissingScenarioSource { .. } => {}
        }
        let _ = format!("{err:?}");
    }

    #[test]
    fn test_invalid_par_parameters_implements_std_error() {
        let err = StochasticError::InvalidParParameters {
            hydro_id: 1,
            stage_id: 12,
            reason: InvalidParParametersReason::Internal("coefficient matrix is singular".into()),
        };
        assert_std_error(&err);
        let display = format!("{err}");
        assert!(display.contains('1'));
        assert!(display.contains("12"));
        assert!(display.contains("singular"));
    }

    #[test]
    fn test_invalid_correlation_implements_std_error() {
        let err = StochasticError::InvalidCorrelation {
            profile_name: "se_ne_correlation".into(),
            reason: InvalidCorrelationReason::Internal(
                "off-diagonal entry 1.5 is outside [-1.0, 1.0]".into(),
            ),
        };
        assert_std_error(&err);
        let display = format!("{err}");
        assert!(display.contains("se_ne_correlation"));
        assert!(display.contains("1.5"));
    }

    #[test]
    fn test_insufficient_data_implements_std_error() {
        let err = StochasticError::InsufficientData {
            context: InsufficientDataReason::Internal(
                "hydro 42 has 3 historical observations but PAR order is 4".to_owned(),
            ),
        };
        assert_std_error(&err);
        let display = format!("{err}");
        assert!(display.contains("42"));
        assert!(display.contains("PAR order is 4"));
    }

    #[test]
    fn insufficient_data_carries_the_typed_reason() {
        let err = StochasticError::from(InsufficientDataReason::HistoricalLibrary(
            HistoricalLibraryReason::NoCompleteWindow,
        ));
        assert!(matches!(
            err,
            StochasticError::InsufficientData {
                context: InsufficientDataReason::HistoricalLibrary(
                    HistoricalLibraryReason::NoCompleteWindow
                )
            }
        ));
        assert_eq!(
            err.to_string(),
            "insufficient data: no valid historical windows found: ensure that inflow history \
             covers the required seasons for at least one starting year"
        );
    }

    #[test]
    fn test_all_variants_debug() {
        let variants = [
            StochasticError::InvalidParParameters {
                hydro_id: 0,
                stage_id: 0,
                reason: InvalidParParametersReason::Internal(String::new()),
            },
            StochasticError::InvalidCorrelation {
                profile_name: String::new(),
                reason: InvalidCorrelationReason::Internal(String::new()),
            },
            StochasticError::InsufficientData {
                context: InsufficientDataReason::Internal(String::new()),
            },
            StochasticError::UnsupportedNoiseMethod {
                method: String::new(),
                stage_id: 0,
                reason: UnsupportedNoiseMethodReason::Internal(String::new()),
            },
            StochasticError::DimensionExceedsCapacity {
                dim: 0,
                max_dim: 0,
                method: String::new(),
            },
            StochasticError::MissingScenarioSource {
                scheme: String::new(),
                reason: String::new(),
            },
        ];
        for v in &variants {
            assert_all_variants_debug(v);
        }
    }

    #[test]
    fn test_unsupported_noise_method_display() {
        let err = StochasticError::UnsupportedNoiseMethod {
            method: "selective".into(),
            stage_id: 5,
            reason: UnsupportedNoiseMethodReason::Internal("not implemented".into()),
        };
        let display = format!("{err}");
        assert!(display.contains("selective"));
        assert!(display.contains('5'));
        assert!(display.contains("not implemented"));
    }

    #[test]
    fn test_dimension_exceeds_capacity_display() {
        let err = StochasticError::DimensionExceedsCapacity {
            dim: 25000,
            max_dim: 21201,
            method: "sobol".into(),
        };
        let display = format!("{err}");
        assert!(display.contains("25000"));
        assert!(display.contains("21201"));
        assert!(display.contains("sobol"));
    }

    #[test]
    fn test_missing_scenario_source_display() {
        let err = StochasticError::MissingScenarioSource {
            scheme: "external".into(),
            reason: "no library loaded".into(),
        };
        let display = format!("{err}");
        assert!(display.contains("external"));
        assert!(display.contains("no library loaded"));
    }
}
