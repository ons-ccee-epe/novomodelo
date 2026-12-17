//! Reasons study setup refuses an inadmissible `config.json` and `stages.json` combination.

use std::fmt;

use novomodelo_core::EntityLabel;
#[cfg(any(test, feature = "test-support"))]
use novomodelo_io::AvailabilityError;
use novomodelo_io::config::InflowResidualDistribution;
use novomodelo_stochastic::EntityClass;

use crate::energy_conversion::EnergyConversionError;
use crate::policy::ResolvedGenericCoefficientsError;
use crate::resolved_parameters::ResolvedParametersError;
use crate::risk_measure::RiskMeasure;
use crate::setup::node_graph::{NodeId, StageIdx};
use crate::solve::solver_phase::Phase;

/// A study-setup admissibility failure; `Display` is the English text.
#[derive(Debug)]
pub enum SetupReason {
    /// A system whose stage list holds no study stage.
    NoStudyStages,
    /// A dynamic cut-selection `violation_tolerance` below a phase's solver feasibility tolerance.
    ViolationToleranceBelowSolverTolerance {
        /// The configured `violation_tolerance`.
        value: f64,
        /// The solver phase whose tolerance is the floor.
        phase: Phase,
        /// The primal feasibility tolerance of that phase's solver profile.
        tolerance: f64,
    },
    /// An anticipated thermal whose `LeadTime` makes one decision stage anchor several delivery
    /// stages.
    AnticipatedLeadTimeFanOut {
        /// The fanning thermal.
        thermal: EntityLabel,
    },
    /// An external scenario library whose entity count differs from the noise block width.
    ExternalLibraryWidthMismatch {
        /// The sampling class of the library.
        class: String,
        /// The library's entity count.
        n_entities: usize,
        /// The width of the class block in the noise entity order.
        block_width: usize,
    },
    /// A `gap` stopping rule under sampled forwards and a non-expectation stage risk measure.
    GapUnderRiskAversion {
        /// The offending stage index.
        stage: usize,
        /// The stage's effective risk measure.
        measure: RiskMeasure,
    },
    /// A `gap` stopping rule under enumerated forwards whose stage risk measures differ.
    GapUnderNonuniformRisk {
        /// The first stage whose measure differs from stage 0.
        stage: usize,
        /// That stage's risk measure.
        measure: RiskMeasure,
        /// The risk measure of stage 0.
        stage0_measure: RiskMeasure,
    },
    /// A `gap` stopping rule under sampled forward selection.
    GapUnderSampledSelection,
    /// Dynamic cut selection paired with enumerated forward traversal.
    DynamicCutSelectionUnderEnumerated,
    /// An active-cut budget paired with dynamic cut selection.
    BudgetUnderDynamicCutSelection,
    /// An active-cut budget paired with enumerated forward traversal.
    BudgetUnderEnumerated,
    /// An enumerated path count above the `u32` the engine addresses.
    EnumeratedCountExceedsU32 {
        /// The enumerated axis.
        axis: EnumeratedAxis,
        /// The path count derived from the policy graph.
        derived: u64,
    },
    /// A `replay` simulation selection with no historical or external scenario scheme in any class.
    ReplayWithoutLibrary,
    /// A `replay` simulation selection over libraries of different sizes.
    ReplayLibrarySizesDiffer {
        /// The class label and library size of every class that has a library.
        sizes: Vec<(ReplayLibrary, usize)>,
    },
    /// A `replay` library size above the `u32` the engine addresses.
    ReplayCountExceedsU32 {
        /// The common library size.
        count: usize,
    },
    /// A node pinning a `scenario_id` under sampled forward selection.
    ScenarioIdUnderSampledSelection {
        /// The offending node.
        node: NodeId,
        /// The stage of that node.
        stage: StageIdx,
    },
    /// A `lognormal_3p` residual distribution combined with inputs it cannot serve.
    LognormalUnsupportedCombinations {
        /// The configured residual distribution.
        distribution: InflowResidualDistribution,
        /// Every conflicting input, in a fixed order.
        conflicts: Vec<LognormalConflict>,
    },
    /// A non-empty in-sample class alongside an external-column node.
    InSampleClassUnderExternalNodes {
        /// The external-column node.
        node: NodeId,
        /// The stage of that node.
        stage: StageIdx,
        /// The in-sample class.
        class: EntityClass,
        /// The class's entity count.
        count: usize,
    },
    /// A node carrying more than one opening under enumerated selection.
    WithinNodeOpeningsUnderEnumeration {
        /// The offending node.
        node: NodeId,
        /// The stage of that node.
        stage: StageIdx,
        /// The node's opening count.
        openings: usize,
    },
    /// A node reached from two or more predecessors under enumerated selection.
    RecombiningGraphUnderEnumeration {
        /// The offending node.
        node: NodeId,
        /// The stage of that node.
        stage: StageIdx,
        /// The node's predecessor count.
        predecessors: usize,
    },
    /// The hydro geometry or cascade inputs the energy-conversion setup step refuses.
    EnergyConversion(EnergyConversionError),
    /// The scalar parameters and expressions the resolved-parameters setup step refuses.
    ResolvedParameters(ResolvedParametersError),
    /// The generic-constraint terms, bounds and capacities the generic-coefficients setup step
    /// refuses.
    GenericCoefficients(ResolvedGenericCoefficientsError),
}

impl fmt::Display for SetupReason {
    // RATIONALE: one arm per variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoStudyStages => f.write_str("system has no study stages"),
            Self::ViolationToleranceBelowSolverTolerance {
                value,
                phase,
                tolerance,
            } => write!(
                f,
                "training.cut_selection.selection.violation_tolerance ({value}) is a relative \
                 factor and must be at least the primal feasibility tolerance of the {} \
                 solver profile ({tolerance}); raise it, or omit it to use each phase's solver \
                 tolerance",
                phase_word(*phase)
            ),
            Self::AnticipatedLeadTimeFanOut { thermal } => write!(
                f,
                "anticipated {thermal}: LeadTime fan-out (a coarse decision stage anchoring \
                 several delivery stages) — per-delivery-stage fan-out simulation output is not \
                 yet supported"
            ),
            Self::ExternalLibraryWidthMismatch {
                class,
                n_entities,
                block_width,
            } => write!(
                f,
                "external {class} library width mismatch: n_entities() = {n_entities} but the \
                 noise_entity_order block width is {block_width}"
            ),
            Self::GapUnderRiskAversion { stage, measure } => write!(
                f,
                "gap stopping rule is inadmissible under the effective non-expectation \
                 risk measure at stage {stage} ({measure:?}) with sampled forward selection; \
                 enumerated forwards admit a gap rule under a uniform risk measure"
            ),
            Self::GapUnderNonuniformRisk {
                stage,
                measure,
                stage0_measure,
            } => write!(
                f,
                "gap stopping rule under enumerated forwards requires a uniform risk measure \
                 across all stages; stage {stage} ({measure:?}) differs from stage 0 \
                 ({stage0_measure:?}). The risk-adjusted upper bound applies one static CVaR \
                 measure to the enumerated path costs, undefined when stages differ"
            ),
            Self::GapUnderSampledSelection => f.write_str(
                "gap stopping rule is inadmissible under sampled forward selection; the upper \
                 bound is then a statistical estimate, not the exact bound a gap rule requires — \
                 a gap rule admits only enumerated forward selection",
            ),
            Self::DynamicCutSelectionUnderEnumerated => f.write_str(
                "dynamic cut selection is inadmissible under enumerated forward traversal; the \
                 enumerated backward never solves lazily and records no binding activity, so the \
                 seed window of the enumerated forward's lazy solve would never advance past a \
                 cut's generating iteration — pair enumerated forwards with the `level1` method, \
                 or with no selection method",
            ),
            Self::BudgetUnderDynamicCutSelection => f.write_str(
                "training.cut_selection.max_active_per_stage is inadmissible with the dynamic \
                 cut selection method; a lazy solve takes its candidates from the active rows and \
                 dynamic runs no selection pass, so an evicted row never returns — remove the cap, \
                 or use the `level1` method",
            ),
            Self::BudgetUnderEnumerated => f.write_str(
                "training.cut_selection.max_active_per_stage is inadmissible under enumerated \
                 forward traversal; enumerated traversal records no binding activity, so the cap \
                 would evict by generation order alone — remove the cap, or use sampled \
                 forward selection",
            ),
            Self::EnumeratedCountExceedsU32 { axis, derived } => write!(
                f,
                "{axis} enumerated scenario selection derived {derived} paths from the policy \
                 graph, exceeding the u32 {} count the engine addresses",
                axis.count_noun()
            ),
            Self::ReplayWithoutLibrary => f.write_str(
                "simulation.selection.method = \"replay\" needs a simulation class with a \
                 `historical` or `external` scenario scheme, and none has one",
            ),
            Self::ReplayLibrarySizesDiffer { sizes } => {
                f.write_str(
                    "simulation.selection.method = \"replay\" needs every class with a library \
                     to hold the same number of scenarios, found ",
                )?;
                for (i, (library, size)) in sizes.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{library} = {size}")?;
                }
                Ok(())
            }
            Self::ReplayCountExceedsU32 { count } => write!(
                f,
                "simulation.selection.method = \"replay\" resolved {count} scenarios, exceeding \
                 the u32 scenario count the engine addresses"
            ),
            Self::ScenarioIdUnderSampledSelection { node, stage } => write!(
                f,
                "node {node} (stage {stage}) declares a scenario_id but training uses sampled \
                 forward selection; scenario_id requires enumerated selection"
            ),
            Self::LognormalUnsupportedCombinations {
                distribution,
                conflicts,
            } => {
                write!(
                    f,
                    "modeling.inflow_residual.distribution = \"{}\" does not support ",
                    distribution.as_str()
                )?;
                for (i, conflict) in conflicts.iter().enumerate() {
                    if i > 0 {
                        f.write_str("; ")?;
                    }
                    write!(f, "{conflict}")?;
                }
                Ok(())
            }
            Self::InSampleClassUnderExternalNodes {
                node,
                stage,
                class,
                count,
            } => {
                let class = class.as_str();
                write!(
                    f,
                    "node {node} (stage {stage}) pins an external scenario column, but the \
                     {class} class draws {count} entities under in-sample selection; an \
                     external-column node graph admits only all-external non-empty classes (a \
                     zero-entity class is exempt) — set the {class} class to external selection"
                )
            }
            Self::WithinNodeOpeningsUnderEnumeration {
                node,
                stage,
                openings,
            } => write!(
                f,
                "enumerated scenario selection requires a singleton within-node opening set at \
                 every node, but node id {node} (stage {stage}) carries {openings} openings; \
                 within-node weighted opening enumeration is not yet wired — declare the \
                 branching structurally (one realization per node) or use sampled selection"
            ),
            Self::RecombiningGraphUnderEnumeration {
                node,
                stage,
                predecessors,
            } => write!(
                f,
                "enumerated scenario selection requires a single-predecessor (tree) policy \
                 graph, but node id {node} (stage {stage}) is reached from {predecessors} \
                 predecessor nodes (a recombination join); per-prefix state reconstruction for a \
                 multi-parent node is not yet wired — use sampled selection, which handles \
                 recombination, or declare a non-recombining graph (sibling requirement: a \
                 singleton within-node opening set at every node)"
            ),
            Self::EnergyConversion(source) => fmt::Display::fmt(source, f),
            Self::ResolvedParameters(source) => fmt::Display::fmt(source, f),
            Self::GenericCoefficients(source) => fmt::Display::fmt(source, f),
        }
    }
}

/// One input `modeling.inflow_residual.distribution = "lognormal_3p"` cannot serve; `Display`
/// is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum LognormalConflict {
    /// A node declaring a `scenario_id`.
    ScenarioId {
        /// The declaring node.
        node: NodeId,
        /// The stage of that node.
        stage: StageIdx,
    },
    /// An `external` or `historical` scheme on the training inflow class.
    TrainingInflowScheme {
        /// The configured scheme.
        scheme: LibraryScheme,
    },
    /// An `external` or `historical` scheme on the simulation inflow class, differing from training.
    SimulationInflowScheme {
        /// The configured scheme.
        scheme: LibraryScheme,
    },
    /// A stage sampled with `historical_residuals`.
    HistoricalResiduals {
        /// The declared stage id.
        stage: i32,
    },
    /// Enumerated training selection.
    TrainingEnumerated,
    /// Enumerated simulation selection.
    SimulationEnumerated,
}

impl fmt::Display for LognormalConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ScenarioId { node, stage } => write!(
                f,
                "policy_graph.nodes[].scenario_id (node {node}, stage {stage})"
            ),
            Self::TrainingInflowScheme { scheme } => {
                write!(f, "training.scenario_source.inflow.scheme = \"{scheme}\"")
            }
            Self::SimulationInflowScheme { scheme } => {
                write!(f, "simulation.scenario_source.inflow.scheme = \"{scheme}\"")
            }
            Self::HistoricalResiduals { stage } => write!(
                f,
                "stages[].sampling_method = \"historical_residuals\" (stage {stage})"
            ),
            Self::TrainingEnumerated => f.write_str("training.selection.method = \"enumerated\""),
            Self::SimulationEnumerated => {
                f.write_str("simulation.selection.method = \"enumerated\"")
            }
        }
    }
}

const fn phase_word(phase: Phase) -> &'static str {
    match phase {
        Phase::Forward => "forward",
        Phase::Backward => "backward",
        Phase::Simulation => "simulation",
    }
}

/// The axis an enumerated scenario selection counts over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnumeratedAxis {
    /// The training forward passes.
    Training,
    /// The simulation scenarios.
    Simulation,
}

impl EnumeratedAxis {
    /// The axis word: `training` or `simulation`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Training => "training",
            Self::Simulation => "simulation",
        }
    }

    /// What the axis counts: `forward-pass` or `scenario`.
    #[must_use]
    pub const fn count_noun(self) -> &'static str {
        match self {
            Self::Training => "forward-pass",
            Self::Simulation => "scenario",
        }
    }
}

impl fmt::Display for EnumeratedAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A scenario library a `replay` simulation selection can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayLibrary {
    /// The historical inflow library.
    InflowHistorical,
    /// The external inflow library.
    InflowExternal,
    /// The external load library.
    LoadExternal,
    /// The external non-controllable-source library.
    NcsExternal,
}

impl ReplayLibrary {
    /// The class and scheme label: `inflow historical`, `inflow external`, `load external` or
    /// `ncs external`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InflowHistorical => "inflow historical",
            Self::InflowExternal => "inflow external",
            Self::LoadExternal => "load external",
            Self::NcsExternal => "ncs external",
        }
    }
}

impl fmt::Display for ReplayLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A sampling scheme that reads a scenario library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryScheme {
    /// The `external` scheme.
    External,
    /// The `historical` scheme.
    Historical,
}

impl LibraryScheme {
    /// The config value: `external` or `historical`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::External => "external",
            Self::Historical => "historical",
        }
    }
}

impl fmt::Display for LibraryScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl SetupReason {
    /// One reason per variant, named by the variant; `EnergyConversion`, `ResolvedParameters` and
    /// `GenericCoefficients` add one per source sample, named `<Variant>::<SourceVariant>`, and
    /// `<Variant>::Availability::<AvailabilityVariant>` for the two `Availability` samples.
    // RATIONALE: a literal table with one row per variant, so splitting would scatter the rows.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use novomodelo_core::EntityId;
        let cvar = RiskMeasure::CVaR {
            alpha: 0.5,
            lambda: 1.0,
        };
        vec![
            ("NoStudyStages", Self::NoStudyStages),
            (
                "ViolationToleranceBelowSolverTolerance",
                Self::ViolationToleranceBelowSolverTolerance {
                    value: 1e-9,
                    phase: Phase::Backward,
                    tolerance: 1e-6,
                },
            ),
            (
                "AnticipatedLeadTimeFanOut",
                Self::AnticipatedLeadTimeFanOut {
                    thermal: EntityLabel::thermal("Angra 1", EntityId(7)),
                },
            ),
            (
                "ExternalLibraryWidthMismatch",
                Self::ExternalLibraryWidthMismatch {
                    class: "inflow".to_owned(),
                    n_entities: 3,
                    block_width: 4,
                },
            ),
            (
                "GapUnderRiskAversion",
                Self::GapUnderRiskAversion {
                    stage: 2,
                    measure: cvar,
                },
            ),
            (
                "GapUnderNonuniformRisk",
                Self::GapUnderNonuniformRisk {
                    stage: 2,
                    measure: cvar,
                    stage0_measure: RiskMeasure::Expectation,
                },
            ),
            ("GapUnderSampledSelection", Self::GapUnderSampledSelection),
            (
                "DynamicCutSelectionUnderEnumerated",
                Self::DynamicCutSelectionUnderEnumerated,
            ),
            (
                "BudgetUnderDynamicCutSelection",
                Self::BudgetUnderDynamicCutSelection,
            ),
            ("BudgetUnderEnumerated", Self::BudgetUnderEnumerated),
            (
                "EnumeratedCountExceedsU32",
                Self::EnumeratedCountExceedsU32 {
                    axis: EnumeratedAxis::Training,
                    derived: 5_000_000_000,
                },
            ),
            ("ReplayWithoutLibrary", Self::ReplayWithoutLibrary),
            (
                "ReplayLibrarySizesDiffer",
                Self::ReplayLibrarySizesDiffer {
                    sizes: vec![
                        (ReplayLibrary::InflowHistorical, 3),
                        (ReplayLibrary::LoadExternal, 4),
                    ],
                },
            ),
            (
                "ReplayCountExceedsU32",
                Self::ReplayCountExceedsU32 {
                    count: 5_000_000_000,
                },
            ),
            (
                "ScenarioIdUnderSampledSelection",
                Self::ScenarioIdUnderSampledSelection {
                    node: NodeId(4),
                    stage: StageIdx(2),
                },
            ),
            (
                "LognormalUnsupportedCombinations",
                Self::LognormalUnsupportedCombinations {
                    distribution: InflowResidualDistribution::Lognormal3p,
                    conflicts: vec![
                        LognormalConflict::ScenarioId {
                            node: NodeId(4),
                            stage: StageIdx(2),
                        },
                        LognormalConflict::TrainingInflowScheme {
                            scheme: LibraryScheme::External,
                        },
                        LognormalConflict::SimulationInflowScheme {
                            scheme: LibraryScheme::Historical,
                        },
                        LognormalConflict::HistoricalResiduals { stage: 3 },
                        LognormalConflict::TrainingEnumerated,
                        LognormalConflict::SimulationEnumerated,
                    ],
                },
            ),
            (
                "InSampleClassUnderExternalNodes",
                Self::InSampleClassUnderExternalNodes {
                    node: NodeId(4),
                    stage: StageIdx(2),
                    class: EntityClass::Load,
                    count: 3,
                },
            ),
            (
                "WithinNodeOpeningsUnderEnumeration",
                Self::WithinNodeOpeningsUnderEnumeration {
                    node: NodeId(4),
                    stage: StageIdx(2),
                    openings: 3,
                },
            ),
            (
                "RecombiningGraphUnderEnumeration",
                Self::RecombiningGraphUnderEnumeration {
                    node: NodeId(4),
                    stage: StageIdx(2),
                    predecessors: 2,
                },
            ),
        ]
        .into_iter()
        .chain(
            EnergyConversionError::samples()
                .into_iter()
                .map(|(_, source)| {
                    let name = match source {
                        EnergyConversionError::DimensionMismatch { .. } => {
                            "EnergyConversion::DimensionMismatch"
                        }
                        EnergyConversionError::InvalidStorageRange { .. } => {
                            "EnergyConversion::InvalidStorageRange"
                        }
                        EnergyConversionError::NegativeMaxTurbined { .. } => {
                            "EnergyConversion::NegativeMaxTurbined"
                        }
                        EnergyConversionError::NonPositiveEquivalentHead { .. } => {
                            "EnergyConversion::NonPositiveEquivalentHead"
                        }
                        EnergyConversionError::NonPositiveMeanEquivalentHead { .. } => {
                            "EnergyConversion::NonPositiveMeanEquivalentHead"
                        }
                        EnergyConversionError::ForebayTableInvalid { .. } => {
                            "EnergyConversion::ForebayTableInvalid"
                        }
                        EnergyConversionError::CascadeIndexMismatch { .. } => {
                            "EnergyConversion::CascadeIndexMismatch"
                        }
                        EnergyConversionError::DanglingDownstream { .. } => {
                            "EnergyConversion::DanglingDownstream"
                        }
                        EnergyConversionError::FphaMissingEquivalentProductivity { .. } => {
                            "EnergyConversion::FphaMissingEquivalentProductivity"
                        }
                    };
                    (name, Self::EnergyConversion(source))
                }),
        )
        .chain(
            ResolvedParametersError::samples()
                .into_iter()
                .map(|(_, source)| {
                    let name = match source {
                        ResolvedParametersError::PerStageLengthMismatch { .. } => {
                            "ResolvedParameters::PerStageLengthMismatch"
                        }
                        ResolvedParametersError::MissingSeason { .. } => {
                            "ResolvedParameters::MissingSeason"
                        }
                        ResolvedParametersError::UnknownHydro { .. } => {
                            "ResolvedParameters::UnknownHydro"
                        }
                        ResolvedParametersError::MissingSpecificProductivity { .. } => {
                            "ResolvedParameters::MissingSpecificProductivity"
                        }
                        ResolvedParametersError::PerStageBlockCoverage { .. } => {
                            "ResolvedParameters::PerStageBlockCoverage"
                        }
                        ResolvedParametersError::UnknownExpressionLeaf { .. } => {
                            "ResolvedParameters::UnknownExpressionLeaf"
                        }
                        ResolvedParametersError::NonFiniteExpression { .. } => {
                            "ResolvedParameters::NonFiniteExpression"
                        }
                        ResolvedParametersError::ExpressionCycle { .. } => {
                            "ResolvedParameters::ExpressionCycle"
                        }
                    };
                    (name, Self::ResolvedParameters(source))
                }),
        )
        .chain(
            ResolvedGenericCoefficientsError::samples()
                .into_iter()
                .map(|(_, source)| {
                    let name = match &source {
                        ResolvedGenericCoefficientsError::Availability(
                            AvailabilityError::NoUnitGroups { .. },
                        ) => "GenericCoefficients::Availability::NoUnitGroups",
                        ResolvedGenericCoefficientsError::Availability(
                            AvailabilityError::NonFinite { .. },
                        ) => "GenericCoefficients::Availability::NonFinite",
                        ResolvedGenericCoefficientsError::AvailabilityBlockOutOfRange {
                            ..
                        } => "GenericCoefficients::AvailabilityBlockOutOfRange",
                        ResolvedGenericCoefficientsError::UnresolvedParameter { .. } => {
                            "GenericCoefficients::UnresolvedParameter"
                        }
                        ResolvedGenericCoefficientsError::ScenarioCoefficient { .. } => {
                            "GenericCoefficients::ScenarioCoefficient"
                        }
                        ResolvedGenericCoefficientsError::UnknownLoadBus { .. } => {
                            "GenericCoefficients::UnknownLoadBus"
                        }
                        ResolvedGenericCoefficientsError::LoadBlockOutOfRange { .. } => {
                            "GenericCoefficients::LoadBlockOutOfRange"
                        }
                        ResolvedGenericCoefficientsError::NonFinite { .. } => {
                            "GenericCoefficients::NonFinite"
                        }
                        ResolvedGenericCoefficientsError::SelectorOrder { .. } => {
                            "GenericCoefficients::SelectorOrder"
                        }
                    };
                    (name, Self::GenericCoefficients(source))
                }),
        )
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{EnumeratedAxis, LibraryScheme, Phase, ReplayLibrary, SetupReason, phase_word};
    use crate::policy::NonFiniteLocation;

    // RATIONALE: one literal row per sample, so a new variant fails the length check.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 45] = [
            ("NoStudyStages", "system has no study stages"),
            (
                "ViolationToleranceBelowSolverTolerance",
                "training.cut_selection.selection.violation_tolerance (0.000000001) is a relative \
                 factor and must be at least the primal feasibility tolerance of the backward \
                 solver profile (0.000001); raise it, or omit it to use each phase's solver \
                 tolerance",
            ),
            (
                "AnticipatedLeadTimeFanOut",
                "anticipated Thermal \"Angra 1\" (id=7): LeadTime fan-out (a coarse decision stage \
                 anchoring several delivery stages) — per-delivery-stage fan-out simulation \
                 output is not yet supported",
            ),
            (
                "ExternalLibraryWidthMismatch",
                "external inflow library width mismatch: n_entities() = 3 but the \
                 noise_entity_order block width is 4",
            ),
            (
                "GapUnderRiskAversion",
                "gap stopping rule is inadmissible under the effective non-expectation \
                 risk measure at stage 2 (CVaR { alpha: 0.5, lambda: 1.0 }) with sampled forward \
                 selection; enumerated forwards admit a gap rule under a uniform risk measure",
            ),
            (
                "GapUnderNonuniformRisk",
                "gap stopping rule under enumerated forwards requires a uniform risk measure \
                 across all stages; stage 2 (CVaR { alpha: 0.5, lambda: 1.0 }) differs from \
                 stage 0 (Expectation). The risk-adjusted upper bound applies one static CVaR \
                 measure to the enumerated path costs, undefined when stages differ",
            ),
            (
                "GapUnderSampledSelection",
                "gap stopping rule is inadmissible under sampled forward selection; the upper \
                 bound is then a statistical estimate, not the exact bound a gap rule requires — \
                 a gap rule admits only enumerated forward selection",
            ),
            (
                "DynamicCutSelectionUnderEnumerated",
                "dynamic cut selection is inadmissible under enumerated forward traversal; the \
                 enumerated backward never solves lazily and records no binding activity, so the \
                 seed window of the enumerated forward's lazy solve would never advance past a \
                 cut's generating iteration — pair enumerated forwards with the `level1` method, \
                 or with no selection method",
            ),
            (
                "BudgetUnderDynamicCutSelection",
                "training.cut_selection.max_active_per_stage is inadmissible with the dynamic \
                 cut selection method; a lazy solve takes its candidates from the active rows and \
                 dynamic runs no selection pass, so an evicted row never returns — remove the cap, \
                 or use the `level1` method",
            ),
            (
                "BudgetUnderEnumerated",
                "training.cut_selection.max_active_per_stage is inadmissible under enumerated \
                 forward traversal; enumerated traversal records no binding activity, so the cap \
                 would evict by generation order alone — remove the cap, or use sampled \
                 forward selection",
            ),
            (
                "EnumeratedCountExceedsU32",
                "training enumerated scenario selection derived 5000000000 paths from the policy \
                 graph, exceeding the u32 forward-pass count the engine addresses",
            ),
            (
                "ReplayWithoutLibrary",
                "simulation.selection.method = \"replay\" needs a simulation class with a \
                 `historical` or `external` scenario scheme, and none has one",
            ),
            (
                "ReplayLibrarySizesDiffer",
                "simulation.selection.method = \"replay\" needs every class with a library to \
                 hold the same number of scenarios, found inflow historical = 3, load external = 4",
            ),
            (
                "ReplayCountExceedsU32",
                "simulation.selection.method = \"replay\" resolved 5000000000 scenarios, \
                 exceeding the u32 scenario count the engine addresses",
            ),
            (
                "ScenarioIdUnderSampledSelection",
                "node 4 (stage 2) declares a scenario_id but training uses sampled forward \
                 selection; scenario_id requires enumerated selection",
            ),
            (
                "LognormalUnsupportedCombinations",
                "modeling.inflow_residual.distribution = \"lognormal_3p\" does not support \
                 policy_graph.nodes[].scenario_id (node 4, stage 2); \
                 training.scenario_source.inflow.scheme = \"external\"; \
                 simulation.scenario_source.inflow.scheme = \"historical\"; \
                 stages[].sampling_method = \"historical_residuals\" (stage 3); \
                 training.selection.method = \"enumerated\"; \
                 simulation.selection.method = \"enumerated\"",
            ),
            (
                "InSampleClassUnderExternalNodes",
                "node 4 (stage 2) pins an external scenario column, but the load class draws 3 \
                 entities under in-sample selection; an external-column node graph admits only \
                 all-external non-empty classes (a zero-entity class is exempt) — set the load \
                 class to external selection",
            ),
            (
                "WithinNodeOpeningsUnderEnumeration",
                "enumerated scenario selection requires a singleton within-node opening set at \
                 every node, but node id 4 (stage 2) carries 3 openings; within-node weighted \
                 opening enumeration is not yet wired — declare the branching structurally (one \
                 realization per node) or use sampled selection",
            ),
            (
                "RecombiningGraphUnderEnumeration",
                "enumerated scenario selection requires a single-predecessor (tree) policy graph, \
                 but node id 4 (stage 2) is reached from 2 predecessor nodes (a recombination \
                 join); per-prefix state reconstruction for a multi-parent node is not yet wired \
                 — use sampled selection, which handles recombination, or declare a \
                 non-recombining graph (sibling requirement: a singleton within-node opening set \
                 at every node)",
            ),
            (
                "EnergyConversion::DimensionMismatch",
                "energy-conversion dimension mismatch: expected 3 hydros, got 2 hydros",
            ),
            (
                "EnergyConversion::InvalidStorageRange",
                "Hydro \"Furnas\" (id=5) has invalid storage range: max_storage_hm3=50 < \
                 min_storage_hm3=100",
            ),
            (
                "EnergyConversion::NegativeMaxTurbined",
                "Hydro \"Furnas\" (id=5) has negative max_turbined_m3s=-1.5",
            ),
            (
                "EnergyConversion::NonPositiveEquivalentHead",
                "Hydro \"Furnas\" (id=5) has non-positive equivalent head h_eq=-2.5",
            ),
            (
                "EnergyConversion::NonPositiveMeanEquivalentHead",
                "Hydro \"Furnas\" (id=5) has non-positive useful-range mean equivalent head \
                 h_mean=-2.5; fix its geometry/tailrace or supply \
                 integrated_equivalent_productivity_mw_per_m3s in \
                 system/hydro_energy_productivity.parquet",
            ),
            (
                "EnergyConversion::ForebayTableInvalid",
                "forebay table construction failed: volumes must be strictly increasing",
            ),
            (
                "EnergyConversion::CascadeIndexMismatch",
                "cascade topological order length 2 does not match hydros slice length 3",
            ),
            (
                "EnergyConversion::DanglingDownstream",
                "cascade has dangling downstream reference: hydro id 5 points to hydro id 9 \
                 which is not in the hydros slice",
            ),
            (
                "EnergyConversion::FphaMissingEquivalentProductivity",
                "FPHA Hydro \"Furnas\" (id=5) cannot derive ρ_eq for stage 2: no VHA geometry + \
                 ρ_esp pair is present and no override entry exists. Remediation: (1) supply VHA \
                 geometry rows and specific_productivity (ρ_esp) for this hydro, (2) add an entry \
                 in system/hydro_energy_productivity.parquet, or (3) change the generation_model \
                 of the hydro away from FPHA.",
            ),
            (
                "ResolvedParameters::PerStageLengthMismatch",
                "parameter 'cost_ramp': PerStage vector has 3 values but n_stages = 4",
            ),
            (
                "ResolvedParameters::MissingSeason",
                "parameter 'seasonal_cost': no seasonal value for season_id=5 (needed by stage 2)",
            ),
            (
                "ResolvedParameters::UnknownHydro",
                "parameter 'rho_eq': computed variant references unknown hydro_id=9",
            ),
            (
                "ResolvedParameters::MissingSpecificProductivity",
                "parameter 'rho_esp': no specific productivity (`ρ_esp`) available for \
                 Hydro \"Furnas\" (id=5)",
            ),
            (
                "ResolvedParameters::PerStageBlockCoverage",
                "parameter 'block_cost': PerStageBlock cell (stage=1, block=2) is not covered by \
                 any triple",
            ),
            (
                "ResolvedParameters::UnknownExpressionLeaf",
                "parameter 'ratio': expression reads undeclared parameter id=EntityId(12)",
            ),
            (
                "ResolvedParameters::NonFiniteExpression",
                "parameter 'ratio': expression resolves to the non-finite value inf at stage 3, \
                 block 0",
            ),
            (
                "ResolvedParameters::ExpressionCycle",
                "expression parameters form or depend on a reference cycle: 'a', 'b'",
            ),
            (
                "GenericCoefficients::Availability::NoUnitGroups",
                "Hydro \"Furnas\" (id=7) has no unit group, so its availability at stage 3 has no \
                 capacity to sum",
            ),
            (
                "GenericCoefficients::Availability::NonFinite",
                "Hydro \"Furnas\" (id=7) has the non-finite availability inf at stage 3, block 1",
            ),
            (
                "GenericCoefficients::AvailabilityBlockOutOfRange",
                "the capacity of Hydro \"Furnas\" (id=7) reads block 2, which stage 4 does not have",
            ),
            (
                "GenericCoefficients::UnresolvedParameter",
                "generic constraint 500 'ramp' references scalar parameter id=12 not present in \
                 the resolved parameter table",
            ),
            (
                "GenericCoefficients::ScenarioCoefficient",
                "generic constraint 500 'ramp': the coefficient of hydro_storage(5) reads \
                 scenario data, which a row of fixed structure cannot hold",
            ),
            (
                "GenericCoefficients::UnknownLoadBus",
                "generic constraint 500 'ramp' reads the load of Bus \"Sul\" (id=3), which has no \
                 load",
            ),
            (
                "GenericCoefficients::LoadBlockOutOfRange",
                "generic constraint 500 'ramp' reads the load at block 2, which stage 4 does not \
                 have",
            ),
            (
                "GenericCoefficients::NonFinite",
                "generic constraint 500 'ramp': the lower bound resolves to the non-finite value \
                 inf at stage 4, block 1",
            ),
            (
                "GenericCoefficients::SelectorOrder",
                "scenario selector 8 reads selector 9, which is not below it: a solve sets the \
                 selectors in ascending id order",
            ),
        ];
        let samples = SetupReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }

    #[test]
    fn discriminator_words_match_the_pre_migration_literals() {
        for (phase, word) in [
            (Phase::Backward, "backward"),
            (Phase::Forward, "forward"),
            (Phase::Simulation, "simulation"),
        ] {
            assert_eq!(phase_word(phase), word);
        }
        for (axis, word, noun) in [
            (EnumeratedAxis::Training, "training", "forward-pass"),
            (EnumeratedAxis::Simulation, "simulation", "scenario"),
        ] {
            assert_eq!(axis.as_str(), word);
            assert_eq!(axis.count_noun(), noun);
        }
        for (library, label) in [
            (ReplayLibrary::InflowHistorical, "inflow historical"),
            (ReplayLibrary::InflowExternal, "inflow external"),
            (ReplayLibrary::LoadExternal, "load external"),
            (ReplayLibrary::NcsExternal, "ncs external"),
        ] {
            assert_eq!(library.as_str(), label);
        }
        for (scheme, key) in [
            (LibraryScheme::External, "external"),
            (LibraryScheme::Historical, "historical"),
        ] {
            assert_eq!(scheme.as_str(), key);
        }
        for (location, text) in [
            (NonFiniteLocation::LowerBound, "the lower bound"),
            (NonFiniteLocation::UpperBound, "the upper bound"),
            (NonFiniteLocation::EndpointShift, "the endpoint shift"),
            (
                NonFiniteLocation::Coefficient {
                    variable: "hydro_storage(id=1)".to_owned(),
                },
                "the coefficient of hydro_storage(id=1)",
            ),
        ] {
            assert_eq!(location.to_string(), text);
        }
    }
}
