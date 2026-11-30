//! Nested scenario-library containers for training and simulation phases.
//!
//! [`ScenarioLibraries`] groups the per-phase sampling configuration and
//! optional pre-built libraries into two [`PhaseLibraries`] values — one for
//! training and one for simulation.

use novomodelo_core::scenario::SamplingScheme;
use novomodelo_stochastic::{ExternalScenarioLibrary, HistoricalScenarioLibrary};

/// Sampling schemes and optional pre-built libraries for a single execution
/// phase (training or simulation).
///
/// One [`SamplingScheme`] and one optional library per entity class (inflow,
/// load, NCS), plus the optional historical inflow library. Each library is
/// pre-standardized; its presence is keyed on the corresponding scheme.
#[derive(Debug)]
pub struct PhaseLibraries {
    /// Forward-pass noise source scheme for the inflow entity class.
    pub inflow_scheme: SamplingScheme,
    /// Forward-pass noise source scheme for the load entity class.
    pub load_scheme: SamplingScheme,
    /// Forward-pass noise source scheme for the NCS entity class.
    pub ncs_scheme: SamplingScheme,
    /// Historical inflow windows; `Some` iff `inflow_scheme == Historical`.
    pub historical: Option<HistoricalScenarioLibrary>,
    /// External inflow library; `Some` iff `inflow_scheme == External`.
    pub external_inflow: Option<ExternalScenarioLibrary>,
    /// External load library; `Some` iff `load_scheme == External`.
    pub external_load: Option<ExternalScenarioLibrary>,
    /// External NCS library; `Some` iff `ncs_scheme == External`.
    pub external_ncs: Option<ExternalScenarioLibrary>,
}

/// The libraries a phase reads, after inheritance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PhaseLibraryRefs<'a> {
    pub(crate) historical: Option<&'a HistoricalScenarioLibrary>,
    pub(crate) external_inflow: Option<&'a ExternalScenarioLibrary>,
    pub(crate) external_load: Option<&'a ExternalScenarioLibrary>,
    pub(crate) external_ncs: Option<&'a ExternalScenarioLibrary>,
}

/// Training and simulation [`PhaseLibraries`] grouped as a pair.
///
/// For each entity class, a `simulation` library is stored as `None` when its
/// scheme matches training's; the simulation context then falls back to the
/// training library. A `None` therefore means "shares training", not "no
/// library".
#[derive(Debug)]
pub struct ScenarioLibraries {
    /// Libraries and schemes used during the training (backward-pass) phase.
    pub training: PhaseLibraries,
    /// Libraries and schemes used during the simulation phase.
    pub simulation: PhaseLibraries,
}

impl ScenarioLibraries {
    /// A class reads the simulation's own library, else the training's when the
    /// simulation's scheme for the class is the library's scheme.
    pub(crate) fn simulation_view(&self) -> PhaseLibraryRefs<'_> {
        let training = &self.training;
        let simulation = &self.simulation;
        PhaseLibraryRefs {
            historical: sim_or_training(
                simulation.historical.as_ref(),
                simulation.inflow_scheme,
                SamplingScheme::Historical,
                training.historical.as_ref(),
            ),
            external_inflow: sim_or_training(
                simulation.external_inflow.as_ref(),
                simulation.inflow_scheme,
                SamplingScheme::External,
                training.external_inflow.as_ref(),
            ),
            external_load: sim_or_training(
                simulation.external_load.as_ref(),
                simulation.load_scheme,
                SamplingScheme::External,
                training.external_load.as_ref(),
            ),
            external_ncs: sim_or_training(
                simulation.external_ncs.as_ref(),
                simulation.ncs_scheme,
                SamplingScheme::External,
                training.external_ncs.as_ref(),
            ),
        }
    }
}

fn sim_or_training<'a, T>(
    sim_value: Option<&'a T>,
    scheme: SamplingScheme,
    matches_scheme: SamplingScheme,
    training_value: Option<&'a T>,
) -> Option<&'a T> {
    sim_value.or(if scheme == matches_scheme {
        training_value
    } else {
        None
    })
}
