//! Typed reasons for configuration-validation failures.

use std::fmt;

mod backward_lp_setup;
mod backward_pass;
mod cut_pool;
mod evaporation;
mod fcf;
mod full_fcf_load;
mod horizon;
mod lower_bound;
mod node_graph;
mod params;
mod policy_load;
mod production_model;
mod reconcile;
mod setup;
mod solver_profile;
mod training;
mod training_session;
mod warning;

pub use backward_lp_setup::BackwardLpSetupReason;
pub use backward_pass::BackwardPassReason;
pub use cut_pool::CutPoolReason;
pub use evaporation::EvaporationReason;
pub use fcf::FcfReason;
pub use full_fcf_load::{FullFcfLoadReason, SimulatedPool};
pub use horizon::HorizonReason;
pub use lower_bound::LowerBoundReason;
pub use node_graph::NodeGraphReason;
pub use params::ParamsReason;
pub use policy_load::{BoundaryDifference, PolicyLoadReason, SeasonCycleLabel};
pub use production_model::{ComputedPrerequisite, ProductionModelReason};
pub use reconcile::ReconcileReason;
pub use setup::{EnumeratedAxis, LibraryScheme, LognormalConflict, ReplayLibrary, SetupReason};
pub use solver_profile::SolverProfileReason;
pub use training::{BasisPayload, TrainingReason};
pub use training_session::TrainingSessionReason;
pub use warning::{InflowResidualWarning, NonpositiveMeanHydro, PolicyLoadWarning};

/// Why a study's configuration or inputs failed validation.
#[derive(Debug)]
pub enum ValidationReason {
    /// An internal invariant failure whose English text is kept in every locale.
    Internal(String),
    /// A study-setup admissibility failure.
    Setup(SetupReason),
    /// A loop-parameter failure.
    Params(ParamsReason),
    /// A policy-graph shape failure.
    NodeGraph(NodeGraphReason),
    /// A horizon-mode failure.
    Horizon(HorizonReason),
    /// A hydro production-model failure.
    ProductionModel(ProductionModelReason),
    /// An evaporation-model failure.
    Evaporation(EvaporationReason),
    /// A checkpoint-identity failure at policy load.
    PolicyLoad(PolicyLoadReason),
    /// A full-FCF checkpoint load failure.
    FullFcfLoad(FullFcfLoadReason),
    /// A per-phase solver-profile failure.
    SolverProfile(SolverProfileReason),
    /// A boundary rebind refusal.
    Reconcile(ReconcileReason),
    /// A backward-pass failure.
    BackwardPass(BackwardPassReason),
    /// A backward-pass LP-setup failure.
    BackwardLpSetup(BackwardLpSetupReason),
    /// A training-loop basis-exchange failure.
    Training(TrainingReason),
    /// A training-session start failure.
    TrainingSession(TrainingSessionReason),
    /// A lower-bound evaluation failure.
    LowerBound(LowerBoundReason),
    /// A resumed cut-pool failure.
    CutPool(CutPoolReason),
    /// A future-cost-function load failure.
    Fcf(FcfReason),
}

// The budget is the Linux layout: `PathBuf` is 8 bytes larger on Windows.
#[cfg(not(windows))]
const _: () = assert!(std::mem::size_of::<ValidationReason>() <= 104);

impl fmt::Display for ValidationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Internal(text) => f.write_str(text),
            Self::Setup(reason) => fmt::Display::fmt(reason, f),
            Self::Params(reason) => fmt::Display::fmt(reason, f),
            Self::NodeGraph(reason) => fmt::Display::fmt(reason, f),
            Self::Horizon(reason) => fmt::Display::fmt(reason, f),
            Self::ProductionModel(reason) => fmt::Display::fmt(reason, f),
            Self::Evaporation(reason) => fmt::Display::fmt(reason, f),
            Self::PolicyLoad(reason) => fmt::Display::fmt(reason, f),
            Self::FullFcfLoad(reason) => fmt::Display::fmt(reason, f),
            Self::SolverProfile(reason) => fmt::Display::fmt(reason, f),
            Self::Reconcile(reason) => fmt::Display::fmt(reason, f),
            Self::BackwardPass(reason) => fmt::Display::fmt(reason, f),
            Self::BackwardLpSetup(reason) => fmt::Display::fmt(reason, f),
            Self::Training(reason) => fmt::Display::fmt(reason, f),
            Self::TrainingSession(reason) => fmt::Display::fmt(reason, f),
            Self::LowerBound(reason) => fmt::Display::fmt(reason, f),
            Self::CutPool(reason) => fmt::Display::fmt(reason, f),
            Self::Fcf(reason) => fmt::Display::fmt(reason, f),
        }
    }
}

impl std::error::Error for ValidationReason {}

#[cfg(any(test, feature = "test-support"))]
impl ValidationReason {
    /// One reason per variant of every family, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        std::iter::once((
            "Internal",
            Self::Internal("internal invariant violated".to_owned()),
        ))
        .chain(
            SetupReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Setup(reason))),
        )
        .chain(
            ParamsReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Params(reason))),
        )
        .chain(
            NodeGraphReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::NodeGraph(reason))),
        )
        .chain(
            HorizonReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Horizon(reason))),
        )
        .chain(
            ProductionModelReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::ProductionModel(reason))),
        )
        .chain(
            EvaporationReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Evaporation(reason))),
        )
        .chain(
            PolicyLoadReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::PolicyLoad(reason))),
        )
        .chain(
            FullFcfLoadReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::FullFcfLoad(reason))),
        )
        .chain(
            SolverProfileReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::SolverProfile(reason))),
        )
        .chain(
            ReconcileReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Reconcile(reason))),
        )
        .chain(
            BackwardPassReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::BackwardPass(reason))),
        )
        .chain(
            BackwardLpSetupReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::BackwardLpSetup(reason))),
        )
        .chain(
            TrainingReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Training(reason))),
        )
        .chain(
            TrainingSessionReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::TrainingSession(reason))),
        )
        .chain(
            LowerBoundReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::LowerBound(reason))),
        )
        .chain(
            CutPoolReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::CutPool(reason))),
        )
        .chain(
            FcfReason::samples()
                .into_iter()
                .map(|(name, reason)| (name, Self::Fcf(reason))),
        )
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BackwardLpSetupReason, BackwardPassReason, CutPoolReason, EvaporationReason, FcfReason,
        FullFcfLoadReason, HorizonReason, LowerBoundReason, NodeGraphReason, ParamsReason,
        PolicyLoadReason, ProductionModelReason, ReconcileReason, SetupReason, SolverProfileReason,
        TrainingReason, TrainingSessionReason, ValidationReason,
    };
    use novomodelo_core::test_support::sample_coverage::{
        assert_aggregate_samples_cover, assert_samples_cover,
    };

    #[test]
    fn internal_display_is_the_text_unchanged() {
        let reason = ValidationReason::Internal("cut pool slot overflow".to_owned());
        assert_eq!(reason.to_string(), "cut pool slot overflow");
    }

    #[test]
    fn every_validation_reason_variant_has_a_sample() {
        assert_aggregate_samples_cover(
            include_str!("mod.rs"),
            "ValidationReason",
            &ValidationReason::samples(),
            "names are leaf names under family arms, and CostScaleFactorInvalid appears under both Params and PolicyLoad",
        );
        assert_samples_cover(
            include_str!("setup.rs"),
            "SetupReason",
            &SetupReason::samples(),
        );
        assert_samples_cover(
            include_str!("params.rs"),
            "ParamsReason",
            &ParamsReason::samples(),
        );
        assert_samples_cover(
            include_str!("node_graph.rs"),
            "NodeGraphReason",
            &NodeGraphReason::samples(),
        );
        assert_samples_cover(
            include_str!("horizon.rs"),
            "HorizonReason",
            &HorizonReason::samples(),
        );
        assert_samples_cover(
            include_str!("production_model.rs"),
            "ProductionModelReason",
            &ProductionModelReason::samples(),
        );
        assert_samples_cover(
            include_str!("evaporation.rs"),
            "EvaporationReason",
            &EvaporationReason::samples(),
        );
        assert_samples_cover(
            include_str!("policy_load.rs"),
            "PolicyLoadReason",
            &PolicyLoadReason::samples(),
        );
        assert_samples_cover(
            include_str!("full_fcf_load.rs"),
            "FullFcfLoadReason",
            &FullFcfLoadReason::samples(),
        );
        assert_samples_cover(
            include_str!("solver_profile.rs"),
            "SolverProfileReason",
            &SolverProfileReason::samples(),
        );
        assert_samples_cover(
            include_str!("reconcile.rs"),
            "ReconcileReason",
            &ReconcileReason::samples(),
        );
        assert_samples_cover(
            include_str!("backward_pass.rs"),
            "BackwardPassReason",
            &BackwardPassReason::samples(),
        );
        assert_samples_cover(
            include_str!("backward_lp_setup.rs"),
            "BackwardLpSetupReason",
            &BackwardLpSetupReason::samples(),
        );
        assert_samples_cover(
            include_str!("training.rs"),
            "TrainingReason",
            &TrainingReason::samples(),
        );
        assert_samples_cover(
            include_str!("training_session.rs"),
            "TrainingSessionReason",
            &TrainingSessionReason::samples(),
        );
        assert_samples_cover(
            include_str!("lower_bound.rs"),
            "LowerBoundReason",
            &LowerBoundReason::samples(),
        );
        assert_samples_cover(
            include_str!("cut_pool.rs"),
            "CutPoolReason",
            &CutPoolReason::samples(),
        );
        assert_samples_cover(include_str!("fcf.rs"), "FcfReason", &FcfReason::samples());
    }

    #[cfg(not(windows))]
    #[test]
    fn validation_reason_fits_the_size_budget() {
        let size = std::mem::size_of::<ValidationReason>();
        assert!(
            size <= 104,
            "ValidationReason is {size} bytes, over the 104-byte budget"
        );
    }
}
