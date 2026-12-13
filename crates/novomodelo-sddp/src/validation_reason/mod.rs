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
pub(crate) fn variant_names(source: &str, enum_name: &str) -> Vec<String> {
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{ValidationReason, variant_names};

    /// `(outer arm, family source, family enum)`, one row per family enum.
    const FAMILY_SOURCES: &[(&str, &str, &str)] = &[
        ("Setup", include_str!("setup.rs"), "SetupReason"),
        ("Params", include_str!("params.rs"), "ParamsReason"),
        (
            "NodeGraph",
            include_str!("node_graph.rs"),
            "NodeGraphReason",
        ),
        ("Horizon", include_str!("horizon.rs"), "HorizonReason"),
        (
            "ProductionModel",
            include_str!("production_model.rs"),
            "ProductionModelReason",
        ),
        (
            "Evaporation",
            include_str!("evaporation.rs"),
            "EvaporationReason",
        ),
        (
            "PolicyLoad",
            include_str!("policy_load.rs"),
            "PolicyLoadReason",
        ),
        (
            "FullFcfLoad",
            include_str!("full_fcf_load.rs"),
            "FullFcfLoadReason",
        ),
        (
            "SolverProfile",
            include_str!("solver_profile.rs"),
            "SolverProfileReason",
        ),
        ("Reconcile", include_str!("reconcile.rs"), "ReconcileReason"),
        (
            "BackwardPass",
            include_str!("backward_pass.rs"),
            "BackwardPassReason",
        ),
        (
            "BackwardLpSetup",
            include_str!("backward_lp_setup.rs"),
            "BackwardLpSetupReason",
        ),
        ("Training", include_str!("training.rs"), "TrainingReason"),
        (
            "TrainingSession",
            include_str!("training_session.rs"),
            "TrainingSessionReason",
        ),
        (
            "LowerBound",
            include_str!("lower_bound.rs"),
            "LowerBoundReason",
        ),
        ("CutPool", include_str!("cut_pool.rs"), "CutPoolReason"),
        ("Fcf", include_str!("fcf.rs"), "FcfReason"),
    ];

    fn outer_arm(reason: &ValidationReason) -> String {
        let debug = format!("{reason:?}");
        debug.split('(').next().unwrap_or_default().to_owned()
    }

    #[test]
    fn internal_display_is_the_text_unchanged() {
        let reason = ValidationReason::Internal("cut pool slot overflow".to_owned());
        assert_eq!(reason.to_string(), "cut pool slot overflow");
    }

    #[test]
    fn every_validation_reason_variant_has_a_sample() {
        let catalog = ValidationReason::samples();
        assert!(
            catalog
                .iter()
                .any(|(name, reason)| *name == "Internal" && outer_arm(reason) == "Internal"),
            "`Internal` has no sample"
        );
        for (name, reason) in &catalog {
            let arm = outer_arm(reason);
            assert!(
                arm == "Internal" || FAMILY_SOURCES.iter().any(|(family, ..)| *family == arm),
                "sample `{name}` is in arm `{arm}`, which has no FAMILY_SOURCES row"
            );
        }
        for (arm, source, enum_name) in FAMILY_SOURCES {
            let sampled: Vec<&str> = catalog
                .iter()
                .filter(|(_, reason)| outer_arm(reason) == *arm)
                .map(|(name, _)| *name)
                .collect();
            let sampled_set: BTreeSet<&str> = sampled.iter().copied().collect();
            assert_eq!(
                sampled.len(),
                sampled_set.len(),
                "{arm}: duplicate sample names"
            );
            let sampled_variants: BTreeSet<&str> = sampled
                .iter()
                .map(|name| name.split_once("::").map_or(*name, |(variant, _)| variant))
                .collect();
            let declared = variant_names(source, enum_name);
            let declared_set: BTreeSet<&str> = declared.iter().map(String::as_str).collect();
            assert_eq!(
                declared_set, sampled_variants,
                "{arm}: `{enum_name}` variants and samples differ"
            );
        }
    }

    #[test]
    fn validation_reason_fits_the_size_budget() {
        let size = std::mem::size_of::<ValidationReason>();
        assert!(
            size <= 104,
            "ValidationReason is {size} bytes, over the 104-byte budget"
        );
    }
}
