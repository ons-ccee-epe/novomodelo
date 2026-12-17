//! # novomodelo-stochastic
//!
//! Stochastic process models for power systems: PAR(p) processes, correlated
//! sampling, scenario trees, deterministic forward sampling via `SipHash` seed
//! derivation, multiple noise generation methods (SAA, LHS, QMC-Sobol,
//! QMC-Halton), and a unified forward-pass sampling abstraction
//! (`ForwardSampler`) supporting in-sample and out-of-sample noise generation.
//!
//! Designed to be solver-agnostic for scenario-based iterative optimization.

// Internal (unpublished) workspace crate: public items intra-doc-link their
// pub(crate) collaborators as a maintainer aid (docs read with
// --document-private-items); the public-only doc gate flags these intentional links.
#![allow(rustdoc::private_intra_doc_links)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::float_cmp
    )
)]

mod error;
mod fnv1a;

pub mod context;
pub mod correlation;
pub mod noise;
pub mod normal;
pub mod par;
pub mod provenance;
pub mod sampling;
pub mod season_cast;
pub mod seeds;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod tree;
pub(crate) mod warning_codes;

pub use context::{
    ClassSchemes, NoiseEntityOrder, OpeningTreeInputs, StochasticContext, build_inflow_par,
    build_stochastic_context, effective_inflow_models, noise_entity_order,
};
pub use correlation::{DecomposedCorrelation, EntityClass, GroupFactor, SpectralFactor};
pub use error::{
    CorrelationResolveReason, EstimationReason, ExternalLibraryReason, HistoricalLibraryReason,
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason,
    OpeningTreeDataReason, OpeningTreeMethodReason, ParValidationReason, SeasonAggregationReason,
    StochasticError, UnsupportedNoiseMethodReason,
};
pub use fnv1a::{FNV1A_OFFSET, fnv1a_fold};
pub use noise::quantile::norm_quantile;
pub use noise::rng::rng_from_seed;
pub use noise::seed::{derive_forward_seed, derive_opening_seed, derive_stage_seed};
pub use normal::precompute::{BlockFactorPair, EntityFactorEntry, PrecomputedNormal};
pub use par::{
    ArCoefficientEstimate, PrecomputedPar, SeasonalStats, add_noise_term_batch,
    evaluate_lognormal_noise_term_batch, evaluate_par, evaluate_par_batch,
    evaluate_par_conditional_mean_batch, evaluate_par_noise_term_batch, solve_par_noise,
    validate_par_parameters,
};
pub use provenance::{ComponentProvenance, StochasticProvenance};
pub use sampling::insample::sample_forward;
pub use sampling::{
    ClassDraws, ClassNoiseTables, ClassSampleRequest, ClassSampler, ExternalScenarioLibrary,
    ForwardNoise, ForwardNoiseTables, ForwardSampler, ForwardSamplerConfig,
    HistoricalScenarioLibrary, HistoricalStructureProof, LibraryDraw, NoiseTable, SampleRequest,
    build_forward_sampler, check_historical_structure, derive_external_sample_moments,
    discover_historical_windows, pad_library_to_uniform, select_transition_child,
    standardize_external_inflow, standardize_external_load, standardize_external_ncs,
    standardize_historical_windows, validate_external_library, validate_historical_library,
};
pub use seeds::{DerivedInflowSeeds, DerivedSeed, derive_inflow_seeds};
pub use tree::{
    ClassDimensions, NoisePointSpec, OpeningTree, OpeningTreeView, generate_opening_tree,
};
pub use warning_codes::WARNING_CODES;

#[cfg(test)]
mod tests {
    use super::StochasticError;

    #[test]
    fn stochastic_error_is_send_sync_static() {
        fn assert_send_sync_static<E: std::error::Error + Send + Sync + 'static>() {}
        assert_send_sync_static::<StochasticError>();
    }
}
