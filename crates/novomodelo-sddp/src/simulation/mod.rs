//! Simulation types for the SDDP policy evaluation phase.
//!
//! The simulation phase evaluates the trained SDDP policy on a large number
//! of scenarios and streams per-scenario results through a bounded channel to
//! a background I/O thread for Parquet output writing.

pub mod aggregation;
pub(crate) mod anticipated_duals;
pub(crate) mod cell_duals;
pub mod config;
pub(crate) mod cut_duals;
pub(crate) mod enumerated;
pub mod error;
pub mod extraction;
pub(crate) mod fpha_duals;
pub(crate) mod generic_duals;
pub(crate) mod hydro_duals;
pub(crate) mod line_duals;
pub mod pipeline;
pub(crate) mod state;
pub mod tailrace;
pub(crate) mod thermal_duals;
pub(crate) mod travel_time_duals;
pub mod types;

pub use aggregation::{SimulationWeighting, aggregate_simulation};
pub use config::SimulationConfig;
pub use error::SimulationError;
pub use extraction::{
    EntityCounts, SolutionView, StageExtractionSpec, StudyExtractionInputs, TransitSeedInputs,
    accumulate_category_costs, assign_scenarios, extract_stage_result,
};
pub use pipeline::{SimulationOutputSpec, SimulationRunResult, simulate};
pub use tailrace::SimulationTailrace;
pub use types::{
    ScenarioCategoryCosts, SimulationBusResult, SimulationContractResult, SimulationCostResult,
    SimulationExchangeResult, SimulationGenericActivationResult, SimulationGenericViolationResult,
    SimulationHydroResult, SimulationInflowLagResult, SimulationNonControllableResult,
    SimulationPumpingResult, SimulationScenarioResult, SimulationStageResult, SimulationSummary,
    SimulationThermalResult,
};
