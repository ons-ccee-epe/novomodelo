//! Simulation types for the SDDP policy evaluation phase.
//!
//! The simulation phase evaluates the trained SDDP policy on a large number
//! of scenarios and streams per-scenario results through a bounded channel to
//! a background I/O thread for Parquet output writing.

pub mod aggregation;
pub mod config;
pub(crate) mod enumerated;
pub mod error;
pub mod extraction;
pub mod pipeline;
pub(crate) mod prices;
pub mod result_channel;
pub(crate) mod spillage_split;
pub(crate) mod state;
pub mod tailrace;
pub mod types;

pub use aggregation::{SimulationWeighting, aggregate_simulation};
pub use config::SimulationConfig;
pub use error::SimulationError;
pub use extraction::{
    EntityCounts, HydroCommissioning, SolutionView, StageExtractionSpec, StudyExtractionInputs,
    TransitSeedInputs, accumulate_category_costs, assign_scenarios, extract_stage_result,
};
pub use pipeline::{SimulationOutputSpec, SimulationRunResult, simulate};
pub use result_channel::{
    ScenarioResultIter, ScenarioResultReceiver, ScenarioResultSender, scenario_result_channel,
};
pub use tailrace::SimulationTailrace;
pub use types::{
    ScenarioCategoryCosts, SimulationBusResult, SimulationContractResult, SimulationCostResult,
    SimulationExchangeResult, SimulationGenericActivationResult, SimulationGenericViolationResult,
    SimulationHydroResult, SimulationInflowLagResult, SimulationNonControllableResult,
    SimulationPumpingResult, SimulationScenarioResult, SimulationStageResult, SimulationSummary,
    SimulationThermalResult,
};
