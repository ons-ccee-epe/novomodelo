//! The owner of output paths: one row per Parquet file a run can write, each
//! naming the [`OUTPUT_SCHEMAS`](super::schemas::OUTPUT_SCHEMAS) row that backs
//! it. One schema may back several files, so paths are keyed here rather than
//! on the schema table.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "registry metadata that only tests read until the registry is exported"
    )
)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileLayout {
    File,
    /// `partition_by` lists the Hive keys outermost first.
    Hive {
        partition_by: &'static [&'static str],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileFormat {
    Parquet,
}

/// The phase whose writer produces the file. A `Training` or `Simulation` file
/// is covered by that phase's `_SUCCESS` marker; a `Setup` file, written before
/// training, by neither. A `Statistics` file is covered by the `_SUCCESS` of its
/// tree's `statistics/` directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WritePhase {
    Setup,
    Training,
    Simulation,
    Statistics,
}

#[derive(Debug)]
pub(crate) struct FileRegistryEntry {
    /// POSIX, relative to the output directory; a `Hive` dataset is its
    /// directory, with no trailing `/`.
    pub(crate) path: &'static str,
    pub(crate) layout: FileLayout,
    pub(crate) format: FileFormat,
    pub(crate) phase: WritePhase,
    /// A [`SchemaRegistryEntry::name`](super::schemas::SchemaRegistryEntry::name).
    pub(crate) schema: &'static str,
}

pub(crate) const OUTPUT_FILES: &[FileRegistryEntry] = &[
    FileRegistryEntry {
        path: "simulation/costs",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "costs",
    },
    FileRegistryEntry {
        path: "simulation/hydros",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "hydros",
    },
    FileRegistryEntry {
        path: "simulation/hydro_bus_generation",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "hydro_bus_generation",
    },
    FileRegistryEntry {
        path: "simulation/thermals",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "thermals",
    },
    FileRegistryEntry {
        path: "simulation/exchanges",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "exchanges",
    },
    FileRegistryEntry {
        path: "simulation/buses",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "buses",
    },
    FileRegistryEntry {
        path: "simulation/pumping_stations",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "pumping_stations",
    },
    FileRegistryEntry {
        path: "simulation/contracts",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "contracts",
    },
    FileRegistryEntry {
        path: "simulation/non_controllables",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "non_controllables",
    },
    FileRegistryEntry {
        path: "simulation/inflow_lags",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "inflow_lags",
    },
    FileRegistryEntry {
        path: "simulation/in_transit",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "in_transit",
    },
    FileRegistryEntry {
        path: "simulation/transit_seed",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "transit_seed",
    },
    FileRegistryEntry {
        path: "simulation/violations/generic",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "generic_violations",
    },
    FileRegistryEntry {
        path: "simulation/generic_activation",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "generic_activation",
    },
    FileRegistryEntry {
        path: "simulation/fpha_active_planes",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "fpha_active_planes",
    },
    FileRegistryEntry {
        path: "simulation/cut_weights",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "cut_weights",
    },
    FileRegistryEntry {
        path: "simulation/paths.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "paths",
    },
    FileRegistryEntry {
        path: "simulation/scenario_summary.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "scenario_summary",
    },
    FileRegistryEntry {
        path: "simulation/statistics/costs.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_costs",
    },
    FileRegistryEntry {
        path: "simulation/statistics/hydros.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_hydros",
    },
    FileRegistryEntry {
        path: "simulation/statistics/system/hydros.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_system_hydros",
    },
    FileRegistryEntry {
        path: "simulation/statistics/hydro_bus_generation.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_hydro_bus_generation",
    },
    FileRegistryEntry {
        path: "simulation/statistics/by_bus/hydro_bus_generation.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_by_bus_hydro_bus_generation",
    },
    FileRegistryEntry {
        path: "simulation/statistics/thermals.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_thermals",
    },
    FileRegistryEntry {
        path: "simulation/statistics/by_bus/thermals.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_by_bus_thermals",
    },
    FileRegistryEntry {
        path: "simulation/statistics/system/thermals.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_system_thermals",
    },
    FileRegistryEntry {
        path: "simulation/statistics/exchanges.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_exchanges",
    },
    FileRegistryEntry {
        path: "simulation/statistics/system/exchanges.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_system_exchanges",
    },
    FileRegistryEntry {
        path: "simulation/statistics/buses.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_buses",
    },
    FileRegistryEntry {
        path: "simulation/statistics/system/buses.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_system_buses",
    },
    FileRegistryEntry {
        path: "simulation/statistics/pumping_stations.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_pumping_stations",
    },
    FileRegistryEntry {
        path: "simulation/statistics/by_bus/pumping_stations.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_by_bus_pumping_stations",
    },
    FileRegistryEntry {
        path: "simulation/statistics/system/pumping_stations.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_system_pumping_stations",
    },
    FileRegistryEntry {
        path: "simulation/statistics/contracts.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_contracts",
    },
    FileRegistryEntry {
        path: "simulation/statistics/by_bus/contracts.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_by_bus_contracts",
    },
    FileRegistryEntry {
        path: "simulation/statistics/system/contracts.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_system_contracts",
    },
    FileRegistryEntry {
        path: "simulation/statistics/non_controllables.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_non_controllables",
    },
    FileRegistryEntry {
        path: "simulation/statistics/by_bus/non_controllables.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_by_bus_non_controllables",
    },
    FileRegistryEntry {
        path: "simulation/statistics/system/non_controllables.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_system_non_controllables",
    },
    FileRegistryEntry {
        path: "simulation/statistics/in_transit.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_in_transit",
    },
    FileRegistryEntry {
        path: "simulation/statistics/violations/generic.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_generic_violations",
    },
    FileRegistryEntry {
        path: "simulation/statistics/anticipated_lanes.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_anticipated_lanes",
    },
    FileRegistryEntry {
        path: "simulation/statistics/anticipated_in_transit.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_anticipated_in_transit",
    },
    FileRegistryEntry {
        path: "simulation/statistics/scenario_summary.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "statistics_scenario_summary",
    },
    FileRegistryEntry {
        path: "training/convergence.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "convergence",
    },
    FileRegistryEntry {
        path: "training/timing/iterations.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "iteration_timing",
    },
    FileRegistryEntry {
        path: "training/cut_selection/iterations.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "row_selection",
    },
    FileRegistryEntry {
        path: "training/solver/iterations.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "solver_iterations",
    },
    FileRegistryEntry {
        path: "simulation/solver/iterations.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "solver_iterations",
    },
    FileRegistryEntry {
        path: "training/solver/retry_histogram.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "retry_histogram",
    },
    FileRegistryEntry {
        path: "simulation/solver/retry_histogram.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "retry_histogram",
    },
    FileRegistryEntry {
        path: "anticipated/fixed_deliveries.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "fixed_delivery",
    },
    FileRegistryEntry {
        path: "simulation/anticipated_lanes",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "anticipated_lanes",
    },
    FileRegistryEntry {
        path: "simulation/anticipated_in_transit",
        layout: FileLayout::Hive {
            partition_by: &["scenario_id"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Simulation,
        schema: "anticipated_in_transit",
    },
    FileRegistryEntry {
        path: "generic_constraints/rows.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "generic_constraint_rows",
    },
    FileRegistryEntry {
        path: "generic_constraints/terms.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "generic_constraint_terms",
    },
    FileRegistryEntry {
        path: "generic_constraints/data_reads.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "generic_constraint_data_reads",
    },
    FileRegistryEntry {
        path: "training/dictionaries/bounds.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "bounds",
    },
    FileRegistryEntry {
        path: "hydro_models/fpha_hyperplanes.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "fpha_hyperplanes",
    },
    FileRegistryEntry {
        path: "hydro_models/evaporation_models.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "evaporation_models",
    },
    FileRegistryEntry {
        path: "hydro_models/fpha_deviation_points.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "fpha_deviation_points",
    },
    FileRegistryEntry {
        path: "stochastic/noise_openings.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Setup,
        schema: "noise_openings",
    },
    FileRegistryEntry {
        path: "stochastic/inflow_seasonal_stats.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Setup,
        schema: "inflow_seasonal_stats",
    },
    FileRegistryEntry {
        path: "stochastic/inflow_ar_coefficients.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Setup,
        schema: "inflow_ar_coefficients",
    },
    FileRegistryEntry {
        path: "stochastic/inflow_annual_component.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Setup,
        schema: "inflow_annual_component",
    },
    FileRegistryEntry {
        path: "stochastic/load_seasonal_stats.parquet",
        layout: FileLayout::File,
        format: FileFormat::Parquet,
        phase: WritePhase::Setup,
        schema: "load_seasonal_stats",
    },
    FileRegistryEntry {
        path: "training/forward_passes/costs",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_costs",
    },
    FileRegistryEntry {
        path: "training/forward_passes/hydros",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_hydros",
    },
    FileRegistryEntry {
        path: "training/forward_passes/hydro_bus_generation",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_hydro_bus_generation",
    },
    FileRegistryEntry {
        path: "training/forward_passes/thermals",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_thermals",
    },
    FileRegistryEntry {
        path: "training/forward_passes/exchanges",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_exchanges",
    },
    FileRegistryEntry {
        path: "training/forward_passes/buses",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_buses",
    },
    FileRegistryEntry {
        path: "training/forward_passes/pumping_stations",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_pumping_stations",
    },
    FileRegistryEntry {
        path: "training/forward_passes/contracts",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_contracts",
    },
    FileRegistryEntry {
        path: "training/forward_passes/non_controllables",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_non_controllables",
    },
    FileRegistryEntry {
        path: "training/forward_passes/inflow_lags",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_inflow_lags",
    },
    FileRegistryEntry {
        path: "training/forward_passes/in_transit",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_in_transit",
    },
    FileRegistryEntry {
        path: "training/forward_passes/transit_seed",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_transit_seed",
    },
    FileRegistryEntry {
        path: "training/forward_passes/violations/generic",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_generic_violations",
    },
    FileRegistryEntry {
        path: "training/forward_passes/generic_activation",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_generic_activation",
    },
    FileRegistryEntry {
        path: "training/forward_passes/fpha_active_planes",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_fpha_active_planes",
    },
    FileRegistryEntry {
        path: "training/forward_passes/cut_weights",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_cut_weights",
    },
    FileRegistryEntry {
        path: "training/forward_passes/anticipated_lanes",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_anticipated_lanes",
    },
    FileRegistryEntry {
        path: "training/forward_passes/anticipated_in_transit",
        layout: FileLayout::Hive {
            partition_by: &["iteration", "forward_pass"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_anticipated_in_transit",
    },
    FileRegistryEntry {
        path: "training/forward_passes/paths",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_paths",
    },
    FileRegistryEntry {
        path: "training/forward_passes/summary",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Training,
        schema: "forward_pass_summary",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/costs",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_costs",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/hydros",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_hydros",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/system/hydros",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_system_hydros",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/hydro_bus_generation",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_hydro_bus_generation",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/by_bus/hydro_bus_generation",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_by_bus_hydro_bus_generation",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/thermals",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_thermals",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/by_bus/thermals",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_by_bus_thermals",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/system/thermals",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_system_thermals",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/exchanges",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_exchanges",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/system/exchanges",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_system_exchanges",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/buses",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_buses",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/system/buses",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_system_buses",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/pumping_stations",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_pumping_stations",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/by_bus/pumping_stations",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_by_bus_pumping_stations",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/system/pumping_stations",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_system_pumping_stations",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/contracts",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_contracts",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/by_bus/contracts",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_by_bus_contracts",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/system/contracts",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_system_contracts",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/non_controllables",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_non_controllables",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/by_bus/non_controllables",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_by_bus_non_controllables",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/system/non_controllables",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_system_non_controllables",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/in_transit",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_in_transit",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/violations/generic",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_generic_violations",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/anticipated_lanes",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_anticipated_lanes",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/anticipated_in_transit",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_anticipated_in_transit",
    },
    FileRegistryEntry {
        path: "training/forward_passes/statistics/summary",
        layout: FileLayout::Hive {
            partition_by: &["iteration"],
        },
        format: FileFormat::Parquet,
        phase: WritePhase::Statistics,
        schema: "forward_pass_statistics_summary",
    },
];

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use arrow::datatypes::{DataType, Field};

    use std::path::Path;

    use super::*;
    use crate::output::schemas::{OUTPUT_SCHEMAS, schema_entry, with_forward_pass_identity};
    use crate::output::simulation_writer::simulation_family_subpaths;
    use crate::output::statistics::{
        RawLayout, STATISTICS_FAMILIES, StatisticsTree, TableKind, statistics_table_file,
    };
    use crate::validation::structural::input_file_relative_paths;

    #[track_caller]
    fn assert_no_problems(subject: &str, problems: &[String]) {
        assert!(
            problems.is_empty(),
            "{} {subject} problem(s):\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn output_file_paths_are_unique_relative_posix_paths() {
        let mut problems: Vec<String> = Vec::new();
        for (i, entry) in OUTPUT_FILES.iter().enumerate() {
            let path = entry.path;
            if OUTPUT_FILES[..i].iter().any(|earlier| earlier.path == path) {
                problems.push(format!("{path}: repeated"));
            }
            if path.starts_with('/') || path.ends_with('/') {
                problems.push(format!("{path}: starts or ends with `/`"));
            }
            if path.contains('\\') {
                problems.push(format!("{path}: contains `\\`"));
            }
            if path
                .split('/')
                .any(|segment| matches!(segment, "" | "." | ".."))
            {
                problems.push(format!("{path}: has an empty, `.` or `..` segment"));
            }
            if path.contains(['*', '?', '[', ']', '{', '}']) {
                problems.push(format!("{path}: contains a glob character"));
            }
            let extension = match entry.format {
                FileFormat::Parquet => ".parquet",
            };
            let last_segment = path.rsplit('/').next().unwrap_or(path);
            match entry.layout {
                FileLayout::File if !path.ends_with(extension) => {
                    problems.push(format!("{path}: file entry does not end in {extension}"));
                }
                FileLayout::Hive { .. } if last_segment.contains('.') => {
                    problems.push(format!(
                        "{path}: Hive dataset's last segment {last_segment:?} contains `.`"
                    ));
                }
                FileLayout::File | FileLayout::Hive { .. } => {}
            }
        }
        assert_no_problems("OUTPUT_FILES path", &problems);
    }

    #[test]
    fn every_output_file_names_a_registry_schema_and_every_schema_backs_a_file() {
        const EXPECTED_FILE_COUNT: usize = 112;
        let mut problems: Vec<String> = Vec::new();
        if OUTPUT_FILES.len() != EXPECTED_FILE_COUNT {
            problems.push(format!(
                "OUTPUT_FILES has {} rows, expected {EXPECTED_FILE_COUNT}; a written file \
                 added or removed must add or remove its row and update this count",
                OUTPUT_FILES.len()
            ));
        }
        for entry in OUTPUT_FILES {
            let named = OUTPUT_SCHEMAS
                .iter()
                .filter(|schema| schema.name == entry.schema)
                .count();
            if named != 1 {
                problems.push(format!(
                    "{}: schema {:?} matches {named} OUTPUT_SCHEMAS rows, expected 1",
                    entry.path, entry.schema
                ));
            }
        }
        for schema in OUTPUT_SCHEMAS {
            if !OUTPUT_FILES.iter().any(|entry| entry.schema == schema.name) {
                problems.push(format!(
                    "OUTPUT_SCHEMAS row {:?} backs no OUTPUT_FILES entry",
                    schema.name
                ));
            }
        }
        assert_no_problems("OUTPUT_FILES schema", &problems);
    }

    #[test]
    fn simulation_families_are_the_hive_outputs_partitioned_by_scenario_id() {
        let families: BTreeSet<String> = simulation_family_subpaths()
            .map(|subpath| format!("simulation/{subpath}"))
            .collect();
        let mut problems: Vec<String> = Vec::new();
        let mut hive_paths: BTreeSet<String> = BTreeSet::new();
        for entry in OUTPUT_FILES {
            let FileLayout::Hive { partition_by } = entry.layout else {
                continue;
            };
            if !entry.path.starts_with("simulation/")
                && !entry.path.starts_with("training/forward_passes/")
            {
                problems.push(format!(
                    "{}: Hive dataset outside simulation/ and training/forward_passes/",
                    entry.path
                ));
            }
            if !entry.path.starts_with("simulation/") {
                continue;
            }
            hive_paths.insert(entry.path.to_string());
            if partition_by != ["scenario_id"] {
                problems.push(format!(
                    "{}: partitioned by {partition_by:?}, expected [\"scenario_id\"]",
                    entry.path
                ));
            }
            if entry.phase != WritePhase::Simulation {
                problems.push(format!(
                    "{}: Hive dataset in phase {:?}, expected Simulation",
                    entry.path, entry.phase
                ));
            }
        }
        for missing in families.difference(&hive_paths) {
            problems.push(format!("{missing}: simulation family with no Hive entry"));
        }
        for extra in hive_paths.difference(&families) {
            problems.push(format!("{extra}: Hive entry that is no simulation family"));
        }
        assert_no_problems("Hive entry", &problems);
    }

    #[test]
    fn every_simulation_statistics_table_has_one_registry_row_at_its_writer_path() {
        let mut problems: Vec<String> = Vec::new();
        let mut tables = 0;
        for family in STATISTICS_FAMILIES {
            let raw_path = match family.layout {
                RawLayout::ScenarioPartitions => format!("simulation/{}", family.subpath),
                RawLayout::ScenarioRows => format!("simulation/{}.parquet", family.subpath),
            };
            let Some(raw) = unique_file_row(&raw_path, &mut problems) else {
                continue;
            };
            for kind in family.table_kinds() {
                tables += 1;
                let path = statistics_table_file(
                    Path::new(""),
                    StatisticsTree::Simulation,
                    kind,
                    family.subpath,
                    None,
                )
                .iter()
                .map(|part| part.to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
                let schema = match kind {
                    TableKind::Entity | TableKind::Summary => format!("statistics_{}", raw.schema),
                    TableKind::ByBus => format!("statistics_by_bus_{}", raw.schema),
                    TableKind::System => format!("statistics_system_{}", raw.schema),
                };
                let Some(row) = unique_file_row(&path, &mut problems) else {
                    continue;
                };
                if row.layout != FileLayout::File
                    || row.format != FileFormat::Parquet
                    || row.phase != WritePhase::Statistics
                    || row.schema != schema
                {
                    problems.push(format!(
                        "{path}: {row:?}, expected a Parquet File in phase Statistics backed by \
                         {schema:?}"
                    ));
                }
            }
        }
        let statistics_rows = OUTPUT_FILES
            .iter()
            .filter(|row| {
                row.phase == WritePhase::Statistics && row.path.starts_with("simulation/")
            })
            .count();
        if statistics_rows != tables {
            problems.push(format!(
                "{statistics_rows} simulation rows in phase Statistics, expected one per table: \
                 {tables}"
            ));
        }
        assert_no_problems("statistics entry", &problems);
    }

    #[test]
    fn every_forward_statistics_table_has_one_registry_row_at_its_dataset_dir() {
        let mut problems: Vec<String> = Vec::new();
        let mut tables = 0;
        for family in STATISTICS_FAMILIES {
            let raw_path = match family.layout {
                RawLayout::ScenarioPartitions => format!("simulation/{}", family.subpath),
                RawLayout::ScenarioRows => format!("simulation/{}.parquet", family.subpath),
            };
            let Some(raw) = unique_file_row(&raw_path, &mut problems) else {
                continue;
            };
            for kind in family.table_kinds() {
                tables += 1;
                let file = statistics_table_file(
                    Path::new(""),
                    StatisticsTree::ForwardPasses,
                    kind,
                    family.subpath,
                    Some(1),
                );
                let parts: Vec<String> = file
                    .iter()
                    .map(|part| part.to_string_lossy().into_owned())
                    .collect();
                let path = parts[..parts.len() - 2].join("/");
                let schema = match kind {
                    TableKind::Entity => format!("forward_pass_statistics_{}", raw.schema),
                    TableKind::ByBus => format!("forward_pass_statistics_by_bus_{}", raw.schema),
                    TableKind::System => format!("forward_pass_statistics_system_{}", raw.schema),
                    TableKind::Summary => "forward_pass_statistics_summary".to_owned(),
                };
                let Some(row) = unique_file_row(&path, &mut problems) else {
                    continue;
                };
                if row.layout
                    != (FileLayout::Hive {
                        partition_by: &["iteration"],
                    })
                    || row.format != FileFormat::Parquet
                    || row.phase != WritePhase::Statistics
                    || row.schema != schema
                {
                    problems.push(format!(
                        "{path}: {row:?}, expected a Parquet Hive dataset by iteration in phase \
                         Statistics backed by {schema:?}"
                    ));
                }
            }
        }
        let forward_rows = OUTPUT_FILES
            .iter()
            .filter(|row| {
                row.phase == WritePhase::Statistics
                    && row.path.starts_with("training/forward_passes/statistics/")
            })
            .count();
        if forward_rows != tables {
            problems.push(format!(
                "{forward_rows} forward rows in phase Statistics, expected one per table: {tables}"
            ));
        }
        assert_no_problems("forward statistics entry", &problems);
    }

    fn unique_file_row(
        path: &str,
        problems: &mut Vec<String>,
    ) -> Option<&'static FileRegistryEntry> {
        let rows: Vec<&'static FileRegistryEntry> =
            OUTPUT_FILES.iter().filter(|row| row.path == path).collect();
        if let [row] = rows.as_slice() {
            Some(row)
        } else {
            problems.push(format!(
                "{path}: {} OUTPUT_FILES rows, expected 1",
                rows.len()
            ));
            None
        }
    }

    fn check_forward_pass_row(
        row: &FileRegistryEntry,
        partition: &[&str],
        source_schema: &str,
        trailing: &[Field],
        problems: &mut Vec<String>,
    ) {
        let path = row.path;
        match row.layout {
            FileLayout::Hive { partition_by } if partition_by == partition => {}
            layout => problems.push(format!(
                "{path}: layout {layout:?}, expected Hive {partition:?}"
            )),
        }
        if row.phase != WritePhase::Training {
            problems.push(format!("{path}: phase {:?}, expected Training", row.phase));
        }
        let (Some(derived), Some(source)) = (schema_entry(row.schema), schema_entry(source_schema))
        else {
            problems.push(format!(
                "{path}: schema {:?} or its source {source_schema:?} has no OUTPUT_SCHEMAS row",
                row.schema
            ));
            return;
        };
        if derived.metadata_from != Some(source_schema) {
            problems.push(format!(
                "{path}: schema {:?} takes metadata from {:?}, expected {source_schema:?}",
                derived.name, derived.metadata_from
            ));
        }
        let mut expected: Vec<Field> = with_forward_pass_identity(&(source.schema_fn)())
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();
        expected.extend_from_slice(trailing);
        let actual: Vec<Field> = (derived.schema_fn)()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();
        if actual != expected {
            problems.push(format!(
                "{path}: schema {:?} fields {actual:?}, expected the forward-pass identity of \
                 {source_schema:?} then {trailing:?}",
                derived.name
            ));
        }
    }

    #[test]
    fn forward_pass_families_mirror_the_simulation_families() {
        let mut problems: Vec<String> = Vec::new();
        for subpath in simulation_family_subpaths() {
            let simulation = unique_file_row(&format!("simulation/{subpath}"), &mut problems);
            let forward =
                unique_file_row(&format!("training/forward_passes/{subpath}"), &mut problems);
            if let (Some(simulation), Some(forward)) = (simulation, forward) {
                check_forward_pass_row(
                    forward,
                    &["iteration", "forward_pass"],
                    simulation.schema,
                    &[],
                    &mut problems,
                );
            }
        }
        let draw_ids: Vec<Field> = ["inflow_draw_id", "load_draw_id", "ncs_draw_id"]
            .into_iter()
            .map(|name| Field::new(name, DataType::Int32, true))
            .collect();
        for (subpath, source_schema, trailing) in [
            ("paths", "paths", draw_ids.as_slice()),
            ("summary", "scenario_summary", &[]),
        ] {
            if let Some(row) =
                unique_file_row(&format!("training/forward_passes/{subpath}"), &mut problems)
            {
                check_forward_pass_row(row, &["iteration"], source_schema, trailing, &mut problems);
            }
        }
        assert_no_problems("forward-pass entry", &problems);
    }

    fn lies_under_a_case_input_directory(path: &str) -> bool {
        let first_segment = path.split('/').next();
        input_file_relative_paths()
            .filter_map(|input| input.split_once('/').map(|(directory, _)| directory))
            .any(|directory| Some(directory) == first_segment)
    }

    #[test]
    fn no_output_file_lies_under_a_case_input_directory() {
        assert!(
            lies_under_a_case_input_directory("system/hydro_energy_productivity.parquet"),
            "the case-input directory guard must flag a case input path"
        );
        let problems: Vec<String> = OUTPUT_FILES
            .iter()
            .filter(|entry| lies_under_a_case_input_directory(entry.path))
            .map(|entry| format!("{}: lies under a case-input directory", entry.path))
            .collect();
        assert_no_problems("case-input directory", &problems);
    }
}
