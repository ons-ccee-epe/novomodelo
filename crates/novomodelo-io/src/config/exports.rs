//! Export flag configuration for `config.json → exports`.

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::LoadError;

/// Export flags controlling which outputs are written to disk
/// (`config.json → exports`).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExportsConfig {
    /// Store the trial state of each row the run adds, under every selection
    /// method, and write the stored states to the policy checkpoint. Each row
    /// pool that receives rows stores the states of its own rows, at its own
    /// state dimension: the first stage's pool, which keeps every state, and
    /// the pool of each stage strictly between the first and the last, which
    /// under `level1` with `lookback_iterations` keeps only the states inside
    /// the window. A `level1` run stores and writes the states of the pools it
    /// selects whether or not this is set, since a resume reads them. Storing
    /// the states changes no result of the run; the policy then marks its
    /// rows `scored`, which a later `level1` run that loads it selects like
    /// its own rows.
    pub states: bool,

    /// Export stochastic preprocessing artifacts to `output/stochastic/`.
    pub stochastic: bool,

    /// Export the per-sampled-point computed-FPHA fit-deviation table to
    /// `output/hydro_models/fpha_deviation_points.parquet`.
    ///
    /// Opt-in (default `false`) purely for size: it emits one row per
    /// `(hydro, stage, V, Q)` grid point at spillage = 0. Off ⇒ no file and a
    /// byte-identical run; the table is additive and never enters the parity
    /// hash. The values are deterministic (a pure function of geometry + config),
    /// so the file is reproducible when emitted.
    pub fpha_deviation_points: bool,

    /// Prices of the simulation LP written to the simulation output: row duals
    /// and column-bound reduced costs, chosen by family. Absent is `default`.
    pub duals: DualsExportConfig,
}

/// Dual and reduced-cost families written by the simulation
/// (`config.json → exports.duals`), keyed by `method`.
// `default` and `all` are empty struct variants, not unit variants: serde ignores
// `deny_unknown_fields` on an internally tagged unit variant, so `families` under them
// would pass unread.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DualsExportConfig {
    /// `water_balance`, `travel_time`, `load_balance`, `anticipated_dispatch`
    /// and `line_flow_bounds`.
    Default {},
    /// The listed families.
    Selected {
        /// Families to write, at least one, each listed once.
        families: Vec<DualFamily>,
    },
    /// Every family.
    All {},
}

impl Default for DualsExportConfig {
    fn default() -> Self {
        Self::Default {}
    }
}

/// One family of simulation LP prices. Row families follow the order the LP
/// allocates them; the `*_bounds` families are reduced costs of column bounds.
/// The water value and the spot price are written whatever is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DualFamily {
    /// Water-balance rows.
    WaterBalance,
    /// Water travel-time rows.
    TravelTime,
    /// Load-balance rows.
    LoadBalance,
    /// Hydro production-function plane rows.
    Fpha,
    /// Evaporation rows.
    Evaporation,
    /// Minimum-outflow rows.
    MinOutflow,
    /// Maximum-outflow rows.
    MaxOutflow,
    /// Per-cell minimum-turbined-flow rows.
    MinTurbine,
    /// Per-cell minimum-generation rows.
    MinGeneration,
    /// Plant minimum-turbined-flow rows.
    PlantMinTurbine,
    /// Plant minimum-generation rows.
    PlantMinGeneration,
    /// Plant maximum-turbined-flow rows.
    PlantMaxTurbine,
    /// Plant maximum-generation rows.
    PlantMaxGeneration,
    /// Reservoir filling-target rows.
    FillingTarget,
    /// Filled-reservoir minimum-storage rows.
    FilledMinStorageFloor,
    /// Anticipated-dispatch rows.
    AnticipatedDispatch,
    /// Generic-constraint rows.
    GenericConstraint,
    /// Future-cost cut rows.
    Cuts,
    /// Line flow bounds, both directions.
    LineFlowBounds,
    /// End-of-stage storage bounds.
    StorageBounds,
    /// Thermal generation bounds.
    ThermalGenerationBounds,
    /// Per-cell turbined-flow bounds.
    CellTurbineBounds,
}

impl DualFamily {
    /// Every family, in declaration order.
    pub const ALL: [Self; 22] = [
        Self::WaterBalance,
        Self::TravelTime,
        Self::LoadBalance,
        Self::Fpha,
        Self::Evaporation,
        Self::MinOutflow,
        Self::MaxOutflow,
        Self::MinTurbine,
        Self::MinGeneration,
        Self::PlantMinTurbine,
        Self::PlantMinGeneration,
        Self::PlantMaxTurbine,
        Self::PlantMaxGeneration,
        Self::FillingTarget,
        Self::FilledMinStorageFloor,
        Self::AnticipatedDispatch,
        Self::GenericConstraint,
        Self::Cuts,
        Self::LineFlowBounds,
        Self::StorageBounds,
        Self::ThermalGenerationBounds,
        Self::CellTurbineBounds,
    ];

    /// The families of [`DualsExportConfig::Default`].
    pub const DEFAULT: [Self; 5] = [
        Self::WaterBalance,
        Self::TravelTime,
        Self::LoadBalance,
        Self::AnticipatedDispatch,
        Self::LineFlowBounds,
    ];
}

impl DualsExportConfig {
    /// The families this selection writes.
    #[must_use]
    pub fn families(&self) -> BTreeSet<DualFamily> {
        match self {
            Self::Default {} => DualFamily::DEFAULT.into_iter().collect(),
            Self::Selected { families } => families.iter().copied().collect(),
            Self::All {} => DualFamily::ALL.into_iter().collect(),
        }
    }
}

impl ExportsConfig {
    pub(crate) fn check_duals(&self, config_path: &Path) -> Result<(), LoadError> {
        let DualsExportConfig::Selected { families } = &self.duals else {
            return Ok(());
        };
        let refuse = |message: String| {
            Err(LoadError::SchemaError {
                path: config_path.to_path_buf(),
                field: "exports.duals.families".to_string(),
                message,
            })
        };
        if families.is_empty() {
            return refuse(
                "families must list at least one family; use method \"default\" for the \
                 default families"
                    .to_string(),
            );
        }
        let mut seen = BTreeSet::new();
        for family in families {
            if !seen.insert(family) {
                return refuse(format!("family {family:?} is listed more than once"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{DualFamily, DualsExportConfig};

    #[test]
    fn default_families_are_a_subset_of_all_and_each_family_is_listed_once() {
        let all = DualsExportConfig::All {}.families();
        assert_eq!(all.len(), DualFamily::ALL.len());
        assert!(DualsExportConfig::Default {}.families().is_subset(&all));
        assert_eq!(
            DualsExportConfig::Default {}.families().len(),
            DualFamily::DEFAULT.len()
        );
    }

    #[test]
    fn family_names_are_the_snake_case_config_names() {
        let names: Vec<String> = DualFamily::ALL
            .iter()
            .map(|f| {
                serde_json::to_value(f)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_eq!(
            names,
            [
                "water_balance",
                "travel_time",
                "load_balance",
                "fpha",
                "evaporation",
                "min_outflow",
                "max_outflow",
                "min_turbine",
                "min_generation",
                "plant_min_turbine",
                "plant_min_generation",
                "plant_max_turbine",
                "plant_max_generation",
                "filling_target",
                "filled_min_storage_floor",
                "anticipated_dispatch",
                "generic_constraint",
                "cuts",
                "line_flow_bounds",
                "storage_bounds",
                "thermal_generation_bounds",
                "cell_turbine_bounds",
            ]
        );
    }
}
