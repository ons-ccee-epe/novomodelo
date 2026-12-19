//! Export flag configuration for `config.json → exports`.

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::LoadError;
use crate::config::{SimulationConfig, StoppingRuleConfig, TrainingConfig};
use crate::schema_reason::SchemaReason;
use crate::schema_reason::config::ConfigReason;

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

    /// Export the forward passes of the selected training iterations. Absent
    /// or `null` exports none. Requires `training.enabled`.
    pub forward_passes: Option<ForwardPassesExportConfig>,

    /// Duals to export, keyed by `method`. Absent selects `default`;
    /// `selected` and `all` require `simulation.enabled` or
    /// `exports.forward_passes`.
    pub duals: DualsExportConfig,
    /// Write cross-scenario statistics of the selected phases. Absent or
    /// `null` writes none.
    pub statistics: Option<StatisticsExportConfig>,
}

/// Forward-pass export settings (`config.json → exports.forward_passes`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ForwardPassesExportConfig {
    /// Training iterations whose forward passes are exported. An iteration the
    /// run does not reach, because it stops earlier, is absent from the export.
    pub iterations: IterationSelection,
}

/// Statistics export settings (`config.json → exports.statistics`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct StatisticsExportConfig {
    /// Write the simulation statistics to `simulation/statistics/`.
    pub simulation: bool,

    /// Write the statistics of each exported forward-pass iteration to
    /// `training/forward_passes/statistics/`.
    pub forward_passes: bool,
}

/// Training-iteration selection, keyed by `method`. Iterations count from 1.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum IterationSelection {
    /// The last `count` iterations the run completes.
    Last {
        /// Number of iterations, at least 1.
        count: u32,
    },
    /// Every `interval_iterations`-th iteration: iterations
    /// `interval_iterations`, `2 * interval_iterations`, and so on.
    Every {
        /// Spacing between exported iterations, at least 1.
        interval_iterations: u32,
    },
    /// The listed iterations.
    List {
        /// Iteration numbers in strictly increasing order, each from 1 up to
        /// the largest `iteration_limit` in `training.stopping_rules`.
        values: Vec<u32>,
    },
}

/// Dual export settings (`config.json → exports.duals`), keyed by `method`. The
/// water value, the bus price, the in-transit water, the anticipated thermal, the
/// exchange and the generic constraints are written under every method.
// `default` and `all` are empty struct variants, not unit variants: serde ignores
// `deny_unknown_fields` on an internally tagged unit variant, so `families` under them
// would pass unread.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DualsExportConfig {
    /// No family.
    Default {},
    /// The listed families.
    Selected {
        /// Families to export, each listed once; at least one.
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

impl DualsExportConfig {
    /// Whether this setting exports `family`.
    #[must_use]
    pub fn exports(&self, family: DualFamily) -> bool {
        match self {
            Self::Default {} => false,
            Self::Selected { families } => families.contains(&family),
            Self::All {} => true,
        }
    }
}

/// A family of duals, named after the entity it prices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DualFamily {
    /// Minimum and maximum outflow of the hydro plants.
    HydroOutflow,
    /// Minimum and maximum turbined flow of the hydro plants and their cells.
    HydroTurbined,
    /// Minimum and maximum generation of the hydro plants and their cells.
    HydroGeneration,
    /// Storage bounds of the hydro plants and the minimum-storage floor of a
    /// filled reservoir.
    HydroStorage,
    /// Evaporation of the hydro plants.
    HydroEvaporation,
    /// Reservoir filling targets.
    FillingTarget,
    /// Generation bounds of the thermal plants.
    ThermalGeneration,
    /// The production-function planes of the hydro plants that bind.
    FphaActivePlanes,
    /// The weight of each piece of the future-cost function.
    CutWeights,
}

impl DualFamily {
    pub(crate) const ALL: [Self; 9] = [
        Self::HydroOutflow,
        Self::HydroTurbined,
        Self::HydroGeneration,
        Self::HydroStorage,
        Self::HydroEvaporation,
        Self::FillingTarget,
        Self::ThermalGeneration,
        Self::FphaActivePlanes,
        Self::CutWeights,
    ];

    /// The family's name in `exports.duals.families`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::HydroOutflow => "hydro_outflow",
            Self::HydroTurbined => "hydro_turbined",
            Self::HydroGeneration => "hydro_generation",
            Self::HydroStorage => "hydro_storage",
            Self::HydroEvaporation => "hydro_evaporation",
            Self::FillingTarget => "filling_target",
            Self::ThermalGeneration => "thermal_generation",
            Self::FphaActivePlanes => "fpha_active_planes",
            Self::CutWeights => "cut_weights",
        }
    }
}

impl ExportsConfig {
    pub(crate) fn check_duals(
        &self,
        simulation: &SimulationConfig,
        config_path: &Path,
    ) -> Result<(), LoadError> {
        let refuse = |field: &str, reason: ConfigReason| {
            Err(LoadError::SchemaError {
                path: config_path.to_path_buf(),
                field: field.to_string(),
                reason: SchemaReason::Config(reason),
            })
        };
        match &self.duals {
            DualsExportConfig::Selected { .. } | DualsExportConfig::All {}
                if !simulation.enabled && self.forward_passes.is_none() =>
            {
                refuse("exports.duals", ConfigReason::DualsExportWithoutOutput)
            }
            DualsExportConfig::Selected { families } => check_family_list(families)
                .map_or(Ok(()), |reason| refuse("exports.duals.families", reason)),
            DualsExportConfig::Default {} | DualsExportConfig::All {} => Ok(()),
        }
    }

    pub(crate) fn check_forward_passes(
        &self,
        training: &TrainingConfig,
        config_path: &Path,
    ) -> Result<(), LoadError> {
        let Some(forward_passes) = &self.forward_passes else {
            return Ok(());
        };
        let refuse = |field: &str, reason: ConfigReason| {
            Err(LoadError::SchemaError {
                path: config_path.to_path_buf(),
                field: field.to_string(),
                reason: SchemaReason::Config(reason),
            })
        };
        if !training.enabled {
            return refuse(
                "exports.forward_passes",
                ConfigReason::ForwardPassExportWithoutTraining,
            );
        }
        match &forward_passes.iterations {
            IterationSelection::Last { count: 0 } => refuse(
                "exports.forward_passes.iterations.count",
                ConfigReason::IterationCountZero,
            ),
            IterationSelection::Every {
                interval_iterations: 0,
            } => refuse(
                "exports.forward_passes.iterations.interval_iterations",
                ConfigReason::IterationIntervalZero,
            ),
            IterationSelection::List { values } => {
                check_iteration_list(values, largest_iteration_limit(training))
                    .map_or(Ok(()), |reason| {
                        refuse("exports.forward_passes.iterations.values", reason)
                    })
            }
            IterationSelection::Last { .. } | IterationSelection::Every { .. } => Ok(()),
        }
    }

    pub(crate) fn check_statistics(
        &self,
        simulation: &SimulationConfig,
        config_path: &Path,
    ) -> Result<(), LoadError> {
        let Some(statistics) = &self.statistics else {
            return Ok(());
        };
        let refuse = |field: &str, reason: ConfigReason| {
            Err(LoadError::SchemaError {
                path: config_path.to_path_buf(),
                field: field.to_string(),
                reason: SchemaReason::Config(reason),
            })
        };
        if statistics.forward_passes && self.forward_passes.is_none() {
            return refuse(
                "exports.statistics.forward_passes",
                ConfigReason::StatisticsForwardPassesWithoutExport,
            );
        }
        if statistics.simulation && !simulation.enabled {
            return refuse(
                "exports.statistics.simulation",
                ConfigReason::StatisticsSimulationWithoutSimulation,
            );
        }
        Ok(())
    }
}

fn largest_iteration_limit(training: &TrainingConfig) -> Option<u32> {
    training
        .stopping_rules
        .iter()
        .flatten()
        .filter_map(|rule| match rule {
            StoppingRuleConfig::IterationLimit { limit } => Some(*limit),
            _ => None,
        })
        .max()
}

fn check_family_list(families: &[DualFamily]) -> Option<ConfigReason> {
    if families.is_empty() {
        return Some(ConfigReason::DualFamilyListEmpty);
    }
    let mut seen = BTreeSet::new();
    families
        .iter()
        .find(|family| !seen.insert(**family))
        .map(|repeated| ConfigReason::DualFamilyListedTwice {
            family: repeated.name(),
        })
}

fn check_iteration_list(values: &[u32], largest_limit: Option<u32>) -> Option<ConfigReason> {
    if values.is_empty() {
        return Some(ConfigReason::IterationListEmpty);
    }
    if values.contains(&0) {
        return Some(ConfigReason::IterationListHoldsZero);
    }
    let mut seen = BTreeSet::new();
    if let Some(&iteration) = values.iter().find(|value| !seen.insert(**value)) {
        return Some(ConfigReason::IterationListedTwice { iteration });
    }
    if let Some((&earlier, &later)) = values
        .iter()
        .zip(&values[1..])
        .find(|(earlier, later)| earlier > later)
    {
        return Some(ConfigReason::IterationListNotIncreasing { earlier, later });
    }
    match (largest_limit, values.last()) {
        (Some(limit), Some(&iteration)) if iteration > limit => {
            Some(ConfigReason::IterationAboveLimit { iteration, limit })
        }
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use std::path::Path;

    use super::{DualFamily, DualsExportConfig, IterationSelection, StatisticsExportConfig};
    use crate::LoadError;
    use crate::config::{Config, validate_config};
    use crate::schema_reason::SchemaReason;
    use crate::schema_reason::config::ConfigReason;

    fn config_json(training_enabled: bool, forward_passes: Option<&str>) -> String {
        let exports = forward_passes.map_or_else(String::new, |selection| {
            format!(r#", "exports": {{"forward_passes": {{"iterations": {selection}}}}}"#)
        });
        format!(
            r#"{{"training": {{"enabled": {training_enabled}, "selection": {{"method": "sampled", "forward_passes": 2}}, "stopping_rules": [{{"type": "iteration_limit", "limit": 5}}]}}{exports}}}"#
        )
    }

    fn parse_statistics(statistics: &str) -> Result<Config, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"training": {{"selection": {{"method": "sampled", "forward_passes": 2}}, "stopping_rules": [{{"type": "iteration_limit", "limit": 5}}]}}, "exports": {{"statistics": {statistics}}}}}"#
        ))
    }

    fn load_statistics(
        simulation_enabled: bool,
        forward_export: bool,
        statistics: &str,
    ) -> Result<(), LoadError> {
        let forward_passes = if forward_export {
            r#""forward_passes": {"iterations": {"method": "last", "count": 1}}, "#
        } else {
            ""
        };
        let json = format!(
            r#"{{"training": {{"selection": {{"method": "sampled", "forward_passes": 2}}, "stopping_rules": [{{"type": "iteration_limit", "limit": 5}}]}}, "simulation": {{"enabled": {simulation_enabled}}}, "exports": {{{forward_passes}"statistics": {statistics}}}}}"#
        );
        let config: Config = serde_json::from_str(&json).unwrap();
        validate_config(&config, Path::new("config.json"))
    }

    fn assert_schema_refusal<T: std::fmt::Debug>(
        result: Result<T, LoadError>,
        field: &str,
        expected: ConfigReason,
    ) {
        match result {
            Err(LoadError::SchemaError {
                field: got_field,
                reason,
                ..
            }) => {
                assert_eq!(got_field, field, "reason: {reason}");
                assert_eq!(reason, SchemaReason::Config(expected));
            }
            other => panic!("expected SchemaError on {field}, got {other:?}"),
        }
    }

    fn load(training_enabled: bool, selection: Option<&str>) -> Result<Config, LoadError> {
        let config: Config =
            serde_json::from_str(&config_json(training_enabled, selection)).unwrap();
        validate_config(&config, Path::new("config.json")).map(|()| config)
    }

    fn parsed_selection(selection: &str) -> IterationSelection {
        load(true, Some(selection))
            .unwrap()
            .exports
            .forward_passes
            .unwrap()
            .iterations
    }

    fn assert_refused(
        training_enabled: bool,
        selection: &str,
        field: &str,
        expected: ConfigReason,
    ) {
        assert_schema_refusal(load(training_enabled, Some(selection)), field, expected);
    }

    #[test]
    fn each_selection_method_parses_its_fields() {
        let rows = [
            (
                r#"{"method": "last", "count": 3}"#,
                IterationSelection::Last { count: 3 },
            ),
            (
                r#"{"method": "every", "interval_iterations": 2}"#,
                IterationSelection::Every {
                    interval_iterations: 2,
                },
            ),
            (
                r#"{"method": "list", "values": [1, 4]}"#,
                IterationSelection::List { values: vec![1, 4] },
            ),
        ];
        for (json, expected) in rows {
            assert_eq!(parsed_selection(json), expected, "selection {json}");
        }
    }

    #[test]
    fn an_absent_statistics_key_exports_no_statistics() {
        let config: Config = serde_json::from_str(&config_json(true, None)).unwrap();
        assert_eq!(config.exports.statistics, None);
    }

    #[test]
    fn a_statistics_key_parses_its_two_flags() {
        let config = parse_statistics(r#"{"simulation": true, "forward_passes": false}"#).unwrap();
        assert_eq!(
            config.exports.statistics,
            Some(StatisticsExportConfig {
                simulation: true,
                forward_passes: false
            })
        );
    }

    #[test]
    fn an_empty_statistics_object_sets_both_flags_false() {
        let config = parse_statistics("{}").unwrap();
        assert_eq!(
            config.exports.statistics,
            Some(StatisticsExportConfig {
                simulation: false,
                forward_passes: false
            })
        );
    }

    #[test]
    fn a_statistics_field_outside_the_two_flags_is_refused_at_parse() {
        let error = parse_statistics(r#"{"simulation": true, "memory_budget_mb": 512}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("memory_budget_mb"), "{error}");
    }

    #[test]
    fn forward_pass_statistics_without_the_export_are_refused() {
        assert_schema_refusal(
            load_statistics(true, false, r#"{"forward_passes": true}"#),
            "exports.statistics.forward_passes",
            ConfigReason::StatisticsForwardPassesWithoutExport,
        );
    }

    #[test]
    fn simulation_statistics_without_a_simulation_are_refused() {
        assert_schema_refusal(
            load_statistics(false, false, r#"{"simulation": true}"#),
            "exports.statistics.simulation",
            ConfigReason::StatisticsSimulationWithoutSimulation,
        );
    }

    #[test]
    fn statistics_flags_with_their_phases_load() {
        load_statistics(
            true,
            true,
            r#"{"simulation": true, "forward_passes": true}"#,
        )
        .unwrap();
    }

    #[test]
    fn false_statistics_flags_need_no_phase() {
        load_statistics(
            false,
            false,
            r#"{"simulation": false, "forward_passes": false}"#,
        )
        .unwrap();
    }

    #[test]
    fn absent_key_exports_no_forward_passes() {
        assert_eq!(load(true, None).unwrap().exports.forward_passes, None);
    }

    #[test]
    fn null_key_exports_no_forward_passes() {
        let json = r#"{"training": {"selection": {"method": "sampled", "forward_passes": 2}, "stopping_rules": [{"type": "iteration_limit", "limit": 5}]}, "exports": {"forward_passes": null}}"#;
        let config: Config = serde_json::from_str(json).unwrap();
        validate_config(&config, Path::new("config.json")).unwrap();
        assert_eq!(config.exports.forward_passes, None);
    }

    #[test]
    fn counts_and_intervals_above_the_iteration_limit_are_accepted() {
        assert!(load(true, Some(r#"{"method": "last", "count": 50}"#)).is_ok());
        assert!(
            load(
                true,
                Some(r#"{"method": "every", "interval_iterations": 50}"#)
            )
            .is_ok()
        );
        assert!(load(true, Some(r#"{"method": "list", "values": [5]}"#)).is_ok());
    }

    #[test]
    fn a_run_that_does_not_train_refuses_the_key() {
        assert_refused(
            false,
            r#"{"method": "last", "count": 3}"#,
            "exports.forward_passes",
            ConfigReason::ForwardPassExportWithoutTraining,
        );
    }

    #[test]
    fn a_zero_count_is_refused() {
        assert_refused(
            true,
            r#"{"method": "last", "count": 0}"#,
            "exports.forward_passes.iterations.count",
            ConfigReason::IterationCountZero,
        );
    }

    #[test]
    fn a_zero_interval_is_refused() {
        assert_refused(
            true,
            r#"{"method": "every", "interval_iterations": 0}"#,
            "exports.forward_passes.iterations.interval_iterations",
            ConfigReason::IterationIntervalZero,
        );
    }

    #[test]
    fn an_empty_list_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": []}"#,
            "exports.forward_passes.iterations.values",
            ConfigReason::IterationListEmpty,
        );
    }

    #[test]
    fn a_list_holding_zero_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [0, 2]}"#,
            "exports.forward_passes.iterations.values",
            ConfigReason::IterationListHoldsZero,
        );
    }

    #[test]
    fn a_repeated_list_value_is_refused_by_value() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [3, 1, 3]}"#,
            "exports.forward_passes.iterations.values",
            ConfigReason::IterationListedTwice { iteration: 3 },
        );
    }

    #[test]
    fn a_list_out_of_increasing_order_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [4, 2]}"#,
            "exports.forward_passes.iterations.values",
            ConfigReason::IterationListNotIncreasing {
                earlier: 4,
                later: 2,
            },
        );
    }

    #[test]
    fn a_list_value_above_the_largest_iteration_limit_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [2, 6]}"#,
            "exports.forward_passes.iterations.values",
            ConfigReason::IterationAboveLimit {
                iteration: 6,
                limit: 5,
            },
        );
    }

    #[test]
    fn the_largest_of_several_iteration_limits_bounds_the_list() {
        let json = r#"{"training": {"selection": {"method": "sampled", "forward_passes": 2}, "stopping_rules": [{"type": "iteration_limit", "limit": 5}, {"type": "iteration_limit", "limit": 8}]}, "exports": {"forward_passes": {"iterations": {"method": "list", "values": [8]}}}}"#;
        let config: Config = serde_json::from_str(json).unwrap();
        validate_config(&config, Path::new("config.json")).unwrap();
    }

    #[test]
    fn an_unknown_method_is_refused_at_parse() {
        let json = config_json(true, Some(r#"{"method": "latest", "count": 1}"#));
        assert!(serde_json::from_str::<Config>(&json).is_err());
    }

    #[test]
    fn a_field_of_another_method_is_refused_at_parse() {
        let json = config_json(true, Some(r#"{"method": "every", "count": 2}"#));
        assert!(serde_json::from_str::<Config>(&json).is_err());
    }

    #[test]
    fn a_missing_method_field_is_refused_at_parse() {
        let json = config_json(true, Some(r#"{"method": "list"}"#));
        assert!(serde_json::from_str::<Config>(&json).is_err());
    }

    fn duals_config_json(simulation_enabled: bool, duals: Option<&str>) -> String {
        let exports = duals.map_or_else(String::new, |duals| {
            format!(r#", "exports": {{"duals": {duals}}}"#)
        });
        format!(
            r#"{{"training": {{"selection": {{"method": "sampled", "forward_passes": 2}}, "stopping_rules": [{{"type": "iteration_limit", "limit": 5}}]}}, "simulation": {{"enabled": {simulation_enabled}}}{exports}}}"#
        )
    }

    fn load_duals(simulation_enabled: bool, duals: Option<&str>) -> Result<Config, LoadError> {
        let config: Config =
            serde_json::from_str(&duals_config_json(simulation_enabled, duals)).unwrap();
        validate_config(&config, Path::new("config.json")).map(|()| config)
    }

    fn assert_duals_refused(
        simulation_enabled: bool,
        duals: &str,
        field: &str,
        expected: ConfigReason,
    ) {
        match load_duals(simulation_enabled, Some(duals)) {
            Err(LoadError::SchemaError {
                field: got_field,
                reason,
                ..
            }) => {
                assert_eq!(got_field, field);
                assert_eq!(reason, SchemaReason::Config(expected));
            }
            other => panic!("expected SchemaError on {field}, got {other:?}"),
        }
    }

    #[test]
    fn absent_duals_key_selects_the_default_families() {
        for simulation_enabled in [true, false] {
            let duals = load_duals(simulation_enabled, None).unwrap().exports.duals;
            assert_eq!(duals, DualsExportConfig::Default {});
        }
    }

    #[test]
    fn default_duals_export_no_family() {
        let duals = DualsExportConfig::Default {};
        for family in DualFamily::ALL {
            assert!(!duals.exports(family), "{family:?}");
        }
    }

    #[test]
    fn each_duals_method_parses() {
        assert_eq!(
            load_duals(true, Some(r#"{"method": "default"}"#))
                .unwrap()
                .exports
                .duals,
            DualsExportConfig::Default {}
        );
        assert_eq!(
            load_duals(true, Some(r#"{"method": "all"}"#))
                .unwrap()
                .exports
                .duals,
            DualsExportConfig::All {}
        );
        assert_eq!(
            load_duals(
                true,
                Some(
                    r#"{"method": "selected", "families": ["fpha_active_planes", "cut_weights"]}"#
                )
            )
            .unwrap()
            .exports
            .duals,
            DualsExportConfig::Selected {
                families: vec![DualFamily::FphaActivePlanes, DualFamily::CutWeights]
            }
        );
        for family in DualFamily::ALL {
            let duals = format!(
                r#"{{"method": "selected", "families": ["{}"]}}"#,
                family.name()
            );
            assert_eq!(
                load_duals(true, Some(&duals)).unwrap().exports.duals,
                DualsExportConfig::Selected {
                    families: vec![family]
                },
                "{duals}"
            );
        }
        let json = duals_config_json(
            true,
            Some(r#"{"method": "selected", "families": ["travel_time"]}"#),
        );
        assert!(serde_json::from_str::<Config>(&json).is_err());
    }

    #[test]
    fn selected_duals_export_the_listed_families_alone() {
        let duals = DualsExportConfig::Selected {
            families: vec![DualFamily::FphaActivePlanes],
        };
        assert!(duals.exports(DualFamily::FphaActivePlanes));
        assert!(!duals.exports(DualFamily::HydroEvaporation));
        assert!(DualsExportConfig::All {}.exports(DualFamily::HydroTurbined));
    }

    #[test]
    fn default_duals_are_accepted_without_simulation() {
        load_duals(false, Some(r#"{"method": "default"}"#)).unwrap();
    }

    const SELECTED_DUALS: &str = r#"{"method": "selected", "families": ["fpha_active_planes"]}"#;

    #[test]
    fn selected_and_all_duals_are_accepted_with_either_output() {
        for duals in [ALL_DUALS, SELECTED_DUALS] {
            for (simulation_enabled, forward_passes) in [
                (true, None),
                (false, Some(FORWARD_PASSES)),
                (true, Some(FORWARD_PASSES)),
            ] {
                load_both(true, simulation_enabled, forward_passes, Some(duals)).unwrap();
            }
        }
    }

    #[test]
    fn selected_and_all_duals_are_refused_without_simulation() {
        for duals in [ALL_DUALS, SELECTED_DUALS] {
            assert_eq!(
                refused_reason(load_both(true, false, None, Some(duals))),
                (
                    "exports.duals".to_owned(),
                    SchemaReason::Config(ConfigReason::DualsExportWithoutOutput)
                ),
                "{duals}"
            );
        }
    }

    #[test]
    fn an_empty_family_list_is_refused() {
        assert_duals_refused(
            true,
            r#"{"method": "selected", "families": []}"#,
            "exports.duals.families",
            ConfigReason::DualFamilyListEmpty,
        );
    }

    #[test]
    fn a_repeated_family_is_refused_by_its_name() {
        assert_duals_refused(
            true,
            r#"{"method": "selected", "families": ["hydro_outflow", "cut_weights", "hydro_outflow"]}"#,
            "exports.duals.families",
            ConfigReason::DualFamilyListedTwice {
                family: "hydro_outflow",
            },
        );
    }

    #[test]
    fn every_family_name_is_its_config_spelling() {
        for family in DualFamily::ALL {
            assert_eq!(
                serde_json::to_value(family).ok(),
                Some(serde_json::Value::String(family.name().to_string())),
                "{family:?}"
            );
        }
    }

    #[test]
    fn families_under_default_or_all_are_refused_at_parse() {
        for duals in [
            r#"{"method": "default", "families": ["fpha_active_planes"]}"#,
            r#"{"method": "all", "families": ["fpha_active_planes"]}"#,
        ] {
            let json = duals_config_json(true, Some(duals));
            assert!(serde_json::from_str::<Config>(&json).is_err(), "{duals}");
        }
    }

    #[test]
    fn an_unknown_family_or_method_is_refused_at_parse() {
        for duals in [
            r#"{"method": "selected", "families": ["gnl"]}"#,
            r#"{"method": "some"}"#,
            r#"{"method": "selected"}"#,
            "{}",
        ] {
            let json = duals_config_json(true, Some(duals));
            assert!(serde_json::from_str::<Config>(&json).is_err(), "{duals}");
        }
    }

    const FORWARD_PASSES: &str = r#"{"iterations": {"method": "list", "values": [2]}}"#;
    const ALL_DUALS: &str = r#"{"method": "all"}"#;

    fn load_both(
        training_enabled: bool,
        simulation_enabled: bool,
        forward_passes: Option<&str>,
        duals: Option<&str>,
    ) -> Result<Config, LoadError> {
        let exports: Vec<String> = [("forward_passes", forward_passes), ("duals", duals)]
            .into_iter()
            .filter_map(|(key, value)| value.map(|value| format!(r#""{key}": {value}"#)))
            .collect();
        let json = format!(
            r#"{{"training": {{"enabled": {training_enabled}, "selection": {{"method": "sampled", "forward_passes": 2}}, "stopping_rules": [{{"type": "iteration_limit", "limit": 5}}]}}, "simulation": {{"enabled": {simulation_enabled}}}, "exports": {{{}}}}}"#,
            exports.join(", ")
        );
        let config: Config = serde_json::from_str(&json).unwrap();
        validate_config(&config, Path::new("config.json")).map(|()| config)
    }

    fn refused_reason(result: Result<Config, LoadError>) -> (String, SchemaReason) {
        match result {
            Err(LoadError::SchemaError { field, reason, .. }) => (field, reason),
            other => panic!("expected a SchemaError, got {other:?}"),
        }
    }

    fn refused_field(result: Result<Config, LoadError>) -> String {
        refused_reason(result).0
    }

    #[test]
    fn both_export_keys_together_keep_each_setting() {
        let config = load_both(
            true,
            true,
            Some(FORWARD_PASSES),
            Some(r#"{"method": "selected", "families": ["cut_weights"]}"#),
        )
        .unwrap();
        assert_eq!(
            config.exports.forward_passes.unwrap().iterations,
            IterationSelection::List { values: vec![2] }
        );
        assert_eq!(
            config.exports.duals,
            DualsExportConfig::Selected {
                families: vec![DualFamily::CutWeights]
            }
        );
    }

    #[test]
    fn a_training_only_run_exports_the_forward_passes_under_the_default_duals() {
        for duals in [None, Some(r#"{"method": "default"}"#)] {
            let config = load_both(true, false, Some(FORWARD_PASSES), duals).unwrap();
            assert!(config.exports.forward_passes.is_some());
            assert_eq!(config.exports.duals, DualsExportConfig::Default {});
        }
    }

    #[test]
    fn every_duals_method_leaves_the_forward_pass_rules_unchanged() {
        for duals in [None, Some(r#"{"method": "default"}"#), Some(ALL_DUALS)] {
            assert_eq!(
                refused_field(load_both(false, true, Some(FORWARD_PASSES), duals)),
                "exports.forward_passes",
                "{duals:?}"
            );
            assert_eq!(
                refused_field(load_both(
                    true,
                    true,
                    Some(r#"{"iterations": {"method": "last", "count": 0}}"#),
                    duals
                )),
                "exports.forward_passes.iterations.count",
                "{duals:?}"
            );
        }
    }
}
