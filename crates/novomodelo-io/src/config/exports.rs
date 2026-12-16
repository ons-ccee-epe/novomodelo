//! Export flag configuration for `config.json → exports`.

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::LoadError;
use crate::config::{SimulationConfig, StoppingRuleConfig, TrainingConfig};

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

    /// Simulation duals to export, keyed by `method`. Absent selects
    /// `default`; `selected` and `all` require `simulation.enabled`.
    pub duals: DualsExportConfig,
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

/// Simulation dual export settings (`config.json → exports.duals`), keyed by
/// `method`.
// `default` and `all` are empty struct variants, not unit variants: serde ignores
// `deny_unknown_fields` on an internally tagged unit variant, so `families` under them
// would pass unread.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DualsExportConfig {
    /// The default families: `water_balance`, `load_balance`, `travel_time`,
    /// `anticipated_dispatch` and `exchange_benefit`.
    Default {},
    /// The default families and the listed ones.
    Selected {
        /// Families to export beside the default ones, each listed once; at
        /// least one.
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
            Self::Default {} => DualFamily::DEFAULT.contains(&family),
            Self::Selected { families } => {
                DualFamily::DEFAULT.contains(&family) || families.contains(&family)
            }
            Self::All {} => true,
        }
    }
}

/// A family of simulation duals: the duals of one family of LP rows, or the
/// reduced costs of one family of column bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DualFamily {
    /// Water-balance rows (the water value).
    WaterBalance,
    /// Water travel-time rows.
    TravelTime,
    /// Load-balance rows (the marginal cost of demand).
    LoadBalance,
    /// Hydro production-function plane rows.
    Fpha,
    /// Evaporation rows.
    Evaporation,
    /// Minimum-outflow rows.
    MinOutflow,
    /// Maximum-outflow rows.
    MaxOutflow,
    /// Per-cell minimum turbined-flow rows.
    MinTurbine,
    /// Per-cell minimum generation rows.
    MinGeneration,
    /// Plant minimum turbined-flow rows.
    PlantMinTurbine,
    /// Plant minimum generation rows.
    PlantMinGeneration,
    /// Plant maximum turbined-flow rows.
    PlantMaxTurbine,
    /// Plant maximum generation rows.
    PlantMaxGeneration,
    /// Reservoir filling-target rows.
    FillingTarget,
    /// Minimum-storage floor rows of a filled reservoir.
    FilledMinStorageFloor,
    /// The three anticipated-dispatch row families, together.
    AnticipatedDispatch,
    /// Generic constraint rows.
    GenericConstraint,
    /// Rows of the future-cost function.
    Cuts,
    /// Reduced costs of the line flow bounds, direct and reverse (the
    /// exchange benefit).
    ExchangeBenefit,
    /// Reduced costs of the final-storage bounds.
    StorageBounds,
    /// Reduced costs of the thermal generation bounds.
    ThermalGenerationBounds,
    /// Reduced costs of the per-cell turbined-flow bounds.
    CellTurbineBounds,
}

impl DualFamily {
    /// The families an absent `exports.duals`, or `method: default`, exports.
    pub const DEFAULT: [Self; 5] = [
        Self::WaterBalance,
        Self::LoadBalance,
        Self::TravelTime,
        Self::AnticipatedDispatch,
        Self::ExchangeBenefit,
    ];

    /// The family's name in `exports.duals.families`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::WaterBalance => "water_balance",
            Self::TravelTime => "travel_time",
            Self::LoadBalance => "load_balance",
            Self::Fpha => "fpha",
            Self::Evaporation => "evaporation",
            Self::MinOutflow => "min_outflow",
            Self::MaxOutflow => "max_outflow",
            Self::MinTurbine => "min_turbine",
            Self::MinGeneration => "min_generation",
            Self::PlantMinTurbine => "plant_min_turbine",
            Self::PlantMinGeneration => "plant_min_generation",
            Self::PlantMaxTurbine => "plant_max_turbine",
            Self::PlantMaxGeneration => "plant_max_generation",
            Self::FillingTarget => "filling_target",
            Self::FilledMinStorageFloor => "filled_min_storage_floor",
            Self::AnticipatedDispatch => "anticipated_dispatch",
            Self::GenericConstraint => "generic_constraint",
            Self::Cuts => "cuts",
            Self::ExchangeBenefit => "exchange_benefit",
            Self::StorageBounds => "storage_bounds",
            Self::ThermalGenerationBounds => "thermal_generation_bounds",
            Self::CellTurbineBounds => "cell_turbine_bounds",
        }
    }

    fn config_name(self) -> String {
        self.name().to_string()
    }
}

impl ExportsConfig {
    pub(crate) fn check_duals(
        &self,
        simulation: &SimulationConfig,
        config_path: &Path,
    ) -> Result<(), LoadError> {
        let refuse = |field: &str, message: String| {
            Err(LoadError::SchemaError {
                path: config_path.to_path_buf(),
                field: field.to_string(),
                message,
            })
        };
        match &self.duals {
            DualsExportConfig::Selected { .. } | DualsExportConfig::All {}
                if !simulation.enabled =>
            {
                refuse(
                    "exports.duals",
                    "duals are exported only by a run that simulates, but \
                     simulation.enabled is false; set simulation.enabled to true or \
                     remove exports.duals"
                        .to_string(),
                )
            }
            DualsExportConfig::Selected { families } => check_family_list(families)
                .map_or(Ok(()), |message| refuse("exports.duals.families", message)),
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
        let refuse = |field: &str, message: String| {
            Err(LoadError::SchemaError {
                path: config_path.to_path_buf(),
                field: field.to_string(),
                message,
            })
        };
        if !training.enabled {
            return refuse(
                "exports.forward_passes",
                "forward passes are exported only by a run that trains, but \
                 training.enabled is false; set training.enabled to true or remove \
                 exports.forward_passes"
                    .to_string(),
            );
        }
        match &forward_passes.iterations {
            IterationSelection::Last { count: 0 } => refuse(
                "exports.forward_passes.iterations.count",
                "count must be at least 1".to_string(),
            ),
            IterationSelection::Every {
                interval_iterations: 0,
            } => refuse(
                "exports.forward_passes.iterations.interval_iterations",
                "interval_iterations must be at least 1".to_string(),
            ),
            IterationSelection::List { values } => {
                check_iteration_list(values, largest_iteration_limit(training))
                    .map_or(Ok(()), |message| {
                        refuse("exports.forward_passes.iterations.values", message)
                    })
            }
            IterationSelection::Last { .. } | IterationSelection::Every { .. } => Ok(()),
        }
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

fn check_family_list(families: &[DualFamily]) -> Option<String> {
    if families.is_empty() {
        return Some(
            "families is empty; list at least one family, or use method default".to_string(),
        );
    }
    let mut seen = BTreeSet::new();
    families
        .iter()
        .find(|family| !seen.insert(**family))
        .map(|repeated| {
            format!(
                "family {} is listed more than once; list each family once",
                repeated.config_name()
            )
        })
}

fn check_iteration_list(values: &[u32], largest_limit: Option<u32>) -> Option<String> {
    if values.is_empty() {
        return Some("values is empty; list at least one iteration".to_string());
    }
    if values.contains(&0) {
        return Some("iterations start at 1; remove 0 from values".to_string());
    }
    let mut seen = BTreeSet::new();
    if let Some(repeated) = values.iter().find(|value| !seen.insert(**value)) {
        return Some(format!(
            "iteration {repeated} is listed more than once; list each iteration once"
        ));
    }
    if let Some((earlier, later)) = values
        .iter()
        .zip(&values[1..])
        .find(|(earlier, later)| earlier > later)
    {
        return Some(format!(
            "values must be in increasing order, but {later} follows {earlier}; sort the list"
        ));
    }
    match (largest_limit, values.last()) {
        (Some(limit), Some(&last)) if last > limit => Some(format!(
            "iteration {last} is above the largest iteration_limit ({limit}) in \
             training.stopping_rules, so the run never reaches it; remove it or raise \
             the limit"
        )),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use std::path::Path;

    use super::{DualFamily, DualsExportConfig, IterationSelection};
    use crate::LoadError;
    use crate::config::{Config, validate_config};

    fn config_json(training_enabled: bool, forward_passes: Option<&str>) -> String {
        let exports = forward_passes.map_or_else(String::new, |selection| {
            format!(r#", "exports": {{"forward_passes": {{"iterations": {selection}}}}}"#)
        });
        format!(
            r#"{{"training": {{"enabled": {training_enabled}, "selection": {{"method": "sampled", "forward_passes": 2}}, "stopping_rules": [{{"type": "iteration_limit", "limit": 5}}]}}{exports}}}"#
        )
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

    fn assert_refused(training_enabled: bool, selection: &str, field: &str, fragments: &[&str]) {
        match load(training_enabled, Some(selection)) {
            Err(LoadError::SchemaError {
                field: got_field,
                message,
                ..
            }) => {
                assert_eq!(got_field, field, "message: {message}");
                for fragment in fragments {
                    assert!(
                        message.contains(fragment),
                        "message {message:?} lacks {fragment:?}"
                    );
                }
            }
            other => panic!("expected SchemaError on {field}, got {other:?}"),
        }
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
            &["training.enabled"],
        );
    }

    #[test]
    fn a_zero_count_is_refused() {
        assert_refused(
            true,
            r#"{"method": "last", "count": 0}"#,
            "exports.forward_passes.iterations.count",
            &["at least 1"],
        );
    }

    #[test]
    fn a_zero_interval_is_refused() {
        assert_refused(
            true,
            r#"{"method": "every", "interval_iterations": 0}"#,
            "exports.forward_passes.iterations.interval_iterations",
            &["at least 1"],
        );
    }

    #[test]
    fn an_empty_list_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": []}"#,
            "exports.forward_passes.iterations.values",
            &["empty"],
        );
    }

    #[test]
    fn a_list_holding_zero_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [0, 2]}"#,
            "exports.forward_passes.iterations.values",
            &["start at 1"],
        );
    }

    #[test]
    fn a_repeated_list_value_is_refused_by_value() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [3, 1, 3]}"#,
            "exports.forward_passes.iterations.values",
            &["more than once", "3"],
        );
    }

    #[test]
    fn a_list_out_of_increasing_order_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [4, 2]}"#,
            "exports.forward_passes.iterations.values",
            &["increasing"],
        );
    }

    #[test]
    fn a_list_value_above_the_largest_iteration_limit_is_refused() {
        assert_refused(
            true,
            r#"{"method": "list", "values": [2, 6]}"#,
            "exports.forward_passes.iterations.values",
            &["6", "5"],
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

    fn assert_duals_refused(simulation_enabled: bool, duals: &str, field: &str, fragment: &str) {
        match load_duals(simulation_enabled, Some(duals)) {
            Err(LoadError::SchemaError {
                field: got_field,
                message,
                ..
            }) => {
                assert_eq!(got_field, field, "message: {message}");
                assert!(
                    message.contains(fragment),
                    "message {message:?} lacks {fragment:?}"
                );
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
    fn default_duals_export_the_water_value_cmo_travel_time_anticipated_and_exchange() {
        let duals = DualsExportConfig::Default {};
        for family in [
            DualFamily::WaterBalance,
            DualFamily::LoadBalance,
            DualFamily::TravelTime,
            DualFamily::AnticipatedDispatch,
            DualFamily::ExchangeBenefit,
        ] {
            assert!(duals.exports(family), "{family:?}");
        }
        for family in [
            DualFamily::Fpha,
            DualFamily::Cuts,
            DualFamily::StorageBounds,
            DualFamily::GenericConstraint,
        ] {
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
                Some(r#"{"method": "selected", "families": ["fpha", "exchange_benefit"]}"#)
            )
            .unwrap()
            .exports
            .duals,
            DualsExportConfig::Selected {
                families: vec![DualFamily::Fpha, DualFamily::ExchangeBenefit]
            }
        );
    }

    #[test]
    fn selected_duals_export_the_default_and_the_listed_families() {
        let duals = DualsExportConfig::Selected {
            families: vec![DualFamily::Fpha],
        };
        assert!(duals.exports(DualFamily::Fpha));
        assert!(
            DualFamily::DEFAULT
                .iter()
                .all(|&family| duals.exports(family))
        );
        assert!(!duals.exports(DualFamily::Evaporation));
        assert!(DualsExportConfig::All {}.exports(DualFamily::CellTurbineBounds));
    }

    #[test]
    fn default_duals_are_accepted_without_simulation() {
        load_duals(false, Some(r#"{"method": "default"}"#)).unwrap();
    }

    #[test]
    fn selected_and_all_duals_are_refused_without_simulation() {
        for duals in [
            r#"{"method": "all"}"#,
            r#"{"method": "selected", "families": ["fpha"]}"#,
        ] {
            assert_duals_refused(false, duals, "exports.duals", "simulation.enabled is false");
        }
    }

    #[test]
    fn an_empty_family_list_is_refused() {
        assert_duals_refused(
            true,
            r#"{"method": "selected", "families": []}"#,
            "exports.duals.families",
            "families is empty",
        );
    }

    #[test]
    fn a_repeated_family_is_refused_by_its_config_name() {
        assert_duals_refused(
            true,
            r#"{"method": "selected", "families": ["travel_time", "fpha", "travel_time"]}"#,
            "exports.duals.families",
            "family travel_time is listed more than once",
        );
    }

    #[test]
    fn every_family_name_is_its_config_spelling() {
        for family in [
            DualFamily::WaterBalance,
            DualFamily::TravelTime,
            DualFamily::LoadBalance,
            DualFamily::Fpha,
            DualFamily::Evaporation,
            DualFamily::MinOutflow,
            DualFamily::MaxOutflow,
            DualFamily::MinTurbine,
            DualFamily::MinGeneration,
            DualFamily::PlantMinTurbine,
            DualFamily::PlantMinGeneration,
            DualFamily::PlantMaxTurbine,
            DualFamily::PlantMaxGeneration,
            DualFamily::FillingTarget,
            DualFamily::FilledMinStorageFloor,
            DualFamily::AnticipatedDispatch,
            DualFamily::GenericConstraint,
            DualFamily::Cuts,
            DualFamily::ExchangeBenefit,
            DualFamily::StorageBounds,
            DualFamily::ThermalGenerationBounds,
            DualFamily::CellTurbineBounds,
        ] {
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
            r#"{"method": "default", "families": ["fpha"]}"#,
            r#"{"method": "all", "families": ["fpha"]}"#,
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

    fn refused_field(result: Result<Config, LoadError>) -> String {
        match result {
            Err(LoadError::SchemaError { field, .. }) => field,
            other => panic!("expected a SchemaError, got {other:?}"),
        }
    }

    #[test]
    fn both_export_keys_together_keep_each_setting() {
        let config = load_both(
            true,
            true,
            Some(FORWARD_PASSES),
            Some(r#"{"method": "selected", "families": ["cuts"]}"#),
        )
        .unwrap();
        assert_eq!(
            config.exports.forward_passes.unwrap().iterations,
            IterationSelection::List { values: vec![2] }
        );
        assert_eq!(
            config.exports.duals,
            DualsExportConfig::Selected {
                families: vec![DualFamily::Cuts]
            }
        );
    }

    #[test]
    fn a_training_only_run_exports_the_forward_passes_with_the_default_duals_alone() {
        for duals in [None, Some(r#"{"method": "default"}"#)] {
            let config = load_both(true, false, Some(FORWARD_PASSES), duals).unwrap();
            assert!(config.exports.forward_passes.is_some());
            assert_eq!(config.exports.duals, DualsExportConfig::Default {});
        }
        assert_eq!(
            refused_field(load_both(
                true,
                false,
                Some(FORWARD_PASSES),
                Some(ALL_DUALS)
            )),
            "exports.duals"
        );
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
