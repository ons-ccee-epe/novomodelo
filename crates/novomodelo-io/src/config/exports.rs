//! Export flag configuration for `config.json → exports`.

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::LoadError;
use crate::config::{StoppingRuleConfig, TrainingConfig};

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

impl ExportsConfig {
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

    use super::IterationSelection;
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
}
