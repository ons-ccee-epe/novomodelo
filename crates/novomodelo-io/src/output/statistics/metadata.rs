//! The `metadata.json` record of one `statistics/` directory.

use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::estimators::{STATISTICS, WeightRegime};
use super::families::EXCLUDED_FAMILIES;
use super::scenarios::ScenarioSet;
use crate::output::OutputError;
use crate::output::atomic::write_json_atomic;
use crate::{SOFTWARE_NAME, SOFTWARE_VERSION};

const FORMAT_VERSION: u32 = 1;
const WEIGHT_COLUMN: &str = "probability";
pub(super) const METADATA_FILE: &str = "metadata.json";

/// Holds no host, thread count or write time, so two writes for one source
/// phase give the same bytes.
#[derive(Debug, Serialize)]
pub(crate) struct StatisticsMetadata {
    /// Version of the whole statistics tree, not of this record alone: the
    /// leading columns of every table, the statistic set and order, the
    /// row-group layout and this record.
    format_version: u32,
    software: &'static str,
    software_version: &'static str,
    source_completed_at: String,
    statistics: Vec<StatisticRecord>,
    excluded_families: Vec<ExclusionRecord>,
    runs: Vec<RunRecord>,
}

#[derive(Debug, Serialize)]
pub(crate) struct StatisticRecord {
    label: &'static str,
    level: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ExclusionRecord {
    pub(crate) name: String,
    pub(crate) reason: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct RunRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    iteration: Option<u64>,
    regime: String,
    std_estimator: String,
    quantile_estimator: String,
    weight_column: String,
    scenarios_used: Vec<i32>,
    absent_families: Vec<String>,
    tables: Vec<TableRecord>,
}

impl RunRecord {
    pub(crate) fn iteration(&self) -> Option<u64> {
        self.iteration
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct TableRecord {
    /// Relative to the output directory, with `/` separators on every platform.
    pub(crate) path: String,
    pub(crate) family: String,
    pub(crate) keys: Vec<String>,
    pub(crate) excluded_columns: Vec<ExclusionRecord>,
    /// Rows in the file, every statistic's row group counted.
    pub(crate) rows: usize,
}

pub(crate) fn run_record(
    set: &ScenarioSet,
    iteration: Option<u64>,
    tables: Vec<TableRecord>,
) -> RunRecord {
    RunRecord {
        iteration,
        regime: match set.regime {
            WeightRegime::Uniform => "uniform",
            WeightRegime::Census => "census",
        }
        .to_owned(),
        std_estimator: set.regime.std_estimator().to_owned(),
        quantile_estimator: set.regime.quantile_estimator().to_owned(),
        weight_column: WEIGHT_COLUMN.to_owned(),
        scenarios_used: set.ids.clone(),
        absent_families: set.absent_families.iter().map(|&f| f.to_owned()).collect(),
        tables,
    }
}

/// `source_completed_at` is the source phase's own `completed_at`, never the clock.
pub(crate) fn statistics_metadata(
    source_completed_at: &str,
    runs: Vec<RunRecord>,
) -> StatisticsMetadata {
    StatisticsMetadata {
        format_version: FORMAT_VERSION,
        software: SOFTWARE_NAME,
        software_version: SOFTWARE_VERSION,
        source_completed_at: source_completed_at.to_owned(),
        statistics: STATISTICS
            .iter()
            .map(|s| StatisticRecord {
                label: s.label,
                level: s.level,
            })
            .collect(),
        excluded_families: EXCLUDED_FAMILIES
            .iter()
            .map(|&(name, reason)| ExclusionRecord {
                name: name.to_owned(),
                reason: reason.token().to_owned(),
            })
            .collect(),
        runs,
    }
}

/// # Errors
///
/// [`OutputError`] when serialization fails or `statistics_dir` does not exist
/// or cannot be written.
pub(crate) fn write_statistics_metadata(
    statistics_dir: &Path,
    metadata: &StatisticsMetadata,
) -> Result<(), OutputError> {
    write_json_atomic(
        &statistics_dir.join(METADATA_FILE),
        metadata,
        "statistics_metadata",
    )
}

/// The parts of a stored `metadata.json` a later write reuses.
#[derive(Debug, Deserialize)]
pub(crate) struct StoredMetadata {
    format_version: u32,
    software_version: String,
    source_completed_at: String,
    runs: Vec<RunRecord>,
}

impl StoredMetadata {
    pub(crate) fn source_completed_at(&self) -> &str {
        &self.source_completed_at
    }

    pub(crate) fn into_runs(self) -> Vec<RunRecord> {
        self.runs
    }
}

/// The `metadata.json` of `statistics_dir` when it parses and both its format and
/// software versions are this build's; `None` when it is absent, does not parse or
/// carries another version.
///
/// # Errors
///
/// [`OutputError::IoError`] naming the file when it exists and cannot be read.
pub(crate) fn read_reusable_metadata(
    statistics_dir: &Path,
) -> Result<Option<StoredMetadata>, OutputError> {
    let path = statistics_dir.join(METADATA_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(OutputError::io(&path, e)),
    };
    Ok(serde_json::from_slice::<StoredMetadata>(&bytes)
        .ok()
        .filter(|stored| {
            stored.format_version == FORMAT_VERSION && stored.software_version == SOFTWARE_VERSION
        }))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::{
        ExclusionRecord, RunRecord, StatisticsMetadata, TableRecord, run_record,
        statistics_metadata, write_statistics_metadata,
    };
    use crate::SOFTWARE_VERSION;
    use crate::output::statistics::STATISTICS_FAMILIES;
    use crate::output::statistics::estimators::{STATISTICS, WeightRegime};
    use crate::output::statistics::scenarios::ScenarioSet;

    const PINNED: &str = r#"{
  "format_version": 1,
  "software": "novomodelo",
  "software_version": "@SOFTWARE_VERSION@",
  "source_completed_at": "2026-01-17T13:15:00Z",
  "statistics": [
    {
      "label": "mean",
      "level": null
    },
    {
      "label": "std",
      "level": null
    },
    {
      "label": "min",
      "level": 0.0
    },
    {
      "label": "p5",
      "level": 0.05
    },
    {
      "label": "p10",
      "level": 0.1
    },
    {
      "label": "p15",
      "level": 0.15
    },
    {
      "label": "p20",
      "level": 0.2
    },
    {
      "label": "p25",
      "level": 0.25
    },
    {
      "label": "p30",
      "level": 0.3
    },
    {
      "label": "p35",
      "level": 0.35
    },
    {
      "label": "p40",
      "level": 0.4
    },
    {
      "label": "p45",
      "level": 0.45
    },
    {
      "label": "median",
      "level": 0.5
    },
    {
      "label": "p55",
      "level": 0.55
    },
    {
      "label": "p60",
      "level": 0.6
    },
    {
      "label": "p65",
      "level": 0.65
    },
    {
      "label": "p70",
      "level": 0.7
    },
    {
      "label": "p75",
      "level": 0.75
    },
    {
      "label": "p80",
      "level": 0.8
    },
    {
      "label": "p85",
      "level": 0.85
    },
    {
      "label": "p90",
      "level": 0.9
    },
    {
      "label": "p95",
      "level": 0.95
    },
    {
      "label": "max",
      "level": 1.0
    },
    {
      "label": "count",
      "level": null
    }
  ],
  "excluded_families": [
    {
      "name": "generic_activation",
      "reason": "boolean_family"
    },
    {
      "name": "transit_seed",
      "reason": "seed_family"
    },
    {
      "name": "inflow_lags",
      "reason": "state_family"
    },
    {
      "name": "paths",
      "reason": "path_family"
    },
    {
      "name": "fpha_active_planes",
      "reason": "solve_dependent_family"
    },
    {
      "name": "cut_weights",
      "reason": "solve_dependent_family"
    }
  ],
  "runs": [
    {
      "regime": "uniform",
      "std_estimator": "bessel_sample",
      "quantile_estimator": "type7_linear",
      "weight_column": "probability",
      "scenarios_used": [
        0,
        1
      ],
      "absent_families": [
        "contracts"
      ],
      "tables": [
        {
          "path": "simulation/statistics/hydros.parquet",
          "family": "hydros",
          "keys": [
            "stage_id",
            "block_id",
            "hydro_id"
          ],
          "excluded_columns": [
            {
              "name": "storage_binding_code",
              "reason": "code_column"
            },
            {
              "name": "operative_state_code",
              "reason": "code_column"
            }
          ],
          "rows": 48
        }
      ]
    }
  ]
}"#;

    fn set(regime: WeightRegime) -> ScenarioSet {
        ScenarioSet {
            ids: vec![0, 1],
            weights: (regime == WeightRegime::Census).then(|| vec![0.5, 0.5]),
            regime,
            summary_columns: Vec::new(),
            non_finite: std::collections::BTreeMap::new(),
            families: Vec::new(),
            absent_families: vec!["contracts"],
        }
    }

    /// The hydros record as the entry points build it from the registry.
    fn hydros_table() -> TableRecord {
        let family = STATISTICS_FAMILIES
            .iter()
            .find(|f| f.subpath == "hydros")
            .expect("hydros is registered");
        TableRecord {
            path: "simulation/statistics/hydros.parquet".to_owned(),
            family: family.subpath.to_owned(),
            keys: family.keys.iter().map(|&key| key.to_owned()).collect(),
            excluded_columns: family
                .excluded
                .iter()
                .map(|&(name, reason)| ExclusionRecord {
                    name: name.to_owned(),
                    reason: reason.token().to_owned(),
                })
                .collect(),
            rows: 48,
        }
    }

    fn small_metadata() -> StatisticsMetadata {
        let run = run_record(&set(WeightRegime::Uniform), None, vec![hydros_table()]);
        statistics_metadata("2026-01-17T13:15:00Z", vec![run])
    }

    fn small_record_json() -> String {
        serde_json::to_string_pretty(&small_metadata()).expect("serializes")
    }

    #[test]
    fn a_small_record_serializes_to_the_pinned_json() {
        let expected = PINNED.replace("@SOFTWARE_VERSION@", SOFTWARE_VERSION);
        assert_eq!(small_record_json(), expected);

        let dir = TempDir::new().expect("temp dir");
        write_statistics_metadata(dir.path(), &small_metadata()).expect("writes");
        let written = std::fs::read_to_string(dir.path().join("metadata.json")).expect("reads");
        assert_eq!(written, expected);
    }

    #[test]
    fn the_statistics_carry_their_exact_levels() {
        let metadata = statistics_metadata("t", Vec::new());
        let labels: Vec<&str> = metadata.statistics.iter().map(|s| s.label).collect();
        let expected: Vec<&str> = STATISTICS.iter().map(|s| s.label).collect();
        assert_eq!(labels.len(), 24);
        assert_eq!(labels, expected);

        let parsed: Value =
            serde_json::from_str(&serde_json::to_string_pretty(&metadata).expect("serializes"))
                .expect("parses");
        let levels: Vec<Option<u64>> = parsed["statistics"]
            .as_array()
            .expect("an array")
            .iter()
            .map(|s| s["level"].as_f64().map(f64::to_bits))
            .collect();
        let exact: Vec<Option<u64>> = STATISTICS
            .iter()
            .map(|s| s.level.map(f64::to_bits))
            .collect();
        assert_eq!(levels, exact);
        assert_eq!(levels[3], Some((1.0_f64 / 20.0).to_bits()));
        for index in [0, 1, 23] {
            assert_eq!(metadata.statistics[index].level, None);
            assert!(parsed["statistics"][index]["level"].is_null());
        }
    }

    #[test]
    fn each_regime_records_its_estimators_and_weight_column() {
        fn fields(r: &RunRecord) -> (&str, &str, &str, &str) {
            (
                r.regime.as_str(),
                r.std_estimator.as_str(),
                r.quantile_estimator.as_str(),
                r.weight_column.as_str(),
            )
        }
        let uniform = run_record(&set(WeightRegime::Uniform), None, Vec::new());
        let census = run_record(&set(WeightRegime::Census), None, Vec::new());
        assert_eq!(
            fields(&uniform),
            ("uniform", "bessel_sample", "type7_linear", "probability")
        );
        assert_eq!(
            fields(&census),
            (
                "census",
                "population",
                "weighted_inverted_cdf",
                "probability"
            )
        );
    }

    #[test]
    fn excluded_families_and_columns_carry_their_reason_tokens() {
        let parsed: Value = serde_json::from_str(&small_record_json()).expect("parses");
        assert_eq!(
            parsed["excluded_families"],
            json!([
                {"name": "generic_activation", "reason": "boolean_family"},
                {"name": "transit_seed", "reason": "seed_family"},
                {"name": "inflow_lags", "reason": "state_family"},
                {"name": "paths", "reason": "path_family"},
                {"name": "fpha_active_planes", "reason": "solve_dependent_family"},
                {"name": "cut_weights", "reason": "solve_dependent_family"},
            ])
        );
        let hydros = &parsed["runs"][0]["tables"][0];
        assert_eq!(hydros["family"], "hydros");
        assert_eq!(
            hydros["excluded_columns"],
            json!([
                {"name": "storage_binding_code", "reason": "code_column"},
                {"name": "operative_state_code", "reason": "code_column"},
            ])
        );
    }

    #[test]
    fn forward_runs_carry_their_iteration() {
        let text = |iteration| {
            serde_json::to_string_pretty(&run_record(
                &set(WeightRegime::Uniform),
                iteration,
                Vec::new(),
            ))
            .expect("serializes")
        };
        assert!(text(Some(3)).starts_with("{\n  \"iteration\": 3,\n"));
        assert!(!text(None).contains("\"iteration\""));
    }
}
