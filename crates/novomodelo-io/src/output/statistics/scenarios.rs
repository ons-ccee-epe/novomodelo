//! The scenarios a statistics run covers and the weights they carry.

use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

use arrow::array::{AsArray, PrimitiveArray};
use arrow::datatypes::{ArrowPrimitiveType, Float64Type, Int32Type};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::estimators::{CENSUS_WEIGHT_SUM_TOLERANCE, WeightRegime};
use super::{FamilyStatistics, RawLayout, STATISTICS_FAMILIES, StatisticsError};
use crate::compensated_sum::NeumaierSum;
use crate::output::forward_pass_writer::{forward_pass_family_file, iteration_table_path};
use crate::output::schemas::SCENARIO_SUMMARY_RULES;
use crate::output::simulation_writer::simulation_family_file;

/// The raw tree a scenario set is resolved from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RawTree {
    Simulation,
    ForwardIteration(u64),
}

impl RawTree {
    const fn iteration(self) -> Option<u64> {
        match self {
            Self::Simulation => None,
            Self::ForwardIteration(iteration) => Some(iteration),
        }
    }

    fn summary_path(self, output_dir: &Path) -> PathBuf {
        match self {
            Self::Simulation => output_dir.join("simulation/scenario_summary.parquet"),
            Self::ForwardIteration(iteration) => {
                iteration_table_path(output_dir, "summary", iteration)
            }
        }
    }

    const fn id_column(self) -> &'static str {
        match self {
            Self::Simulation => "scenario_id",
            Self::ForwardIteration(_) => "forward_pass",
        }
    }

    pub(super) fn family_file(self, output_dir: &Path, subpath: &str, id: u32) -> PathBuf {
        match self {
            Self::Simulation => simulation_family_file(output_dir, subpath, id),
            Self::ForwardIteration(iteration) => {
                forward_pass_family_file(output_dir, subpath, iteration, id)
            }
        }
    }
}

/// The scenarios a run aggregates. Every vector is aligned with `ids`, which is
/// ascending; `summary_columns` holds one series per summary rule column.
pub(crate) struct ScenarioSet {
    pub(crate) ids: Vec<i32>,
    pub(crate) weights: Option<Vec<f64>>,
    pub(crate) regime: WeightRegime,
    pub(crate) excluded: Vec<i32>,
    pub(crate) summary_columns: Vec<Vec<f64>>,
    pub(crate) families: Vec<&'static FamilyStatistics>,
    pub(crate) absent_families: Vec<&'static str>,
}

/// A condition of the raw tree that does not stop the run.
#[derive(Debug, Clone, PartialEq)]
pub enum StatisticsWarning {
    /// Scenarios left out because a family they lack exists for other scenarios.
    ExcludedScenarios {
        /// Forward iteration, or `None` for the simulation.
        iteration: Option<u64>,
        /// Excluded scenario ids, ascending.
        scenario_ids: Vec<i32>,
    },
    /// A family with no file in any scenario.
    AbsentFamily {
        /// Forward iteration, or `None` for the simulation.
        iteration: Option<u64>,
        /// Subpath of the family.
        subpath: &'static str,
    },
}

impl fmt::Display for StatisticsWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExcludedScenarios {
                iteration,
                scenario_ids,
            } => {
                let ids = scenario_ids
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let one = scenario_ids.len() == 1;
                match iteration {
                    None if one => write!(
                        f,
                        "statistics exclude scenario {ids}, which lacks an output file that other scenarios have"
                    ),
                    None => write!(
                        f,
                        "statistics exclude scenarios {ids}, which lack an output file that other scenarios have"
                    ),
                    Some(i) if one => write!(
                        f,
                        "statistics of iteration {i} exclude forward pass {ids}, which lacks an output file that other forward passes have"
                    ),
                    Some(i) => write!(
                        f,
                        "statistics of iteration {i} exclude forward passes {ids}, which lack an output file that other forward passes have"
                    ),
                }
            }
            Self::AbsentFamily {
                iteration: None,
                subpath,
            } => write!(
                f,
                "no scenario has an output file in {subpath}, so its statistics table is not written"
            ),
            Self::AbsentFamily {
                iteration: Some(i),
                subpath,
            } => write!(
                f,
                "no forward pass of iteration {i} has an output file in {subpath}, so its statistics table is not written"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl StatisticsWarning {
    /// One warning per message shape, named `<Variant>::<Shape>`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "ExcludedScenarios::OneScenario",
                Self::ExcludedScenarios {
                    iteration: None,
                    scenario_ids: vec![3],
                },
            ),
            (
                "ExcludedScenarios::Scenarios",
                Self::ExcludedScenarios {
                    iteration: None,
                    scenario_ids: vec![1, 3],
                },
            ),
            (
                "ExcludedScenarios::OneForwardPass",
                Self::ExcludedScenarios {
                    iteration: Some(2),
                    scenario_ids: vec![1],
                },
            ),
            (
                "ExcludedScenarios::ForwardPasses",
                Self::ExcludedScenarios {
                    iteration: Some(2),
                    scenario_ids: vec![0, 1],
                },
            ),
            (
                "AbsentFamily::Simulation",
                Self::AbsentFamily {
                    iteration: None,
                    subpath: "violations/generic",
                },
            ),
            (
                "AbsentFamily::ForwardPasses",
                Self::AbsentFamily {
                    iteration: Some(2),
                    subpath: "pumping_stations",
                },
            ),
        ]
    }
}

struct RawSummary {
    ids: Vec<i32>,
    probabilities: Vec<Option<f64>>,
    values: Vec<Vec<Option<f64>>>,
}

pub(super) fn parquet_error(path: &Path, error: &impl ToString) -> StatisticsError {
    StatisticsError::Parquet {
        path: path.to_owned(),
        message: error.to_string(),
    }
}

fn column<'a, T: ArrowPrimitiveType>(
    batch: &'a RecordBatch,
    name: &str,
    path: &Path,
) -> Result<&'a PrimitiveArray<T>, StatisticsError> {
    batch
        .column_by_name(name)
        .and_then(|array| array.as_primitive_opt::<T>())
        .ok_or_else(|| StatisticsError::UnexpectedSchema {
            path: path.to_owned(),
            message: format!("column {name} is missing or not {}", T::DATA_TYPE),
        })
}

fn read_summary(path: &Path, id_column: &str) -> Result<RawSummary, StatisticsError> {
    let file = File::open(path).map_err(|source| StatisticsError::Io {
        path: path.to_owned(),
        source,
    })?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .and_then(ParquetRecordBatchReaderBuilder::build)
        .map_err(|e| parquet_error(path, &e))?;
    let mut raw = RawSummary {
        ids: Vec::new(),
        probabilities: Vec::new(),
        values: vec![Vec::new(); SCENARIO_SUMMARY_RULES.len()],
    };
    for batch in reader {
        let batch = batch.map_err(|e| parquet_error(path, &e))?;
        raw.ids
            .extend_from_slice(column::<Int32Type>(&batch, id_column, path)?.values());
        raw.probabilities
            .extend(column::<Float64Type>(&batch, "probability", path)?.iter());
        for (rule, values) in SCENARIO_SUMMARY_RULES.iter().zip(&mut raw.values) {
            values.extend(column::<Float64Type>(&batch, rule.column, path)?.iter());
        }
    }
    Ok(raw)
}

struct Summary {
    ids: Vec<i32>,
    probabilities: Vec<Option<f64>>,
    columns: Vec<Vec<f64>>,
}

fn sorted_summary(path: &Path, raw: &RawSummary) -> Result<Summary, StatisticsError> {
    let mut order: Vec<usize> = (0..raw.ids.len()).collect();
    order.sort_unstable_by_key(|&row| raw.ids[row]);
    let mut summary = Summary {
        ids: Vec::with_capacity(order.len()),
        probabilities: Vec::with_capacity(order.len()),
        columns: vec![Vec::with_capacity(order.len()); SCENARIO_SUMMARY_RULES.len()],
    };
    for row in order {
        let id = raw.ids[row];
        if id < 0 {
            return Err(StatisticsError::NegativeScenarioId {
                path: path.to_owned(),
                scenario_id: id,
            });
        }
        if summary.ids.last() == Some(&id) {
            return Err(StatisticsError::DuplicateScenarioId {
                path: path.to_owned(),
                scenario_id: id,
            });
        }
        summary.ids.push(id);
        summary.probabilities.push(raw.probabilities[row]);
        for ((rule, values), column) in SCENARIO_SUMMARY_RULES
            .iter()
            .zip(&raw.values)
            .zip(&mut summary.columns)
        {
            column.push(match values[row] {
                None => f64::NAN,
                Some(value) if value.is_finite() => value,
                Some(_) => {
                    return Err(StatisticsError::NonFiniteValue {
                        path: path.to_owned(),
                        column: rule.column.to_owned(),
                        scenario_id: id,
                    });
                }
            });
        }
    }
    Ok(summary)
}

fn census_weights(
    path: &Path,
    probabilities: &[Option<f64>],
) -> Result<Option<Vec<f64>>, StatisticsError> {
    let non_null = probabilities.iter().flatten().count();
    if non_null == 0 {
        return Ok(None);
    }
    if non_null != probabilities.len() {
        return Err(StatisticsError::MixedWeights {
            path: path.to_owned(),
        });
    }
    let weights: Vec<f64> = probabilities.iter().flatten().copied().collect();
    let mut total = NeumaierSum::new();
    for &weight in &weights {
        total.add(weight);
    }
    let sum = total.total();
    let within = (sum - 1.0).abs() <= CENSUS_WEIGHT_SUM_TOLERANCE;
    if !within {
        return Err(StatisticsError::CensusWeightSum {
            path: path.to_owned(),
            sum,
        });
    }
    Ok(Some(weights))
}

/// Resolves the scenarios of `tree` from its summary and the presence of each
/// per-scenario family file, probed by path and never by listing a directory.
///
/// # Errors
///
/// Fails when the summary cannot be read or is inconsistent, when a census lacks a
/// family file of one of its scenarios, or when no scenario is left.
pub(crate) fn resolve_scenario_set(
    output_dir: &Path,
    tree: RawTree,
) -> Result<(ScenarioSet, Vec<StatisticsWarning>), StatisticsError> {
    let summary_path = tree.summary_path(output_dir);
    let raw = read_summary(&summary_path, tree.id_column())?;
    let summary = sorted_summary(&summary_path, &raw)?;
    let weights = census_weights(&summary_path, &summary.probabilities)?;
    let regime = if weights.is_some() {
        WeightRegime::Census
    } else {
        WeightRegime::Uniform
    };

    let mut warnings = Vec::new();
    let mut families = Vec::new();
    let mut absent_families = Vec::new();
    let mut is_excluded = vec![false; summary.ids.len()];
    for family in STATISTICS_FAMILIES
        .iter()
        .filter(|family| family.layout == RawLayout::ScenarioPartitions)
    {
        let mut present = Vec::with_capacity(summary.ids.len());
        for &id in &summary.ids {
            let path = tree.family_file(output_dir, family.subpath, id.unsigned_abs());
            present.push(
                path.try_exists()
                    .map_err(|source| StatisticsError::Io { path, source })?,
            );
        }
        if !present.contains(&true) {
            absent_families.push(family.subpath);
            warnings.push(StatisticsWarning::AbsentFamily {
                iteration: tree.iteration(),
                subpath: family.subpath,
            });
            continue;
        }
        for ((&id, &has_file), excluded) in summary.ids.iter().zip(&present).zip(&mut is_excluded) {
            if has_file {
                continue;
            }
            if weights.is_some() {
                return Err(StatisticsError::MissingCensusScenario {
                    family: family.subpath.to_owned(),
                    scenario_id: id,
                });
            }
            *excluded = true;
        }
        families.push(family);
    }

    let kept: Vec<usize> = (0..summary.ids.len())
        .filter(|&row| !is_excluded[row])
        .collect();
    if kept.is_empty() {
        return Err(StatisticsError::NoScenarioLeft { path: summary_path });
    }
    let excluded: Vec<i32> = summary
        .ids
        .iter()
        .zip(&is_excluded)
        .filter_map(|(&id, &is_excluded)| is_excluded.then_some(id))
        .collect();
    if !excluded.is_empty() {
        warnings.push(StatisticsWarning::ExcludedScenarios {
            iteration: tree.iteration(),
            scenario_ids: excluded.clone(),
        });
    }
    let ids = kept.iter().map(|&row| summary.ids[row]).collect();
    let summary_columns = summary
        .columns
        .iter()
        .map(|column| kept.iter().map(|&row| column[row]).collect())
        .collect();
    let set = ScenarioSet {
        ids,
        weights,
        regime,
        excluded,
        summary_columns,
        families,
        absent_families,
    };
    Ok((set, warnings))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int32Array, new_null_array};
    use arrow::compute::cast;
    use arrow::datatypes::DataType;
    use arrow::record_batch::RecordBatch;
    use tempfile::TempDir;

    use super::{RawTree, StatisticsWarning, resolve_scenario_set};
    use crate::output::statistics::estimators::WeightRegime;
    use crate::output::statistics::{STATISTICS_FAMILIES, StatisticsError};
    use crate::test_support::raw_tree::{RawTreeBuilder, SyntheticTree};

    const TREES: [RawTree; 2] = [RawTree::Simulation, RawTree::ForwardIteration(7)];

    fn tree_builder(dir: &TempDir, tree: RawTree) -> RawTreeBuilder {
        let tree = match tree {
            RawTree::Simulation => SyntheticTree::Simulation,
            RawTree::ForwardIteration(iteration) => SyntheticTree::ForwardIteration(iteration),
        };
        RawTreeBuilder::new(dir.path(), tree)
    }

    fn one_row(subpath: &str, id: i32) -> RecordBatch {
        let family = STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered");
        let schema = Arc::new((family.schema)());
        let columns = schema
            .fields()
            .iter()
            .map(|field| match (field.data_type(), field.is_nullable()) {
                (DataType::Int32, false) => Arc::new(Int32Array::from(vec![id])) as ArrayRef,
                (other, false) => cast(&Int32Array::from(vec![0]), other)
                    .expect("a zero casts to every non-nullable column type"),
                (other, _) => new_null_array(other, 1),
            })
            .collect();
        RecordBatch::try_new(schema, columns).expect("one row matches the schema")
    }

    fn write(builder: &RawTreeBuilder, subpath: &str, ids: &[i32]) {
        for &id in ids {
            builder.write_family(subpath, id, &one_row(subpath, id));
        }
    }

    fn iteration(tree: RawTree) -> Option<u64> {
        match tree {
            RawTree::Simulation => None,
            RawTree::ForwardIteration(iteration) => Some(iteration),
        }
    }

    fn summary_rows(probabilities: [Option<f64>; 4]) -> Vec<(i32, Option<f64>, f64)> {
        [2u8, 0, 3, 1]
            .into_iter()
            .map(|id| {
                (
                    i32::from(id),
                    probabilities[usize::from(id)],
                    10.0 + f64::from(id),
                )
            })
            .collect()
    }

    fn subpaths(set: &super::ScenarioSet) -> Vec<&'static str> {
        set.families.iter().map(|family| family.subpath).collect()
    }

    #[test]
    fn the_probability_column_selects_the_weight_regime() {
        for tree in TREES {
            let dir = TempDir::new().expect("temp dir");
            let builder = tree_builder(&dir, tree);

            builder.write_summary(&summary_rows([None; 4]));
            let (set, _) = resolve_scenario_set(dir.path(), tree).expect("uniform summary");
            assert_eq!(set.regime, WeightRegime::Uniform);
            assert_eq!(set.weights, None);
            assert_eq!(set.ids, [0, 1, 2, 3]);
            assert_eq!(set.summary_columns, [[10.0, 11.0, 12.0, 13.0]]);

            builder.write_summary(&summary_rows([Some(0.1), Some(0.2), Some(0.3), Some(0.4)]));
            let (set, _) = resolve_scenario_set(dir.path(), tree).expect("census summary");
            assert_eq!(set.regime, WeightRegime::Census);
            assert_eq!(set.weights, Some(vec![0.1, 0.2, 0.3, 0.4]));
            assert_eq!(set.ids, [0, 1, 2, 3]);

            builder.write_summary(&summary_rows([Some(0.5), None, Some(0.25), Some(0.25)]));
            let err = resolve_scenario_set(dir.path(), tree).err();
            assert!(
                matches!(err, Some(StatisticsError::MixedWeights { .. })),
                "{err:?}"
            );
        }
    }

    #[test]
    fn a_census_whose_weights_miss_one_is_refused() {
        let dir = TempDir::new().expect("temp dir");
        let builder = tree_builder(&dir, RawTree::Simulation);
        let rows = |excess: f64| [(0, Some(0.5), 1.0), (1, Some(0.5 + excess), 2.0)];

        builder.write_summary(&rows(2e-9));
        let err = resolve_scenario_set(dir.path(), RawTree::Simulation).err();
        assert!(
            matches!(err, Some(StatisticsError::CensusWeightSum { sum, .. })
                if (sum - (1.0 + 2e-9)).abs() < 1e-12),
            "{err:?}"
        );

        builder.write_summary(&rows(5e-10));
        assert!(resolve_scenario_set(dir.path(), RawTree::Simulation).is_ok());
    }

    #[test]
    fn a_missing_family_file_excludes_the_scenario_under_the_uniform_regime() {
        for tree in TREES {
            let dir = TempDir::new().expect("temp dir");
            let builder = tree_builder(&dir, tree);
            builder.write_summary(&summary_rows([None; 4]));
            write(&builder, "hydros", &[0, 1, 2, 3]);
            write(&builder, "thermals", &[0, 1, 3]);

            let (set, warnings) = resolve_scenario_set(dir.path(), tree).expect("uniform tree");
            assert_eq!(set.ids, [0, 1, 3]);
            assert_eq!(set.excluded, [2]);
            assert_eq!(set.summary_columns, [[10.0, 11.0, 13.0]]);
            assert_eq!(subpaths(&set), ["hydros", "thermals"]);
            assert!(warnings.contains(&StatisticsWarning::ExcludedScenarios {
                iteration: iteration(tree),
                scenario_ids: vec![2],
            }));
        }
    }

    #[test]
    fn warnings_name_their_iteration_and_scenarios() {
        let expected = [
            "statistics exclude scenario 3, which lacks an output file that other scenarios have",
            "statistics exclude scenarios 1, 3, which lack an output file that other scenarios have",
            "statistics of iteration 2 exclude forward pass 1, which lacks an output file that other forward passes have",
            "statistics of iteration 2 exclude forward passes 0, 1, which lack an output file that other forward passes have",
            "no scenario has an output file in violations/generic, so its statistics table is not written",
            "no forward pass of iteration 2 has an output file in pumping_stations, so its statistics table is not written",
        ];
        let samples = StatisticsWarning::samples();
        assert_eq!(samples.len(), expected.len());
        for ((name, warning), text) in samples.iter().zip(expected) {
            assert_eq!(warning.to_string(), text, "{name}");
        }
    }

    #[test]
    fn a_missing_family_file_is_refused_under_a_census() {
        let dir = TempDir::new().expect("temp dir");
        let builder = tree_builder(&dir, RawTree::Simulation);
        builder.write_summary(&summary_rows([Some(0.25); 4]));
        write(&builder, "hydros", &[0, 1, 2, 3]);
        write(&builder, "thermals", &[0, 1, 3]);

        let err = resolve_scenario_set(dir.path(), RawTree::Simulation).err();
        assert!(
            matches!(&err, Some(StatisticsError::MissingCensusScenario { family, scenario_id: 2 })
                if family == "thermals"),
            "{err:?}"
        );
    }

    #[test]
    fn absent_families_are_listed_and_an_empty_intersection_is_refused() {
        let dir = TempDir::new().expect("temp dir");
        let builder = tree_builder(&dir, RawTree::Simulation);
        builder.write_summary(&[(0, None, 1.0), (1, None, 2.0), (2, None, 3.0)]);
        write(&builder, "hydros", &[0, 1, 2]);
        write(&builder, "thermals", &[0, 1, 2]);
        let (set, warnings) =
            resolve_scenario_set(dir.path(), RawTree::Simulation).expect("complete tree");
        assert!(set.absent_families.contains(&"contracts"));
        assert!(warnings.contains(&StatisticsWarning::AbsentFamily {
            iteration: None,
            subpath: "contracts",
        }));

        let dir = TempDir::new().expect("temp dir");
        let builder = tree_builder(&dir, RawTree::Simulation);
        builder.write_summary(&[(0, None, 1.0), (1, None, 2.0), (2, None, 3.0)]);
        write(&builder, "hydros", &[0, 1]);
        write(&builder, "thermals", &[2]);
        let err = resolve_scenario_set(dir.path(), RawTree::Simulation).err();
        assert!(
            matches!(err, Some(StatisticsError::NoScenarioLeft { .. })),
            "{err:?}"
        );
    }
}
