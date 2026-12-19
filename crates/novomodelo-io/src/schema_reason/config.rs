//! Reasons a `config.json` fails the schema check.

use std::fmt;
use std::path::PathBuf;

/// How a `policy.path` stands to a directory a run clears.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClearedDirRelation {
    /// The path is the directory.
    Names,
    /// The path is an ancestor of the directory.
    Contains,
    /// The path is inside the directory.
    LiesInside,
}

impl fmt::Display for ClearedDirRelation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Names => "names",
            Self::Contains => "contains",
            Self::LiesInside => "lies inside",
        })
    }
}

/// A schema failure of `config.json`; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigReason {
    /// `training.selection` resolves no forward-pass count.
    ForwardPassCountMissing,
    /// A required field is absent.
    RequiredFieldMissing,
    /// `training.stopping_rules` holds no `iteration_limit` rule.
    IterationLimitRuleMissing,
    /// `openings` declared outside `training.scenario_source`.
    OpeningsOutsideTraining {
        /// The config section that declares it.
        section: &'static str,
    },
    /// `historical_years` is set and no class uses the `historical` scheme.
    HistoricalYearsUnused,
    /// The `historical` scheme on a class other than inflow.
    HistoricalSchemeNotInflow,
    /// A class samples out of sample or externally and no `seed` is set.
    SeedRequired,
    /// A year range whose `from` exceeds its `to`.
    RangeFromAfterTo {
        /// First year of the range.
        from: i32,
        /// Last year of the range.
        to: i32,
    },
    /// Periodic checkpointing is enabled and `interval_iterations` is absent or below 1.
    CheckpointIntervalZero {
        /// The configured `interval_iterations`; `None` when it is absent.
        found: Option<u32>,
    },
    /// The base config of an override merge is not a JSON object.
    OverrideBaseNotObject,
    /// An override key with an empty segment between dots.
    OverrideKeyEmptySegment {
        /// The dotted key as given.
        key: String,
    },
    /// A checkpoint write would replace a directory holding an entry no checkpoint writer leaves
    /// there.
    CheckpointForeignEntry {
        /// The directory holding `entry`.
        dir: PathBuf,
        /// The first refused entry, in sorted order.
        entry: PathBuf,
    },
    /// A `policy.path` that names the output directory or one of its ancestors.
    PolicyPathCoversOutputDir {
        /// The path as written.
        value: String,
    },
    /// A `policy.path` that reaches a directory a run removes whole.
    PolicyPathInRemovedDir {
        /// The path as written.
        value: String,
        /// How the path stands to the directory.
        relation: ClearedDirRelation,
        /// The output-relative directory, spelled with `/`.
        cleared_dir: String,
    },
    /// A `policy.path` that reaches a directory holding files a run writes.
    PolicyPathInWrittenDir {
        /// The path as written.
        value: String,
        /// How the path stands to the directory.
        relation: ClearedDirRelation,
        /// The output-relative directory, spelled with `/`.
        cleared_dir: String,
    },
    /// `exports.forward_passes` is set on a run with `training.enabled` false.
    ForwardPassExportWithoutTraining,
    /// `exports.statistics.forward_passes` is true while `exports.forward_passes` is not set.
    StatisticsForwardPassesWithoutExport,
    /// `exports.statistics.simulation` is true on a run with `simulation.enabled` false.
    StatisticsSimulationWithoutSimulation,
    /// An iteration selection whose `count` is 0.
    IterationCountZero,
    /// An iteration selection whose `interval_iterations` is 0.
    IterationIntervalZero,
    /// An iteration list with no value.
    IterationListEmpty,
    /// An iteration list holding 0.
    IterationListHoldsZero,
    /// An iteration list holding one iteration more than once.
    IterationListedTwice {
        /// The first repeated iteration.
        iteration: u32,
    },
    /// An iteration list out of increasing order.
    IterationListNotIncreasing {
        /// The value before the first decrease.
        earlier: u32,
        /// The value that follows it.
        later: u32,
    },
    /// An iteration list whose last value is above the largest `iteration_limit`.
    IterationAboveLimit {
        /// The last listed iteration.
        iteration: u32,
        /// The largest `iteration_limit` in `training.stopping_rules`.
        limit: u32,
    },
    /// `exports.duals` is `selected` or `all` on a run with `simulation.enabled` false
    /// and no `exports.forward_passes`.
    DualsExportWithoutOutput,
    /// An `exports.duals.families` list with no family.
    DualFamilyListEmpty,
    /// An `exports.duals.families` list holding one family more than once.
    DualFamilyListedTwice {
        /// The first repeated family, as `config.json` spells it.
        family: &'static str,
    },
}

impl fmt::Display for ConfigReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForwardPassCountMissing => {
                f.write_str("a forward-pass count is required via training.selection")
            }
            Self::RequiredFieldMissing => f.write_str("required field is missing"),
            Self::IterationLimitRuleMissing => f.write_str("must contain an iteration_limit rule"),
            Self::OpeningsOutsideTraining { section } => write!(
                f,
                "openings is only valid under training.scenario_source, not \
                 {section}.scenario_source"
            ),
            Self::HistoricalYearsUnused => f.write_str(
                "historical_years is specified but no class uses the 'historical' scheme",
            ),
            Self::HistoricalSchemeNotInflow => {
                f.write_str("historical scheme is only valid for the inflow class")
            }
            Self::SeedRequired => {
                f.write_str("seed is required when any class uses out_of_sample or external scheme")
            }
            Self::RangeFromAfterTo { from, to } => {
                write!(f, "range 'from' ({from}) must be <= 'to' ({to})")
            }
            Self::CheckpointIntervalZero { found } => {
                f.write_str("must be at least 1 when policy.checkpointing.enabled is true; got ")?;
                match found {
                    Some(found) => write!(f, "{found}"),
                    None => f.write_str("no value"),
                }
            }
            Self::OverrideBaseNotObject => f.write_str("base config must be a JSON object"),
            Self::OverrideKeyEmptySegment { key } => {
                write!(f, "override key has an empty path segment: `{key}`")
            }
            Self::CheckpointForeignEntry { dir, entry } => write!(
                f,
                "refusing to write a checkpoint: {}, found in {}, is not part of a checkpoint \
                 (manifest.bin, metadata.json, cuts/, basis/, states/); move it elsewhere or \
                 write the checkpoint to another directory",
                entry.display(),
                dir.display()
            ),
            Self::PolicyPathCoversOutputDir { value } => write!(
                f,
                "{value:?} names the output directory or one of its ancestors, which a \
                 checkpoint write would replace; choose another directory, such as \"./policy\""
            ),
            Self::PolicyPathInRemovedDir {
                value,
                relation,
                cleared_dir,
            } => write!(
                f,
                "{value:?} {relation} {cleared_dir}, which a run removes whole before writing its \
                 outputs; choose a directory that neither contains nor lies inside it, such as \
                 \"./policy\""
            ),
            Self::PolicyPathInWrittenDir {
                value,
                relation,
                cleared_dir,
            } => write!(
                f,
                "{value:?} {relation} {cleared_dir}, which holds files a run writes and a \
                 checkpoint write would replace; choose a directory that neither names nor \
                 contains it, such as \"./policy\""
            ),
            Self::ForwardPassExportWithoutTraining => f.write_str(
                "forward passes are exported only by a run that trains, but training.enabled \
                 is false; set training.enabled to true or remove exports.forward_passes",
            ),
            Self::StatisticsForwardPassesWithoutExport => f.write_str(
                "forward-pass statistics need exported forward passes, but exports.forward_passes \
                 is not set; set exports.forward_passes or set exports.statistics.forward_passes \
                 to false",
            ),
            Self::StatisticsSimulationWithoutSimulation => f.write_str(
                "simulation statistics need a simulation, but simulation.enabled is false; set \
                 simulation.enabled to true or set exports.statistics.simulation to false",
            ),
            Self::IterationCountZero => f.write_str("count must be at least 1"),
            Self::IterationIntervalZero => f.write_str("interval_iterations must be at least 1"),
            Self::IterationListEmpty => f.write_str("values is empty; list at least one iteration"),
            Self::IterationListHoldsZero => {
                f.write_str("iterations start at 1; remove 0 from values")
            }
            Self::IterationListedTwice { iteration } => write!(
                f,
                "iteration {iteration} is listed more than once; list each iteration once"
            ),
            Self::IterationListNotIncreasing { earlier, later } => write!(
                f,
                "values must be in increasing order, but {later} follows {earlier}; sort the list"
            ),
            Self::IterationAboveLimit { iteration, limit } => write!(
                f,
                "iteration {iteration} is above the largest iteration_limit ({limit}) in \
                 training.stopping_rules, so the run never reaches it; remove it or raise the \
                 limit"
            ),
            Self::DualsExportWithoutOutput => f.write_str(
                "duals are exported only by a run that simulates or exports forward passes, but \
                 simulation.enabled is false and exports.forward_passes is not set; set \
                 simulation.enabled to true, set exports.forward_passes or remove exports.duals",
            ),
            Self::DualFamilyListEmpty => {
                f.write_str("families is empty; list at least one family, or use method default")
            }
            Self::DualFamilyListedTwice { family } => write!(
                f,
                "family {family} is listed more than once; list each family once"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ConfigReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("ForwardPassCountMissing", Self::ForwardPassCountMissing),
            ("RequiredFieldMissing", Self::RequiredFieldMissing),
            ("IterationLimitRuleMissing", Self::IterationLimitRuleMissing),
            (
                "OpeningsOutsideTraining",
                Self::OpeningsOutsideTraining {
                    section: "simulation",
                },
            ),
            ("HistoricalYearsUnused", Self::HistoricalYearsUnused),
            ("HistoricalSchemeNotInflow", Self::HistoricalSchemeNotInflow),
            ("SeedRequired", Self::SeedRequired),
            (
                "RangeFromAfterTo",
                Self::RangeFromAfterTo {
                    from: 2010,
                    to: 1990,
                },
            ),
            (
                "CheckpointIntervalZero",
                Self::CheckpointIntervalZero { found: Some(0) },
            ),
            ("OverrideBaseNotObject", Self::OverrideBaseNotObject),
            (
                "OverrideKeyEmptySegment",
                Self::OverrideKeyEmptySegment {
                    key: "training..seed".to_owned(),
                },
            ),
            (
                "CheckpointForeignEntry",
                Self::CheckpointForeignEntry {
                    dir: PathBuf::from("out/policy"),
                    entry: PathBuf::from("out/policy/notes.txt"),
                },
            ),
            (
                "PolicyPathCoversOutputDir",
                Self::PolicyPathCoversOutputDir {
                    value: "..".to_owned(),
                },
            ),
            (
                "PolicyPathInRemovedDir",
                Self::PolicyPathInRemovedDir {
                    value: "training".to_owned(),
                    relation: ClearedDirRelation::LiesInside,
                    cleared_dir: "training".to_owned(),
                },
            ),
            (
                "PolicyPathInWrittenDir",
                Self::PolicyPathInWrittenDir {
                    value: "simulation".to_owned(),
                    relation: ClearedDirRelation::Names,
                    cleared_dir: "simulation".to_owned(),
                },
            ),
            (
                "ForwardPassExportWithoutTraining",
                Self::ForwardPassExportWithoutTraining,
            ),
            (
                "StatisticsForwardPassesWithoutExport",
                Self::StatisticsForwardPassesWithoutExport,
            ),
            (
                "StatisticsSimulationWithoutSimulation",
                Self::StatisticsSimulationWithoutSimulation,
            ),
            ("IterationCountZero", Self::IterationCountZero),
            ("IterationIntervalZero", Self::IterationIntervalZero),
            ("IterationListEmpty", Self::IterationListEmpty),
            ("IterationListHoldsZero", Self::IterationListHoldsZero),
            (
                "IterationListedTwice",
                Self::IterationListedTwice { iteration: 3 },
            ),
            (
                "IterationListNotIncreasing",
                Self::IterationListNotIncreasing {
                    earlier: 4,
                    later: 2,
                },
            ),
            (
                "IterationAboveLimit",
                Self::IterationAboveLimit {
                    iteration: 6,
                    limit: 5,
                },
            ),
            ("DualsExportWithoutOutput", Self::DualsExportWithoutOutput),
            ("DualFamilyListEmpty", Self::DualFamilyListEmpty),
            (
                "DualFamilyListedTwice",
                Self::DualFamilyListedTwice {
                    family: "hydro_outflow",
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::ConfigReason::{
        CheckpointForeignEntry, CheckpointIntervalZero, DualFamilyListEmpty, DualFamilyListedTwice,
        DualsExportWithoutOutput, ForwardPassCountMissing, ForwardPassExportWithoutTraining,
        HistoricalSchemeNotInflow, HistoricalYearsUnused, IterationAboveLimit, IterationCountZero,
        IterationIntervalZero, IterationLimitRuleMissing, IterationListEmpty,
        IterationListHoldsZero, IterationListNotIncreasing, IterationListedTwice,
        OpeningsOutsideTraining, OverrideBaseNotObject, OverrideKeyEmptySegment,
        PolicyPathCoversOutputDir, PolicyPathInRemovedDir, PolicyPathInWrittenDir,
        RangeFromAfterTo, RequiredFieldMissing, SeedRequired, StatisticsForwardPassesWithoutExport,
        StatisticsSimulationWithoutSimulation,
    };
    use super::{ClearedDirRelation, ConfigReason};

    fn duals_export_texts() -> [(ConfigReason, &'static str); 3] {
        [
            (
                DualsExportWithoutOutput,
                "duals are exported only by a run that simulates or exports forward passes, but \
                 simulation.enabled is false and exports.forward_passes is not set; set \
                 simulation.enabled to true, set exports.forward_passes or remove exports.duals",
            ),
            (
                DualFamilyListEmpty,
                "families is empty; list at least one family, or use method default",
            ),
            (
                DualFamilyListedTwice {
                    family: "hydro_outflow",
                },
                "family hydro_outflow is listed more than once; list each family once",
            ),
        ]
    }

    #[test]
    fn display_matches_for_the_duals_export_reasons() {
        for (reason, expected) in duals_export_texts() {
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(ConfigReason, &str); 25] = [
            (
                ForwardPassCountMissing,
                "a forward-pass count is required via training.selection",
            ),
            (RequiredFieldMissing, "required field is missing"),
            (
                IterationLimitRuleMissing,
                "must contain an iteration_limit rule",
            ),
            (
                OpeningsOutsideTraining {
                    section: "simulation",
                },
                "openings is only valid under training.scenario_source, not \
                 simulation.scenario_source",
            ),
            (
                HistoricalYearsUnused,
                "historical_years is specified but no class uses the 'historical' scheme",
            ),
            (
                HistoricalSchemeNotInflow,
                "historical scheme is only valid for the inflow class",
            ),
            (
                SeedRequired,
                "seed is required when any class uses out_of_sample or external scheme",
            ),
            (
                RangeFromAfterTo {
                    from: 2010,
                    to: 1990,
                },
                "range 'from' (2010) must be <= 'to' (1990)",
            ),
            (
                CheckpointIntervalZero { found: Some(0) },
                "must be at least 1 when policy.checkpointing.enabled is true; got 0",
            ),
            (OverrideBaseNotObject, "base config must be a JSON object"),
            (
                OverrideKeyEmptySegment {
                    key: "training..seed".to_owned(),
                },
                "override key has an empty path segment: `training..seed`",
            ),
            (
                CheckpointForeignEntry {
                    dir: PathBuf::from("out/policy"),
                    entry: PathBuf::from("out/policy/notes.txt"),
                },
                "refusing to write a checkpoint: out/policy/notes.txt, found in out/policy, is \
                 not part of a checkpoint (manifest.bin, metadata.json, cuts/, basis/, states/); \
                 move it elsewhere or write the checkpoint to another directory",
            ),
            (
                PolicyPathCoversOutputDir {
                    value: "..".to_owned(),
                },
                "\"..\" names the output directory or one of its ancestors, which a checkpoint \
                 write would replace; choose another directory, such as \"./policy\"",
            ),
            (
                PolicyPathInRemovedDir {
                    value: "training".to_owned(),
                    relation: ClearedDirRelation::LiesInside,
                    cleared_dir: "training".to_owned(),
                },
                "\"training\" lies inside training, which a run removes whole before writing its \
                 outputs; choose a directory that neither contains nor lies inside it, such as \
                 \"./policy\"",
            ),
            (
                PolicyPathInWrittenDir {
                    value: "simulation".to_owned(),
                    relation: ClearedDirRelation::Names,
                    cleared_dir: "simulation".to_owned(),
                },
                "\"simulation\" names simulation, which holds files a run writes and a \
                 checkpoint write would replace; choose a directory that neither names nor \
                 contains it, such as \"./policy\"",
            ),
            (
                ForwardPassExportWithoutTraining,
                "forward passes are exported only by a run that trains, but training.enabled \
                 is false; set training.enabled to true or remove exports.forward_passes",
            ),
            (
                StatisticsForwardPassesWithoutExport,
                "forward-pass statistics need exported forward passes, but exports.forward_passes is not set; set exports.forward_passes or set exports.statistics.forward_passes to false",
            ),
            (
                StatisticsSimulationWithoutSimulation,
                "simulation statistics need a simulation, but simulation.enabled is false; set simulation.enabled to true or set exports.statistics.simulation to false",
            ),
            (IterationCountZero, "count must be at least 1"),
            (
                IterationIntervalZero,
                "interval_iterations must be at least 1",
            ),
            (
                IterationListEmpty,
                "values is empty; list at least one iteration",
            ),
            (
                IterationListHoldsZero,
                "iterations start at 1; remove 0 from values",
            ),
            (
                IterationListedTwice { iteration: 3 },
                "iteration 3 is listed more than once; list each iteration once",
            ),
            (
                IterationListNotIncreasing {
                    earlier: 4,
                    later: 2,
                },
                "values must be in increasing order, but 2 follows 4; sort the list",
            ),
            (
                IterationAboveLimit {
                    iteration: 6,
                    limit: 5,
                },
                "iteration 6 is above the largest iteration_limit (5) in \
                 training.stopping_rules, so the run never reaches it; remove it or raise the \
                 limit",
            ),
        ];
        assert_eq!(
            table.len() + duals_export_texts().len(),
            ConfigReason::samples().len()
        );
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }

        assert_eq!(
            CheckpointIntervalZero { found: None }.to_string(),
            "must be at least 1 when policy.checkpointing.enabled is true; got no value"
        );
        for (relation, expected) in [
            (ClearedDirRelation::Names, "names"),
            (ClearedDirRelation::Contains, "contains"),
            (ClearedDirRelation::LiesInside, "lies inside"),
        ] {
            assert_eq!(relation.to_string(), expected);
        }
    }
}
