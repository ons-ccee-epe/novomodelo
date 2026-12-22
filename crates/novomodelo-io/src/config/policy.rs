//! Policy directory and checkpointing configuration types for `config.json → policy`.

use serde::{Deserialize, Deserializer, Serialize, de};

use std::fmt;
use std::num::NonZeroU64;
use std::path::{Component, Path, PathBuf};

use crate::LoadError;
use crate::output::policy::{check_checkpoint_replaceable, checkpoint_target};
use crate::output::{Clearing, OutputError, cleared_output_dirs};
use crate::schema_reason::SchemaReason;
use crate::schema_reason::config::{ClearedDirRelation, ConfigReason};

/// Policy initialization mode (`config.json → policy.mode`).
///
/// Controls whether the training phase starts from scratch, warm-starts from
/// a prior policy's rows, or resumes a checkpointed training run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PolicyMode {
    /// Start training from an empty future-cost function.
    Fresh,
    /// Load rows from a prior policy checkpoint and continue training.
    WarmStart,
    /// Resume a previously interrupted training run from its checkpoint and
    /// continue it as that run would have continued: the iteration numbering,
    /// each row's role, binding record and stored trial state, and each
    /// scenario's own LP basis are restored.
    Resume,
}

impl fmt::Display for PolicyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PolicyMode::Fresh => f.write_str("fresh"),
            PolicyMode::WarmStart => f.write_str("warm_start"),
            PolicyMode::Resume => f.write_str("resume"),
        }
    }
}

/// What a run does with its policy directory, which decides what
/// [`PolicyConfig::check_dir`] refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyDirIntent {
    /// The run only reads the policy directory.
    Read,
    /// The run writes a checkpoint there, replacing the directory.
    Replace,
}

/// Boundary-row configuration for terminal-stage FCF coupling.
///
/// When present, the solver loads rows from a source Novomodelo policy
/// checkpoint and injects them as fixed boundary conditions at the
/// terminal stage of the current study. The loader selects the source pool
/// whose priced state date equals this study's last stage `end_date`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BoundaryPolicy {
    /// Path to the source policy checkpoint directory (a different study's
    /// output). Resolved relative to the case (input) directory, like every
    /// other input; an absolute path is used as-is. NOT relative to this run's
    /// output directory. Only its `manifest.bin` and the `cuts/` file priced at
    /// this study's last stage `end_date` are needed; `states/` and `basis/` are
    /// never opened. Every file in `cuts/` must still be a valid cuts file, since
    /// the loader reads each one's header to find that pool.
    pub path: String,

    /// A source slot pricing an entity or commitment this study does not
    /// model is dropped during reconciliation either way. Left `false`, the
    /// drop is recorded in the reconciliation report and the load proceeds;
    /// set `true`, the load is rejected, naming every dropping family and
    /// its count.
    #[serde(default)]
    pub strict: bool,

    /// Which rows of the boundary pool this run holds. `active` keeps the
    /// active flag the source run wrote on each row, so a row its selection
    /// method deactivated or `max_active_per_stage` evicted stays out of every
    /// LP of this run. `all` holds every row of the pool. A `resume` is refused
    /// when the value changes the rows the interrupted run held.
    #[serde(default, deserialize_with = "deserialize_boundary_row_set")]
    pub cut_set: BoundaryRowSet,
}

/// Prefixes the derived error with the key, as `simulation.cut_set` does:
/// `parse_config` takes the first backticked word as the field.
fn deserialize_boundary_row_set<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BoundaryRowSet, D::Error> {
    BoundaryRowSet::deserialize(deserializer)
        .map_err(|e| de::Error::custom(format_args!("`policy.boundary.cut_set`: {e}")))
}

/// The rows of the boundary pool a run holds
/// (`config.json → policy.boundary.cut_set`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum BoundaryRowSet {
    /// Every row of the pool, whatever its active flag.
    All,
    /// Only the rows the source run left active.
    #[default]
    Active,
}

impl BoundaryPolicy {
    /// The source checkpoint directory, resolved against the CASE (input) dir —
    /// an external source checkpoint, never the current run's output dir; an
    /// absolute [`Self::path`] passes through unchanged.
    #[must_use]
    pub fn checkpoint_path(&self, case_dir: &Path) -> PathBuf {
        case_dir.join(&self.path)
    }
}

/// Policy directory settings (`config.json → policy`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PolicyConfig {
    /// Policy directory, resolved against the output directory unless absolute. A checkpoint write replaces the whole directory, so an empty path, `.`, `..`, the output directory and its ancestors are refused. So is a directory that names or contains one a run clears before writing its outputs, such as `simulation/solver` or `training/solver`, or that lies inside one a run removes whole, such as `simulation/costs`.
    ///
    /// This directory only holds whole checkpoints. A run whose training ends in an error writes its policy to the sibling directory `<path>.partial`, replacing one already there, and leaves this directory as the last whole checkpoint left it; a later run leaves that sibling in place. A run reads the sibling only when `policy.path` names it, and a `resume` of it is refused.
    pub path: String,

    /// Initialization mode: `"fresh"`, `"warm_start"`, or `"resume"`.
    ///
    /// A `resume` is refused at load when the checkpoint cannot continue the run as the run that wrote it would have: it was written with another number of forward passes; the run uses `level1` on a study with a stage strictly between the first and the last, and the checkpoint holds no trial-state history, or holds a window while the run keeps every trial state, or holds a shorter window than the run's `lookback_iterations`; the run sets `max_active_per_stage` or the `dynamic` method and the checkpoint holds no binding records; or the run that wrote it ended in an error, which makes it a partial policy. A `warm_start` is not refused for any of these.
    pub mode: PolicyMode,

    /// Checkpoint settings.
    pub checkpointing: CheckpointingConfig,

    /// Optional boundary-row policy for terminal-stage coupling.
    #[serde(default)]
    pub boundary: Option<BoundaryPolicy>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            path: "./policy".to_string(),
            mode: PolicyMode::Fresh,
            checkpointing: CheckpointingConfig::default(),
            boundary: None,
        }
    }
}

impl PolicyConfig {
    /// Refuses a [`Self::path`] that names the output directory or one of its
    /// ancestors wherever the output directory is.
    pub(crate) fn check_path(&self, config_path: &Path) -> Result<(), LoadError> {
        let names_a_subdirectory = normalize_lexically(Path::new(&self.path))
            .components()
            .any(|component| matches!(component, Component::Normal(_)));
        if names_a_subdirectory {
            Ok(())
        } else {
            Err(output_dir_or_ancestor_refusal(config_path, &self.path))
        }
    }

    /// Refuses a [`Self::path`] that, resolved against `output_dir`, reaches the
    /// output directory or one of its ancestors, names or contains a directory a
    /// run clears before writing its outputs, or lies inside one a run removes
    /// whole. A symbolic link at the policy path is checked both where it sits
    /// and where it points. For [`PolicyDirIntent::Replace`], the policy
    /// directory must also be one a checkpoint write may replace.
    ///
    /// The comparisons are lexical, so nothing is created or canonicalised; the
    /// only link read is the one at the policy path.
    ///
    /// # Errors
    ///
    /// - [`LoadError::SchemaError`] on `policy.path`, labelled with
    ///   `config_path`, for each refusal above.
    /// - [`LoadError::IoError`] when a path cannot be made absolute, or the
    ///   policy path or its entries cannot be inspected.
    pub fn check_dir(
        &self,
        config_path: &Path,
        output_dir: &Path,
        intent: PolicyDirIntent,
    ) -> Result<(), LoadError> {
        self.check_path(config_path)?;

        let absolute = |path: &Path, reported: &Path| {
            std::path::absolute(path)
                .map(|absolute| normalize_lexically(&absolute))
                .map_err(|source| LoadError::IoError {
                    path: reported.to_path_buf(),
                    source,
                })
        };
        let out = absolute(output_dir, output_dir)?;
        let link = output_dir.join(&self.path);
        let to_load_error = |err: OutputError| match err {
            OutputError::IoError { path, source } => LoadError::IoError { path, source },
            OutputError::ForeignEntry { dir, entry } => LoadError::SchemaError {
                path: config_path.to_path_buf(),
                field: "policy.path".to_string(),
                reason: SchemaReason::Config(ConfigReason::CheckpointForeignEntry {
                    dir: dir.into_boxed_path(),
                    entry: entry.into_boxed_path(),
                }),
            },
            err @ (OutputError::SerializationError { .. }
            | OutputError::SchemaError { .. }
            | OutputError::ManifestError { .. }) => LoadError::IoError {
                path: link.clone(),
                source: std::io::Error::other(err),
            },
        };
        check_against_output_dir(config_path, &self.path, &absolute(&link, output_dir)?, &out)?;

        let target = checkpoint_target(&link).map_err(to_load_error)?;
        if target != link {
            let target_dir = absolute(&target, &target)?;
            let value = format!("{} -> {}", self.path, target_dir.display());
            check_against_output_dir(config_path, &value, &target_dir, &out)?;
        }

        if intent == PolicyDirIntent::Replace {
            check_checkpoint_replaceable(&link).map_err(to_load_error)?;
        }
        Ok(())
    }
}

/// `dir` and `out` must be absolute and lexically normalised.
fn check_against_output_dir(
    config_path: &Path,
    value: &str,
    dir: &Path,
    out: &Path,
) -> Result<(), LoadError> {
    if out.starts_with(dir) {
        return Err(output_dir_or_ancestor_refusal(config_path, value));
    }
    for (cleared_dir, clearing) in cleared_output_dirs() {
        let cleared = normalize_lexically(&out.join(&cleared_dir));
        let relation = if dir == cleared {
            ClearedDirRelation::Names
        } else if cleared.starts_with(dir) {
            ClearedDirRelation::Contains
        } else if clearing == Clearing::WholeTree && dir.starts_with(&cleared) {
            ClearedDirRelation::LiesInside
        } else {
            continue;
        };
        return Err(cleared_dir_refusal(
            config_path,
            value,
            relation,
            &cleared_dir,
            clearing,
        ));
    }
    Ok(())
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) =>
            {
                normalized.pop();
            }
            Component::ParentDir
            | Component::Normal(_)
            | Component::RootDir
            | Component::Prefix(_) => normalized.push(component),
        }
    }
    normalized
}

fn output_dir_or_ancestor_refusal(config_path: &Path, value: &str) -> LoadError {
    LoadError::SchemaError {
        path: config_path.to_path_buf(),
        field: "policy.path".to_string(),
        reason: SchemaReason::Config(ConfigReason::PolicyPathCoversOutputDir {
            value: value.to_string(),
        }),
    }
}

fn cleared_dir_refusal(
    config_path: &Path,
    value: &str,
    relation: ClearedDirRelation,
    cleared_dir: &Path,
    clearing: Clearing,
) -> LoadError {
    // Output-relative, so spelled with `/` on every platform like the other cleared directories.
    let cleared_dir = cleared_dir
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/");
    let value = value.to_string();
    let reason = match clearing {
        Clearing::WholeTree => ConfigReason::PolicyPathInRemovedDir {
            value,
            relation,
            cleared_dir,
        },
        Clearing::NamedFiles => ConfigReason::PolicyPathInWrittenDir {
            value,
            relation,
            cleared_dir,
        },
    };
    LoadError::SchemaError {
        path: config_path.to_path_buf(),
        field: "policy.path".to_string(),
        reason: SchemaReason::Config(reason),
    }
}

/// Periodic checkpoint settings (`config.json → policy.checkpointing`). Each periodic checkpoint replaces the previous one in the policy directory, so only the latest is kept.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
#[serde(default, deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CheckpointingConfig {
    /// Write periodic checkpoints during training. Off when absent. When true, `interval_iterations` must be at least 1.
    #[serde(default)]
    pub enabled: Option<bool>,

    /// Iteration that writes the first periodic checkpoint. Defaults to `interval_iterations`. Iteration numbers are absolute: a resumed run continues the numbering of the run it resumes.
    #[serde(default)]
    pub initial_iteration: Option<u32>,

    /// Iterations between periodic checkpoints, counted from `initial_iteration`. Required, and at least 1, when `enabled` is true.
    #[serde(default)]
    pub interval_iterations: Option<u32>,

    /// Reserved and not read: a checkpoint holds the LP bases of the run's scenarios whatever its value.
    #[serde(default)]
    pub store_basis: Option<bool>,

    /// Reserved and not read: checkpoint files are written uncompressed whatever its value.
    #[serde(default)]
    pub compress: Option<bool>,
}

/// Resolved periodic checkpoint schedule; [`Config::checkpoint_schedule`](super::Config::checkpoint_schedule)
/// is its only producer.
///
/// A periodic checkpoint is written at [`Self::first_iteration`] and every
/// [`Self::interval`] iterations after it. Iteration numbers are absolute, so a
/// resumed run keeps the schedule of the run it resumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSchedule {
    pub(super) first_iteration: u64,
    pub(super) interval: NonZeroU64,
}

impl CheckpointSchedule {
    /// Absolute iteration that writes the first periodic checkpoint.
    #[must_use]
    pub fn first_iteration(self) -> u64 {
        self.first_iteration
    }

    /// Iterations between periodic checkpoints.
    #[must_use]
    pub fn interval(self) -> NonZeroU64 {
        self.interval
    }

    /// Whether the absolute `iteration` writes a periodic checkpoint.
    #[must_use]
    pub fn fires_at(self, iteration: u64) -> bool {
        iteration >= self.first_iteration && (iteration - self.first_iteration) % self.interval == 0
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{BoundaryPolicy, BoundaryRowSet, CheckpointSchedule};
    use std::num::NonZeroU64;

    #[test]
    fn boundary_cut_set_defaults_to_active() {
        let absent: BoundaryPolicy = serde_json::from_str(r#"{"path": "b"}"#).unwrap();
        assert_eq!(absent.cut_set, BoundaryRowSet::Active);

        let all: BoundaryPolicy =
            serde_json::from_str(r#"{"path": "b", "cut_set": "all"}"#).unwrap();
        assert_eq!(all.cut_set, BoundaryRowSet::All);

        let err = serde_json::from_str::<BoundaryPolicy>(r#"{"path": "b", "cut_set": "some"}"#)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("`policy.boundary.cut_set`: unknown variant `some`"),
            "{err}"
        );
    }

    #[test]
    fn schedule_fires_at_the_first_iteration_and_every_interval_after() {
        let schedule = CheckpointSchedule {
            first_iteration: 3,
            interval: NonZeroU64::new(2).unwrap(),
        };
        for iteration in [3, 5, 7] {
            assert!(schedule.fires_at(iteration), "must fire at {iteration}");
        }
        for iteration in [1, 2, 4, 6] {
            assert!(
                !schedule.fires_at(iteration),
                "must not fire at {iteration}"
            );
        }
    }
}
