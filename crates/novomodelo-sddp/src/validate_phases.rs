//! The pre-solver validation pipeline behind `novomodelo validate` and
//! `novomodelo.io.validate`, and the metadata that names the phase a failure came from.
//!
//! [`validate_study`] is the single pipeline both front ends present: it builds the
//! study the way `novomodelo run` does and loads the policy the run would load, so every
//! refusal that the run reaches while constructing the study or loading a
//! configured policy is reached here too. [`PrepPhase`] and
//! [`prep_phase_metadata`] derive the human-readable file label and the structured
//! error-kind string from a [`SddpError`].
//!
//! # Why this lives in `novomodelo-sddp`
//!
//! The pipeline and the mapping touch [`SddpError`] variants and the study
//! constructors, which are defined here. `novomodelo-io` cannot import from `novomodelo-sddp`
//! (that would create a cycle), so the shared logic must live in `novomodelo-sddp` or
//! above it in the dependency graph.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use novomodelo_core::{EntityId, Hydro, System, hydro_label};
use novomodelo_io::config::{InflowNonNegativityMethod, InflowResidualDistribution};
use novomodelo_io::{CaseArtifacts, Config, ErrorKind, LoadError, PolicyMode, ReportEntry};

use crate::hydro_models::prepare_hydro_models_from_artifacts;
use crate::policy::full_fcf_load::{
    CheckedFullFcfLoad, FullFcfLoadError, FullFcfLoadKind, check_full_fcf_load, locate_policy_dir,
};
use crate::policy::policy_load::check_resume_boundary;
use crate::setup::{RunPhasePlan, has_par_model};
use crate::validation_reason::{InflowResidualWarning, NonpositiveMeanHydro, PolicyLoadWarning};
use crate::{
    BoundaryReconciliation, ErrorClass, SddpError, StudyParams, StudySetup, prepare_stochastic,
    reconcile_boundary_policy, resolve_boundary_state_requirements,
    validate_generic_constraint_parameters,
};

// ── PrepPhase ─────────────────────────────────────────────────────────────────

/// Which pre-solver preparation phase produced an error.
///
/// Each variant corresponds to the SDDP preparation steps that
/// follow the six-layer novomodelo-io loading pipeline:
///
/// | Phase                | Function called                            | Typical trigger file                  |
/// |----------------------|--------------------------------------------|---------------------------------------|
/// | [`Config`]           | `StudyParams::from_config`                 | `config.json`                         |
/// | [`Stochastic`]       | `prepare_stochastic`                       | `scenarios/inflow_history.parquet`    |
/// | [`HydroModels`]      | `prepare_hydro_models_from_artifacts`      | `system/hydro_production_models.json` |
/// | [`GenericConstraints`] | `validate_generic_constraint_parameters` | `constraints/`                        |
/// | [`StudySetup`]       | `StudySetup::new_from_params`              | `scenarios/`                          |
/// | [`Boundary`]         | `resolve_boundary_state_requirements`, `StudySetup::new_from_params`, `reconcile_boundary_policy`, `check_resume_boundary` | `policy.boundary` |
///
/// [`Config`]: PrepPhase::Config
/// [`Stochastic`]: PrepPhase::Stochastic
/// [`HydroModels`]: PrepPhase::HydroModels
/// [`GenericConstraints`]: PrepPhase::GenericConstraints
/// [`StudySetup`]: PrepPhase::StudySetup
/// [`Boundary`]: PrepPhase::Boundary
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepPhase {
    /// `StudyParams::from_config` (config.json parsing and semantic validation).
    Config,
    /// `prepare_stochastic` (PAR estimation, opening trees, stochastic context).
    Stochastic,
    /// `prepare_hydro_models_from_artifacts` (production/evaporation models).
    HydroModels,
    /// Scalar-parameter resolution and constraint validation (no-boundary decks only; boundary decks run this inside `StudySetup::new`).
    GenericConstraints,
    /// `StudySetup::new_from_params` on a deck without a boundary
    /// policy, which builds the scenario libraries and runs the forward-scheme
    /// historical checks. A deck with a boundary policy reports the same failure as
    /// [`PrepPhase::Boundary`], so the kinds that deck reports do not change.
    StudySetup,
    /// The boundary-policy steps of a deck with `config.policy.boundary` set: the
    /// requirements read (`resolve_boundary_state_requirements`), study construction
    /// (`StudySetup::new_from_params`), `reconcile_boundary_policy`
    /// (checkpoint reconciliation against the terminal entity manifest) and, for a
    /// resume, `check_resume_boundary` (the reconciled rows against the checkpoint's
    /// terminal pool).
    Boundary,
}

// ── validate_study ────────────────────────────────────────────────────────────

/// The loaded case and the parsed configuration [`validate_study`] checks.
#[derive(Debug)]
pub struct ValidateRequest<'a> {
    /// The case directory, for the files `prepare_stochastic` and the boundary
    /// checkpoint read from disk.
    pub case_dir: &'a Path,
    /// The parsed `config.json` (with any front-end overrides applied).
    pub config: &'a Config,
    /// The loaded system.
    pub system: System,
    /// The pre-parsed case artifacts.
    pub artifacts: CaseArtifacts,
    /// The directory a configured policy is read from, under `config.policy.path`.
    pub output_dir: &'a Path,
}

/// What [`validate_study`] hands back when every check passes.
#[derive(Debug)]
pub struct ValidatedStudy {
    /// The system after `prepare_stochastic` (estimated PAR models included).
    pub system: System,
    /// The boundary reconciliation, when `config.policy.boundary` is set.
    pub boundary: Option<BoundaryReconciliation>,
    /// Warnings raised by the checks, for the front ends to render.
    pub warnings: Vec<StudyWarning>,
    /// The policy load the run would apply and the checks it passed, when one is configured.
    pub policy_load: Option<PolicyLoadSummary>,
}

/// A warning [`validate_study`] raises while every check still passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StudyWarning {
    /// A warning the configured policy load raised.
    PolicyLoad {
        /// The configured load.
        load: FullFcfLoadKind,
        /// The located policy directory.
        policy_dir: PathBuf,
        /// The typed warning.
        warning: PolicyLoadWarning,
    },
    /// A `lognormal_3p` inflow-residual warning.
    InflowResidual(InflowResidualWarning),
}

impl StudyWarning {
    /// The report entry the front ends print for this warning.
    #[must_use]
    pub fn to_report_entry(&self) -> ReportEntry {
        let (kind, file, message) = match self {
            Self::PolicyLoad {
                load,
                policy_dir,
                warning,
            } => (
                policy_load_error_kind(*load),
                policy_dir.display().to_string(),
                warning.to_string(),
            ),
            Self::InflowResidual(warning) => {
                let file = match warning {
                    InflowResidualWarning::NonpositiveSeasonalMeans { .. } => "scenarios/",
                    InflowResidualWarning::NegativeInflowPossible => "config.json",
                };
                (
                    ErrorKind::ModelQuality,
                    file.to_owned(),
                    warning.to_string(),
                )
            }
        };
        ReportEntry {
            kind: format!("{kind:?}"),
            file,
            entity: None,
            message,
            locator: None,
            diagnostic: None,
        }
    }
}

/// A failed [`PrepPhase`] and the error it raised.
#[derive(Debug)]
pub struct PhaseFailure {
    /// The phase that failed.
    pub phase: PrepPhase,
    /// The error the phase raised.
    pub error: SddpError,
}

impl PhaseFailure {
    /// The stable error-kind string programmatic callers filter on.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        prep_phase_metadata(self.phase, &self.error).0
    }

    /// The `"<file label>: <message>"` line both front ends present.
    #[must_use]
    pub fn report(&self) -> String {
        format!(
            "{}: {}",
            prep_phase_metadata(self.phase, &self.error).1,
            self.error
        )
    }
}

/// The policy load a run would apply, and how many stored bases it would leave out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyLoadSummary {
    /// Which load the run applies.
    pub load: FullFcfLoadKind,
    /// Stored bases that do not fit the study and would be left out.
    pub unused_stored_bases: usize,
}

/// A configured policy that passed every load check, and the warnings the load raised.
#[derive(Debug, Clone)]
pub struct PolicyLoadReport {
    /// What the load accepted.
    pub summary: PolicyLoadSummary,
    /// One [`StudyWarning::PolicyLoad`] per warning the load emitted, in emission order.
    pub warnings: Vec<StudyWarning>,
}

/// A configured policy the run would refuse.
#[derive(Debug)]
pub struct PolicyLoadFailure {
    /// The load that was checked.
    pub load: FullFcfLoadKind,
    /// The policy directory the load read.
    pub policy_dir: PathBuf,
    /// The step of the load that failed, boxed so the `Result`s carrying this failure stay small.
    pub error: Box<FullFcfLoadError>,
}

impl PolicyLoadFailure {
    /// The stable error-kind string programmatic callers filter on.
    #[must_use]
    pub fn kind(&self) -> String {
        if self.error.class() == ErrorClass::Io {
            "IoError".to_owned()
        } else {
            format!("{:?}", policy_load_error_kind(self.load))
        }
    }

    /// The `"<policy directory>: <message>"` line both front ends present.
    #[must_use]
    pub fn report(&self) -> String {
        format!("{}: {}", self.policy_dir.display(), self.error)
    }
}

/// Why [`validate_study`] stopped.
#[derive(Debug)]
pub enum ValidateFailure {
    /// `config.json` names a policy directory the run refuses before training or a
    /// scenario source the study cannot resolve.
    ConfigLoad(LoadError),
    /// A preparation phase failed.
    Phase(PhaseFailure),
    /// The configured warm-start, resume or simulation-only policy cannot be loaded.
    PolicyLoad(PolicyLoadFailure),
}

fn at(phase: PrepPhase) -> impl FnOnce(SddpError) -> ValidateFailure {
    move |error| ValidateFailure::Phase(PhaseFailure { phase, error })
}

fn run_phase_plan(setup: &StudySetup, config: &Config) -> RunPhasePlan {
    RunPhasePlan::resolve(
        config.training.enabled,
        setup.simulation_config.n_scenarios > 0,
    )
}

fn configured_full_fcf_load(plan: RunPhasePlan, mode: PolicyMode) -> Option<FullFcfLoadKind> {
    match (plan, mode) {
        (RunPhasePlan::TrainedThenSimulated, PolicyMode::WarmStart) => {
            Some(FullFcfLoadKind::WarmStart)
        }
        (RunPhasePlan::TrainedThenSimulated, PolicyMode::Resume) => Some(FullFcfLoadKind::Resume),
        (RunPhasePlan::SimulateFromPolicy, _) => Some(FullFcfLoadKind::SimulationOnly),
        (RunPhasePlan::TrainedThenSimulated, PolicyMode::Fresh) | (RunPhasePlan::Nothing, _) => {
            None
        }
    }
}

fn policy_load_error_kind(load: FullFcfLoadKind) -> ErrorKind {
    match load {
        FullFcfLoadKind::WarmStart => ErrorKind::WarmStartIncompatible,
        FullFcfLoadKind::Resume => ErrorKind::ResumeIncompatible,
        FullFcfLoadKind::SimulationOnly => ErrorKind::SimulationPolicyIncompatible,
    }
}

/// Check the policy `config` asks the run to load, without applying it.
///
/// The load is selected the way `novomodelo run` selects it, from the training flag,
/// the simulation scenario count and `config.policy.mode`, and the policy is read
/// from `output_dir` joined with the study's policy path. Nothing is written and
/// `setup` is not changed.
///
/// # Errors
///
/// Returns the [`PolicyLoadFailure`] naming the load step the run would refuse.
pub fn check_configured_policy_load(
    system: &System,
    setup: &StudySetup,
    config: &Config,
    output_dir: &Path,
) -> Result<Option<PolicyLoadReport>, PolicyLoadFailure> {
    check_configured_full_fcf_load(system, setup, config, output_dir)
        .map(|loaded| loaded.map(|(_, report)| report))
}

/// [`check_configured_policy_load`] that also returns the checked load, for a
/// caller that applies it.
///
/// # Errors
///
/// Returns the [`PolicyLoadFailure`] naming the load step the run would refuse.
pub fn check_configured_full_fcf_load(
    system: &System,
    setup: &StudySetup,
    config: &Config,
    output_dir: &Path,
) -> Result<Option<(CheckedFullFcfLoad, PolicyLoadReport)>, PolicyLoadFailure> {
    let plan = run_phase_plan(setup, config);
    let Some(load) = configured_full_fcf_load(plan, config.policy.mode) else {
        return Ok(None);
    };

    let policy_dir = output_dir.join(&setup.policy_path);
    let failed = |error| PolicyLoadFailure {
        load,
        policy_dir: policy_dir.clone(),
        error: Box::new(error),
    };
    let located = locate_policy_dir(load, output_dir, setup).map_err(failed)?;
    let mut warnings = Vec::new();
    let checked = check_full_fcf_load(load, &located, system, setup, &mut |warning| {
        warnings.push(StudyWarning::PolicyLoad {
            load,
            policy_dir: located.clone(),
            warning: warning.clone(),
        });
    })
    .map_err(failed)?;

    let report = PolicyLoadReport {
        summary: PolicyLoadSummary {
            load,
            unused_stored_bases: checked.unused_stored_bases().map_or(0, |u| u.count),
        },
        warnings,
    };
    Ok(Some((checked, report)))
}

/// Warnings for a `lognormal_3p` study whose solves can take the normal residual. Raised
/// by validation only; inert under `normal` and without a PAR model.
fn inflow_residual_warnings(
    config: &Config,
    system: &System,
    has_par_model: bool,
) -> Vec<InflowResidualWarning> {
    if config.modeling.inflow_residual.distribution != InflowResidualDistribution::Lognormal3p
        || !has_par_model
    {
        return Vec::new();
    }

    let mut nonpositive_means = NonpositiveMeans::new();
    for model in system.inflow_models() {
        if model.mean_m3s > 0.0 {
            continue;
        }
        // A pre-study stage has a negative id.
        let Ok(stage) = usize::try_from(model.stage_id) else {
            continue;
        };
        let season = system
            .stages()
            .iter()
            .find(|candidate| candidate.id == model.stage_id)
            .and_then(|candidate| candidate.season_id);
        let (seasons, stages) = nonpositive_means.entry(model.hydro_id).or_default();
        match season {
            Some(season) => seasons.insert(season),
            None => stages.insert(stage),
        };
    }

    let mut warnings = Vec::new();
    if !nonpositive_means.is_empty() {
        warnings.push(nonpositive_seasonal_means(
            &nonpositive_means,
            system.hydros(),
        ));
    }
    if config.modeling.inflow_non_negativity.method == InflowNonNegativityMethod::None {
        warnings.push(InflowResidualWarning::NegativeInflowPossible);
    }
    warnings
}

/// Seasons and, for stages without a season, stage ids, per hydro.
type NonpositiveMeans = BTreeMap<EntityId, (BTreeSet<usize>, BTreeSet<usize>)>;

const NONPOSITIVE_MEAN_HYDROS_NAMED: usize = 10;

fn nonpositive_seasonal_means(means: &NonpositiveMeans, hydros: &[Hydro]) -> InflowResidualWarning {
    InflowResidualWarning::NonpositiveSeasonalMeans {
        named: means
            .iter()
            .take(NONPOSITIVE_MEAN_HYDROS_NAMED)
            .map(|(&hydro, (seasons, stages))| NonpositiveMeanHydro {
                hydro: hydro_label(hydros, hydro),
                seasons: inclusive_ranges(seasons),
                stages: inclusive_ranges(stages),
            })
            .collect(),
        unnamed: means.len().saturating_sub(NONPOSITIVE_MEAN_HYDROS_NAMED),
    }
}

fn inclusive_ranges(numbers: &BTreeSet<usize>) -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &number in numbers {
        match ranges.last_mut() {
            Some((_, end)) if *end + 1 == number => *end = number,
            _ => ranges.push((number, number)),
        }
    }
    ranges
}

/// Run every pre-solver check `novomodelo run` reaches before it starts solving, in
/// the order the run reaches them, stopping at the first failure.
///
/// A deck without a boundary policy runs the generic-constraint parameter guard
/// before it builds the study, so a scalar-parameter gap keeps
/// [`PrepPhase::GenericConstraints`]; its study-construction failures report
/// [`PrepPhase::StudySetup`]. A deck with a boundary policy skips the standalone
/// guard (construction runs it) and reports every construction failure as
/// [`PrepPhase::Boundary`].
///
/// A configured warm-start, resume or simulation-only policy is checked with
/// [`check_configured_policy_load`] after the study is built and before the
/// boundary policy is reconciled, the order the run applies them. A resume is
/// applied to the study before the reconciliation, and the reconciled boundary is
/// compared with the checkpoint's terminal pool ([`check_resume_boundary`]), so a
/// boundary the run would refuse for a resume is refused here. The boundary policy
/// is reconciled only when the run trains, as only a training run injects it.
///
/// # Errors
///
/// Returns [`ValidateFailure::ConfigLoad`] when the policy directory is refused
/// or the training scenario source cannot be resolved,
/// [`ValidateFailure::PolicyLoad`] when the configured policy
/// cannot be loaded, and [`ValidateFailure::Phase`] with the failing
/// [`PrepPhase`] for every other check.
pub fn validate_study(request: ValidateRequest<'_>) -> Result<ValidatedStudy, ValidateFailure> {
    let ValidateRequest {
        case_dir,
        config,
        system,
        mut artifacts,
        output_dir,
    } = request;

    let config_path = case_dir.join("config.json");
    config
        .policy
        .check_dir(&config_path, output_dir, config.policy_dir_intent())
        .map_err(ValidateFailure::ConfigLoad)?;
    let params = StudyParams::from_config(
        config,
        std::mem::take(&mut artifacts.scalar_parameters),
        std::mem::take(&mut artifacts.generic_scenario),
    )
    .map_err(at(PrepPhase::Config))?;
    let training_source = config
        .training_scenario_source(&config_path)
        .map_err(ValidateFailure::ConfigLoad)?;
    let requirements = resolve_boundary_state_requirements(case_dir, config, &system)
        .map_err(at(PrepPhase::Boundary))?;
    let prepared = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        config,
        params.seed,
        &training_source,
        requirements.inflow_lag_depth(),
    )
    .map_err(at(PrepPhase::Stochastic))?;
    let residual_warnings = inflow_residual_warnings(
        config,
        &prepared.system,
        has_par_model(&prepared.stochastic),
    );
    let hydro_models =
        prepare_hydro_models_from_artifacts(&prepared.system, &artifacts, false, None)
            .map_err(at(PrepPhase::HydroModels))?;

    let boundary_policy = config.policy.boundary.as_ref();
    let setup_phase = if boundary_policy.is_some() {
        PrepPhase::Boundary
    } else {
        validate_generic_constraint_parameters(
            &prepared.system,
            &hydro_models,
            &params.scalar_parameters,
            params.cost_scale_factor,
            &params.generic_scenario,
            &prepared.stochastic.entity_order()
                [prepared.stochastic.class_dimensions().load_bus_range()],
        )
        .map_err(at(PrepPhase::GenericConstraints))?;
        PrepPhase::StudySetup
    };
    let mut setup = StudySetup::new_from_params(
        &prepared.system,
        config,
        prepared.stochastic,
        hydro_models,
        requirements,
        params,
    )
    .map_err(at(setup_phase))?;

    let policy_load = check_configured_full_fcf_load(&prepared.system, &setup, config, output_dir)
        .map_err(ValidateFailure::PolicyLoad)?
        .map(|(checked, report)| {
            if report.summary.load == FullFcfLoadKind::Resume {
                checked.apply_to_training(&mut setup);
            }
            report
        });

    let boundary = boundary_policy
        .filter(|_| run_phase_plan(&setup, config) == RunPhasePlan::TrainedThenSimulated)
        .map(|bp| {
            let reconciled = reconcile_boundary_policy(&setup, &prepared.system, bp, case_dir)?;
            check_resume_boundary(&setup, &reconciled.cuts)?;
            Ok(reconciled)
        })
        .transpose()
        .map_err(at(PrepPhase::Boundary))?;

    let (policy_load, policy_warnings) =
        policy_load.map_or((None, Vec::new()), |r| (Some(r.summary), r.warnings));
    Ok(ValidatedStudy {
        system: prepared.system,
        boundary,
        warnings: residual_warnings
            .into_iter()
            .map(StudyWarning::InflowResidual)
            .chain(policy_warnings)
            .collect(),
        policy_load,
    })
}

// ── prep_phase_metadata ───────────────────────────────────────────────────────

/// Return the structured error kind and best-effort file label for a
/// preparation-phase error.
///
/// Both the CLI and the Python binding call this to derive:
///
/// * `kind` — a stable, camel-cased string suitable for programmatic filtering
///   (e.g. `"ConfigValidationError"`, `"StochasticPreparationError"`).
/// * `file_label` — a short relative path pointing to the file most likely
///   responsible for the error, suitable for user-facing diagnostics.
///
/// # Examples
///
/// ```rust
/// use novomodelo_sddp::validate_phases::{PrepPhase, prep_phase_metadata};
/// use novomodelo_sddp::{SddpError, ValidationReason};
///
/// let err = SddpError::Validation(ValidationReason::Internal(
///     "unsupported stopping rule".to_owned(),
/// ));
/// let (kind, file) = prep_phase_metadata(PrepPhase::Config, &err);
/// assert_eq!(kind, "ConfigValidationError");
/// assert_eq!(file, "config.json");
/// ```
#[must_use]
pub fn prep_phase_metadata(phase: PrepPhase, err: &SddpError) -> (&'static str, &'static str) {
    let kind = match phase {
        PrepPhase::Config => "ConfigValidationError",
        PrepPhase::Stochastic => "StochasticPreparationError",
        PrepPhase::HydroModels => "HydroModelsPreparationError",
        PrepPhase::GenericConstraints => "GenericConstraintValidationError",
        PrepPhase::StudySetup => "StudySetupError",
        PrepPhase::Boundary => "BoundaryReconciliationError",
    };

    let file_label = match (phase, err) {
        (PrepPhase::Stochastic, SddpError::Stochastic(_)) => "scenarios/inflow_history.parquet",
        (PrepPhase::Stochastic, _) | (PrepPhase::StudySetup, SddpError::Stochastic(_)) => {
            "scenarios/"
        }
        (PrepPhase::Config | PrepPhase::StudySetup, _) => "config.json",
        (PrepPhase::HydroModels, _) => "system/hydro_production_models.json",
        (PrepPhase::GenericConstraints, _) => "constraints/",
        (PrepPhase::Boundary, _) => "policy.boundary",
    };

    (kind, file_label)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io;

    use novomodelo_io::output::write_inflow_seasonal_stats;
    use novomodelo_io::{InflowSeasonalStatsRow, OutputError};
    use novomodelo_stochastic::{InsufficientDataReason, StochasticError};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::ValidationReason;

    fn copy_dir(src: &Path, dst: &Path) {
        fs::create_dir_all(dst).unwrap();
        for entry in fs::read_dir(src).unwrap() {
            let entry = entry.unwrap();
            let target = dst.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_dir(&entry.path(), &target);
            } else {
                fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    fn edit_json(path: &Path, edit: impl FnOnce(&mut Value)) {
        let mut value: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
        edit(&mut value);
        fs::write(path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
    }

    fn validate_case(
        base: &str,
        mutate: impl FnOnce(&Path),
    ) -> Result<ValidatedStudy, ValidateFailure> {
        let case = TempDir::new().unwrap();
        copy_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples")
                .join(base),
            case.path(),
        );
        mutate(case.path());
        let (loaded, _) = novomodelo_io::validate_case_with_artifacts(case.path()).unwrap();
        let config = novomodelo_io::parse_config(&case.path().join("config.json")).unwrap();
        validate_study(ValidateRequest {
            case_dir: case.path(),
            config: &config,
            system: loaded.system,
            artifacts: loaded.artifacts,
            output_dir: &case.path().join("output"),
        })
    }

    fn validate_toy_case(mutate: impl FnOnce(&Path)) -> Result<ValidatedStudy, ValidateFailure> {
        validate_case("1dtoy", mutate)
    }

    fn set_inflow_modeling(case: &Path, distribution: &str, method: &str) {
        edit_json(&case.join("config.json"), |config| {
            config["modeling"]["inflow_residual"] = json!({"distribution": distribution});
            config["modeling"]["inflow_non_negativity"] = json!({"method": method});
        });
    }

    fn write_zero_means_at_stages_0_and_2_in_reverse_order(case: &Path) {
        let rows: Vec<_> = (0..4)
            .rev()
            .map(|stage_id| InflowSeasonalStatsRow {
                hydro_id: EntityId(0),
                stage_id,
                mean_m3s: if stage_id % 2 == 0 { 0.0 } else { 40.0 },
                std_m3s: 10.0,
            })
            .collect();
        write_inflow_seasonal_stats(&case.join("scenarios/inflow_seasonal_stats.parquet"), &rows)
            .unwrap();
    }

    fn nonpositive_mean_message(items: &str) -> String {
        format!(
            "modeling.inflow_residual.distribution = \"lognormal_3p\": the seasonal mean inflow \
             is <= 0 at {items}; there the inflow takes the normal residual whenever its \
             conditional mean is not positive"
        )
    }

    const NEGATIVE_INFLOW_MESSAGE: &str = "modeling.inflow_residual.distribution = \"lognormal_3p\" \
         with modeling.inflow_non_negativity.method = \"none\": an inflow that takes the normal \
         residual can be negative";

    fn only_warning(validated: &ValidatedStudy) -> ReportEntry {
        match validated.warnings.as_slice() {
            [warning] => warning.to_report_entry(),
            other => panic!("expected one warning, got {other:?}"),
        }
    }

    fn phase_failure(result: Result<ValidatedStudy, ValidateFailure>) -> PhaseFailure {
        match result {
            Err(ValidateFailure::Phase(failure)) => failure,
            other => panic!("expected a phase failure, got {other:?}"),
        }
    }

    #[test]
    fn validate_study_accepts_a_valid_case_with_no_stage_warnings() {
        let validated = validate_toy_case(|_| {}).unwrap();
        assert!(validated.boundary.is_none());
        assert!(validated.warnings.is_empty());
        assert!(validated.policy_load.is_none());
    }

    #[test]
    fn validate_study_under_lognormal_3p_warns_once_about_nonpositive_seasonal_means() {
        let validated = validate_toy_case(|case| {
            set_inflow_modeling(case, "lognormal_3p", "truncation");
            write_zero_means_at_stages_0_and_2_in_reverse_order(case);
            edit_json(&case.join("system/hydros.json"), |hydros| {
                hydros["hydros"][0]["name"] = json!("FURNAS");
            });
        })
        .unwrap();
        let warning = only_warning(&validated);
        assert_eq!(warning.kind, "ModelQuality");
        assert_eq!(warning.file, "scenarios/");
        assert_eq!(warning.entity, None);
        assert_eq!(
            warning.message,
            nonpositive_mean_message("Hydro \"FURNAS\" (id=0) (stages 0, 2)")
        );
    }

    #[test]
    fn validate_study_under_lognormal_3p_names_a_shared_season_once() {
        let validated = validate_toy_case(|case| {
            set_inflow_modeling(case, "lognormal_3p", "truncation");
            write_zero_means_at_stages_0_and_2_in_reverse_order(case);
            edit_json(&case.join("system/hydros.json"), |hydros| {
                hydros["hydros"][0]["name"] = json!("FURNAS");
            });
            edit_json(&case.join("stages.json"), |stages| {
                for (stage, season) in stages["stages"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .zip([0, 1, 0, 1])
                {
                    stage["season_id"] = json!(season);
                }
            });
        })
        .unwrap();
        let warning = only_warning(&validated);
        assert_eq!(warning.file, "scenarios/");
        assert_eq!(
            warning.message,
            nonpositive_mean_message("Hydro \"FURNAS\" (id=0) (season 0)")
        );
    }

    #[test]
    fn nonpositive_seasonal_means_caps_and_compresses_the_hydro_list() {
        let mut means = NonpositiveMeans::new();
        means.insert(
            EntityId(0),
            (BTreeSet::from([0, 1, 2, 5]), BTreeSet::from([7])),
        );
        for hydro in 1..12 {
            means.insert(EntityId(hydro), (BTreeSet::from([3]), BTreeSet::new()));
        }
        let warning = nonpositive_seasonal_means(&means, &[]);
        let InflowResidualWarning::NonpositiveSeasonalMeans { named, unnamed } = &warning else {
            panic!("expected NonpositiveSeasonalMeans, got {warning:?}");
        };
        assert_eq!(*unnamed, 2);
        assert_eq!(named.len(), 10);
        assert_eq!(
            named[0],
            NonpositiveMeanHydro {
                hydro: hydro_label(&[], EntityId(0)),
                seasons: vec![(0, 2), (5, 5)],
                stages: vec![(7, 7)],
            }
        );
        assert_eq!(
            named[9],
            NonpositiveMeanHydro {
                hydro: hydro_label(&[], EntityId(9)),
                seasons: vec![(3, 3)],
                stages: Vec::new(),
            }
        );
        let others: Vec<String> = (1..10)
            .map(|hydro| format!("Hydro (id={hydro}) (season 3)"))
            .collect();
        let list = format!(
            "Hydro (id=0) (seasons 0-2, 5; stage 7), {}, and 2 more",
            others.join(", ")
        );
        assert!(warning.to_string().contains(&list), "{warning}");
    }

    #[test]
    fn validate_study_under_lognormal_3p_with_method_none_warns_about_negative_inflows() {
        let validated =
            validate_toy_case(|case| set_inflow_modeling(case, "lognormal_3p", "none")).unwrap();
        let warning = only_warning(&validated);
        assert_eq!(warning.kind, "ModelQuality");
        assert_eq!(warning.file, "config.json");
        assert_eq!(warning.entity, None);
        assert_eq!(warning.message, NEGATIVE_INFLOW_MESSAGE);
    }

    #[test]
    fn validate_study_under_normal_adds_no_inflow_residual_warning() {
        let validated = validate_toy_case(|case| {
            set_inflow_modeling(case, "normal", "none");
            write_zero_means_at_stages_0_and_2_in_reverse_order(case);
        })
        .unwrap();
        assert!(validated.warnings.is_empty(), "{:?}", validated.warnings);
    }

    #[test]
    fn validate_study_under_lognormal_3p_without_a_par_model_adds_no_warning() {
        let validated = validate_case("deterministic/d01-thermal-dispatch", |case| {
            set_inflow_modeling(case, "lognormal_3p", "none");
        })
        .unwrap();
        assert!(validated.warnings.is_empty(), "{:?}", validated.warnings);
    }

    #[test]
    fn validate_study_refuses_a_forward_historical_case_at_study_setup() {
        let failure = phase_failure(validate_toy_case(|case| {
            edit_json(&case.join("config.json"), |config| {
                config["training"]["scenario_source"]["inflow"] = json!({"scheme": "historical"});
            });
        }));
        assert_eq!(failure.phase, PrepPhase::StudySetup);
        assert_eq!(failure.kind(), "StudySetupError");
        assert!(
            failure.report().starts_with(
                "scenarios/: stochastic error: insufficient data: no valid historical windows found"
            ),
            "got: {}",
            failure.report()
        );
    }

    #[test]
    fn validate_study_runs_the_generic_constraint_guard_before_study_setup_without_a_boundary() {
        let failure = phase_failure(validate_toy_case(|case| {
            fs::create_dir_all(case.join("constraints")).unwrap();
            fs::write(
                case.join("constraints/generic_parameters.json"),
                json!({"scalar_parameters": [
                    {"id": 1, "name": "p_gap", "kind": "seasonal", "values": [[5, 1.0]]}
                ]})
                .to_string(),
            )
            .unwrap();
        }));
        assert_eq!(failure.phase, PrepPhase::GenericConstraints);
        assert_eq!(
            failure.report(),
            "constraints/: configuration validation error: parameter 'p_gap': \
             no seasonal value for season_id=0 (needed by stage 0)"
        );
    }

    #[test]
    fn study_setup_phase_labels_stochastic_errors_with_the_scenarios_directory() {
        let stochastic = SddpError::Stochastic(StochasticError::from(
            InsufficientDataReason::Internal("no valid historical windows found".to_owned()),
        ));
        assert_eq!(
            prep_phase_metadata(PrepPhase::StudySetup, &stochastic),
            ("StudySetupError", "scenarios/")
        );
        let validation = SddpError::Validation(ValidationReason::Internal("bad window".to_owned()));
        assert_eq!(
            prep_phase_metadata(PrepPhase::StudySetup, &validation),
            ("StudySetupError", "config.json")
        );
    }

    #[test]
    fn policy_load_stage_follows_the_run_phase_plan() {
        use FullFcfLoadKind::{Resume, SimulationOnly, WarmStart};

        let trained = RunPhasePlan::TrainedThenSimulated;
        let from_policy = RunPhasePlan::SimulateFromPolicy;
        let nothing = RunPhasePlan::Nothing;
        let table = [
            (
                trained,
                PolicyMode::WarmStart,
                Some((WarmStart, ErrorKind::WarmStartIncompatible)),
            ),
            (
                trained,
                PolicyMode::Resume,
                Some((Resume, ErrorKind::ResumeIncompatible)),
            ),
            (trained, PolicyMode::Fresh, None),
            (
                from_policy,
                PolicyMode::WarmStart,
                Some((SimulationOnly, ErrorKind::SimulationPolicyIncompatible)),
            ),
            (
                from_policy,
                PolicyMode::Resume,
                Some((SimulationOnly, ErrorKind::SimulationPolicyIncompatible)),
            ),
            (
                from_policy,
                PolicyMode::Fresh,
                Some((SimulationOnly, ErrorKind::SimulationPolicyIncompatible)),
            ),
            (nothing, PolicyMode::WarmStart, None),
            (nothing, PolicyMode::Resume, None),
            (nothing, PolicyMode::Fresh, None),
        ];
        for (plan, mode, expected) in table {
            assert_eq!(
                configured_full_fcf_load(plan, mode),
                expected.map(|(load, _)| load),
                "{plan:?} with {mode:?}"
            );
            if let Some((load, kind)) = expected {
                assert_eq!(policy_load_error_kind(load), kind, "{load:?}");
            }
        }
    }

    #[test]
    fn policy_load_failure_reports_the_load_kind_or_io_error() {
        let policy_dir = PathBuf::from("/case/output/policy");
        let missing = |load| PolicyLoadFailure {
            load,
            policy_dir: policy_dir.clone(),
            error: Box::new(FullFcfLoadError::MissingPolicyDirectory {
                kind: load,
                path: policy_dir.clone(),
            }),
        };
        assert_eq!(
            missing(FullFcfLoadKind::WarmStart).kind(),
            "WarmStartIncompatible"
        );
        assert_eq!(
            missing(FullFcfLoadKind::Resume).kind(),
            "ResumeIncompatible"
        );
        assert_eq!(
            missing(FullFcfLoadKind::SimulationOnly).kind(),
            "SimulationPolicyIncompatible"
        );

        let unreadable = PolicyLoadFailure {
            load: FullFcfLoadKind::Resume,
            policy_dir: policy_dir.clone(),
            error: Box::new(FullFcfLoadError::Read {
                source: OutputError::IoError {
                    path: policy_dir.join("manifest.bin"),
                    source: io::Error::from(io::ErrorKind::PermissionDenied),
                },
            }),
        };
        assert_eq!(unreadable.kind(), "IoError");
        assert!(
            unreadable.report().starts_with("/case/output/policy: "),
            "got: {}",
            unreadable.report()
        );
    }

    #[test]
    fn config_phase_always_returns_config_json() {
        let err = SddpError::Validation(ValidationReason::Internal("bad window".to_owned()));
        let (kind, file) = prep_phase_metadata(PrepPhase::Config, &err);
        assert_eq!(kind, "ConfigValidationError");
        assert_eq!(file, "config.json");
    }

    #[test]
    fn stochastic_phase_with_stochastic_error_returns_inflow_history() {
        let err = SddpError::Stochastic(StochasticError::from(InsufficientDataReason::Internal(
            "only 2 years".to_owned(),
        )));
        let (kind, file) = prep_phase_metadata(PrepPhase::Stochastic, &err);
        assert_eq!(kind, "StochasticPreparationError");
        assert_eq!(file, "scenarios/inflow_history.parquet");
    }

    #[test]
    fn stochastic_phase_with_non_stochastic_error_returns_scenarios_dir() {
        let err = SddpError::Validation(ValidationReason::Internal("something else".to_owned()));
        let (kind, file) = prep_phase_metadata(PrepPhase::Stochastic, &err);
        assert_eq!(kind, "StochasticPreparationError");
        assert_eq!(file, "scenarios/");
    }

    #[test]
    fn hydro_models_phase_returns_production_models_file() {
        let err = SddpError::Validation(ValidationReason::Internal("model error".to_owned()));
        let (kind, file) = prep_phase_metadata(PrepPhase::HydroModels, &err);
        assert_eq!(kind, "HydroModelsPreparationError");
        assert_eq!(file, "system/hydro_production_models.json");
    }

    #[test]
    fn boundary_phase_returns_boundary_reconciliation_error() {
        let err = SddpError::Validation(ValidationReason::Internal(
            "mismatched hydro set".to_owned(),
        ));
        let (kind, file) = prep_phase_metadata(PrepPhase::Boundary, &err);
        assert_eq!(kind, "BoundaryReconciliationError");
        assert_eq!(file, "policy.boundary");
    }

    #[test]
    fn generic_constraints_phase_returns_constraints_dir() {
        let err = SddpError::Validation(ValidationReason::Internal(
            "unresolved scalar parameter".to_owned(),
        ));
        let (kind, file) = prep_phase_metadata(PrepPhase::GenericConstraints, &err);
        assert_eq!(kind, "GenericConstraintValidationError");
        assert_eq!(file, "constraints/");
    }

    #[test]
    fn all_phases_produce_non_empty_kind_and_file() {
        let err = SddpError::Validation(ValidationReason::Internal("test".to_owned()));
        for phase in [
            PrepPhase::Config,
            PrepPhase::Stochastic,
            PrepPhase::HydroModels,
            PrepPhase::GenericConstraints,
            PrepPhase::StudySetup,
            PrepPhase::Boundary,
        ] {
            let (kind, file) = prep_phase_metadata(phase, &err);
            assert!(!kind.is_empty(), "kind must not be empty for {phase:?}");
            assert!(
                !file.is_empty(),
                "file_label must not be empty for {phase:?}"
            );
        }
    }
}
