//! Shared test utilities for `novomodelo-sddp` integration tests.
//!
//! [`build_setup_for_case`] is a drop-in replacement for `StudySetup::new` that
//! drives the same construction pipeline as the CLI.

#![allow(clippy::expect_used, dead_code)]

use novomodelo_io::constraints::ScenarioLayer;
use novomodelo_sddp::scenario_result_channel;
use std::num::NonZeroU32;
use std::path::Path;

use novomodelo_comm::{CommData, CommError, Communicator, ReduceOp};
use novomodelo_core::scenario::SamplingScheme;
use novomodelo_core::{BlockMode, System};
use novomodelo_io::test_support::owned_piece_defaults;
use novomodelo_io::{Config, OwnedPolicyCutRecord};
use novomodelo_sddp::{
    BoundaryLoadRequest, BoundaryStateRequirements, CutPool, SddpError, SimulationScenarioResult,
    StudySetup, TrainingResult,
    hydro_models::{PrepareHydroModelsResult, prepare_hydro_models},
    indexer::{CutSlot, CutStateProjection},
    inject_boundary_cuts, load_boundary_cuts,
    setup::{NodePos, StageIdx, StudyParams, prepare_stochastic},
    test_support::decks::{Deck, SLOW_DECKS, committed_decks},
    test_support::{fixture_priced_date, write_synthetic_boundary, ymd},
};
use novomodelo_solver::ActiveSolver;
use novomodelo_stochastic::{
    ClassSchemes, OpeningTreeInputs, StochasticContext, build_stochastic_context,
};
use tempfile::TempDir;

pub mod anticipated_structural_assertions;
pub mod branching_deck;
pub use novomodelo_sddp::test_support::builders;
#[allow(
    unused_imports,
    reason = "only the binaries that read result rows use it"
)]
pub use novomodelo_sddp::test_support::row_layout;
pub mod constraint_oracle;
pub mod constraint_oracle_cases;
pub mod determinism_gates;
pub mod expanded_solve;
pub mod export_tree;
pub mod forward_replay;
pub mod in_code_studies;
pub mod lognormal_branches;
pub mod oracle_tolerance;
pub mod parity_hash;
pub mod parquet_fixtures;
pub mod permute;
pub mod power_guards;
pub mod row_families;
pub mod selection_fingerprint;
pub mod stored_cut_oracles;

/// `n` as a positive count; panics on zero.
pub const fn positive(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n).expect("a positive count")
}

/// Single-rank `Communicator` stub: broadcasts/reductions copy data locally;
/// other collectives are no-ops.
pub struct StubComm;

impl Communicator for StubComm {
    fn allgatherv<T: CommData>(
        &self,
        send: &[T],
        recv: &mut [T],
        _counts: &[usize],
        _displs: &[usize],
    ) -> Result<(), CommError> {
        recv[..send.len()].clone_from_slice(send);
        Ok(())
    }

    fn allreduce<T: CommData>(
        &self,
        send: &[T],
        recv: &mut [T],
        _op: ReduceOp,
    ) -> Result<(), CommError> {
        recv.clone_from_slice(send);
        Ok(())
    }

    fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
        Ok(())
    }

    fn barrier(&self) -> Result<(), CommError> {
        Ok(())
    }

    fn rank(&self) -> usize {
        0
    }

    fn size(&self) -> usize {
        1
    }

    fn abort(&self, error_code: i32) -> ! {
        std::process::exit(error_code)
    }
}

/// Trains `setup` on one rank with every cut's trial state stored.
pub fn train_storing_trial_states(label: &str, setup: &mut StudySetup) {
    setup.set_export_states(true);
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
        .expect("training must return Ok");
    assert!(
        outcome.error.is_none(),
        "{label}: training must not error: {:?}",
        outcome.error
    );
}

/// `size() == 2` sibling of [`StubComm`]: every collective writes only this
/// rank's own slot (`recv[displs[0]..displs[0] + send.len()]`), mirroring
/// `state_exchange.rs`'s own `Rank1Of2` test pattern rather than echoing rank
/// 0's data into rank 1's slot. Faithful — not a dishonest tautology — only
/// when the caller trains with `forward_passes == 1`: `RankDistribution`
/// (`base_fwd=0, remainder=1` for `num_ranks=2`) assigns rank 0 the sole real
/// forward pass and rank 1 exactly zero, so the zero contribution this stub
/// leaves unwritten IS what a genuine rank 1 would also send. Every caller
/// must keep its own fixture at `forward_passes == 1`.
pub struct Rank0Of2;

impl Communicator for Rank0Of2 {
    fn allgatherv<T: CommData>(
        &self,
        send: &[T],
        recv: &mut [T],
        _counts: &[usize],
        displs: &[usize],
    ) -> Result<(), CommError> {
        let start = displs[0];
        recv[start..start + send.len()].clone_from_slice(send);
        Ok(())
    }

    fn allreduce<T: CommData>(
        &self,
        send: &[T],
        recv: &mut [T],
        _op: ReduceOp,
    ) -> Result<(), CommError> {
        recv.clone_from_slice(send);
        Ok(())
    }

    fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
        Ok(())
    }

    fn barrier(&self) -> Result<(), CommError> {
        Ok(())
    }

    fn rank(&self) -> usize {
        0
    }

    fn size(&self) -> usize {
        2
    }

    fn abort(&self, error_code: i32) -> ! {
        std::process::exit(error_code)
    }
}

/// Three-stage cascade hydrothermal dispatch (2 hydros in series).
/// Combined capacity 70 MW < demand 75 MW. Cascade coupling: H1 receives H0's
/// discharge. Terminal stages: full capacity (thermal = 5 MW). Stage 0 binding
/// storage constraints yield thermal ≈ 28.09 MW.
///
/// derived: analytical thermal + deficit cost is `4_171_000 / 3 ≈ 1_390_333.33`.
/// With `turbined_cost` applied to every hydro's turbine column,
/// the deterministic LB adds a fixed regularization contribution that lifts
/// the total by `+1_364.4333…` (= `turbined_cost` × turbined `MWh` summed over
/// stages and blocks for both hydros).
pub const D03_EXPECTED_COST: f64 = 1_391_697.766_666_667_3;

/// Re-enables simulation warm start for tests that exercise stored-basis reuse
/// in simulation, on a built setup because some fixtures expose no config.
/// `HiGHS` simulation solves are cold by default; CLP always reuses an offered
/// basis, so this is a no-op there.
#[cfg_attr(not(feature = "highs"), allow(unused_variables))]
pub fn enable_simulation_warm_start(setup: &mut StudySetup) {
    #[cfg(feature = "highs")]
    {
        setup.simulation_config.profile.use_warm_start = true;
    }
}

/// Resolve the boundary state requirements for a test case, tolerating a
/// placeholder boundary path: a test that installs a fake `policy.boundary` and
/// injects cuts manually must not trigger a read of the missing checkpoint. The
/// boundary is still PRESENT whenever `policy.boundary` is configured — only the
/// depth read is skipped — so a fake/unreadable checkpoint yields `present(0)`
/// (present, no inflow-lag slots), never `none()`. Routes through the production
/// resolver when a real checkpoint exists.
pub fn boundary_requirements(
    case_dir: &Path,
    config: &Config,
    system: &System,
) -> BoundaryStateRequirements {
    let Some(bp) = config.policy.boundary.as_ref() else {
        return BoundaryStateRequirements::none();
    };
    if !bp.checkpoint_path(case_dir).join("manifest.bin").exists() {
        return BoundaryStateRequirements::present(0);
    }
    novomodelo_sddp::resolve_boundary_state_requirements(case_dir, config, system)
        .unwrap_or_else(|_| BoundaryStateRequirements::present(0))
}

/// Build a [`StudySetup`] for a case directory.
///
/// The caller's `prepare_hydro_models` has already folded the productivity
/// override into `hydro_models`. This helper re-loads `case_dir`'s
/// `CaseArtifacts` (a second full parse) for `scalar_parameters`, because
/// `StudyParams::from_config` leaves them empty (they load from disk artifacts,
/// not `Config`) — every setup caller must patch them in itself (novomodelo-cli via
/// MPI broadcast, novomodelo-python directly).
pub fn build_setup_for_case(
    case_dir: &Path,
    config: &Config,
    system: &System,
    stochastic: StochasticContext,
    hydro_models: PrepareHydroModelsResult,
) -> StudySetup {
    build_setup_for_case_with_boundary(
        case_dir,
        config,
        system,
        stochastic,
        hydro_models,
        boundary_requirements(case_dir, config, system),
    )
}

/// [`build_setup_for_case`] with the boundary state requirements given, not resolved
/// from `config.policy.boundary`.
pub fn build_setup_for_case_with_boundary(
    case_dir: &Path,
    config: &Config,
    system: &System,
    stochastic: StochasticContext,
    hydro_models: PrepareHydroModelsResult,
    boundary: BoundaryStateRequirements,
) -> StudySetup {
    let sentinel = Path::new("config.json");
    let training_source = config
        .training_scenario_source(sentinel)
        .expect("training_scenario_source must parse");
    let simulation_source = config
        .simulation_scenario_source(sentinel)
        .expect("simulation_scenario_source must parse");

    let artifacts = novomodelo_io::load_case_with_artifacts(case_dir)
        .expect("load_case_with_artifacts must succeed")
        .artifacts;
    let mut construction = StudyParams::from_config(
        config,
        artifacts.scalar_parameters,
        artifacts.generic_scenario,
    )
    .expect("StudyParams::from_config must succeed");
    construction.boundary = boundary;

    StudySetup::from_broadcast_params(
        system,
        stochastic,
        construction,
        hydro_models,
        &training_source,
        &simulation_source,
    )
    .expect("StudySetup::from_broadcast_params must build")
}

/// Build a fresh [`System`] and [`StudySetup`] from `case_dir`'s config:
/// applies `mutate`, then derives the training scenario source from the
/// mutated config. Returns the post-`prepare_stochastic` [`System`] that
/// built the setup — `build_setup_for_case` only borrows it, so both are
/// available to the caller.
pub fn fresh_system_and_setup_with(
    case_dir: &Path,
    mutate: impl FnOnce(&mut Config),
) -> (System, StudySetup) {
    let mut config =
        novomodelo_io::parse_config(&case_dir.join("config.json")).expect("config must parse");
    mutate(&mut config);
    let novomodelo_io::LoadedCase { system, .. } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");
    let boundary = boundary_requirements(case_dir, &config, &system);
    fresh_system_and_setup_with_boundary(case_dir, boundary, |fresh| *fresh = config)
}

/// [`fresh_system_and_setup_with`] with the boundary state requirements given, not
/// resolved from the mutated `config.policy.boundary`: the way to build a study whose
/// lag state is widened past its PAR order with no boundary checkpoint on disk.
pub fn fresh_system_and_setup_with_boundary(
    case_dir: &Path,
    boundary: BoundaryStateRequirements,
    mutate: impl FnOnce(&mut Config),
) -> (System, StudySetup) {
    let config_path = case_dir.join("config.json");
    let mut config = novomodelo_io::parse_config(&config_path).expect("config must parse");
    mutate(&mut config);
    let novomodelo_io::LoadedCase { system, artifacts } =
        novomodelo_io::load_case_with_artifacts(case_dir).expect("load_case must succeed");

    let training_source = config
        .training_scenario_source(&config_path)
        .expect("training_scenario_source must parse");
    let prepare_result = prepare_stochastic(
        system,
        case_dir,
        &artifacts,
        &config,
        42,
        &training_source,
        boundary.inflow_lag_depth(),
    )
    .expect("prepare_stochastic must succeed");
    let system = prepare_result.system;
    let stochastic = prepare_result.stochastic;

    let hydro_models =
        prepare_hydro_models(&system, case_dir, false).expect("prepare_hydro_models must succeed");

    let setup = build_setup_for_case_with_boundary(
        case_dir,
        &config,
        &system,
        stochastic,
        hydro_models,
        boundary,
    );
    (system, setup)
}

/// Whether every node's stage and pool equal its position: no branching, no shared pool.
pub fn is_chain(setup: &StudySetup) -> bool {
    setup
        .inputs
        .node_graph
        .nodes
        .iter_indexed()
        .all(|(pos, node)| node.stage == StageIdx(pos.0) && node.pool_id == pos.0)
}

/// Build a fresh [`StudySetup`] from `case_dir`'s config: applies `mutate`,
/// then derives the training scenario source from the mutated config — the
/// pipeline shared by every `mpi_wire.rs` determinism gate's `fresh_setup`.
pub fn fresh_setup_with(case_dir: &Path, mutate: impl FnOnce(&mut Config)) -> StudySetup {
    fresh_system_and_setup_with(case_dir, mutate).1
}

/// Like [`fresh_setup_with`], on a temporary copy of `case_dir` whose
/// `stages.json` gives every stage `num_openings` openings. The copy is
/// dropped once the setup is built; `case_dir` is never modified.
pub fn fresh_setup_with_openings(
    case_dir: &Path,
    num_openings: u32,
    mutate: impl FnOnce(&mut Config),
) -> StudySetup {
    let tmp =
        copy_case_with_stage_field(case_dir, "num_openings", &serde_json::json!(num_openings));
    fresh_system_and_setup_with(tmp.path(), mutate).1
}

pub fn copy_toy_case(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).expect("create dir");
    for entry in std::fs::read_dir(src).expect("read dir") {
        let entry = entry.expect("dir entry");
        let target = dst.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_toy_case(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy file");
        }
    }
}

pub fn edit_json(path: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let text = std::fs::read_to_string(path).expect("read JSON input");
    let mut value: serde_json::Value = serde_json::from_str(&text).expect("parse JSON input");
    edit(&mut value);
    std::fs::write(
        path,
        serde_json::to_string_pretty(&value).expect("serialize JSON"),
    )
    .expect("write JSON input");
}

/// d51 with group 1 (`H0-B1`, bus 1) declaring no generation capacity.
pub fn d51_with_dead_bus1_group() -> TempDir {
    let case = TempDir::new().expect("tempdir");
    copy_toy_case(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/deterministic/d51-split-plant-two-bus"),
        case.path(),
    );
    edit_json(&case.path().join("system/hydros.json"), |hydros| {
        hydros["hydros"][0]["unit_groups"][1]["max_generation_mw"] = serde_json::json!(0.0);
    });
    case
}

/// 1dtoy cut to its first `stages` stages, so its boundary date is the end of
/// stage `stages - 1`: the date the 1dtoy pool with that index is priced at.
pub fn truncated_toy_case(stages: usize) -> TempDir {
    let case = TempDir::new().expect("tempdir");
    copy_toy_case(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/1dtoy"),
        case.path(),
    );
    let stages_file = case.path().join("stages.json");
    let mut document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&stages_file).expect("read stages"))
            .expect("parse stages");
    document["stages"]
        .as_array_mut()
        .expect("stages array")
        .truncate(stages);
    std::fs::write(&stages_file, document.to_string()).expect("write stages");
    case
}

/// Recursively copies `src` into `dst`, skipping any `output` subdirectory
/// (`permute.rs`'s own copy discipline for that gitignored generated tree).
fn copy_dir_recursive(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst)
        .unwrap_or_else(|e| panic!("create_dir_all {}: {e}", dst.display()));
    for entry in
        std::fs::read_dir(src).unwrap_or_else(|e| panic!("read_dir {}: {e}", src.display()))
    {
        let entry = entry.unwrap_or_else(|e| panic!("dir entry under {}: {e}", src.display()));
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let file_type = entry
            .file_type()
            .unwrap_or_else(|e| panic!("file_type {}: {e}", src_path.display()));
        if file_type.is_dir() {
            if entry.file_name() == "output" {
                continue;
            }
            copy_dir_recursive(&src_path, &dst_path);
        } else {
            std::fs::copy(&src_path, &dst_path).unwrap_or_else(|e| {
                panic!("copy {} -> {}: {e}", src_path.display(), dst_path.display())
            });
        }
    }
}

/// Copies `case_dir` into a temporary directory and sets `field` to `value` on
/// every `stages.json` stage.
pub fn copy_case_with_stage_field(
    case_dir: &Path,
    field: &str,
    value: &serde_json::Value,
) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
    copy_dir_recursive(case_dir, tmp.path());

    let stages_path = tmp.path().join("stages.json");
    let text = std::fs::read_to_string(&stages_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", stages_path.display()));
    let mut document: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("parse {}: {e}", stages_path.display()));
    let stages = document
        .get_mut("stages")
        .and_then(serde_json::Value::as_array_mut)
        .unwrap_or_else(|| {
            panic!(
                "{} has no top-level \"stages\" array",
                stages_path.display()
            )
        });
    for stage in stages {
        stage
            .as_object_mut()
            .unwrap_or_else(|| panic!("{} stage entry is not a JSON object", stages_path.display()))
            .insert(field.to_string(), value.clone());
    }
    let rendered = serde_json::to_string_pretty(&document)
        .unwrap_or_else(|e| panic!("serialize {}: {e}", stages_path.display()));
    std::fs::write(&stages_path, rendered)
        .unwrap_or_else(|e| panic!("write {}: {e}", stages_path.display()));
    tmp
}

/// Builds `case_dir` with every `stages.json` stage forced to `mode`: copies
/// the case into a temporary directory, rewrites its `"block_mode"` fields,
/// and builds through [`fresh_system_and_setup_with`] under `catch_unwind`,
/// turning a build panic into `Err(message)`.
pub fn fresh_system_and_setup_in_block_mode(
    case_dir: &Path,
    mode: BlockMode,
) -> Result<(System, StudySetup), String> {
    let mode_str = match mode {
        BlockMode::Parallel => "parallel",
        BlockMode::Chronological => "chronological",
    };
    let tmp = copy_case_with_stage_field(
        case_dir,
        "block_mode",
        &serde_json::Value::String(mode_str.to_string()),
    );

    let case_path = tmp.path().to_path_buf();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fresh_system_and_setup_with(&case_path, |_| {})
    }))
    .map_err(|payload| {
        payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("<non-string panic payload>")
            .to_string()
    })
}

/// Deck keys whose block-mode flip is rejected by a `novomodelo-io` validation
/// rule, paired with the rejection's expected message substring: a deck
/// here must still fail its flip with that substring, or the entry is
/// stale.
pub const BLOCK_MODE_FLIP_REJECTED: &[(&str, &str)] = &[];

/// Resolves [`fresh_system_and_setup_in_block_mode`]'s result against
/// [`BLOCK_MODE_FLIP_REJECTED`]: `None` for a listed, still-failing key
/// (after asserting its substring), the built pair otherwise, and a panic
/// for any other failure.
fn build_flip_or_panic(
    key: &str,
    case_dir: &Path,
    mode: BlockMode,
) -> Option<(System, StudySetup)> {
    match fresh_system_and_setup_in_block_mode(case_dir, mode) {
        Ok(pair) => Some(pair),
        Err(msg) => match BLOCK_MODE_FLIP_REJECTED.iter().find(|(k, _)| *k == key) {
            Some((_, substring)) => {
                assert!(
                    msg.contains(substring),
                    "deck {key} in block mode {mode:?}: BLOCK_MODE_FLIP_REJECTED substring \
                     {substring:?} not found in failure {msg:?}"
                );
                None
            }
            None => panic!("deck {key} in block mode {mode:?} failed to build: {msg}"),
        },
    }
}

/// Committed decks a sweep visits: all of them, minus [`SLOW_DECKS`] unless
/// `slow-tests` is enabled.
fn swept_decks() -> impl Iterator<Item = Deck> {
    committed_decks()
        .into_iter()
        .filter(|deck| cfg!(feature = "slow-tests") || !SLOW_DECKS.contains(&deck.key.as_str()))
}

/// Visits every committed deck (skipping [`SLOW_DECKS`] unless `slow-tests`
/// is enabled) that has a stage of `n_blks > 1` — read from the [`Parallel`]
/// flip's `block_hours_per_stage` — building both mode flips and visiting
/// `(key, chronological, parallel)`; returns the visited count.
///
/// [`Parallel`]: BlockMode::Parallel
pub fn for_each_deck_in_both_block_modes(
    mut visit: impl FnMut(&str, (&System, &StudySetup), (&System, &StudySetup)),
) -> usize {
    let mut count = 0;
    for deck in swept_decks() {
        let Some((parallel_system, parallel_setup)) =
            build_flip_or_panic(&deck.key, &deck.dir, BlockMode::Parallel)
        else {
            continue;
        };
        let has_multi_block = parallel_setup
            .inputs
            .stage_data
            .stage_templates
            .block_hours_per_stage
            .iter()
            .any(|hours| hours.len() > 1);
        if !has_multi_block {
            continue;
        }
        let Some((chrono_system, chrono_setup)) =
            build_flip_or_panic(&deck.key, &deck.dir, BlockMode::Chronological)
        else {
            continue;
        };
        visit(
            &deck.key,
            (&chrono_system, &chrono_setup),
            (&parallel_system, &parallel_setup),
        );
        count += 1;
    }
    count
}

/// Visits every committed deck (skipping [`SLOW_DECKS`] unless `slow-tests` is
/// enabled), then every [`in_code_studies::structural_studies`] entry, building
/// one [`System`] and [`StudySetup`] at a time; returns the total visit count.
pub fn for_each_study(mut visit: impl FnMut(&str, &System, &StudySetup)) -> usize {
    let mut count = 0;
    for deck in swept_decks() {
        let (system, setup) = fresh_system_and_setup_with(&deck.dir, |_| {});
        visit(&deck.key, &system, &setup);
        count += 1;
    }
    for (key, system, setup) in in_code_studies::structural_studies() {
        visit(&key, &system, &setup);
        count += 1;
    }
    count
}

/// [`for_each_study`]'s visit count, for a caller confirming its sweep saw
/// every study: every committed deck minus its [`SLOW_DECKS`] skips, plus
/// every [`in_code_studies::structural_studies`] entry.
#[must_use]
pub fn expected_study_count() -> usize {
    let slow_tests_enabled = cfg!(feature = "slow-tests");
    let skipped = if slow_tests_enabled {
        0
    } else {
        committed_decks()
            .iter()
            .filter(|deck| SLOW_DECKS.contains(&deck.key.as_str()))
            .count()
    };
    committed_decks().len() - skipped + in_code_studies::structural_studies().len()
}

/// Build a [`StochasticContext`] for an in-code `System`, hermetic (no external
/// scenario files) — the construction shared by [`build_setup_in_code`] and
/// [`try_build_setup_in_code`].
pub fn stochastic_in_code(system: &System) -> StochasticContext {
    build_stochastic_context(
        system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("build_stochastic_context")
}

/// Fallible core of every in-code `StudySetup` constructor below.
#[expect(
    clippy::needless_pass_by_value,
    reason = "callers pass an owned System inline; the body only borrows it"
)]
fn try_build_setup_in_code_with_models(
    system: System,
    config: &Config,
    hydro_models: PrepareHydroModelsResult,
) -> Result<StudySetup, SddpError> {
    let stochastic = stochastic_in_code(&system);
    StudySetup::new(
        &system,
        config,
        stochastic,
        hydro_models,
        Vec::new(),
        ScenarioLayer::default(),
    )
}

/// Construct a [`StudySetup`] in-process from an explicit `hydro_models`
/// result, building the stochastic context directly so the test stays
/// hermetic (no external scenario files). Use this over [`build_setup_in_code`]
/// when the fixture needs an active production/evaporation model
/// [`PrepareHydroModelsResult::default_from_system`] cannot express.
#[allow(clippy::needless_pass_by_value)]
pub fn build_setup_in_code_with_models(
    system: System,
    config: &Config,
    hydro_models: PrepareHydroModelsResult,
) -> StudySetup {
    try_build_setup_in_code_with_models(system, config, hydro_models)
        .expect("in-code StudySetup must build")
}

/// Construct a [`StudySetup`] in-process, building the stochastic context
/// directly so the test stays hermetic (no external scenario files).
// Taken by value so callers pass an owned `System` inline without a separate
// binding; the body only borrows it.
#[allow(clippy::needless_pass_by_value)]
pub fn build_setup_in_code(system: System, config: &Config) -> StudySetup {
    let hydro_models = PrepareHydroModelsResult::default_from_system(&system);
    build_setup_in_code_with_models(system, config, hydro_models)
}

/// Fallible sibling of [`build_setup_in_code`]: returns `StudySetup::new`'s
/// `Result` so a test can assert a setup-time rejection (e.g. the admission
/// gate) instead of panicking.
#[allow(clippy::needless_pass_by_value)]
pub fn try_build_setup_in_code(system: System, config: &Config) -> Result<StudySetup, SddpError> {
    let hydro_models = PrepareHydroModelsResult::default_from_system(&system);
    try_build_setup_in_code_with_models(system, config, hydro_models)
}

/// Replaces the terminal pool with one zero-coefficient cut per intercept, at slots `0..intercepts.len()`.
pub fn inject_constant_terminal_boundary_cuts(
    setup: &mut StudySetup,
    intercepts: &[f64],
    is_active: bool,
) {
    let terminal = setup
        .inputs
        .node_graph
        .terminal_pool(setup.num_stages())
        .expect("the study has a terminal pool");
    let state_dim = setup.fcf.state_dimension;
    let records: Vec<OwnedPolicyCutRecord> = (0..)
        .zip(intercepts)
        .map(|(slot_index, &intercept)| OwnedPolicyCutRecord {
            slot_index,
            coefficients: vec![0.0; state_dim],
            intercept,
            iteration: 0,
            is_active,
            ..owned_piece_defaults()
        })
        .collect();
    setup.fcf.pools[terminal] =
        CutPool::new_with_warm_start(state_dim, setup.fcf.forward_passes, 0, &records);
}

/// Writes a one-cut boundary checkpoint of `intercept` and `coefficients`, one per state
/// dimension, into `dir`, loads it and installs it as the terminal pool.
pub fn inject_synthetic_boundary_cut(
    setup: &mut StudySetup,
    dir: &Path,
    intercept: f64,
    coefficients: &[f64],
) {
    let state_dimension = u32::try_from(coefficients.len()).expect("fits u32");
    let date = fixture_priced_date(ymd(2030, 1, 1), 0);
    write_synthetic_boundary(dir, state_dimension, intercept, coefficients, date);
    let boundary = load_boundary_cuts(&BoundaryLoadRequest::new(
        dir,
        date,
        state_dimension,
        &[],
        1.0,
    ))
    .expect("the boundary cut must load");
    inject_boundary_cuts(setup, &boundary).expect("the boundary cut must inject");
}

/// A state a pool stored, at its projected dimensions, as a vector over the global state: the
/// dimensions the pool drops come from `fill`.
pub fn lift_to_global_state(layout: &CutStateProjection, row: &[f64], fill: &[f64]) -> Vec<f64> {
    let mut state = fill.to_vec();
    for (j, &value) in row.iter().enumerate() {
        state[layout.global_state_index(CutSlot::new(j)).get()] = value;
    }
    state
}

/// The trial states the pool of `node` stored, in slot order, as whole states; `None` when the
/// pool's projection drops a state dimension, so a stored row is not a whole state.
///
/// # Panics
///
/// Panics if the pool stores no trial state.
pub fn try_stored_trial_states(setup: &StudySetup, node: NodePos) -> Option<Vec<Vec<f64>>> {
    let pool_id = setup.inputs.node_graph.nodes[node].pool_id;
    let pool = &setup.fcf.pools[pool_id];
    let training_ctx = setup.training_ctx();
    let n_state = training_ctx.state.n_state;
    let layout = &training_ctx.cut_state_layouts[pool_id];
    if layout.n_slots() != n_state {
        return None;
    }
    assert!(
        pool.stores_trial_states(),
        "pool {pool_id} stores no trial state"
    );
    let fill = vec![0.0; n_state];
    Some(
        (0..pool.populated())
            .filter_map(|slot| pool.trial_state(slot))
            .map(|row| lift_to_global_state(layout, row, &fill))
            .collect(),
    )
}

/// [`try_stored_trial_states`] for a pool that must project every state dimension.
///
/// # Panics
///
/// Panics if the pool drops a state dimension or stores no trial state.
pub fn stored_trial_states(setup: &StudySetup, node: NodePos) -> Vec<Vec<f64>> {
    try_stored_trial_states(setup, node)
        .unwrap_or_else(|| panic!("the pool of node {node} must project every state dimension"))
}

/// Train on `n_threads` threads, then run the simulation and return the drained
/// per-scenario results.
pub fn run_simulation(setup: &mut StudySetup, n_threads: usize) -> Vec<SimulationScenarioResult> {
    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new: must succeed");

    let outcome = setup
        .train(&mut solver, &comm, n_threads, ActiveSolver::new, None, None)
        .expect("training error: train() must not return Err");
    assert!(
        outcome.error.is_none(),
        "training error: training returned an error: {:?}",
        outcome.error,
    );

    simulate_policy(setup, &outcome.result)
}

/// Run the simulation of `setup` over the policy and bases `result` holds and return
/// the drained per-scenario results.
pub fn simulate_policy(
    setup: &mut StudySetup,
    result: &TrainingResult,
) -> Vec<SimulationScenarioResult> {
    let comm = StubComm;
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("workspace pool error: create_workspace_pool must succeed");
    let io_capacity = setup.simulation_config.io_channel_capacity.max(1);
    let (result_tx, result_rx) = scenario_result_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

    setup
        .simulate(
            &mut pool.workspaces,
            &comm,
            &result_tx,
            None,
            None,
            &result.basis_cache,
        )
        .expect("simulation error: simulate() must not return Err");
    // Drop the sender before the join below; a live result_tx keeps
    // result_rx.into_iter() blocked forever, deadlocking the join.
    drop(result_tx);
    drain_handle.join().expect("drain thread must not panic")
}
