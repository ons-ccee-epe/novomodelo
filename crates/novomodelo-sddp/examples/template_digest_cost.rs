//! Measures what hashing the stage LP templates costs on top of building a study
//! setup.
//!
//! - `template_digest_cost census` prints, for every committed deck, the bytes of
//!   its stage LP templates and of their canonical fact groups.
//! - `template_digest_cost setup <case-dir>` builds the case's study setup and
//!   prints the wall time it took.
//! - `template_digest_cost digest <case-dir>` does the same, then hashes the
//!   canonical fact groups and prints the hash time and the digest.
//!
//! Peak memory is measured outside the process, for example with
//! `/usr/bin/time -f %M`, by comparing a `setup` run with a `digest` run.
//!
//! Run with `cargo run --release -p novomodelo-sddp --features test-support
//! --example template_digest_cost -- <mode> [case-dir]`.

use std::process::ExitCode;

#[cfg(feature = "test-support")]
use std::path::Path;
#[cfg(feature = "test-support")]
use std::time::Instant;

#[cfg(feature = "test-support")]
use novomodelo_sddp::hydro_models::prepare_hydro_models;
#[cfg(feature = "test-support")]
use novomodelo_sddp::setup::prepare_stochastic;
#[cfg(feature = "test-support")]
use novomodelo_sddp::test_support::decks::committed_decks;
#[cfg(feature = "test-support")]
use novomodelo_sddp::test_support::template_fact_groups;
#[cfg(feature = "test-support")]
use novomodelo_sddp::{PrepareStochasticResult, StudySetup};
#[cfg(feature = "test-support")]
use novomodelo_stochastic::{FNV1A_OFFSET, fnv1a_fold};

#[cfg(not(feature = "test-support"))]
fn main() -> ExitCode {
    eprintln!("template_digest_cost needs --features test-support");
    ExitCode::from(2)
}

#[cfg(feature = "test-support")]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match (args.first().map(String::as_str), args.get(1)) {
        (Some("census"), None) => {
            census();
            Ok(())
        }
        (Some(mode @ ("setup" | "digest")), Some(case)) => measure(mode, Path::new(case)),
        _ => Err(
            "usage: template_digest_cost census | setup <case-dir> | digest <case-dir>".to_owned(),
        ),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(feature = "test-support")]
fn build(case: &Path) -> Result<StudySetup, String> {
    let config_path = case.join("config.json");
    let config = novomodelo_io::parse_config(&config_path).map_err(|e| e.to_string())?;
    let loaded = novomodelo_io::load_case_with_artifacts(case).map_err(|e| e.to_string())?;
    let seed = config.training.tree_seed.map_or(42, i64::unsigned_abs);
    let source = config
        .training_scenario_source(&config_path)
        .map_err(|e| e.to_string())?;
    let PrepareStochasticResult {
        system, stochastic, ..
    } = prepare_stochastic(loaded.system, case, &config, seed, &source, None)
        .map_err(|e| e.to_string())?;
    let hydro_models = prepare_hydro_models(&system, case, false).map_err(|e| e.to_string())?;
    StudySetup::new(
        &system,
        &config,
        stochastic,
        hydro_models,
        loaded.artifacts.scalar_parameters,
    )
    .map_err(|e| e.to_string())
}

#[cfg(feature = "test-support")]
fn template_bytes(setup: &StudySetup) -> usize {
    setup
        .inputs
        .stage_data
        .stage_templates
        .templates
        .iter()
        .map(|t| {
            4 * (t.col_starts.len() + t.row_indices.len())
                + 8 * (t.values.len()
                    + t.col_lower.len()
                    + t.col_upper.len()
                    + t.objective.len()
                    + t.row_lower.len()
                    + t.row_upper.len()
                    + t.col_scale.len()
                    + t.row_scale.len())
        })
        .sum()
}

#[cfg(feature = "test-support")]
fn digest(setup: &StudySetup) -> (u64, usize) {
    template_fact_groups(setup)
        .iter()
        .fold((FNV1A_OFFSET, 0), |(hash, bytes), (key, value)| {
            let hash = fnv1a_fold(hash, &(key.len() as u64).to_le_bytes());
            let hash = fnv1a_fold(hash, key.as_bytes());
            let hash = fnv1a_fold(hash, &(value.len() as u64).to_le_bytes());
            (fnv1a_fold(hash, value), bytes + value.len())
        })
}

#[cfg(feature = "test-support")]
fn census() {
    for deck in committed_decks() {
        match build(&deck.dir) {
            Ok(setup) => {
                let (_, fact_bytes) = digest(&setup);
                println!("{}\t{}\t{fact_bytes}", deck.key, template_bytes(&setup));
            }
            Err(message) => println!("{}\tSKIP\t{message}", deck.key),
        }
    }
}

#[cfg(feature = "test-support")]
fn measure(mode: &str, case: &Path) -> Result<(), String> {
    let start = Instant::now();
    let setup = build(case)?;
    let setup_s = start.elapsed().as_secs_f64();
    let digest_fields = if mode == "digest" {
        let start = Instant::now();
        let (hash, fact_bytes) = digest(&setup);
        let digest_s = start.elapsed().as_secs_f64();
        format!(" digest_s={digest_s:.6} fact_bytes={fact_bytes} digest={hash:#018x}")
    } else {
        String::new()
    };
    println!(
        "mode={mode} setup_s={setup_s:.6} template_bytes={}{digest_fields}",
        template_bytes(&setup)
    );
    Ok(())
}
