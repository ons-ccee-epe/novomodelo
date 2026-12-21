//! Shared harness for `novomodelo-cli` run-path integration tests: spawning the
//! binary, resolving committed example cases, and building minimal valid-case
//! fixtures in a temp dir.

#![allow(clippy::unwrap_used, clippy::expect_used, dead_code)]
// Items may be unused in one binary but used in another.

pub mod golden;
#[allow(
    unused_imports,
    reason = "the Active re-export is unused in test binaries that assert no catalog text"
)]
#[path = "../../src/i18n/mod.rs"]
pub mod i18n;
pub mod varying_external_deck;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use assert_cmd::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;

use varying_external_deck::edit_json;

/// Spawns the `novomodelo` binary under test.
pub fn novomodelo() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("novomodelo"))
}

/// Spawns the binary without the environment that changes its output: the
/// launcher variables the comm auto-detect reads, `RUST_LOG`, and the `console`
/// color switches.
pub fn novomodelo_scrubbed() -> Command {
    let mut command = novomodelo();
    for var in [
        "PMI_RANK",
        "PMI_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "MPI_LOCALRANKID",
        "SLURM_PROCID",
        "RUST_LOG",
        "NO_COLOR",
        "CLICOLOR",
        "CLICOLOR_FORCE",
    ] {
        command.env_remove(var);
    }
    command
}

/// Resolves the MPI launcher: MPICH's `/opt/mpich/bin/mpiexec`, else an
/// `mpiexec` on `PATH`.
#[cfg(feature = "mpi")]
pub fn mpiexec() -> PathBuf {
    let mpich = PathBuf::from("/opt/mpich/bin/mpiexec");
    if mpich.is_file() {
        return mpich;
    }
    let on_path = Command::new("mpiexec")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    assert!(
        on_path.is_ok_and(|status| status.success()),
        "the MPI tests need /opt/mpich/bin/mpiexec or an mpiexec on PATH"
    );
    PathBuf::from("mpiexec")
}

/// Resolves `examples/<name>` relative to the repository root.
pub fn case_dir(name: &str) -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root must be two levels above CARGO_MANIFEST_DIR");
    root.join("examples").join(name)
}

/// Writes `content` to `root/relative`, creating parent directories as needed.
pub fn write_file(root: &Path, relative: &str, content: &str) {
    let full = root.join(relative);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&full, content).unwrap();
}

/// Every file under `dir` keyed by its path relative to `dir`, with its bytes:
/// two equal snapshots hold the same relative paths, lengths and contents.
pub fn snapshot_files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, files);
            } else {
                let relative = path.strip_prefix(root).unwrap().to_path_buf();
                files.insert(relative, fs::read(&path).unwrap());
            }
        }
    }
    let mut files = BTreeMap::new();
    walk(dir, dir, &mut files);
    files
}

/// FNV-1a 64-bit hash of `bytes`; unlike `std::hash`, stable across Rust versions.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// One `<relative path>\t<byte length>\t<fnv1a64 as 16 hex digits>\n` line per file
/// under `dir`, in path order with `/` separators.
pub fn file_manifest(dir: &Path) -> String {
    use std::fmt::Write;

    snapshot_files(dir)
        .iter()
        .fold(String::new(), |mut manifest, (path, bytes)| {
            let relative: Vec<_> = path.iter().map(|part| part.to_string_lossy()).collect();
            let _ = writeln!(
                manifest,
                "{}\t{}\t{:016x}",
                relative.join("/"),
                bytes.len(),
                fnv1a64(bytes)
            );
            manifest
        })
}

/// Recursively copies `src` into `dst` without following symlinks.
pub fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir_recursive(&from, &to);
        } else {
            fs::copy(&from, &to).unwrap();
        }
    }
}

/// Penalty config shared by every programmatically-built case fixture.
pub const PENALTIES_JSON: &str = r#"{
    "bus": {
        "deficit_segments": [
            { "depth_mw": 500.0, "cost": 1000.0 },
            { "depth_mw": null,  "cost": 5000.0 }
        ],
        "excess_cost": 100.0
    },
    "line": { "exchange_cost": 2.0 },
    "hydro": {
        "spillage_cost": 0.01,
        "turbined_cost": 0.05,
        "diversion_cost": 0.1,
        "storage_violation_below_cost": 10000.0,
        "filling_target_violation_cost": 50000.0,
        "turbined_violation_below_cost": 500.0,
        "outflow_violation_below_cost": 500.0,
        "outflow_violation_above_cost": 500.0,
        "generation_violation_below_cost": 1000.0,
        "fpha_violation_cost": 60000.0,
        "evaporation_violation_cost": 5000.0,
        "water_withdrawal_violation_cost": 1000.0
    },
    "non_controllable_source": { "curtailment_cost": 0.005 }
}"#;

const DEFAULT_CONFIG_JSON: &str = r#"{
    "training": {
        "selection": { "method": "sampled", "forward_passes": 1 },
        "stopping_rules": [
            { "type": "iteration_limit", "limit": 2 }
        ],
        "scenario_source": { "inflow": { "scheme": "in_sample" }, "seed": 42 }
    }
}"#;

const DEFAULT_STAGES_JSON: &str = r#"{
    "policy_graph": {
        "type": "finite_horizon",
        "annual_discount_rate": 0.06,
        "transitions": []
    },
    "stages": [
        {
            "id": 0,
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 744.0 }],
            "num_openings": 2
        },
        {
            "id": 1,
            "start_date": "2024-02-01",
            "end_date": "2024-03-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 672.0 }],
            "num_openings": 2
        }
    ]
}"#;

const DEFAULT_INITIAL_CONDITIONS_JSON: &str = r#"{ "storage": [], "filling_storage": [] }"#;
const DEFAULT_BUSES_JSON: &str =
    r#"{ "buses": [{ "id": 1, "name": "BUS_1", "operational_start_date": "2024-01-01" }] }"#;
const DEFAULT_LINES_JSON: &str = r#"{ "lines": [] }"#;
const DEFAULT_HYDROS_JSON: &str = r#"{ "hydros": [] }"#;
const DEFAULT_THERMALS_JSON: &str = r#"{ "thermals": [] }"#;

/// Rewrites the software version recorded in `policy_dir/manifest.bin`.
pub fn restamp_policy_version(policy_dir: &Path, version: &str) {
    restamp_policy_manifest(policy_dir, |manifest| {
        manifest.software_version = version.to_string();
    });
}

/// Rewrites the software name recorded in `policy_dir/manifest.bin`.
pub fn restamp_policy_software(policy_dir: &Path, software: &str) {
    restamp_policy_manifest(policy_dir, |manifest| {
        manifest.software = Some(software.to_string());
    });
}

fn restamp_policy_manifest(
    policy_dir: &Path,
    edit: impl FnOnce(&mut novomodelo_io::CheckpointManifest),
) {
    let path = policy_dir.join("manifest.bin");
    let mut manifest =
        novomodelo_io::deserialize_checkpoint_manifest(&fs::read(&path).unwrap()).unwrap();
    edit(&mut manifest);
    fs::write(
        &path,
        novomodelo_io::serialize_checkpoint_manifest(&manifest),
    )
    .unwrap();
}

/// Writes a minimal valid case fixture under `dir`. Each `Some` override
/// replaces the matching default; buses/lines/hydros use fixed defaults.
pub fn make_valid_case(
    dir: &Path,
    config_json: Option<&str>,
    stages_json: Option<&str>,
    initial_conditions_json: Option<&str>,
    thermals_json: Option<&str>,
) {
    write_file(
        dir,
        "config.json",
        config_json.unwrap_or(DEFAULT_CONFIG_JSON),
    );
    write_file(dir, "penalties.json", PENALTIES_JSON);
    write_file(
        dir,
        "stages.json",
        stages_json.unwrap_or(DEFAULT_STAGES_JSON),
    );
    write_file(
        dir,
        "initial_conditions.json",
        initial_conditions_json.unwrap_or(DEFAULT_INITIAL_CONDITIONS_JSON),
    );
    write_file(dir, "system/buses.json", DEFAULT_BUSES_JSON);
    write_file(dir, "system/lines.json", DEFAULT_LINES_JSON);
    write_file(dir, "system/hydros.json", DEFAULT_HYDROS_JSON);
    write_file(
        dir,
        "system/thermals.json",
        thermals_json.unwrap_or(DEFAULT_THERMALS_JSON),
    );
}

/// Builds a case under `case` whose stages sample `historical_residuals` and
/// whose `{source: file}` opening tree is the one a first run exported, over a
/// 1dtoy that carries no inflow history.
pub fn write_supplied_opening_tree_case(case: &Path) {
    copy_dir_recursive(&case_dir("1dtoy"), case);
    let mut config = serde_json::json!({
        "training": {
            "selection": { "method": "sampled", "forward_passes": 1 },
            "stopping_rules": [{ "type": "iteration_limit", "limit": 1 }],
            "scenario_source": {
                "seed": 42,
                "inflow": { "scheme": "in_sample" },
                "load": { "scheme": "in_sample" },
                "ncs": { "scheme": "in_sample" }
            }
        },
        "simulation": { "enabled": false },
        "modeling": { "inflow_non_negativity": { "method": "none" } },
        "exports": { "stochastic": true }
    });
    write_file(case, "config.json", &config.to_string());

    let export = tempfile::TempDir::new().unwrap();
    let run = novomodelo()
        .args(["run", case.to_str().unwrap()])
        .args(["--output", export.path().to_str().unwrap(), "--quiet"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "the export run must succeed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    fs::copy(
        export.path().join("stochastic/noise_openings.parquet"),
        case.join("scenarios/noise_openings.parquet"),
    )
    .unwrap();

    let stages = fs::read_to_string(case.join("stages.json")).unwrap();
    let stages = stages.replace(
        "\"num_openings\": 10",
        "\"num_openings\": 10, \"sampling_method\": \"historical_residuals\"",
    );
    assert_eq!(stages.matches("historical_residuals").count(), 4);
    write_file(case, "stages.json", &stages);

    config.as_object_mut().unwrap().remove("exports");
    config["training"]["scenario_source"]["openings"] = serde_json::json!({ "source": "file" });
    write_file(case, "config.json", &config.to_string());
}

/// Builds a one-iteration d26 case under `case` that estimates its PAR models from
/// inflow history and supplies, as `scenarios/correlation.json`, the correlation a
/// first run of it estimated and exported.
pub fn write_supplied_correlation_case(case: &Path) {
    copy_dir_recursive(&case_dir("deterministic/d26-estimated-par2"), case);
    let mut config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(case.join("config.json")).unwrap()).unwrap();
    config["training"]["stopping_rules"] =
        serde_json::json!([{ "type": "iteration_limit", "limit": 1 }]);
    config["exports"] = serde_json::json!({ "stochastic": true });
    write_file(case, "config.json", &config.to_string());

    let export = tempfile::TempDir::new().unwrap();
    let run = novomodelo()
        .args(["run", case.to_str().unwrap()])
        .args(["--output", export.path().to_str().unwrap(), "--quiet"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "the export run must succeed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    fs::copy(
        export.path().join("stochastic/correlation.json"),
        case.join("scenarios/correlation.json"),
    )
    .unwrap();

    config.as_object_mut().unwrap().remove("exports");
    write_file(case, "config.json", &config.to_string());
}

/// A copy of the `1dtoy` case that trains two iterations of two forward passes and exports them.
pub fn statistics_case(extra: impl FnOnce(&mut Value)) -> TempDir {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    edit_json(&case.path().join("config.json"), |config| {
        config["training"]["selection"]["forward_passes"] = json!(2);
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 2}]);
        config["simulation"]["selection"]["num_scenarios"] = json!(8);
        config["exports"]["forward_passes"] =
            json!({"iterations": {"method": "every", "interval_iterations": 1}});
        extra(config);
    });
    case
}

pub fn run_case_into(case: &Path, out: &Path) {
    novomodelo()
        .args(["run", case.to_str().unwrap()])
        .args(["--output", out.to_str().unwrap(), "--quiet"])
        .assert()
        .success();
}
