//! Two-rank runs with exports set write the result bytes of a single-process run.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};
use tempfile::TempDir;

use crate::common::varying_external_deck::edit_json;
use crate::common::{case_dir, copy_dir_recursive, mpiexec, novomodelo};

fn exporting_case(name: &str, edit: impl FnOnce(&mut Value)) -> TempDir {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir(name), case.path());
    edit_json(&case.path().join("config.json"), edit);
    case
}

fn assert_ran(launched: &Output, what: &str) {
    assert!(
        launched.status.success(),
        "{what}: {}",
        String::from_utf8_lossy(&launched.stderr)
    );
}

fn run_single(case: &Path, out: &Path) {
    let launched = novomodelo()
        .args(["run", case.to_str().unwrap()])
        .args(["--output", out.to_str().unwrap(), "--quiet"])
        .output()
        .unwrap();
    assert_ran(&launched, "single process");
}

fn run_two_ranks(case: &Path, out: &Path) {
    let launched = Command::new("timeout")
        .args(["-s", "KILL", "300"])
        .arg(mpiexec())
        .args(["-n", "2"])
        .arg(novomodelo().get_program())
        .args(["run", case.to_str().unwrap()])
        .args(["--output", out.to_str().unwrap(), "--quiet"])
        .output()
        .unwrap();
    assert_ran(&launched, "two ranks");
}

fn assert_same_results(reference: &Path, compared: &Path) {
    let [reference_files, compared_files] = [reference, compared].map(|out| {
        let mut files = crate::result_outputs(out);
        files.remove(Path::new(
            "training/forward_passes/statistics/metadata.json",
        ));
        files
    });
    let only_one: Vec<_> = reference_files
        .keys()
        .filter(|path| !compared_files.contains_key(*path))
        .chain(
            compared_files
                .keys()
                .filter(|path| !reference_files.contains_key(*path)),
        )
        .collect();
    assert!(only_one.is_empty(), "written by one run only: {only_one:?}");
    for (path, bytes) in &reference_files {
        assert!(
            *bytes == compared_files[path],
            "{} differs between the runs",
            path.display()
        );
    }
}

fn assert_ran_on_two_ranks(out: &Path) {
    let metadata: Value =
        serde_json::from_str(&fs::read_to_string(out.join("simulation/metadata.json")).unwrap())
            .unwrap();
    assert_eq!(metadata["distribution"]["world_size"], 2);
}

#[test]
fn two_ranks_write_the_duals_of_one_rank() {
    let case = exporting_case("1dtoy", |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
        config["training"]["selection"]["forward_passes"] = json!(2);
        config["simulation"]["selection"]["num_scenarios"] = json!(8);
        config["exports"]["duals"] = json!({"method": "all"});
        config["exports"]["forward_passes"] =
            json!({"iterations": {"method": "every", "interval_iterations": 1}});
    });
    let single = TempDir::new().unwrap();
    run_single(case.path(), single.path());
    let two_ranks = TempDir::new().unwrap();
    run_two_ranks(case.path(), two_ranks.path());

    assert_same_results(single.path(), two_ranks.path());
    assert_ran_on_two_ranks(two_ranks.path());
    let partitions = fs::read_dir(two_ranks.path().join("simulation/cut_weights"))
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("scenario_id=")
        })
        .count();
    assert_eq!(partitions, 8);
    assert!(
        two_ranks
            .path()
            .join("training/forward_passes/cut_weights")
            .is_dir()
    );
}

#[test]
fn two_ranks_write_the_stage_rows_of_one_rank_on_a_chronological_deck() {
    let case = exporting_case("deterministic/d46-travel-time-chronological", |config| {
        config["simulation"]["selection"]["num_scenarios"] = json!(4);
        config["training"]["selection"]["forward_passes"] = json!(2);
        config["exports"]["forward_passes"] =
            json!({"iterations": {"method": "every", "interval_iterations": 1}});
    });
    let single = TempDir::new().unwrap();
    run_single(case.path(), single.path());
    let two_ranks = TempDir::new().unwrap();
    run_two_ranks(case.path(), two_ranks.path());

    assert_same_results(single.path(), two_ranks.path());
    assert_ran_on_two_ranks(two_ranks.path());
    let stage_rows: usize = crate::read_batches(
        &two_ranks
            .path()
            .join("simulation/hydros/scenario_id=0001/data.parquet"),
    )
    .iter()
    .map(|batch| batch.column_by_name("block_id").unwrap().null_count())
    .sum();
    assert!(stage_rows > 0);
}

#[test]
fn a_resume_on_one_rank_after_two_writes_the_bytes_of_one_uninterrupted_run() {
    let case_with_limit = |limit: u32| {
        exporting_case("1dtoy", |config| {
            config["training"]["stopping_rules"] =
                json!([{"type": "iteration_limit", "limit": limit}]);
            config["training"]["selection"]["forward_passes"] = json!(2);
            config["simulation"]["selection"]["num_scenarios"] = json!(8);
            config["exports"]["duals"] = json!({"method": "all"});
            config["exports"]["forward_passes"] =
                json!({"iterations": {"method": "every", "interval_iterations": 1}});
            config["policy"] =
                json!({"checkpointing": {"enabled": true, "interval_iterations": 1}});
        })
    };
    let reference_case = case_with_limit(3);
    let reference = TempDir::new().unwrap();
    run_single(reference_case.path(), reference.path());

    let resumed_case = case_with_limit(2);
    let resumed = TempDir::new().unwrap();
    run_two_ranks(resumed_case.path(), resumed.path());
    edit_json(&resumed_case.path().join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
        config["policy"]["mode"] = json!("resume");
    });
    run_single(resumed_case.path(), resumed.path());

    assert_same_results(reference.path(), resumed.path());
    let mut iterations: Vec<String> =
        fs::read_dir(resumed.path().join("training/forward_passes/cut_weights"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with("iteration="))
            .collect();
    iterations.sort();
    assert_eq!(iterations, ["iteration=0002", "iteration=0003"]);
}
