//! `novomodelo run` writes the statistics tree of each phase it completed on rank 0, after the run.

use std::fs;
use std::path::Path;

use arrow::array::{Array, Float64Array, Int32Array, StringArray};
use assert_cmd::prelude::*;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use predicates::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;

use crate::common::i18n::{Active as T, CommandText, SummaryText};
use crate::common::varying_external_deck::{edit_json, write_external_libraries};
use crate::common::{case_dir, copy_dir_recursive, novomodelo, run_case_into, statistics_case};

const MISSING_COSTS_FILE: &str = if cfg!(feature = "pt-br") {
    "a simulação forward 1 da iteração 1 não tem um arquivo de saída costs que outras simulações forward têm"
} else {
    "forward pass 1 of iteration 1 lacks a costs output file that other forward passes have"
};

/// derived: R46 bounds the relative error of a uniform mean or deviation of N
/// scenarios by N·`f64::EPSILON`, with N = 8 simulated scenarios.
const UNIFORM_RELATIVE_TOLERANCE: f64 = 8.0 * f64::EPSILON;

/// derived: R102 bounds the relative error of a census mean or deviation by
/// (N + T)·`f64::EPSILON`, with N = 3 scenarios and T = 2 stages.
const CENSUS_RELATIVE_TOLERANCE: f64 = 5.0 * f64::EPSILON;

const COST_COLUMN: &str = "discounted_immediate_cost";

fn write_enumerated_census_deck(case: &Path) {
    edit_json(&case.join("stages.json"), |stages| {
        for stage in stages["stages"]
            .as_array_mut()
            .expect("stages.json must hold a stages array")
        {
            stage
                .as_object_mut()
                .expect("a stage must be an object")
                .remove("num_openings");
        }
        stages["policy_graph"]["nodes"] = json!([
            {"id": 0, "stage_id": 0, "scenario_id": 0},
            {"id": 1, "stage_id": 1, "scenario_id": 0},
            {"id": 2, "stage_id": 1, "scenario_id": 1},
            {"id": 3, "stage_id": 1, "scenario_id": 2},
        ]);
        stages["policy_graph"]["transitions"] = json!([
            {"source_id": 0, "target_id": 1, "probability": 0.2},
            {"source_id": 0, "target_id": 2, "probability": 0.3},
            {"source_id": 0, "target_id": 3, "probability": 0.5},
        ]);
    });
    edit_json(&case.join("config.json"), |config| {
        config["training"]["selection"] = json!({"method": "enumerated"});
        config["simulation"] = json!({"enabled": true, "selection": {"method": "enumerated"}});
    });
    write_external_libraries(case);
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(
        &fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap()
}

/// The `(sample_count, value)` of `column` on the row whose `statistic` is `label`.
fn statistic_row(table: &Path, label: &str, column: &str) -> (i32, Option<f64>) {
    let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(table).unwrap())
        .unwrap()
        .build()
        .unwrap();
    let mut found = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let labels = batch
            .column_by_name("statistic")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let counts = batch
            .column_by_name("sample_count")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let values = batch
            .column_by_name(column)
            .unwrap_or_else(|| panic!("{} must have {column}", table.display()))
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for row in (0..batch.num_rows()).filter(|&row| labels.value(row) == label) {
            let value = (!values.is_null(row)).then(|| values.value(row));
            found.push((counts.value(row), value));
        }
    }
    assert_eq!(found.len(), 1, "one {label} row in {}", table.display());
    found[0]
}

fn assert_relative(got: f64, expected: f64, tolerance: f64, what: &str) {
    let error = (got - expected).abs();
    assert!(
        error <= tolerance * expected.abs(),
        "{what}: {got} against {expected}, {} f64::EPSILON relative",
        error / expected.abs() / f64::EPSILON
    );
}

/// Compares the simulation `mean` and `std` of the cost column with the cost the
/// simulation metadata reports, and returns the statistics run record.
fn assert_cost_statistics_match_the_metadata(out: &Path, tolerance: f64) -> Value {
    let cost = &read_json(&out.join("simulation/metadata.json"))["cost"];
    let table = out.join("simulation/statistics/scenario_summary.parquet");
    let (mean_count, mean) = statistic_row(&table, "mean", COST_COLUMN);
    let (std_count, std) = statistic_row(&table, "std", COST_COLUMN);
    assert_eq!(mean_count, std_count);
    assert_relative(
        mean.unwrap(),
        cost["mean_cost"].as_f64().unwrap(),
        tolerance,
        "mean",
    );
    assert_relative(
        std.unwrap(),
        cost["std_cost"].as_f64().unwrap(),
        tolerance,
        "std",
    );
    let metadata = read_json(&out.join("simulation/statistics/metadata.json"));
    let runs = metadata["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 1);
    let mut run = runs[0].clone();
    run["sample_count"] = json!(mean_count);
    run
}

fn forward_statistics_iterations(out: &Path) -> Vec<u64> {
    read_json(&out.join("training/forward_passes/statistics/metadata.json"))["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["iteration"].as_u64().unwrap())
        .collect()
}

fn run_one_d_toy_with_statistics(extra: impl FnOnce(&mut Value)) -> TempDir {
    let case = statistics_case(extra);
    let out = TempDir::new().unwrap();
    run_case_into(case.path(), out.path());
    out
}

fn enable_checkpointing(config: &mut Value) {
    config["policy"] = json!({"checkpointing": {"enabled": true, "interval_iterations": 1}});
}

fn resume_into_iteration_three(case: &Path) {
    edit_json(&case.join("config.json"), |config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
        config["policy"]["mode"] = json!("resume");
    });
}

/// Leaves forward pass 0 of iteration 1 without its `hydros` file and forward
/// pass 1 without its `costs` file, and sets the case up to resume into iteration 3.
/// It also removes the forward statistics `_SUCCESS`, so the resume discards the
/// earlier statistics and the resumed step recomputes iteration 1.
fn damage_forward_export_and_resume(case: &Path, out: &Path) {
    for relative in [
        "training/forward_passes/hydros/iteration=0001/forward_pass=0000/data.parquet",
        "training/forward_passes/costs/iteration=0001/forward_pass=0001/data.parquet",
        "training/forward_passes/statistics/_SUCCESS",
    ] {
        fs::remove_file(out.join(relative)).unwrap_or_else(|e| panic!("{relative}: {e}"));
    }
    resume_into_iteration_three(case);
}

fn is_file(out: &Path, relative: &str) -> bool {
    out.join(relative).is_file()
}

#[test]
fn both_statistics_trees_are_written_after_a_completed_run() {
    let out = run_one_d_toy_with_statistics(|_| {});
    for relative in [
        "simulation/_SUCCESS",
        "simulation/statistics/_SUCCESS",
        "simulation/statistics/metadata.json",
        "simulation/statistics/scenario_summary.parquet",
        "training/forward_passes/statistics/_SUCCESS",
        "training/forward_passes/statistics/metadata.json",
        "training/forward_passes/statistics/summary/iteration=0002/data.parquet",
    ] {
        assert!(is_file(out.path(), relative), "missing {relative}");
    }
}

#[test]
fn each_statistics_tree_follows_the_phase_that_wrote_its_source() {
    let without_forward_export = run_one_d_toy_with_statistics(|config| {
        config["exports"] = json!({});
    });
    assert!(is_file(
        without_forward_export.path(),
        "simulation/statistics/_SUCCESS"
    ));
    assert!(is_file(
        without_forward_export.path(),
        "simulation/statistics/metadata.json"
    ));
    assert!(
        !without_forward_export
            .path()
            .join(FORWARD_STATISTICS)
            .exists()
    );

    let without_simulation = run_one_d_toy_with_statistics(|config| {
        config["simulation"]["enabled"] = json!(false);
    });
    assert!(is_file(
        without_simulation.path(),
        "training/forward_passes/statistics/_SUCCESS"
    ));
    assert!(is_file(
        without_simulation.path(),
        "training/forward_passes/statistics/metadata.json"
    ));
    assert!(
        !without_simulation
            .path()
            .join("simulation/statistics")
            .exists()
    );
}

#[test]
fn a_forward_statistics_failure_exits_4_and_keeps_the_simulation_markers() {
    let case = statistics_case(enable_checkpointing);
    let out = TempDir::new().unwrap();
    let run = || {
        let mut command = novomodelo();
        command.args(["run", case.path().to_str().unwrap()]).args([
            "--output",
            out.path().to_str().unwrap(),
            "--quiet",
        ]);
        command
    };
    run().assert().success();
    damage_forward_export_and_resume(case.path(), out.path());

    run()
        .assert()
        .failure()
        .code(4)
        .stderr(predicate::str::contains(MISSING_COSTS_FILE));

    assert!(is_file(out.path(), "simulation/_SUCCESS"));
    assert!(is_file(out.path(), "simulation/statistics/_SUCCESS"));
    assert!(
        !out.path()
            .join("training/forward_passes/statistics/_SUCCESS")
            .exists()
    );
}

#[test]
fn the_uniform_cost_statistics_match_the_simulation_metadata() {
    let out = run_one_d_toy_with_statistics(|config| {
        config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
    });
    let run = assert_cost_statistics_match_the_metadata(out.path(), UNIFORM_RELATIVE_TOLERANCE);
    let scenarios = run["scenarios_used"].as_array().unwrap().len();
    assert!(
        scenarios > 1,
        "one scenario's uniform std is null where compute_std returns 0.0"
    );
    assert_eq!(run["regime"], "uniform");
    assert_eq!(scenarios, 8);
    assert_eq!(run["sample_count"], 8);
}

#[test]
fn the_census_cost_statistics_match_the_simulation_metadata() {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(
        &case_dir("deterministic/d56-external-authoritative"),
        case.path(),
    );
    write_enumerated_census_deck(case.path());
    let out = TempDir::new().unwrap();
    run_case_into(case.path(), out.path());

    let run = assert_cost_statistics_match_the_metadata(out.path(), CENSUS_RELATIVE_TOLERANCE);
    assert_eq!(run["regime"], "census");
    assert_eq!(run["scenarios_used"], json!([0, 1, 2]));
}

#[test]
fn a_resume_keeps_the_statistics_of_the_retained_iterations() {
    let case = statistics_case(|config| {
        config["simulation"]["enabled"] = json!(false);
        enable_checkpointing(config);
    });
    let out = TempDir::new().unwrap();
    let first_iteration = out
        .path()
        .join("training/forward_passes/statistics/summary/iteration=0001/data.parquet");
    run_case_into(case.path(), out.path());
    assert_eq!(forward_statistics_iterations(out.path()), [1, 2]);
    fs::write(&first_iteration, "kept").unwrap();

    resume_into_iteration_three(case.path());
    run_case_into(case.path(), out.path());

    assert_eq!(fs::read(&first_iteration).unwrap(), b"kept");
    assert_eq!(forward_statistics_iterations(out.path()), [1, 2, 3]);
    assert!(is_file(
        out.path(),
        "training/forward_passes/statistics/_SUCCESS"
    ));
}

#[test]
fn an_absent_family_is_recorded_without_a_warning_line() {
    let case = statistics_case(|config| {
        config["simulation"]["selection"]["num_scenarios"] = json!(4);
    });
    let out = TempDir::new().unwrap();
    let output = novomodelo()
        .args(["run", case.path().to_str().unwrap()])
        .args(["--output", out.path().to_str().unwrap()])
        .assert()
        .success()
        .get_output()
        .clone();

    let metadata = read_json(&out.path().join("simulation/statistics/metadata.json"));
    let absent = metadata["runs"][0]["absent_families"].as_array().unwrap();
    assert!(absent.contains(&json!("pumping_stations")), "{absent:?}");
    assert!(
        !String::from_utf8_lossy(&output.stderr)
            .lines()
            .any(|line| line.starts_with("warning:"))
    );
}

const FORWARD_STATISTICS: &str = "training/forward_passes/statistics";
const RAW_FORWARD_SUMMARY: &str = "training/forward_passes/summary/iteration=0002/data.parquet";

fn run_output(case: &Path, out: &Path, extra: &[&str]) -> (String, String) {
    let output = novomodelo()
        .args(["--color", "never", "run", case.to_str().unwrap()])
        .args(["--output", out.to_str().unwrap()])
        .args(extra)
        .assert()
        .success()
        .get_output()
        .clone();
    (
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn a_run_prints_the_timing_lines_of_each_statistics_tree() {
    let case = statistics_case(|_| {});
    let out = TempDir::new().unwrap();
    let (stdout, stderr) = run_output(case.path(), out.path(), &[]);
    let lines: Vec<&str> = stdout.lines().collect();
    for (start, tree) in [
        (T::WRITING_SIMULATION_STATISTICS, "simulation/statistics/"),
        (
            T::WRITING_FORWARD_PASS_STATISTICS,
            "training/forward_passes/statistics/",
        ),
    ] {
        let at = lines
            .iter()
            .position(|line| *line == start)
            .unwrap_or_else(|| panic!("no line {start:?} in {stdout}"));
        assert!(
            lines[at + 1..]
                .iter()
                .any(|line| line.starts_with(T::STATISTICS_WRITTEN_LABEL) && line.contains(tree)),
            "no elapsed line for {tree} after {start:?} in {stdout}"
        );
        assert!(!stderr.contains(start));
    }
    assert!(!stderr.contains(T::STATISTICS_WRITTEN_LABEL));
}

#[test]
fn a_quiet_run_prints_no_statistics_timing_line() {
    let case = statistics_case(|_| {});
    let out = TempDir::new().unwrap();
    let (stdout, _) = run_output(case.path(), out.path(), &["--quiet"]);
    for text in [
        T::WRITING_SIMULATION_STATISTICS,
        T::WRITING_FORWARD_PASS_STATISTICS,
        T::STATISTICS_WRITTEN_LABEL,
    ] {
        assert!(!stdout.contains(text), "{text:?} printed under --quiet");
    }
}

fn forward_statistics_run() -> (TempDir, TempDir) {
    let case = statistics_case(|config| {
        config["simulation"]["selection"]["num_scenarios"] = json!(4);
    });
    let out = TempDir::new().unwrap();
    run_case_into(case.path(), out.path());
    assert!(is_file(
        out.path(),
        "training/forward_passes/statistics/_SUCCESS"
    ));
    (case, out)
}

#[test]
fn a_training_run_without_the_forward_export_removes_the_earlier_export() {
    let (case, out) = forward_statistics_run();
    assert!(out.path().join(RAW_FORWARD_SUMMARY).is_file());
    edit_json(&case.path().join("config.json"), |config| {
        config["exports"] = json!({});
    });

    run_case_into(case.path(), out.path());

    for earlier in [
        "training/forward_passes",
        "training/dictionaries/forward_passes.csv",
    ] {
        assert!(
            !out.path().join(earlier).exists(),
            "{earlier} survived a rerun without exports.forward_passes"
        );
    }
    assert!(is_file(out.path(), "simulation/statistics/_SUCCESS"));
}

#[test]
fn a_simulation_only_run_keeps_the_forward_statistics() {
    let (case, out) = forward_statistics_run();
    let kept = ["_SUCCESS", "metadata.json"].map(|name| {
        let path = out.path().join(FORWARD_STATISTICS).join(name);
        let bytes = fs::read(&path).unwrap();
        (path, bytes)
    });
    edit_json(&case.path().join("config.json"), |config| {
        config["training"]["enabled"] = json!(false);
        config["exports"] = json!({});
    });

    run_case_into(case.path(), out.path());

    for (path, bytes) in kept {
        assert_eq!(
            fs::read(&path).unwrap(),
            bytes,
            "{} changed",
            path.display()
        );
    }
}

#[cfg(feature = "mpi")]
mod mpi {
    use std::path::Path;
    use std::process::{Command, Output};

    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::{
        MISSING_COSTS_FILE, damage_forward_export_and_resume, enable_checkpointing, read_json,
        run_case_into, statistics_case,
    };
    use crate::common::{mpiexec, novomodelo, snapshot_files};

    fn run_on_two_ranks(case: &TempDir, out: &TempDir) -> Output {
        Command::new("timeout")
            .args(["-s", "KILL", "300"])
            .arg(mpiexec())
            .args(["-n", "2"])
            .arg(novomodelo().get_program())
            .args(["run", case.path().to_str().unwrap()])
            .args(["--output", out.path().to_str().unwrap(), "--quiet"])
            .output()
            .unwrap()
    }

    #[test]
    fn a_rank_zero_statistics_failure_exits_4_on_every_rank() {
        let case = statistics_case(enable_checkpointing);
        let out = TempDir::new().unwrap();
        let first = run_on_two_ranks(&case, &out);
        assert!(
            first.status.success(),
            "{}",
            String::from_utf8_lossy(&first.stderr)
        );
        damage_forward_export_and_resume(case.path(), out.path());

        let resumed = run_on_two_ranks(&case, &out);
        let stderr = String::from_utf8_lossy(&resumed.stderr);
        assert_eq!(resumed.status.code(), Some(4), "{stderr}");
        assert!(stderr.contains(MISSING_COSTS_FILE), "{stderr}");
        let (peer_failure, prefixes) = if cfg!(feature = "pt-br") {
            (
                "o processo (rank) 0 falhou ao gravar os arquivos de saída da execução",
                ["processo (rank) 0:", "processo (rank) 1:"],
            )
        } else {
            (
                "rank 0 failed to write the run outputs",
                ["rank 0:", "rank 1:"],
            )
        };
        assert!(stderr.contains(peer_failure), "{stderr}");
        for prefix in prefixes {
            assert!(
                stderr.lines().any(|line| line == prefix),
                "{prefix}\n{stderr}"
            );
        }
        assert!(!stderr.contains("MPI_Abort(MPI_COMM_WORLD, "), "{stderr}");
        assert!(out.path().join("simulation/_SUCCESS").is_file());
        assert!(out.path().join("simulation/statistics/_SUCCESS").is_file());
        assert!(
            !out.path()
                .join("training/forward_passes/statistics/_SUCCESS")
                .exists()
        );
    }

    #[test]
    fn no_rank_exits_before_the_simulation_statistics_marker() {
        let case = statistics_case(|config| {
            config["simulation"]["selection"]["num_scenarios"] = json!(32);
        });
        let out = TempDir::new().unwrap();
        let flags = TempDir::new().unwrap();
        let launched = Command::new("timeout")
            .args(["-s", "KILL", "300"])
            .arg(mpiexec())
            .args(["-n", "2", "sh", "-c"])
            .arg(
                r#""$1" run "$2" --output "$3" --quiet; code=$?; test -f "$3/simulation/statistics/_SUCCESS" || touch "$4/early.$PMI_RANK"; exit $code"#,
            )
            .arg("sh")
            .arg(novomodelo().get_program())
            .args([case.path(), out.path(), flags.path()])
            .output()
            .unwrap();
        assert!(
            launched.status.success(),
            "{}",
            String::from_utf8_lossy(&launched.stderr)
        );
        let early: Vec<_> = std::fs::read_dir(flags.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert!(
            early.is_empty(),
            "ranks exited before the marker: {early:?}"
        );
    }

    fn without_source_completed_at(mut metadata: Value) -> Value {
        metadata
            .as_object_mut()
            .unwrap()
            .remove("source_completed_at");
        metadata
    }

    #[test]
    fn two_ranks_write_the_statistics_bytes_of_one_rank() {
        let case = statistics_case(|config| {
            config["training"]["stopping_rules"] = json!([{"type": "iteration_limit", "limit": 3}]);
        });
        let single = TempDir::new().unwrap();
        run_case_into(case.path(), single.path());
        let two_ranks = TempDir::new().unwrap();
        let launched = run_on_two_ranks(&case, &two_ranks);
        assert!(
            launched.status.success(),
            "{}",
            String::from_utf8_lossy(&launched.stderr)
        );

        let (single, two_ranks) = (single.path(), two_ranks.path());
        assert_eq!(crate::mpi::probe_entries(two_ranks), Vec::<String>::new());
        assert_eq!(
            read_json(&two_ranks.join("simulation/metadata.json"))["distribution"]["world_size"],
            2
        );
        let raw = "simulation/scenario_summary.parquet";
        assert_eq!(
            std::fs::read(single.join(raw)).unwrap(),
            std::fs::read(two_ranks.join(raw)).unwrap(),
            "{raw}"
        );
        for (tree, source) in [
            ("simulation/statistics", "simulation/metadata.json"),
            (
                "training/forward_passes/statistics",
                "training/metadata.json",
            ),
        ] {
            let mut files = [single, two_ranks].map(|out| snapshot_files(&out.join(tree)));
            for files in &mut files {
                files
                    .remove(Path::new("metadata.json"))
                    .expect("metadata.json");
            }
            assert!(files[0].len() > 1, "{tree} holds its tables");
            assert_eq!(files[0], files[1], "{tree}");
            let [single_metadata, two_ranks_metadata] =
                [single, two_ranks].map(|out| read_json(&out.join(tree).join("metadata.json")));
            for (out, metadata) in [(single, &single_metadata), (two_ranks, &two_ranks_metadata)] {
                assert_eq!(
                    metadata["source_completed_at"],
                    read_json(&out.join(source))["completed_at"],
                    "{tree} of {}",
                    out.display()
                );
            }
            assert_eq!(
                without_source_completed_at(single_metadata),
                without_source_completed_at(two_ranks_metadata),
                "{tree}/metadata.json"
            );
        }
    }
}
