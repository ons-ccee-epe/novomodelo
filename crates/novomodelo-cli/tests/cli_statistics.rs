//! `novomodelo statistics` rebuilds the statistics trees of an existing run directory.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use assert_cmd::prelude::*;
use serde_json::json;

mod common;

use common::i18n::{Active as T, CommandText};
use common::{file_manifest, novomodelo, run_case_into, statistics_case};

const TREES: [&str; 2] = [
    "simulation/statistics",
    "training/forward_passes/statistics",
];

fn manifest_of_trees(out: &std::path::Path) -> Vec<String> {
    TREES
        .iter()
        .map(|tree| file_manifest(&out.join(tree)))
        .collect()
}

fn remove_trees(out: &std::path::Path) {
    for tree in TREES {
        std::fs::remove_dir_all(out.join(tree)).unwrap();
    }
}

fn statistics(case: &std::path::Path, out: &std::path::Path) -> std::process::Command {
    let mut command = novomodelo();
    command
        .args(["--color", "never", "statistics"])
        .arg(case)
        .arg("--output")
        .arg(out);
    command
}

#[test]
fn the_statistics_command_rebuilds_the_bytes_of_the_run() {
    let case = statistics_case(|_| {});
    let out = tempfile::TempDir::new().unwrap();
    run_case_into(case.path(), out.path());
    let run = manifest_of_trees(out.path());
    remove_trees(out.path());

    statistics(case.path(), out.path())
        .arg("--quiet")
        .assert()
        .success();
    assert_eq!(manifest_of_trees(out.path()), run);

    statistics(case.path(), out.path())
        .arg("--quiet")
        .assert()
        .success();
    assert_eq!(manifest_of_trees(out.path()), run);
}

#[test]
fn a_run_directory_without_a_forward_export_skips_the_forward_tree_with_a_line() {
    let case = statistics_case(|config| config["exports"] = json!({}));
    let out = tempfile::TempDir::new().unwrap();
    run_case_into(case.path(), out.path());
    let skipped = T.statistics_source_skipped("training/forward_passes/");

    let output = statistics(case.path(), out.path()).output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.lines().any(|line| line == skipped), "{stdout}");
    assert!(!stdout.contains(&T.statistics_source_skipped("simulation/")));
    assert!(out.path().join("simulation/statistics/_SUCCESS").is_file());
    assert!(!out.path().join(TREES[1]).exists());

    let output = statistics(case.path(), out.path())
        .arg("--quiet")
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(!String::from_utf8(output.stdout).unwrap().contains(&skipped));
}

#[test]
fn a_directory_with_no_source_exits_2() {
    let case = statistics_case(|_| {});
    let out = tempfile::TempDir::new().unwrap();
    let output = statistics(case.path(), out.path()).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(&T.no_statistics_source(out.path().display())),
        "{stderr}"
    );
}

#[cfg(feature = "mpi")]
mod mpi {
    use assert_cmd::prelude::*;
    use std::path::Path;
    use std::process::Command;

    use tempfile::TempDir;

    use super::{
        TREES, manifest_of_trees, remove_trees, run_case_into, statistics, statistics_case,
    };
    use crate::common::i18n::{Active as T, CommandText};
    use crate::common::{mpiexec, novomodelo};

    fn launcher() -> Command {
        let mut command = Command::new("timeout");
        command.args(["-s", "KILL", "300"]).arg(mpiexec());
        command.env("LD_LIBRARY_PATH", "/opt/mpich/lib");
        command
    }

    fn binary() -> std::path::PathBuf {
        novomodelo().get_program().into()
    }

    #[test]
    fn two_ranks_rebuild_the_bytes_of_one_rank() {
        let case = statistics_case(|_| {});
        let out = TempDir::new().unwrap();
        run_case_into(case.path(), out.path());
        remove_trees(out.path());
        statistics(case.path(), out.path())
            .arg("--quiet")
            .assert()
            .success();
        let single = manifest_of_trees(out.path());
        remove_trees(out.path());

        let status = launcher()
            .args(["-n", "2"])
            .arg(binary())
            .args(["statistics"])
            .arg(case.path())
            .arg("--output")
            .arg(out.path())
            .arg("--quiet")
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(manifest_of_trees(out.path()), single);
    }

    #[test]
    fn a_rank_zero_failure_of_the_statistics_command_exits_2_on_every_rank() {
        let case = statistics_case(|_| {});
        let out = TempDir::new().unwrap();
        let codes = TempDir::new().unwrap();
        let output = launcher()
            .args(["-n", "2", "sh", "-c"])
            .arg(
                r#""$1" statistics "$2" --output "$3" --quiet; code=$?; echo $code > "$4/exit.$PMI_RANK"; exit $code"#,
            )
            .arg("sh")
            .arg(binary())
            .arg(case.path())
            .arg(out.path())
            .arg(codes.path())
            .output()
            .unwrap();
        for rank in 0..2 {
            let code = std::fs::read_to_string(codes.path().join(format!("exit.{rank}"))).unwrap();
            assert_eq!(code.trim(), "2", "rank {rank}");
        }
        let stderr = String::from_utf8(output.stderr).unwrap();
        let message = T.no_statistics_source(out.path().display());
        assert_eq!(stderr.matches(&message).count(), 1, "{stderr}");
    }

    #[test]
    fn the_statistics_command_reads_and_writes_only_rank_zeros_output_directory() {
        let case = statistics_case(|_| {});
        let a = TempDir::new().unwrap();
        let b = TempDir::new().unwrap();
        run_case_into(case.path(), a.path());
        remove_trees(a.path());

        let rank = |out: &Path| -> Vec<std::ffi::OsString> {
            vec![
                "-n".into(),
                "1".into(),
                binary().into(),
                "statistics".into(),
                case.path().into(),
                "--output".into(),
                out.into(),
                "--quiet".into(),
            ]
        };
        let status = launcher()
            .args(rank(a.path()))
            .arg(":")
            .args(rank(b.path()))
            .status()
            .unwrap();
        assert!(status.success());
        for tree in TREES {
            assert!(a.path().join(tree).join("_SUCCESS").is_file(), "{tree}");
        }
        assert_eq!(std::fs::read_dir(b.path()).unwrap().count(), 0);
    }
}
