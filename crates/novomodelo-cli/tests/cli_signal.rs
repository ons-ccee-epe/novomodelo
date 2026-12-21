//! Integration tests for how `novomodelo run` handles SIGTERM and SIGINT, in one
//! process and under `mpiexec -n 2`, and for the exit code every rank takes when
//! rank 0's final writes fail. The tests spawn the binary, signal a process at a
//! stdout readiness line or once an output directory exists, and check the exit
//! status and outputs.

#![cfg(unix)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use signal_hook::consts::signal::{SIGINT, SIGTERM};
use tempfile::TempDir;

mod common;
use common::i18n::{Active as T, CommandText, ProgressText, SummaryText};
use common::{case_dir, copy_dir_recursive, novomodelo, write_file};

const TIMEOUT: Duration = Duration::from_secs(180);

const STOP_CONFIG: &str = r#"{
  "training": {
    "selection": { "method": "sampled", "forward_passes": 1 },
    "stopping_rules": [{ "type": "iteration_limit", "limit": 1000 }],
    "scenario_source": {
      "seed": 42,
      "inflow": { "scheme": "in_sample" },
      "load": { "scheme": "in_sample" },
      "ncs": { "scheme": "in_sample" }
    }
  },
  "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 100 } },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

const SLOW_ITERATION_CONFIG: &str = r#"{
  "training": {
    "selection": { "method": "sampled", "forward_passes": 152 },
    "stopping_rules": [{ "type": "iteration_limit", "limit": 1000 }],
    "scenario_source": {
      "seed": 42,
      "inflow": { "scheme": "in_sample" },
      "load": { "scheme": "in_sample" },
      "ncs": { "scheme": "in_sample" }
    }
  },
  "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 100 } },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

const LONG_SIMULATION_CONFIG: &str = r#"{
  "training": {
    "selection": { "method": "sampled", "forward_passes": 1 },
    "stopping_rules": [{ "type": "iteration_limit", "limit": 2 }],
    "scenario_source": {
      "seed": 42,
      "inflow": { "scheme": "in_sample" },
      "load": { "scheme": "in_sample" },
      "ncs": { "scheme": "in_sample" }
    }
  },
  "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 2000 } },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

const STATISTICS_STEP_CONFIG: &str = r#"{
  "training": {
    "selection": { "method": "sampled", "forward_passes": 1 },
    "stopping_rules": [{ "type": "iteration_limit", "limit": 2 }],
    "scenario_source": {
      "seed": 42,
      "inflow": { "scheme": "in_sample" },
      "load": { "scheme": "in_sample" },
      "ncs": { "scheme": "in_sample" }
    }
  },
  "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 200 } },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

const THREE_ITERATION_CONFIG: &str = r#"{
  "training": {
    "selection": { "method": "sampled", "forward_passes": 1 },
    "stopping_rules": [{ "type": "iteration_limit", "limit": 3 }],
    "scenario_source": {
      "seed": 42,
      "inflow": { "scheme": "in_sample" },
      "load": { "scheme": "in_sample" },
      "ncs": { "scheme": "in_sample" }
    }
  },
  "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 100 } },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

const SLOW_THREE_ITERATION_CONFIG: &str = r#"{
  "training": {
    "selection": { "method": "sampled", "forward_passes": 232 },
    "stopping_rules": [{ "type": "iteration_limit", "limit": 3 }],
    "scenario_source": {
      "seed": 42,
      "inflow": { "scheme": "in_sample" },
      "load": { "scheme": "in_sample" },
      "ncs": { "scheme": "in_sample" }
    }
  },
  "simulation": { "enabled": true, "selection": { "method": "sampled", "num_scenarios": 100 } },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

const NO_SIMULATION_CONFIG: &str = r#"{
  "training": {
    "selection": { "method": "sampled", "forward_passes": 1 },
    "stopping_rules": [{ "type": "iteration_limit", "limit": 1000 }],
    "scenario_source": {
      "seed": 42,
      "inflow": { "scheme": "in_sample" },
      "load": { "scheme": "in_sample" },
      "ncs": { "scheme": "in_sample" }
    }
  },
  "simulation": { "enabled": false },
  "modeling": { "inflow_non_negativity": { "method": "none" } }
}"#;

fn case_with_config(config_json: &str) -> TempDir {
    let case = TempDir::new().unwrap();
    copy_dir_recursive(&case_dir("1dtoy"), case.path());
    write_file(case.path(), "config.json", config_json);
    case
}

fn output_with_a_stale_simulation_partition() -> TempDir {
    let out = TempDir::new().unwrap();
    write_file(
        out.path(),
        "simulation/costs/scenario_id=9999/data.parquet",
        "",
    );
    out
}

fn spawn_run(
    launcher: Option<&Path>,
    case: &Path,
    out: &Path,
) -> (Child, Receiver<String>, Receiver<String>) {
    let binary = novomodelo();
    let mut command = match launcher {
        Some(launcher) => {
            let mut command = Command::new(launcher);
            command.args(["-n", "2"]).arg(binary.get_program());
            command
        }
        None => binary,
    };
    // A signal can truncate a child's coverage profile mid-write, and one
    // corrupt profile fails the whole `cargo llvm-cov` merge.
    if std::env::var_os("LLVM_PROFILE_FILE").is_some() {
        command.env("LLVM_PROFILE_FILE", out.join("novomodelo-%p.profraw"));
    }
    let mut child = command
        .args(["--color", "never", "run"])
        .arg(case)
        .arg("--output")
        .arg(out)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("novomodelo must spawn");

    let stdout = read_lines(child.stdout.take().expect("stdout is piped"));
    let stderr = read_lines(child.stderr.take().expect("stderr is piped"));
    (child, stdout, stderr)
}

/// Drains `stream` on its own thread, so the run never blocks on a full pipe
/// even when nobody reads the receiver.
fn read_lines(stream: impl Read + Send + 'static) -> Receiver<String> {
    let mut reader = BufReader::new(stream);
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut line = Vec::new();
        while reader.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
            let _ = tx.send(String::from_utf8_lossy(&line).trim_end().to_string());
            line.clear();
        }
    });
    rx
}

fn wait_for_line(
    child: &mut Child,
    rx: &Receiver<String>,
    pred: impl Fn(&str) -> bool,
    deadline: Instant,
) -> String {
    loop {
        let failure = match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) if pred(&line) => return line,
            Ok(_) => continue,
            Err(RecvTimeoutError::Timeout) => format!("no matching stdout line within {TIMEOUT:?}"),
            Err(RecvTimeoutError::Disconnected) => {
                "the run closed stdout before printing the expected line".to_string()
            }
        };
        let _ = child.kill();
        let status = child.wait();
        panic!("{failure}; the run ended with {status:?}");
    }
}

fn is_progress_line(line: &str) -> bool {
    line.split_whitespace()
        .find_map(|token| token.split_once('/'))
        .and_then(|(k, n)| Some((k.parse::<u64>().ok()?, n.parse::<u64>().ok()?)))
        .is_some_and(|(k, n)| line.starts_with(&T.training_log_prefix(k, n)))
}

/// `kill` exits 0 on an exited but unreaped child, so liveness is checked first.
fn send(child: &mut Child, sig: &str) {
    if let Some(status) = child.try_wait().expect("try_wait must succeed") {
        panic!("the run exited before the signal {sig}: {status}");
    }
    signal_pids(&[child.id()], sig);
}

fn signal_pids(pids: &[u32], sig: &str) {
    let status = Command::new("kill")
        .args(["-s", sig])
        .args(pids.iter().map(u32::to_string))
        .status()
        .expect("kill must spawn");
    assert!(
        status.success(),
        "a process in {pids:?} exited before the signal {sig}"
    );
}

fn wait_until(child: &mut Child, deadline: Instant) -> ExitStatus {
    loop {
        if let Some(status) = child.try_wait().expect("try_wait must succeed") {
            return status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the run did not exit within {TIMEOUT:?}");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// Waits until `simulation/statistics/` exists: the step's first table creates it,
/// after every rank has opened its signal window.
fn wait_for_the_statistics_step(child: &mut Child, out: &Path, deadline: Instant) {
    let tree = out.join("simulation/statistics");
    while !tree.exists() {
        if let Some(status) = child.try_wait().expect("try_wait must succeed") {
            panic!("the run exited before the statistics step: {status}");
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the statistics step did not start within {TIMEOUT:?}");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn assert_stopped_statistics_step_outputs(out: &Path) {
    assert!(out.join("training/_SUCCESS").is_file());
    assert!(out.join("simulation/_SUCCESS").is_file());
    assert!(!out.join("simulation/statistics/_SUCCESS").exists());
    assert!(!out.join("simulation/statistics/metadata.json").exists());
}

fn assert_one_signal_stops_the_statistics_step(sig: &str) {
    let case = case_with_config(STATISTICS_STEP_CONFIG);
    let out = TempDir::new().unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, _stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_the_statistics_step(&mut child, out.path(), deadline);
    send(&mut child, sig);
    let status = wait_until(&mut child, deadline);

    assert_eq!(status.code(), Some(5), "{status}");
    assert_stopped_statistics_step_outputs(out.path());
}

/// The lines of `rx` not yet consumed, through the end of the stream.
fn remaining_lines(rx: &Receiver<String>, deadline: Instant) -> Vec<String> {
    let mut lines = Vec::new();
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) => lines.push(line),
            Err(RecvTimeoutError::Disconnected) => return lines,
            Err(RecvTimeoutError::Timeout) => panic!("a stream stayed open after the run exited"),
        }
    }
}

fn read_json(path: &Path) -> Value {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{} must be readable: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn assert_signal_stop_outputs(out: &Path) {
    let training = read_json(&out.join("training/metadata.json"));
    assert_eq!(training["status"], "partial");
    assert_eq!(
        training["convergence"]["termination_reason"],
        "graceful_shutdown"
    );
    let completed = training["iterations"]["completed"].as_u64().unwrap();
    assert!(
        (2..1000).contains(&completed),
        "the stop must land on a boundary after the signalled iteration, got {completed}"
    );

    assert_checkpoint_at(out, completed);
    assert_skipped_simulation(out);
}

fn assert_checkpoint_at(out: &Path, completed: u64) {
    let checkpoint = novomodelo_io::read_policy_checkpoint(&out.join("policy"))
        .expect("the stopped run must leave a readable policy checkpoint");
    assert_eq!(
        u64::from(checkpoint.metadata.producer.completed_iterations),
        completed
    );
}

fn assert_skipped_simulation(out: &Path) {
    let simulation = read_json(&out.join("simulation/metadata.json"));
    assert_eq!(simulation["status"], "partial");
    assert_eq!(
        simulation["scenarios"],
        json!({ "total": 100, "completed": 0 })
    );
    assert!(out.join("simulation/_SUCCESS").is_file());
    assert!(!out.join("simulation/costs").exists());
}

fn assert_one_signal_stops_gracefully(sig: &str) {
    let case = case_with_config(STOP_CONFIG);
    let out = output_with_a_stale_simulation_partition();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_line(&mut child, &stdout, is_progress_line, deadline);
    send(&mut child, sig);
    let status = wait_until(&mut child, deadline);

    assert_eq!(
        status.code(),
        Some(5),
        "the run must stop gracefully: {status}"
    );
    assert_signal_stop_outputs(out.path());
}

#[test]
fn sigterm_stop_skips_the_configured_simulation() {
    assert_one_signal_stops_gracefully("TERM");
}

#[test]
fn sigint_stop_skips_the_configured_simulation() {
    assert_one_signal_stops_gracefully("INT");
}

#[test]
fn repeated_sigterm_stays_graceful_through_the_final_writes() {
    let case = case_with_config(STOP_CONFIG);
    let out = output_with_a_stale_simulation_partition();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_line(&mut child, &stdout, is_progress_line, deadline);
    send(&mut child, "TERM");
    wait_for_line(
        &mut child,
        &stdout,
        |line| line == T::WRITING_TRAINING_OUTPUTS,
        deadline,
    );
    send(&mut child, "TERM");
    let status = wait_until(&mut child, deadline);

    assert_eq!(
        status.code(),
        Some(5),
        "the run must stop gracefully: {status}"
    );
    assert_signal_stop_outputs(out.path());
    assert!(out.path().join("training/_SUCCESS").is_file());
}

#[test]
fn second_sigint_terminates_a_single_process_run_by_sigint() {
    let case = case_with_config(SLOW_ITERATION_CONFIG);
    let out = TempDir::new().unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_line(&mut child, &stdout, is_progress_line, deadline);
    send(&mut child, "INT");
    thread::sleep(Duration::from_millis(20));
    send(&mut child, "INT");
    let status = wait_until(&mut child, deadline);

    assert_eq!(status.signal(), Some(SIGINT), "{status}");
}

#[test]
fn sigterm_during_the_simulation_terminates_by_the_signal() {
    let case = case_with_config(LONG_SIMULATION_CONFIG);
    let out = TempDir::new().unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_line(
        &mut child,
        &stdout,
        |line| line == T.simulation_log_starting(2000, 1, 1),
        deadline,
    );
    send(&mut child, "TERM");
    let status = wait_until(&mut child, deadline);

    assert_eq!(status.signal(), Some(SIGTERM), "{status}");
    assert!(!out.path().join("simulation/_SUCCESS").exists());
}

#[test]
fn sigint_during_the_statistics_step_exits_5_without_its_marker() {
    assert_one_signal_stops_the_statistics_step("INT");
}

#[test]
fn sigterm_during_the_statistics_step_exits_5_without_its_marker() {
    assert_one_signal_stops_the_statistics_step("TERM");
}

#[test]
fn sigterm_during_the_training_writes_never_completes_the_simulation() {
    let case = case_with_config(THREE_ITERATION_CONFIG);
    let out = TempDir::new().unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_line(
        &mut child,
        &stdout,
        |line| line == T::WRITING_TRAINING_OUTPUTS,
        deadline,
    );
    send(&mut child, "TERM");
    let status = wait_until(&mut child, deadline);

    let out = out.path();
    if status.signal().is_none() {
        assert_eq!(status.code(), Some(5), "{status}");
        let training = read_json(&out.join("training/metadata.json"));
        assert_eq!(training["status"], "complete");
        assert_eq!(
            training["convergence"]["termination_reason"],
            "iteration_limit"
        );
        let simulation = read_json(&out.join("simulation/metadata.json"));
        assert_eq!(simulation["status"], "partial");
        assert_eq!(simulation["scenarios"]["completed"], 0);
        assert!(out.join("simulation/_SUCCESS").is_file());
    } else {
        assert_eq!(status.signal(), Some(SIGTERM), "{status}");
        assert!(!out.join("simulation/_SUCCESS").exists());
    }
}

#[test]
fn signal_coincident_with_the_iteration_limit_exits_5_with_complete_training() {
    let case = case_with_config(SLOW_THREE_ITERATION_CONFIG);
    let out = output_with_a_stale_simulation_partition();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_line(
        &mut child,
        &stdout,
        |line| line.starts_with(&T.training_log_prefix(2, 3)),
        deadline,
    );
    send(&mut child, "TERM");
    let status = wait_until(&mut child, deadline);
    let timings: Vec<String> = remaining_lines(&stdout, deadline)
        .into_iter()
        .filter(|line| {
            line.starts_with(&T.training_log_prefix(3, 3)) || line.contains(T::OUTPUT_WRITTEN_LABEL)
        })
        .collect();
    println!("{timings:#?}");

    assert_ne!(
        status.signal(),
        Some(SIGTERM),
        "iteration 3 plus the training writes must outlast the signal's delivery: {timings:#?}"
    );
    assert_eq!(status.code(), Some(5), "{status}");
    let out = out.path();
    let training = read_json(&out.join("training/metadata.json"));
    assert_eq!(training["status"], "complete");
    assert_eq!(
        training["convergence"]["termination_reason"],
        "iteration_limit"
    );
    assert_eq!(training["iterations"]["completed"], 3);
    assert_checkpoint_at(out, 3);
    assert_skipped_simulation(out);
}

#[test]
fn sigterm_stop_without_a_configured_simulation_exits_5() {
    let case = case_with_config(NO_SIMULATION_CONFIG);
    let out = TempDir::new().unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let (mut child, stdout, _stderr) = spawn_run(None, case.path(), out.path());

    wait_for_line(&mut child, &stdout, is_progress_line, deadline);
    send(&mut child, "TERM");
    let status = wait_until(&mut child, deadline);

    assert_eq!(status.code(), Some(5), "{status}");
    let out = out.path();
    let training = read_json(&out.join("training/metadata.json"));
    assert_eq!(training["status"], "partial");
    assert_checkpoint_at(out, training["iterations"]["completed"].as_u64().unwrap());
    assert!(!out.join("simulation/metadata.json").exists());
}

#[cfg(feature = "mpi")]
mod mpi {
    use std::os::unix::ffi::OsStrExt;

    use super::common::i18n::ErrorText;
    use super::common::mpiexec;
    use super::*;

    const FORWARD_EXPORT_CONFIG: &str = r#"{
      "training": {
        "selection": { "method": "sampled", "forward_passes": 2 },
        "stopping_rules": [{ "type": "iteration_limit", "limit": 3 }],
        "scenario_source": {
          "seed": 42,
          "inflow": { "scheme": "in_sample" },
          "load": { "scheme": "in_sample" },
          "ncs": { "scheme": "in_sample" }
        }
      },
      "simulation": { "enabled": false },
      "exports": {
        "forward_passes": { "iterations": { "method": "every", "interval_iterations": 1 } }
      },
      "modeling": { "inflow_non_negativity": { "method": "none" } }
    }"#;

    /// Every rank prints its prefix line, `message` reaches stderr, and no rank aborts.
    fn assert_every_rank_left_without_abort(stderr: &[String], message: &str, context: &str) {
        for rank in 0..2 {
            let prefix = T.rank_prefix(rank);
            assert!(stderr.contains(&prefix), "{context}: {prefix}\n{stderr:#?}");
        }
        assert!(
            stderr.iter().any(|line| line.contains(message)),
            "{context}: {message}\n{stderr:#?}"
        );
        assert!(
            !stderr.iter().any(|line| line.contains("MPI_Abort")),
            "{context}: {stderr:#?}"
        );
    }

    /// The PID of the `rank` process launched with `--output out`.
    fn rank_pid(out: &Path, rank: u32) -> u32 {
        let out_arg = out.as_os_str().as_bytes();
        let rank_var = format!("PMI_RANK={rank}");
        for entry in fs::read_dir("/proc").unwrap().flatten() {
            let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse().ok()) else {
                continue;
            };
            let (Ok(cmdline), Ok(environ)) = (
                fs::read(entry.path().join("cmdline")),
                fs::read(entry.path().join("environ")),
            ) else {
                continue;
            };
            if cmdline.split(|&b| b == 0).any(|arg| arg == out_arg)
                && environ
                    .split(|&b| b == 0)
                    .any(|var| var == rank_var.as_bytes())
            {
                return pid;
            }
        }
        panic!("no rank {rank} process writes to {}", out.display());
    }

    fn assert_graceful_launcher_exit(status: ExitStatus) {
        assert_eq!(
            status.code(),
            Some(5),
            "the launcher must report every rank's exit 5: {status}"
        );
    }

    fn assert_signal_to_a_rank_stops_the_statistics_step(rank: u32, sig: &str) {
        let case = case_with_config(STATISTICS_STEP_CONFIG);
        let out = TempDir::new().unwrap();
        let deadline = Instant::now() + TIMEOUT;
        let (mut child, _stdout, _stderr) = spawn_run(Some(&mpiexec()), case.path(), out.path());

        wait_for_the_statistics_step(&mut child, out.path(), deadline);
        signal_pids(&[rank_pid(out.path(), rank)], sig);
        let status = wait_until(&mut child, deadline);

        assert_graceful_launcher_exit(status);
        assert_stopped_statistics_step_outputs(out.path());
    }

    #[test]
    fn mpi_sigterm_to_rank_one_during_the_statistics_step_exits_5_on_both_ranks() {
        assert_signal_to_a_rank_stops_the_statistics_step(1, "TERM");
    }

    #[test]
    fn mpi_sigint_to_rank_zero_during_the_statistics_step_exits_5_on_both_ranks() {
        assert_signal_to_a_rank_stops_the_statistics_step(0, "INT");
    }

    #[test]
    fn mpi_sigterm_to_one_rank_stops_both_ranks_at_the_same_iteration() {
        let case = case_with_config(STOP_CONFIG);
        let out = output_with_a_stale_simulation_partition();
        let deadline = Instant::now() + TIMEOUT;
        let (mut child, stdout, stderr) = spawn_run(Some(&mpiexec()), case.path(), out.path());

        wait_for_line(&mut child, &stdout, is_progress_line, deadline);
        signal_pids(&[rank_pid(out.path(), 1)], "TERM");
        let status = wait_until(&mut child, deadline);
        let output: Vec<String> = remaining_lines(&stdout, deadline)
            .into_iter()
            .chain(remaining_lines(&stderr, deadline))
            .collect();

        assert_graceful_launcher_exit(status);
        assert!(
            !output.iter().any(|line| line.contains("MPI_Abort")),
            "{output:#?}"
        );
        assert_signal_stop_outputs(out.path());
    }

    #[test]
    fn mpi_repeated_sigint_to_one_rank_stays_graceful() {
        let case = case_with_config(SLOW_ITERATION_CONFIG);
        let out = output_with_a_stale_simulation_partition();
        let deadline = Instant::now() + TIMEOUT;
        let (mut child, stdout, _stderr) = spawn_run(Some(&mpiexec()), case.path(), out.path());

        wait_for_line(&mut child, &stdout, is_progress_line, deadline);
        let rank_1 = rank_pid(out.path(), 1);
        signal_pids(&[rank_1], "INT");
        thread::sleep(Duration::from_millis(20));
        signal_pids(&[rank_1], "INT");
        let status = wait_until(&mut child, deadline);

        assert_graceful_launcher_exit(status);
        assert_signal_stop_outputs(out.path());
    }

    #[test]
    fn mpi_sigterm_during_the_final_write_keeps_every_artifact() {
        let case = case_with_config(STOP_CONFIG);
        let out = output_with_a_stale_simulation_partition();
        let deadline = Instant::now() + TIMEOUT;
        let (mut child, stdout, _stderr) = spawn_run(Some(&mpiexec()), case.path(), out.path());

        wait_for_line(&mut child, &stdout, is_progress_line, deadline);
        let ranks = [rank_pid(out.path(), 0), rank_pid(out.path(), 1)];
        signal_pids(&ranks[1..], "TERM");
        wait_for_line(
            &mut child,
            &stdout,
            |line| line == T::WRITING_TRAINING_OUTPUTS,
            deadline,
        );
        signal_pids(&ranks, "TERM");
        let status = wait_until(&mut child, deadline);

        assert_graceful_launcher_exit(status);
        assert_signal_stop_outputs(out.path());
        assert!(out.path().join("training/_SUCCESS").is_file());
    }

    #[test]
    fn mpi_training_write_failure_gives_every_rank_its_exit_code() {
        let case = case_with_config(THREE_ITERATION_CONFIG);
        let out = TempDir::new().unwrap();
        fs::create_dir_all(out.path().join("training/metadata.json.tmp")).unwrap();
        let deadline = Instant::now() + TIMEOUT;
        let (mut child, _stdout, stderr) = spawn_run(Some(&mpiexec()), case.path(), out.path());

        let status = wait_until(&mut child, deadline);
        let stderr = remaining_lines(&stderr, deadline);

        assert_eq!(status.code(), Some(2), "{status}\n{stderr:#?}");
        assert_every_rank_left_without_abort(&stderr, T::PEER_FAILURE_MESSAGE, "training write");
        assert!(!out.path().join("training/_SUCCESS").exists());
        assert!(!out.path().join("simulation/_SUCCESS").exists());
    }

    #[test]
    fn mpi_forward_export_write_failure_gives_every_rank_its_exit_code() {
        let case = case_with_config(FORWARD_EXPORT_CONFIG);
        // A launcher that drops stderr does so in about one launch in ten.
        for launch in 1..=3 {
            let out = TempDir::new().unwrap();
            write_file(
                out.path(),
                "training/forward_passes/paths/iteration=0002",
                "not a directory",
            );
            let deadline = Instant::now() + TIMEOUT;
            let (mut child, _stdout, stderr) = spawn_run(Some(&mpiexec()), case.path(), out.path());

            let status = wait_until(&mut child, deadline);
            let stderr = remaining_lines(&stderr, deadline);

            assert_eq!(
                status.code(),
                Some(2),
                "launch {launch}: {status}\n{stderr:#?}"
            );
            assert_every_rank_left_without_abort(
                &stderr,
                &T.forward_pass_export_write_prefix(2),
                &format!("launch {launch}"),
            );
            assert!(
                out.path().join("training/_SUCCESS").exists(),
                "launch {launch}: a failed training writes its success marker"
            );
            assert!(
                !stderr.iter().any(
                    |line| line.contains("PeerFailed") || line.contains("reconcile_error_flag")
                ),
                "launch {launch}: {stderr:#?}"
            );
        }
    }

    #[test]
    fn mpi_skipped_simulation_write_failure_gives_every_rank_its_exit_code() {
        let case = case_with_config(STOP_CONFIG);
        let out = TempDir::new().unwrap();
        fs::create_dir_all(out.path().join("simulation/metadata.json.tmp")).unwrap();
        let deadline = Instant::now() + TIMEOUT;
        let (mut child, stdout, stderr) = spawn_run(Some(&mpiexec()), case.path(), out.path());

        wait_for_line(&mut child, &stdout, is_progress_line, deadline);
        signal_pids(&[rank_pid(out.path(), 1)], "TERM");
        let status = wait_until(&mut child, deadline);
        let stderr = remaining_lines(&stderr, deadline);

        assert_eq!(status.code(), Some(2), "{status}\n{stderr:#?}");
        assert_every_rank_left_without_abort(
            &stderr,
            T::PEER_FAILURE_MESSAGE,
            "skipped simulation write",
        );
        assert!(out.path().join("training/_SUCCESS").is_file());
        assert!(!out.path().join("simulation/_SUCCESS").exists());
    }
}
