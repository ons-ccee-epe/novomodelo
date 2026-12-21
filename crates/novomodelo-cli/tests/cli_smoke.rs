//! Smoke tests for the `novomodelo` binary using `assert_cmd`.

#![allow(clippy::unwrap_used)]

use assert_cmd::prelude::*;
use predicates::prelude::*;
use std::process::Command;

mod common;

use common::golden::{
    Class, EMPTY_STREAMS, Rule, assert_golden, collapse_progress, compare, erase, erase_count,
    normalize,
};
use common::i18n::{Active as T, CommandText, ErrorText, SummaryText};

fn novomodelo() -> Command {
    // `cargo_bin!` honors custom build directories via CARGO_BIN_EXE_novomodelo, unlike
    // the deprecated `Command::cargo_bin`.
    Command::new(assert_cmd::cargo::cargo_bin!("novomodelo"))
}

#[test]
fn golden_help_statistics() {
    let output = novomodelo()
        .args(["--color", "never", "statistics", "--help"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert_golden(
        "e2e/help-statistics.stdout",
        &String::from_utf8(output.stdout).unwrap(),
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn help_exits_0_and_lists_subcommands() {
    novomodelo()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("init"))
        .stdout(predicate::str::contains("run"))
        .stdout(predicate::str::contains("validate"))
        .stdout(predicate::str::contains("schema"))
        .stdout(predicate::str::contains("version"));
}

#[test]
fn run_help_exits_0_and_lists_flags() {
    novomodelo()
        .args(["run", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--output"))
        .stdout(predicate::str::contains("--quiet"))
        .stdout(predicate::str::contains("--threads"))
        .stdout(predicate::str::contains("CASE_DIR"));
}

/// Exit 2 here is a clap validation error (the `.range(1..)` parser), not I/O —
/// the case path is never touched.
#[test]
fn run_threads_zero_exits_with_clap_error() {
    novomodelo()
        .args(["run", "--threads", "0", "/some/path"])
        .assert()
        .failure()
        .code(2);
}

/// A positive `--threads` passes clap; the failure is the missing path (I/O),
/// proving execution proceeded past argument parsing.
#[test]
fn run_threads_positive_is_accepted_by_clap() {
    novomodelo()
        .args(["run", "--threads", "2", "/nonexistent/path"])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            T.io_error("/nonexistent/path", T::CASE_DIR_DOES_NOT_EXIST),
        ));
}

#[test]
fn version_exits_0_and_contains_version_string() {
    let version = env!("CARGO_PKG_VERSION");
    novomodelo()
        .arg("version")
        .assert()
        .success()
        .stdout(predicate::str::contains(version))
        .stdout(predicate::str::contains(
            novomodelo_solver::active_solver_name(),
        ));
}

#[test]
fn version_exits_0_and_stdout_contains_novomodelo_prefix() {
    novomodelo()
        .arg("version")
        .assert()
        .success()
        .stdout(predicate::str::contains("novomodelo "));
}

#[test]
fn version_stdout_contains_active_solver() {
    let expected = format!(
        "{}{}",
        T::VERSION_SOLVER_LABEL,
        novomodelo_solver::active_solver_name()
    );
    novomodelo()
        .arg("version")
        .assert()
        .success()
        .stdout(predicate::str::contains(expected));
}

#[test]
fn version_stdout_lists_the_input_parquet_codecs() {
    let codecs = T.version_codecs(novomodelo_io::INPUT_PARQUET_CODECS.join(", "));
    novomodelo()
        .arg("version")
        .assert()
        .success()
        .stdout(predicate::str::contains(codecs));
}

#[test]
fn run_nonexistent_path_exits_2_with_io_error() {
    novomodelo()
        .args(["run", "/nonexistent/path"])
        .assert()
        .failure()
        .code(2)
        .stderr(predicate::str::contains(
            T.io_error("/nonexistent/path", T::CASE_DIR_DOES_NOT_EXIST),
        ));
}

#[test]
fn validate_nonexistent_path_exits_2() {
    novomodelo()
        .args(["validate", "/nonexistent/path"])
        .assert()
        .failure()
        .code(2);
}

#[test]
fn unknown_subcommand_exits_nonzero() {
    novomodelo().arg("unknown-subcommand").assert().failure();
}

#[test]
fn golden_version() {
    let output = common::novomodelo_scrubbed()
        .args(["--color", "never", "version"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    let rules = [
        Rule::Substitute {
            expected: env!("CARGO_PKG_VERSION").to_owned(),
            placeholder: "<VERSION>",
        },
        Rule::Substitute {
            expected: format!(
                "{} {}",
                novomodelo_solver::active_solver_name(),
                novomodelo_solver::active_solver_version()
            ),
            placeholder: "<SOLVER>",
        },
        Rule::Substitute {
            expected: format!(
                "{}{}",
                T::VERSION_COMM_LABEL,
                if cfg!(feature = "mpi") {
                    "mpi"
                } else {
                    "local"
                }
            ),
            placeholder: "<COMM>",
        },
        Rule::Substitute {
            expected: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            placeholder: "<ARCH>",
        },
        erase(T::VERSION_BUILD_LABEL, Class::Eol),
    ];
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_golden("e2e/version.stdout", &normalize(&stdout, &rules));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_golden("e2e/version.stderr", &stderr);
}

#[test]
fn golden_run_missing_case() {
    let output = common::novomodelo_scrubbed()
        .args([
            "--color",
            "never",
            "run",
            "/nonexistent/novomodelo-golden-case",
            "--threads",
            "1",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let rules = [
        Rule::Substitute {
            expected: env!("CARGO_PKG_VERSION").to_owned(),
            placeholder: "<VERSION>",
        },
        Rule::Substitute {
            expected: format!(
                "{} {}",
                novomodelo_solver::active_solver_name(),
                novomodelo_solver::active_solver_version()
            ),
            placeholder: "<SOLVER>",
        },
        erase(T::EXECUTION_HOST_LABEL, Class::Eol),
    ];
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_golden("e2e/run-missing-case.stdout", &normalize(&stdout, &rules));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_golden("e2e/run-missing-case.stderr", &stderr);
}

fn assert_stream_goldens<A: AsRef<std::ffi::OsStr>>(
    args: &[A],
    env: &[(&str, &str)],
    expected_exit: i32,
    name: &str,
) {
    let output = common::novomodelo_scrubbed()
        .args(args)
        .envs(env.iter().copied())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(expected_exit));
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_golden(&format!("e2e/{name}.stdout"), &stdout);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_golden(&format!("e2e/{name}.stderr"), &stderr);
}

macro_rules! stream_golden_tests {
    ($($name:ident: $args:expr, $env:expr => $exit:literal, $golden:literal;)+) => {
        $(
            #[test]
            fn $name() {
                assert_stream_goldens::<&str>(&$args, &$env, $exit, $golden);
            }
        )+
    };
}

stream_golden_tests! {
    golden_clap_threads_zero: ["--color", "never", "run", "--threads", "0", "/nonexistent/novomodelo-golden-case"], [] => 2, "clap-threads-zero";
    golden_clap_threads_not_a_number: ["--color", "never", "run", "--threads", "abc", "/nonexistent/novomodelo-golden-case"], [] => 2, "clap-threads-not-a-number";
    golden_clap_threads_empty: ["--color", "never", "run", "--threads", "", "/nonexistent/novomodelo-golden-case"], [] => 2, "clap-threads-empty";
    golden_clap_threads_too_large: ["--color", "never", "run", "--threads", "99999999999999999999", "/nonexistent/novomodelo-golden-case"], [] => 2, "clap-threads-too-large";
    golden_clap_threads_above_max: ["--color", "never", "run", "--threads", "4294967296", "/nonexistent/novomodelo-golden-case"], [] => 2, "clap-threads-above-max";
    golden_clap_threads_negative: ["--color", "never", "run", "--threads=-5", "/nonexistent/novomodelo-golden-case"], [] => 2, "clap-threads-negative";
    golden_clap_threads_too_small: ["--color", "never", "run", "--threads=-99999999999999999999", "/nonexistent/novomodelo-golden-case"], [] => 2, "clap-threads-too-small";
    golden_help: ["--color", "never", "--help"], [] => 0, "help";
    golden_help_init: ["--color", "never", "init", "--help"], [] => 0, "help-init";
    golden_help_run: ["--color", "never", "run", "--help"], [] => 0, "help-run";
    golden_help_validate: ["--color", "never", "validate", "--help"], [] => 0, "help-validate";
    golden_help_schema: ["--color", "never", "schema", "--help"], [] => 0, "help-schema";
    golden_help_schema_export: ["--color", "never", "schema", "export", "--help"], [] => 0, "help-schema-export";
    golden_help_version: ["--color", "never", "version", "--help"], [] => 0, "help-version";
    golden_help_short: ["--color", "never", "-h"], [] => 0, "help-short";
    golden_help_init_short: ["--color", "never", "init", "-h"], [] => 0, "help-init-short";
    golden_help_run_short: ["--color", "never", "run", "-h"], [] => 0, "help-run-short";
    golden_help_validate_short: ["--color", "never", "validate", "-h"], [] => 0, "help-validate-short";
    golden_help_schema_short: ["--color", "never", "schema", "-h"], [] => 0, "help-schema-short";
    golden_help_schema_export_short: ["--color", "never", "schema", "export", "-h"], [] => 0, "help-schema-export-short";
    golden_help_version_short: ["--color", "never", "version", "-h"], [] => 0, "help-version-short";
    golden_help_subcommand: ["--color", "never", "help"], [] => 0, "help-subcommand";
    golden_help_help: ["--color", "never", "help", "help"], [] => 0, "help-help";
    golden_help_no_args: [], [] => 2, "no-args";
    golden_help_color: ["--help"], [("CLICOLOR_FORCE", "1")] => 0, "help-color";
    golden_clap_threads_zero_color: ["run", "--threads", "0", "x"], [("CLICOLOR_FORCE", "1")] => 2, "clap-threads-zero-color";
    golden_clap_color_invalid: ["--color", "bogus", "validate", "x"], [] => 2, "clap-color-invalid";
    golden_clap_color_similar: ["--color", "alwys", "validate", "x"], [] => 2, "clap-color-similar";
    golden_clap_missing_value: ["run", "x", "--output"], [] => 2, "clap-missing-value";
    golden_clap_unknown_argument: ["run", "--bogus", "x"], [] => 2, "clap-unknown-argument";
    golden_clap_unknown_argument_similar: ["run", "--outpt", "d", "x"], [] => 2, "clap-unknown-argument-similar";
    golden_clap_unknown_argument_subcommand_tip: ["--comm-backend", "x", "run", "a"], [] => 2, "clap-unknown-argument-subcommand-tip";
    golden_clap_unexpected_positional: ["validate", "a", "b"], [] => 2, "clap-unexpected-positional";
    golden_clap_unknown_subcommand: ["bogus"], [] => 2, "clap-unknown-subcommand";
    golden_clap_unknown_subcommand_similar: ["valdate", "x"], [] => 2, "clap-unknown-subcommand-similar";
    golden_clap_missing_required: ["init"], [] => 2, "clap-missing-required";
    golden_clap_argument_conflict: ["init", "--list", "--template", "a"], [] => 2, "clap-argument-conflict";
    golden_clap_argument_repeated: ["--color", "never", "--color", "always", "version"], [] => 2, "clap-argument-repeated";
    golden_clap_unknown_argument_double_dash: ["--", "run", "x"], [] => 2, "clap-unknown-argument-double-dash";
    golden_clap_missing_subcommand: ["--color", "never"], [] => 2, "clap-missing-subcommand";
    golden_clap_missing_subcommand_schema: ["schema", "--color", "never"], [] => 2, "clap-missing-subcommand-schema";
    golden_clap_too_many_values: ["run", "--quiet=yes", "x"], [] => 2, "clap-too-many-values";
    golden_clap_argument_conflicts: ["init", "--list", "--template", "a", "x"], [] => 2, "clap-argument-conflicts";
}

#[cfg(unix)]
#[test]
fn golden_clap_invalid_utf8() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    assert_stream_goldens(
        &[
            OsStr::new("init"),
            OsStr::new("x"),
            OsStr::new("--template"),
            OsStr::from_bytes(b"\xff"),
        ],
        &[],
        2,
        "clap-invalid-utf8",
    );
}

#[test]
fn golden_harness_erase_classes() {
    assert_eq!(
        normalize(
            "Lower bound:  2.06161e7",
            &[erase("Lower bound:  ", Class::Sci)]
        ),
        "Lower bound:  #.#####e#"
    );
    assert_eq!(
        normalize("v: -1.5e-3,", &[erase("v: ", Class::Sci)]),
        "v: -#.#e-#,"
    );
    assert_eq!(
        normalize("Gap: 12.345%", &[erase("Gap: ", Class::Fixed)]),
        "Gap: #.###%"
    );
    assert_eq!(
        normalize(
            "gap: -97.18865%\ngap: 72.91002%\n",
            &[erase("gap: ", Class::Fixed)]
        ),
        "gap: #.#####%\ngap: #.#####%\n"
    );
    assert_eq!(
        normalize("LP solves: 5632/400", &[erase("LP solves: ", Class::Int)]),
        "LP solves: #/400"
    );
    assert_eq!(
        normalize(
            "Elapsed: 00:01:02 (done)",
            &[erase("Elapsed: ", Class::Hms)]
        ),
        "Elapsed: ##:##:## (done)"
    );
    assert_eq!(
        normalize(
            "  Host:      node-1.example\nnext",
            &[erase("  Host:      ", Class::Eol)]
        ),
        "  Host:      <ERASED>\nnext"
    );
    assert_eq!(
        normalize("n: 7\nn: 12\n", &[erase("n: ", Class::Int)]),
        "n: #\nn: #\n"
    );
    assert_eq!(
        normalize("x: 12, y", &[erase(String::from("x: "), Class::Int)]),
        "x: #, y"
    );
}

#[test]
fn golden_harness_erase_duration() {
    for shape in ["850ms", "1.2s", "1m 3s", "1h 2m"] {
        assert_eq!(
            normalize(&format!("in {shape}"), &[erase("in ", Class::Duration)]),
            "in <DURATION>",
            "{shape}"
        );
    }
    assert_eq!(
        normalize("in 1.2s (5 iterations", &[erase("in ", Class::Duration)]),
        "in <DURATION> (5 iterations"
    );
    assert_eq!(
        normalize("in 1.2s\x1b[0m (", &[erase("in ", Class::Duration)]),
        "in <DURATION>\x1b[0m ("
    );
}

#[test]
fn golden_harness_substitute_replaces_every_occurrence() {
    let rule = Rule::Substitute {
        expected: "/tmp/case-1".to_owned(),
        placeholder: "<TMP>",
    };
    assert_eq!(
        normalize("read /tmp/case-1/a, wrote /tmp/case-1/b", &[rule]),
        "read <TMP>/a, wrote <TMP>/b"
    );
}

#[test]
#[should_panic(expected = "is not followed by a Int token")]
fn golden_harness_erase_unparseable_panics() {
    normalize("x: abc", &[erase("x: ", Class::Int)]);
}

#[test]
#[should_panic(expected = "Substitute value")]
fn golden_harness_substitute_missing_panics() {
    let rule = Rule::Substitute {
        expected: "0.0.0".to_owned(),
        placeholder: "<VERSION>",
    };
    normalize("no version here", &[rule]);
}

#[test]
#[should_panic(expected = "occurs nowhere in the text")]
fn golden_harness_erase_absent_anchor_panics() {
    normalize("a: 1", &[erase("b: ", Class::Int)]);
}

#[test]
fn golden_harness_collapse_progress_folds_each_run() {
    let text =
        "Run   starting...\nRun   1/3 a\nRun   2/3 b\nRun   3/3 c\nRun   done\nRun   1/1 d\n";
    assert_eq!(
        normalize(text, &[collapse_progress("Run   ")]),
        "Run   starting...\nRun   <PROGRESS>\nRun   done\nRun   <PROGRESS>\n"
    );
}

#[test]
#[should_panic(expected = "starts no `<n>/<total>` line")]
fn golden_harness_collapse_progress_absent_panics() {
    normalize("Run   starting...\n", &[collapse_progress("Run   ")]);
}

#[test]
fn golden_harness_erase_count_masks_the_count_after_its_text() {
    assert_eq!(
        normalize(
            "Run (max 128 iterations)\n",
            &[erase_count("Run (max 7 iterations)", 7)]
        ),
        "Run (max # iterations)\n"
    );
}

#[test]
#[should_panic(expected = "does not print the count")]
fn golden_harness_erase_count_absent_count_panics() {
    erase_count("Run (max iterations)", 7);
}

#[test]
fn golden_harness_listed_empty_stream_passes_without_a_golden() {
    assert_golden("e2e/version.stderr", "");
}

#[test]
#[should_panic(expected = "listed in EMPTY_STREAMS but the output is not empty")]
fn golden_harness_listed_empty_stream_rejects_output() {
    assert_golden("e2e/version.stderr", "unexpected\n");
}

#[test]
#[should_panic(expected = "must be listed in EMPTY_STREAMS")]
fn golden_harness_unlisted_missing_stream_golden_fails() {
    assert_golden("e2e/golden-harness-unlisted.stderr", "");
}

#[test]
fn golden_harness_empty_streams_have_no_golden_file() {
    let goldens = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens");
    for rel in EMPTY_STREAMS {
        assert!(
            rel.ends_with(".stdout") || rel.ends_with(".stderr"),
            "{rel} in EMPTY_STREAMS is not a stream golden"
        );
        for dir in ["en", "pt-br", "neutral"] {
            assert!(
                !goldens.join(dir).join(rel).exists(),
                "{rel} is in EMPTY_STREAMS but goldens/{dir}/{rel} exists"
            );
        }
    }
}

#[test]
fn golden_harness_compare_reports_first_difference() {
    assert_eq!(compare("a\nb\nc\nd", "a\nb\nc\nd"), None);
    assert_eq!(
        compare("a\nb\nc\nd", "a\nb\nX\nY"),
        Some((3, Some("c"), Some("X")))
    );
    assert_eq!(compare("a\n", "a"), Some((2, Some(""), None)));
}
