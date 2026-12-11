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
    color_never: bool,
    args: &[A],
    env: &[(&str, &str)],
    expected_exit: i32,
    name: &str,
) {
    let mut command = common::novomodelo_scrubbed();
    if color_never {
        command.args(["--color", "never"]);
    }
    let output = command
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

#[test]
fn golden_clap_threads_zero() {
    assert_stream_goldens(
        true,
        &[
            "run",
            "--threads",
            "0",
            "/nonexistent/novomodelo-golden-case",
        ],
        &[],
        2,
        "clap-threads-zero",
    );
}

#[test]
fn golden_clap_threads_not_a_number() {
    assert_stream_goldens(
        true,
        &[
            "run",
            "--threads",
            "abc",
            "/nonexistent/novomodelo-golden-case",
        ],
        &[],
        2,
        "clap-threads-not-a-number",
    );
}

#[test]
fn golden_clap_threads_empty() {
    assert_stream_goldens(
        true,
        &[
            "run",
            "--threads",
            "",
            "/nonexistent/novomodelo-golden-case",
        ],
        &[],
        2,
        "clap-threads-empty",
    );
}

#[test]
fn golden_clap_threads_too_large() {
    assert_stream_goldens(
        true,
        &[
            "run",
            "--threads",
            "99999999999999999999",
            "/nonexistent/novomodelo-golden-case",
        ],
        &[],
        2,
        "clap-threads-too-large",
    );
}

#[test]
fn golden_clap_threads_above_max() {
    assert_stream_goldens(
        true,
        &[
            "run",
            "--threads",
            "4294967296",
            "/nonexistent/novomodelo-golden-case",
        ],
        &[],
        2,
        "clap-threads-above-max",
    );
}

#[test]
fn golden_clap_threads_negative() {
    assert_stream_goldens(
        true,
        &["run", "--threads=-5", "/nonexistent/novomodelo-golden-case"],
        &[],
        2,
        "clap-threads-negative",
    );
}

#[test]
fn golden_clap_threads_too_small() {
    assert_stream_goldens(
        true,
        &[
            "run",
            "--threads=-99999999999999999999",
            "/nonexistent/novomodelo-golden-case",
        ],
        &[],
        2,
        "clap-threads-too-small",
    );
}

fn assert_help_golden(args: &[&str], name: &str) {
    assert_stream_goldens(true, args, &[], 0, name);
}

#[test]
fn golden_help() {
    assert_help_golden(&["--help"], "help");
}

#[test]
fn golden_help_init() {
    assert_help_golden(&["init", "--help"], "help-init");
}

#[test]
fn golden_help_run() {
    assert_help_golden(&["run", "--help"], "help-run");
}

#[test]
fn golden_help_validate() {
    assert_help_golden(&["validate", "--help"], "help-validate");
}

#[test]
fn golden_help_schema() {
    assert_help_golden(&["schema", "--help"], "help-schema");
}

#[test]
fn golden_help_schema_export() {
    assert_help_golden(&["schema", "export", "--help"], "help-schema-export");
}

#[test]
fn golden_help_version() {
    assert_help_golden(&["version", "--help"], "help-version");
}

#[test]
fn golden_help_short() {
    assert_help_golden(&["-h"], "help-short");
}

#[test]
fn golden_help_init_short() {
    assert_help_golden(&["init", "-h"], "help-init-short");
}

#[test]
fn golden_help_run_short() {
    assert_help_golden(&["run", "-h"], "help-run-short");
}

#[test]
fn golden_help_validate_short() {
    assert_help_golden(&["validate", "-h"], "help-validate-short");
}

#[test]
fn golden_help_schema_short() {
    assert_help_golden(&["schema", "-h"], "help-schema-short");
}

#[test]
fn golden_help_schema_export_short() {
    assert_help_golden(&["schema", "export", "-h"], "help-schema-export-short");
}

#[test]
fn golden_help_version_short() {
    assert_help_golden(&["version", "-h"], "help-version-short");
}

#[test]
fn golden_help_subcommand() {
    assert_help_golden(&["help"], "help-subcommand");
}

#[test]
fn golden_help_help() {
    assert_help_golden(&["help", "help"], "help-help");
}

#[test]
fn golden_help_no_args() {
    assert_stream_goldens::<&str>(false, &[], &[], 2, "no-args");
}

#[test]
fn golden_help_color() {
    assert_stream_goldens(
        false,
        &["--help"],
        &[("CLICOLOR_FORCE", "1")],
        0,
        "help-color",
    );
}

#[test]
fn golden_clap_threads_zero_color() {
    assert_stream_goldens(
        false,
        &["run", "--threads", "0", "x"],
        &[("CLICOLOR_FORCE", "1")],
        2,
        "clap-threads-zero-color",
    );
}

#[test]
fn golden_clap_color_invalid() {
    assert_stream_goldens(
        false,
        &["--color", "bogus", "validate", "x"],
        &[],
        2,
        "clap-color-invalid",
    );
}

#[test]
fn golden_clap_color_similar() {
    assert_stream_goldens(
        false,
        &["--color", "alwys", "validate", "x"],
        &[],
        2,
        "clap-color-similar",
    );
}

#[test]
fn golden_clap_missing_value() {
    assert_stream_goldens(
        false,
        &["run", "x", "--output"],
        &[],
        2,
        "clap-missing-value",
    );
}

#[test]
fn golden_clap_unknown_argument() {
    assert_stream_goldens(
        false,
        &["run", "--bogus", "x"],
        &[],
        2,
        "clap-unknown-argument",
    );
}

#[test]
fn golden_clap_unknown_argument_similar() {
    assert_stream_goldens(
        false,
        &["run", "--outpt", "d", "x"],
        &[],
        2,
        "clap-unknown-argument-similar",
    );
}

#[test]
fn golden_clap_unknown_argument_subcommand_tip() {
    assert_stream_goldens(
        false,
        &["--comm-backend", "x", "run", "a"],
        &[],
        2,
        "clap-unknown-argument-subcommand-tip",
    );
}

#[test]
fn golden_clap_unexpected_positional() {
    assert_stream_goldens(
        false,
        &["validate", "a", "b"],
        &[],
        2,
        "clap-unexpected-positional",
    );
}

#[test]
fn golden_clap_unknown_subcommand() {
    assert_stream_goldens(false, &["bogus"], &[], 2, "clap-unknown-subcommand");
}

#[test]
fn golden_clap_unknown_subcommand_similar() {
    assert_stream_goldens(
        false,
        &["valdate", "x"],
        &[],
        2,
        "clap-unknown-subcommand-similar",
    );
}

#[test]
fn golden_clap_missing_required() {
    assert_stream_goldens(false, &["init"], &[], 2, "clap-missing-required");
}

#[test]
fn golden_clap_argument_conflict() {
    assert_stream_goldens(
        false,
        &["init", "--list", "--template", "a"],
        &[],
        2,
        "clap-argument-conflict",
    );
}

#[test]
fn golden_clap_argument_repeated() {
    assert_stream_goldens(
        false,
        &["--color", "never", "--color", "always", "version"],
        &[],
        2,
        "clap-argument-repeated",
    );
}

#[test]
fn golden_clap_unknown_argument_double_dash() {
    assert_stream_goldens(
        false,
        &["--", "run", "x"],
        &[],
        2,
        "clap-unknown-argument-double-dash",
    );
}

#[test]
fn golden_clap_missing_subcommand() {
    assert_stream_goldens(
        false,
        &["--color", "never"],
        &[],
        2,
        "clap-missing-subcommand",
    );
}

#[test]
fn golden_clap_missing_subcommand_schema() {
    assert_stream_goldens(
        false,
        &["schema", "--color", "never"],
        &[],
        2,
        "clap-missing-subcommand-schema",
    );
}

#[test]
fn golden_clap_too_many_values() {
    assert_stream_goldens(
        false,
        &["run", "--quiet=yes", "x"],
        &[],
        2,
        "clap-too-many-values",
    );
}

#[test]
fn golden_clap_argument_conflicts() {
    assert_stream_goldens(
        false,
        &["init", "--list", "--template", "a", "x"],
        &[],
        2,
        "clap-argument-conflicts",
    );
}

#[cfg(unix)]
#[test]
fn golden_clap_invalid_utf8() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    assert_stream_goldens(
        false,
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
