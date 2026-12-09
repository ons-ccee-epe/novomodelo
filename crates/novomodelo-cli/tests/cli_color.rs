//! Integration tests for the `--color` global flag.

#![allow(clippy::unwrap_used)]

use assert_cmd::prelude::*;
use predicates::prelude::*;
use tempfile::TempDir;

mod common;
use common::golden::{Class, Rule, assert_golden, erase, normalize};

const CONFIG_JSON: &str = r#"{
    "training": {
        "selection": { "method": "sampled", "forward_passes": 1 },
        "stopping_rules": [
            { "type": "iteration_limit", "limit": 2 }
        ],
        "scenario_source": { "inflow": { "scheme": "in_sample" }, "seed": 42 }
    }
}"#;

const STAGES_JSON: &str = r#"{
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

const INITIAL_CONDITIONS_JSON: &str = r#"{ "storage": [], "filling_storage": [] }"#;
const BUSES_JSON: &str =
    r#"{ "buses": [{ "id": 1, "name": "BUS_1", "operational_start_date": "2024-01-01" }] }"#;
const LINES_JSON: &str = r#"{ "lines": [] }"#;
const HYDROS_JSON: &str = r#"{ "hydros": [] }"#;
const THERMALS_JSON: &str = r#"{ "thermals": [] }"#;

fn make_valid_case(dir: &TempDir) {
    let root = dir.path();
    common::write_file(root, "config.json", CONFIG_JSON);
    common::write_file(root, "penalties.json", common::PENALTIES_JSON);
    common::write_file(root, "stages.json", STAGES_JSON);
    common::write_file(root, "initial_conditions.json", INITIAL_CONDITIONS_JSON);
    common::write_file(root, "system/buses.json", BUSES_JSON);
    common::write_file(root, "system/lines.json", LINES_JSON);
    common::write_file(root, "system/hydros.json", HYDROS_JSON);
    common::write_file(root, "system/thermals.json", THERMALS_JSON);
}

#[test]
fn golden_run_color_always() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    let out = TempDir::new().unwrap();

    let output = common::novomodelo_scrubbed()
        .args([
            "run",
            "--color",
            "always",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
            "--threads",
            "1",
        ])
        .assert()
        .success()
        // `--color always` forces the escape on a piped (non-TTY) stdout.
        .stdout(predicate::str::contains("\x1b[38;5;172m"))
        .get_output()
        .clone();

    let rules = [
        Rule::Substitute {
            expected: env!("CARGO_PKG_VERSION").to_owned(),
            placeholder: "<VERSION>",
        },
        Rule::Substitute {
            expected: dir.path().to_str().unwrap().to_owned(),
            placeholder: "<CASE>",
        },
        Rule::Substitute {
            expected: out.path().to_str().unwrap().to_owned(),
            placeholder: "<OUT>",
        },
        Rule::Substitute {
            expected: format!(
                "{} {}",
                novomodelo_solver::active_solver_name(),
                novomodelo_solver::active_solver_version()
            ),
            placeholder: "<SOLVER>",
        },
        erase("  Host:      ", Class::Eol),
        erase("  Load:            ", Class::Duration),
        erase("  Stochastic fit:  ", Class::Duration),
        erase("  Production fit:  ", Class::Duration),
        erase("  Evaporation fit: ", Class::Duration),
        erase("  Broadcast:       ", Class::Duration),
        erase("  LB: ", Class::Sci),
        erase("  UB: ", Class::Sci),
        erase("  gap: ", Class::Fixed),
        erase("  fwd: ", Class::Int),
        erase(" / bwd: ", Class::Int),
        erase("  [", Class::Hms),
        erase(" < ", Class::Hms),
        erase("Training complete in ", Class::Duration),
        erase("  Lower bound:  ", Class::Sci),
        erase("  Upper bound:  ", Class::Sci),
        erase(" +/- ", Class::Sci),
        erase("  Gap:          ", Class::Fixed),
        erase("  Avg iter:     ", Class::Int),
        erase("  Time split:   Forward  ", Class::Eol),
        erase("                Backward ", Class::Eol),
        erase("                Serial   ", Class::Eol),
        erase("/ \x1b[2m(", Class::Fixed),
    ];
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_golden("e2e/run-color-always.stdout", &normalize(&stdout, &rules));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_golden("e2e/run-color-always.stderr", &stderr);
}

/// `--quiet` suppresses the `indicatif` progress bar, whose cursor-movement
/// sequences (`\x1b[1A`, `\x1b[2K`) are structural, not color-related, and would
/// otherwise survive `--color never` and defeat the no-ANSI assertion.
#[test]
fn color_never_flag_suppresses_ansi_in_banner() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    let out = TempDir::new().unwrap();

    common::novomodelo()
        .args([
            "run",
            "--color",
            "never",
            "--quiet",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\x1b[").not());
}

#[test]
fn color_always_global_flag_before_subcommand_is_accepted() {
    let dir = TempDir::new().unwrap();
    make_valid_case(&dir);
    let out = TempDir::new().unwrap();

    common::novomodelo()
        .args([
            "--color",
            "always",
            "run",
            dir.path().to_str().unwrap(),
            "--output",
            out.path().to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\x1b[38;5;172m"));
}
