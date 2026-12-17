//! Integration tests for the `novomodelo init` subcommand.

#![allow(clippy::unwrap_used)]

use std::fs;

use assert_cmd::prelude::*;
use predicates::prelude::*;
use std::process::Command;
use tempfile::TempDir;

mod common;

use common::golden::{Rule, assert_golden, assert_neutral, normalize};
use common::i18n::{Active as T, ErrorText};

fn novomodelo() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("novomodelo"))
}

#[test]
fn test_init_list_shows_1dtoy() {
    novomodelo()
        .args(["init", "--list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("1dtoy"));
}

#[test]
fn test_init_1dtoy_creates_valid_case() {
    let dir = TempDir::new().unwrap();
    let dir_str = dir.path().to_str().unwrap();

    novomodelo()
        .args(["init", "--template", "1dtoy", dir_str])
        .assert()
        .success();

    novomodelo().args(["validate", dir_str]).assert().success();
}

#[test]
fn test_init_unknown_template_fails() {
    let dir = TempDir::new().unwrap();
    let dir_str = dir.path().to_str().unwrap();

    novomodelo()
        .args(["init", "--template", "bogus", dir_str])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            T.init_unknown_template("bogus", "1dtoy"),
        ));
}

#[test]
fn test_init_no_args_fails() {
    novomodelo().args(["init"]).assert().failure();
}

#[test]
fn test_init_existing_non_empty_dir_fails() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("dummy.txt"), "x").unwrap();

    novomodelo()
        .args(["init", "--template", "1dtoy", dir.path().to_str().unwrap()])
        .assert()
        .failure()
        .code(2)
        .stderr(predicate::str::contains("force"));
}

#[test]
fn test_init_force_overwrites() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("dummy.txt"), "x").unwrap();

    novomodelo()
        .args([
            "init",
            "--template",
            "1dtoy",
            dir.path().to_str().unwrap(),
            "--force",
        ])
        .assert()
        .success();
}

#[test]
fn golden_init_list() {
    let output = common::novomodelo_scrubbed()
        .args(["--color", "never", "init", "--list"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_golden("e2e/init-list.stdout", &stdout);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_golden("e2e/init-list.stderr", &stderr);
}

#[test]
fn golden_init_1dtoy() {
    let tmp = TempDir::new().unwrap();
    let case = tmp.path().join("case");
    let case_str = case.to_str().unwrap();
    let output = common::novomodelo_scrubbed()
        .args(["--color", "never", "init", "--template", "1dtoy", case_str])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_golden("e2e/init-1dtoy.stdout", &stdout);
    let rules = [
        Rule::Substitute {
            expected: case_str.to_owned(),
            placeholder: "<CASE>",
        },
        Rule::Substitute {
            expected: env!("CARGO_PKG_VERSION").to_owned(),
            placeholder: "<VERSION>",
        },
    ];
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_golden("e2e/init-1dtoy.stderr", &normalize(&stderr, &rules));

    let pinned_tag = [Rule::Substitute {
        expected: format!("refs/tags/v{}/", env!("CARGO_PKG_VERSION")),
        placeholder: "refs/tags/v<VERSION>/",
    }];
    for relative in common::snapshot_files(&case).into_keys() {
        if relative.extension().is_some_and(|ext| ext == "json") {
            let path = case.join(&relative);
            let masked = normalize(&fs::read_to_string(&path).unwrap(), &pinned_tag);
            fs::write(&path, masked).unwrap();
        }
    }
    assert_neutral("e2e/init-1dtoy.manifest", &common::file_manifest(&case));
}

#[test]
fn golden_fnv1a64_known_vectors() {
    assert_eq!(common::fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(common::fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
}
