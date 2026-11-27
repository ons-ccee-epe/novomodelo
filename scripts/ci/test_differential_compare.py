"""Tests for differential_compare.py: the exit code of each fixture case, the facts
report, the remap declaration and the self-test mode."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import differential_compare

_SCRIPT = Path(__file__).with_name("differential_compare.py")

_EXPECTED_EXIT_CODE: dict[str, int] = {
    "identical": 0,
    "fact_change": 1,
    "parity_change": 1,
    "unmasked_value": 1,
    "masked_fields": 0,
    "signed_zero": 1,
    "empty": 1,
    "declared_rename": 0,
    "undeclared_rename": 1,
}


def _compare(root: Path, base: Path, head: Path, remap: Path) -> tuple[int, str]:
    out = root / "report"
    code = differential_compare.main(
        [
            "--base",
            str(base),
            "--head",
            str(head),
            "--out",
            str(out),
            "--remap",
            str(remap),
        ]
    )
    return code, (out / "differential-report.md").read_text(encoding="utf-8")


def _compare_fixture(tmp_path: Path, case: str) -> tuple[int, str]:
    base, head, remap = differential_compare.build_fixture_pair(
        tmp_path / "trees", case
    )
    return _compare(tmp_path, base, head, remap)


def _write_lines(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


@pytest.mark.parametrize("case", list(_EXPECTED_EXIT_CODE))
def test_fixture_case_gives_the_expected_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    code, report = _compare_fixture(tmp_path, case)
    assert code == _EXPECTED_EXIT_CODE[case], report
    assert capsys.readouterr().out == report


def test_fact_change_report_names_only_the_changed_group(tmp_path: Path) -> None:
    _, report = _compare_fixture(tmp_path, "fact_change")
    fact_lines = [line for line in report.splitlines() if line.startswith("facts:")]
    assert fact_lines == ["facts: examples/1dtoy lp.objective"], report


def test_rename_report_lists_the_declaration_or_hints_at_it(tmp_path: Path) -> None:
    _, declared = _compare_fixture(tmp_path / "declared", "declared_rename")
    lines = declared.splitlines()
    remap_line = "remap: rename-group lp.objective lp.objective_v2"
    assert remap_line in lines, declared
    assert lines.index(remap_line) < lines.index("| layer | compared |"), declared
    assert not [line for line in lines if line.startswith("facts:")], declared

    _, undeclared = _compare_fixture(tmp_path / "undeclared", "undeclared_rename")
    one_sided = [
        line
        for line in undeclared.splitlines()
        if line.startswith("facts: examples/1dtoy ")
    ]
    assert [line.split(" (")[0] for line in one_sided] == [
        "facts: examples/1dtoy lp.objective",
        "facts: examples/1dtoy lp.objective_v2",
    ], undeclared
    for line in one_sided:
        assert line.endswith("rename-group in scripts/ci/differential-remap.txt)"), (
            undeclared
        )


def test_remap_syntax_error_exits_2_naming_the_file_and_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    invalid: dict[str, list[str]] = {
        "unknown line type": ["rename-file a.txt b.txt"],
        "rename-group with one group": ["rename-group lp.objective"],
        "rename-group with three groups": ["rename-group lp.a lp.b lp.c"],
        "overlay without a path": ["overlay"],
        "absolute overlay": ["overlay /etc/hosts"],
        "overlay leaving the root": ["overlay ../fora"],
        "overlay with an inner ..": ["overlay crates/../../fora.rs"],
        "repeated overlay": ["overlay crates/a.rs", "overlay crates/./a.rs"],
        "source renamed twice": ["rename-group lp.a lp.b", "rename-group lp.a lp.c"],
        "rename onto itself": ["rename-group lp.a lp.a"],
    }
    for index, (name, entries) in enumerate(invalid.items()):
        remap = _write_lines(
            tmp_path / f"remap-{index}.txt", ["# header", "", *entries]
        )
        with pytest.raises(SystemExit) as exit_info:
            differential_compare.main(["--remap", str(remap), "--list-overlays"])
        err = capsys.readouterr().err
        assert exit_info.value.code == 2, name
        assert f"{remap}:{2 + len(entries)}:" in err, (name, err)


def test_unused_remap_entry_is_reported_without_changing_the_exit_code(
    tmp_path: Path,
) -> None:
    unused = "rename-group lp.retired lp.renamed"
    overlay = "overlay crates/novomodelo-sddp/tests/common/mod.rs"
    for case in ("identical", "fact_change"):
        base, head, remap = differential_compare.build_fixture_pair(
            tmp_path / case / "trees", case
        )
        _write_lines(remap, [unused, overlay])
        code, report = _compare(tmp_path / case, base, head, remap)
        lines = report.splitlines()
        assert code == _EXPECTED_EXIT_CODE[case], report
        assert f"remap: unused {unused}" in lines, report
        assert f"remap: {unused}" not in lines, report
        assert f"remap: {overlay}" in lines, report


def test_remap_conflict_or_missing_file_exits_2_before_comparing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, head, remap = differential_compare.build_fixture_pair(
        tmp_path / "trees", "identical"
    )
    _write_lines(remap, ["# header", "rename-group lp.objective lp.dims"])
    with pytest.raises(SystemExit) as exit_info:
        differential_compare.main(
            ["--base", str(base), "--head", str(head), "--remap", str(remap)]
        )
    captured = capsys.readouterr()
    assert exit_info.value.code == 2, captured.err
    assert f"{remap}:2:" in captured.err, captured.err
    assert "examples/1dtoy" in captured.err, captured.err
    assert captured.out == ""

    missing = tmp_path / "missing.txt"
    with pytest.raises(SystemExit) as exit_info:
        differential_compare.main(["--remap", str(missing), "--list-overlays"])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2, err
    assert str(missing) in err, err


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_list_overlays_prints_the_declared_paths(tmp_path: Path) -> None:
    remap = _write_lines(
        tmp_path / "remap.txt",
        [
            "# header",
            "",
            "overlay crates/novomodelo-sddp/tests/common/mod.rs",
            "rename-group lp.objective lp.objective_v2",
            "overlay crates/novomodelo-sddp/tests/with space.rs",
        ],
    )
    result = _run_script("--remap", str(remap), "--list-overlays")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        "crates/novomodelo-sddp/tests/common/mod.rs",
        "crates/novomodelo-sddp/tests/with space.rs",
    ]

    versioned = _run_script("--list-overlays")
    assert versioned.returncode == 0, versioned.stdout + versioned.stderr


def test_verify_mode_runs_every_fixture() -> None:
    result = _run_script("--verify")
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    for case, code in _EXPECTED_EXIT_CODE.items():
        assert f"ok {case} (exit {code})" in lines, result.stdout
