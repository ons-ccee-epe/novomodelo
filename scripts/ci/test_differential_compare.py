"""Tests for differential_compare.py: the exit code of each fixture case, the facts
report and the self-test mode."""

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
}


def _compare_fixture(tmp_path: Path, case: str) -> tuple[int, str]:
    base, head = differential_compare.build_fixture_pair(tmp_path / "trees", case)
    out = tmp_path / "report"
    code = differential_compare.main(
        ["--base", str(base), "--head", str(head), "--out", str(out)]
    )
    return code, (out / "differential-report.md").read_text(encoding="utf-8")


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


def test_verify_mode_runs_every_fixture() -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    for case, code in _EXPECTED_EXIT_CODE.items():
        assert f"ok {case} (exit {code})" in lines, result.stdout
