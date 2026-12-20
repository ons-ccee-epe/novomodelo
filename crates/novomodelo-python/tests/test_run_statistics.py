"""The statistics step of `novomodelo.run.run`.

`run()` writes `simulation/statistics/` and `training/forward_passes/statistics/`
when `exports.statistics` asks for them, and raises the warnings of the step as
`UserWarning`. `Study.train()` and `Study.simulate()` never write either tree.

Run with (from the repo root, after `maturin develop`):
    pytest crates/novomodelo-python/tests/test_run_statistics.py
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import warnings
from typing import Any

import pytest

from _json_edit import edit_json

_REPO_ROOT = pathlib.Path(__file__).parents[3]
_TOY_CASE = _REPO_ROOT / "examples" / "1dtoy"

_BOTH_TREES = {"simulation": True, "forward_passes": True}
_WARNING_PREFIXES = ("statistics ", "no scenario ", "no forward pass ")
_FORWARD_PASSES = pathlib.Path("training/forward_passes")
_EXCLUDED_PASS_WARNING = (
    "statistics of iteration 1 exclude forward pass 1, which lacks an output file "
    "that other forward passes have"
)


def _case(
    root: pathlib.Path,
    *,
    statistics: dict[str, bool] | None = None,
    checkpointing: bool = False,
) -> pathlib.Path:
    case = root / "case"
    shutil.copytree(_TOY_CASE, case, ignore=shutil.ignore_patterns("output"))

    def edit(config: dict[str, Any]) -> None:
        config["training"]["selection"]["forward_passes"] = 2
        config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]
        config["simulation"]["selection"]["num_scenarios"] = 8
        exports: dict[str, Any] = {
            "forward_passes": {
                "iterations": {"method": "every", "interval_iterations": 1}
            }
        }
        if statistics is not None:
            exports["statistics"] = statistics
        config["exports"] = exports
        if checkpointing:
            config["policy"] = {
                "checkpointing": {"enabled": True, "interval_iterations": 1}
            }

    edit_json(case / "config.json", edit)
    return case


def _resume(case: pathlib.Path) -> None:
    def edit(config: dict[str, Any]) -> None:
        config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
        config["policy"]["mode"] = "resume"

    edit_json(case / "config.json", edit)


def _run_recording(
    case: pathlib.Path, out: pathlib.Path
) -> tuple[list[warnings.WarningMessage], BaseException | None]:
    import novomodelo.run

    error: BaseException | None = None
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        try:
            novomodelo.run.run(str(case), output_dir=str(out))
        except (OSError, RuntimeError) as exc:
            error = exc
    return recorded, error


def _statistics_warnings(
    recorded: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [
        w
        for w in recorded
        if issubclass(w.category, UserWarning)
        and str(w.message).startswith(_WARNING_PREFIXES)
    ]


def _completed_at(metadata: pathlib.Path) -> str:
    return json.loads(metadata.read_text(encoding="utf-8"))["completed_at"]


def _absent_family_count(metadata: pathlib.Path) -> int:
    runs = json.loads(metadata.read_text(encoding="utf-8"))["runs"]
    return sum(len(run["absent_families"]) for run in runs)


@pytest.fixture(scope="module")
def statistics_run(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    import novomodelo.run

    root = tmp_path_factory.mktemp("statistics_run")
    case = _case(root, statistics=_BOTH_TREES)
    out = root / "out"
    novomodelo.run.run(str(case), output_dir=str(out))
    return out


def test_run_writes_both_statistics_trees_with_their_markers(
    statistics_run: pathlib.Path,
) -> None:
    out = statistics_run
    simulation = out / "simulation" / "statistics"
    forward = out / _FORWARD_PASSES / "statistics"
    for tree in (simulation, forward):
        assert (tree / "_SUCCESS").is_file(), tree
        assert (tree / "metadata.json").is_file(), tree
    assert (simulation / "scenario_summary.parquet").is_file()
    assert (forward / "summary" / "iteration=0002" / "data.parquet").is_file()
    for tree, source in (
        (simulation, out / "simulation" / "metadata.json"),
        (forward, out / "training" / "metadata.json"),
    ):
        written = json.loads((tree / "metadata.json").read_text(encoding="utf-8"))
        assert written["source_completed_at"] == _completed_at(source), tree


@pytest.mark.parametrize(
    "statistics", [None, {"simulation": False, "forward_passes": False}]
)
def test_run_without_the_statistics_key_writes_no_statistics_tree(
    tmp_path: pathlib.Path, statistics: dict[str, bool] | None
) -> None:
    out = tmp_path / "out"
    recorded, error = _run_recording(_case(tmp_path, statistics=statistics), out)

    assert error is None
    assert not (out / "simulation" / "statistics").exists()
    assert not (out / _FORWARD_PASSES / "statistics").exists()
    assert _statistics_warnings(recorded) == []


def test_run_raises_the_step_warnings_as_user_warnings(
    tmp_path: pathlib.Path,
) -> None:
    case = _case(tmp_path, statistics=_BOTH_TREES, checkpointing=True)
    out = tmp_path / "out"
    _, error = _run_recording(case, out)
    assert error is None
    (
        out
        / _FORWARD_PASSES
        / "hydros"
        / "iteration=0001"
        / "forward_pass=0001"
        / "data.parquet"
    ).unlink()
    _resume(case)

    recorded, error = _run_recording(case, out)

    assert error is None
    found = _statistics_warnings(recorded)
    messages = [str(w.message) for w in found]
    assert [
        m for m in messages if re.match(r"statistics of iteration \d+ exclude", m)
    ] == [_EXCLUDED_PASS_WARNING]
    assert (
        "no scenario has an output file in pumping_stations, so its statistics table "
        "is not written"
    ) in messages
    assert (
        "no forward pass of iteration 1 has an output file in pumping_stations, so its "
        "statistics table is not written"
    ) in messages
    absent = _absent_family_count(
        out / "simulation" / "statistics" / "metadata.json"
    ) + _absent_family_count(out / _FORWARD_PASSES / "statistics" / "metadata.json")
    assert len(found) == 1 + absent
    first_forward = min(
        i for i, m in enumerate(messages) if not m.startswith("no scenario ")
    )
    assert all(m.startswith("no scenario ") for m in messages[:first_forward])
    assert not any(m.startswith("no scenario ") for m in messages[first_forward:])
    assert {w.filename for w in found} == {__file__}


def test_a_statistics_failure_raises_internal_error_and_keeps_the_simulation_tree(
    tmp_path: pathlib.Path,
) -> None:
    from novomodelo.errors import InternalError

    case = _case(tmp_path, statistics=_BOTH_TREES, checkpointing=True)
    out = tmp_path / "out"
    _, error = _run_recording(case, out)
    assert error is None
    iteration = out / _FORWARD_PASSES
    (
        iteration / "hydros" / "iteration=0001" / "forward_pass=0000" / "data.parquet"
    ).unlink()
    (
        iteration / "costs" / "iteration=0001" / "forward_pass=0001" / "data.parquet"
    ).unlink()
    _resume(case)

    recorded, error = _run_recording(case, out)

    assert isinstance(error, InternalError), error
    assert "no scenario left to aggregate" in str(error)
    assert (out / "simulation" / "_SUCCESS").is_file()
    assert (out / "simulation" / "statistics" / "_SUCCESS").is_file()
    assert (out / "simulation" / "statistics" / "metadata.json").is_file()
    assert not (out / _FORWARD_PASSES / "statistics" / "_SUCCESS").exists()
    assert _statistics_warnings(recorded) == []


def test_study_methods_do_not_run_the_statistics_step(
    statistics_run: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    import novomodelo

    out = tmp_path / "out"
    shutil.copytree(statistics_run, out)
    case = _case(tmp_path, statistics=_BOTH_TREES)
    study = novomodelo.Study(str(case), output_dir=str(out))

    policy = study.train()
    assert not (out / _FORWARD_PASSES / "statistics").exists()
    study.simulate(policy)

    assert (out / "training" / "_SUCCESS").is_file()
    assert (out / "simulation" / "_SUCCESS").is_file()
    assert not (out / "simulation" / "statistics").exists()
    assert not (out / _FORWARD_PASSES / "statistics").exists()


def test_run_docstring_describes_the_statistics_step() -> None:
    import novomodelo.run

    doc = " ".join((novomodelo.run.run.__doc__ or "").split())

    assert (
        "Each warning of the statistics step is raised with `warnings.warn` as a "
        "`UserWarning` once the statistics trees are written."
    ) in doc
    assert (
        "A Ctrl-C that arrives while the statistics step runs is handled once the "
        "step finishes."
    ) in doc
    for name in ("CaseIoError", "FileNotFoundError", "InternalError"):
        assert name in doc
