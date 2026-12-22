"""The statistics step of `novomodelo.run.run`.

`run()` writes the statistics tree of each phase it ran, and raises no warning for the
step. `Study.train()` writes the forward-pass tree and `Study.simulate()` the simulation
tree, under the same conditions.

Run with (from the repo root, after `maturin develop`):
    pytest crates/novomodelo-python/tests/test_run_statistics.py
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import shutil
import warnings
from typing import Any

import pytest

from _json_edit import edit_json

_REPO_ROOT = pathlib.Path(__file__).parents[3]
_TOY_CASE = _REPO_ROOT / "examples" / "1dtoy"

_WARNING_PREFIXES = ("statistics ", "no scenario ", "no forward pass ")
_FORWARD_PASSES = pathlib.Path("training/forward_passes")
_CTRL_C_SENTENCE = (
    "A Ctrl-C during the statistics step stops it at the next tile boundary: the "
    "tree being written gets no `_SUCCESS` marker, and the call raises "
    "`KeyboardInterrupt`."
)


def _case(
    root: pathlib.Path,
    *,
    forward_export: bool = True,
    checkpointing: bool = False,
) -> pathlib.Path:
    case = root / "case"
    shutil.copytree(_TOY_CASE, case, ignore=shutil.ignore_patterns("output"))

    def edit(config: dict[str, Any]) -> None:
        config["training"]["selection"]["forward_passes"] = 2
        config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]
        config["simulation"]["selection"]["num_scenarios"] = 8
        config["exports"] = (
            {
                "forward_passes": {
                    "iterations": {"method": "every", "interval_iterations": 1}
                }
            }
            if forward_export
            else {}
        )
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


def _step_user_warnings(
    recorded: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [
        w
        for w in recorded
        if issubclass(w.category, UserWarning)
        and str(w.message).startswith(_WARNING_PREFIXES)
    ]


def _statistics_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "novomodelo"
        and record.levelno == logging.INFO
        and record.getMessage().startswith(("Writing ", "Statistics written to"))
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
    case = _case(root)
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


@pytest.mark.parametrize("forward_export", [True, False])
def test_run_writes_the_trees_of_the_phases_it_ran(
    tmp_path: pathlib.Path, forward_export: bool
) -> None:
    out = tmp_path / "out"
    _, error = _run_recording(_case(tmp_path, forward_export=forward_export), out)

    assert error is None
    trees = [out / "simulation" / "statistics"]
    if forward_export:
        trees.append(out / _FORWARD_PASSES / "statistics")
    else:
        assert not (out / _FORWARD_PASSES).exists()
    for tree in trees:
        assert (tree / "_SUCCESS").is_file(), tree
        assert (tree / "metadata.json").is_file(), tree


def test_run_raises_no_statistics_warning(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "out"

    recorded, error = _run_recording(_case(tmp_path), out)

    assert error is None
    assert _step_user_warnings(recorded) == []
    assert _absent_family_count(out / "simulation" / "statistics" / "metadata.json") > 0


def test_a_statistics_failure_raises_internal_error_and_keeps_the_simulation_tree(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    from novomodelo.errors import InternalError

    case = _case(tmp_path, checkpointing=True)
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
    (iteration / "statistics" / "_SUCCESS").unlink()
    _resume(case)

    with caplog.at_level(logging.INFO, logger="novomodelo"):
        recorded, error = _run_recording(case, out)

    assert isinstance(error, InternalError), error
    assert (
        "forward pass 1 of iteration 1 lacks a costs output file "
        "that other forward passes have"
    ) in str(error)
    assert (out / "simulation" / "_SUCCESS").is_file()
    assert (out / "simulation" / "statistics" / "_SUCCESS").is_file()
    assert (out / "simulation" / "statistics" / "metadata.json").is_file()
    assert not (out / _FORWARD_PASSES / "statistics" / "_SUCCESS").exists()
    assert _step_user_warnings(recorded) == []
    lines = _statistics_lines(caplog)
    assert "Writing forward-pass statistics..." in lines
    assert not any(
        line.startswith("Statistics written to")
        and "training/forward_passes/statistics/" in line
        for line in lines
    )


def test_run_logs_the_timing_lines_of_each_statistics_tree(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    import novomodelo.run

    with caplog.at_level(logging.INFO, logger="novomodelo"):
        novomodelo.run.run(str(_case(tmp_path)), output_dir=str(tmp_path / "out"))

    lines = _statistics_lines(caplog)
    assert len(lines) == 4, lines
    assert lines[0] == "Writing simulation statistics..."
    assert lines[1].startswith("Statistics written to ")
    assert "simulation/statistics/ (" in lines[1]
    assert lines[2] == "Writing forward-pass statistics..."
    assert lines[3].startswith("Statistics written to ")
    assert "training/forward_passes/statistics/ (" in lines[3]
    assert re.search(r"\(\d+\.\ds\)$", lines[3])


def test_study_train_writes_the_forward_statistics_tree(
    tmp_path: pathlib.Path,
) -> None:
    import novomodelo

    out = tmp_path / "out"
    study = novomodelo.Study(str(_case(tmp_path)), output_dir=str(out))

    study.train()

    tree = out / _FORWARD_PASSES / "statistics"
    assert (tree / "_SUCCESS").is_file()
    assert (tree / "metadata.json").is_file()
    assert not (out / "simulation" / "statistics").exists()


def test_study_simulate_writes_the_simulation_statistics_tree(
    tmp_path: pathlib.Path,
) -> None:
    import novomodelo

    out = tmp_path / "out"
    other = tmp_path / "other"
    study = novomodelo.Study(str(_case(tmp_path)), output_dir=str(out))
    policy = study.train()

    study.simulate(policy)
    study.simulate(policy, output_dir=str(other))

    for root in (out, other):
        tree = root / "simulation" / "statistics"
        assert (tree / "_SUCCESS").is_file(), tree
        assert (tree / "metadata.json").is_file(), tree


def test_study_simulate_logs_the_timing_lines_of_its_tree(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    import novomodelo

    study = novomodelo.Study(str(_case(tmp_path)), output_dir=str(tmp_path / "out"))
    policy = study.train()
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="novomodelo"):
        study.simulate(policy)

    lines = _statistics_lines(caplog)
    assert len(lines) == 2, lines
    assert lines[0] == "Writing simulation statistics..."
    assert lines[1].startswith("Statistics written to ")
    assert "simulation/statistics/ (" in lines[1]


def test_study_train_without_the_forward_export_writes_no_forward_statistics(
    statistics_run: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    import novomodelo

    out = tmp_path / "out"
    shutil.copytree(statistics_run, out)
    assert (out / _FORWARD_PASSES / "statistics").is_dir()
    case = _case(tmp_path, forward_export=False)
    study = novomodelo.Study(str(case), output_dir=str(out))

    study.train()

    assert not (out / _FORWARD_PASSES).exists()


def test_study_docstrings_describe_the_statistics_step() -> None:
    import novomodelo

    train = " ".join((novomodelo.Study.train.__doc__ or "").split())
    simulate = " ".join((novomodelo.Study.simulate.__doc__ or "").split())

    assert (
        "When `exports.forward_passes` is set and the training completes, the call "
        "then writes `training/forward_passes/statistics/`, ending with its "
        "`_SUCCESS` marker; a failed step raises `CaseIoError`, "
        "`FileNotFoundError` or `InternalError` after the training artifacts are "
        "written."
    ) in train
    assert (
        "After the simulation, the call writes `simulation/statistics/` under the "
        "same directory, ending with its `_SUCCESS` marker; a failed step raises "
        "`CaseIoError`, `FileNotFoundError` or `InternalError` after the "
        "simulation artifacts are written."
    ) in simulate
    assert (
        "the boundary cut summary at `INFO`, and the start and elapsed lines of the "
        "forward statistics tree at `INFO`."
    ) in train
    assert (
        "The start and elapsed lines of the simulation statistics tree go to the "
        "`novomodelo` logger of the `logging` module at `INFO`."
    ) in simulate
    assert "WARNING" not in simulate
    for doc in (train, simulate):
        assert _CTRL_C_SENTENCE in doc


def test_a_training_run_without_the_forward_export_removes_the_earlier_export(
    tmp_path: pathlib.Path,
) -> None:
    import novomodelo.run

    out = tmp_path / "out"
    novomodelo.run.run(str(_case(tmp_path)), output_dir=str(out))
    assert (out / _FORWARD_PASSES).is_dir()

    rerun = tmp_path / "rerun"
    rerun.mkdir()
    novomodelo.run.run(str(_case(rerun, forward_export=False)), output_dir=str(out))

    assert not (out / _FORWARD_PASSES).exists()
    assert not (out / "training" / "dictionaries" / "forward_passes.csv").exists()


def test_run_docstring_describes_the_statistics_step() -> None:
    import novomodelo.run

    doc = " ".join((novomodelo.run.run.__doc__ or "").split())

    assert (
        "After the phases, the run writes `simulation/statistics/` when it simulated, "
        "and `training/forward_passes/statistics/` when it trained with "
        "`exports.forward_passes` set, each tree ending with its `_SUCCESS` marker."
    ) in doc
    assert not re.search(r"exports\.statistics", doc)
    assert (
        "The statistics step raises no warning: a family with no file in any scenario "
        "is listed in the tree's `metadata.json` `absent_families`."
    ) in doc
    assert "UserWarning" not in doc
    assert _CTRL_C_SENTENCE in doc
    assert (
        "the boundary cut summary at `INFO`, and the start and elapsed lines of "
        "each statistics tree at `INFO`."
    ) in doc
    assert "simulation write" not in doc
    assert "is handled once the step finishes" not in doc
    for name in ("CaseIoError", "FileNotFoundError", "InternalError"):
        assert name in doc
