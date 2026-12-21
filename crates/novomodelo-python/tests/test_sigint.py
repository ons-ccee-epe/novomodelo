"""Ctrl-C during Python training: a SIGINT stops training at an iteration
boundary, the partial outputs are written, and the call raises
`KeyboardInterrupt`, with or without an `on_iteration` callback. A SIGINT during
the statistics step stops it at the next tile boundary, with the same exception.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_sigint.py -v
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="os.kill with SIGINT terminates the process on Windows",
)

VALID_CASE = "examples/1dtoy"

_STOPPING_RULES: list[dict[str, Any]] = [
    {"type": "iteration_limit", "limit": 1_000_000},
    {"type": "time_limit", "seconds": 15.0},
]
_TRAINING: dict[str, Any] = {
    "selection": {"method": "sampled", "forward_passes": 1},
    "stopping_rules": _STOPPING_RULES,
    "scenario_source": {
        "seed": 42,
        "inflow": {"scheme": "in_sample"},
        "load": {"scheme": "in_sample"},
        "ncs": {"scheme": "in_sample"},
    },
}


def _send_sigint() -> None:
    os.kill(os.getpid(), signal.SIGINT)


def _interrupt_after_half_a_second(train: Callable[[], object]) -> None:
    timer = threading.Timer(0.5, _send_sigint)
    try:
        with pytest.raises(KeyboardInterrupt):
            timer.start()
            train()
    finally:
        timer.cancel()
        timer.join()


@contextlib.contextmanager
def _sigint_once_exists(path: pathlib.Path) -> Iterator[None]:
    cancel = threading.Event()

    def watch() -> None:
        while not cancel.wait(0.01):
            if path.exists():
                _send_sigint()
                return

    watcher = threading.Thread(target=watch)
    try:
        watcher.start()
        with pytest.raises(KeyboardInterrupt):
            yield
    finally:
        cancel.set()
        watcher.join()


def _assert_training_stopped_on_request(output_dir: pathlib.Path) -> None:
    metadata = json.loads((output_dir / "training" / "metadata.json").read_text())
    assert metadata["convergence"]["termination_reason"] == "graceful_shutdown", (
        metadata
    )
    assert (output_dir / "training" / "_SUCCESS").exists()


def _assert_simulation_skipped(output_dir: pathlib.Path) -> None:
    metadata = json.loads((output_dir / "simulation" / "metadata.json").read_text())
    assert metadata["status"] == "partial", metadata
    assert (output_dir / "simulation" / "_SUCCESS").exists()


def test_sigint_stops_run_without_a_callback(tmp_path: pathlib.Path) -> None:
    import novomodelo.run

    _interrupt_after_half_a_second(
        lambda: novomodelo.run.run(
            VALID_CASE,
            output_dir=str(tmp_path),
            config_overrides={"training": _TRAINING},
        )
    )

    _assert_training_stopped_on_request(tmp_path)
    _assert_simulation_skipped(tmp_path)


def test_sigint_sent_from_the_callback_stops_run(tmp_path: pathlib.Path) -> None:
    import novomodelo.run

    def on_iteration(event: dict[str, Any]) -> None:
        if int(event["iteration"]) == 3:
            _send_sigint()

    with pytest.raises(KeyboardInterrupt):
        novomodelo.run.run(
            VALID_CASE,
            output_dir=str(tmp_path),
            config_overrides={"training": _TRAINING},
            on_iteration=on_iteration,
        )

    _assert_training_stopped_on_request(tmp_path)
    _assert_simulation_skipped(tmp_path)


def test_sigint_stops_study_train(tmp_path: pathlib.Path) -> None:
    import novomodelo

    study = novomodelo.Study(
        VALID_CASE,
        output_dir=str(tmp_path),
        config_overrides={"training.stopping_rules": _STOPPING_RULES},
    )

    _interrupt_after_half_a_second(study.train)

    _assert_training_stopped_on_request(tmp_path)


_STATISTICS_TRAINING: dict[str, Any] = {
    **_TRAINING,
    "stopping_rules": [{"type": "iteration_limit", "limit": 2}],
}
_STATISTICS_SIMULATION: dict[str, Any] = {
    "enabled": True,
    "selection": {"method": "sampled", "num_scenarios": 200},
}


def _assert_statistics_step_stopped(output_dir: pathlib.Path) -> None:
    assert (output_dir / "simulation" / "_SUCCESS").exists()
    tree = output_dir / "simulation" / "statistics"
    assert tree.is_dir()
    assert not (tree / "_SUCCESS").exists()
    assert not (tree / "metadata.json").exists()


def test_sigint_during_the_statistics_step_stops_run(tmp_path: pathlib.Path) -> None:
    import novomodelo.run

    with _sigint_once_exists(tmp_path / "simulation" / "statistics"):
        novomodelo.run.run(
            VALID_CASE,
            output_dir=str(tmp_path),
            config_overrides={
                "training": _STATISTICS_TRAINING,
                "simulation": _STATISTICS_SIMULATION,
            },
        )

    _assert_statistics_step_stopped(tmp_path)


def test_sigint_during_the_statistics_step_stops_study_simulate(
    tmp_path: pathlib.Path,
) -> None:
    import novomodelo

    study = novomodelo.Study(
        VALID_CASE,
        output_dir=str(tmp_path),
        config_overrides={
            "training": _STATISTICS_TRAINING,
            "simulation": _STATISTICS_SIMULATION,
        },
    )
    policy = study.train()

    with _sigint_once_exists(tmp_path / "simulation" / "statistics"):
        study.simulate(policy)

    _assert_statistics_step_stopped(tmp_path)
