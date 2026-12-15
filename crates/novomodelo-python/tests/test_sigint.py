"""Ctrl-C during Python training: a SIGINT stops training at an iteration
boundary, the partial outputs are written, and the call raises
`KeyboardInterrupt`, with or without an `on_iteration` callback.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_sigint.py -v
"""

from __future__ import annotations

import json
import os
import pathlib
import signal
import sys
import threading
from collections.abc import Callable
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
