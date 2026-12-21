"""`novomodelo.write_statistics`: rebuild the statistics trees of a run directory.

Run with (from the repo root, after `maturin develop`):
    pytest crates/novomodelo-python/tests/test_write_statistics.py
"""

from __future__ import annotations

import inspect
import logging
import pathlib
import shutil

import pytest
from test_run_statistics import _FORWARD_PASSES, _case

_STATISTICS_TREES = (
    pathlib.Path("simulation/statistics"),
    _FORWARD_PASSES / "statistics",
)
_DOCSTRING = (
    "Rebuild `simulation/statistics/` and `training/forward_passes/statistics/` of an "
    "existing run directory without solving. A tree is rebuilt when its source is "
    "complete (`simulation/_SUCCESS`; `training/_SUCCESS` with at least one committed "
    "forward-pass iteration) and skipped with a log line otherwise. Raises "
    "`CaseIoError` when the directory has neither source."
)


def _tree_bytes(out: pathlib.Path) -> dict[str, bytes]:
    return {
        path.relative_to(out).as_posix(): path.read_bytes()
        for tree in _STATISTICS_TREES
        for path in sorted((out / tree).rglob("*"))
        if path.is_file()
    }


def test_write_statistics_rebuilds_the_bytes_of_the_run(tmp_path: pathlib.Path) -> None:
    import novomodelo
    import novomodelo.run

    case = _case(tmp_path)
    out = tmp_path / "out"
    novomodelo.run.run(str(case), output_dir=str(out))
    written = _tree_bytes(out)
    assert {
        "simulation/statistics/_SUCCESS",
        "training/forward_passes/statistics/_SUCCESS",
    } <= written.keys()
    for tree in _STATISTICS_TREES:
        shutil.rmtree(out / tree)

    novomodelo.write_statistics(case, out)

    rebuilt = _tree_bytes(out)
    assert rebuilt.keys() == written.keys()
    assert [name for name, data in written.items() if rebuilt[name] != data] == []


def test_write_statistics_logs_a_skipped_source(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    import novomodelo
    import novomodelo.run

    case = _case(tmp_path, forward_export=False)
    out = tmp_path / "out"
    novomodelo.run.run(str(case), output_dir=str(out))
    shutil.rmtree(out / _STATISTICS_TREES[0])
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="novomodelo"):
        novomodelo.write_statistics(case, out)

    assert (out / _STATISTICS_TREES[0] / "_SUCCESS").is_file()
    skipped = [
        record.getMessage()
        for record in caplog.records
        if record.name == "novomodelo"
        and record.levelno == logging.INFO
        and record.getMessage().endswith("not found: skipped")
    ]
    assert skipped == ["training/forward_passes/ not found: skipped"]


def test_write_statistics_without_a_source_raises_case_io_error(
    tmp_path: pathlib.Path,
) -> None:
    import novomodelo
    from novomodelo.errors import CaseIoError

    with pytest.raises(CaseIoError) as raised:
        novomodelo.write_statistics(tmp_path, tmp_path)

    assert str(tmp_path) in str(raised.value)


def test_write_statistics_signature_and_docstring() -> None:
    import novomodelo

    parameters = inspect.signature(novomodelo.write_statistics).parameters

    assert parameters["threads"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["output_dir"].default is None
    assert _DOCSTRING in " ".join((novomodelo.write_statistics.__doc__ or "").split())
