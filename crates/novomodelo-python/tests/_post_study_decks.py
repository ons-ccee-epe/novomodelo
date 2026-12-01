"""Shared post-study decks and runners for the CLI-vs-Python parity tests.

`copy_trimmed` copies a deck trimmed to one training iteration with no
simulation, `run_both` runs a deck through the compiled CLI and
`novomodelo.run.run`, and `build_self_boundary_case` builds a
`dual_calendar_boundary` copy whose boundary is its own policy.
"""

from __future__ import annotations

import json
import pathlib
import shutil
from typing import TYPE_CHECKING

from _novomodelo_cli import run_cli

if TYPE_CHECKING:
    from novomodelo._types import RunResult

_REPO_ROOT = pathlib.Path(__file__).parents[3]
_SDDP_TESTS = _REPO_ROOT / "crates" / "novomodelo-sddp" / "tests"

STAGES_JSON_CASE = _SDDP_TESTS / "unswept_fixtures" / "dual_calendar_boundary"
TRAVEL_TIME_ARC_CASE = _SDDP_TESTS / "fixtures" / "travel_time_arc"


def copy_trimmed(
    src: pathlib.Path, dest: pathlib.Path, *, drop_boundary: bool = False
) -> None:
    """Copy a deck to ``dest``, trimmed to one training iteration with no simulation.

    With ``drop_boundary`` the copy loses ``policy.boundary``, whose source
    policy ``dual_calendar_boundary`` does not commit.
    """
    shutil.copytree(src, dest, dirs_exist_ok=True)

    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 1}]
    config.setdefault("simulation", {})["enabled"] = False
    if drop_boundary:
        del config["policy"]["boundary"]
    (dest / "config.json").write_text(json.dumps(config), encoding="utf-8")


def run_both(
    case_dir: pathlib.Path, tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path, RunResult]:
    """Run ``case_dir`` through the CLI and Python.

    Returns the CLI output directory, the Python output directory and the
    Python run result.
    """
    import novomodelo.run

    out_cli = tmp_path / "cli_out"
    run_cli(case_dir, out_cli, cli_binary)

    out_py = tmp_path / "py_out"
    result = novomodelo.run.run(str(case_dir), output_dir=str(out_py))

    return out_cli, out_py, result


def build_self_boundary_case(tmp: pathlib.Path) -> pathlib.Path:
    """Return a trimmed `dual_calendar_boundary` copy whose boundary is its own policy.

    The source run drops `policy.boundary`, which would otherwise look for the
    uncommitted `source_policy`; its `policy/` becomes `source_policy` beside
    the returned case's `config.json`.
    """
    import novomodelo.run

    source_case = tmp / "source_case"
    copy_trimmed(STAGES_JSON_CASE, source_case, drop_boundary=True)
    source_output = tmp / "source_output"
    novomodelo.run.run(str(source_case), output_dir=str(source_output))

    target_case = tmp / "target_case"
    copy_trimmed(STAGES_JSON_CASE, target_case)
    shutil.copytree(source_output / "policy", target_case / "source_policy")
    return target_case
