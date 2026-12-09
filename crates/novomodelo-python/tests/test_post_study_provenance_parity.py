"""Python-parity guard for the `post_study` section of `model_provenance.json`.

Both the CLI (`crates/novomodelo-cli/src/commands/run/setup.rs`) and the Python
bindings (`crates/novomodelo-python/src/run.rs`) hand `build_provenance_report`
the section built by `build_post_study_provenance`. The parameter is an
`Option`, so a call site that passes `None` still compiles; this module is what
pins the value. It runs one `tmp_path` copy of each post-study deck shape
through the compiled `novomodelo` CLI and `novomodelo.run.run`, and asserts the
`post_study` sections of the two `training/model_provenance.json` files are
equal, with one non-vacuity fact per shape.

Deck shapes
-----------
- `dual_calendar_boundary`: calendars declared in `stages.json`.
- `travel_time_arc`: calendars declared in the deprecated
  `post_study_stages.json`.
- `travel_time_arc` without `post_study_stages.json`: no post-study input and a
  travel-time arc, so the water calendar is padded.
- `d01-thermal-dispatch`: neither; the section is absent from both files.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_post_study_provenance_parity.py -v
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from _post_study_decks import (
    STAGES_JSON_CASE,
    TRAVEL_TIME_ARC_CASE,
    copy_trimmed,
    run_both,
)

_REPO_ROOT = pathlib.Path(__file__).parents[3]
NO_POST_STUDY_CASE = _REPO_ROOT / "examples" / "deterministic" / "d01-thermal-dispatch"


def _provenance(output_dir: pathlib.Path) -> dict[str, Any]:
    path = output_dir / "training" / "model_provenance.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _run_both(
    case_dir: pathlib.Path, tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run ``case_dir`` on both surfaces; return both provenance files, parsed.

    Also asserts the Python run result's provenance dict carries the same
    `post_study` section as the file Python wrote.
    """
    out_cli, out_py, result = run_both(case_dir, tmp_path, cli_binary)
    cli, py = _provenance(out_cli), _provenance(out_py)
    provenance = result["provenance"]
    assert provenance is not None, f"{case_dir.name}: the run result has no provenance"
    returned = provenance.get("post_study")
    assert returned == py.get("post_study"), (
        f"{case_dir.name}: the run result's post_study differs from the file's:\n"
        f"result: {returned}\nfile:   {py.get('post_study')}"
    )
    return cli, py


def _shared_section(
    cli: dict[str, Any], py: dict[str, Any], deck: str
) -> dict[str, Any]:
    """Return the `post_study` section after asserting both surfaces wrote an equal one."""
    assert "post_study" in cli, f"{deck}: CLI model_provenance.json has no post_study"
    assert "post_study" in py, f"{deck}: Python model_provenance.json has no post_study"
    assert cli["post_study"] == py["post_study"], (
        f"{deck}: CLI and Python post_study diverge (Python-parity violation):\n"
        f"CLI: {cli['post_study']}\nPY:  {py['post_study']}"
    )
    return cli["post_study"]


def test_post_study_section_matches_on_declared_stages_json(
    tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> None:
    """Calendars declared in `stages.json` reach both surfaces unchanged."""
    case_dir = tmp_path / "case"
    copy_trimmed(STAGES_JSON_CASE, case_dir, drop_boundary=True)

    cli, py = _run_both(case_dir, tmp_path, cli_binary)

    section = _shared_section(cli, py, "dual_calendar_boundary")
    assert section["water"]["origin"] == "declared", (
        f"dual_calendar_boundary: water origin is {section['water']['origin']!r}"
    )


def test_post_study_section_matches_on_deprecated_post_study_file(
    tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> None:
    """Calendars declared in the deprecated `post_study_stages.json` reach both surfaces."""
    case_dir = tmp_path / "case"
    copy_trimmed(TRAVEL_TIME_ARC_CASE, case_dir)

    cli, py = _run_both(case_dir, tmp_path, cli_binary)

    section = _shared_section(cli, py, "travel_time_arc")
    assert section["water"]["origin"] == "declared", (
        f"travel_time_arc: water origin is {section['water']['origin']!r}"
    )


def test_post_study_section_matches_on_padded_water_calendar(
    tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> None:
    """A travel-time arc with no post-study input reports the padding on both surfaces."""
    case_dir = tmp_path / "case"
    copy_trimmed(TRAVEL_TIME_ARC_CASE, case_dir)
    (case_dir / "post_study_stages.json").unlink()

    cli, py = _run_both(case_dir, tmp_path, cli_binary)

    section = _shared_section(cli, py, "travel_time_arc without post_study_stages.json")
    assert section["water"]["padding"]["padded_stage_count"] == 2, (
        f"padded travel_time_arc: padding is {section['water']['padding']!r}"
    )


def test_post_study_section_absent_without_post_study_input_or_arc(
    tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> None:
    """A deck with no post-study input and no arc writes no `post_study` key."""
    case_dir = tmp_path / "case"
    copy_trimmed(NO_POST_STUDY_CASE, case_dir)

    cli, py = _run_both(case_dir, tmp_path, cli_binary)

    assert "post_study" not in cli, "d01-thermal-dispatch: CLI wrote a post_study key"
    assert "post_study" not in py, "d01-thermal-dispatch: Python wrote a post_study key"
