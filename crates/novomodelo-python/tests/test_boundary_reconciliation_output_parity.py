"""Python-parity guard for `training/boundary_reconciliation.json`.

Both the CLI (`crates/novomodelo-cli/src/commands/run/policy.rs`) and the Python
bindings (`crates/novomodelo-python/src/run.rs`) write the file when a deck's
`policy.boundary` loads, and neither writes it otherwise. This module runs one
`tmp_path` self-boundary deck through the compiled `novomodelo` CLI and
`novomodelo.run.run` and asserts the two files are byte-identical with a
non-empty transit bucket mapping, then runs the same deck without its boundary
and asserts neither surface writes the file.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_boundary_reconciliation_output_parity.py -v
"""

from __future__ import annotations

import json
import pathlib

from _post_study_decks import (
    STAGES_JSON_CASE,
    build_self_boundary_case,
    copy_trimmed,
    run_both,
)

_RECONCILIATION = pathlib.Path("training") / "boundary_reconciliation.json"


def test_boundary_reconciliation_file_is_identical_on_both_paths(
    tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> None:
    """A self-boundary deck gets the same non-empty reconciliation file from both surfaces."""
    case_dir = build_self_boundary_case(tmp_path)

    out_cli, out_py, _ = run_both(case_dir, tmp_path, cli_binary)

    for out in (out_cli, out_py):
        assert (out / _RECONCILIATION).is_file(), f"{out} is missing {_RECONCILIATION}"
    cli_bytes = (out_cli / _RECONCILIATION).read_bytes()
    py_bytes = (out_py / _RECONCILIATION).read_bytes()
    cli_doc = json.loads(cli_bytes.decode("utf-8"))
    py_doc = json.loads(py_bytes.decode("utf-8"))
    assert cli_bytes == py_bytes, (
        f"{_RECONCILIATION} differs between CLI ({out_cli}) and Python ({out_py}) "
        f"(Python-parity violation):\nCLI: {cli_doc}\nPY:  {py_doc}"
    )
    assert cli_doc["boundary_date"] == "2024-07-01", (
        f"{out_cli / _RECONCILIATION}: boundary_date is {cli_doc['boundary_date']!r}"
    )
    assert cli_doc["report"]["transit_bucket_mapping"], (
        f"{out_cli / _RECONCILIATION}: transit_bucket_mapping is empty: {cli_doc}"
    )


def test_boundary_reconciliation_file_is_absent_on_both_paths_without_a_boundary(
    tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> None:
    """A deck with no `policy.boundary` writes no reconciliation file on either surface."""
    case_dir = tmp_path / "case"
    copy_trimmed(STAGES_JSON_CASE, case_dir, drop_boundary=True)

    out_cli, out_py, _ = run_both(case_dir, tmp_path, cli_binary)

    for out in (out_cli, out_py):
        assert not (out / _RECONCILIATION).exists(), (
            f"{out} wrote {_RECONCILIATION} for a deck with no boundary"
        )
