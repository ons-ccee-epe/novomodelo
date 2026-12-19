"""CLI-vs-Python parity of the limit prices under `exports.duals` `all`.

The file-set parity test compares names on cases without `exports.duals`. This
module runs one deck with an anticipated thermal, with every dual family on and
the forward-pass export on, through the CLI and through the bindings, and
compares every table of `simulation/` and `training/forward_passes/` by name,
schema and value, nulls included.
"""

from __future__ import annotations

import pathlib
import shutil

import pyarrow.parquet as pq

from _json_edit import edit_json
from _novomodelo_cli import run_cli
from _output_compare import CLOCK_PARQUET_COLUMNS, parquet_mismatches, relative_files

_REPO_ROOT = pathlib.Path(__file__).parents[3]
ANTICIPATED_CASE = (
    _REPO_ROOT / "examples" / "deterministic" / "d37-anticipated-commissioning"
)

_TABLE_ROOTS = ("simulation/", "training/forward_passes/")


def _enable_all_duals(config: dict[str, object]) -> None:
    config["simulation"] = {"enabled": True}
    config["exports"] = {
        "duals": {"method": "all"},
        "forward_passes": {"iterations": {"method": "list", "values": [1, 2]}},
    }


def _tables(root: pathlib.Path) -> set[str]:
    return {
        name
        for name in relative_files(root)
        if name.endswith(".parquet") and name.startswith(_TABLE_ROOTS)
    }


def test_cli_and_python_write_the_same_price_tables_under_all(
    tmp_path: pathlib.Path, cli_binary: pathlib.Path
) -> None:
    import novomodelo.run

    case_dir = tmp_path / "case"
    shutil.copytree(ANTICIPATED_CASE, case_dir)
    edit_json(case_dir / "config.json", _enable_all_duals)

    cli_out = tmp_path / "cli"
    py_out = tmp_path / "python"
    run_cli(case_dir, cli_out, cli_binary)
    novomodelo.run.run(str(case_dir), output_dir=str(py_out))

    cli_tables = _tables(cli_out)
    py_tables = _tables(py_out)
    assert cli_tables == py_tables, (
        f"only in CLI: {sorted(cli_tables - py_tables)}; "
        f"only in Python: {sorted(py_tables - cli_tables)}"
    )
    assert any("/anticipated_in_transit/" in name for name in cli_tables)
    assert any("/thermals/" in name for name in cli_tables)
    assert any(name.startswith("training/forward_passes/") for name in cli_tables)

    mismatches = [
        f"{name}: {line}"
        for name in sorted(cli_tables)
        for line in parquet_mismatches(
            pq.ParquetFile(cli_out / name).read(),
            pq.ParquetFile(py_out / name).read(),
            CLOCK_PARQUET_COLUMNS,
        )
    ]
    assert not mismatches, "\n".join(mismatches)
