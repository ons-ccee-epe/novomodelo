"""CLI-vs-Python parity of the statistics trees.

The file-set parity test checks that both front ends write the same files for a
run with `exports.statistics`. This module runs the same case through the CLI and
through the bindings and compares the bytes of `simulation/statistics/` and
`training/forward_passes/statistics/`. Each `metadata.json` is compared field by
field except `source_completed_at`, which must equal the `completed_at` of that
run's own source phase.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from _novomodelo_cli import run_cli
from _output_compare import relative_files

_REPO_ROOT = pathlib.Path(__file__).parents[3]
TOY_CASE = _REPO_ROOT / "examples" / "1dtoy"

_TREES = {
    "simulation/statistics": "simulation/metadata.json",
    "training/forward_passes/statistics": "training/metadata.json",
}
_METADATA = "metadata.json"


@pytest.fixture(scope="module")
def statistics_case(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    case_dir = tmp_path_factory.mktemp("statistics_case")
    shutil.copytree(TOY_CASE, case_dir, dirs_exist_ok=True)
    config_path = case_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["training"]["selection"]["forward_passes"] = 2
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
    config["simulation"]["selection"]["num_scenarios"] = 8
    config["exports"] = {
        "forward_passes": {"iterations": {"method": "list", "values": [1, 2]}},
        "statistics": {"simulation": True, "forward_passes": True},
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return case_dir


@pytest.fixture(scope="module")
def cli_output(
    tmp_path_factory: pytest.TempPathFactory,
    statistics_case: pathlib.Path,
    cli_binary: pathlib.Path,
) -> pathlib.Path:
    output_dir = tmp_path_factory.mktemp("statistics_parity_cli_out")
    run_cli(statistics_case, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def python_output(
    tmp_path_factory: pytest.TempPathFactory, statistics_case: pathlib.Path
) -> pathlib.Path:
    import novomodelo.run

    output_dir = tmp_path_factory.mktemp("statistics_parity_python_out")
    novomodelo.run.run(str(statistics_case), output_dir=str(output_dir))
    return output_dir


def _statistics_files(root: pathlib.Path) -> set[str]:
    return {
        rel
        for rel in relative_files(root)
        if rel.startswith(tuple(f"{tree}/" for tree in _TREES))
    }


def _statistics_mismatches(cli_root: pathlib.Path, py_root: pathlib.Path) -> list[str]:
    cli_files = _statistics_files(cli_root)
    py_files = _statistics_files(py_root)
    mismatches = [f"{rel}: only in CLI" for rel in sorted(cli_files - py_files)]
    mismatches += [f"{rel}: only in Python" for rel in sorted(py_files - cli_files)]
    mismatches += [
        f"{rel}: bytes differ"
        for rel in sorted(cli_files & py_files)
        if not rel.endswith(f"/{_METADATA}")
        and (cli_root / rel).read_bytes() != (py_root / rel).read_bytes()
    ]
    return mismatches


def test_cli_and_python_write_the_same_statistics_bytes(
    cli_output: pathlib.Path, python_output: pathlib.Path
) -> None:
    mismatches = _statistics_mismatches(cli_output, python_output)
    assert not mismatches, "\n".join(mismatches)
    cli_files = _statistics_files(cli_output)
    for tree in _TREES:
        assert any(
            rel.startswith(f"{tree}/") and rel.endswith(".parquet") for rel in cli_files
        ), f"no Parquet file compared under {tree}"


def test_statistics_metadata_matches_except_the_source_completion_time(
    cli_output: pathlib.Path, python_output: pathlib.Path
) -> None:
    for tree, source in _TREES.items():
        documents = {}
        for side, root in (("CLI", cli_output), ("Python", python_output)):
            document = json.loads((root / tree / _METADATA).read_text())
            source_completed_at = json.loads((root / source).read_text())[
                "completed_at"
            ]
            assert document.pop("source_completed_at") == source_completed_at, (
                f"{side} {tree}: source_completed_at is not the {source} completed_at"
            )
            documents[side] = document
        assert documents["CLI"] == documents["Python"], tree


def test_comparison_detects_a_changed_statistics_table(
    cli_output: pathlib.Path, python_output: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    changed = tmp_path / "changed"
    shutil.copytree(python_output, changed)
    rel = "simulation/statistics/scenario_summary.parquet"
    table = pq.read_table(changed / rel)
    index = next(
        i for i, field in enumerate(table.schema) if pa.types.is_floating(field.type)
    )
    table = table.set_column(
        index,
        table.schema.field(index),
        pc.call_function("multiply", [table.column(index), 2.0]),
    )
    pq.write_table(table, changed / rel)
    assert _statistics_mismatches(cli_output, changed) == [f"{rel}: bytes differ"]
