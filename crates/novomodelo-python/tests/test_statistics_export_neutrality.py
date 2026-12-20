"""Turning on `exports.statistics` changes nothing else a run writes.

R42 says that without the key the output is that of today. This module holds the
reading a test can keep permanently: two runs of the same build and front end, one
without the key and one with it, are compared file by file under the shared
wall-clock masks, for the CLI and for the Python bindings. The key-on run may add
only `simulation/statistics/` and `training/forward_passes/statistics/`, and the
two dictionaries R58 changes on every run are compared by bytes like the rest.

The other reading, a run of the build before the feature, cannot be built from this
tree. `scripts/ci/run-differential.sh` compares the outputs of a base and a head
revision, and the owner dispatches `.github/workflows/differential.yml` for it.
"""

from __future__ import annotations

import json
import math
import pathlib
import shutil
from collections import Counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from _novomodelo_cli import run_cli
from _output_compare import (
    CLOCK_JSON_POINTERS,
    CLOCK_PARQUET_COLUMNS,
    drop_masked,
    json_mismatches,
    parquet_mismatches,
    relative_files,
)

_REPO_ROOT = pathlib.Path(__file__).parents[3]
_CASE = _REPO_ROOT / "examples" / "1dtoy"
_FORWARD_PASSES = {"iterations": {"method": "list", "values": [1, 2]}}
_STATISTICS = {"simulation": True, "forward_passes": True}
_SIDES = ("key-off", "key-on")
_STATISTICS_TREES = ("simulation/statistics/", "training/forward_passes/statistics/")
_DICTIONARIES = (
    "training/dictionaries/variables.csv",
    "training/dictionaries/forward_passes.csv",
)
# The checkpoint manifest embeds `created_at`.
_POLICY_MANIFEST = "policy/manifest.bin"

_Outputs = tuple[pathlib.Path, pathlib.Path]


def _run_deck(
    factory: pytest.TempPathFactory,
    front_end: str,
    name: str,
    binary: pathlib.Path,
    statistics: bool,
) -> pathlib.Path:
    case = factory.mktemp(f"{front_end}_{name}_case")
    shutil.copytree(_CASE, case, dirs_exist_ok=True)
    config_path = case / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
    config["exports"] = {"forward_passes": _FORWARD_PASSES}
    if statistics:
        config["exports"]["statistics"] = _STATISTICS
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    output_dir = factory.mktemp(f"{front_end}_{name}_out")
    if front_end == "cli":
        run_cli(case, output_dir, binary)
    else:
        import novomodelo.run

        novomodelo.run.run(str(case), output_dir=str(output_dir))
    return output_dir


@pytest.fixture(scope="module", params=["cli", "python"])
def neutrality_outputs(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    cli_binary: pathlib.Path,
) -> _Outputs:
    off_dir = _run_deck(tmp_path_factory, request.param, "off", cli_binary, False)
    on_dir = _run_deck(tmp_path_factory, request.param, "on", cli_binary, True)
    return off_dir, on_dir


def _key_off_mismatches(
    off_dir: pathlib.Path, on_dir: pathlib.Path
) -> tuple[list[str], Counter[str], set[str]]:
    mismatches: list[str] = []
    compared: Counter[str] = Counter()
    by_bytes: set[str] = set()
    for rel in sorted(relative_files(off_dir)):
        off_path, on_path = off_dir / rel, on_dir / rel
        if not on_path.is_file():
            mismatches.append(f"{rel}: missing in key-on")
        elif rel == _POLICY_MANIFEST:
            compared["exempt"] += 1
        elif rel.endswith(".json"):
            masked = CLOCK_JSON_POINTERS.get(rel, ())
            off_doc, on_doc = (
                drop_masked(json.loads(p.read_text(encoding="utf-8")), masked)
                for p in (off_path, on_path)
            )
            mismatches.extend(json_mismatches(off_doc, on_doc, rel, sides=_SIDES))
            compared["json"] += 1
        elif rel.endswith(".parquet"):
            off_table, on_table = (pq.read_table(p) for p in (off_path, on_path))
            mismatches.extend(
                f"{rel}: {line}"
                for line in parquet_mismatches(
                    off_table,
                    on_table,
                    masked=CLOCK_PARQUET_COLUMNS,
                    sides=_SIDES,
                    float_bits=True,
                )
            )
            compared["parquet"] += 1
        else:
            if off_path.read_bytes() != on_path.read_bytes():
                mismatches.append(f"{rel}: bytes differ")
            compared["bytes"] += 1
            by_bytes.add(rel)
    return mismatches, compared, by_bytes


def test_key_on_adds_only_the_statistics_trees(neutrality_outputs: _Outputs) -> None:
    off = relative_files(neutrality_outputs[0])
    on = relative_files(neutrality_outputs[1])
    assert off <= on, f"key-on run lacks key-off files: {sorted(off - on)}"
    added = on - off
    stray = sorted(rel for rel in added if not rel.startswith(_STATISTICS_TREES))
    assert not stray, f"key-on run added files outside the statistics trees: {stray}"
    for tree in _STATISTICS_TREES:
        assert f"{tree}_SUCCESS" in added, f"the key did not add {tree}_SUCCESS"


def test_key_off_files_are_unchanged_by_the_key(neutrality_outputs: _Outputs) -> None:
    mismatches, compared, by_bytes = _key_off_mismatches(*neutrality_outputs)
    print(f"compared files by kind: {dict(compared)}")
    assert not mismatches, "\n".join(mismatches)
    assert compared["json"] > 0
    assert compared["parquet"] > 0
    assert set(_DICTIONARIES) <= by_bytes


def _scale_one_value_column(root: pathlib.Path) -> tuple[str, str]:
    for rel in sorted(relative_files(root)):
        if not rel.startswith(("simulation/", "training/")) or not rel.endswith(
            ".parquet"
        ):
            continue
        table = pq.read_table(root / rel)
        for index, field in enumerate(table.schema):
            column = table.column(index)
            if (
                pa.types.is_float64(field.type)
                and field.name not in CLOCK_PARQUET_COLUMNS
                and any(v and math.isfinite(v) for v in column.to_pylist())
            ):
                scaled = table.set_column(
                    index, field, pc.call_function("multiply", [column, 2.0])
                )
                pq.write_table(scaled, root / rel)
                return rel, field.name
    pytest.fail("no non-clock float64 Parquet column with a nonzero value")


def test_comparison_detects_a_changed_key_off_file(
    neutrality_outputs: _Outputs, tmp_path: pathlib.Path
) -> None:
    off_dir, on_dir = neutrality_outputs
    changed_dir = tmp_path / "changed"
    shutil.copytree(off_dir, changed_dir)
    rel, column = _scale_one_value_column(changed_dir)
    mismatches, _, _ = _key_off_mismatches(changed_dir, on_dir)
    named = [line for line in mismatches if line.startswith(f"{rel}: ")]
    assert any(f"column '{column}'" in line for line in named), mismatches
