"""Turning on `exports.forward_passes` changes nothing a key-off run writes.

Two CLI runs of the same deck, one with the key set, are compared file by file under
the shared wall-clock masks; the key-on run may add only the export files and the
`duals` block of `training/metadata.json`, which the key alone writes.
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
_SIDES = ("key-off", "key-on")
_EXPORT_DIR = "training/forward_passes/"
_EXPORT_DICTIONARY = "training/dictionaries/forward_passes.csv"
# The checkpoint manifest embeds `created_at`.
_POLICY_MANIFEST = "policy/manifest.bin"
_TRAINING_METADATA = "training/metadata.json"
_DUALS_BLOCK = "duals"


def _run_deck(
    factory: pytest.TempPathFactory,
    name: str,
    binary: pathlib.Path,
    exports: dict[str, object] | None,
) -> pathlib.Path:
    case = factory.mktemp(f"{name}_case")
    shutil.copytree(_CASE, case, dirs_exist_ok=True)
    config_path = case / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
    if exports is not None:
        config["exports"] = exports
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    output_dir = factory.mktemp(f"{name}_out")
    run_cli(case, output_dir, binary)
    return output_dir


@pytest.fixture(scope="module")
def neutrality_outputs(
    tmp_path_factory: pytest.TempPathFactory, cli_binary: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    off_dir = _run_deck(tmp_path_factory, "off", cli_binary, None)
    on_dir = _run_deck(
        tmp_path_factory,
        "on",
        cli_binary,
        {"forward_passes": _FORWARD_PASSES},
    )
    return off_dir, on_dir


def _key_off_mismatches(
    off_dir: pathlib.Path, on_dir: pathlib.Path
) -> tuple[list[str], Counter[str]]:
    mismatches: list[str] = []
    compared: Counter[str] = Counter()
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
            if rel == _TRAINING_METADATA:
                on_doc.pop(_DUALS_BLOCK, None)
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
    return mismatches, compared


def test_key_on_adds_only_export_files(
    neutrality_outputs: tuple[pathlib.Path, pathlib.Path],
) -> None:
    off = relative_files(neutrality_outputs[0])
    on = relative_files(neutrality_outputs[1])
    assert off <= on, f"key-on run lacks key-off files: {sorted(off - on)}"
    added = on - off
    assert added, "the key added no file"
    stray = sorted(
        rel
        for rel in added
        if not rel.startswith(_EXPORT_DIR) and rel != _EXPORT_DICTIONARY
    )
    assert not stray, f"key-on run added files outside the export tree: {stray}"


def test_key_off_files_are_unchanged_by_the_key(
    neutrality_outputs: tuple[pathlib.Path, pathlib.Path],
) -> None:
    off_dir, on_dir = neutrality_outputs
    mismatches, compared = _key_off_mismatches(off_dir, on_dir)
    print(f"compared files by kind: {dict(compared)}")
    assert not mismatches, "\n".join(mismatches)
    assert _TRAINING_METADATA in relative_files(off_dir)
    assert compared["json"] > 0
    assert compared["parquet"] > 0


def test_key_alone_writes_the_duals_block_of_the_metadata(
    neutrality_outputs: tuple[pathlib.Path, pathlib.Path],
) -> None:
    off_doc, on_doc = (
        json.loads((root / _TRAINING_METADATA).read_text(encoding="utf-8"))
        for root in neutrality_outputs
    )
    assert _DUALS_BLOCK not in off_doc
    assert _DUALS_BLOCK in on_doc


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
    neutrality_outputs: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    off_dir = neutrality_outputs[0]
    changed_dir = tmp_path / "changed"
    shutil.copytree(off_dir, changed_dir)
    rel, column = _scale_one_value_column(changed_dir)
    mismatches, _ = _key_off_mismatches(changed_dir, off_dir)
    named = [line for line in mismatches if line.startswith(f"{rel}: ")]
    assert any(f"column '{column}'" in line for line in named), mismatches
