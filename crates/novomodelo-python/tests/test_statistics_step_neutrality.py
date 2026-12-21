"""The `Study` methods write the files `novomodelo.run.run` writes on the same case.

`run()` and `Study.train()` followed by `Study.simulate()` read one copy of a deck and
write the same relative paths, statistics trees included. Every file is equal under the
shared wall-clock masks, and rebuilding the statistics of the `run()` output with
`novomodelo.write_statistics` changes no file outside the two statistics trees.

The CLI file set is checked by `test_cli_python_file_set_parity.py`. The comparison with
the build before the feature is `scripts/ci/run-differential.sh`, which the owner
dispatches through `.github/workflows/differential.yml`.
"""

from __future__ import annotations

import json
import math
import pathlib
import shutil
from collections import Counter
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from _json_edit import edit_json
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
_EXPORTS = {"forward_passes": {"iterations": {"method": "list", "values": [1, 2]}}}
_SIDES = ("Study", "run")
_STATISTICS_TREES = (
    "simulation/statistics/",
    "training/forward_passes/statistics/",
)
_DICTIONARIES = (
    "training/dictionaries/variables.csv",
    "training/dictionaries/forward_passes.csv",
)
# The checkpoint manifest embeds `created_at`.
_POLICY_MANIFEST = "policy/manifest.bin"


@pytest.fixture(scope="module")
def statistics_step_outputs(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    import novomodelo
    import novomodelo.run

    case = tmp_path_factory.mktemp("case")
    shutil.copytree(_CASE, case, dirs_exist_ok=True)

    def edit(config: dict[str, Any]) -> None:
        config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 3}]
        config["exports"] = _EXPORTS

    edit_json(case / "config.json", edit)
    run_dir = tmp_path_factory.mktemp("run")
    study_dir = tmp_path_factory.mktemp("study")
    novomodelo.run.run(str(case), output_dir=str(run_dir))
    study = novomodelo.Study(str(case), output_dir=str(study_dir))
    study.simulate(study.train())
    return case, study_dir, run_dir


def _file_mismatches(
    left: pathlib.Path, right: pathlib.Path, sides: tuple[str, str]
) -> tuple[list[str], Counter[str], set[str]]:
    mismatches: list[str] = []
    compared: Counter[str] = Counter()
    by_bytes: set[str] = set()
    for rel in sorted(relative_files(left)):
        left_path, right_path = left / rel, right / rel
        if not right_path.is_file():
            mismatches.append(f"{rel}: missing in {sides[1]}")
        elif rel == _POLICY_MANIFEST:
            compared["exempt"] += 1
        elif rel.endswith(".json"):
            masked = CLOCK_JSON_POINTERS.get(rel, ())
            left_doc, right_doc = (
                drop_masked(json.loads(p.read_text(encoding="utf-8")), masked)
                for p in (left_path, right_path)
            )
            mismatches.extend(json_mismatches(left_doc, right_doc, rel, sides=sides))
            compared["json"] += 1
        elif rel.endswith(".parquet"):
            left_table, right_table = (
                pq.read_table(p) for p in (left_path, right_path)
            )
            mismatches.extend(
                f"{rel}: {line}"
                for line in parquet_mismatches(
                    left_table,
                    right_table,
                    masked=CLOCK_PARQUET_COLUMNS,
                    sides=sides,
                    float_bits=True,
                )
            )
            compared["parquet"] += 1
        else:
            if left_path.read_bytes() != right_path.read_bytes():
                mismatches.append(f"{rel}: bytes differ")
            compared["bytes"] += 1
            by_bytes.add(rel)
    return mismatches, compared, by_bytes


def test_study_writes_the_files_run_writes(
    statistics_step_outputs: tuple[pathlib.Path, pathlib.Path, pathlib.Path],
) -> None:
    _, study_dir, run_dir = statistics_step_outputs
    study_files, run_files = relative_files(study_dir), relative_files(run_dir)
    assert study_files == run_files, (
        f"only in Study: {sorted(study_files - run_files)}\n"
        f"only in run: {sorted(run_files - study_files)}"
    )
    for tree in _STATISTICS_TREES:
        assert f"{tree}_SUCCESS" in study_files
        assert f"{tree}_SUCCESS" in run_files


def test_study_and_run_files_are_equal_under_the_clock_masks(
    statistics_step_outputs: tuple[pathlib.Path, pathlib.Path, pathlib.Path],
) -> None:
    _, study_dir, run_dir = statistics_step_outputs
    mismatches, compared, by_bytes = _file_mismatches(study_dir, run_dir, _SIDES)
    print(f"compared files by kind: {dict(compared)}")
    assert not mismatches, "\n".join(mismatches)
    assert compared["json"] > 0
    assert compared["parquet"] > 0
    assert compared["exempt"] == 1
    assert set(_DICTIONARIES) <= by_bytes
    parquet_files = [
        rel for rel in relative_files(study_dir) if rel.endswith(".parquet")
    ]
    for tree in _STATISTICS_TREES:
        assert any(rel.startswith(tree) for rel in parquet_files), tree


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


def test_comparison_detects_a_changed_study_file(
    statistics_step_outputs: tuple[pathlib.Path, pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    _, study_dir, run_dir = statistics_step_outputs
    changed_dir = tmp_path / "changed"
    shutil.copytree(study_dir, changed_dir)
    rel, column = _scale_one_value_column(changed_dir)
    mismatches, _, _ = _file_mismatches(changed_dir, run_dir, _SIDES)
    named = [line for line in mismatches if line.startswith(f"{rel}: ")]
    assert any(f"column '{column}'" in line for line in named), mismatches


def test_rebuilding_the_statistics_changes_no_file_outside_the_trees(
    statistics_step_outputs: tuple[pathlib.Path, pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    import novomodelo

    case, _, run_dir = statistics_step_outputs
    rebuilt = tmp_path / "rebuilt"
    shutil.copytree(run_dir, rebuilt)
    outside = {
        rel: (rebuilt / rel).read_bytes()
        for rel in relative_files(rebuilt)
        if not rel.startswith(_STATISTICS_TREES)
    }
    for tree in _STATISTICS_TREES:
        shutil.rmtree(rebuilt / tree)

    novomodelo.write_statistics(str(case), str(rebuilt))

    assert relative_files(rebuilt) == relative_files(run_dir)
    changed = sorted(
        rel for rel, data in outside.items() if (rebuilt / rel).read_bytes() != data
    )
    assert not changed, f"files outside the statistics trees changed: {changed}"
