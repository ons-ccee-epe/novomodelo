"""Case copy and ``simulation/hydros`` readers shared by the CLI and Python parity tests."""

from __future__ import annotations

import json
import pathlib
import shutil

import pyarrow as pa
import pyarrow.parquet as pq


def make_case_with_simulation(src: pathlib.Path, dest: pathlib.Path) -> None:
    """Copy a deterministic case to ``dest`` and enable the simulation pass.

    Several deterministic cases ship with ``simulation.enabled = false`` (the
    parity harness trains only). The parity tests need the simulation write path
    exercised, so the copied ``config.json`` is overwritten with
    ``simulation.enabled = true``. Case-agnostic so any deterministic case
    (D02, d38, ...) can reuse it.
    """
    for item in src.iterdir():
        dst_item = dest / item.name
        if item.is_dir():
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)

    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    config.setdefault("simulation", {})["enabled"] = True
    (dest / "config.json").write_text(json.dumps(config), encoding="utf-8")


def collect_hydros_parquet(output_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return sorted parquet files under ``simulation/hydros/``."""
    hydros_dir = output_dir / "simulation" / "hydros"
    assert hydros_dir.is_dir(), (
        f"simulation/hydros/ must exist after run; checked {hydros_dir}"
    )
    parquets = sorted(hydros_dir.rglob("*.parquet"))
    assert len(parquets) > 0, f"no parquet files found under {hydros_dir}"
    return parquets


def read_hydros(output_dir: pathlib.Path) -> pa.Table:
    """Concatenate all hydros parquet partitions into a single Arrow table."""
    parquets = collect_hydros_parquet(output_dir)
    # ParquetFile (not read_table): scenario_id is both the Hive partition key and
    # an in-file column, so read_table's dataset path would try to merge them.
    tables = [pq.ParquetFile(p).read() for p in parquets]
    return pa.concat_tables(tables)


def read_hydros_sorted(output_dir: pathlib.Path) -> pa.Table:
    """Concatenate the hydros partitions and sort rows by their entity key."""
    table = read_hydros(output_dir)
    keys = ["stage_id", "block_id", "hydro_id"]
    if "scenario_id" in table.schema.names:
        keys.insert(0, "scenario_id")
    return table.sort_by([(key, "ascending") for key in keys])
