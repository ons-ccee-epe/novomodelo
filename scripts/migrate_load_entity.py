#!/usr/bin/env python3
"""Convert case directories from the per-bus load format to the per-load format.

For each deck given on the command line, in place:

- every bus that appears in `scenarios/load_seasonal_stats.parquet` or in
  `scenarios/external_load_scenarios.parquet` becomes a load with
  `id = bus_id`, the bus name from `system/buses.json` and `bus_id = bus_id`,
  written to `system/loads.json` sorted by `id`;
- a load whose `std_mw` is exactly `0.0` in every stage and that is absent
  from the external scenarios moves to `system/load_series.parquet`
  (`load_id`, `stage_id`, `value_mw`), where `value_mw` is the `mean_mw`
  float64 array taken row by row, never formatted or recomputed; every other
  load stays in `scenarios/load_seasonal_stats.parquet`, keyed by `load_id`;
- `scenarios/load_factors.json` becomes `system/load_block_factors.parquet`
  (`load_id`, `stage_id`, `block_id`, `factor`) and the JSON is deleted;
- the external scenarios rename `bus_id` to `load_id`, keeping column and
  row order.

Parquet output: int32 ids, float64 values, non-nullable columns, ZSTD, rows
sorted by `(load_id, stage_id[, block_id])`; the external file keeps its
source row order. `load_seasonal_stats.parquet` is deleted when every load
goes to the series, and `load_series.parquet` is not written when none does.

The whole deck is validated before anything is written. A deck with no load
data, or one already in the per-load format, is left untouched. This is a
repository maintenance tool for the committed decks and generators; user
decks are converted by the bridge, which applies the same rule.

Example:

    uv run --no-project --with pyarrow python scripts/migrate_load_entity.py \\
        examples/deterministic/d01-thermal-only

Exit codes: 0 every deck converted or left as is, 1 a deck failed validation
(nothing written to it; later decks are still processed), 2 bad arguments or
pyarrow missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import pyarrow as pa  # ty: ignore[unresolved-import]
    import pyarrow.parquet as pq  # ty: ignore[unresolved-import]
except ImportError as err:
    print(f"migrate_load_entity: cannot import {err.name}: {err}", file=sys.stderr)
    raise SystemExit(2) from err

BUSES = Path("system/buses.json")
LOADS = Path("system/loads.json")
SERIES = Path("system/load_series.parquet")
BLOCK_FACTORS = Path("system/load_block_factors.parquet")
STATS = Path("scenarios/load_seasonal_stats.parquet")
EXTERNAL = Path("scenarios/external_load_scenarios.parquet")
LOAD_FACTORS_JSON = Path("scenarios/load_factors.json")

BUSES_SCHEMA_FILE = "buses.schema.json"
LOADS_SCHEMA_FILE = "loads.schema.json"

INT = pa.int32()
FLOAT = pa.float64()


def _schema(*columns: tuple[str, pa.DataType]) -> pa.Schema:
    return pa.schema([pa.field(name, dtype, nullable=False) for name, dtype in columns])


OLD_STATS_SCHEMA = _schema(
    ("bus_id", INT), ("stage_id", INT), ("mean_mw", FLOAT), ("std_mw", FLOAT)
)
NEW_STATS_SCHEMA = _schema(
    ("load_id", INT), ("stage_id", INT), ("mean_mw", FLOAT), ("std_mw", FLOAT)
)
OLD_EXTERNAL_SCHEMA = _schema(
    ("stage_id", INT), ("scenario_id", INT), ("bus_id", INT), ("value_mw", FLOAT)
)
NEW_EXTERNAL_SCHEMA = _schema(
    ("stage_id", INT), ("scenario_id", INT), ("load_id", INT), ("value_mw", FLOAT)
)
SERIES_SCHEMA = _schema(("load_id", INT), ("stage_id", INT), ("value_mw", FLOAT))
BLOCK_FACTORS_SCHEMA = _schema(
    ("load_id", INT), ("stage_id", INT), ("block_id", INT), ("factor", FLOAT)
)


class MigrationError(Exception):
    """The deck cannot be converted; nothing has been written to it."""


@dataclass(frozen=True)
class Migration:
    """A validated conversion of one deck, ready to be written."""

    loads_json: str
    stats: pa.Table | None
    series: pa.Table | None
    block_factors: pa.Table | None
    external: pa.Table | None
    deletions: tuple[Path, ...]


def _read_checked(path: Path, rel: Path, expected: pa.Schema) -> pa.Table:
    """Read `path` and check its columns, order, types and absence of nulls."""
    table = pq.read_table(path)
    names = table.schema.names
    if names != expected.names:
        raise MigrationError(f"{rel}: expected columns {expected.names}, found {names}")
    for field in expected:
        column = table.column(field.name)
        if column.type != field.type:
            raise MigrationError(
                f"{rel}: column {field.name} has type {column.type}, "
                f"expected {field.type}"
            )
        if column.null_count:
            raise MigrationError(f"{rel}: column {field.name} has null values")
    return table


def _array(table: pa.Table, name: str) -> pa.Array:
    return table.column(name).combine_chunks()


def _sorted(table: pa.Table, keys: tuple[str, ...]) -> pa.Table:
    columns: list[list[int]] = [table.column(key).to_pylist() for key in keys]
    rows: list[tuple[int, ...]] = list(zip(*columns, strict=True))
    order = sorted(range(table.num_rows), key=lambda row: rows[row])
    return table.take(pa.array(order, type=pa.int64()))


def _bus_names(deck: Path) -> tuple[dict[int, str], str | None]:
    """Return the bus names by id and the `$schema` URL prefix of `buses.json`."""
    path = deck / BUSES
    if not path.is_file():
        raise MigrationError(f"{BUSES}: file not found")
    document = json.loads(path.read_text(encoding="utf-8"))
    names: dict[int, str] = {}
    for bus in document.get("buses", []):
        bus_id = bus.get("id")
        name = bus.get("name")
        if not isinstance(bus_id, int) or not isinstance(name, str):
            raise MigrationError(f"{BUSES}: bus entry without an integer id and a name")
        names[bus_id] = name
    schema_url = document.get("$schema")
    prefix: str | None = None
    if isinstance(schema_url, str):
        if not schema_url.endswith("/" + BUSES_SCHEMA_FILE):
            raise MigrationError(
                f"{BUSES}: $schema {schema_url!r} does not end in /{BUSES_SCHEMA_FILE}"
            )
        prefix = schema_url[: -len(BUSES_SCHEMA_FILE)]
    return names, prefix


def _format_markers(deck: Path) -> tuple[list[Path], list[Path]]:
    """Return the files that mark the per-bus and the per-load format."""
    old: list[Path] = []
    new: list[Path] = []
    for rel in (STATS, EXTERNAL):
        path = deck / rel
        if not path.is_file():
            continue
        names = pq.read_schema(path).names
        if "bus_id" in names:
            old.append(rel)
        elif "load_id" in names:
            new.append(rel)
        else:
            raise MigrationError(f"{rel}: has neither a bus_id nor a load_id column")
    if (deck / LOAD_FACTORS_JSON).is_file():
        old.append(LOAD_FACTORS_JSON)
    for rel in (LOADS, SERIES, BLOCK_FACTORS):
        if (deck / rel).is_file():
            new.append(rel)
    return old, new


def _block_factors(deck: Path, loads: set[int]) -> pa.Table:
    document = json.loads((deck / LOAD_FACTORS_JSON).read_text(encoding="utf-8"))
    load_ids: list[int] = []
    stage_ids: list[int] = []
    block_ids: list[int] = []
    factors: list[float] = []
    for entry in document.get("load_factors", []):
        bus_id = entry["bus_id"]
        if bus_id not in loads:
            raise MigrationError(
                f"{LOAD_FACTORS_JSON}: bus {bus_id} has block factors but no load "
                f"in {STATS} or {EXTERNAL}"
            )
        for block in entry["block_factors"]:
            factor = block["factor"]
            if isinstance(factor, bool) or not isinstance(factor, int | float):
                raise MigrationError(
                    f"{LOAD_FACTORS_JSON}: bus {bus_id} stage {entry['stage_id']} "
                    f"has a non-numeric factor {factor!r}"
                )
            load_ids.append(bus_id)
            stage_ids.append(entry["stage_id"])
            block_ids.append(block["block_id"])
            # json parses a decimal literal to the nearest float64; the value is
            # kept as parsed, never rounded.
            factors.append(float(factor))
    table = pa.Table.from_arrays(
        [
            pa.array(load_ids, type=INT),
            pa.array(stage_ids, type=INT),
            pa.array(block_ids, type=INT),
            pa.array(factors, type=FLOAT),
        ],
        schema=BLOCK_FACTORS_SCHEMA,
    )
    return _sorted(table, ("load_id", "stage_id", "block_id"))


def plan(deck: Path) -> Migration | str:
    """Validate `deck` and return its conversion, or a one-line no-op reason."""
    old, new = _format_markers(deck)
    if old and new:
        raise MigrationError(
            "mixed load format: per-bus files "
            + ", ".join(map(str, old))
            + " alongside per-load files "
            + ", ".join(map(str, new))
        )
    if new:
        if LOADS not in new:
            raise MigrationError(
                "per-load files " + ", ".join(map(str, new)) + f" without {LOADS}"
            )
        return "already in the per-load format, left unchanged"
    if not old:
        return "no load data, left unchanged"

    names, schema_prefix = _bus_names(deck)

    stats: pa.Table | None = None
    if (deck / STATS).is_file():
        stats = _read_checked(deck / STATS, STATS, OLD_STATS_SCHEMA)
    external: pa.Table | None = None
    if (deck / EXTERNAL).is_file():
        external = _read_checked(deck / EXTERNAL, EXTERNAL, OLD_EXTERNAL_SCHEMA)

    model_buses: list[int] = [] if stats is None else stats.column("bus_id").to_pylist()
    external_ids: set[int] = (
        set() if external is None else set(external.column("bus_id").to_pylist())
    )
    model_ids = set(model_buses)
    for rel, ids in ((STATS, model_ids), (EXTERNAL, external_ids)):
        unknown = sorted(ids - names.keys())
        if unknown:
            raise MigrationError(
                f"{rel}: bus {unknown[0]} has no entry in {BUSES}"
                + (f" (also {unknown[1:]})" if len(unknown) > 1 else "")
            )
    load_ids = sorted(model_ids | external_ids)

    block_factors: pa.Table | None = None
    if (deck / LOAD_FACTORS_JSON).is_file():
        block_factors = _block_factors(deck, set(load_ids))
        if block_factors.num_rows == 0:
            block_factors = None

    new_stats: pa.Table | None = None
    series: pa.Table | None = None
    if stats is not None:
        stds: list[float] = stats.column("std_mw").to_pylist()
        stochastic = {
            bus for bus, std in zip(model_buses, stds, strict=True) if std != 0.0
        }
        series_ids = model_ids - stochastic - external_ids
        is_series = pa.array(
            [bus in series_ids for bus in model_buses], type=pa.bool_()
        )
        is_model = pa.array(
            [bus not in series_ids for bus in model_buses], type=pa.bool_()
        )
        bus, stage, mean, std = (
            _array(stats, name) for name in ("bus_id", "stage_id", "mean_mw", "std_mw")
        )
        in_series = pa.Table.from_arrays(
            [bus, stage, mean], schema=SERIES_SCHEMA
        ).filter(is_series)
        in_model = pa.Table.from_arrays(
            [bus, stage, mean, std], schema=NEW_STATS_SCHEMA
        ).filter(is_model)
        if in_series.num_rows:
            series = _sorted(in_series, ("load_id", "stage_id"))
        if in_model.num_rows:
            new_stats = _sorted(in_model, ("load_id", "stage_id"))

    new_external: pa.Table | None = None
    if external is not None:
        new_external = pa.Table.from_arrays(
            [_array(external, name) for name in OLD_EXTERNAL_SCHEMA.names],
            schema=NEW_EXTERNAL_SCHEMA,
        )

    loads_document: dict[str, object] = {}
    if schema_prefix is not None:
        loads_document["$schema"] = schema_prefix + LOADS_SCHEMA_FILE
    loads_document["loads"] = [
        {"id": load_id, "name": names[load_id], "bus_id": load_id}
        for load_id in load_ids
    ]

    deletions: list[Path] = []
    if (deck / LOAD_FACTORS_JSON).is_file():
        deletions.append(LOAD_FACTORS_JSON)
    if stats is not None and new_stats is None:
        deletions.append(STATS)

    return Migration(
        loads_json=json.dumps(loads_document, indent=2) + "\n",
        stats=new_stats,
        series=series,
        block_factors=block_factors,
        external=new_external,
        deletions=tuple(deletions),
    )


def _replace(path: Path, write: object) -> None:
    tmp = path.with_name(path.name + ".migrating")
    if isinstance(write, str):
        tmp.write_text(write, encoding="utf-8")
    elif isinstance(write, pa.Table):
        pq.write_table(write, tmp, compression="zstd")
    else:
        raise TypeError(f"cannot write {type(write).__name__}")
    os.replace(tmp, path)


def apply(deck: Path, migration: Migration) -> None:
    """Write a validated conversion to `deck`."""
    _replace(deck / LOADS, migration.loads_json)
    for rel, table in (
        (SERIES, migration.series),
        (BLOCK_FACTORS, migration.block_factors),
        (STATS, migration.stats),
        (EXTERNAL, migration.external),
    ):
        if table is not None:
            _replace(deck / rel, table)
    for rel in migration.deletions:
        (deck / rel).unlink()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert decks from the per-bus to the per-load load format, in place."
    )
    parser.add_argument("decks", nargs="+", type=Path, metavar="deck_dir")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    status = 0
    for deck in args.decks:
        if not deck.is_dir():
            print(f"{deck}: not a directory", file=sys.stderr)
            status = 1
            continue
        try:
            result = plan(deck)
        except (
            MigrationError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            pa.ArrowException,
        ) as err:
            detail = f"missing key {err}" if isinstance(err, KeyError) else str(err)
            print(f"{deck}: {detail}; nothing written", file=sys.stderr)
            status = 1
            continue
        if isinstance(result, str):
            print(f"{deck}: {result}")
            continue
        apply(deck, result)
        print(f"{deck}: converted")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
