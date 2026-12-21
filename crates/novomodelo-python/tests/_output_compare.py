"""Wall-clock masks and value-level comparison of two novomodelo output trees.

Imports only the standard library and `pyarrow`, so code that runs outside pytest
can import it.
"""

from __future__ import annotations

import pathlib
from collections.abc import Collection
from typing import Any

import pyarrow as pa

# Slash-separated key paths dropped from each JSON file before comparison, because
# each holds a wall-clock value that differs between two runs of the same case: a
# timestamp, a duration or a cumulative solve time (`setup` holds the per-phase
# setup timings). A file mapped to `()` holds none.
CLOCK_JSON_POINTERS: dict[str, tuple[str, ...]] = {
    "training/metadata.json": (
        "started_at",
        "completed_at",
        "duration_seconds",
        "setup",
        "solve_stats/forward_solve_seconds",
        "solve_stats/backward_solve_seconds",
    ),
    "simulation/metadata.json": (
        "started_at",
        "completed_at",
        "duration_seconds",
        "solve_stats/solve_seconds",
    ),
    "simulation/statistics/metadata.json": ("source_completed_at",),
    "training/forward_passes/statistics/metadata.json": ("source_completed_at",),
    "training/hydro_models.json": (),
    "training/model_provenance.json": (),
    "training/dictionaries/codes.json": ("generated_at",),
}

# Columns dropped from every Parquet comparison, because each holds a wall-clock
# timing: the per-LP solver timings, the per-iteration phase and MPI timings, and
# their per-iteration aggregates.
CLOCK_PARQUET_COLUMNS: frozenset[str] = frozenset(
    {
        "solve_time_ms",
        "load_model_time_ms",
        "set_bounds_time_ms",
        "basis_set_time_ms",
        "time_forward_ms",
        "time_backward_ms",
        "time_total_ms",
        "forward_wall_ms",
        "backward_wall_ms",
        "cut_selection_ms",
        "mpi_allreduce_ms",
        "cut_sync_ms",
        "lower_bound_ms",
        "state_exchange_ms",
        "cut_batch_build_ms",
        "bwd_setup_ms",
        "bwd_load_imbalance_ms",
        "bwd_scheduling_overhead_ms",
        "fwd_setup_ms",
        "fwd_load_imbalance_ms",
        "fwd_scheduling_overhead_ms",
        "overhead_ms",
        "lazy_scoring_ms",
        "selection_time_ms",
    }
)

# Relative path prefixes whose files are compared for presence only, never by
# content, because the policy checkpoint embeds `created_at`.
CONTENT_EXEMPT_PREFIXES: tuple[str, ...] = ("policy/",)


def relative_files(root: pathlib.Path) -> set[str]:
    """Return the set of file paths under `root`, POSIX-relative to `root`.

    A plain recursive directory walk (`Path.rglob`), not a Parquet-dataset
    read, so the Hive-partitioned `scenario_id=NNNN/` directories are captured
    as ordinary paths with no hive-vs-column ambiguity.
    """
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def drop_masked(obj: Any, paths: tuple[str, ...]) -> Any:
    """Drop each slash-separated path from `obj` (mutates and returns)."""
    for path in paths:
        parts = path.split("/")
        target = obj
        for part in parts[:-1]:
            if not isinstance(target, dict) or part not in target:
                break
            target = target[part]
        else:
            if isinstance(target, dict) and parts[-1] in target:
                del target[parts[-1]]
    return obj


def json_mismatches(
    a: Any,
    b: Any,
    label: str,
    path: str = "",
    *,
    sides: tuple[str, str] = ("CLI", "Python"),
) -> list[str]:
    """Return human-readable difference lines by recursive comparison.

    Each line names `a` and `b` by `sides`.
    """
    first, second = sides
    diffs: list[str] = []
    if type(a) != type(b):  # noqa: E721
        diffs.append(
            f"{label} key '{path}': type mismatch ({first}={type(a).__name__}, "
            f"{second}={type(b).__name__})"
        )
    elif isinstance(a, dict):
        all_keys = set(a.keys()) | set(b.keys())
        for key in sorted(all_keys):
            key_path = f"{path}/{key}" if path else key
            if key not in a:
                diffs.append(f"{label} key '{key_path}': missing in {first}")
            elif key not in b:
                diffs.append(f"{label} key '{key_path}': missing in {second}")
            else:
                diffs.extend(
                    json_mismatches(a[key], b[key], label, key_path, sides=sides)
                )
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append(
                f"{label} key '{path}': length mismatch "
                f"({first}={len(a)}, {second}={len(b)})"
            )
        else:
            for i, (a_item, b_item) in enumerate(zip(a, b, strict=True)):
                diffs.extend(
                    json_mismatches(a_item, b_item, label, f"{path}[{i}]", sides=sides)
                )
    elif a != b:
        diffs.append(
            f"{label} key '{path}': value mismatch ({first}={a!r}, {second}={b!r})"
        )
    return diffs


def parquet_mismatches(
    a: pa.Table,
    b: pa.Table,
    masked: Collection[str],
    *,
    sides: tuple[str, str] = ("CLI", "Python"),
    float_bits: bool = False,
) -> list[str]:
    """Return the difference lines of two tables, naming `a` and `b` by `sides`.

    A schema or row-count difference is returned alone, since past it the columns
    cannot be compared row by row; otherwise there is one line per differing column
    outside `masked`. With `float_bits`, a `float64` column is compared by its bits, so
    `0.0` and `-0.0` differ and NaNs of the same bits are equal.
    """
    first, second = sides
    if not a.schema.equals(b.schema):
        return [f"schema mismatch\n    {first}: {a.schema}\n    {second}: {b.schema}"]
    if a.num_rows != b.num_rows:
        return [f"row count mismatch ({first}={a.num_rows}, {second}={b.num_rows})"]

    diffs: list[str] = []
    for name in a.schema.names:
        if name in masked:
            continue
        a_col = a.column(name)
        b_col = b.column(name)
        if float_bits and pa.types.is_float64(a_col.type):
            equal = (
                a_col.combine_chunks()
                .view(pa.int64())
                .equals(b_col.combine_chunks().view(pa.int64()))
            )
        else:
            equal = a_col.equals(b_col)
        if not equal:
            diffs.append(
                f"column '{name}':\n"
                f"    {first} first 5: {a_col[:5].to_pylist()}\n"
                f"    {second} first 5: {b_col[:5].to_pylist()}"
            )
    return diffs
