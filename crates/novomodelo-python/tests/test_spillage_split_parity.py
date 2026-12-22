"""CLI / Python parity for the spillage-split columns of ``simulation/hydros``.

A plant that spills while it still has turbine room gets its simulated spillage
split into a turbinable and a non-turbinable part, with the energy of each. The
committed decks spill nowhere with room left, so this module runs a wet copy of
d51 (inflow above what the plant can turbine) and pins that the CLI and
``novomodelo.run.run()`` write identical split columns, with nulls in the same
positions.

Run with (from the repo root):
    pytest crates/novomodelo-python/tests/test_spillage_split_parity.py -v
"""

from __future__ import annotations

import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _hydros_parity import (
    collect_hydros_parquet,
    make_case_with_simulation,
    read_hydros_sorted,
)
from _novomodelo_cli import run_cli

SOURCE_CASE = "examples/deterministic/d51-split-plant-two-bus"

SPLIT_COLUMNS = [
    "turbinable_spillage_m3s",
    "non_turbinable_spillage_m3s",
    "spillage_energy_mw",
    "turbinable_spillage_energy_mw",
    "non_turbinable_spillage_energy_mw",
]

INFLOW_MEAN_M3S = 200.0

LOAD_MEAN_MW = {0: 10.0, 1: 5.0}


def _rewrite_stats(path: pathlib.Path, means: dict[int, float]) -> None:
    """Rewrite a seasonal-stats file with one constant mean per entity, std 0."""
    schema = pq.read_schema(path)
    entity, stage, mean, std = schema.names
    stages = sorted(set(pq.read_table(path).column(stage).to_pylist()))
    rows = [(e, s, m) for e, m in means.items() for s in stages]
    table = pa.table(
        {
            entity: [e for e, _, _ in rows],
            stage: [s for _, s, _ in rows],
            mean: [m for _, _, m in rows],
            std: [0.0] * len(rows),
        },
        schema=schema,
    )
    pq.write_table(table, path)


def _make_wet_case(src: pathlib.Path, dest: pathlib.Path) -> None:
    """Copy ``src``, enable simulation and raise inflow and lower load so the plant spills."""
    make_case_with_simulation(src, dest)
    scenarios = dest / "scenarios"
    _rewrite_stats(scenarios / "inflow_seasonal_stats.parquet", {0: INFLOW_MEAN_M3S})
    _rewrite_stats(scenarios / "load_seasonal_stats.parquet", LOAD_MEAN_MW)


@pytest.fixture(scope="module")
def wet_case_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Return a temp copy of the source case with a wet inflow and a light load."""
    src = pathlib.Path(__file__).parents[3] / SOURCE_CASE
    dest = tmp_path_factory.mktemp("spillage_split_case")
    _make_wet_case(src, dest)
    return dest


@pytest.fixture(scope="module")
def cli_out(
    wet_case_dir: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
    cli_binary: pathlib.Path,
) -> pathlib.Path:
    """Run the case via the CLI and return the output directory."""
    output_dir = tmp_path_factory.mktemp("spillage_split_cli_out")
    run_cli(wet_case_dir, output_dir, cli_binary)
    return output_dir


@pytest.fixture(scope="module")
def py_out(
    wet_case_dir: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> pathlib.Path:
    """Run the case via ``novomodelo.run.run()`` and return the output directory."""
    novomodelo_run = pytest.importorskip("novomodelo.run")
    output_dir = tmp_path_factory.mktemp("spillage_split_python_out")
    novomodelo_run.run(str(wet_case_dir), output_dir=str(output_dir))
    return output_dir


def test_spillage_split_columns_present_and_typed(
    cli_out: pathlib.Path, py_out: pathlib.Path
) -> None:
    """Both outputs carry the spillage-split columns as nullable Float64."""
    for label, output_dir in (("CLI", cli_out), ("Python", py_out)):
        schema = pq.read_schema(collect_hydros_parquet(output_dir)[0])
        for col in SPLIT_COLUMNS:
            assert col in schema.names, (
                f"{label} hydros is missing '{col}'; columns: {schema.names}"
            )
            field = schema.field(col)
            assert field.type == pa.float64(), (
                f"{label} '{col}' must be Float64, got {field.type}"
            )
            assert field.nullable, f"{label} '{col}' must be nullable"


def test_spillage_split_columns_identical(
    cli_out: pathlib.Path, py_out: pathlib.Path
) -> None:
    """CLI and Python write identical spillage-split values and null positions."""
    cli_table = read_hydros_sorted(cli_out)
    py_table = read_hydros_sorted(py_out)
    for col in SPLIT_COLUMNS:
        cli_col = cli_table.column(col).combine_chunks()
        py_col = py_table.column(col).combine_chunks()
        assert cli_col.equals(py_col), (
            f"'{col}' differs between CLI and Python:\n"
            f"  CLI first 5: {cli_col[:5].to_pylist()}\n"
            f"  PY  first 5: {py_col[:5].to_pylist()}"
        )


def test_spillage_split_has_partly_turbinable_rows(
    cli_out: pathlib.Path, py_out: pathlib.Path
) -> None:
    """Some block row spills with turbine room left, so the parity compares real splits."""
    for label, output_dir in (("CLI", cli_out), ("Python", py_out)):
        rows = [
            row
            for row in read_hydros_sorted(output_dir).to_pylist()
            if row["block_id"] is not None
        ]
        partly = [
            row
            for row in rows
            if row["turbinable_spillage_m3s"] is not None
            and 0.0 < row["turbinable_spillage_m3s"] < row["spillage_m3s"]
        ]
        assert partly, (
            f"{label} {SOURCE_CASE} wet copy has no block row with "
            "0 < turbinable_spillage_m3s < spillage_m3s among "
            f"{len(rows)} block rows; the fixture lost its power"
        )
