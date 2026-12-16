"""Tests for migrate_load_entity.py on synthetic decks built in `tmp_path`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPT = Path(__file__).with_name("migrate_load_entity.py")
SCHEMA_PREFIX = "https://example.org/novomodelo/schemas/"

INT = pa.int32()
FLOAT = pa.float64()


def _write_parquet(
    path: Path, columns: dict[str, tuple[pa.DataType, list[object]]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [pa.field(name, dtype, nullable=False) for name, (dtype, _) in columns.items()]
    )
    arrays = [pa.array(values, type=dtype) for dtype, values in columns.values()]
    pq.write_table(
        pa.Table.from_arrays(arrays, schema=schema), path, compression="zstd"
    )


def _make_deck(
    root: Path,
    *,
    buses: dict[int, str],
    stats: list[tuple[int, int, float, float]] | None = None,
    external: list[tuple[int, int, int, float]] | None = None,
    factors: list[tuple[int, int, list[tuple[int, float]]]] | None = None,
    with_schema: bool = True,
) -> Path:
    system = root / "system"
    system.mkdir(parents=True)
    document: dict[str, object] = {}
    if with_schema:
        document["$schema"] = SCHEMA_PREFIX + "buses.schema.json"
    document["buses"] = [{"id": bus_id, "name": name} for bus_id, name in buses.items()]
    (system / "buses.json").write_text(json.dumps(document, indent=2) + "\n")
    scenarios = root / "scenarios"
    scenarios.mkdir()
    if stats is not None:
        bus, stage, mean, std = zip(*stats, strict=True)
        _write_parquet(
            scenarios / "load_seasonal_stats.parquet",
            {
                "bus_id": (INT, list(bus)),
                "stage_id": (INT, list(stage)),
                "mean_mw": (FLOAT, list(mean)),
                "std_mw": (FLOAT, list(std)),
            },
        )
    if external is not None:
        stage, scenario, bus, value = zip(*external, strict=True)
        _write_parquet(
            scenarios / "external_load_scenarios.parquet",
            {
                "stage_id": (INT, list(stage)),
                "scenario_id": (INT, list(scenario)),
                "bus_id": (INT, list(bus)),
                "value_mw": (FLOAT, list(value)),
            },
        )
    if factors is not None:
        entries = [
            {
                "bus_id": bus_id,
                "stage_id": stage_id,
                "block_factors": [
                    {"block_id": block_id, "factor": factor}
                    for block_id, factor in blocks
                ],
            }
            for bus_id, stage_id, blocks in factors
        ]
        (scenarios / "load_factors.json").write_text(
            json.dumps({"load_factors": entries}, indent=2) + "\n"
        )
    return root


def _run(*decks: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, decks)],
        capture_output=True,
        text=True,
        check=False,
    )


def _snapshot(deck: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(deck)): path.read_bytes()
        for path in sorted(deck.rglob("*"))
        if path.is_file()
    }


def _bits(table: pa.Table, column: str) -> list[int]:
    return table.column(column).combine_chunks().view(pa.uint64()).to_pylist()


def _f64_bits(values: list[float]) -> list[int]:
    return pa.array(values, type=FLOAT).view(pa.uint64()).to_pylist()


def _rows(path: Path) -> list[dict[str, object]]:
    return pq.read_table(path).to_pylist()


def _assert_output_contract(path: Path, columns: list[tuple[str, pa.DataType]]) -> None:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    assert [(field.name, field.type) for field in schema] == columns
    assert all(not field.nullable for field in schema)
    assert schema.metadata is None or b"pandas" not in schema.metadata
    metadata = parquet.metadata
    for group in range(metadata.num_row_groups):
        row_group = metadata.row_group(group)
        for column in range(row_group.num_columns):
            assert row_group.column(column).compression == "ZSTD"


AWKWARD = 0.1 + 0.2


def test_series_rule_zero_std_load_outside_external_goes_to_series(
    tmp_path: Path,
) -> None:
    deck = _make_deck(
        tmp_path / "deck",
        buses={1: "A", 2: "B"},
        stats=[
            (2, 1, AWKWARD, 0.0),
            (1, 0, 10.0, 0.0),
            (2, 0, 1e-310, 0.0),
            (1, 1, 11.0, 0.0),
        ],
        external=[(0, 0, 1, 9.5), (1, 0, 1, 10.5)],
    )
    source = pq.read_table(deck / "scenarios/load_seasonal_stats.parquet")

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    stats = pq.read_table(deck / "scenarios/load_seasonal_stats.parquet")
    assert stats.to_pylist() == [
        {"load_id": 1, "stage_id": 0, "mean_mw": 10.0, "std_mw": 0.0},
        {"load_id": 1, "stage_id": 1, "mean_mw": 11.0, "std_mw": 0.0},
    ]
    series = pq.read_table(deck / "system/load_series.parquet")
    assert series.column("load_id").to_pylist() == [2, 2]
    assert series.column("stage_id").to_pylist() == [0, 1]
    source_b = source.filter(
        pa.array([bus == 2 for bus in source["bus_id"].to_pylist()])
    )
    expected = sorted(
        zip(
            source_b.column("stage_id").to_pylist(),
            _bits(source_b, "mean_mw"),
            strict=True,
        )
    )
    assert _bits(series, "value_mw") == [bits for _, bits in expected]
    assert _f64_bits([AWKWARD])[0] in _bits(series, "value_mw")
    external = pq.read_table(deck / "scenarios/external_load_scenarios.parquet")
    assert external.column("load_id").to_pylist() == [1, 1]


def test_series_rule_nonzero_std_in_one_stage_keeps_model(tmp_path: Path) -> None:
    deck = _make_deck(
        tmp_path / "deck",
        buses={3: "C"},
        stats=[(3, 0, 5.0, 0.0), (3, 1, 6.0, 0.5)],
    )

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    assert not (deck / "system/load_series.parquet").exists()
    assert _rows(deck / "scenarios/load_seasonal_stats.parquet") == [
        {"load_id": 3, "stage_id": 0, "mean_mw": 5.0, "std_mw": 0.0},
        {"load_id": 3, "stage_id": 1, "mean_mw": 6.0, "std_mw": 0.5},
    ]


def test_series_rule_all_series_deletes_stats(tmp_path: Path) -> None:
    deck = _make_deck(tmp_path / "deck", buses={1: "A"}, stats=[(1, 0, 5.0, 0.0)])

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    assert not (deck / "scenarios/load_seasonal_stats.parquet").exists()
    assert _rows(deck / "system/load_series.parquet") == [
        {"load_id": 1, "stage_id": 0, "value_mw": 5.0}
    ]


def _full_deck(root: Path) -> Path:
    return _make_deck(
        root,
        buses={0: "Norte", 4: "Sul", 7: "Leste", 9: "Sem carga"},
        stats=[
            (4, 1, 20.0, 0.0),
            (0, 0, 30.0, 0.0),
            (4, 0, 21.0, 2.0),
            (0, 1, 31.0, 0.0),
        ],
        external=[(0, 1, 7, 3.0), (0, 0, 7, 2.0), (1, 0, 7, 4.0)],
        factors=[
            (4, 0, [(1, 1.2), (0, AWKWARD)]),
            (0, 0, [(0, 0.835), (1, 1)]),
            (7, 1, [(0, 1.0000000000000002)]),
        ],
    )


def test_factors_become_block_factor_table_and_json_is_deleted(tmp_path: Path) -> None:
    deck = _full_deck(tmp_path / "deck")

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    assert not (deck / "scenarios/load_factors.json").exists()
    table = pq.read_table(deck / "system/load_block_factors.parquet")
    assert table.select(["load_id", "stage_id", "block_id"]).to_pylist() == [
        {"load_id": 0, "stage_id": 0, "block_id": 0},
        {"load_id": 0, "stage_id": 0, "block_id": 1},
        {"load_id": 4, "stage_id": 0, "block_id": 0},
        {"load_id": 4, "stage_id": 0, "block_id": 1},
        {"load_id": 7, "stage_id": 1, "block_id": 0},
    ]
    expected = [0.835, 1.0, AWKWARD, 1.2, 1.0000000000000002]
    assert _bits(table, "factor") == _f64_bits(expected)


def test_external_only_bus_becomes_load_and_keeps_row_order(tmp_path: Path) -> None:
    deck = _full_deck(tmp_path / "deck")

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    loads = json.loads((deck / "system/loads.json").read_text())
    assert loads == {
        "$schema": SCHEMA_PREFIX + "loads.schema.json",
        "loads": [
            {"id": 0, "name": "Norte", "bus_id": 0},
            {"id": 4, "name": "Sul", "bus_id": 4},
            {"id": 7, "name": "Leste", "bus_id": 7},
        ],
    }
    assert _rows(deck / "scenarios/external_load_scenarios.parquet") == [
        {"stage_id": 0, "scenario_id": 1, "load_id": 7, "value_mw": 3.0},
        {"stage_id": 0, "scenario_id": 0, "load_id": 7, "value_mw": 2.0},
        {"stage_id": 1, "scenario_id": 0, "load_id": 7, "value_mw": 4.0},
    ]
    assert _rows(deck / "scenarios/load_seasonal_stats.parquet") == [
        {"load_id": 4, "stage_id": 0, "mean_mw": 21.0, "std_mw": 2.0},
        {"load_id": 4, "stage_id": 1, "mean_mw": 20.0, "std_mw": 0.0},
    ]
    assert _rows(deck / "system/load_series.parquet") == [
        {"load_id": 0, "stage_id": 0, "value_mw": 30.0},
        {"load_id": 0, "stage_id": 1, "value_mw": 31.0},
    ]


def test_schema_types_nullability_and_compression_of_outputs(tmp_path: Path) -> None:
    deck = _full_deck(tmp_path / "deck")

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    _assert_output_contract(
        deck / "system/load_series.parquet",
        [("load_id", INT), ("stage_id", INT), ("value_mw", FLOAT)],
    )
    _assert_output_contract(
        deck / "system/load_block_factors.parquet",
        [("load_id", INT), ("stage_id", INT), ("block_id", INT), ("factor", FLOAT)],
    )
    _assert_output_contract(
        deck / "scenarios/load_seasonal_stats.parquet",
        [("load_id", INT), ("stage_id", INT), ("mean_mw", FLOAT), ("std_mw", FLOAT)],
    )
    _assert_output_contract(
        deck / "scenarios/external_load_scenarios.parquet",
        [
            ("stage_id", INT),
            ("scenario_id", INT),
            ("load_id", INT),
            ("value_mw", FLOAT),
        ],
    )


def test_schema_omitted_when_buses_json_has_none(tmp_path: Path) -> None:
    deck = _make_deck(
        tmp_path / "deck", buses={1: "A"}, stats=[(1, 0, 5.0, 0.0)], with_schema=False
    )

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    loads = json.loads((deck / "system/loads.json").read_text())
    assert loads == {"loads": [{"id": 1, "name": "A", "bus_id": 1}]}


def test_idempotent_second_run_leaves_deck_byte_identical(tmp_path: Path) -> None:
    deck = _full_deck(tmp_path / "deck")
    assert _run(deck).returncode == 0
    before = _snapshot(deck)

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    assert "already in the per-load format" in result.stdout
    assert _snapshot(deck) == before


def test_idempotent_deck_without_load_data_is_untouched(tmp_path: Path) -> None:
    deck = _make_deck(tmp_path / "deck", buses={1: "A"})
    before = _snapshot(deck)

    result = _run(deck)

    assert result.returncode == 0, result.stderr
    assert "no load data" in result.stdout
    assert _snapshot(deck) == before


@pytest.mark.parametrize("where", ["stats", "external"])
def test_unknown_bus_fails_without_writing(tmp_path: Path, where: str) -> None:
    deck = _make_deck(
        tmp_path / "deck",
        buses={1: "A"},
        stats=[(1, 0, 5.0, 0.0), (8, 0, 1.0, 0.0)]
        if where == "stats"
        else [(1, 0, 5.0, 0.0)],
        external=[(0, 0, 1, 1.0), (0, 0, 8, 2.0)] if where == "external" else None,
        factors=[(1, 0, [(0, 1.0)])],
    )
    before = _snapshot(deck)

    result = _run(deck)

    assert result.returncode != 0
    assert "bus 8" in result.stderr
    expected_file = (
        "load_seasonal_stats" if where == "stats" else "external_load_scenarios"
    )
    assert expected_file in result.stderr
    assert result.stdout == ""
    assert _snapshot(deck) == before


def test_mixed_format_fails_naming_files_without_writing(tmp_path: Path) -> None:
    deck = _make_deck(tmp_path / "deck", buses={1: "A"}, stats=[(1, 0, 5.0, 0.0)])
    (deck / "system/loads.json").write_text('{"loads": []}\n')
    before = _snapshot(deck)

    result = _run(deck)

    assert result.returncode != 0
    assert "scenarios/load_seasonal_stats.parquet" in result.stderr
    assert "system/loads.json" in result.stderr
    assert _snapshot(deck) == before
