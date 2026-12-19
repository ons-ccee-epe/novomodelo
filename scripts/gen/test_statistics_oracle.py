"""Checks over the estimator oracle generator and its committed fixture."""

from __future__ import annotations

import itertools
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import statistics_oracle as oracle

LEVELS = [k / 20 for k in range(21)]
Case = dict[str, Any]


def decode(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def encode(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(
        oracle.FIXTURE_PATH.read_text(encoding="utf-8")
    )
    return document


def non_null_values(case: Case) -> list[float]:
    return [decode(b) for b in case["values"] if b is not None]


def sorted_cumulative_weights(case: Case) -> list[float]:
    pairs = sorted(
        (decode(v), decode(w))
        for v, w in zip(case["values"], case["weights"], strict=True)
        if v is not None
    )
    return list(itertools.accumulate(w for _, w in pairs))


def test_committed_fixture_matches_a_fresh_generation(
    committed: dict[str, Any], tmp_path: Path
) -> None:
    message = oracle.numpy_mismatch_message(committed["numpy_version"], np.__version__)
    if message is not None:
        pytest.fail(message)
    fresh = tmp_path / "estimator_oracle.json"
    oracle.write_fixture(fresh)
    assert fresh.read_bytes() == oracle.FIXTURE_PATH.read_bytes()


def test_a_numpy_version_mismatch_names_the_version_to_regenerate_with() -> None:
    message = oracle.numpy_mismatch_message("2.5.5", "2.6.0")
    assert message is not None
    assert message.endswith("regenerate with numpy 2.5.5")
    assert oracle.numpy_mismatch_message("2.5.5", "2.5.5") is None


def test_uniform_cases_follow_numpy_linear_quantiles(committed: dict[str, Any]) -> None:
    checked = 0
    for case in committed["cases"]:
        values = [0.0 if x == 0.0 else x for x in non_null_values(case)]
        if case["regime"] != "uniform" or len(values) < 2:
            continue
        expected = np.quantile(values, LEVELS, method="linear")
        assert case["quantiles"] == [encode(float(q)) for q in expected]
        checked += 1
    assert checked > 0

    negative_zeros = next(
        c
        for c in committed["cases"]
        if [decode(b) for b in c["values"]] == [0.0, 0.0]
        and all(b == 1 << 63 for b in c["values"])
    )
    assert np.quantile([-0.0, -0.0], LEVELS, method="linear")[
        12
    ].tobytes() == struct.pack("<d", -0.0)
    assert negative_zeros["quantiles"][12] == 0

    ramp = next(c for c in committed["cases"] if c["count"] == 91)
    assert decode(ramp["quantiles"][14]) == 62999.99999999999


def test_exact_landing_census_cases_reach_a_level_exactly() -> None:
    cases = [
        c for c in oracle.generate_cases(oracle.SEED) if c["family"] == "census_exact"
    ]
    assert cases
    for case in cases:
        cumulative = sorted_cumulative_weights(case)
        total = cumulative[-1]
        assert any((k / 20) * total == c for k in range(1, 20) for c in cumulative[:-1])


def test_random_census_cases_stay_away_from_every_level() -> None:
    cases = [
        c for c in oracle.generate_cases(oracle.SEED) if c["family"] == "census_random"
    ]
    assert cases
    for case in cases:
        cumulative = sorted_cumulative_weights(case)
        total = cumulative[-1]
        for c in cumulative[:-1]:
            assert min(abs(c / total - level) for level in LEVELS) >= 1e-9


def test_floats_round_trip_through_their_bit_patterns(
    committed: dict[str, Any],
) -> None:
    stored = [
        b
        for case in committed["cases"]
        for key in ("values", "weights", "quantiles")
        for b in case.get(key, [])
        if b is not None
    ]
    stored += [
        case[key]
        for case in committed["cases"]
        for key in ("mean", "std")
        if case[key] is not None
    ]
    assert stored
    for bits in stored:
        assert encode(decode(bits)) == bits
    assert 1 << 63 in stored
    assert math.copysign(1.0, decode(1 << 63)) == -1.0
