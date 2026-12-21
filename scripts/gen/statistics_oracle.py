#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Write the estimator oracle fixture read by the statistics estimator tests.

Every float is stored as the decimal integer of its IEEE-754 bit pattern.
Expected values are computed on the non-null values with -0.0 replaced by +0.0.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from itertools import accumulate
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261219
FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "crates/novomodelo-io/src/output/statistics/testdata/estimator_oracle.json"
)
LEVELS = [k / 20 for k in range(21)]
LEVEL_DISTANCE = 1e-9
MAX_REDRAWS = 1000

Case = dict[str, Any]


def numpy_mismatch_message(recorded: str, installed: str) -> str | None:
    if recorded == installed:
        return None
    return (
        f"estimator_oracle.json was generated with numpy {recorded}, this is numpy {installed}: "
        f"regenerate with numpy {recorded}"
    )


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def optional_bits(x: float | None) -> int | None:
    return None if x is None else bits(x)


def build_case(
    family: str, values: list[float | None], weights: list[float] | None = None
) -> Case:
    keep = [i for i, v in enumerate(values) if v is not None]
    xs = [0.0 if values[i] == 0.0 else float(values[i]) for i in keep]  # type: ignore[arg-type]
    mean: float | None = None
    std: float | None = None
    quantiles: list[float] | None = None
    if xs and weights is None:
        n = len(xs)
        mean = math.fsum(xs) / n
        if n > 1:
            std = math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / (n - 1))
        quantiles = np.quantile(xs, LEVELS, method="linear").tolist()
    elif xs:
        ws = [weights[i] for i in keep]
        total = math.fsum(ws)
        mean = math.fsum(w * x for w, x in zip(ws, xs, strict=True)) / total
        std = math.sqrt(
            math.fsum(w * (x - mean) ** 2 for w, x in zip(ws, xs, strict=True)) / total
        )
        quantiles = np.quantile(
            xs, LEVELS, method="inverted_cdf", weights=np.array(ws)
        ).tolist()
    case: Case = {
        "family": family,
        "regime": "uniform" if weights is None else "census",
        "values": [optional_bits(v) for v in values],
        "mean": optional_bits(mean),
        "std": optional_bits(std),
        "quantiles": [None] * 21 if quantiles is None else [bits(q) for q in quantiles],
        "count": len(xs),
    }
    if weights is not None:
        case["weights"] = [bits(w) for w in weights]
    return case


def levels_clear(weights_in_value_order: list[float]) -> bool:
    cumulative = list(accumulate(weights_in_value_order))
    total = cumulative[-1]
    return all(
        abs(c / total - level) >= LEVEL_DISTANCE
        for c in cumulative[:-1]
        for level in LEVELS
    )


def exact_landing_case(rng: np.random.Generator, n: int, unit: int) -> Case:
    total = 20 * unit
    for _ in range(MAX_REDRAWS):
        landing = int(rng.integers(1, 20)) * unit
        others = [p for p in range(1, total) if p != landing]
        cuts = sorted([landing, *rng.choice(others, n - 2, replace=False).tolist()])
        weights = [
            float(b - a) for a, b in zip([0, *cuts], [*cuts, total], strict=True)
        ]
        if float(landing) not in [(k / 20) * total for k in range(1, 20)]:
            continue
        values = sorted(rng.normal(0.0, 100.0, n).tolist())
        order = rng.permutation(n)
        return build_case(
            "census_exact", [values[i] for i in order], [weights[i] for i in order]
        )
    raise SystemExit(
        f"no exact-landing census case with n={n}, unit={unit} after {MAX_REDRAWS} draws"
    )


def random_census_case(rng: np.random.Generator, n: int, null_count: int) -> Case:
    for _ in range(MAX_REDRAWS):
        values = sorted(rng.normal(0.0, 50.0, n).tolist())
        weights = rng.uniform(0.1, 10.0, n).tolist()
        kept = [w for i, w in enumerate(weights) if i >= null_count]
        if not levels_clear(kept):
            continue
        order = rng.permutation(n)
        shown: list[float | None] = [
            None if i < null_count else values[i] for i in range(n)
        ]
        return build_case(
            "census_random", [shown[i] for i in order], [weights[i] for i in order]
        )
    raise SystemExit(
        f"census case n={n} stayed within {LEVEL_DISTANCE} of a level after {MAX_REDRAWS} draws"
    )


def generate_cases(seed: int) -> list[Case]:
    rng = np.random.default_rng(seed)
    cases: list[Case] = []

    for n in (1, 2, 3, 20, 21):
        cases.append(build_case("uniform", rng.normal(0.0, 50.0, n).tolist()))
    for n in (5, 7, 10, 13, 30, 40, 60, 80, 100, 130, 160, 200):
        scale = 10.0 ** int(rng.integers(-3, 6))
        cases.append(build_case("uniform", (rng.normal(0.0, 1.0, n) * scale).tolist()))
    for n in (10, 30, 50):
        cases.append(
            build_case("uniform", rng.integers(0, 5, n).astype(float).tolist())
        )
    cases.append(build_case("uniform", [-0.0, 0.0]))
    cases.append(build_case("uniform", [0.0, -0.0, 1.0, -1.0]))
    cases.append(build_case("uniform", [-0.0, -0.0]))
    cases.append(build_case("uniform", [1000.0 * i for i in range(91)]))
    for n, nulls in ((20, 4), (8, 3), (5, 1)):
        values: list[float | None] = rng.normal(0.0, 10.0, n).tolist()
        for i in rng.choice(n, nulls, replace=False).tolist():
            values[i] = None
        cases.append(build_case("uniform", values))
    cases.append(build_case("uniform", [None, 4.0, None]))
    cases.append(build_case("uniform", [None]))
    cases.append(build_case("uniform", [None, None, None]))

    for n, unit in (
        (2, 1),
        (3, 1),
        (4, 2),
        (5, 1),
        (6, 3),
        (7, 2),
        (8, 5),
        (9, 1),
        (10, 2),
        (12, 1),
        (3, 5),
        (4, 3),
    ):
        cases.append(exact_landing_case(rng, n, unit))
    cases.append(build_case("census_single", [3.5], [1.0]))
    for n, nulls in (
        (2, 0),
        (3, 0),
        (5, 0),
        (8, 0),
        (12, 0),
        (20, 0),
        (30, 0),
        (50, 0),
        (80, 0),
        (120, 0),
        (5, 1),
        (10, 3),
    ):
        cases.append(random_census_case(rng, n, nulls))
    return cases


def document(seed: int) -> dict[str, Any]:
    cases = [
        {k: v for k, v in c.items() if k != "family"} for c in generate_cases(seed)
    ]
    return {"numpy_version": np.__version__, "cases": cases}


def write_fixture(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document(SEED), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=FIXTURE_PATH)
    write_fixture(parser.parse_args().output)


if int(np.__version__.split(".")[0]) < 2:
    raise SystemExit(
        f"weighted inverted_cdf needs numpy 2.0 or later, this is numpy {np.__version__}"
    )

if __name__ == "__main__":
    main()
