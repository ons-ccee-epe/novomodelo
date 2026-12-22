"""
Generate Parquet fixtures for the d64-fpha-run-of-river test case.

Run with: uv run --with pyarrow python generate_parquet.py

Produces:
  - system/hydro_geometry.parquet
  - scenarios/inflow_seasonal_stats.parquet
  - scenarios/load_seasonal_stats.parquet

Case: one bus B0 with a deterministic 50 MW load, one thermal T0 (100 MW at
50 $/MWh) and one run-of-river plant H0-RunOfRiver whose storage is pinned at
50 hm3 (min_storage_hm3 = max_storage_hm3 = 50). The plant has a computed FPHA
with 5 turbined-flow points, a constant tailrace of 300 m, a constant hydraulic
loss of 2 m, a constant efficiency of 0.9, max_turbined_m3s 100 and
max_generation_mw 20. Two stages of 730 h, one opening each, std 0.

The geometry table rises from 330 m at 0 hm3 to 340 m at 100 hm3, so the
forebay at the pinned storage is 335 m and the cloud is evaluated at that head
for every volume sample: the fit takes the volume-independent path.

Derivation (K = 9.81e-3, rho = K * 0.9 * (335 - 300 - 2) = 0.291357 MW/(m3/s)):

  grid flows q_j = 0, 25, 50, 75, 100 m3/s
  G_j = min(rho * q_j, 20) = 0, 7.283925, 14.56785, 20, 20 MW

  The upper chain from (0, 0) drops (25, G) as collinear and keeps three
  segments, one plane each, in ascending q:

    P1: gamma_q = rho                       gamma_0 = +0.0
    P2: gamma_q = (20 - 50 rho) / 25        gamma_0 = 50 rho - 50 gamma_q
        = 0.217286                          = 3.70355
    P3: gamma_q = +0.0                      gamma_0 = 20

  Every gamma_v is +0.0. The planes pass through the grid points, so alpha is
  1 up to rounding. The tailrace does not depend on the outflow, so gamma_s is
  +0.0.

  Stage 0, inflow 40 m3/s: the plant turbines its inflow on P1,
    g0 = 40 rho = 11.65428 MW.
  Stage 1, inflow 60 m3/s: 60 lies between the grid flows 50 and 75, where P2
  binds below the production function (17.48142 MW),
    g1 = P2(60) = 30 rho + 8 = 16.74071 MW.

  total cost = 730 h * 50 $/MWh * ((50 - g0) + (50 - g1))
             = 36,500 * (92 - 70 rho)
             = 2,613,582.865
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent


def write_table(table: pa.Table, relative_path: str) -> None:
    path = SCRIPT_DIR / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


geometry_schema = pa.schema(
    [
        pa.field("hydro_id", pa.int32(), nullable=False),
        pa.field("volume_hm3", pa.float64(), nullable=False),
        pa.field("height_m", pa.float64(), nullable=False),
        pa.field("area_km2", pa.float64(), nullable=False),
    ]
)
write_table(
    pa.table(
        {
            "hydro_id": pa.array([0, 0], type=pa.int32()),
            "volume_hm3": pa.array([0.0, 100.0], type=pa.float64()),
            "height_m": pa.array([330.0, 340.0], type=pa.float64()),
            "area_km2": pa.array([1.0, 2.0], type=pa.float64()),
        },
        schema=geometry_schema,
    ),
    "system/hydro_geometry.parquet",
)

inflow_schema = pa.schema(
    [
        pa.field("hydro_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("mean_m3s", pa.float64(), nullable=False),
        pa.field("std_m3s", pa.float64(), nullable=False),
    ]
)
write_table(
    pa.table(
        {
            "hydro_id": pa.array([0, 0], type=pa.int32()),
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "mean_m3s": pa.array([40.0, 60.0], type=pa.float64()),
            "std_m3s": pa.array([0.0, 0.0], type=pa.float64()),
        },
        schema=inflow_schema,
    ),
    "scenarios/inflow_seasonal_stats.parquet",
)

load_schema = pa.schema(
    [
        pa.field("bus_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("mean_mw", pa.float64(), nullable=False),
        pa.field("std_mw", pa.float64(), nullable=False),
    ]
)
write_table(
    pa.table(
        {
            "bus_id": pa.array([0, 0], type=pa.int32()),
            "stage_id": pa.array([0, 1], type=pa.int32()),
            "mean_mw": pa.array([50.0, 50.0], type=pa.float64()),
            "std_mw": pa.array([0.0, 0.0], type=pa.float64()),
        },
        schema=load_schema,
    ),
    "scenarios/load_seasonal_stats.parquet",
)
