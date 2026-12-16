"""
Generate Parquet scenario files for the stochastic_load_golden fixture.

Run with: uv run --no-project --with pyarrow==26.0.1 -- python3 generate_parquet.py

The pyarrow version is pinned because the Parquet footer records the writer
version (`created_by`); a different pyarrow writes different bytes.

Produces (committed alongside this script):
  - inflow_seasonal_stats.parquet
  - load_seasonal_stats.parquet
  - external_load_scenarios.parquet
"""

import os

import pyarrow as pa
import pyarrow.parquet as pq

script_dir = os.path.dirname(os.path.abspath(__file__))

STAGE_IDS = [0, 1, 2]
LOAD_IDS = [0, 1]
NUM_SIMULATION_SCENARIOS = 4  # config.json simulation.selection.num_scenarios


def write(table, name):
    path = os.path.join(script_dir, name)
    pq.write_table(table, path, compression="zstd")
    print(f"wrote {len(table)} rows -> {path}")


# ── inflow_seasonal_stats.parquet ─────────────────────────────────────────────
#
# Schema: hydro_id (INT32), stage_id (INT32), mean_m3s (FLOAT64), std_m3s (FLOAT64)
#
# The d04-transmission inflows extended to a third stage, sigma=0: the
# stochastic class under test is load, not inflow.

inflow_rows = [
    # (hydro_id, stage_id, mean_m3s, std_m3s)
    (0, 0, 35.0, 0.0),
    (0, 1, 20.0, 0.0),
    (0, 2, 25.0, 0.0),
    (1, 0, 15.0, 0.0),
    (1, 1, 5.0, 0.0),
    (1, 2, 10.0, 0.0),
]

inflow_schema = pa.schema(
    [
        pa.field("hydro_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("mean_m3s", pa.float64(), nullable=False),
        pa.field("std_m3s", pa.float64(), nullable=False),
    ]
)

write(
    pa.table(
        {
            "hydro_id": pa.array([r[0] for r in inflow_rows], type=pa.int32()),
            "stage_id": pa.array([r[1] for r in inflow_rows], type=pa.int32()),
            "mean_m3s": pa.array([r[2] for r in inflow_rows], type=pa.float64()),
            "std_m3s": pa.array([r[3] for r in inflow_rows], type=pa.float64()),
        },
        schema=inflow_schema,
    ),
    "inflow_seasonal_stats.parquet",
)

# ── load_seasonal_stats.parquet ───────────────────────────────────────────────
#
# Schema: load_id (INT32), stage_id (INT32), mean_mw (FLOAT64), std_mw (FLOAT64)
#
# Both loads carry std_mw > 0 at every stage, so both stay in the noise
# vector of every stage (correlated at 0.6 by correlation.json). Fractional
# values exercise the non-integer path.

LOAD_STATS = {
    # load_id: (mean_mw, std_mw)
    0: (30.5, 3.0),
    1: (41.25, 4.5),
}

load_rows = [(ld, s, *LOAD_STATS[ld]) for ld in LOAD_IDS for s in STAGE_IDS]

load_schema = pa.schema(
    [
        pa.field("load_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("mean_mw", pa.float64(), nullable=False),
        pa.field("std_mw", pa.float64(), nullable=False),
    ]
)

write(
    pa.table(
        {
            "load_id": pa.array([r[0] for r in load_rows], type=pa.int32()),
            "stage_id": pa.array([r[1] for r in load_rows], type=pa.int32()),
            "mean_mw": pa.array([r[2] for r in load_rows], type=pa.float64()),
            "std_mw": pa.array([r[3] for r in load_rows], type=pa.float64()),
        },
        schema=load_schema,
    ),
    "load_seasonal_stats.parquet",
)

# ── external_load_scenarios.parquet ───────────────────────────────────────────
#
# Schema: stage_id (INT32), scenario_id (INT32), load_id (INT32), value_mw (FLOAT64)
#
# Read by the simulation only (simulation.scenario_source.load = external);
# training keeps generated load. One row per (stage, simulation scenario, load),
# covering every stage and every simulation scenario. Values sit around each
# load mean with fractional offsets, deterministic by construction.

OFFSETS_MW = [-2.75, 1.5, 3.25, -0.5]  # per scenario_id
STAGE_SHIFT_MW = [0.0, 0.625, -1.125]  # per stage_id

ext_rows = [
    (s, k, ld, LOAD_STATS[ld][0] + OFFSETS_MW[k] * (1.0 + 0.5 * ld) + STAGE_SHIFT_MW[s])
    for s in STAGE_IDS
    for k in range(NUM_SIMULATION_SCENARIOS)
    for ld in LOAD_IDS
]

ext_schema = pa.schema(
    [
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("scenario_id", pa.int32(), nullable=False),
        pa.field("load_id", pa.int32(), nullable=False),
        pa.field("value_mw", pa.float64(), nullable=False),
    ]
)

write(
    pa.table(
        {
            "stage_id": pa.array([r[0] for r in ext_rows], type=pa.int32()),
            "scenario_id": pa.array([r[1] for r in ext_rows], type=pa.int32()),
            "load_id": pa.array([r[2] for r in ext_rows], type=pa.int32()),
            "value_mw": pa.array([r[3] for r in ext_rows], type=pa.float64()),
        },
        schema=ext_schema,
    ),
    "external_load_scenarios.parquet",
)

print("done.")
