"""
Generate Parquet scenario files for the d45-travel-time-mixed-calendar case
(the mixed-calendar depth-3 counterexample).

Run with: uv tool run --with pyarrow -- python3 generate_parquet.py

Produces:
  - inflow_seasonal_stats.parquet
  - ../system/load_series.parquet

Determinism: std_m3s = 0.0 on every row and the load is a fixed series, so each
realized inflow/load equals its given value exactly (no per-opening noise) and
the simulated trajectory is bit-reproducible.

Topology
========
Cascade U (id 0) -> J (id 1): U carries travel_time_hours = 360.0 on its arc to
J. The calendar is one 720 h monthly stage followed by three 168 h weekly
stages, so the monthly anchor's arrival window [360, 1080) reaches three
stages ahead (the depth-3 counterexample the closed-form ceiling
`ceil(360/720) = 1` would get wrong). Both hydros have zero natural inflow:
the exercise is driven by U's 100 hm3 initial storage delayed through the
in-transit bucket, not by any inflow signal. Demand is a flat 1 MW at every
bus/stage, carried by one thermal at 10 $/MWh.
"""

import os
import pyarrow as pa
import pyarrow.parquet as pq

script_dir = os.path.dirname(os.path.abspath(__file__))

N_STAGES = 4

# ── inflow_seasonal_stats.parquet ─────────────────────────────────────────────
#
# Schema: hydro_id INT32, stage_id INT32, mean_m3s FLOAT64, std_m3s FLOAT64
#
# Zero inflow for both hydros at every stage: the case is driven entirely by
# U's initial storage and the travel-time bucket, not by any inflow signal.
inflow_hydro_ids = []
inflow_stage_ids = []
inflow_mean_m3s = []
inflow_std_m3s = []
for hydro_id in (0, 1):
    for stage_id in range(N_STAGES):
        inflow_hydro_ids.append(hydro_id)
        inflow_stage_ids.append(stage_id)
        inflow_mean_m3s.append(0.0)
        inflow_std_m3s.append(0.0)

inflow_schema = pa.schema(
    [
        pa.field("hydro_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("mean_m3s", pa.float64(), nullable=False),
        pa.field("std_m3s", pa.float64(), nullable=False),
    ]
)

inflow_table = pa.table(
    {
        "hydro_id": pa.array(inflow_hydro_ids, type=pa.int32()),
        "stage_id": pa.array(inflow_stage_ids, type=pa.int32()),
        "mean_m3s": pa.array(inflow_mean_m3s, type=pa.float64()),
        "std_m3s": pa.array(inflow_std_m3s, type=pa.float64()),
    },
    schema=inflow_schema,
)

inflow_path = os.path.join(script_dir, "inflow_seasonal_stats.parquet")
pq.write_table(inflow_table, inflow_path, compression="zstd")
print(f"wrote {len(inflow_table)} rows -> {inflow_path}")

# ── ../system/load_series.parquet ─────────────────────────────────────────────
#
# Schema: load_id INT32, stage_id INT32, value_mw FLOAT64
#
# One load (id 0, on bus 0); flat 1 MW at every stage regardless of stage
# length, ample relative to whatever the cascade can deliver, so hydro never
# oversupplies a stage.
load_ids = [0] * N_STAGES
load_stage_ids = list(range(N_STAGES))
load_value_mw = [1.0] * N_STAGES

load_schema = pa.schema(
    [
        pa.field("load_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("value_mw", pa.float64(), nullable=False),
    ]
)

load_table = pa.table(
    {
        "load_id": pa.array(load_ids, type=pa.int32()),
        "stage_id": pa.array(load_stage_ids, type=pa.int32()),
        "value_mw": pa.array(load_value_mw, type=pa.float64()),
    },
    schema=load_schema,
)

system_dir = os.path.join(os.path.dirname(script_dir), "system")
os.makedirs(system_dir, exist_ok=True)
load_path = os.path.join(system_dir, "load_series.parquet")
pq.write_table(load_table, load_path, compression="zstd")
print(f"wrote {len(load_table)} rows -> {load_path}")

print("done.")
