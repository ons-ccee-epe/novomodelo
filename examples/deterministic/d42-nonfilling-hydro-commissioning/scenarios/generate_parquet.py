"""
Generate Parquet scenario files for the d42-nonfilling-hydro-commissioning case.

Run with: uv tool run --with pyarrow -- python3 generate_parquet.py

Produces:
  - inflow_seasonal_stats.parquet
  - ../system/load_series.parquet

Determinism: std_m3s = 0.0 on every row and the load is a fixed series, so each
realized inflow/load equals its given value exactly (no per-opening noise) and
the simulated trajectory is bit-reproducible.

Topology / binding regime
=========================
Three NON-filling hydros (no filling block anywhere):

  - H_new  (id 0): entry_stage_id = 2, downstream = H_down (id 1). Dormant
    (PreFilling reformulation) at stages 0-1, Operating at 2-3.
  - H_down (id 1): no commissioning window, downstream = null (real reservoir
    outlet). Operating at every stage; receives H_new's routed inflow while H_new
    is dormant.
  - H_tail (id 2): entry_stage_id = 2, downstream = null (cascade tail). Dormant
    at 0-1 (its routed inflow exits at the sink), Operating at 2-3.

While H_new is dormant its dam is absent: its turbine/spillage/diversion columns
are pinned [0, 0] and its incremental inflow short-circuits onto H_down's
water-balance row at -zeta (the river flows past the un-built site). H_tail's
inflow has no downstream while dormant, so it is discarded at the sink. H_new and
H_tail carry a large local inflow (40 m3/s) so the routed/discarded volume is far
from zero and the storage trajectory (hence the parity hash) discriminates the
short-circuit reformulation from a naive column-freeze that would trap the water.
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
# Per-(hydro, stage) mean schedule; std is 0.0 everywhere (deterministic).
#
#         stage:    0     1     2     3
# H_new  (0):      40    40    40    40   (dormant 0-1: routed to H_down; large)
# H_down (1):      20    20    20    20   (downstream reservoir, own incremental)
# H_tail (2):      40    40    40    40   (dormant 0-1: discarded at sink; large)
inflow_means = {
    0: [40.0, 40.0, 40.0, 40.0],
    1: [20.0, 20.0, 20.0, 20.0],
    2: [40.0, 40.0, 40.0, 40.0],
}

inflow_hydro_ids = []
inflow_stage_ids = []
inflow_mean_m3s = []
inflow_std_m3s = []
for hydro_id in sorted(inflow_means):
    for stage_id in range(N_STAGES):
        inflow_hydro_ids.append(hydro_id)
        inflow_stage_ids.append(stage_id)
        inflow_mean_m3s.append(inflow_means[hydro_id][stage_id])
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
# One load (id 0, on bus 0); constant 150 MW. Per-block shape comes from the
# static system/load_block_factors.parquet (one FLAT block per stage).
load_ids = [0] * N_STAGES
load_stage_ids = list(range(N_STAGES))
load_value_mw = [150.0] * N_STAGES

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
