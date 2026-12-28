"""Rebuild the simulator inputs (grid.npz, jobs.parquet) from the CSV files in this folder.

Usage: python load_data.py [output_folder]     (needs numpy, pandas, pyarrow)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "build")


def wide(path):
    return pd.read_csv(os.path.join(HERE, path), index_col=0, float_precision="round_trip")


ci = wide("grid/carbon_intensity_direct.csv.gz")
lca = wide("grid/carbon_intensity_lifecycle.csv.gz")
temp = wide("weather/temperature_2m.csv.gz")
zones = pd.read_csv(os.path.join(HERE, "grid/zones.csv"))
assert list(ci.columns) == list(lca.columns) == list(temp.columns) == list(zones.zone)

jobs = pd.read_csv(os.path.join(HERE, "workload/jobs_7weeks.csv.gz"), float_precision="round_trip")
jobs = jobs.drop(columns="trace_week").rename(columns={
    "job_id": "job", "start_time_s": "start", "duration_min": "dur", "cpu_usage_pct": "cpu",
    "gpu_usage_pct": "gpu", "memory_gb": "mem", "transfer_gb": "bw", "hour_index": "h", "energy_kwh": "kwh"})

os.makedirs(OUT, exist_ok=True)
np.savez(os.path.join(OUT, "grid.npz"), ci=ci.values.T.astype(float), lca=lca.values.T.astype(float),
         temp=temp.values.T.astype(float), zones=list(zones.zone), est=zones.share_estimated.values)
jobs.to_parquet(os.path.join(OUT, "jobs.parquet"))
print(f"{ci.shape[1]} zones x {ci.shape[0]} hours, {len(jobs)} jobs -> {OUT}")
