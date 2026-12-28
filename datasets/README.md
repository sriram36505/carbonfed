# Datasets

Data used in the manuscript *CarbonFed: progressive-filling coordination of carbon-aware workloads across
independently operated data centres*. (The code elsewhere in this repository belongs to an earlier version of the project.)

| File | Content | Size |
|---|---|---|
| `grid/carbon_intensity_direct.csv.gz` | Hourly carbon intensity, direct emissions, gCO2eq/kWh, 2021-2024, 16 zones | 35,064 rows |
| `grid/carbon_intensity_lifecycle.csv.gz` | The same with life-cycle emission factors | 35,064 rows |
| `grid/zones.csv` | Zone names, share of hours marked as estimated by the provider, use in the paper | 16 rows |
| `weather/temperature_2m.csv.gz` | Hourly air temperature at 2 m, degrees C, same zones and hours | 35,064 rows |
| `workload/jobs_7weeks.csv.gz` | GPU-cluster task records from Alibaba's 2020 trace | 162,518 rows |
| `load_data.py` | Rebuilds the simulator inputs (`grid.npz`, `jobs.parquet`) from these files | |

All times are UTC. The paper uses 14 zones; Tokyo (`JP-TK`) and Western India (`IN-WE`) are included but were not used,
because all their values are estimates.

## Workload columns

`job_id`; `start_time_s` (trace clock, seconds); `duration_min`; `cpu_usage_pct` (100 = one core); `gpu_usage_pct`
(100 = one GPU); `memory_gb`; `transfer_gb` (as provided by the benchmark, not used in the paper); `hour_index` (hours since the start of the extract);
`energy_kwh` (our estimate: 10 W per busy core, 300 W per busy GPU); `trace_week` (1-7).

In the paper, trace weeks 1-4 drive the years 2021-2022, week 5 drives 2023 and weeks 6-7 drive the test year 2024.
Deadlines and migratability are **not** in the trace. The simulator assigns them at random with fixed seeds.

## Where the data come from and what we changed

All files were obtained through the DCcluster-Opt / SustainCluster benchmark of Hewlett Packard Enterprise
(<https://github.com/HewlettPackard/sustain-cluster>), which collected them from the original providers.

* **Carbon intensity:** Electricity Maps, <https://portal.electricitymaps.com/datasets>. Changes: yearly files merged into one
  table, any missing hours filled by linear interpolation.
* **Temperature:** Open-Meteo, <https://open-meteo.com>. Same changes.
* **Workload:** Alibaba Cluster Trace Program, `cluster-trace-gpu-v2020`,
  <https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020>. Changes by the benchmark: filtering and formatting.
  Our changes: only the first seven weeks are kept, because the rest of the benchmark's year-long file repeats them; columns
  renamed; `energy_kwh`, `hour_index` and `trace_week` added.

## Licences

The licence of this repository's code does not apply to this folder.

| Data | Licence |
|---|---|
| `grid/` | Open Database License (ODbL) 1.0, <https://opendatacommons.org/licenses/odbl/1-0/>. Source: Electricity Maps. Adapted versions must keep this licence. |
| `weather/` | CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>. Source: Open-Meteo.com |
| `workload/` | CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>. Source: Alibaba Group |

## Please cite the original sources

* Q. Weng et al., "MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters", USENIX NSDI 2022.
* A. Guillen-Perez et al., "DCcluster-Opt: Benchmarking Dynamic Multi-Objective Optimization for Geo-Distributed Data Center Workloads", NeurIPS 2025.
* Electricity Maps, Carbon Intensity Data 2021-2024.
* Open-Meteo, Historical Weather API.
