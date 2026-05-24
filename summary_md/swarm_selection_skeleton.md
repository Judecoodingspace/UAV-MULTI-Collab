# Swarm Selection Skeleton

## Goal

This skeleton upgrades the project from:

- single sender + single receiver + action selection

to:

- multi-UAV candidate set + action selection over measured phase-2 primitives

The key idea is to **reuse measured phase-2 outputs as a performance bank**, then
run scenario-level selection over:

- `sender_device_id`
- `sender_load_profile`
- `sender_load_kind`
- `network_profile`
- `action_id`

## Current Role After the Research Shift

The active experiment is now the multi-UAV backend semantic fusion study
described in `summary_md/multi_uav_backend_fusion_summary.md`.

This swarm-selection layer should be read as the scenario layer above that
experiment:

- backend fusion answers what representation should be transmitted:
  `bbox_only`, `proposal_all/proposal_rich`, or optional split features
- swarm selection answers which UAV sends it, which UAV/backend receives it, and
  what A2A/A2G link condition applies
- the next integration step is to add `B0/B1/B2/B3` cost-quality records to the
  performance bank, so the selector can choose representation/fusion strategies
  in addition to `A0/A2/A3` execution actions

## Added Layers

### 1. Performance Bank

Script:

```bash
python scripts/build_swarm_performance_bank.py \
  --suite-root /home/nvidia/jetson_split/outputs/phase2_execution_visdrone \
  --suite-root /home/nvidia/jetson_split/outputs/phase2_execution_visdrone_load \
  --gt-csv /home/nvidia/jetson_split/outputs/phase2_execution_visdrone/_analysis/orin_nx_maxn_car_eval.csv \
  --gt-csv /home/nvidia/jetson_split/outputs/phase2_execution_visdrone/_analysis/orin_nx_40w_car_eval.csv \
  --gt-csv /home/nvidia/jetson_split/outputs/phase2_execution_visdrone/_analysis/orin_nx_20w_car_eval.csv \
  --gt-csv /home/nvidia/jetson_split/outputs/phase2_execution_visdrone/_analysis/orin_nx_15w_car_eval.csv \
  --gt-csv /home/nvidia/jetson_split/outputs/phase2_execution_visdrone/_analysis/orin_nx_10w_car_eval.csv \
  --output-csv /home/nvidia/jetson_split/outputs/swarm_selection/performance_bank.csv
```

This builds a reusable primitive table from existing phase-2 experiments.

### 2. Fleet Scenario

Example scenario:

- `configs/fleet_scenarios/three_uav_near_idle_vs_far_busy.json`
- `configs/fleet_scenarios/three_uav_far_medium_link.json`
- `configs/fleet_scenarios/three_uav_far_poor_link.json`

It defines:

- one task location
- one edge location
- altitude-aware geometric link model
- multiple UAV candidates with different compute modes and current load states

The extra examples are useful for stress-testing geometry-driven link mapping:

- `three_uav_far_medium_link`: far UAV maps to `medium`
- `three_uav_far_poor_link`: farthest UAV maps to `poor`, middle UAV maps to `medium`

### 3. Joint Selector

Script:

```bash
python scripts/run_swarm_selection_scenario.py \
  --scenario /home/nvidia/jetson_split/configs/fleet_scenarios/three_uav_near_idle_vs_far_busy.json \
  --performance-bank-csv /home/nvidia/jetson_split/outputs/swarm_selection/performance_bank.csv \
  --output-dir /home/nvidia/jetson_split/outputs/swarm_selection
```

Outputs:

- `candidate_scores.csv`
- `selection_result.json`

## Current Modeling Scope

This is intentionally a minimal skeleton. It currently models:

- multiple UAV candidates
- per-UAV compute mode
- per-UAV current load
- task position
- edge position
- altitude-aware geometric link estimation
- A2G for UAV-to-ground edge and A2A for airborne peers
- geometry-driven `good / medium / poor` link selection
- preference-specific winner selection:
  - `latency-first`
  - `fidelity-first`
  - `balanced`

It does **not** yet model:

- multiple simultaneous tasks
- UAV-to-UAV relaying
- full dynamic LOS/NLOS execution at scenario level
- joint scheduling over time

## Why This Fits the Current Project

This approach avoids rewriting phase-2. Instead:

- phase-2 remains the empirical measurement layer
- swarm selection becomes a new decision layer on top

That makes it much easier to answer questions such as:

`Should the system choose a far but strong and busy UAV, or a nearer but weaker idle UAV?`

It also creates a clean next step:

- keep using measured phase-2 slices as the performance bank
- replace fixed link buckets with geometry-driven A2G/A2A estimates
- later feed the resulting `good / medium / poor + LOS prior` into real proxy runs
