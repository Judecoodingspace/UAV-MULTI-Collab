# exp_20260514_001_multi_front_assignment_greedy_failure

## Purpose

Test the next multi-agent step: move from one front UAV choosing one back UAV
to multiple front UAVs competing for multiple back UAVs under shared capacity.

The specific question is whether independent per-front greedy selection remains
valid when several front UAVs try to send proposal-rich semantic metadata to
the same back UAV.

## Hypothesis

Independent greedy will over-select the locally best back UAV and create queue,
payload, or deadline violations. A capacity-aware greedy assignment should
remove the obvious violations, and a small global matching oracle should provide
the reference upper bound.

## Setup

- Device: CPU/system simulation only; no YOLO inference rerun.
- CUDA / torch: not required for this experiment.
- Source backend result:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/_analysis/delta_vs_b0.csv`
- Scenario:
  `configs/fleet_scenarios/semantic_comm_multi_front_contention.json`
- Front requests:
  - `front_north`: `downscale_0.25`
  - `front_east`: `occlusion`
  - `front_south`: `mixed`
  - `front_west`: `clean`
- Back UAVs:
  - `back_shared_fast`, capacity `1`
  - `back_backup_slow`, capacity `1`
- Payload budget: `6500` bytes per back UAV per assignment round.
- Deadline: `60 ms`.
- Actions: `B3_TUNED`, `B2_RECALL`
- B2 guard: `B2_RECALL` requires `delta_precision >= -0.12`.
- Algorithms:
  - `independent_greedy`
  - `capacity_aware_greedy`
  - `global_matching`
- Monte Carlo occupancy runs: `500`, seed `123`.

## Commands

Build `B3_TUNED` bank:

```bash
python scripts/build_communication_representation_bank.py \
  --source-action-id B3 \
  --output-action-id B3_TUNED \
  --output-action-name proposal_rich_backend_augment_tuned \
  --quality-weight-f1 1.0 \
  --quality-weight-precision 0.0 \
  --quality-weight-recall 0.0 \
  --quality-weight-small-recall 0.0 \
  --output-dir outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b3_tuned
```

Build `B2_RECALL` bank:

```bash
python scripts/build_communication_representation_bank.py \
  --source-action-id B2 \
  --output-action-id B2_RECALL \
  --output-action-name proposal_rich_backend_review_recall_first \
  --quality-weight-f1 0.0 \
  --quality-weight-precision 0.0 \
  --quality-weight-recall 0.5 \
  --quality-weight-small-recall 0.5 \
  --precision-penalty-weight 0.5 \
  --output-dir outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b2_recall
```

Run assignment:

```bash
python scripts/run_multi_front_assignment_scenario.py \
  --scenario configs/fleet_scenarios/semantic_comm_multi_front_contention.json \
  --communication-bank-csv \
    outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b3_tuned/communication_cost_quality_bank.csv \
    outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b2_recall/communication_cost_quality_bank.csv \
  --action-id B3_TUNED B2_RECALL \
  --algorithm independent_greedy capacity_aware_greedy global_matching \
  --precision-penalty-weight 0.5 \
  --action-min-delta-precision B2_RECALL=-0.12 \
  --monte-carlo-runs 500 \
  --seed 123 \
  --output-dir outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure
```

## Output

```text
outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/
```

Key files:

```text
assignment_candidate_detail.csv
assignment_selection_detail.csv
assignment_summary.csv
monte_carlo_assignment_summary.csv
monte_carlo_algorithm_summary.csv
assignment_run_config.json
```

## Key Metrics

Deterministic assignment:

| Algorithm | Accepted | Realized Utility | Regret vs Global | Capacity Violations | Deadline Misses | Link/Payload Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent_greedy` | 4 / 4 | 0.044509 | 0.007652 | 3 | 1 | 3 |
| `capacity_aware_greedy` | 2 / 4 | 0.052160 | 0.000000 | 0 | 0 | 0 |
| `global_matching` | 2 / 4 | 0.052160 | 0.000000 | 0 | 0 | 0 |

Deterministic selected assignments:

| Algorithm | Front | Degradation | Back | Action | Realized Utility | Notes |
| --- | --- | --- | --- | --- | ---: | --- |
| `independent_greedy` | `front_north` | `downscale_0.25` | `back_shared_fast` | `B3_TUNED` | 0.012297 | valid first request |
| `independent_greedy` | `front_east` | `occlusion` | `back_shared_fast` | `B2_RECALL` | 0.028829 | over capacity / payload |
| `independent_greedy` | `front_south` | `mixed` | `back_shared_fast` | `B2_RECALL` | 0.012564 | over capacity / payload |
| `independent_greedy` | `front_west` | `clean` | `back_shared_fast` | `B3_TUNED` | -0.009182 | over capacity / payload / deadline |
| `capacity_aware_greedy` | `front_east` | `occlusion` | `back_shared_fast` | `B2_RECALL` | 0.032552 | valid |
| `capacity_aware_greedy` | `front_south` | `mixed` | `back_backup_slow` | `B2_RECALL` | 0.019608 | valid |
| `global_matching` | `front_east` | `occlusion` | `back_shared_fast` | `B2_RECALL` | 0.032552 | valid |
| `global_matching` | `front_south` | `mixed` | `back_backup_slow` | `B2_RECALL` | 0.019608 | valid |

Monte Carlo occupancy aggregate, 500 samples:

| Algorithm | Mean Realized Utility | Mean Accepted | Mean Capacity Violations | Mean Deadline Misses | Mean Regret vs Global |
| --- | ---: | ---: | ---: | ---: | ---: |
| `independent_greedy` | 0.042640 | 3.776 | 2.776 | 1.366 | 0.005289 |
| `capacity_aware_greedy` | 0.047754 | 1.992 | 0.000 | 0.000 | 0.000175 |
| `global_matching` | 0.047928 | 1.994 | 0.000 | 0.000 | 0.000000 |

## Interpretation

This experiment validates the multi-front contention hypothesis. Independent
greedy is not a realistic final algorithm because it lets each front UAV behave
as if it owns the best back UAV. In the deterministic run, every front chose
`back_shared_fast`, causing three capacity violations and one deadline miss.

Capacity-aware greedy matched the global matching oracle in the deterministic
case and remained very close in the Monte Carlo run. This supports using
capacity-aware greedy as the next low-complexity baseline while keeping global
matching as the oracle/reference.

## Failed Attempts / Caveats

- No CUDA inference was run; this is a system-layer simulation over existing
  backend-fusion deltas.
- The scenario uses synthetic front requests and deterministic A2A geometry.
- `global_matching` is exhaustive and suitable only for small scenarios in its
  current implementation.
- `B2_RECALL` is guarded by precision threshold `-0.12`; changing this guard
  changes which front requests are eligible.
- The current queue contention model serializes selected semantic service time
  per back UAV; it is a first scheduling approximation, not a full rolling
  horizon simulator.

## Tests

```bash
python -m py_compile src/swarm_selection/communication_assignment.py scripts/run_multi_front_assignment_scenario.py
python -m json.tool configs/fleet_scenarios/semantic_comm_multi_front_contention.json
python -m unittest discover -s tests -p 'test_communication_assignment.py'
python -m unittest discover -s tests -p 'test_communication_selector.py'
python -m unittest discover -s tests
```

All tests passed. The full test run emitted Jetson sandbox CUDA/EGL warnings,
but completed successfully with `66` tests passing.

## Decision

Accepted as the first multi-front / multi-back assignment baseline.

Report `independent_greedy` as a failure-exposing baseline, not the system
algorithm. Use `capacity_aware_greedy` as the first practical assignment policy
and `global_matching` as the small-scenario oracle.

## Next Actions

- [ ] Add a stress sweep over front count, back count, back capacity, and
      deadline.
- [ ] Add min-cost-flow or ILP implementation for larger scenarios where
      exhaustive global matching is too expensive.
- [ ] Add rolling-horizon arrivals so queue state evolves across time steps.
- [ ] Connect image-level semantic-gain predictors to per-front request
      utilities instead of fixed scenario labels.
