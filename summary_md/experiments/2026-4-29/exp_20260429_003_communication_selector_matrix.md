# exp_20260429_003_communication_selector_matrix

## Purpose

Run the first fleet-scenario x degradation-scenario matrix for the pair-level
communication-aware `B3_TUNED` selector.

This experiment checks whether `B3_TUNED` remains a candidate solution after
adding:

- degradation-specific semantic gain
- A2A distance/rate/RTT transmission delay
- front/back queue delay
- proposal-rich metadata payload cost

## Setup

Fleet scenarios:

```text
configs/fleet_scenarios/semantic_comm_three_uav_back_queue_tradeoff.json
configs/fleet_scenarios/three_uav_near_idle_vs_far_busy_no_a4.json
configs/fleet_scenarios/three_uav_far_medium_link_no_a4.json
configs/fleet_scenarios/three_uav_far_poor_link_no_a4.json
```

Degradation scenarios:

```text
clean
blur_heavy
dark_heavy
downscale_0.25
fog
occlusion
mixed
```

Inputs:

```text
outputs/communication_selector/20260429_visdrone_b3_tuned/communication_cost_quality_bank.csv
outputs/swarm_selection/performance_bank.csv
```

Selector:

```text
action_id = B3_TUNED
pair_mode = all_directed
lambda_latency = 0.0002
lambda_payload = 0.0000005
```

## Command

```bash
python scripts/run_communication_selection_matrix.py
```

## Output

```text
outputs/communication_selector/matrix_20260429_b3_tuned/
```

Files:

- `matrix_pair_candidates.csv`
- `matrix_selection_summary.csv`
- `trigger_summary_by_degradation.csv`
- `trigger_summary_by_fleet.csv`
- `selected_back_distribution.csv`

## Matrix Size

```text
fleet_scenarios = 4
degradation_scenarios = 7
selection_rows = 28
candidate_rows = 140
trigger_count = 17 / 28
```

## Trigger Summary by Degradation

| Degradation | Selection Count | Trigger Count | Trigger Rate | Mean Selected Utility |
| --- | ---: | ---: | ---: | ---: |
| clean | 4 | 4 | 1.000000 | 0.002757 |
| blur_heavy | 4 | 0 | 0.000000 | 0.000000 |
| dark_heavy | 4 | 1 | 0.250000 | 0.000009 |
| downscale_0.25 | 4 | 4 | 1.000000 | 0.012102 |
| fog | 4 | 0 | 0.000000 | 0.000000 |
| occlusion | 4 | 4 | 1.000000 | 0.020897 |
| mixed | 4 | 4 | 1.000000 | 0.003503 |

## Trigger Summary by Fleet Scenario

| Fleet Scenario | Selection Count | Trigger Count | Trigger Rate | Mean Selected Utility |
| --- | ---: | ---: | ---: | ---: |
| `semantic_comm_three_uav_back_queue_tradeoff` | 7 | 4 | 0.571429 | 0.005571 |
| `three_uav_far_medium_link_no_a4` | 7 | 4 | 0.571429 | 0.005607 |
| `three_uav_far_poor_link_no_a4` | 7 | 4 | 0.571429 | 0.005532 |
| `three_uav_near_idle_vs_far_busy_no_a4` | 7 | 5 | 0.714286 | 0.005728 |

## Key Per-Scenario Decisions

Stable trigger cases:

- `occlusion`: triggers `B3_TUNED` in all 4 fleet scenarios
- `downscale_0.25`: triggers `B3_TUNED` in all 4 fleet scenarios
- `mixed`: triggers `B3_TUNED` in all 4 fleet scenarios
- `clean`: triggers under the current light-cost setting, but utilities are
  small and therefore cost-sensitive

Stable rejection cases:

- `fog`: rejects `B3_TUNED` in all 4 fleet scenarios
- `blur_heavy`: rejects `B3_TUNED` in all 4 fleet scenarios

Borderline case:

- `dark_heavy`: triggers only in `three_uav_near_idle_vs_far_busy_no_a4`, with
  very small utility (`0.000035`); this is effectively cost-sensitive.

## Queue/Link Trade-Off

The dedicated queue-tradeoff fleet scenario preserves the expected behavior:

| Degradation | Selected Action | Selected Back UAV | Utility |
| --- | --- | --- | ---: |
| clean | B3_TUNED | `uav_back_far_idle` | 0.002691 |
| blur_heavy | none | none | 0.000000 |
| dark_heavy | none | none | 0.000000 |
| downscale_0.25 | B3_TUNED | `uav_back_far_idle` | 0.012036 |
| fog | none | none | 0.000000 |
| occlusion | B3_TUNED | `uav_back_far_idle` | 0.020832 |
| mixed | B3_TUNED | `uav_back_far_idle` | 0.003436 |

For `occlusion`, the closer busy back UAV has a faster A2A link but loses to the
farther idle back UAV because of queue delay:

| Pair | Tx ms | Back Queue ms | Pair Extra Latency ms | Utility |
| --- | ---: | ---: | ---: | ---: |
| `front -> close_busy_back` | 6.598098 | 27.341466 | 45.828004 | 0.015620 |
| `front -> far_idle_back` | 7.882498 | 0.000000 | 19.770938 | 0.020832 |

## Interpretation

The matrix supports the current framing:

> `B3_TUNED` is a candidate semantic-collaboration action, not an always-on
> mode. It is selected when degradation-specific perception gain outweighs A2A
> transmission delay, queueing delay, and payload cost.

The current light-cost selector finds `B3_TUNED` useful in occlusion,
downscale, mixed, and clean conditions, rejects it for fog and blur-heavy, and
treats dark-heavy as borderline.

## Caveats

- This is still a one-step contextual selector, not MARL.
- Semantic gain is still looked up from scenario-level `B3_TUNED - B0` deltas,
  not predicted from image features.
- The existing three non-demo fleet scenarios currently have static
  `occupancy_state = 0`; queue effects appear mainly in the dedicated
  queue-tradeoff scenario.
- A follow-up Monte Carlo occupancy scan is needed to quantify trigger
  robustness under `occupancy_probs`.

## Decision

Use this matrix as the first systems-level evidence that `B3_TUNED` can be
selected conditionally under communication and queue constraints.

## Next Actions

- [ ] Add Monte Carlo occupancy sampling over `occupancy_probs`.
- [ ] Run lambda sensitivity over stricter latency/payload budgets.
- [ ] Replace scenario-label semantic gain lookup with a learned gain predictor.
