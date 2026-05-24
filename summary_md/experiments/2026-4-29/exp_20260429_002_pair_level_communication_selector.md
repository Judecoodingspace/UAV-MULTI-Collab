# exp_20260429_002_pair_level_communication_selector

## Purpose

Extend the communication-aware `B3_TUNED` selector from scenario-only utility to
front-back UAV pair selection with A2A link and queue-delay costs.

The question is:

> Given one degradation scenario, should the front UAV trigger `B3_TUNED`, and
> if so, which back UAV should receive the proposal-rich metadata?

## Implementation

New shared system-cost module:

```text
src/swarm_selection/system_costs.py
```

New scenario runner:

```text
scripts/run_communication_selection_scenario.py
```

Updated semantic selector logic:

```text
src/swarm_selection/communication_selector.py
```

New demo scenario:

```text
configs/fleet_scenarios/semantic_comm_three_uav_back_queue_tradeoff.json
```

This scenario has one front UAV and two candidate back UAVs:

- `uav_back_close_busy`: closer and faster A2A link, but queued behind full
  YOLO work
- `uav_back_far_idle`: farther and slower A2A link, but no queue delay

## Utility

For each front-back pair:

```text
pair_extra_latency_ms =
    semantic_extra_latency_ms
  + front_to_back_tx_ms(payload, A2A rate/RTT)
  + front_queue_delay_ms
  + back_queue_delay_ms

utility =
    predicted_delta_quality
  - lambda_latency * pair_extra_latency_ms
  - lambda_payload * extra_payload_bytes
```

Current default:

```text
predicted_delta_quality = delta_f1 from B3_TUNED bank
lambda_latency = 0.0002
lambda_payload = 0.0000005
```

## Commands

Occlusion:

```bash
python scripts/run_communication_selection_scenario.py \
  --scenario configs/fleet_scenarios/semantic_comm_three_uav_back_queue_tradeoff.json \
  --degradation-scenario occlusion \
  --pair-mode all_directed \
  --front-uav-id uav_front_task
```

Fog:

```bash
python scripts/run_communication_selection_scenario.py \
  --scenario configs/fleet_scenarios/semantic_comm_three_uav_back_queue_tradeoff.json \
  --degradation-scenario fog \
  --pair-mode all_directed \
  --front-uav-id uav_front_task
```

## Outputs

```text
outputs/communication_selector/scenario_pair_selection/semantic_comm_three_uav_back_queue_tradeoff/occlusion/
outputs/communication_selector/scenario_pair_selection/semantic_comm_three_uav_back_queue_tradeoff/fog/
```

Each contains:

- `communication_pair_candidates.csv`
- `communication_selection_result.json`

## Occlusion Result

The selector chooses the farther idle back UAV, even though the closer busy UAV
has a faster A2A link.

| Pair | A2A Distance m | Rate Mbps | Tx ms | Back Queue ms | Pair Extra Latency ms | Utility | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uav_front_task -> uav_back_close_busy` | 60 | 241.433476 | 6.598098 | 27.341466 | 45.828004 | 0.015620 | no |
| `uav_front_task -> uav_back_far_idle` | 240 | 161.247900 | 7.882498 | 0.000000 | 19.770938 | 0.020832 | yes |

Interpretation:

- link-only selection would prefer the closer UAV
- queue-aware selection prefers the farther idle UAV
- this demonstrates that the current selector is no longer choosing only by
  degradation scenario

## Fog Result

Fog has zero predicted `B3_TUNED` quality gain, so the selector chooses
`none / local_only` even though both pair candidates are feasible.

| Pair | Pair Extra Latency ms | Utility | Trigger |
| --- | ---: | ---: | --- |
| `uav_front_task -> uav_back_close_busy` | 36.925237 | -0.007510 | false |
| `uav_front_task -> uav_back_far_idle` | 10.811021 | -0.002287 | false |

## Interpretation

This is still a one-step contextual selector, not MARL.

However, it now supports the paper-facing system claim:

> In a degraded scene, the system can decide whether to trigger proposal-level
> semantic communication and select the back UAV by weighing predicted
> perception gain against A2A transmission delay, front/back queue delay, and
> payload cost.

## Caveats

- The semantic gain is still looked up from measured scenario-level
  `B3_TUNED - B0` deltas.
- The selector does not yet predict gain from image features.
- Queue state is static for this one-step decision and does not evolve over
  time.
- This should be called a contextual selector baseline, not a multi-agent RL
  policy.

## Decision

Use this pair-level selector as the next systems baseline before introducing any
GNN/bandit/RL method.

## Next Actions

- [ ] Run the pair selector across all degradation scenarios.
- [ ] Add a Monte Carlo occupancy scan using `occupancy_probs`.
- [ ] Add a learned semantic-gain predictor to replace scenario lookup.
