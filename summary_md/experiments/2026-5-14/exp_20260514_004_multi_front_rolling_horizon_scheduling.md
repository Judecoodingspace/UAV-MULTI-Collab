# exp_20260514_004_multi_front_rolling_horizon_scheduling

## Purpose

Move the assignment model from one static decision round to a rolling-horizon
setting where front UAV requests arrive over time and back UAV service queues
carry residual delay into later steps.

This tests whether the static `min_cost_flow` optimizer remains a good system
model when the same back UAV is reused across consecutive assignment rounds.

## Hypothesis

If request arrivals are slower than semantic service time, static and rolling
assignment should look similar. If arrivals are frequent enough that back-side
service residuals persist, a reset/static optimizer will overestimate accepted
traffic and realized utility. A rolling min-cost-flow policy should expose the
queue pressure and provide the next baseline for multi-step scheduling.

## Setup

- Device: CPU/system simulation only; no YOLO inference rerun.
- CUDA / torch: not required.
- Source backend result:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/_analysis/delta_vs_b0.csv`
- Communication banks:
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b3_tuned/communication_cost_quality_bank.csv`
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b2_recall/communication_cost_quality_bank.csv`
- Synthetic fleet sizes:
  - front count: `4`, `8`, `12`
  - back count: `2`, `4`
  - back capacity: `1`, `2`
- Arrival probability per front per step: `0.25`, `0.50`, `0.75`
- Deadline: `60 ms`, `120 ms`
- Payload budget: `6500`, `10000` bytes
- Steps: `50`
- Formal rolling step size: `10 ms`
- Seeds: `11`, `23`, `37`
- Actions: `B3_TUNED`, `B2_RECALL`
- B2 guard: `B2_RECALL` requires `delta_precision >= -0.12`
- Algorithms:
  - `reset_min_cost_flow`: optimistic reference; queue residual resets every step
  - `rolling_capacity_aware_greedy`: carries queue residual across steps
  - `rolling_min_cost_flow`: myopic per-step min-cost-flow with queue residual

## Commands

Smoke:

```bash
python scripts/run_multi_front_rolling_horizon_scenario.py \
  --front-count 4 \
  --back-count 2 \
  --back-capacity 1 \
  --arrival-prob 0.5 \
  --deadline-ms 60 \
  --payload-budget-bytes 6500 \
  --steps 10 \
  --seed 11 \
  --output-dir outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling_smoke
```

Initial default-step run:

```bash
python scripts/run_multi_front_rolling_horizon_scenario.py
```

Formal queue-pressure run:

```bash
python scripts/run_multi_front_rolling_horizon_scenario.py \
  --step-ms 10 \
  --output-dir outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling_step10
```

## Output

Formal output:

```text
outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling_step10/
```

Key files:

```text
rolling_algorithm_summary.csv
rolling_step_detail.csv
rolling_request_detail.csv
rolling_queue_summary.csv
rolling_comparison_summary.csv
rolling_load_summary.csv
rolling_run_config.json
```

The default `50 ms` run is preserved at:

```text
outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling/
```

## Key Metrics

Formal `10 ms` rolling run, 432 configurations:

| Algorithm | Mean Accepted | Mean Deadline Miss Rate | Mean Response Latency ms | Mean Utility |
| --- | ---: | ---: | ---: | ---: |
| `reset_min_cost_flow` | 116.537 | 0.326075 | 21.193 | 2.730606 |
| `rolling_capacity_aware_greedy` | 76.676 | 0.500595 | 54.823 | 1.444895 |
| `rolling_min_cost_flow` | 76.708 | 0.500505 | 54.402 | 1.449950 |

Queue pressure by offered load:

| Offered Load | Reset Utility | Rolling MCF Utility | Reset Gap | Rolling MCF Deadline Miss |
| ---: | ---: | ---: | ---: | ---: |
| 0.125 | 0.897373 | 0.892177 | 0.005196 | 0.161997 |
| 0.250 | 1.248130 | 1.210327 | 0.037803 | 0.197964 |
| 0.500 | 1.717298 | 1.319239 | 0.398060 | 0.322623 |
| 1.000 | 2.235637 | 1.251824 | 0.983813 | 0.499978 |
| 1.500 | 3.489156 | 1.397464 | 2.091692 | 0.667760 |
| 3.000 | 3.066063 | 1.188432 | 1.877631 | 0.793825 |

Across all 432 configurations:

| Metric | Value |
| --- | ---: |
| Mean reset optimism gap vs rolling MCF | 1.280656 |
| Mean reset deadline-miss underestimation | 0.174430 |
| Mean greedy regret vs rolling MCF | 0.005055 |
| Greedy worse than rolling MCF | 260 / 432 |
| Greedy better than rolling MCF | 172 / 432 |

## Interpretation

The default `50 ms` step run showed almost no difference between reset and
rolling MCF because most B2/B3 service times are shorter than one simulation
step. That is a useful negative control: if the control interval is longer than
the service time, queue residuals disappear before the next decision.

The `10 ms` run is the actual rolling-horizon stress result. It shows that a
reset/static optimizer is too optimistic under frequent arrivals. It accepts
about `116.5` requests on average, while rolling policies accept about `76.7`,
and it underestimates deadline pressure by about `0.174` deadline-miss rate.

`rolling_min_cost_flow` and `rolling_capacity_aware_greedy` are very close in
aggregate. This does not mean MCF is unnecessary; it means the current rolling
MCF is still myopic. It optimizes the current step exactly, then queue residuals
affect later steps. Because it does not plan future arrivals, greedy can beat it
over the full horizon in some cases by making locally less aggressive choices
that leave less future queue pressure.

## Failed Attempts / Caveats

- No CUDA inference was run; this is a system-layer scheduling simulation over
  existing semantic-fusion deltas and communication banks.
- The default `50 ms` run did not create enough cross-step backlog and should
  be treated as a negative control, not the formal queue-pressure result.
- `rolling_min_cost_flow` is a myopic per-step optimizer, not a full
  horizon-optimal scheduler.
- Arrival processes are synthetic Bernoulli arrivals per front per step.
- Back queue residual is modeled as accumulated semantic service plus
  front-to-back transmission time; this is still simpler than a full network
  simulator.
- Payload budget did not strongly change the reported rows because the active
  semantic payloads fit both `6500` and `10000` byte budgets in many cases.

## Tests

```bash
python -m py_compile src/swarm_selection/rolling_assignment.py scripts/run_multi_front_rolling_horizon_scenario.py
python -m unittest discover -s tests -p 'test_rolling_assignment.py'
env YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests
```

All tests passed: `75` tests. The full test run emitted Jetson sandbox
CUDA/EGL warnings, but this experiment does not require CUDA.

## Decision

Accepted as the first rolling-horizon scheduling baseline.

Use `rolling_min_cost_flow` as the current exact per-step optimizer and
`rolling_capacity_aware_greedy` as the low-complexity online baseline. Do not
use `reset_min_cost_flow` as a realistic policy; keep it only as an optimism
baseline that quantifies how much static assignment underestimates queue
pressure.

## Next Actions

- [ ] Add a finite lookahead scheduler that optimizes over 2-5 future steps.
- [ ] Add aging or priority rules so old requests do not starve when high-value
      new requests arrive.
- [ ] Replace synthetic Bernoulli arrivals with traces from image/frame rates.
- [ ] Add heterogeneous back compute rates so service time depends more
      strongly on back UAV device type.
- [ ] Add view-complementarity features to candidate utility before scheduling.
