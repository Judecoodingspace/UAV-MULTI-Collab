# exp_20260517_001_finite_lookahead_rolling_scheduler

## Purpose

Test whether a finite-lookahead rolling scheduler can improve over the current
myopic `rolling_min_cost_flow` baseline.

The prior rolling experiment showed that reset/static MCF is too optimistic
when back queues carry residual service into later steps. It also showed that
myopic rolling MCF and rolling capacity-aware greedy are close, because both
only optimize the current decision step. This experiment adds a conservative
forecast over future request opportunities.

## Hypothesis

A short lookahead window should improve horizon utility under queue pressure by
discouraging low-value current work from occupying back UAVs that are likely to
be valuable in the next few steps.

The expected benefit should be strongest under moderate or high offered load.
It may hurt low-load cases where queue reservation is unnecessary.

## Setup

- Device: CPU/system simulation only; no YOLO inference rerun.
- CUDA / torch: not required.
- Source communication banks:
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b3_tuned/communication_cost_quality_bank.csv`
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b2_recall/communication_cost_quality_bank.csv`
- Actions: `B3_TUNED`, `B2_RECALL`
- B2 guard: `B2_RECALL` requires `delta_precision >= -0.12`
- Front counts: `4`, `8`, `12`
- Back counts: `2`, `4`
- Back capacity: `1`, `2`
- Arrival probability: `0.50`, `0.75`
- Deadline: `60 ms`, `120 ms`
- Payload budget: `6500 bytes`
- Steps: `50`
- Step size: `10 ms`
- Seeds: `11`, `23`, `37`
- Lookahead steps: `2`, `3`, `5`
- Lookahead pressure weights: `0.005`, `0.010`, `0.020`
- Algorithms:
  - `rolling_min_cost_flow`
  - `rolling_lookahead_min_cost_flow`

## Command

```bash
python scripts/run_multi_front_rolling_horizon_scenario.py \
  --front-count 4 8 12 \
  --back-count 2 4 \
  --back-capacity 1 2 \
  --arrival-prob 0.5 0.75 \
  --deadline-ms 60 120 \
  --payload-budget-bytes 6500 \
  --steps 50 \
  --step-ms 10 \
  --seed 11 23 37 \
  --algorithm rolling_min_cost_flow rolling_lookahead_min_cost_flow \
  --lookahead-steps 2 3 5 \
  --lookahead-pressure-weight 0.005 0.010 0.020 \
  --skip-step-detail \
  --skip-request-detail \
  --output-dir outputs/communication_selector/exp_20260517_001_finite_lookahead_rolling_scheduler_narrow
```

## Output

```text
outputs/communication_selector/exp_20260517_001_finite_lookahead_rolling_scheduler_narrow/
```

Key files:

```text
rolling_algorithm_summary.csv
rolling_queue_summary.csv
rolling_comparison_summary.csv
rolling_load_summary.csv
rolling_run_config.json
```

Per-step and per-request detail were intentionally skipped for this first
parameter sweep to keep the formal output compact. Re-run without
`--skip-step-detail --skip-request-detail` for a selected configuration if
debug detail is needed.

## Key Metrics

Overall across all lookahead parameter settings:

| Algorithm | Rows | Mean Accepted | Mean Deadline Miss | Mean Latency ms | Mean Utility |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rolling_min_cost_flow` | 1296 | 83.264 | 0.588400 | 62.591 | 1.568446 |
| `rolling_lookahead_min_cost_flow` | 1296 | 82.625 | 0.593250 | 61.509 | 1.607283 |

Best parameter setting:

```text
lookahead_steps=5
lookahead_pressure_weight=0.020
```

| Algorithm | Rows | Mean Accepted | Mean Deadline Miss | Mean Latency ms | Mean Utility |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rolling_min_cost_flow` | 144 | 83.264 | 0.588400 | 62.591 | 1.568446 |
| `rolling_lookahead_min_cost_flow` | 144 | 81.222 | 0.604567 | 59.494 | 1.664767 |

Parameter sweep deltas versus `rolling_min_cost_flow`:

| Lookahead Steps | Pressure Weight | Mean Utility Gain | Relative Gain | Deadline Miss Gap |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.005 | 0.009459 | 0.0060 | 0.000298 |
| 2 | 0.010 | 0.021988 | 0.0140 | 0.001029 |
| 2 | 0.020 | 0.057294 | 0.0365 | 0.009139 |
| 3 | 0.005 | 0.011517 | 0.0073 | 0.000369 |
| 3 | 0.010 | 0.027719 | 0.0177 | 0.001448 |
| 3 | 0.020 | 0.071586 | 0.0456 | 0.012470 |
| 5 | 0.005 | 0.015592 | 0.0099 | 0.000724 |
| 5 | 0.010 | 0.038054 | 0.0243 | 0.002002 |
| 5 | 0.020 | 0.096321 | 0.0614 | 0.016167 |

Load-dependent deltas:

| Offered Load | Mean Utility Gain | Relative Gain | Deadline Miss Gap |
| ---: | ---: | ---: | ---: |
| 0.250 | -0.002822 | -0.0018 | 0.033557 |
| 0.375 | 0.019920 | 0.0091 | 0.005427 |
| 0.500 | 0.021631 | 0.0140 | 0.014955 |
| 0.750 | 0.060867 | 0.0336 | 0.003130 |
| 1.000 | 0.039844 | 0.0294 | 0.004099 |
| 1.125 | 0.056771 | 0.0252 | -0.001144 |
| 1.500 | 0.054058 | 0.0364 | 0.001611 |
| 2.000 | 0.051817 | 0.0494 | 0.000991 |
| 2.250 | 0.029559 | 0.0168 | -0.000572 |
| 3.000 | 0.023370 | 0.0197 | 0.000482 |
| 4.500 | 0.002347 | 0.0018 | 0.000000 |

## Interpretation

Finite lookahead is useful, but only as a queue-pressure-aware policy, not as
an always-better replacement for myopic MCF.

The best tested setting, `lookahead_steps=5` and
`lookahead_pressure_weight=0.020`, passes the planned aggregate decision rule:
relative utility gain is `+6.14%`, while deadline miss increases by `+0.016167`,
which is below the planned `+0.02` tolerance.

The low-load region is the caveat. At offered load `0.25`, lookahead slightly
reduces utility and increases deadline miss. This supports using lookahead only
when the scheduler detects meaningful queue pressure, for example
`offered_load >= 0.5` or a nonzero residual-queue threshold.

## Failed Attempts / Caveats

- An initial full grid with all default arrival/load combinations and nine
  lookahead parameter settings was stopped because it was too large for an
  interactive run.
- The accepted formal run is a narrow queue-pressure matrix, not the full
  previous `exp_20260514_004` grid.
- The lookahead forecast is deterministic and conservative. It does not know
  future Bernoulli arrivals; it estimates future back pressure from the
  degradation pattern and front/back candidate bank.
- Per-step and per-request detail were skipped in the formal output to keep the
  result compact.
- No CUDA inference was run.

## Tests

```bash
python -m py_compile src/swarm_selection/rolling_assignment.py scripts/run_multi_front_rolling_horizon_scenario.py
python -m unittest discover -s tests -p 'test_rolling_assignment.py'
env YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests
```

All tests passed: `77` tests. The full test run emitted expected Jetson
sandbox CUDA/EGL warnings, but completed successfully.

## Decision

Accepted as a positive first finite-lookahead scheduler result.

Use `rolling_lookahead_min_cost_flow` as the next queue-pressure-aware
scheduling baseline in congested regimes. Do not replace myopic
`rolling_min_cost_flow` unconditionally; low-load cases should keep the simpler
myopic policy.

## Next Actions

- [ ] Add a load/residual guard that enables lookahead only when offered load or
      residual queue pressure is high enough.
- [ ] Re-run one selected debug configuration without skipped detail to inspect
      which requests are deferred or dropped by lookahead.
- [ ] Add aging or priority so lookahead does not starve old low-value requests.
- [ ] Consider using predicted per-image semantic gain instead of deterministic
      degradation-pattern forecasts.
