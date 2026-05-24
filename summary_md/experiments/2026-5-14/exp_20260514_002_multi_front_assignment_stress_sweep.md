# exp_20260514_002_multi_front_assignment_stress_sweep

## Purpose

Map when independent greedy fails under multi-front / multi-back contention, and
measure the range where `capacity_aware_greedy` stays close to the
`global_matching` oracle.

This extends `exp_20260514_001`, which showed one concrete greedy failure case,
into a parameter sweep over fleet size and resource limits.

## Hypothesis

Independent greedy should fail whenever shared back capacity, payload budget, or
deadline constraints are tight. `capacity_aware_greedy` should avoid hard
violations and stay close to global matching except in cases where extra spare
capacity makes route/action combinations more subtle.

## Setup

- Device: CPU/system simulation only; no YOLO inference rerun.
- Source communication banks:
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b3_tuned/communication_cost_quality_bank.csv`
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b2_recall/communication_cost_quality_bank.csv`
- Actions: `B3_TUNED`, `B2_RECALL`
- B2 guard: `B2_RECALL` requires `delta_precision >= -0.12`.
- Algorithms:
  - `independent_greedy`
  - `capacity_aware_greedy`
  - `global_matching`
- Sweep grid:
  - front count: `2, 3, 4, 5`
  - back count: `1, 2, 3`
  - per-back capacity: `1, 2`
  - deadline: `35, 60, 90 ms`
  - per-back payload budget: `4000, 6500, 10000 bytes`
- Total configurations: `216`.

## Command

```bash
python scripts/run_multi_front_assignment_stress_sweep.py \
  --output-dir outputs/communication_selector/exp_20260514_002_multi_front_assignment_stress_sweep
```

## Output

```text
outputs/communication_selector/exp_20260514_002_multi_front_assignment_stress_sweep/
```

Key files:

```text
stress_sweep_algorithm_summary.csv
stress_sweep_comparison.csv
stress_sweep_front_back_summary.csv
stress_sweep_load_ratio_summary.csv
stress_sweep_load_ratio_plot.svg
```

## Key Metrics

Overall:

| Metric | Value |
| --- | ---: |
| Configurations | 216 |
| Algorithm rows | 648 |
| Independent failure rate | 0.972222 |
| Capacity-aware close-to-global rate | 0.953704 |
| Mean independent valid regret | 0.009794 |
| Mean capacity-aware regret | 0.000148 |
| Mean independent capacity violations | 1.750000 |
| Mean independent deadline misses | 0.916667 |
| Mean independent payload violations | 1.916667 |

`valid regret` counts only non-violating independent assignments. This avoids
the misleading case where independent greedy appears to have high utility only
because it counted infeasible assignments.

Grouped by front count:

| Fronts | Cases | Independent Failure Rate | Capacity Close Rate | Mean Independent Valid Regret | Mean Capacity Regret |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 54 | 0.889 | 0.926 | 0.00755 | 0.00027 |
| 3 | 54 | 1.000 | 0.963 | 0.01054 | 0.00015 |
| 4 | 54 | 1.000 | 0.963 | 0.01054 | 0.00008 |
| 5 | 54 | 1.000 | 0.963 | 0.01054 | 0.00008 |

Grouped by payload budget:

| Payload Budget Bytes | Cases | Independent Failure Rate | Capacity Close Rate | Mean Independent Valid Regret | Mean Capacity Regret |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4000 | 72 | 1.000 | 1.000 | 0.00000 | 0.00000 |
| 6500 | 72 | 1.000 | 1.000 | 0.01614 | 0.00004 |
| 10000 | 72 | 0.917 | 0.861 | 0.01324 | 0.00040 |

Grouped by deadline:

| Deadline ms | Cases | Independent Failure Rate | Capacity Close Rate | Mean Independent Valid Regret | Mean Capacity Regret |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 35 | 72 | 1.000 | 1.000 | 0.01076 | 0.00003 |
| 60 | 72 | 0.958 | 0.931 | 0.00931 | 0.00021 |
| 90 | 72 | 0.958 | 0.931 | 0.00931 | 0.00021 |

## Interpretation

Independent greedy fails across almost the entire sweep. Only `6 / 216`
configurations had no independent hard violation. Those cases all had only two
front requests, per-back capacity `2`, relaxed deadline `>=60 ms`, and payload
budget `10000 bytes`.

The failure boundary is not only load ratio. Even low load-ratio cases can fail
when payload budget or deadline is tight. This matters for the paper claim:
multi-agent assignment needs explicit resource constraints, not only a front to
back nearest/best-pair score.

`capacity_aware_greedy` is close to global matching in `206 / 216`
configurations using the absolute regret threshold `0.001`. The remaining
`10` not-close cases occur in relaxed-resource settings, mainly payload budget
`10000`, deadline `60/90 ms`, and back capacity `2`. In these cases there is
enough spare capacity that a local greedy ordering can choose a slightly
suboptimal route/action combination even without hard violations.

## Decision

Accepted as the first stress sweep.

- Keep `independent_greedy` only as a failure baseline.
- Use `capacity_aware_greedy` as the practical baseline.
- Use `global_matching` as the small-scenario oracle.
- Add min-cost flow or ILP before scaling beyond small exhaustive scenarios.

## Tests

```bash
python -m py_compile scripts/run_multi_front_assignment_stress_sweep.py
env YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests
```

All tests passed: `66` tests. The full test run emitted Jetson sandbox CUDA/EGL
warnings, but completed successfully.

## Failed Attempts / Caveats

- `matplotlib` was unavailable because the environment lacked `cycler`; the
  load-ratio SVG plot was generated with a small stdlib-only SVG writer.
- This is still a synthetic static assignment sweep, not rolling-horizon
  scheduling.
- The global oracle is exhaustive and should be replaced by min-cost flow or
  ILP for larger scenarios.
- Current synthetic degradation sequence is fixed:
  `occlusion, mixed, downscale_0.25, clean, dark_heavy, occlusion`.

## Next Actions

- [ ] Add min-cost flow or ILP assignment for larger UAV counts.
- [ ] Add rolling-horizon arrivals so back queues evolve across time.
- [ ] Sweep action guard thresholds for `B2_RECALL` under assignment pressure.
- [ ] Connect image-level gain predictors to each front request instead of
      fixed scenario labels.
