# exp_20260514_003_multi_front_assignment_min_cost_flow

## Purpose

Upgrade the small-scenario exhaustive `global_matching` oracle into a scalable
assignment optimizer for multi-front / multi-back semantic collaboration.

The goal is not to re-prove independent greedy failure. The goal is to test
whether a min-cost-flow optimizer can match exhaustive global matching in small
cases and continue to run in medium-size synthetic fleets.

## Hypothesis

A back-slot min-cost-flow model should closely match exhaustive global matching
when the exhaustive search is still tractable. For larger front/back counts, it
should provide a scalable optimizer baseline without requiring external ILP or
graph-optimization dependencies.

## Setup

- Device: CPU/system simulation only; no YOLO inference rerun.
- Source communication banks:
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b3_tuned/communication_cost_quality_bank.csv`
  - `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/_banks/b2_recall/communication_cost_quality_bank.csv`
- Actions: `B3_TUNED`, `B2_RECALL`
- B2 guard: `B2_RECALL` requires `delta_precision >= -0.12`.
- Algorithms:
  - `capacity_aware_greedy`
  - `global_matching` where exhaustive search is allowed
  - `min_cost_flow`
- Front counts: `2, 3, 4, 5, 6, 8, 10, 12, 16`
- Back counts: `1, 2, 3, 4, 6`
- Back capacity: `1, 2, 3`
- Deadlines: `35, 60, 90 ms`
- Payload budgets: `4000, 6500, 10000 bytes`
- Exhaustive guard:
  - `--max-exhaustive-front-count 5`
  - `--max-exhaustive-combinations 200000`
- Total configurations: `1215`.

## Command

```bash
python scripts/run_multi_front_assignment_stress_sweep.py \
  --algorithm capacity_aware_greedy global_matching min_cost_flow \
  --max-exhaustive-front-count 5 \
  --max-exhaustive-combinations 200000 \
  --front-count 2 3 4 5 6 8 10 12 16 \
  --back-count 1 2 3 4 6 \
  --back-capacity 1 2 3 \
  --deadline-ms 35 60 90 \
  --payload-budget-bytes 4000 6500 10000 \
  --emit-optimizer-reports \
  --output-dir outputs/communication_selector/exp_20260514_003_multi_front_assignment_min_cost_flow
```

## Output

```text
outputs/communication_selector/exp_20260514_003_multi_front_assignment_min_cost_flow/
```

Key files:

```text
stress_sweep_algorithm_summary.csv
stress_sweep_comparison.csv
stress_sweep_front_back_summary.csv
stress_sweep_load_ratio_summary.csv
optimizer_algorithm_summary.csv
optimizer_small_alignment.csv
optimizer_medium_scaling.csv
optimizer_gap_by_constraint.csv
```

## Key Metrics

Overall:

| Metric | Value |
| --- | ---: |
| Configurations | 1215 |
| Algorithm rows | 2970 |
| Small exhaustive-alignment cases | 540 |
| Medium non-exhaustive cases | 675 |
| `min_cost_flow` exact-global rate on small cases | 0.948148 |
| Mean `min_cost_flow` gap vs global on small cases | 0.000011 |
| Max `min_cost_flow` gap vs global on small cases | 0.000209 |
| Mean `min_cost_flow` runtime, all cases | 0.743174 ms |
| Max `min_cost_flow` runtime, all cases | 7.491648 ms |
| Mean `min_cost_flow` runtime, medium cases | 1.019130 ms |
| Max `min_cost_flow` runtime, medium cases | 7.491648 ms |

Runtime by front count:

| Fronts | Cases | Mean MCF Runtime ms | Max MCF Runtime ms | Mean MCF Accepted |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 135 | 0.272616 | 0.671520 | 1.562963 |
| 3 | 135 | 0.369594 | 2.280352 | 1.992593 |
| 4 | 135 | 0.472375 | 1.254368 | 2.259259 |
| 5 | 135 | 0.478337 | 1.288672 | 2.259259 |
| 6 | 135 | 0.558019 | 1.677696 | 2.718519 |
| 8 | 135 | 0.872294 | 2.795680 | 3.170370 |
| 10 | 135 | 1.021785 | 3.719648 | 3.229630 |
| 12 | 135 | 1.128064 | 4.186272 | 3.422222 |
| 16 | 135 | 1.515486 | 7.491648 | 3.577778 |

Gap by constraint bucket:

| Constraint Axis | Bucket | Cases | Exact Global Rate | Mean Gap | Max Gap |
| --- | --- | ---: | ---: | ---: | ---: |
| capacity_load | relaxed | 342 | 0.970760 | 0.000006 | 0.000209 |
| capacity_load | tight | 198 | 0.909091 | 0.000019 | 0.000209 |
| deadline | relaxed | 180 | 0.922222 | 0.000016 | 0.000209 |
| deadline | tight | 180 | 1.000000 | 0.000000 | 0.000000 |
| payload_budget | relaxed | 180 | 0.844444 | 0.000033 | 0.000209 |
| payload_budget | tight | 180 | 1.000000 | 0.000000 | 0.000000 |

## Interpretation

The back-slot `min_cost_flow` optimizer is accepted as the scalable global
optimizer baseline for the current static assignment setting. It aligns with
exhaustive `global_matching` in `512 / 540` small cases, with only `0.000011`
mean utility gap and `0.000209` max utility gap.

The important implementation detail is that the optimizer is not only a plain
back-capacity flow. It creates back service-slot nodes, so the cost of assigning
a request to a later slot includes the expected queue wait. It also filters
slot candidates by deadline and a conservative payload-prefix bound before
solving the flow.

The remaining non-exact cases are tiny-gap cases, concentrated in relaxed
payload/deadline settings. This is expected because exact cumulative payload and
full service-order coupling are still more naturally represented by ILP or a
rolling-horizon scheduler.

## Failed Attempts / Caveats

- The first static back-capacity flow matched exhaustive in only `54.44%` of
  small cases because it could overpack one attractive back UAV and then lose
  assignments during post-check.
- The implemented version was upgraded to a back-slot flow before recording the
  accepted result.
- `min_cost_flow` is still a static single-round optimizer. It does not model
  evolving queues across time steps.
- No external optimization dependency was added.
- No CUDA inference was run; this reused existing communication banks.

## Decision

Accepted as the scalable static assignment optimizer baseline.

Use `min_cost_flow` as the reference optimizer for medium synthetic front/back
counts where exhaustive `global_matching` is too expensive. Keep exhaustive
`global_matching` only for small alignment checks.

## Next Actions

- [ ] Add rolling-horizon arrivals so back queues evolve across time.
- [ ] Add an ILP formulation only if future constraints require exact
      cumulative payload, cross-link conflicts, or multi-step coupling.
- [ ] Connect image-level semantic-gain predictor outputs into per-front
      candidate utilities before assignment.
