# exp_20260429_005_b2_recall_multi_action_selector

## Purpose

Extend the communication-aware selector from a single `B3_TUNED` collaboration
action to a multi-action semantic communication selector:

```text
none / local_only
B3_TUNED balanced proposal-rich backend augment
B2_RECALL recall-first proposal-rich backend review
```

This experiment does not rerun YOLO inference. It reuses the existing formal
VisDrone `delta_vs_b0.csv` from the tuned backend-fusion matrix.

## Setup

- Source:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/_analysis/delta_vs_b0.csv`
- Fleet scenarios: same 4 scenarios used by `exp_20260429_003`
- Degradation scenarios:
  `clean`, `blur_heavy`, `dark_heavy`, `downscale_0.25`, `fog`,
  `occlusion`, `mixed`
- Actions:
  - `B3_TUNED`: source action `B3`, predicted quality = `delta_f1`
  - `B2_RECALL`: source action `B2`, predicted quality =
    `0.5 * delta_recall + 0.5 * delta_small_recall`
- Utility:

```text
utility =
    predicted_delta_quality
  - precision_penalty_weight * max(0, -delta_precision)
  - lambda_latency * pair_extra_latency_ms
  - lambda_payload * extra_payload_bytes
```

- `precision_penalty_weight = 0.5`
- `lambda_latency = 0.0002`
- `lambda_payload = 0.0000005`
- Monte Carlo occupancy: `500` samples per fleet scenario, seed `123`

## Code Changes

Updated:

```text
src/swarm_selection/communication_selector.py
scripts/build_communication_representation_bank.py
scripts/run_communication_selection_scenario.py
scripts/run_communication_selection_matrix.py
tests/test_communication_selector.py
```

Main changes:

- communication banks now include `delta_precision`
- selector utility supports precision penalty and precision guard
- scenario/matrix runners support multiple bank CSVs and multiple action IDs
- matrix outputs now include selected action distributions

## Commands

Build the updated `B3_TUNED` bank:

```bash
YOLO_CONFIG_DIR=/tmp python scripts/build_communication_representation_bank.py \
  --source-action-id B3 \
  --output-action-id B3_TUNED \
  --output-action-name proposal_rich_backend_augment_tuned \
  --quality-weight-f1 1.0 \
  --quality-weight-precision 0.0 \
  --quality-weight-recall 0.0 \
  --quality-weight-small-recall 0.0 \
  --output-dir outputs/communication_selector/20260429_visdrone_b3_tuned_precision_schema
```

Build the recall-first `B2_RECALL` bank:

```bash
YOLO_CONFIG_DIR=/tmp python scripts/build_communication_representation_bank.py \
  --source-action-id B2 \
  --output-action-id B2_RECALL \
  --output-action-name proposal_rich_backend_review_recall_first \
  --quality-weight-f1 0.0 \
  --quality-weight-precision 0.0 \
  --quality-weight-recall 0.5 \
  --quality-weight-small-recall 0.5 \
  --precision-penalty-weight 0.5 \
  --output-dir outputs/communication_selector/20260429_visdrone_b2_recall_precision_penalty050
```

Run deterministic matrix:

```bash
YOLO_CONFIG_DIR=/tmp python scripts/run_communication_selection_matrix.py \
  --communication-bank-csv \
    outputs/communication_selector/20260429_visdrone_b3_tuned_precision_schema/communication_cost_quality_bank.csv \
    outputs/communication_selector/20260429_visdrone_b2_recall_precision_penalty050/communication_cost_quality_bank.csv \
  --action-id B3_TUNED B2_RECALL \
  --precision-penalty-weight 0.5 \
  --output-dir outputs/communication_selector/matrix_20260429_b3_b2_recall_penalty050
```

Run Monte Carlo occupancy matrix:

```bash
YOLO_CONFIG_DIR=/tmp python scripts/run_communication_selection_matrix.py \
  --communication-bank-csv \
    outputs/communication_selector/20260429_visdrone_b3_tuned_precision_schema/communication_cost_quality_bank.csv \
    outputs/communication_selector/20260429_visdrone_b2_recall_precision_penalty050/communication_cost_quality_bank.csv \
  --action-id B3_TUNED B2_RECALL \
  --precision-penalty-weight 0.5 \
  --monte-carlo-runs 500 \
  --seed 123 \
  --output-dir outputs/communication_selector/matrix_20260429_b3_b2_recall_penalty050_mc500
```

## Output

Banks:

```text
outputs/communication_selector/20260429_visdrone_b3_tuned_precision_schema/
outputs/communication_selector/20260429_visdrone_b2_recall_precision_penalty050/
```

Matrices:

```text
outputs/communication_selector/matrix_20260429_b3_b2_recall_penalty050/
outputs/communication_selector/matrix_20260429_b3_b2_recall_penalty050_mc500/
```

New distribution files:

```text
selected_action_distribution.csv
monte_carlo_selected_action_distribution.csv
```

## B2_RECALL Bank Result

With recall-first quality and `0.5` precision penalty, scenario-only utility
selects `B2_RECALL` in `3 / 7` scenarios:

| Scenario | Delta Precision | Delta Recall | Delta Small Recall | Utility | Selected |
| --- | ---: | ---: | ---: | ---: | --- |
| clean | -0.121062 | +0.058704 | +0.067046 | -0.002256 | no |
| blur_heavy | -0.204517 | +0.070850 | +0.078409 | -0.035377 | no |
| dark_heavy | -0.123699 | +0.058705 | +0.063637 | -0.004813 | no |
| downscale_0.25 | -0.174346 | +0.104251 | +0.119318 | +0.020018 | yes |
| fog | -0.055556 | +0.002025 | +0.002273 | -0.026374 | no |
| occlusion | -0.109270 | +0.092105 | +0.093182 | +0.033823 | yes |
| mixed | -0.063971 | +0.053644 | +0.062500 | +0.021218 | yes |

## Deterministic Matrix Result

```text
selection rows = 28
candidate rows = 280
trigger count = 16 / 28
```

Selected action distribution:

| Action | Count | Fraction |
| --- | ---: | ---: |
| `B2_RECALL` | 12 | 0.428571 |
| `B3_TUNED` | 4 | 0.142857 |
| `none` | 12 | 0.428571 |

By degradation:

| Degradation | Selected Action |
| --- | --- |
| clean | `B3_TUNED` |
| blur_heavy | `none` |
| dark_heavy | `none` |
| downscale_0.25 | `B2_RECALL` |
| fog | `none` |
| occlusion | `B2_RECALL` |
| mixed | `B2_RECALL` |

## Monte Carlo Result

```text
samples = 14000
trigger count = 6980 / 14000
trigger rate = 0.498571
```

Overall selected action distribution:

| Action | Count | Fraction |
| --- | ---: | ---: |
| `B2_RECALL` | 6000 | 0.428571 |
| `B3_TUNED` | 980 | 0.070000 |
| `none` | 7020 | 0.501429 |

Trigger summary by degradation:

| Degradation | Trigger Count / 2000 | Trigger Rate | Mean Selected Utility |
| --- | ---: | ---: | ---: |
| blur_heavy | 0 / 2000 | 0.000000 | 0.000000 |
| clean | 980 / 2000 | 0.490000 | 0.000920 |
| dark_heavy | 0 / 2000 | 0.000000 | 0.000000 |
| downscale_0.25 | 2000 / 2000 | 1.000000 | 0.016081 |
| fog | 0 / 2000 | 0.000000 | 0.000000 |
| mixed | 2000 / 2000 | 1.000000 | 0.017280 |
| occlusion | 2000 / 2000 | 1.000000 | 0.029894 |

## Interpretation

`B2_RECALL` can be introduced as a recall-first semantic communication action,
but only with an explicit precision cost. Without such a cost, its large recall
gain would dominate the utility even in scenarios where the precision drop is
too large for a balanced claim.

With the `0.5` precision penalty:

- `B2_RECALL` becomes the preferred action for `downscale_0.25`, `occlusion`,
  and `mixed`
- `B3_TUNED` remains the balanced action for `clean` when queue/link cost is
  low enough
- `blur_heavy`, `dark_heavy`, and `fog` are rejected under the current utility
- the selector now supports paper framing as action selection among balanced
  and recall-first semantic representations, not just trigger/no-trigger

## Caveats

- This experiment reuses existing `B2` rows from the tuned formal run; it does
  not retune B2-specific backend review thresholds.
- `precision_penalty_weight = 0.5` is a heuristic operating point, not a final
  selected hyperparameter.
- Semantic gain is still scenario-level lookup, not image-level prediction.
- The selector is still one-step contextual selection, not sequential MARL.

## Verification

```bash
YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests -p 'test_communication_selector.py'
```

Result:

```text
Ran 7 tests in 0.001s
OK
```

## Decision

Keep `B2_RECALL` as a recall-first candidate action for the selector. The next
paper-facing table should compare:

- `B3_TUNED`: balanced semantic fusion action
- `B2_RECALL`: recall-first semantic fusion action with precision penalty
- `none`: local-only baseline

## Next Actions

- [ ] Run a small sensitivity sweep over `precision_penalty_weight`.
- [ ] Report selected action distribution by degradation and fleet scenario.
- [ ] Replace scenario-level semantic gain lookup with an image-level gain
      predictor.
