# exp_20260509_001_dronevehicle_budgeted_feature_gate_n300

## Purpose

Stabilize the DroneVehicle image-level semantic-fusion trigger after
`exp_20260508_003` showed positive utility but remaining trigger-discipline
risk.

This experiment keeps the compact predictor framing:

```text
features -> B2/B3 utility regression -> budget-constrained action selection
```

and adds:

- richer detection/proposal distribution features
- false-trigger-constrained threshold selection
- hard top-k budget evaluation
- compact latent feature group `HC`

## Hypothesis

The hard top-k and false-trigger-constrained policies should reduce over-trigger
relative to unrestricted thresholding while preserving most of the `B2_RECALL`
utility. The improved `D` and compact `HC` feature groups may close the gap to
the visual proxy baseline.

## Setup

- Script: `scripts/run_dronevehicle_budgeted_gain_prediction.py`
- Backend root:
  `outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned`
- Scenario: `clean` code path, meaning raw DroneVehicle RGB / no added
  synthetic degradation
- GT: `data/dronevehicle_yolo`, split `val`, class `0`
- Prediction classes merged as vehicle: `3`, `4`, `5`, `8`
- Samples: `300`
- Actions: `none`, `B2_RECALL`, `B3_TUNED`
- Feature groups:
  - `V`: image quality proxy only
  - `D`: B0/B1 detection and proposal-state features, including new score
    quantiles, score bands, and grid-density features
  - `H`: D + raw cached YOLO latent + selected image quality proxy
  - `HC`: D + selected image quality proxy + top-32 calibration-selected latent
    features
- Calibration fractions: `0.05`, `0.10`, `0.20`, `0.40`
- Seeds: `11`, `23`, `37`, `51`, `73`
- Budgets: `0.30`, `0.40`, `0.50`, `0.60`, `0.70`
- Max validation false-trigger rate for constrained policy: `0.35`

Success criteria:

- mean utility >= `0.062`
- oracle capture >= `0.65`
- false trigger rate <= `0.35`
- predictor trigger rate <= `0.70`
- at least `3/5` seeds pass for the selected operating point

## Command

Smoke:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_dronevehicle_budgeted_gain_prediction.py \
  --output-dir outputs/communication_selector/exp_20260509_001_dronevehicle_budgeted_feature_gate_smoke \
  --fractions 0.20 \
  --seeds 11 \
  --budgets 0.50 \
  --feature-groups V D H HC \
  --max-images 30 \
  --max-false-trigger-rate 0.35 \
  --latent-top-k 32
```

Formal n300:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_dronevehicle_budgeted_gain_prediction.py \
  --output-dir outputs/communication_selector/exp_20260509_001_dronevehicle_budgeted_feature_gate_n300 \
  --fractions 0.05 0.10 0.20 0.40 \
  --seeds 11 23 37 51 73 \
  --budgets 0.30 0.40 0.50 0.60 0.70 \
  --feature-groups V D H HC \
  --max-false-trigger-rate 0.35 \
  --latent-top-k 32
```

## Output

```text
outputs/communication_selector/exp_20260509_001_dronevehicle_budgeted_feature_gate_smoke/
outputs/communication_selector/exp_20260509_001_dronevehicle_budgeted_feature_gate_n300/
```

Primary files:

```text
samples.csv
prediction_detail.csv
budget_summary.csv
policy_rank_summary.csv
action_confusion.csv
model_coefficients.csv
config.json
```

## Key Metrics

Best learned policies by aggregate utility:

| Fraction | Budget | Policy | Utility | Capture | Trigger | False Trigger |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.10 | 0.60 | `ridge_V_budgeted` | 0.063456 | 0.700096 | 0.668148 | 0.311852 |
| 0.10 | 0.60 | `ridge_V_false_trigger_constrained` | 0.063444 | 0.699968 | 0.666667 | 0.311111 |
| 0.10 | 0.70 | `ridge_V_hard_topk` | 0.063079 | 0.694645 | 0.700000 | 0.328889 |
| 0.20 | 0.70 | `ridge_V_hard_topk` | 0.062518 | 0.714334 | 0.700000 | 0.312500 |
| 0.10 | 0.70 | `ridge_V_budgeted` | 0.062468 | 0.686883 | 0.685926 | 0.327407 |

Seed-level check for the selected robust operating point:

```text
fraction=0.10, budget=0.70, policy=ridge_V_hard_topk
```

| Seed | Utility | Capture | Trigger | False Trigger | Pass |
| ---: | ---: | ---: | ---: | ---: | --- |
| 11 | 0.062868 | 0.718543 | 0.700000 | 0.314815 | yes |
| 23 | 0.065565 | 0.726330 | 0.700000 | 0.318519 | yes |
| 37 | 0.070597 | 0.737370 | 0.700000 | 0.322222 | yes |
| 51 | 0.065674 | 0.705277 | 0.700000 | 0.300000 | yes |
| 73 | 0.050694 | 0.585706 | 0.700000 | 0.388889 | no |

This gives `4/5` passing seeds.

## Interpretation

The n300 gate is passed. The best stable choice is:

```text
ridge_V_hard_topk, 10% calibration, budget 0.70
```

The old strongest `ridge_V_budgeted` remains the top aggregate-utility row, but
the hard top-k row is more decision-clean because it enforces the test-time
trigger budget exactly and passes `4/5` seeds.

The feature hypothesis is still not confirmed:

- `V` remains the best feature group.
- improved `D` features do not overtake image-quality proxies.
- `HC` is safer than raw high-dimensional `H` in some rows, but it is not the
  best aggregate policy.

## Failed Attempts / Caveats

- The script emitted known sandbox NVIDIA warnings from imported libraries. No
  new detector inference was run for this predictor-only experiment.
- The false-trigger constraint is selected on calibration folds, so held-out
  false-trigger rates can still drift.
- `ridge_V_hard_topk` is a batch-budget evaluation. It is useful for proving
  ranking quality, but an online streaming deployment would still need a
  calibrated threshold or queue-level budget controller.

## Code / Test Changes

Updated:

```text
scripts/run_dronevehicle_budgeted_gain_prediction.py
tests/test_dronevehicle_budgeted_gain_prediction.py
```

Added:

- score quantiles and score-band counts/fractions
- 4x4 grid occupancy/density features
- proposal delta features for the new statistics
- `HC` compact latent feature group
- `ridge_*_false_trigger_constrained`
- `ridge_*_hard_topk`
- output fields for threshold policy, constraint status, and selected latent
  features

Validation:

```bash
python -m py_compile scripts/run_dronevehicle_budgeted_gain_prediction.py scripts/run_backend_review_experiment.py

env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/test_dronevehicle_budgeted_gain_prediction.py \
  tests/test_backend_review.py \
  tests/test_scale_aware_eval.py
```

Result:

```text
16 passed
```

## Decision

Proceed to a full DroneVehicle validation run, but treat the full split as a
fresh validation of the n300 operating point rather than assuming the same
absolute utility threshold will hold.

## Next Actions

- [x] Run full DroneVehicle backend outcome with `B2_RECALL/B3_TUNED`.
- [x] Run full DroneVehicle predictor with `V/D`.
- [ ] Decide whether the final paper table should report hard top-k as an
      oracle-like budgeted ranking probe or as a deployable policy.
