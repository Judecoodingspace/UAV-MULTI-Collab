# exp_20260509_002_dronevehicle_budgeted_feature_gate_full

## Purpose

Scale the `exp_20260509_001` DroneVehicle predictor result from the first `300`
validation images to the full converted DroneVehicle RGB validation split.

This experiment checks whether the n300 finding remains stable when the backend
outcome table covers all available converted RGB validation images.

## Hypothesis

The full split should preserve positive semantic-fusion opportunity, but the
n300 absolute utility threshold may be too high if the full split contains more
easy or no-gain images.

## Setup

Backend outcome run:

- Script: `scripts/run_backend_review_experiment.py`
- Device: `cuda:0`, Jetson Orin NX, escalated execution because the default
  sandbox hides Jetson GPU device nodes
- Weights: `weights/best.pt`
- Dataset: `data/dronevehicle_yolo`
- Split: `val`
- Images: full split, `1469`
- Scenario argument: `clean`, meaning raw DroneVehicle RGB / no added synthetic
  degradation
- GT class: `0=vehicle`
- Predicted / target classes merged as vehicle: `3`, `4`, `5`, `8`
- Split-feature actions: skipped with `--skip-split`
- Backend actions: `B2_RECALL`, `B3_TUNED`

Predictor run:

- Script: `scripts/run_dronevehicle_budgeted_gain_prediction.py`
- Samples: `1469`
- Feature groups: `V`, `D`
- Calibration fractions: `0.05`, `0.10`, `0.20`, `0.40`
- Seeds: `11`, `23`, `37`, `51`, `73`
- Budgets: `0.30`, `0.40`, `0.50`, `0.60`, `0.70`
- Max validation false-trigger rate for constrained policy: `0.35`

## Commands

Backend full split:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/dronevehicle_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-yolo-dir data/dronevehicle_yolo \
  --gt-split val \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 0 \
  --runs 1 \
  --skip-split \
  --cluster-iou-thres 0.30 \
  --center-dist-diag-factor 0.30 \
  --review-multi-source-score-thres 0.80 \
  --review-min-support-sources 2 \
  --support-bonus-per-extra-source 0.05 \
  --augment-conflict-iou-thres 0.40 \
  --use-b2-recall-action-id \
  --use-b3-tuned-action-id
```

Predictor full split:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_dronevehicle_budgeted_gain_prediction.py \
  --backend-root outputs/backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned \
  --output-dir outputs/communication_selector/exp_20260509_002_dronevehicle_budgeted_feature_gate_full \
  --fractions 0.05 0.10 0.20 0.40 \
  --seeds 11 23 37 51 73 \
  --budgets 0.30 0.40 0.50 0.60 0.70 \
  --feature-groups V D \
  --max-false-trigger-rate 0.35
```

## Output

```text
outputs/backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned/
outputs/communication_selector/exp_20260509_002_dronevehicle_budgeted_feature_gate_full/
```

Backend output summary:

```text
candidate_rows=8814
backend_review_rows=5876
scale_eval_rows=4
skipped_missing_gt=0
```

Predictor output summary:

```text
samples=1469
prediction_detail=1312850 rows
budget_summary=1100 rows
```

## Backend Key Metrics

| Action | F1 | Precision | Recall | Small Recall | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.716549 | 0.862034 | 0.613080 | 0.624816 | 43.597331 | 1425.698434 |
| B1 | 0.716549 | 0.862034 | 0.613080 | 0.624816 | 43.210967 | 1726.883594 |
| B2_RECALL | 0.716934 | 0.770265 | 0.670510 | 0.683944 | 51.680981 | 5518.807352 |
| B3_TUNED | 0.722269 | 0.841435 | 0.632669 | 0.644431 | 51.920540 | 5518.807352 |

Interpretation:

- `B2_RECALL` remains the recall-oriented action:
  `+0.057430` recall and `+0.059128` small recall vs B0.
- `B3_TUNED` remains the balanced augmentation row:
  `+0.005720` F1, `+0.019589` recall, and `+0.019615` small recall vs B0.
- The backend fusion opportunity is real on the full split, but the oracle
  trigger rate is lower than in n300.

## Predictor Key Metrics

Best learned full-split policies by aggregate utility:

| Fraction | Budget | Policy | Utility | Capture | Trigger | False Trigger |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.40 | 0.60 | `ridge_V_budgeted` | 0.035154 | 0.610380 | 0.598184 | 0.319410 |
| 0.40 | 0.60 | `ridge_V_false_trigger_constrained` | 0.035154 | 0.610380 | 0.598184 | 0.319410 |
| 0.40 | 0.60 | `ridge_V_hard_topk` | 0.034839 | 0.604841 | 0.599319 | 0.320545 |
| 0.40 | 0.70 | `ridge_V_budgeted` | 0.034754 | 0.603455 | 0.619069 | 0.335755 |
| 0.40 | 0.70 | `ridge_V_hard_topk` | 0.034668 | 0.601829 | 0.632463 | 0.345289 |

Reference policies at `fraction=0.40`, `budget=0.60`:

| Policy | Utility | Capture | Trigger | False Trigger |
| --- | ---: | ---: | ---: | ---: |
| `oracle_per_image` | 0.057573 | 1.000000 | 0.358683 | 0.000000 |
| `always_b2_recall` | 0.023132 | 0.401163 | 1.000000 | 0.652667 |
| `always_none` | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `always_b3_tuned` | -0.005203 | -0.090511 | 1.000000 | 0.841998 |

Seed-level row for best full policy:

```text
fraction=0.40, budget=0.60, policy=ridge_V_budgeted
```

| Seed | Utility | Capture | Trigger | False Trigger |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 0.037698 | 0.628700 | 0.592509 | 0.303065 |
| 23 | 0.035444 | 0.609195 | 0.581158 | 0.312145 |
| 37 | 0.035042 | 0.607211 | 0.602724 | 0.321226 |
| 51 | 0.033480 | 0.597713 | 0.604994 | 0.325766 |
| 73 | 0.034107 | 0.609077 | 0.609535 | 0.334847 |

## Interpretation

The full split confirms positive external-domain predictor utility, but not the
n300 absolute success threshold.

Main conclusions:

- Full-split oracle utility is only `0.057573`, much lower than the n300 oracle
  utility around `0.09`; therefore the n300 success threshold
  `utility >= 0.062` is not appropriate for full-val acceptance.
- The best learned full-split policy captures about `61%` of oracle utility
  while keeping false-trigger rate near `0.32`.
- It improves strongly over `always_b2_recall`:
  `0.035154` vs `0.023132` utility, with false trigger `0.319410` vs
  `0.652667`.
- `V` remains stronger than `D`; the improved detection/proposal features still
  do not beat image-quality proxy features.
- The constrained threshold rows often match budget-only rows, meaning the
  selected budget threshold already satisfies the validation false-trigger
  constraint in those settings.

## Failed Attempts / Caveats

- Full backend inference required escalated execution to see Jetson CUDA device
  nodes.
- The predictor run printed known sandbox NVIDIA warnings from imported
  libraries, but it did not run detector inference.
- The full predictor pass intentionally skipped `H/HC` because a full latent
  cache was not generated.
- The hard top-k policy is a batch-budget ranking probe, not a streaming online
  trigger by itself.

## Decision

Accept the full split as a positive but more conservative result:

> On full DroneVehicle RGB val, semantic fusion has real recall/F1 opportunity,
> and a budgeted visual-proxy predictor improves over always-B2 while roughly
> halving false triggers. However, the n300 absolute utility threshold does not
> scale because the full split has lower oracle opportunity.

Do not claim that detection/proposal-state features are superior yet.

## Next Actions

- [ ] Use full-split normalized metrics such as percent of oracle utility and
      false-trigger reduction over always-B2 for paper tables.
- [ ] Add lighting/day-night subset labels if available, because full-split
      heterogeneity likely explains the lower oracle opportunity.
- [ ] Decide whether to generate a full latent cache before making any final
      statement about `H/HC`.
