# exp_20260429_008_image_level_gain_prediction

## Purpose

Move from scenario-level semantic-gain lookup toward image-level communication
gain prediction.

Previous selector experiments used one average semantic-gain row per
`degradation_scenario`. This experiment builds per-image labels from
`backend_review_detail.csv` and YOLO GT, then trains lightweight ridge utility
predictors from pre-collaboration B0/B1 detection features.

## Hypothesis

- Image-level features should identify some frames where collaboration is
  useful or harmful inside the same degradation bucket.
- A model without degradation labels should be more deployable, but may be weak
  if B0/B1 detection statistics do not reveal the environmental condition.
- A model with degradation one-hot labels should test whether per-image features
  add value beyond scenario-level lookup.

## Setup

- Device: selector-only / CSV evaluation, no GPU inference rerun
- CUDA / torch: not used by this experiment
- Source backend outputs:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/`
- Source scenario-level delta CSV:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/_analysis/delta_vs_b0.csv`
- GT:
  `data/visdrone_det_yolo/`
- Split:
  `val`
- GT class:
  `3`
- Pred class:
  `3`
- Scenarios:
  `clean`, `blur_heavy`, `dark_heavy`, `downscale_0.25`, `fog`,
  `occlusion`, `mixed`
- Selector utility:
  - `precision_penalty_weight = 0.5`
  - `lambda_latency = 0.0002`
  - `lambda_payload = 0.0000005`
- Image split:
  - `60%` train by `image_name`
  - `20%` validation by `image_name`
  - `20%` test by `image_name`
  - seed `123`
- Ridge alpha validation grid:
  `0.01`, `0.1`, `1.0`, `10.0`, `100.0`

## Why a New Script Was Added

Existing scripts either run backend-review inference or scenario-level
communication selection. They do not build per-image GT labels, train
image-level utility predictors, or compare per-image policies. A new script was
added as the reusable entry point:

```text
scripts/run_image_level_gain_prediction.py
```

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_image_level_gain_prediction.py
```

Equivalent explicit command:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_image_level_gain_prediction.py \
  --backend-root outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100 \
  --gt-yolo-dir data/visdrone_det_yolo \
  --gt-split val \
  --gt-category-id 3 \
  --pred-class-id 3 \
  --precision-penalty-weight 0.5 \
  --lambda-latency 0.0002 \
  --lambda-payload 0.0000005 \
  --test-fraction 0.2 \
  --validation-fraction 0.2 \
  --seed 123 \
  --output-dir outputs/communication_selector/exp_20260429_008_image_level_gain_prediction
```

## Output

```text
outputs/communication_selector/exp_20260429_008_image_level_gain_prediction/
```

Note: this card records the initial detection-feature pilot. The follow-up
visual-state feature run is documented separately in
`summary_md/experiments/2026-4-29/exp_20260429_009_visual_state_features.md` and should be
used for current `img_*` feature results.

Primary files:

```text
config.json
image_level_samples.csv
policy_summary.csv
policy_by_degradation.csv
policy_selection_detail.csv
ridge_feature_weights.csv
```

## Key Metrics

Samples:

```text
total = 700
train = 420
validation = 140
test = 140
```

Validation-selected ridge alpha:

| Model | Selected Alpha | Validation Mean Utility |
| --- | ---: | ---: |
| `image_ridge_no_scenario` | 100.0 | 0.012452 |
| `image_ridge_with_scenario` | 100.0 | 0.011084 |

Test-set policy summary:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `always_none` | 0.000000 | 0.000000 | 0.707143 | 0.000000 |
| `always_b2_recall` | 0.006943 | 0.201978 | 0.242857 | 1.000000 |
| `always_b3_tuned` | 0.001439 | 0.041870 | 0.050000 | 1.000000 |
| `global_mean_utility` | 0.006943 | 0.201978 | 0.242857 | 1.000000 |
| `scenario_bank_lookup` | 0.010535 | 0.306476 | 0.514286 | 0.571429 |
| `scenario_train_mean_lookup` | 0.007085 | 0.206105 | 0.300000 | 0.857143 |
| `image_ridge_no_scenario` | 0.009918 | 0.288510 | 0.442857 | 0.685714 |
| `image_ridge_with_scenario` | 0.013273 | 0.386110 | 0.378571 | 0.750000 |
| `oracle_per_image` | 0.034375 | 1.000000 | 1.000000 | 0.292857 |

## Interpretation

This is a partial-positive result:

- Per-image oracle has much higher headroom than scenario-level selection:
  `0.034375` mean utility vs `0.010535` for the formal scenario bank.
- `image_ridge_with_scenario` improves over formal `scenario_bank_lookup`
  (`0.013273` vs `0.010535` mean utility), so per-image features add value when
  the degradation state is available or estimated.
- `image_ridge_no_scenario` improves over global/always baselines but does not
  beat the formal scenario bank (`0.009918` vs `0.010535` mean utility).
- The no-scenario result means B0/B1 detection statistics alone are not enough
  to fully replace degradation-state knowledge in this pilot.
- The large oracle gap shows that image-level selection is worth pursuing, but
  the next model needs better online state features.

The main conclusion is not that the current ridge model is final. The useful
conclusion is that scenario-level lookup leaves substantial per-image utility on
the table, and image-level prediction can recover part of it once it sees
degradation/state information.

## Failed Attempts / Caveats

- This experiment reused existing backend-review outputs and did not rerun YOLO
  inference.
- The model is intentionally simple ridge regression. It is a pilot, not the
  final learned selector.
- Features are mostly B0/B1 detection statistics. They do not yet include
  explicit online image-quality features such as blur, brightness, haze, or
  occlusion proxies.
- The pseudo multi-UAV views are still deterministic crops of the same frame,
  inherited from the backend-fusion experiment.
- The test set is small: 20 image names x 7 scenarios = 140 rows.
- The first attempted unittest invocation used an incorrect module path and
  triggered sandbox CUDA warnings; corrected `unittest discover` commands
  passed.

## Decision

Keep image-level gain prediction as the next research direction, but do not yet
claim that the no-scenario online selector solves real deployment.

Current paper-facing use:

> Scenario-level selector is a valid controlled operating-region baseline. The
> image-level pilot shows significant oracle headroom and demonstrates that
> per-image features can improve selection when degradation state is available,
> motivating an online gain predictor with better visual-state features.

## Next Actions

- [ ] Add online image-quality features computed from the degraded front-view
  frame: blur, brightness, contrast, haze/fog proxy, and occlusion/black-patch
  proxy.
- [ ] Evaluate leave-one-scenario-out generalization.
- [ ] Replace ridge with a small tree/GBDT-style model if dependencies allow,
  or implement a simple shallow tree baseline without extra dependencies.
- [ ] Add confidence calibration for predicted utility and a stricter
  `min_utility` trigger threshold.
