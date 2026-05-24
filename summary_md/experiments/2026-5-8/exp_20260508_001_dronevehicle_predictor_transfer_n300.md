# exp_20260508_001_dronevehicle_predictor_transfer_n300

## Purpose

Validate whether the current image-level semantic-gain predictor trained on the
VisDrone degradation matrix transfers to real external DroneVehicle RGB data.

The target question is not whether the image looks degraded. The target question
is whether pre-collaboration image/detection/latent features can predict the
per-image utility of:

```text
none
B2_RECALL
B3_TUNED
```

on DroneVehicle raw RGB with no added synthetic degradation.

## Setup

- Script: `scripts/run_image_level_gain_prediction.py`
- Source backend root:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100`
- Source scenarios:
  `clean`, `blur_heavy`, `dark_heavy`, `downscale_0.25`, `fog`,
  `occlusion`, `mixed`
- Source samples: `700` image-scenario samples
- Source split for transfer: `560` train, `140` validation
- Source GT / pred class: VisDrone `car=3`
- Target backend root:
  `outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned`
- Target scenario: `clean` as code name for raw/no-added-degradation RGB
- Target samples: `300`
- Target GT class: DroneVehicle converted `0=vehicle`
- Target pred classes merged as vehicle: `3`, `4`, `5`, `8`
- Utility:
  - `precision_penalty_weight = 0.5`
  - `lambda_latency = 0.0002`
  - `lambda_payload = 0.0000005`
  - `min_utility = 0.0`
- Latent features:
  - source cache:
    `outputs/communication_selector/exp_20260506_002_yolo_latent_image_predictor/yolo_latent_features.csv`
  - target cache:
    `outputs/communication_selector/exp_20260507_004_dronevehicle_predictor_transfer_n300_latent/yolo_latent_features.csv`
- Target calibration: optional `20%` target validation split, model weights still
  trained/refit on source only

The DroneVehicle backend outcome table already existed in the workspace:

```text
outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned/clean/
```

Its detection summary:

| Action | F1 | Recall | Small Recall | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.792479 | 0.726692 | 0.734293 | 43.612220 | 1159.683333 |
| B1 | 0.792479 | 0.726692 | 0.734293 | 43.204190 | 1392.956667 |
| B2_RECALL | 0.793303 | 0.809387 | 0.815118 | 48.897550 | 4444.920000 |
| B3_TUNED | 0.802099 | 0.756386 | 0.763089 | 49.051853 | 4444.920000 |

## Implementation

Extended `scripts/run_image_level_gain_prediction.py` with transfer mode:

```text
--transfer-target-backend-root
--transfer-target-scenario
--transfer-target-gt-yolo-dir
--transfer-target-gt-split
--transfer-target-gt-category-id
--transfer-target-pred-class-id
--transfer-target-pred-class-ids
--transfer-target-calibration-fraction
--transfer-target-latent-cache-csv
```

New output files include:

```text
transfer_zero_shot_policy_summary.csv
transfer_zero_shot_false_trigger_summary.csv
transfer_zero_shot_action_confusion.csv
transfer_target_calibrated_policy_summary.csv
transfer_target_calibrated_false_trigger_summary.csv
transfer_target_calibrated_action_confusion.csv
transfer_config.json
```

The summary rows now report explicit:

```text
oracle_trigger_count / oracle_trigger_rate
predictor_trigger_count / predictor_trigger_rate
```

False-trigger diagnostics now count selected non-none actions with
`selected_true_utility <= 0`, matching "triggered but no actual utility gain".

## Command

Smoke:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_image_level_gain_prediction.py \
  --backend-root outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100 \
  --gt-yolo-dir data/visdrone_det_yolo \
  --gt-split val \
  --gt-category-id 3 \
  --pred-class-id 3 \
  --scenario clean blur_heavy dark_heavy downscale_0.25 fog occlusion mixed \
  --transfer-target-backend-root outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned \
  --transfer-target-scenario clean \
  --transfer-target-gt-yolo-dir data/dronevehicle_yolo \
  --transfer-target-gt-split val \
  --transfer-target-gt-category-id 0 \
  --transfer-target-pred-class-id 3 \
  --transfer-target-pred-class-ids 3 4 5 8 \
  --output-dir outputs/communication_selector/exp_20260508_001_dronevehicle_predictor_transfer_smoke \
  --max-images-per-scenario 5 \
  --transfer-target-calibration-fraction 0.2
```

Formal transfer:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_image_level_gain_prediction.py \
  --backend-root outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100 \
  --gt-yolo-dir data/visdrone_det_yolo \
  --gt-split val \
  --gt-category-id 3 \
  --pred-class-id 3 \
  --scenario clean blur_heavy dark_heavy downscale_0.25 fog occlusion mixed \
  --transfer-target-backend-root outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned \
  --transfer-target-scenario clean \
  --transfer-target-gt-yolo-dir data/dronevehicle_yolo \
  --transfer-target-gt-split val \
  --transfer-target-gt-category-id 0 \
  --transfer-target-pred-class-id 3 \
  --transfer-target-pred-class-ids 3 4 5 8 \
  --output-dir outputs/communication_selector/exp_20260508_001_dronevehicle_predictor_transfer_n300 \
  --enable-yolo-latent-features \
  --latent-cache-csv outputs/communication_selector/exp_20260506_002_yolo_latent_image_predictor/yolo_latent_features.csv \
  --transfer-target-latent-cache-csv outputs/communication_selector/exp_20260507_004_dronevehicle_predictor_transfer_n300_latent/yolo_latent_features.csv \
  --latent-device cuda:0 \
  --transfer-target-calibration-fraction 0.2
```

## Output

```text
outputs/communication_selector/exp_20260508_001_dronevehicle_predictor_transfer_n300/
```

## Key Metrics

Zero-shot on all `300` DroneVehicle target samples:

| Policy | Mean Utility | Oracle Capture | Oracle Trigger | Predictor Trigger | False Trigger | Action Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_per_image` | 0.092762 | 1.000000 | 0.443333 | 0.443333 | 0.000000 | 1.000000 |
| `always_none` | 0.000000 | 0.000000 | 0.443333 | 0.000000 | 0.000000 | 0.556667 |
| `always_b2_recall` | 0.059448 | 0.640868 | 0.443333 | 1.000000 | 0.563333 | 0.406667 |
| `always_b3_tuned` | 0.008044 | 0.086711 | 0.443333 | 1.000000 | 0.783333 | 0.036667 |
| `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.012520 | 0.134970 | 0.443333 | 0.670000 | 0.413333 | 0.373333 |
| `image_ridge_visual_yolo_latent_state_blur_guard_calibrated` | 0.058322 | 0.628722 | 0.443333 | 1.000000 | 0.570000 | 0.400000 |
| `image_ridge_visual_ood_distance_guard_calibrated` | 0.061145 | 0.659162 | 0.443333 | 0.920000 | 0.500000 | 0.456667 |
| `image_ridge_with_scenario_calibrated` | 0.061720 | 0.665354 | 0.443333 | 1.000000 | 0.580000 | 0.390000 |

Target-calibrated evaluation with `20%` target validation and `240` target test
samples:

| Policy | Mean Utility | Oracle Capture | Oracle Trigger | Predictor Trigger | False Trigger | Action Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_per_image` | 0.090038 | 1.000000 | 0.454167 | 0.454167 | 0.000000 | 1.000000 |
| `always_none` | 0.000000 | 0.000000 | 0.454167 | 0.000000 | 0.000000 | 0.545833 |
| `always_b2_recall` | 0.057006 | 0.633125 | 0.454167 | 1.000000 | 0.554167 | 0.416667 |
| `always_b3_tuned` | 0.010101 | 0.112187 | 0.454167 | 1.000000 | 0.779167 | 0.037500 |
| `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.010656 | 0.118354 | 0.454167 | 0.579167 | 0.358333 | 0.383333 |
| `image_ridge_visual_yolo_latent_state_blur_guard_calibrated` | 0.056546 | 0.628020 | 0.454167 | 0.995833 | 0.554167 | 0.416667 |
| `image_ridge_visual_ood_distance_guard_calibrated` | 0.057535 | 0.639005 | 0.454167 | 1.000000 | 0.558333 | 0.412500 |
| `image_ridge_with_scenario_calibrated` | 0.064483 | 0.716168 | 0.454167 | 0.841667 | 0.425000 | 0.525000 |

Oracle action distribution:

| Split | Samples | Oracle B2 | Oracle B3 | Oracle None | Oracle Trigger Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| zero-shot target | 300 | 122 | 11 | 167 | 0.443333 |
| calibrated target test | 240 | 100 | 9 | 131 | 0.454167 |

## Interpretation

DroneVehicle raw RGB has real semantic-fusion opportunities:

- `44.3%` of target images have positive oracle collaboration utility.
- Most positive opportunities are `B2_RECALL`, not `B3_TUNED`.
- This supports the need for an image-level trigger rather than always-none.

However, the current VisDrone-trained safe hybrid action predictor does not
transfer well:

- zero-shot capture is only `0.134970`
- target-calibrated capture is only `0.118354`
- more than `60%` of its actual triggers are still no-gain triggers in both
  zero-shot and calibrated runs

The strongest target utility comes from ridge-style policies that mostly learn a
broad `B2_RECALL` bias:

- zero-shot best non-oracle: `image_ridge_with_scenario_calibrated`,
  capture `0.665354`, trigger rate `1.000000`
- target-calibrated best non-oracle: `image_ridge_with_scenario_calibrated`,
  capture `0.716168`, trigger rate `0.841667`

This is useful evidence that transfer is not impossible, but it is not yet a
paper-grade online selector because false-trigger rates remain high and the
scenario-label policy can overuse the target `clean` label.

Paper-facing conclusion:

> The current predictor family has positive external-domain utility on
> DroneVehicle, but the previously safest VisDrone hybrid action predictor does
> not zero-shot transfer. The external data exposes a domain-calibration problem:
> the selector must learn when to abstain under real DroneVehicle image states,
> not merely learn synthetic degradation signatures.

## Failed Attempts / Caveats

- The command emitted known Jetson sandbox NVIDIA warnings. No new YOLO latent
  extraction was needed because both source and target latent caches were reused.
- Target calibration only tunes thresholds and policy selection using a target
  validation subset. Model weights remain trained/refit on source samples.
- The target scenario is named `clean` in code only because the backend script
  uses that string for no added synthetic degradation. DroneVehicle images still
  include real-domain variation.
- `image_ridge_with_scenario_calibrated` should be interpreted carefully: the
  target label is the same string as source `clean`, so it is not a label-free
  online state predictor.

## Verification

```bash
python -m py_compile scripts/run_backend_review_experiment.py scripts/run_image_level_gain_prediction.py

env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/test_backend_review.py \
  tests/test_dronevehicle_converter.py \
  tests/test_scale_aware_eval.py \
  tests/test_yolo_latent_predictor.py
```

Result:

```text
30 passed
```

## Decision

Use this experiment as the external-domain predictor transfer baseline.

Do not claim that the current safe hybrid action predictor is ready for
DroneVehicle online deployment. It should be reported as a transfer failure /
calibration need. The next useful predictor experiment should focus on
target-light calibration or domain-robust abstention, not more VisDrone-only
synthetic degradation tuning.

## Next Actions

- [ ] Add a compact DroneVehicle calibration experiment with fixed random target
      splits and report confidence intervals.
- [ ] Train a label-free abstention/OOD gate on source plus a small target
      calibration subset.
- [ ] Evaluate whether target raw RGB should be stratified by day/night/lighting
      before learning the trigger.
- [ ] Consider a simpler policy family that predicts `trigger B2_RECALL vs none`
      first, because `B3_TUNED` is rare in the DroneVehicle oracle table.
